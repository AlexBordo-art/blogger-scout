"""Анализ видео/роликов (Shorts/Reels) через Gemini для извлечения визуального стиля и подачи.

Конвейер на один пост: скачать короткое видео (``yt-dlp``), нарезать несколько
равномерных кадров (``ffmpeg`` внешним процессом), забрать субтитры/автоперевод
речи (если yt-dlp их отдаёт — это дешевле и точнее распознавания речи), и
отправить кадры + текст в Gemini (:class:`~blogger_scout.llm.GeminiClient`)
за структурированным описанием.

Схема ответа модели использует те же названия полей, что ``visual_style`` и
``delivery`` в ``prompts/01_persona.md`` (палитра/свет/композиция/монтаж/камера;
тон/обращение к зрителю/темп речи/постановочность/юмор) — значения здесь просто
текстовые наблюдения по одному видео, а не агрегированный ``Trait`` с evidence
по нескольким эталонам: агрегация в один портрет — забота промпта 01, не этого
модуля. Результат этой функции задуман как источник для будущего
``post.visual_analysis`` (см. докстринг ``01_persona.md``): ``post_id`` в
ответе — тот самый идентификатор, а свободный текст в ``subjects``/``delivery``/
``visual_style`` подставляется в шаблон как есть.

Один плохой видео (приватное, недоступное, слишком длинное, yt-dlp/ffmpeg
не справились) не должен ронять разбор партии постов — все ожидаемые сбои
гасятся здесь же и переводятся в результат с ``ok: False`` и понятным
``error``, без исключения наружу. Непредвиденные исключения тоже гасятся
(как в ``verify.py``) с логированием полного трейса.

Временные файлы (скачанное видео, субтитры, кадры) живут в TemporaryDirectory
и чистятся автоматически — в том числе при ошибке на любом шаге.
"""

from __future__ import annotations

import logging
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import yt_dlp

from .config import Settings, get_settings
from .llm import GeminiClient, LLMError
from .models import Post

logger = logging.getLogger(__name__)

#: Число кадров, извлекаемых из видео по умолчанию (равномерно по таймлайну).
DEFAULT_NUM_FRAMES = 6

#: Предел длительности видео, секунды. С запасом покрывает YouTube Shorts (180 с,
#: см. sources/youtube.py) и Instagram Reels (обычно до 90 с) — берём длиннее,
#: чтобы не резать пограничные ролики, но не пускать в разбор полноформатные видео.
DEFAULT_MAX_DURATION_SEC = 240.0

#: Предел размера скачиваемого файла, байты (передаётся в yt-dlp как max_filesize).
DEFAULT_MAX_VIDEO_BYTES = 80 * 1024 * 1024

#: Языки субтитров/автоперевода, которые пробуем забрать, по приоритету.
_SUBTITLE_LANGS = ("ru", "en")

_SOCKET_TIMEOUT_SEC = 30

# Кадры извлекаются равномерно из отрезка [start_frac, end_frac] длительности,
# а не строго от 0 до конца: первый и последний кадр коротких роликов часто
# чёрные/переходные (заставка, логотип, финальный фриз-кадр).
_TIMELINE_START_FRAC = 0.05
_TIMELINE_END_FRAC = 0.95

_FFMPEG_TIMEOUT_SEC = 30
_FFPROBE_TIMEOUT_SEC = 20

# VTT: убрать шапку WEBVTT, номера/таймкоды кьюсов и HTML/ass-теги разметки.
_VTT_TIMING_RE = re.compile(r"^\d{2}:\d{2}:\d{2}[.,]\d{3}\s*-->.*$", re.M)
_VTT_TAG_RE = re.compile(r"</?[a-zA-Z][^>]*>")
_VTT_CUE_NUM_RE = re.compile(r"^\d+$", re.M)


class VideoAnalyzerError(RuntimeError):
    """Внутренняя ошибка одного шага конвейера (probe/download/ffmpeg) — гасится в analyze_video."""


# --- Схема ответа Gemini ------------------------------------------------------

# Названия полей совпадают с visual_style/delivery из prompts/01_persona.md —
# см. модульный докстринг. Ограничений (enum/minLength и т.п.) намеренно нет:
# это наблюдение по одному видео, а не проверенный по чек-листу Trait портрета.
_ANALYSIS_SCHEMA: dict = {
    "type": "object",
    "propertyOrdering": ["visual_style", "delivery", "subjects"],
    "required": ["visual_style", "delivery", "subjects"],
    "properties": {
        "visual_style": {
            "type": "object",
            "description": "Визуальный ряд по кадрам ролика",
            "propertyOrdering": ["palette", "lighting", "composition", "editing_pace", "camera_style"],
            "required": ["palette", "lighting", "composition", "editing_pace", "camera_style"],
            "properties": {
                "palette": {"type": "string", "description": "цветовая палитра кадров: конкретные цвета/насыщенность"},
                "lighting": {"type": "string", "description": "свет: естественный/студийный, жёсткий/мягкий, источник"},
                "composition": {"type": "string", "description": "композиция кадра: план, ракурс, симметрия/центрирование"},
                "editing_pace": {"type": "string", "description": "темп монтажа: частота склеек, длина планов"},
                "camera_style": {"type": "string", "description": "работа камеры: статична/с рук/трекинг/зум"},
            },
        },
        "delivery": {
            "type": "object",
            "description": "Подача по кадрам и по тексту речи (если есть)",
            "propertyOrdering": ["tone", "address_to_viewer", "speech_pace", "staging_level", "humor"],
            "required": ["tone", "address_to_viewer", "speech_pace", "staging_level", "humor"],
            "properties": {
                "tone": {"type": "string", "description": "тон: экспертный/дружеский/ироничный и т.п., с признаками"},
                "address_to_viewer": {"type": "string", "description": "как обращаются к зрителю: на 'ты'/'вы', прямой взгляд в камеру"},
                "speech_pace": {"type": "string", "description": "темп речи, если есть транскрипт; иначе — темп подачи по кадрам"},
                "staging_level": {"type": "string", "description": "степень постановочности: спонтанно/явно срежиссировано"},
                "humor": {"type": "string", "description": "юмор: есть/нет, какого рода"},
            },
        },
        "subjects": {
            "type": "string",
            "description": "кто и что в кадре: люди, предметы, локация",
        },
    },
}


# --- Публичный интерфейс ------------------------------------------------------


def analyze_video(
    post: Post,
    *,
    num_frames: int = DEFAULT_NUM_FRAMES,
    max_duration_sec: float = DEFAULT_MAX_DURATION_SEC,
    max_video_bytes: int = DEFAULT_MAX_VIDEO_BYTES,
    settings: Settings | None = None,
    client: GeminiClient | None = None,
) -> dict:
    """Скачать видео поста, нарезать кадры и получить от Gemini разбор визуала и подачи.

    Возвращает словарь вида::

        {
            "post_id": str,
            "ok": bool,
            "error": str | None,       # понятная причина неудачи, если ok=False
            "visual_style": dict | None,
            "delivery": dict | None,
            "subjects": str | None,
            "transcript_used": bool,   # были ли у yt-dlp субтитры/автоперевод
            "frames_used": int,
        }

    Ни один ожидаемый сбой (видео недоступно/приватное, слишком длинное,
    yt-dlp/ffmpeg не справились, Gemini отказал) не выбрасывается наружу —
    он превращается в ``ok=False`` с текстом причины в ``error``. Временные
    файлы удаляются в любом случае.
    """
    settings = settings or get_settings()
    num_frames = max(1, num_frames)

    video_url = post.video_url or post.url
    if not video_url:
        return _failure(post, "У поста нет ссылки на видео (ни video_url, ни url)")

    missing_binary = _missing_binary()
    if missing_binary:
        return _failure(post, f"Внешняя утилита {missing_binary!r} не найдена в системе — анализ невозможен")

    try:
        with tempfile.TemporaryDirectory(prefix="blogger_scout_video_") as tmp_dir:
            tmp_path = Path(tmp_dir)

            info = _probe(video_url, settings)
            duration = info.get("duration")
            if duration is not None and duration > max_duration_sec:
                return _failure(
                    post,
                    f"Видео длиннее допустимого предела ({duration:.0f} с > {max_duration_sec:.0f} с) — пропущено",
                )

            video_path, transcript = _download(video_url, tmp_path, settings, max_video_bytes)
            frames = _extract_frames(video_path, tmp_path, num_frames)
            if not frames:
                return _failure(post, "Не удалось извлечь ни одного кадра из видео")

            gemini_client = client or GeminiClient(settings)
            prompt_text = _build_prompt(post, transcript)
            cache_key = f"video_{post.id}" if post.id else None
            try:
                result = gemini_client.generate_json(
                    prompt_text,
                    _ANALYSIS_SCHEMA,
                    images=frames,
                    cache_key=cache_key,
                    cache_prefix="video_analysis",
                )
            except LLMError as exc:
                return _failure(post, f"Gemini не смог разобрать видео: {exc}")

            return {
                "post_id": post.id,
                "ok": True,
                "error": None,
                "visual_style": result.get("visual_style"),
                "delivery": result.get("delivery"),
                "subjects": result.get("subjects"),
                "transcript_used": transcript is not None,
                "frames_used": len(frames),
            }
    except VideoAnalyzerError as exc:
        return _failure(post, str(exc))
    except Exception:  # noqa: BLE001 — один плохой видео не должен ронять разбор партии
        logger.warning("analyze_video(%s): непредвиденная ошибка", post.id, exc_info=True)
        return _failure(post, "Непредвиденная ошибка при анализе видео (см. лог)")


# --- Результат-неудача ---------------------------------------------------------


def _failure(post: Post, reason: str) -> dict:
    logger.warning("analyze_video(%s): %s", post.id, reason)
    return {
        "post_id": post.id,
        "ok": False,
        "error": reason,
        "visual_style": None,
        "delivery": None,
        "subjects": None,
        "transcript_used": False,
        "frames_used": 0,
    }


# --- Проверка внешних утилит ----------------------------------------------------


def _missing_binary() -> str | None:
    """Вернуть имя первой отсутствующей внешней утилиты (ffmpeg/ffprobe) или None."""
    for binary in ("ffmpeg", "ffprobe"):
        if shutil.which(binary) is None:
            return binary
    return None


# --- yt-dlp: probe и скачивание -------------------------------------------------


def _probe(url: str, settings: Settings) -> dict:
    """Узнать метаданные видео (в первую очередь длительность) без скачивания."""
    ydl_opts = {
        "quiet": True,
        "no_warnings": True,
        "skip_download": True,
        "noplaylist": True,
        "socket_timeout": settings.request_timeout or _SOCKET_TIMEOUT_SEC,
    }
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=False)
    except yt_dlp.utils.DownloadError as exc:
        raise VideoAnalyzerError(
            f"Видео недоступно (приватное/удалено/гео-блок?): {url} — {exc}"
        ) from exc
    if not info:
        raise VideoAnalyzerError(f"yt-dlp не вернул метаданные видео: {url}")
    return info


def _download(url: str, dest_dir: Path, settings: Settings, max_bytes: int) -> tuple[Path, str | None]:
    """Скачать видео (ограниченное по размеру и качеству) и субтитры, если есть."""
    ydl_opts = {
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
        "outtmpl": str(dest_dir / "video.%(ext)s"),
        # Невысокое качество: для нарезки нескольких кадров под мультимодальный
        # разбор большего не нужно, а сильно экономит трафик и время скачивания.
        "format": "mp4[height<=480]/bestvideo[height<=480]+bestaudio/best[height<=480]/worst",
        "max_filesize": max_bytes,
        "socket_timeout": settings.request_timeout or _SOCKET_TIMEOUT_SEC,
        "writesubtitles": True,
        "writeautomaticsub": True,
        "subtitleslangs": list(_SUBTITLE_LANGS),
        "subtitlesformat": "vtt",
    }
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.download([url])
    except yt_dlp.utils.DownloadError as exc:
        raise VideoAnalyzerError(f"yt-dlp не смог скачать видео: {url} — {exc}") from exc

    video_path = _find_video_file(dest_dir)
    if video_path is None:
        raise VideoAnalyzerError(f"yt-dlp отработал без ошибки, но файл видео не найден: {url}")

    transcript = _read_subtitles(dest_dir)
    return video_path, transcript


def _find_video_file(dest_dir: Path) -> Path | None:
    """Найти скачанный файл видео среди файла(ов) в tmp-папке (не субтитры)."""
    candidates = [p for p in dest_dir.iterdir() if p.is_file() and p.suffix.lower() not in {".vtt", ".srt"}]
    if not candidates:
        return None
    # Крупнейший файл — сам видео (субтитров тут уже нет, но на случай других
    # служебных файлов от yt-dlp это надёжнее, чем "первый попавшийся").
    return max(candidates, key=lambda p: p.stat().st_size)


def _read_subtitles(dest_dir: Path) -> str | None:
    """Прочитать первую доступную дорожку субтитров (ru приоритетнее en) и вернуть чистый текст."""
    for lang in _SUBTITLE_LANGS:
        matches = sorted(dest_dir.glob(f"*.{lang}.vtt"))
        if matches:
            return _vtt_to_text(matches[0].read_text(encoding="utf-8", errors="replace"))
    # Язык в имени не совпал ни с одним приоритетным — берём что нашлось, если есть.
    any_vtt = sorted(dest_dir.glob("*.vtt"))
    if any_vtt:
        return _vtt_to_text(any_vtt[0].read_text(encoding="utf-8", errors="replace"))
    return None


def _vtt_to_text(raw: str) -> str | None:
    """Свести VTT к простому тексту речи: без шапки, таймкодов, номеров кьюсов и тегов."""
    without_header = raw.replace("WEBVTT", "", 1)
    without_timing = _VTT_TIMING_RE.sub("", without_header)
    without_cue_nums = _VTT_CUE_NUM_RE.sub("", without_timing)
    without_tags = _VTT_TAG_RE.sub("", without_cue_nums)

    lines = [line.strip() for line in without_tags.splitlines() if line.strip()]
    # yt-dlp часто дублирует строку между соседними кьюсами (скользящие субтитры) —
    # убираем дословные повторы подряд, не трогая остальной текст.
    deduped: list[str] = []
    for line in lines:
        if not deduped or deduped[-1] != line:
            deduped.append(line)

    text = " ".join(deduped).strip()
    return text or None


# --- ffmpeg/ffprobe: нарезка кадров ----------------------------------------------


def _ffprobe_duration(video_path: Path) -> float:
    """Длительность скачанного файла через ffprobe (у yt-dlp метаданные — про исходник на сайте)."""
    cmd = [
        "ffprobe",
        "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(video_path),
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=_FFPROBE_TIMEOUT_SEC)
    except subprocess.TimeoutExpired as exc:
        raise VideoAnalyzerError(f"ffprobe не уложился в таймаут для {video_path.name}") from exc

    if result.returncode != 0:
        raise VideoAnalyzerError(f"ffprobe не смог определить длительность {video_path.name}: {result.stderr.strip()}")
    try:
        duration = float(result.stdout.strip())
    except ValueError as exc:
        raise VideoAnalyzerError(f"ffprobe вернул нечисловую длительность для {video_path.name!r}") from exc
    if duration <= 0:
        raise VideoAnalyzerError(f"ffprobe вернул нулевую/отрицательную длительность для {video_path.name!r}")
    return duration


def _extract_frames(video_path: Path, dest_dir: Path, num_frames: int) -> list[bytes]:
    """Нарезать num_frames кадров, равномерно расставленных по [5%, 95%] таймлайна.

    Сбой на одном кадре (редкий глюк ffmpeg на конкретной временной метке) не
    должен срывать весь разбор — такой кадр пропускается, а не поднимает исключение.
    """
    duration = _ffprobe_duration(video_path)
    span = duration * (_TIMELINE_END_FRAC - _TIMELINE_START_FRAC)
    offset = duration * _TIMELINE_START_FRAC

    frames: list[bytes] = []
    for index in range(num_frames):
        # num_frames точек равномерно внутри отрезка; при num_frames=1 — середина.
        fraction = (index + 0.5) / num_frames if num_frames > 1 else 0.5
        timestamp = offset + span * fraction
        frame_path = dest_dir / f"frame_{index:02d}.jpg"

        cmd = [
            "ffmpeg", "-y",
            "-ss", f"{timestamp:.3f}",
            "-i", str(video_path),
            "-frames:v", "1",
            "-q:v", "2",
            str(frame_path),
        ]
        try:
            result = subprocess.run(cmd, capture_output=True, timeout=_FFMPEG_TIMEOUT_SEC)
        except subprocess.TimeoutExpired:
            logger.warning("ffmpeg не уложился в таймаут на кадре %d (%s)", index, video_path.name)
            continue

        if result.returncode != 0 or not frame_path.exists():
            logger.warning(
                "ffmpeg не смог извлечь кадр %d из %s: %s",
                index,
                video_path.name,
                result.stderr.decode("utf-8", errors="replace")[:300],
            )
            continue
        frames.append(frame_path.read_bytes())

    return frames


# --- Промпт для Gemini -----------------------------------------------------------


def _build_prompt(post: Post, transcript: str | None) -> str:
    """Собрать компактный текстовый запрос к Gemini вокруг набора кадров."""
    lines = [
        "Ты — аналитик визуального контента. Перед тобой несколько кадров, "
        "равномерно взятых из одного короткого видео (Shorts/Reels), в порядке "
        "по времени. Опиши визуальный ряд и подачу так, как их видно ИМЕННО "
        "по этим кадрам (и по расшифровке речи, если она приведена ниже) — "
        "без общих оценочных слов вроде 'качественно', 'стильно', 'атмосферно'. "
        "Конкретика: цвета, свет, план, темп, тон обращения к зрителю.",
    ]
    if post.caption:
        lines.append(f"\nПодпись к видео: {post.caption.strip()}")
    if transcript:
        lines.append(f"\nРасшифровка речи (субтитры/автоперевод): {transcript}")
    else:
        lines.append("\nРасшифровка речи недоступна — подачу и темп речи оценивай только по кадрам.")
    return "\n".join(lines)
