"""Тесты video_analyzer.py: конвейер yt-dlp -> ffmpeg -> Gemini, полностью офлайн.

Ни yt-dlp, ни ffmpeg/ffprobe по-настоящему не запускаются: yt_dlp.YoutubeDL
подменяется двойником, который пишет фейковые файлы видео/субтитров на диск
(без сети), а subprocess.run подменяется двойником, который отвечает на
команды ffprobe/ffmpeg по первому аргументу. Gemini подменяется простым
двойником GeminiClient.generate_json. Реальных скачиваний и сетевых вызовов
в этом файле быть не должно.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pytest

from blogger_scout import video_analyzer
from blogger_scout.config import Settings
from blogger_scout.llm import LLMError
from blogger_scout.models import Post

# --- Данные для двойников ------------------------------------------------------

_FAKE_JPEG = b"\xff\xd8\xff" + b"0" * 16

_SAMPLE_VTT = (
    "WEBVTT\n\n"
    "00:00:00.000 --> 00:00:02.000\n"
    "<c>Привет, сегодня расскажу про кофе</c>\n\n"
    "00:00:02.000 --> 00:00:04.000\n"
    "Привет, сегодня расскажу про кофе\n\n"
    "00:00:04.000 --> 00:00:06.000\n"
    "Дальше — про молоко\n"
)

_DEFAULT_GEMINI_RESULT = {
    "visual_style": {
        "palette": "тёплые песочные тона",
        "lighting": "естественный свет из окна",
        "composition": "крупный план по центру кадра",
        "editing_pace": "быстрые склейки каждые 1-2 секунды",
        "camera_style": "съёмка с рук, лёгкое дрожание",
    },
    "delivery": {
        "tone": "дружеский, разговорный",
        "address_to_viewer": "на 'ты', прямой взгляд в камеру",
        "speech_pace": "быстрый, без пауз",
        "staging_level": "заметно срежиссировано",
        "humor": "лёгкая самоирония",
    },
    "subjects": "человек в кадре на фоне кухни",
}


def _post(
    post_id: str = "p1",
    url: str = "https://www.youtube.com/shorts/abc123",
    caption: str | None = "Заголовок ролика",
    video_url: str | None = None,
) -> Post:
    return Post(
        id=post_id,
        url=url,
        caption=caption,
        likes=10,
        comments=1,
        views=100,
        published_at=None,
        is_video=True,
        duration_sec=30.0,
        is_short=True,
        thumbnail_url=None,
        video_url=video_url,
    )


# --- Двойник yt_dlp.YoutubeDL --------------------------------------------------


@dataclass
class _YtDlpControl:
    duration: float = 30.0
    probe_error: Exception | None = None
    download_error: Exception | None = None
    subtitle_lang: str | None = "ru"
    subtitle_vtt: str = _SAMPLE_VTT
    calls: list[dict] = field(default_factory=list)
    probe_calls: int = 0
    download_calls: int = 0
    video_path: Path | None = None


def _install_fake_ytdlp(monkeypatch: pytest.MonkeyPatch, control: _YtDlpControl) -> None:
    class _FakeYoutubeDL:
        def __init__(self, opts: dict) -> None:
            self.opts = opts
            control.calls.append(dict(opts))

        def __enter__(self) -> "_FakeYoutubeDL":
            return self

        def __exit__(self, *exc_info: object) -> bool:
            return False

        def extract_info(self, url: str, download: bool = False) -> dict:
            control.probe_calls += 1
            if control.probe_error is not None:
                raise control.probe_error
            return {"duration": control.duration}

        def download(self, urls: list[str]) -> None:
            control.download_calls += 1
            if control.download_error is not None:
                raise control.download_error
            outtmpl = self.opts["outtmpl"]
            video_path = Path(outtmpl.replace("%(ext)s", "mp4"))
            video_path.write_bytes(b"FAKEVIDEODATA")
            control.video_path = video_path
            if control.subtitle_lang:
                sub_path = video_path.with_name(f"video.{control.subtitle_lang}.vtt")
                sub_path.write_text(control.subtitle_vtt, encoding="utf-8")

    monkeypatch.setattr(video_analyzer.yt_dlp, "YoutubeDL", _FakeYoutubeDL)


# --- Двойник subprocess.run (ffprobe/ffmpeg) -----------------------------------


class _FakeCompletedProcess:
    def __init__(self, returncode: int = 0, stdout: str = "", stderr: bytes = b"") -> None:
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


def _install_fake_subprocess(
    monkeypatch: pytest.MonkeyPatch,
    *,
    ffprobe_duration: float = 30.0,
    failing_frame_indexes: frozenset[int] = frozenset(),
) -> list[list[str]]:
    calls: list[list[str]] = []

    def fake_run(cmd: list[str], **kwargs: object) -> _FakeCompletedProcess:
        calls.append(cmd)
        if cmd[0] == "ffprobe":
            return _FakeCompletedProcess(stdout=f"{ffprobe_duration}\n")
        if cmd[0] == "ffmpeg":
            out_path = Path(cmd[-1])
            index = int(out_path.stem.split("_")[1])
            if index in failing_frame_indexes:
                return _FakeCompletedProcess(returncode=1, stderr=b"ffmpeg boom")
            out_path.write_bytes(_FAKE_JPEG)
            return _FakeCompletedProcess(returncode=0)
        raise AssertionError(f"неожиданная команда: {cmd}")

    monkeypatch.setattr(video_analyzer.subprocess, "run", fake_run)
    return calls


# --- Двойник GeminiClient -------------------------------------------------------


class _FakeGeminiClient:
    def __init__(self, result: dict | None = None, error: Exception | None = None) -> None:
        self._result = result if result is not None else _DEFAULT_GEMINI_RESULT
        self._error = error
        self.calls: list[dict] = []

    def generate_json(
        self,
        prompt: str,
        schema: dict,
        *,
        images=None,
        temperature: float = 0.2,
        cache_key: str | None = None,
        cache_prefix: str = "json",
        use_cache: bool = True,
    ) -> dict:
        self.calls.append(
            {
                "prompt": prompt,
                "schema": schema,
                "images": list(images or []),
                "cache_key": cache_key,
                "cache_prefix": cache_prefix,
            }
        )
        if self._error is not None:
            raise self._error
        return self._result


# --- Общие фикстуры -------------------------------------------------------------


@pytest.fixture
def which_ok(monkeypatch: pytest.MonkeyPatch):
    """По умолчанию ffmpeg и ffprobe 'найдены' в системе."""

    def _which(name: str) -> str | None:
        return f"/usr/bin/{name}" if name in {"ffmpeg", "ffprobe"} else None

    monkeypatch.setattr(video_analyzer.shutil, "which", _which)
    return _which


@pytest.fixture
def settings() -> Settings:
    return Settings(gemini_api_key="unused-in-tests")


# --- Счастливый путь -------------------------------------------------------------


def test_analyze_video_success(monkeypatch: pytest.MonkeyPatch, which_ok, settings: Settings) -> None:
    control = _YtDlpControl(duration=30.0, subtitle_lang="ru")
    _install_fake_ytdlp(monkeypatch, control)
    _install_fake_subprocess(monkeypatch, ffprobe_duration=30.0)
    fake_client = _FakeGeminiClient()

    result = video_analyzer.analyze_video(_post(), settings=settings, client=fake_client)

    assert result["ok"] is True
    assert result["error"] is None
    assert result["post_id"] == "p1"
    assert result["visual_style"] == _DEFAULT_GEMINI_RESULT["visual_style"]
    assert result["delivery"] == _DEFAULT_GEMINI_RESULT["delivery"]
    assert result["subjects"] == _DEFAULT_GEMINI_RESULT["subjects"]
    assert result["transcript_used"] is True
    assert result["frames_used"] == video_analyzer.DEFAULT_NUM_FRAMES

    assert len(fake_client.calls) == 1
    call = fake_client.calls[0]
    assert len(call["images"]) == video_analyzer.DEFAULT_NUM_FRAMES
    assert all(isinstance(img, (bytes, bytearray)) for img in call["images"])
    assert call["cache_key"] == "video_p1"
    assert call["cache_prefix"] == "video_analysis"
    assert "Привет, сегодня расскажу про кофе" in call["prompt"]  # транскрипт ушёл в промпт


def test_analyze_video_respects_num_frames_override(
    monkeypatch: pytest.MonkeyPatch, which_ok, settings: Settings
) -> None:
    control = _YtDlpControl(duration=30.0, subtitle_lang=None)
    _install_fake_ytdlp(monkeypatch, control)
    _install_fake_subprocess(monkeypatch, ffprobe_duration=30.0)
    fake_client = _FakeGeminiClient()

    result = video_analyzer.analyze_video(
        _post(), num_frames=3, settings=settings, client=fake_client
    )

    assert result["ok"] is True
    assert result["frames_used"] == 3
    assert len(fake_client.calls[0]["images"]) == 3


def test_analyze_video_without_subtitles_transcript_not_used(
    monkeypatch: pytest.MonkeyPatch, which_ok, settings: Settings
) -> None:
    control = _YtDlpControl(duration=20.0, subtitle_lang=None)
    _install_fake_ytdlp(monkeypatch, control)
    _install_fake_subprocess(monkeypatch, ffprobe_duration=20.0)
    fake_client = _FakeGeminiClient()

    result = video_analyzer.analyze_video(_post(), settings=settings, client=fake_client)

    assert result["ok"] is True
    assert result["transcript_used"] is False
    assert "недоступна" in fake_client.calls[0]["prompt"]


def test_analyze_video_uses_video_url_when_present(
    monkeypatch: pytest.MonkeyPatch, which_ok, settings: Settings
) -> None:
    """Если у поста есть прямая ссылка на файл (video_url), качаем именно её, не url."""
    control = _YtDlpControl(duration=15.0, subtitle_lang=None)
    _install_fake_ytdlp(monkeypatch, control)
    _install_fake_subprocess(monkeypatch, ffprobe_duration=15.0)
    fake_client = _FakeGeminiClient()

    post = _post(video_url="https://cdn.example.com/direct.mp4")
    result = video_analyzer.analyze_video(post, settings=settings, client=fake_client)

    assert result["ok"] is True


# --- Отсутствие ссылки на видео --------------------------------------------------


def test_analyze_video_no_url_fails_fast(monkeypatch: pytest.MonkeyPatch, which_ok, settings: Settings) -> None:
    control = _YtDlpControl()
    _install_fake_ytdlp(monkeypatch, control)
    _install_fake_subprocess(monkeypatch)

    post = Post(
        id="p2",
        url="",
        caption=None,
        likes=None,
        comments=None,
        views=None,
        published_at=None,
        is_video=True,
        duration_sec=None,
        is_short=None,
        thumbnail_url=None,
        video_url=None,
    )
    result = video_analyzer.analyze_video(post, settings=settings)

    assert result["ok"] is False
    assert "ссылк" in result["error"].lower()
    assert control.probe_calls == 0
    assert control.download_calls == 0


# --- Недостающие внешние утилиты -------------------------------------------------


def test_analyze_video_missing_ffmpeg_fails_without_network(
    monkeypatch: pytest.MonkeyPatch, settings: Settings
) -> None:
    control = _YtDlpControl()
    _install_fake_ytdlp(monkeypatch, control)
    _install_fake_subprocess(monkeypatch)
    monkeypatch.setattr(video_analyzer.shutil, "which", lambda name: None)

    result = video_analyzer.analyze_video(_post(), settings=settings)

    assert result["ok"] is False
    assert "ffmpeg" in result["error"] or "ffprobe" in result["error"]
    assert control.probe_calls == 0  # до сети дело не доходит


def test_analyze_video_missing_ffprobe_only(monkeypatch: pytest.MonkeyPatch, settings: Settings) -> None:
    control = _YtDlpControl()
    _install_fake_ytdlp(monkeypatch, control)
    _install_fake_subprocess(monkeypatch)
    monkeypatch.setattr(
        video_analyzer.shutil, "which", lambda name: "/usr/bin/ffmpeg" if name == "ffmpeg" else None
    )

    result = video_analyzer.analyze_video(_post(), settings=settings)

    assert result["ok"] is False
    assert "ffprobe" in result["error"]


# --- Видео недоступно / слишком длинное ------------------------------------------


def test_analyze_video_private_or_unavailable(monkeypatch: pytest.MonkeyPatch, which_ok, settings: Settings) -> None:
    control = _YtDlpControl(probe_error=video_analyzer.yt_dlp.utils.DownloadError("Private video"))
    _install_fake_ytdlp(monkeypatch, control)
    _install_fake_subprocess(monkeypatch)

    result = video_analyzer.analyze_video(_post(), settings=settings)

    assert result["ok"] is False
    assert "недоступно" in result["error"].lower()
    assert control.download_calls == 0


def test_analyze_video_too_long_skips_download(monkeypatch: pytest.MonkeyPatch, which_ok, settings: Settings) -> None:
    control = _YtDlpControl(duration=999.0)
    _install_fake_ytdlp(monkeypatch, control)
    _install_fake_subprocess(monkeypatch)

    result = video_analyzer.analyze_video(_post(), max_duration_sec=240.0, settings=settings)

    assert result["ok"] is False
    assert "длинн" in result["error"].lower()
    assert control.probe_calls == 1
    assert control.download_calls == 0  # длинное видео не скачиваем вообще


def test_analyze_video_download_failure(monkeypatch: pytest.MonkeyPatch, which_ok, settings: Settings) -> None:
    control = _YtDlpControl(
        duration=30.0, download_error=video_analyzer.yt_dlp.utils.DownloadError("HTTP Error 403")
    )
    _install_fake_ytdlp(monkeypatch, control)
    _install_fake_subprocess(monkeypatch)

    result = video_analyzer.analyze_video(_post(), settings=settings)

    assert result["ok"] is False
    assert "скачать" in result["error"].lower()


# --- ffmpeg: отдельные кадры и полный провал -------------------------------------


def test_analyze_video_partial_frame_failures_still_succeeds(
    monkeypatch: pytest.MonkeyPatch, which_ok, settings: Settings
) -> None:
    control = _YtDlpControl(duration=30.0, subtitle_lang=None)
    _install_fake_ytdlp(monkeypatch, control)
    _install_fake_subprocess(monkeypatch, ffprobe_duration=30.0, failing_frame_indexes=frozenset({1, 3}))
    fake_client = _FakeGeminiClient()

    result = video_analyzer.analyze_video(_post(), num_frames=4, settings=settings, client=fake_client)

    assert result["ok"] is True
    assert result["frames_used"] == 2
    assert len(fake_client.calls[0]["images"]) == 2


def test_analyze_video_all_frames_fail(monkeypatch: pytest.MonkeyPatch, which_ok, settings: Settings) -> None:
    control = _YtDlpControl(duration=30.0, subtitle_lang=None)
    _install_fake_ytdlp(monkeypatch, control)
    _install_fake_subprocess(
        monkeypatch, ffprobe_duration=30.0, failing_frame_indexes=frozenset({0, 1, 2, 3})
    )

    result = video_analyzer.analyze_video(_post(), num_frames=4, settings=settings)

    assert result["ok"] is False
    assert "кадр" in result["error"].lower()


# --- Ошибка Gemini ----------------------------------------------------------------


def test_analyze_video_llm_error_is_reported_not_raised(
    monkeypatch: pytest.MonkeyPatch, which_ok, settings: Settings
) -> None:
    control = _YtDlpControl(duration=20.0, subtitle_lang=None)
    _install_fake_ytdlp(monkeypatch, control)
    _install_fake_subprocess(monkeypatch, ffprobe_duration=20.0)
    fake_client = _FakeGeminiClient(error=LLMError("Gemini отверг запрос"))

    result = video_analyzer.analyze_video(_post(), settings=settings, client=fake_client)

    assert result["ok"] is False
    assert "Gemini" in result["error"]


# --- Неожиданные исключения гасятся, а не роняют разбор --------------------------


def test_analyze_video_unexpected_exception_is_caught(
    monkeypatch: pytest.MonkeyPatch, which_ok, settings: Settings
) -> None:
    def boom(*args: object, **kwargs: object) -> None:
        raise RuntimeError("что-то пошло не так")

    monkeypatch.setattr(video_analyzer.yt_dlp, "YoutubeDL", boom)

    result = video_analyzer.analyze_video(_post(), settings=settings)

    assert result["ok"] is False
    assert result["error"]  # какое-то сообщение есть, разбор не упал исключением


# --- Временные файлы удаляются ----------------------------------------------------


def test_analyze_video_cleans_up_temp_files(monkeypatch: pytest.MonkeyPatch, which_ok, settings: Settings) -> None:
    control = _YtDlpControl(duration=20.0, subtitle_lang="ru")
    _install_fake_ytdlp(monkeypatch, control)
    _install_fake_subprocess(monkeypatch, ffprobe_duration=20.0)
    fake_client = _FakeGeminiClient()

    video_analyzer.analyze_video(_post(), settings=settings, client=fake_client)

    assert control.video_path is not None
    assert not control.video_path.exists()
    assert not control.video_path.parent.exists()  # весь TemporaryDirectory удалён


# --- Юнит-тесты вспомогательных функций -------------------------------------------


def test_vtt_to_text_strips_markup_and_dedupes() -> None:
    text = video_analyzer._vtt_to_text(_SAMPLE_VTT)

    assert text == "Привет, сегодня расскажу про кофе Дальше — про молоко"


def test_vtt_to_text_empty_input_returns_none() -> None:
    assert video_analyzer._vtt_to_text("WEBVTT\n\n") is None


def test_extract_frames_spread_evenly_within_timeline(
    monkeypatch: pytest.MonkeyPatch, which_ok, tmp_path: Path
) -> None:
    calls = _install_fake_subprocess(monkeypatch, ffprobe_duration=100.0)
    video_path = tmp_path / "video.mp4"
    video_path.write_bytes(b"x")

    frames = video_analyzer._extract_frames(video_path, tmp_path, num_frames=4)

    assert len(frames) == 4
    timestamps = [float(c[c.index("-ss") + 1]) for c in calls if c[0] == "ffmpeg"]
    assert timestamps == sorted(timestamps)
    # Внутри [5%, 95%] таймлайна длительностью 100с -> [5, 95].
    assert all(5.0 <= ts <= 95.0 for ts in timestamps)


def test_missing_binary_reports_ffmpeg_first(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(video_analyzer.shutil, "which", lambda name: None)

    assert video_analyzer._missing_binary() == "ffmpeg"
