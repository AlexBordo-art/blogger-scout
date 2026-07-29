"""Коллектор данных Telegram через публичное веб-превью канала (t.me/s/<канал>).

Эта страница отдаётся Telegram как обычный статический HTML без JavaScript и
без авторизации — Bot API тут не подходит (работает только там, где бот
добавлен админом), а Telethon/MTProto избыточен и рискован (требует номер
телефона живого аккаунта). Поэтому здесь только httpx + selectolax.

Существование канала проверяется по HTTP-статусу без выполнения редиректов:
существующий канал отвечает 200, несуществующий — 302 (редирект на общую
страницу telegram.org). Это детерминированная проверка без обращения к LLM —
основа контура верификации выдуманных ИИ ников.

У канала может не быть публичного веб-превью (приватный канал, канал с
отключённым показом сообщений). В этом случае t.me всё равно отвечает 200,
но страница не содержит ни одного поста — такой случай классифицируется как
FetchStatus.BLOCKED, а не как успешный сбор с нулём постов.
"""

from __future__ import annotations

import logging
import random
import re
import time
from datetime import datetime, timezone

import httpx
from selectolax.parser import HTMLParser, Node

from .. import cache
from ..config import Settings, get_settings
from ..models import FetchStatus, Platform, Post, Profile, ProfileRef
from .base import NotSupportedError

logger = logging.getLogger(__name__)

_BASE_URL = "https://t.me/s/{handle}"
_CACHE_NAMESPACE = "telegram"

# Вежливая пауза между сетевыми запросами: жёстких лимитов у Telegram нет,
# но незачем его долбить без нужды.
_MIN_DELAY_SEC = 1.0
_MAX_DELAY_SEC = 3.0

_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)
_HEADERS = {"User-Agent": _USER_AGENT, "Accept-Language": "en-US,en;q=0.9"}

# Подписи счётчика подписчиков — английские и локализованные варианты
# (Telegram в наблюдаемой практике всегда отдаёт английские подписи, но
# полагаться на это не стоит — страница отдаётся тем же движком, что и
# локализованный интерфейс Telegram, и вариант с локалью не исключён).
_SUBSCRIBER_LABELS = {
    "subscriber",
    "subscribers",
    "member",
    "members",
    "подписчик",
    "подписчика",
    "подписчиков",
    "участник",
    "участника",
    "участников",
}

# Все виды "неразрывных" пробелов, которые Telegram может использовать
# как разделитель разрядов в числе подписчиков/просмотров.
_NBSP_CHARS = "    "

_BG_IMAGE_RE = re.compile(r"background-image:\s*url\((['\"]?)(.*?)\1\)")


def _normalize_handle(handle: str) -> str:
    """Нормализовать handle так же, как это делает ProfileRef: без '@', без слэшей, в нижнем регистре."""
    return handle.strip().lstrip("@").strip("/").lower()


def _parse_human_count(raw: str | None) -> int | None:
    """Разобрать число подписчиков/просмотров в человеческом формате.

    Понимает: обычные и неразрывные пробелы/запятые как разделители разрядов
    ('12 345', '12 345'), сокращения 'K'/'M' с точкой или запятой как
    десятичным разделителем ('1.2K', '5.6M'), а также произвольный текст-подпись
    после числа ('12 345 subscribers', '1.2K подписчиков') — подпись просто
    игнорируется. Возвращает None, если число распознать не удалось.
    """
    if raw is None:
        return None
    text = raw.strip()
    if not text:
        return None

    for ch in _NBSP_CHARS:
        text = text.replace(ch, " ")

    match = re.match(r"^(\d[\d ,.]*)\s*([A-Za-zА-Яа-я]*)", text)
    if not match:
        return None

    num_part = match.group(1).strip()
    suffix = match.group(2).strip().lower()

    multiplier = 1.0
    if suffix.startswith("k") or suffix.startswith("к"):
        multiplier = 1_000.0
    elif suffix.startswith("m") or suffix.startswith("м"):
        multiplier = 1_000_000.0

    if multiplier != 1.0:
        # В сокращённой форме точка/запятая — десятичный разделитель одной группы цифр.
        try:
            value = float(num_part.replace(",", "."))
        except ValueError:
            return None
        return int(round(value * multiplier))

    # Целое число без сокращения: пробелы/запятые/точки — разделители разрядов, убираем их все.
    digits = re.sub(r"[ ,.]", "", num_part)
    if not digits.isdigit():
        return None
    return int(digits)


def _extract_bg_image_url(node: Node | None) -> str | None:
    """Достать URL картинки из инлайнового style="background-image:url(...)"."""
    if node is None:
        return None
    style = node.attributes.get("style")
    if not style:
        return None
    match = _BG_IMAGE_RE.search(style)
    return match.group(2) if match else None


def _parse_duration(text: str | None) -> float | None:
    """Разобрать длительность вида '0:14' или '1:02:33' в секунды."""
    if not text:
        return None
    text = text.strip()
    if not text:
        return None
    parts = text.split(":")
    try:
        parts_int = [int(p) for p in parts]
    except ValueError:
        return None
    seconds = 0
    for part in parts_int:
        seconds = seconds * 60 + part
    return float(seconds)


def _extract_followers(tree: HTMLParser) -> int | None:
    """Найти счётчик подписчиков среди .tgme_channel_info_counter (подписчики/фото/видео/ссылки)."""
    counters = tree.css(".tgme_channel_info_counter")
    for counter in counters:
        type_node = counter.css_first(".counter_type")
        value_node = counter.css_first(".counter_value")
        if type_node is None or value_node is None:
            continue
        label = type_node.text(strip=True).lower()
        if label in _SUBSCRIBER_LABELS:
            return _parse_human_count(value_node.text(strip=True))

    # Подпись не распознана (незнакомая локаль) — по устройству страницы
    # счётчик подписчиков всегда идёт первым в блоке .tgme_channel_info_counters.
    if counters:
        value_node = counters[0].css_first(".counter_value")
        if value_node is not None:
            return _parse_human_count(value_node.text(strip=True))
    return None


def _parse_post(node: Node) -> Post | None:
    """Разобрать один блок .tgme_widget_message в Post. При проблеме — вернуть None, не роняя весь сбор."""
    try:
        data_post = node.attributes.get("data-post")

        date_link = node.css_first(".tgme_widget_message_date")
        url = date_link.attributes.get("href") if date_link is not None else None
        if not url and data_post:
            url = f"https://t.me/{data_post}"
        if not url:
            # Без ссылки на пост нет надёжного идентификатора — пропускаем.
            return None

        post_id = data_post.rsplit("/", 1)[-1] if data_post else url.rsplit("/", 1)[-1]

        published_at = None
        time_node = node.css_first(".tgme_widget_message_date time")
        if time_node is not None:
            raw_dt = time_node.attributes.get("datetime")
            if raw_dt:
                try:
                    published_at = datetime.fromisoformat(raw_dt)
                except ValueError:
                    published_at = None

        text_node = node.css_first(".tgme_widget_message_text")
        caption = text_node.text(deep=True, strip=True) if text_node is not None else None
        caption = caption or None

        views_node = node.css_first(".tgme_widget_message_views")
        views = _parse_human_count(views_node.text(strip=True)) if views_node is not None else None

        video_node = node.css_first(".tgme_widget_message_video")
        is_video = video_node is not None
        video_url = video_node.attributes.get("src") if video_node is not None else None

        if is_video:
            thumbnail_url = _extract_bg_image_url(node.css_first(".tgme_widget_message_video_thumb"))
        else:
            thumbnail_url = _extract_bg_image_url(node.css_first(".tgme_widget_message_photo_wrap"))

        duration_sec = _parse_duration(
            node.css_first(".message_video_duration").text(strip=True)
            if node.css_first(".message_video_duration") is not None
            else None
        )

        return Post(
            id=post_id,
            url=url,
            caption=caption,
            likes=None,
            comments=None,
            views=views,
            published_at=published_at,
            is_video=is_video,
            duration_sec=duration_sec,
            is_short=None,
            thumbnail_url=thumbnail_url,
            video_url=video_url,
        )
    except Exception:  # noqa: BLE001 — один битый пост не должен ронять весь сбор
        logger.warning("Telegram: не удалось разобрать пост, пропускаю его", exc_info=True)
        return None


def _classify_html(html: str) -> FetchStatus:
    """Классифицировать HTML 200-го ответа: есть посты — OK, ни одного поста — BLOCKED."""
    tree = HTMLParser(html)
    if tree.css_first(".tgme_widget_message") is not None:
        return FetchStatus.OK
    return FetchStatus.BLOCKED


def _map_error_status(status_code: int) -> FetchStatus | None:
    """Сопоставить не-200 HTTP-статус со статусом сбора. None означает 'нужен разбор HTML'."""
    if status_code == 200:
        return None
    if status_code in (301, 302, 303, 307, 308, 404):
        return FetchStatus.NOT_FOUND
    if status_code == 429:
        return FetchStatus.RATE_LIMITED
    return FetchStatus.ERROR


def _empty_profile(ref: ProfileRef, status: FetchStatus, error: str | None = None) -> Profile:
    """Профиль-заглушка для случаев, когда контент недоступен (не найден / ошибка)."""
    return Profile(
        ref=ref,
        status=status,
        display_name=None,
        bio=None,
        followers=None,
        following=None,
        posts_count=None,
        is_verified=None,
        is_business=None,
        external_url=None,
        avatar_url=None,
        numeric_id=None,
        posts=[],
        fetched_at=datetime.now(timezone.utc),
        raw={},
        error=error,
    )


def _parse_profile(ref: ProfileRef, status: FetchStatus, html: str) -> Profile:
    """Собрать Profile из HTML страницы t.me/s/<канал>.

    Работает и для BLOCKED-страниц: там просто не найдётся ни одного поста,
    а часть полей шапки канала (название, описание, подписчики) может как
    присутствовать, так и отсутствовать — код на это не полагается.
    """
    tree = HTMLParser(html)

    title_node = tree.css_first(".tgme_channel_info_header_title")
    display_name = title_node.text(deep=True, strip=True) if title_node is not None else None
    display_name = display_name or None

    desc_node = tree.css_first(".tgme_channel_info_description")
    bio = desc_node.text(deep=True, strip=True) if desc_node is not None else None
    bio = bio or None

    followers = _extract_followers(tree)

    avatar_node = tree.css_first(".tgme_page_photo_image img")
    avatar_url = avatar_node.attributes.get("src") if avatar_node is not None else None

    header_node = tree.css_first(".tgme_channel_info_header")
    is_verified = (tree.css_first(".verified-icon") is not None) if header_node is not None else None

    posts: list[Post] = []
    for node in tree.css(".tgme_widget_message"):
        post = _parse_post(node)
        if post is not None:
            posts.append(post)

    return Profile(
        ref=ref,
        status=status,
        display_name=display_name,
        bio=bio,
        followers=followers,
        following=None,
        # Telegram не публикует общее число постов на странице веб-превью —
        # намеренно не подставляем сюда длину выборки последних ~20 постов.
        posts_count=None,
        is_verified=is_verified,
        is_business=None,
        external_url=None,
        avatar_url=avatar_url,
        numeric_id=None,
        posts=posts,
        fetched_at=datetime.now(timezone.utc),
        raw={},
        error=None,
    )


class TelegramCollector:
    """Коллектор данных Telegram на основе публичного веб-превью t.me/s/<канал>."""

    platform: Platform = Platform.TELEGRAM

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()

    def _fetch_page(self, handle: str) -> dict:
        """Получить {'status_code', 'html'} для t.me/s/<handle>, с кэшем/фикстурами.

        В режиме settings.use_fixtures сеть не используется вовсе — данные
        берутся только из fixtures/telegram/, отсутствие файла — ошибка
        (см. cache.FixtureNotFoundError), а не молчаливый уход в сеть.
        """
        cached = cache.get(_CACHE_NAMESPACE, handle, settings=self._settings)
        if cached is not None:
            return cached

        url = _BASE_URL.format(handle=handle)
        logger.debug("Telegram: запрашиваю %s", url)
        with httpx.Client(
            follow_redirects=False,
            timeout=self._settings.request_timeout,
            headers=_HEADERS,
        ) as client:
            response = client.get(url)

        payload = {"status_code": response.status_code, "html": response.text}
        # Транзиентный отказ (429/5xx) — состояние канала связи, а не факт
        # о канале: в кэш с TTL в днях он попадать не должен.
        if cache.is_transient(response.status_code):
            logger.warning(
                "Telegram ответил HTTP %s по @%s — временный отказ, в кэш не пишу",
                response.status_code,
                handle,
            )
        else:
            cache.set(_CACHE_NAMESPACE, handle, payload, settings=self._settings)
        time.sleep(random.uniform(_MIN_DELAY_SEC, _MAX_DELAY_SEC))
        return payload

    def exists(self, handle: str) -> tuple[bool, FetchStatus]:
        """Детерминированно проверить существование канала по HTTP-статусу без редиректов.

        200 с реальными постами → (True, OK); 200 без постов (приватный канал
        или канал без веб-превью) → (True, BLOCKED); 302/404 → (False, NOT_FOUND).
        """
        handle = _normalize_handle(handle)
        try:
            payload = self._fetch_page(handle)
        except httpx.HTTPError as exc:
            logger.warning("Telegram: сетевая ошибка при проверке %s: %s", handle, exc)
            return False, FetchStatus.ERROR

        error_status = _map_error_status(payload["status_code"])
        if error_status is not None:
            return False, error_status

        return True, _classify_html(payload["html"])

    def fetch(self, handle: str) -> Profile:
        """Получить полный профиль канала вместе с последними постами из веб-превью."""
        normalized = _normalize_handle(handle)
        ref = ProfileRef(
            platform=Platform.TELEGRAM,
            handle=normalized,
            url=f"https://t.me/{normalized}",
        )

        try:
            payload = self._fetch_page(normalized)
        except httpx.HTTPError as exc:
            logger.warning("Telegram: сетевая ошибка при загрузке %s: %s", normalized, exc)
            return _empty_profile(ref, FetchStatus.ERROR, error=str(exc))

        error_status = _map_error_status(payload["status_code"])
        if error_status is not None:
            return _empty_profile(ref, error_status, error=f"HTTP {payload['status_code']}")

        status = _classify_html(payload["html"])
        return _parse_profile(ref, status, payload["html"])

    def search(self, query: str, limit: int = 10) -> list[ProfileRef]:
        """У Telegram нет открытого API поиска каналов — честно отказываемся, а не изобретаем эндпоинт."""
        raise NotSupportedError(
            "Открытого API поиска каналов у Telegram нет (Bot API для этого не подходит, "
            "TGStat платный и требует российскую карту). Поиск кандидатов для Telegram "
            "выполняется через LLM-контур (генерация гипотез названий/тематик каналов), "
            "а каждая гипотеза затем детерминированно верифицируется через exists()/fetch() "
            "этого коллектора — так отсекаются выдуманные ИИ ники."
        )

    def similar(self, ref: ProfileRef, limit: int = 10) -> list[ProfileRef]:
        """Публичного аналога 'похожих каналов' у Telegram нет — честно отказываемся."""
        raise NotSupportedError(
            "У Telegram нет публичного механизма поиска похожих каналов. Похожие кандидаты "
            "ищутся тем же LLM-контуром, что и search(), с последующей верификацией "
            "через exists()/fetch() этого коллектора."
        )
