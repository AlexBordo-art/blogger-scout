"""Коллектор YouTube: бесплатные HTTP-проверки + YouTube Data API v3 напрямую через httpx.

Google-клиент (google-api-python-client) сознательно не используется — все вызовы
идут как обычные REST-запросы к https://www.googleapis.com/youtube/v3.

Экономия квоты — главное ограничение (суточный лимит 10 000 единиц):

- Сбор данных ИЗВЕСТНОГО канала стоит 3 единицы:
    1. channels.list (forHandle= или id=)      — 1 ед.
    2. playlistItems.list (uploads-плейлист)   — 1 ед.
    3. videos.list (до 50 id разом)            — 1 ед.
- search.list (поиск НОВЫХ каналов) стоит 100 единиц — тратится только в search().
- similar() прямого аналога в API не имеет — см. NotSupportedError ниже.

Две проверки не требуют ключа и не тратят квоту вообще (обычные HTTP-запросы
к youtube.com, не к Data API):

- exists(): GET https://www.youtube.com/@handle (или /channel/UCxxxx) —
  200, если канал существует, 404, если нет. Часть контура верификации
  кандидатов против выдуманных ИИ ников.
- Определение Shorts: GET https://www.youtube.com/shorts/{video_id} БЕЗ
  следования за редиректом — 200 для настоящего Shorts, 303 (редирект на
  /watch) для обычного видео. Порог по длительности — 180 секунд (YouTube
  поднял лимит Shorts с 60 до 180 сек 15.10.2024), не 60.
"""

from __future__ import annotations

import logging
import re
from datetime import datetime, timezone
from typing import Callable

import httpx

from .. import cache
from ..config import Settings, get_settings
from ..models import FetchStatus, Platform, Post, Profile, ProfileRef
from .base import NotSupportedError

logger = logging.getLogger(__name__)

API_BASE = "https://www.googleapis.com/youtube/v3"

# Порог классификации Shorts, секунды. С 15.10.2024 YouTube поднял лимит до 180 сек
# (раньше было 60) — легко ошибиться и взять старое значение.
SHORTS_THRESHOLD_SEC = 180.0

# Сколько первых видео (по порядку из ответа, подходящих по длительности) уточнять
# бесплатным HTTP-запросом к /shorts/{id}. Остальные классифицируются только по
# длительности — это эвристика, но без неё пришлось бы гонять HTTP на все 50 видео.
DEFAULT_SHORTS_VERIFY_SAMPLE = 10

# Стоимость вызовов YouTube Data API v3 в единицах квоты.
QUOTA_COST_CHANNELS_LIST = 1
QUOTA_COST_PLAYLIST_ITEMS_LIST = 1
QUOTA_COST_VIDEOS_LIST = 1
QUOTA_COST_SEARCH_LIST = 100

_USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/122.0 Safari/537.36"
)

# Настоящий channel id YouTube: 'UC' + 22 символа [A-Za-z0-9_-].
_CHANNEL_ID_RE = re.compile(r"^UC[A-Za-z0-9_-]{22}$", re.IGNORECASE)

_DURATION_RE = re.compile(
    r"^P"
    r"(?:(?P<days>\d+)D)?"
    r"(?:T"
    r"(?:(?P<hours>\d+)H)?"
    r"(?:(?P<minutes>\d+)M)?"
    r"(?:(?P<seconds>\d+(?:\.\d+)?)S)?"
    r")?$"
)


class YouTubeApiKeyMissingError(RuntimeError):
    """Операция требует ключ YouTube Data API (YOUTUBE_API_KEY), а он не задан в настройках."""


class YouTubeApiError(RuntimeError):
    """YouTube Data API вернул ошибку."""


class YouTubeQuotaExceededError(YouTubeApiError):
    """Превышена суточная квота YouTube Data API (10 000 единиц)."""


def _normalize_handle(raw: str) -> str:
    """Убрать '@' и пробелы по краям, не трогая регистр (channel id регистрозависим)."""
    return raw.strip().lstrip("@")


def _is_channel_id(handle: str) -> bool:
    """True, если строка похожа на channel id ('UCxxxxxxxxxxxxxxxxxxxxxxxx'), а не на handle."""
    return bool(_CHANNEL_ID_RE.match(handle))


def parse_iso8601_duration(value: str) -> float:
    """Разобрать длительность ISO 8601 (формат contentDetails.duration) в секунды.

    Без внешних библиотек — это единственное место в проекте, где нужен такой
    формат. Поддерживает дни/часы/минуты/секунды (включая дробные секунды) —
    для видео YouTube этого достаточно; годы/месяцы ISO 8601 в длительности
    видео не встречаются.

    Примеры: 'PT30S' -> 30.0, 'PT1M30S' -> 90.0, 'P1DT2H' -> 93600.0.
    """
    match = _DURATION_RE.match(value.strip())
    if not match or not any(match.groups()):
        raise ValueError(f"Не удалось разобрать длительность ISO 8601: {value!r}")
    parts = match.groupdict()
    days = int(parts["days"] or 0)
    hours = int(parts["hours"] or 0)
    minutes = int(parts["minutes"] or 0)
    seconds = float(parts["seconds"] or 0)
    return float(days * 86400 + hours * 3600 + minutes * 60) + seconds


def _pick_thumbnail(thumbnails: dict) -> str | None:
    """Выбрать лучшую доступную миниатюру из snippet.thumbnails."""
    for key in ("maxres", "standard", "high", "medium", "default"):
        entry = thumbnails.get(key)
        if entry and entry.get("url"):
            return entry["url"]
    return None


def _parse_datetime(value: str | None) -> datetime | None:
    """YouTube отдаёт RFC3339 с суффиксом 'Z' — fromisoformat его напрямую не понимает."""
    if not value:
        return None
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def _build_caption(title: str | None, description: str | None) -> str | None:
    """caption поста = заголовок + описание (см. задание)."""
    title = (title or "").strip()
    description = (description or "").strip()
    if title and description:
        return f"{title}\n\n{description}"
    return title or description or None


class YouTubeCollector:
    """Коллектор данных YouTube для интерфейса Collector (см. sources/base.py)."""

    platform: Platform = Platform.YOUTUBE

    def __init__(
        self,
        settings: Settings | None = None,
        client: httpx.Client | None = None,
        shorts_verify_sample: int = DEFAULT_SHORTS_VERIFY_SAMPLE,
    ) -> None:
        self._settings = settings or get_settings()
        self._client = client or httpx.Client(
            timeout=self._settings.request_timeout,
            headers={"User-Agent": _USER_AGENT},
        )
        self._shorts_verify_sample = shorts_verify_sample
        self.quota_used = 0

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "YouTubeCollector":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    # --- квота -------------------------------------------------------------

    def quota_report(self) -> str:
        """Строка для отчёта: сколько единиц квоты потрачено за сеанс работы коллектора."""
        return f"YouTube Data API: потрачено {self.quota_used} ед. квоты за сеанс"

    def _spend_quota(self, cost: int, reason: str) -> None:
        self.quota_used += cost
        if cost >= QUOTA_COST_SEARCH_LIST:
            logger.warning(
                "YouTube Data API: потрачено %d ед. квоты на %s — дорогой вызов, "
                "используйте экономно (всего %d ед. в сутки)",
                cost,
                reason,
                10_000,
            )
        else:
            logger.debug("YouTube Data API: потрачено %d ед. квоты на %s", cost, reason)

    # --- кэш -----------------------------------------------------------------

    def _cached(self, key: str, fetch: Callable[[], dict]) -> dict:
        """Прочитать из кэша/фикстуры, при промахе — вызвать fetch() и сохранить результат.

        В режиме settings.use_fixtures сеть не трогается вообще: либо фикстура
        есть и используется, либо cache.get() кидает FixtureNotFoundError.
        """
        cached_value = cache.get("youtube", key, self._settings)
        if cached_value is not None:
            return cached_value
        value = fetch()
        # Транзиентный отказ (429/5xx) не запоминаем: иначе разовый лимит
        # площадки залипал бы в кэше на CACHE_TTL_DAYS.
        if cache.is_transient(value.get("status_code")):
            logger.warning(
                "YouTube ответил HTTP %s по ключу %s — временный отказ, в кэш не пишу",
                value.get("status_code"),
                key,
            )
        else:
            cache.set("youtube", key, value, self._settings)
        return value

    # --- ключ API ------------------------------------------------------------

    def _require_api_key(self) -> str:
        if not self._settings.youtube_api_key:
            raise YouTubeApiKeyMissingError(
                "Не задан ключ YouTube Data API (YOUTUBE_API_KEY в .env). Эта операция "
                "требует ключ. Без ключа доступны только бесплатные проверки: exists() "
                "и определение Shorts через /shorts/{id}."
            )
        return self._settings.youtube_api_key

    def _api_request(self, path: str, params: dict[str, str]) -> httpx.Response:
        api_key = self._require_api_key()
        query = dict(params)
        query["key"] = api_key
        return self._client.get(f"{API_BASE}/{path}", params=query)

    def _raise_for_api_error(self, response: httpx.Response, context: str) -> None:
        if response.status_code == 200:
            return
        try:
            payload = response.json()
            message = payload.get("error", {}).get("message") or response.text[:300]
        except Exception:  # noqa: BLE001 — тело ответа может быть не-JSON
            message = response.text[:300]
        if response.status_code == 403 and "quota" in message.lower():
            raise YouTubeQuotaExceededError(
                f"Превышена суточная квота YouTube Data API при {context}: {message}"
            )
        raise YouTubeApiError(
            f"Ошибка YouTube Data API при {context} (HTTP {response.status_code}): {message}"
        )

    # --- URL канала ------------------------------------------------------------

    def _channel_url(self, handle: str) -> str:
        if _is_channel_id(handle):
            return f"https://www.youtube.com/channel/{handle}"
        return f"https://www.youtube.com/@{handle}"

    # --- exists(): бесплатная проверка, без ключа и без квоты -----------------

    def exists(self, handle: str) -> tuple[bool, FetchStatus]:
        """Проверить существование канала без ключа API и без расхода квоты.

        GET https://www.youtube.com/@handle (или /channel/UCxxxx для channel id):
        200 — канал существует, 404 — нет. Основа контура верификации кандидатов
        против выдуманных ИИ ников.
        """
        handle = _normalize_handle(handle)
        url = self._channel_url(handle)
        cache_key = f"exists:{handle}"

        try:
            payload = self._cached(cache_key, lambda: self._fetch_status(url, follow_redirects=True))
        except httpx.HTTPError as exc:
            logger.warning("Сетевая ошибка при проверке существования канала %r: %s", handle, exc)
            return False, FetchStatus.ERROR

        status_code = payload["status_code"]
        if status_code == 200:
            return True, FetchStatus.OK
        if status_code == 404:
            return False, FetchStatus.NOT_FOUND
        if status_code == 429:
            return False, FetchStatus.RATE_LIMITED
        return False, FetchStatus.ERROR

    def _fetch_status(self, url: str, *, follow_redirects: bool) -> dict:
        response = self._client.get(url, follow_redirects=follow_redirects)
        return {"status_code": response.status_code}

    # --- определение Shorts: бесплатная проверка, без ключа и без квоты -------

    def _check_is_shorts_url(self, video_id: str) -> bool:
        """Уточнить через /shorts/{id} (без следования за редиректом): 200 -> Shorts, 303 -> обычное видео."""
        cache_key = f"shorts_check:{video_id}"
        try:
            payload = self._cached(
                cache_key,
                lambda: self._fetch_status(
                    f"https://www.youtube.com/shorts/{video_id}", follow_redirects=False
                ),
            )
        except httpx.HTTPError as exc:
            logger.warning(
                "Не удалось подтвердить Shorts для видео %s (%s) — оставляю эвристику по длительности",
                video_id,
                exc,
            )
            return True
        return payload["status_code"] == 200

    def _classify_is_short(self, video_id: str, duration_sec: float | None, verified_count: int) -> bool | None:
        """Вернуть (is_short, потрачена_ли_HTTP-проверка)."""
        if duration_sec is None:
            return None
        if duration_sec > SHORTS_THRESHOLD_SEC:
            return False
        if verified_count < self._shorts_verify_sample:
            return self._check_is_shorts_url(video_id)
        # Видео за пределами выборки уточнения — эвристика по длительности.
        return True

    # --- fetch(): цепочка из 3 вызовов API v3, 3 единицы квоты -----------------

    def fetch(self, handle: str) -> Profile:
        """Получить полный профиль канала вместе с последними видео (до 50 шт.).

        Требует ключ API. Цепочка: channels.list -> playlistItems.list -> videos.list,
        итого 3 единицы квоты на канал (без пагинации — по заданию берём одну
        страницу до 50 видео).
        """
        self._require_api_key()
        handle = _normalize_handle(handle)
        ref = ProfileRef(platform=Platform.YOUTUBE, handle=handle, url=self._channel_url(handle))

        channel_payload = self._fetch_channel(handle)
        items = channel_payload.get("items") or []
        if not items:
            return Profile(
                ref=ref,
                status=FetchStatus.NOT_FOUND,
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
                fetched_at=datetime.now(timezone.utc),
                raw=channel_payload,
                error=f"Канал не найден по запросу к YouTube Data API: {handle!r}",
            )

        channel = items[0]
        snippet = channel.get("snippet", {}) or {}
        statistics = channel.get("statistics", {}) or {}
        content_details = channel.get("contentDetails", {}) or {}
        channel_id = channel.get("id")

        followers: int | None = None
        if not statistics.get("hiddenSubscriberCount"):
            subscriber_count = statistics.get("subscriberCount")
            if subscriber_count is not None:
                followers = int(subscriber_count)

        video_count_raw = statistics.get("videoCount")
        posts_count = int(video_count_raw) if video_count_raw is not None else None

        uploads_playlist_id = (content_details.get("relatedPlaylists") or {}).get("uploads")

        posts: list[Post] = []
        if uploads_playlist_id:
            video_ids = self._fetch_upload_video_ids(uploads_playlist_id)
            if video_ids:
                posts = self._fetch_videos(video_ids)

        return Profile(
            ref=ref,
            status=FetchStatus.OK,
            display_name=snippet.get("title"),
            bio=snippet.get("description") or None,
            followers=followers,
            following=None,  # у YouTube-канала нет понятия "подписки на кого-то"
            posts_count=posts_count,
            is_verified=None,  # YouTube Data API не отдаёт статус верификации канала
            is_business=None,  # и тип аккаунта тоже не отдаёт
            external_url=None,
            avatar_url=_pick_thumbnail(snippet.get("thumbnails") or {}),
            numeric_id=channel_id,
            posts=posts,
            fetched_at=datetime.now(timezone.utc),
            raw=channel_payload,
            error=None,
        )

    def _fetch_channel(self, handle: str) -> dict:
        if _is_channel_id(handle):
            params = {"part": "snippet,statistics,contentDetails", "id": handle}
            cache_key = f"channel:id:{handle}"
            log_ref = f"id={handle}"
        else:
            params = {"part": "snippet,statistics,contentDetails", "forHandle": f"@{handle}"}
            cache_key = f"channel:handle:{handle.lower()}"
            log_ref = f"forHandle=@{handle}"

        def do_fetch() -> dict:
            response = self._api_request("channels", params)
            self._spend_quota(QUOTA_COST_CHANNELS_LIST, f"channels.list({log_ref})")
            self._raise_for_api_error(response, f"получении канала ({log_ref})")
            return response.json()

        return self._cached(cache_key, do_fetch)

    def _fetch_upload_video_ids(self, playlist_id: str) -> list[str]:
        params = {"part": "contentDetails", "playlistId": playlist_id, "maxResults": "50"}
        cache_key = f"uploads:{playlist_id}"

        def do_fetch() -> dict:
            response = self._api_request("playlistItems", params)
            self._spend_quota(QUOTA_COST_PLAYLIST_ITEMS_LIST, f"playlistItems.list({playlist_id})")
            self._raise_for_api_error(response, f"получении списка загрузок плейлиста {playlist_id!r}")
            return response.json()

        payload = self._cached(cache_key, do_fetch)
        video_ids = []
        for item in payload.get("items", []):
            video_id = (item.get("contentDetails") or {}).get("videoId")
            if video_id:
                video_ids.append(video_id)
        return video_ids

    def _fetch_videos(self, video_ids: list[str]) -> list[Post]:
        params = {"part": "snippet,statistics,contentDetails", "id": ",".join(video_ids)}
        cache_key = f"videos:{'_'.join(video_ids)}"

        def do_fetch() -> dict:
            response = self._api_request("videos", params)
            self._spend_quota(QUOTA_COST_VIDEOS_LIST, f"videos.list({len(video_ids)} видео)")
            self._raise_for_api_error(response, "получении статистики видео")
            return response.json()

        payload = self._cached(cache_key, do_fetch)
        by_id = {item["id"]: item for item in payload.get("items", []) if "id" in item}

        posts: list[Post] = []
        verified_count = 0
        for video_id in video_ids:
            item = by_id.get(video_id)
            if item is None:
                # Видео могло быть удалено/сделано приватным между playlistItems и videos.
                continue

            snippet = item.get("snippet", {}) or {}
            statistics = item.get("statistics", {}) or {}
            content_details = item.get("contentDetails", {}) or {}

            duration_raw = content_details.get("duration")
            duration_sec = parse_iso8601_duration(duration_raw) if duration_raw else None

            is_short = self._classify_is_short(video_id, duration_sec, verified_count)
            if duration_sec is not None and duration_sec <= SHORTS_THRESHOLD_SEC:
                verified_count += 1

            url = (
                f"https://www.youtube.com/shorts/{video_id}"
                if is_short
                else f"https://www.youtube.com/watch?v={video_id}"
            )

            likes_raw = statistics.get("likeCount")
            comments_raw = statistics.get("commentCount")
            views_raw = statistics.get("viewCount")

            posts.append(
                Post(
                    id=video_id,
                    url=url,
                    caption=_build_caption(snippet.get("title"), snippet.get("description")),
                    likes=int(likes_raw) if likes_raw is not None else None,
                    comments=int(comments_raw) if comments_raw is not None else None,
                    views=int(views_raw) if views_raw is not None else None,
                    published_at=_parse_datetime(snippet.get("publishedAt")),
                    is_video=True,
                    duration_sec=duration_sec,
                    is_short=is_short,
                    thumbnail_url=_pick_thumbnail(snippet.get("thumbnails") or {}),
                    video_url=None,  # прямого файла видео YouTube Data API не отдаёт
                )
            )
        return posts

    # --- search(): 100 единиц квоты за вызов — только для поиска новых каналов --

    def search(self, query: str, limit: int = 10) -> list[ProfileRef]:
        """Найти каналы по текстовому запросу через search.list (100 ед. квоты за вызов).

        Постфильтрация по подписчикам и т.п. — забота вызывающего кода, API так
        фильтровать не умеет.
        """
        self._require_api_key()
        max_results = max(1, min(limit, 50))
        params = {
            "part": "snippet",
            "type": "channel",
            "q": query,
            "maxResults": str(max_results),
        }
        cache_key = f"search:{query.lower()}:{max_results}"

        def do_fetch() -> dict:
            response = self._api_request("search", params)
            self._spend_quota(QUOTA_COST_SEARCH_LIST, f"search.list(q={query!r})")
            self._raise_for_api_error(response, f"поиске каналов по запросу {query!r}")
            return response.json()

        payload = self._cached(cache_key, do_fetch)

        refs: list[ProfileRef] = []
        for item in payload.get("items", []):
            channel_id = (item.get("id") or {}).get("channelId")
            if not channel_id:
                continue
            refs.append(
                ProfileRef(
                    platform=Platform.YOUTUBE,
                    handle=channel_id,
                    url=f"https://www.youtube.com/channel/{channel_id}",
                )
            )
        return refs[:limit]

    # --- similar(): у YouTube Data API нет прямого аналога ----------------------

    def similar(self, ref: ProfileRef, limit: int = 10) -> list[ProfileRef]:
        raise NotSupportedError(
            "YouTube Data API v3 не предоставляет метод поиска похожих каналов "
            "(в отличие, например, от рекомендаций на самом сайте). Используйте "
            "search() с ключевыми словами из портрета блогера (тематика, ниша, "
            "характерные фразы) вместо прямого поиска 'похожих каналов'."
        )
