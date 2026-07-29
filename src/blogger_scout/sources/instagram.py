"""Коллектор данных Instagram.

Использует приватный, но публично доступный (без авторизации) эндпоинт
``web_profile_info`` — тем же способом им пользуется сам instagram.com при
первой отрисовке страницы профиля. Куки не нужны, но частота запросов
довольно быстро ограничивается Meta, поэтому:

* каждый ответ кэшируется через ``cache.get``/``cache.set``
  (namespace ``instagram``, ключ — нормализованный ник);
* перед каждым сетевым запросом, кроме самого первого в процессе,
  выдерживается случайная пауза из настроек ``ig_min_delay_sec``..``ig_max_delay_sec``.

Эндпоинт похожих аккаунтов (``discover/chaining``) анонимно отдаёт 401 —
для него нужна авторизованная сессия браузера, см. ``similar()``.
"""

from __future__ import annotations

import json
import logging
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx

from .. import cache
from ..config import Settings, get_settings
from ..models import FetchStatus, Platform, Post, Profile, ProfileRef
from .base import NotSupportedError

logger = logging.getLogger(__name__)

# --- Константы эндпоинтов и заголовков --------------------------------------

_WEB_PROFILE_INFO_URL = "https://www.instagram.com/api/v1/users/web_profile_info/"
_CHAINING_URL = "https://www.instagram.com/api/v1/discover/chaining/"
_IG_APP_ID = "936619743392459"
_CACHE_NAMESPACE = "instagram"

_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
)

# Усечённый набор заголовков (только app-id + UA) для фильтров Meta — маркер бота:
# браузер с таким User-Agent обязан прислать Client Hints и sec-fetch-*. Набор ниже
# повторяет то, что реально отправляет Chrome при запросе web_profile_info со страницы
# профиля. Referer подставляется на запрос, он зависит от ника.
_HEADERS = {
    "x-ig-app-id": _IG_APP_ID,
    "x-asbd-id": "198387",
    "x-ig-www-claim": "0",
    "User-Agent": _USER_AGENT,
    "Accept": "*/*",
    "Accept-Language": "en-US,en;q=0.9",
    "sec-ch-ua": '"Chromium";v="124", "Google Chrome";v="124", "Not-A.Brand";v="99"',
    "sec-ch-ua-mobile": "?0",
    "sec-ch-ua-platform": '"Windows"',
    "sec-fetch-dest": "empty",
    "sec-fetch-mode": "cors",
    "sec-fetch-site": "same-origin",
}

# Ключи data.user, которые не тащим в Profile.raw: список постов уже разобран
# отдельно в Profile.posts, а остальные — тяжёлые вложенности не по делу.
_RAW_DROP_KEYS = {
    "edge_owner_to_timeline_media",
    "edge_felix_video_timeline",
    "edge_saved_media",
    "edge_media_collections",
    "edge_related_profiles",
}

# Модуль-level флаг: пауза не нужна перед самым первым сетевым запросом за
# процесс. Намеренно на уровне модуля, а не инстанса — фабрика get_collector()
# создаёт новый InstagramCollector на каждый вызов, инстанс-флаг не выжил бы.
_first_request_done = False


def _throttle(settings: Settings) -> None:
    """Выдержать случайную паузу перед сетевым запросом (кроме самого первого за процесс)."""
    global _first_request_done
    if _first_request_done:
        delay = random.uniform(settings.ig_min_delay_sec, settings.ig_max_delay_sec)
        if delay > 0:
            time.sleep(delay)
    _first_request_done = True


def _normalize_handle(handle: str) -> str:
    """Та же нормализация, что и в ProfileRef: без '@', без слэшей, в нижнем регистре."""
    return handle.strip().lstrip("@").strip("/").lower()


def _dig(data: dict | None, *keys: str):
    """Достать вложенное значение по цепочке ключей, не падая на None/не-dict по пути."""
    current = data
    for key in keys:
        if not isinstance(current, dict):
            return None
        current = current.get(key)
    return current


def _extract_user(body: dict | None) -> dict | None:
    """Достать data.user из тела ответа, если он там есть и непустой."""
    user = _dig(body, "data", "user")
    if not isinstance(user, dict) or not user:
        return None
    return user


def _trim_raw_user(user: dict) -> dict:
    """Убрать из сырого JSON профиля тяжёлые вложенности (посты уже разобраны отдельно)."""
    return {key: value for key, value in user.items() if key not in _RAW_DROP_KEYS}


_UNSET = object()


class InstagramCollector:
    """Коллектор Instagram поверх эндпоинта web_profile_info.

    По умолчанию ходит анонимно. Если задан settings.ig_session_path и файл
    сессии валиден, запросы профиля идут авторизованно: Meta лимитирует
    анонимные обращения к web_profile_info заметно жёстче, а на объёме
    эталонной таблицы анонимный режим упирается в сплошные HTTP 429.
    """

    platform: Platform = Platform.INSTAGRAM

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        # Ленивый кэш кук сессии: _UNSET — ещё не читали, None — сессии нет.
        self._session_cookies: dict[str, str] | None | object = _UNSET

    # --- Публичный интерфейс Collector --------------------------------------

    def exists(self, handle: str) -> tuple[bool, FetchStatus]:
        """Детерминированно проверить существование аккаунта, без обращения к LLM.

        PLATFORM_ERROR (HTTP 400 про удалённый ассет) значит «аккаунт скорее
        всего есть, но метрики недоступны» -> (True, PLATFORM_ERROR).
        BLOCKED значит «не удалось проверить» -> (False, BLOCKED), а не
        «аккаунта не существует».
        """
        norm = _normalize_handle(handle)
        raw = self._fetch_raw(norm)
        status = self._classify(raw)

        if status is FetchStatus.OK:
            return True, FetchStatus.OK
        if status is FetchStatus.PLATFORM_ERROR:
            return True, FetchStatus.PLATFORM_ERROR
        if status is FetchStatus.NOT_FOUND:
            return False, FetchStatus.NOT_FOUND
        if status is FetchStatus.BLOCKED:
            return False, FetchStatus.BLOCKED
        return False, FetchStatus.ERROR

    def fetch(self, handle: str) -> Profile:
        """Получить полный профиль вместе с последними постами."""
        norm = _normalize_handle(handle)
        ref = ProfileRef(platform=Platform.INSTAGRAM, handle=norm, url=f"https://instagram.com/{norm}")
        raw = self._fetch_raw(norm)
        status = self._classify(raw)
        now = datetime.now(timezone.utc)

        if status is FetchStatus.OK:
            user = _extract_user(raw.get("json"))
            if user is None:
                # Не должно происходить: _classify(OK) уже проверила непустой
                # data.user. Подстраховка на случай рассинхронизации логики.
                return self._empty_profile(
                    ref, FetchStatus.ERROR, "Внутренняя ошибка разбора ответа Instagram", now
                )
            return self._profile_from_user(ref, user, now)

        return self._empty_profile(ref, status, self._error_message(status, raw), now)

    def search(self, query: str, limit: int = 10) -> list[ProfileRef]:
        """Поиск по Instagram не поддерживается напрямую — нет стабильного анонимного эндпоинта."""
        raise NotSupportedError(
            "Поиск по Instagram не реализован детерминированно: у Meta нет стабильного "
            "анонимного эндпоинта полнотекстового поиска/поиска по хэштегам. Кандидатов для "
            "Instagram нужно искать через LLM-контур (генерация гипотез никнеймов с проверкой "
            "через exists()) и через chaining похожих аккаунтов — см. InstagramCollector.similar()."
        )

    def similar(self, ref: ProfileRef, limit: int = 10) -> list[ProfileRef]:
        """Похожие аккаунты через discover/chaining. Анонимно этот эндпоинт отдаёт HTTP 401.

        Требует файл сессии по пути settings.ig_session_path — JSON в формате
        Playwright storage_state (или просто список кук) с sessionid,
        csrftoken и ds_user_id. Если файла нет — NotSupportedError. Саму
        авторизацию через браузер этот метод не делает.
        """
        session_path_str = self.settings.ig_session_path
        if not session_path_str:
            raise NotSupportedError(
                "similar() для Instagram требует авторизованной сессии: анонимно "
                "discover/chaining отдаёт HTTP 401. Укажите путь к файлу сессии в "
                "settings.ig_session_path (JSON storage_state из Playwright с куками "
                "sessionid/csrftoken/ds_user_id)."
            )
        session_path = Path(session_path_str)
        if not session_path.exists():
            raise NotSupportedError(
                f"Файл сессии Instagram не найден: {session_path}. "
                "similar() недоступен без авторизованной сессии."
            )

        norm = _normalize_handle(ref.handle)
        raw = self._fetch_raw(norm)
        user = _extract_user(raw.get("json")) if not raw.get("is_html") else None
        numeric_id = user.get("id") if user else None
        if numeric_id is None:
            raise NotSupportedError(
                f"Не удалось определить numeric_id для @{norm} — chaining требует его, "
                "а профиль не найден или запрос был заблокирован."
            )

        cookies = self._load_session_cookies(session_path)

        _throttle(self.settings)
        headers = dict(_HEADERS)
        csrftoken = cookies.get("csrftoken")
        if csrftoken:
            headers["x-csrftoken"] = csrftoken

        try:
            response = httpx.get(
                _CHAINING_URL,
                params={"target_id": str(numeric_id)},
                headers=headers,
                cookies=cookies,
                timeout=self.settings.request_timeout,
                follow_redirects=True,
            )
        except httpx.HTTPError as exc:
            raise NotSupportedError(f"Не удалось получить похожих через chaining: {exc}") from exc

        if response.status_code != 200:
            raise NotSupportedError(
                f"discover/chaining вернул HTTP {response.status_code} — сессия недействительна "
                "или устарела, нужна повторная авторизация через браузер."
            )

        try:
            body = response.json()
        except ValueError as exc:
            raise NotSupportedError(
                "discover/chaining вернул не-JSON ответ — сессия недействительна."
            ) from exc

        users = body.get("users", []) if isinstance(body, dict) else []
        refs: list[ProfileRef] = []
        for item in users[:limit]:
            username = _dig(item, "user", "username")
            if not username:
                continue
            norm_username = _normalize_handle(username)
            refs.append(
                ProfileRef(
                    platform=Platform.INSTAGRAM,
                    handle=norm_username,
                    url=f"https://instagram.com/{norm_username}",
                )
            )
        return refs

    # --- Внутренняя механика -------------------------------------------------

    def _fetch_raw(self, handle: str) -> dict:
        """Получить сырой ответ для нормализованного ника, с кэшем.

        Формат словаря: {"status_code": int|None, "json": dict|None,
        "is_html": bool, "network_error": str|None} — именно в этом виде
        значение уходит в cache.set()/читается из фикстур. Источник данных —
        либо прямой запрос к web_profile_info (_fetch_raw_direct), либо, если
        задан settings.apify_token, Apify (_fetch_raw_via_apify) — см. её
        докстринг о том, почему это ветка, а не отдельный Collector. Кэш и
        решение о том, можно ли кэшировать ответ, общие для обоих источников.
        """
        cached = cache.get(_CACHE_NAMESPACE, handle, self.settings)
        if cached is not None:
            return cached

        if self.settings.apify_token:
            result = self._fetch_raw_via_apify(handle)
        else:
            result = self._fetch_raw_direct(handle)

        # Сетевые сбои не кэшируем — не воспроизводимы детерминированно (тот же
        # принцип для обоих источников: ошибка Apify так же случайна, как обрыв
        # соединения с instagram.com). Троттлинг/стена авторизации (401/429 и
        # прочие транзиентные статусы, см. cache.TRANSIENT_STATUS_CODES) — тоже
        # не факт об аккаунте, а состояние канала связи в момент запроса:
        # запоминать их на CACHE_TTL_DAYS нельзя, иначе один затроттленный
        # прогон отравляет все следующие.
        if result.get("network_error"):
            logger.warning(
                "Сетевая ошибка при запросе профиля @%s — не кэширую: %s",
                handle,
                result["network_error"],
            )
        elif cache.is_transient(result.get("status_code")):
            logger.warning(
                "Instagram ответил HTTP %s по @%s — временный отказ, в кэш не пишу",
                result.get("status_code"),
                handle,
            )
        else:
            cache.set(_CACHE_NAMESPACE, handle, result, self.settings)
        return result

    def _fetch_raw_direct(self, handle: str) -> dict:
        """Прямой запрос к web_profile_info — прежний путь, без изменений в логике.

        Кэш здесь больше не пишет — решение о кэшировании централизовано в
        _fetch_raw(), общее для прямого запроса и запроса через Apify.
        """
        _throttle(self.settings)

        cookies = self._optional_session_cookies()
        headers = dict(_HEADERS)
        headers["Referer"] = f"https://www.instagram.com/{handle}/"
        if cookies:
            headers["x-csrftoken"] = cookies["csrftoken"]

        # Дата-центровые IP Meta режет по репутации подсети независимо от заголовков
        # и авторизации: HTTP 429 приходит с WAF до проверки кук. Единственное, что
        # это снимает — выход через резидентный адрес, отсюда настраиваемый прокси.
        request_kwargs: dict[str, object] = {}
        if self.settings.ig_proxy_url:
            request_kwargs["proxy"] = self.settings.ig_proxy_url

        try:
            response = httpx.get(
                _WEB_PROFILE_INFO_URL,
                params={"username": handle},
                headers=headers,
                cookies=cookies or None,
                timeout=self.settings.request_timeout,
                follow_redirects=True,
                **request_kwargs,
            )
        except httpx.HTTPError as exc:
            return {"status_code": None, "json": None, "is_html": False, "network_error": str(exc)}

        content_type = response.headers.get("content-type", "")
        body_text = response.text
        is_html = "text/html" in content_type or body_text.lstrip().lower().startswith(
            ("<!doctype html", "<html")
        )

        parsed_json = None
        if not is_html:
            try:
                parsed_json = response.json()
            except ValueError:
                parsed_json = None

        return {
            "status_code": response.status_code,
            "json": parsed_json,
            "is_html": is_html,
            "network_error": None,
        }

    def _fetch_raw_via_apify(self, handle: str) -> dict:
        """Тот же профиль, но через Apify (apify/instagram-profile-scraper) — без единого
        запроса к instagram.com. Используется только когда задан
        settings.apify_token (см. config.py) — иначе поведение не отличается
        от прежнего ни на шаг (см. _fetch_raw).

        Дергается по одному нику за раз, потому что интерфейс Collector
        (sources/base.py) синхронный и поштучный — exists()/fetch() в
        verify.py вызываются на каждого кандидата отдельно, батчевать здесь
        нечем. Это самый частый путь для НОВЫХ кандидатов от LLM во время
        discovery — их ники заранее не известны, поэтому batch-прогрев кэша
        (scripts/warm_ig_cache_apify.py) для них не подходит: тот скрипт
        экономит бюджет именно там, где список ников известен заранее
        (эталоны из seed-таблицы для шага портрета).

        Throttle (_throttle) здесь намеренно не вызывается: пауза в
        instagram.py защищает НАШ IP от WAF Meta, а Apify ходит через свои
        резидентные прокси — придерживать локальные запросы к api.apify.com
        незачем.
        """
        from .apify_instagram import ApifyBatchError, fetch_profiles_batch, normalize_item

        try:
            items = fetch_profiles_batch([handle], self.settings.apify_token)
        except ApifyBatchError as exc:
            return {"status_code": None, "json": None, "is_html": False, "network_error": str(exc)}

        item = next(
            (
                candidate
                for candidate in items
                if isinstance(candidate, dict)
                and str(candidate.get("username", "")).strip().lower() == handle
            ),
            None,
        )
        return normalize_item(item)

    @staticmethod
    def _classify(raw: dict) -> FetchStatus:
        """Классифицировать сырой ответ web_profile_info в FetchStatus."""
        if raw.get("network_error"):
            return FetchStatus.ERROR

        status_code = raw.get("status_code")

        if status_code == 404:
            return FetchStatus.NOT_FOUND
        if status_code == 400:
            # HTTP 400 с "asset ... has been deleted" — поломка на стороне Meta
            # на отдельных бизнес-категориях, не наш лимит и не отсутствие аккаунта.
            return FetchStatus.PLATFORM_ERROR
        if status_code in (401, 429):
            return FetchStatus.BLOCKED
        if status_code == 200:
            if raw.get("is_html"):
                return FetchStatus.BLOCKED
            user = _extract_user(raw.get("json"))
            if user is not None:
                return FetchStatus.OK
            # JSON пришёл, но data.user пуст/отсутствует — не можем надёжно
            # отличить несуществующий аккаунт от скрытого ограничения,
            # консервативно считаем, что нас ограничили.
            return FetchStatus.BLOCKED
        return FetchStatus.ERROR

    @staticmethod
    def _error_message(status: FetchStatus, raw: dict) -> str:
        if status is FetchStatus.NOT_FOUND:
            return "Аккаунт не найден (HTTP 404)"
        if status is FetchStatus.PLATFORM_ERROR:
            message = _dig(raw, "json", "message") or "нет деталей"
            return f"Instagram вернул HTTP 400 (поломка на стороне Meta, не наш лимит): {message}"
        if status is FetchStatus.BLOCKED:
            if raw.get("is_html"):
                return "Вместо JSON пришла HTML-страница — похоже, нас ограничили по частоте запросов"
            status_code = raw.get("status_code")
            if status_code in (401, 429):
                return f"Доступ ограничен Instagram (HTTP {status_code}), нужен повтор позже"
            return "Получен JSON без данных профиля — похоже, нас ограничили"
        network_error = raw.get("network_error")
        if network_error:
            return f"Сетевая ошибка при запросе профиля: {network_error}"
        return f"Неожиданный ответ Instagram: HTTP {raw.get('status_code')}"

    @staticmethod
    def _empty_profile(ref: ProfileRef, status: FetchStatus, error: str, now: datetime) -> Profile:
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
            fetched_at=now,
            raw={},
            error=error,
        )

    @staticmethod
    def _profile_from_user(ref: ProfileRef, user: dict, now: datetime) -> Profile:
        posts: list[Post] = []
        edges = _dig(user, "edge_owner_to_timeline_media", "edges")
        if isinstance(edges, list):
            for edge in edges:
                node = edge.get("node") if isinstance(edge, dict) else None
                if isinstance(node, dict):
                    posts.append(InstagramCollector._post_from_node(node))

        posts_count = _dig(user, "edge_owner_to_timeline_media", "count")
        if not isinstance(posts_count, int):
            posts_count = len(posts) if posts else None

        numeric_id = user.get("id")
        avatar_url = user.get("profile_pic_url_hd") or user.get("profile_pic_url")

        return Profile(
            ref=ref,
            status=FetchStatus.OK,
            display_name=user.get("full_name") or None,
            bio=user.get("biography") or None,
            followers=_dig(user, "edge_followed_by", "count"),
            following=_dig(user, "edge_follow", "count"),
            posts_count=posts_count,
            is_verified=user.get("is_verified"),
            is_business=user.get("is_business_account"),
            external_url=user.get("external_url") or None,
            avatar_url=avatar_url,
            numeric_id=str(numeric_id) if numeric_id is not None else None,
            posts=posts,
            fetched_at=now,
            raw=_trim_raw_user(user),
            error=None,
        )

    @staticmethod
    def _post_from_node(node: dict) -> Post:
        shortcode = node.get("shortcode")
        post_id = str(node.get("id")) if node.get("id") is not None else (shortcode or "")

        caption = None
        caption_edges = _dig(node, "edge_media_to_caption", "edges")
        if isinstance(caption_edges, list) and caption_edges:
            first = caption_edges[0]
            caption = _dig(first, "node", "text") if isinstance(first, dict) else None

        likes = _dig(node, "edge_liked_by", "count")
        if likes is None:
            likes = _dig(node, "edge_media_preview_like", "count")

        comments = _dig(node, "edge_media_to_comment", "count")

        is_video = bool(node.get("is_video"))

        duration_raw = node.get("video_duration")
        duration_sec = float(duration_raw) if isinstance(duration_raw, (int, float)) else None

        # Просмотры видео в этом эндпоинте часто приходят нулями/отсутствуют —
        # такие значения недостоверны, отдаём None, а не врущий 0.
        views_raw = node.get("video_view_count")
        views = int(views_raw) if isinstance(views_raw, (int, float)) and views_raw > 0 else None

        taken_at = node.get("taken_at_timestamp")
        published_at = (
            datetime.fromtimestamp(taken_at, tz=timezone.utc)
            if isinstance(taken_at, (int, float))
            else None
        )

        is_short = is_video and duration_sec is not None and duration_sec <= 180

        url = f"https://www.instagram.com/p/{shortcode}/" if shortcode else ""

        return Post(
            id=post_id,
            url=url,
            caption=caption,
            likes=likes,
            comments=comments,
            views=views,
            published_at=published_at,
            is_video=is_video,
            duration_sec=duration_sec,
            is_short=is_short,
            thumbnail_url=node.get("display_url"),
            video_url=None,  # прямой ссылки на видео этот эндпоинт не отдаёт
        )

    def _optional_session_cookies(self) -> dict[str, str] | None:
        """Куки сессии для обычных запросов профиля — или None, если их нет.

        В отличие от similar(), где сессия обязательна, здесь отсутствие или
        порча файла сессии не считается ошибкой: запрос просто уходит
        анонимно, как и раньше. Файл читается один раз на экземпляр.
        """
        if self._session_cookies is not _UNSET:
            return self._session_cookies  # type: ignore[return-value]

        self._session_cookies = None
        session_path_str = self.settings.ig_session_path
        if session_path_str:
            session_path = Path(session_path_str)
            if session_path.exists():
                try:
                    self._session_cookies = self._load_session_cookies(session_path)
                except NotSupportedError as exc:
                    logger.warning(
                        "Файл сессии Instagram непригоден (%s) — запросы профиля "
                        "уходят анонимно, лимиты будут жёстче",
                        exc,
                    )
            else:
                logger.warning(
                    "Файл сессии Instagram не найден: %s — запросы профиля уходят анонимно",
                    session_path,
                )
        return self._session_cookies  # type: ignore[return-value]

    @staticmethod
    def _load_session_cookies(path: Path) -> dict[str, str]:
        """Достать sessionid/csrftoken/ds_user_id из файла сессии (storage_state Playwright)."""
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise NotSupportedError(f"Не удалось прочитать файл сессии {path}: {exc}") from exc

        if isinstance(payload, dict):
            raw_cookies = payload.get("cookies", [])
        elif isinstance(payload, list):
            raw_cookies = payload
        else:
            raw_cookies = []

        wanted = {"sessionid", "csrftoken", "ds_user_id"}
        cookies: dict[str, str] = {}
        for item in raw_cookies:
            if not isinstance(item, dict):
                continue
            name = item.get("name")
            value = item.get("value")
            if name in wanted and value is not None:
                cookies[str(name)] = str(value)

        missing = wanted - cookies.keys()
        if missing:
            raise NotSupportedError(
                f"В файле сессии {path} не хватает кук: {', '.join(sorted(missing))}. "
                "Нужны sessionid, csrftoken и ds_user_id из авторизованного браузера."
            )
        return cookies
