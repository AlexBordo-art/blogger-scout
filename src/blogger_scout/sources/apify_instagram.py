"""Альтернативный транспорт данных Instagram через Apify (apify/instagram-profile-scraper).

Зачем: прямые запросы к ``web_profile_info`` с сервера отдают HTTP 429 ещё до
проверки авторизации — это WAF Meta по репутации подсети дата-центра, не
зависит от заголовков/кук/паузы между запросами. Apify ходит на Instagram
через собственные резидентные прокси, наш заблокированный IP в запросе не
участвует.

Этот модуль НЕ добавляет новый способ проверки/фетча в ``InstagramCollector`` —
он только переводит батч-ответ Apify в СЫРОЙ формат, который уже понимает
``instagram.py``: ``{"status_code", "json", "is_html", "network_error"}``,
тот самый, что кладётся в файловый кэш (``cache.py``, namespace "instagram").
Дальше кэш читает обычный ``InstagramCollector._fetch_raw()`` без единой
строки изменений — вся классификация (``_classify``), разбор профиля
(``_profile_from_user``) и постов (``_post_from_node``) переиспользуются как
есть. Практическая раскладка по коду — ``scripts/warm_ig_cache_apify.py``.

Формат ответа Apify выяснен пробным вызовом (не по документации, там он не
описан), позже подтверждён батчем по всем 32 эталонам из seed.json (25 живых
профилей, 7 с error="not_found", ни одной другой ошибки):

* ``error: "not_found"`` — ровно 4 ключа в ответе: ``username``, ``url``,
  ``error``, ``errorDescription`` (``"Post does not exist"``). Это НЕ
  утверждение, что человека не существует — ник мог быть переименован,
  аккаунт удалён или заблокирован Meta. Технически для проверки кандидата
  это всё равно означает одно: связаться по этому нику нельзя, поэтому
  единственный ПОДТВЕРЖДЁННЫЙ маркер такого исхода превращается в HTTP 404
  (``FetchStatus.NOT_FOUND`` — та же семантика, что и у 404 от самого
  Instagram в instagram.py, тоже не буквально "человека никогда не было").
  Любое другое значение ``error``, а также ник, вообще отсутствующий в
  ответе, или пустой/подозрительно скудный объект — это "не удалось
  проверить" (тот же путь, что и BLOCKED в instagram.py), а НЕ подтверждение
  недоступности. Цена ошибки в эту сторону асимметрична: ложный NOT_FOUND
  безвозвратно топит валидного кандидата, ложный BLOCKED просто откладывает
  проверку — поэтому при любой неопределённости код склоняется к BLOCKED;
* живой профиль — 21-25 ключей, среди них ``username``, ``fullName``,
  ``biography``, ``followersCount``, ``followsCount``, ``postsCount``,
  ``private``, ``verified``, ``isBusinessAccount``, ``externalUrl``,
  ``profilePicUrl``, ``profilePicUrlHD``, ``id``, ``latestPosts``,
  ``relatedProfiles`` (не всегда присутствует и не всегда непустой).
"""

from __future__ import annotations

from datetime import datetime

import httpx

_ACTOR = "apify~instagram-profile-scraper"
_RUN_SYNC_URL = f"https://api.apify.com/v2/acts/{_ACTOR}/run-sync-get-dataset-items"

# Синхронный запуск актора Apify может ждать обход прокси на каждый ник в
# батче — таймаут HTTP-запроса должен быть заметно больше обычного
# settings.request_timeout (тот рассчитан на прямой запрос к instagram.com).
DEFAULT_BATCH_TIMEOUT_SEC = 180.0

# Единственный подтверждённый маркер того, что профиль по этому нику не
# открывается (переименован/удалён/заблокирован — не различаем), см. докстринг модуля.
_NOT_FOUND_ERROR_MARKER = "not_found"

# Ключи Apify-ответа, по которым отличаем "похоже на настоящий профиль" от
# скудного/бракованного объекта. Если ни одного из них нет — не доверяем.
_PROFILE_SIGNAL_KEYS = ("followersCount", "followsCount", "private", "verified", "postsCount")


class ApifyBatchError(RuntimeError):
    """Весь батч-вызов Apify не удался: сеть, таймаут, авторизация, баланс, неожиданный формат.

    Ничего про отдельные ники не говорит — вызывающий код (скрипт прогрева)
    обязан НЕ писать в кэш ничего в ответ на это исключение: молчаливая
    порча уже накопленного кэша хуже, чем прерванный прогрев с понятной
    ошибкой на экране.
    """


def fetch_profiles_batch(
    usernames: list[str],
    token: str,
    *,
    timeout: float = DEFAULT_BATCH_TIMEOUT_SEC,
    client: httpx.Client | None = None,
) -> list[dict]:
    """Один синхронный батч-вызов apify/instagram-profile-scraper.

    Возвращает сырой список объектов Apify (по одному на ник, порядок не
    гарантирован — сопоставлять нужно по полю "username", см. match_items_to_handles).
    Кидает ApifyBatchError на любой сбой уровня самого HTTP-вызова: сеть,
    таймаут, не-2xx статус, тело не JSON-массив. Токен уходит в заголовке
    Authorization, а не в URL — не попадает в логи прокси/веб-сервера.
    """
    if not usernames:
        return []

    owns_client = client is None
    http_client = client or httpx.Client()
    try:
        try:
            response = http_client.post(
                _RUN_SYNC_URL,
                json={"usernames": usernames, "includeAboutSection": True},
                headers={
                    "Authorization": f"Bearer {token}",
                    "Content-Type": "application/json",
                },
                timeout=timeout,
            )
        except httpx.HTTPError as exc:
            raise ApifyBatchError(f"Сетевая ошибка при вызове Apify: {exc}") from exc

        # Apify отдаёт HTTP 201 на успешный синхронный запуск, а не 200 —
        # поэтому проверяем весь диапазон 2xx, а не только response.status_code == 200.
        if not (200 <= response.status_code < 300):
            snippet = response.text[:500]
            raise ApifyBatchError(
                f"Apify вернул HTTP {response.status_code}: {snippet or '(пустое тело)'}"
            )

        try:
            body = response.json()
        except ValueError as exc:
            raise ApifyBatchError(f"Apify вернул не-JSON тело ответа: {exc}") from exc

        if not isinstance(body, list):
            raise ApifyBatchError(
                f"Apify вернул не список, а {type(body).__name__} — неожиданный формат ответа"
            )
        return body
    finally:
        if owns_client:
            http_client.close()


def _unknown_raw() -> dict:
    """Сырой ответ, который instagram.py._classify() трактует как BLOCKED ("не удалось проверить").

    Тот же приём, что и в живом instagram.py: HTTP 200 с пустым data.user —
    JSON пришёл, но опереться не на что, отличить от временного ограничения
    нельзя, поэтому НЕ трактуем как "аккаунта нет" (см. instagram.py._classify,
    комментарий к ветке status_code == 200 и test_exists_200_empty_user_is_blocked
    в tests/test_instagram.py — это уже проверенное, тестами покрытое поведение).
    """
    return {
        "status_code": 200,
        "json": {"data": {"user": None}},
        "is_html": False,
        "network_error": None,
    }


def _not_found_raw() -> dict:
    """Сырой ответ, который instagram.py._classify() трактует как NOT_FOUND (HTTP 404)."""
    return {"status_code": 404, "json": None, "is_html": False, "network_error": None}


def _looks_like_profile(item: dict) -> bool:
    """Похож ли объект Apify на настоящий профиль, а не на пустышку/огрызок."""
    return any(item.get(key) is not None for key in _PROFILE_SIGNAL_KEYS)


def _parse_timestamp(value: object) -> float | None:
    """ISO 8601 из latestPosts[].timestamp ("...Z") -> unix-время для taken_at_timestamp."""
    if not isinstance(value, str) or not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def _post_item_to_node(post: dict) -> dict:
    """latestPosts[i] (Apify) -> node в формате edge_owner_to_timeline_media.edges[].node.

    Поля подобраны так, чтобы InstagramCollector._post_from_node() (уже
    протестирован в tests/test_instagram.py) разобрал их без единой правки:
    likesCount/commentsCount/videoViewCount/videoDuration/timestamp/displayUrl
    — прямые аналоги edge_liked_by.count/edge_media_to_comment.count/
    video_view_count/video_duration/taken_at_timestamp/display_url.
    """
    caption = post.get("caption")
    caption_edges = [{"node": {"text": caption}}] if caption else []
    return {
        "id": post.get("id"),
        "shortcode": post.get("shortCode"),
        "is_video": post.get("type") == "Video",
        "video_duration": post.get("videoDuration"),
        "video_view_count": post.get("videoViewCount"),
        "edge_liked_by": {"count": post.get("likesCount")},
        "edge_media_to_comment": {"count": post.get("commentsCount")},
        "edge_media_to_caption": {"edges": caption_edges},
        "taken_at_timestamp": _parse_timestamp(post.get("timestamp")),
        "display_url": post.get("displayUrl"),
    }


def _build_user_dict(item: dict) -> dict:
    """Объект Apify (существующий аккаунт) -> data.user в формате web_profile_info.

    Переиспользует существующую модель разбора InstagramCollector._profile_from_user()
    один в один по именам ключей — новой модели профиля не заводим.
    """
    latest_posts = item.get("latestPosts")
    edges = (
        [{"node": _post_item_to_node(post)} for post in latest_posts if isinstance(post, dict)]
        if isinstance(latest_posts, list)
        else []
    )
    posts_count = item.get("postsCount")

    user: dict = {
        "id": item.get("id"),
        "full_name": item.get("fullName"),
        "biography": item.get("biography"),
        "edge_followed_by": {"count": item.get("followersCount")},
        "edge_follow": {"count": item.get("followsCount")},
        "is_verified": item.get("verified"),
        "is_business_account": item.get("isBusinessAccount"),
        "external_url": item.get("externalUrl"),
        "profile_pic_url": item.get("profilePicUrl"),
        "profile_pic_url_hd": item.get("profilePicUrlHD"),
        # is_private в Profile не читается (там такого поля нет), но остаётся
        # в Profile.raw — не выдумываем новое поле модели ради одного флага.
        "is_private": item.get("private"),
        "edge_owner_to_timeline_media": {
            "count": posts_count if isinstance(posts_count, int) else len(edges),
            "edges": edges,
        },
    }

    # relatedProfiles — снапшот того же набора данных, что раньше отдавал
    # discover/chaining (InstagramCollector.similar(), требующий авторизованной
    # сессии). Ключ "edge_related_profiles" сознательно НЕ используем — он в
    # _RAW_DROP_KEYS instagram.py и вырезался бы из Profile.raw. Пайплайн
    # (discovery.py) сегодня similar()/chaining вообще не вызывает — оно нигде
    # не подключено, поэтому здесь только сохраняем данные в Profile.raw про
    # запас, а не вплетаем в поиск кандидатов (это отдельная задача переделки
    # discovery.py, не транспорта).
    related = item.get("relatedProfiles")
    if isinstance(related, list) and related:
        user["related_profiles"] = related

    return user


def normalize_item(item: dict | None) -> dict:
    """Один объект ответа Apify (или его отсутствие) -> сырой формат instagram.py._fetch_raw().

    Три исхода на выходе (см. докстринг модуля):
    * маркер error == "not_found" -> _not_found_raw() -> FetchStatus.NOT_FOUND;
    * item отсутствует/пуст/не похож на профиль/содержит другой error ->
      _unknown_raw() -> FetchStatus.BLOCKED ("не удалось проверить");
    * иначе -> нормальный профиль -> FetchStatus.OK.
    """
    if not isinstance(item, dict) or not item:
        return _unknown_raw()

    error = item.get("error")
    if error == _NOT_FOUND_ERROR_MARKER:
        return _not_found_raw()
    if error:
        # Любое другое значение error нам неизвестно (актор его нигде не
        # документирует) — не рискуем трактовать его как отсутствие аккаунта.
        return _unknown_raw()

    if not _looks_like_profile(item):
        return _unknown_raw()

    return {
        "status_code": 200,
        "json": {"data": {"user": _build_user_dict(item)}},
        "is_html": False,
        "network_error": None,
    }


def build_cache_entries(handles: list[str], items: list[dict]) -> dict[str, dict]:
    """Сопоставить запрошенные ники с ответом Apify и построить запись под каждый.

    Сопоставление по полю "username" в нижнем регистре — Apify не гарантирует
    ни порядок (в пробном вызове пришло instagram, потом несуществующий,
    потом natgeo — не по порядку запроса), ни регистр. Каждому запрошенному
    handle гарантированно соответствует запись на выходе (в худшем случае —
    _unknown_raw()), даже если Apify его вообще не вернул: иначе при
    отсутствии записи в кэше InstagramCollector._fetch_raw() полез бы
    напрямую в instagram.com, чего делать нельзя.
    """
    by_username: dict[str, dict] = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        username = item.get("username")
        if isinstance(username, str) and username:
            by_username[username.strip().lower()] = item

    return {handle: normalize_item(by_username.get(handle.strip().lower())) for handle in handles}
