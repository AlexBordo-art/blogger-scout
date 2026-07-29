"""Транспорт поисковых акторов Apify: откуда вообще берутся ники кандидатов.

Модуль отвечает ровно за два шага: сходить в актор Apify и превратить его
ответ в список ``RawFind``. Никакой фильтрации, дедупликации, ранжирования и
проверки существования тут нет — это дело ``discovery.py``.

Главное правило, ради которого модуль написан: **ник попадает в ``RawFind``
только из сетевого ответа площадки.** Ни одна функция здесь не достраивает,
не угадывает и не «чинит» ник — если в ответе его нет, кандидата нет.

Два актора:

* ``apify~instagram-search-scraper`` — поиск по строке. Сюрприз пробного
  вызова: отдаёт **полные профили той же формы, что и profile-scraper**
  (``username``/``fullName``/``followersCount``/``biography``/``latestPosts``),
  плюс свои ``searchTerm`` (эхо запроса) и ``searchSource``. Значит по
  найденному в поиске блогеру уже известен охват, второй платный вызов
  профильным актором ради цифры подписчиков не нужен;
* ``apify~instagram-hashtag-scraper`` — посты по тегу. Отдаёт **посты, а не
  профили**: автор — ``ownerUsername``, и **числа подписчиков в ответе нет
  вообще**. Поэтому у находок этого канала ``followers`` всегда ``None``, и
  обогащение профильным актором для них обязательно.

Форма ответов выяснена живыми вызовами 2026-07-29 и сохранена в
``fixtures/apify/`` (там же README с разбором) — документации на схему ответа
у акторов нет, ориентироваться можно только на снятые пробы. Оттуда же три
факта, из которых растёт весь разбор ниже:

1. **Набор ключей плавает между элементами и не является подмножеством.**
   У ``natgeo`` есть ``externalUrl``/``externalUrlShimmed``, у ``krrazalia`` —
   ``highlightReelCount``/``joinedRecently``/``relatedProfiles``, и это разные
   наборы, а не «полный и урезанный». Отсюда: только ``.get()``, никаких
   обращений по ключу напрямую, любое отсутствующее поле — штатный случай.
2. **``searchType: "user"`` тянет кандидатов из Threads и facebook-ads**
   (значения ``searchSource``), поэтому в выдаче попадается мусор — аккаунт на
   11 подписчиков с пустым био. Отсев не здесь, но ``searchSource`` сохраняется
   в ``payload``, чтобы вызывающему было по чему отсеивать и что показать в отчёте.
3. **``relatedProfiles`` приходит пустым.** У ``krrazalia`` это ``[]``, у
   ``natgeo`` ключа нет вовсе; повторная проба с дополнительными флагами входа
   ничего не изменила. ``parse_related``/``related_from_cache`` написаны
   полноценно и готовы к данным, но на пробах 2026-07-29 площадка вернула
   пустой список у всех проверенных профилей — пустой результат этого канала
   это НЕ ошибка и не повод считать разбор сломанным.

Сеть трогает только ``_run_actor`` (и две обёртки над ним). Разбор и
``related_from_cache`` не делают ни одного запроса: ``related_from_cache``
читает уже накопленный файловый кэш ``instagram``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from urllib.parse import unquote

import httpx

from .. import cache
from ..config import Settings, get_settings

# _NOT_FOUND_ERROR_MARKER импортируется, а не дублируется строкой: маркер
# «профиль по этому нику не открывается» должен быть один на весь проект —
# оба актора отдают одну и ту же форму ошибки (4 ключа, errorDescription
# "Post does not exist"), см. fixtures/apify/search_users.json.
from .apify_instagram import DEFAULT_BATCH_TIMEOUT_SEC, _NOT_FOUND_ERROR_MARKER, ApifyBatchError
from .instagram import _CACHE_NAMESPACE, _normalize_handle

_SEARCH_ACTOR = "apify~instagram-search-scraper"
_HASHTAG_ACTOR = "apify~instagram-hashtag-scraper"

# Поисковый и хэштеговый акторы ходят на Instagram через те же резидентные
# прокси, что и профильный, — синхронный запуск ждёт столько же.
DEFAULT_ACTOR_TIMEOUT_SEC = DEFAULT_BATCH_TIMEOUT_SEC

# Потолок searchLimit у поискового актора (по его схеме входа). Просить больше
# бессмысленно: актор всё равно усечёт, а мы потеряем контроль над расходом.
MAX_SEARCH_LIMIT = 250

# Ник Instagram — только латиница, цифры, точка и подчёркивание. Проверка не
# косметическая: она гарантирует, что в кандидаты не просочится строка из
# соседнего поля (отображаемое имя, ссылка, кусок подписи), если у актора
# однажды поедет схема. Всё, что не похоже на ник, молча выбрасывается —
# придумывать ник взамен нельзя ни при каких условиях.
_HANDLE_RE = re.compile(r"[a-z0-9._]+")


def _run_sync_url(actor: str) -> str:
    """Эндпоинт синхронного запуска актора с выдачей элементов датасета."""
    return f"https://api.apify.com/v2/acts/{actor}/run-sync-get-dataset-items"


def _run_actor(
    actor: str,
    payload: dict,
    token: str,
    *,
    timeout: float = DEFAULT_ACTOR_TIMEOUT_SEC,
    client: httpx.Client | None = None,
) -> list[dict]:
    """Один синхронный вызов актора Apify. Возвращает сырой список элементов датасета.

    Обвязка один в один повторяет ``apify_instagram.fetch_profiles_batch``:
    токен уходит в заголовке ``Authorization`` (не в URL — иначе оседает в
    логах прокси), успехом считается **весь диапазон 2xx**, потому что на
    успешный синхронный запуск Apify отвечает HTTP 201, а не 200.

    Кидает ``ApifyBatchError`` на любой сбой уровня самого вызова: сеть,
    таймаут, не-2xx статус, тело не JSON, тело не список. Про отдельные
    элементы исключение не говорит ничего — вызывающий обязан считать, что
    канал не отработал вовсе, и не подмешивать в результат ничего своего.
    """
    owns_client = client is None
    http_client = client or httpx.Client()
    try:
        try:
            response = http_client.post(
                _run_sync_url(actor),
                json=payload,
                headers={
                    "Authorization": f"Bearer {token}",
                    "Content-Type": "application/json",
                },
                timeout=timeout,
            )
        except httpx.HTTPError as exc:
            raise ApifyBatchError(f"Сетевая ошибка при вызове актора {actor}: {exc}") from exc

        if not (200 <= response.status_code < 300):
            snippet = response.text[:500]
            raise ApifyBatchError(
                f"Актор {actor} вернул HTTP {response.status_code}: {snippet or '(пустое тело)'}"
            )

        try:
            body = response.json()
        except ValueError as exc:
            raise ApifyBatchError(f"Актор {actor} вернул не-JSON тело ответа: {exc}") from exc

        if not isinstance(body, list):
            raise ApifyBatchError(
                f"Актор {actor} вернул не список, а {type(body).__name__} — "
                "неожиданный формат ответа"
            )
        return body
    finally:
        if owns_client:
            http_client.close()


def search_users(
    query: str,
    token: str,
    *,
    limit: int,
    timeout: float = DEFAULT_ACTOR_TIMEOUT_SEC,
    client: httpx.Client | None = None,
) -> list[dict]:
    """Поиск аккаунтов по строке через apify/instagram-search-scraper.

    Пустой запрос или ``limit <= 0`` — это штатный «каналу нечего делать»
    (например, бюджет уже исчерпан и ``ApifyBudget.reserve`` вернул 0):
    возвращается пустой список **без единого сетевого вызова**, чтобы не
    платить за заведомо пустой запуск.
    """
    text = query.strip()
    if not text or limit <= 0:
        return []

    payload = {
        "search": text,
        "searchType": "user",
        "searchLimit": min(limit, MAX_SEARCH_LIMIT),
    }
    return _run_actor(_SEARCH_ACTOR, payload, token, timeout=timeout, client=client)


def hashtag_posts(
    tags: list[str],
    token: str,
    *,
    results_limit: int,
    results_type: str = "posts",
    keyword_search: bool = False,
    timeout: float = DEFAULT_ACTOR_TIMEOUT_SEC,
    client: httpx.Client | None = None,
) -> list[dict]:
    """Посты по хэштегам через apify/instagram-hashtag-scraper.

    Теги чистятся от ведущей решётки и пробелов — актор ждёт голое слово
    (``находкивб``, не ``#находкивб``). Пустой список тегов или
    ``results_limit <= 0`` — пустой результат **без сетевого вызова**.

    ``keyword_search`` пробрасывается во вход актора только когда включён: на
    пробах 2026-07-29 использовались значения по умолчанию, поведение флага не
    проверено. Незнакомые поля входа акторы Apify молча игнорируют (проверено
    на profile-scraper, см. fixtures/apify/README.md), так что в худшем случае
    флаг просто ничего не изменит.
    """
    clean_tags = [tag.strip().lstrip("#").strip() for tag in tags]
    clean_tags = [tag for tag in clean_tags if tag]
    if not clean_tags or results_limit <= 0:
        return []

    payload: dict = {
        "hashtags": clean_tags,
        "resultsType": results_type,
        "resultsLimit": results_limit,
    }
    if keyword_search:
        payload["keywordSearch"] = True
    return _run_actor(_HASHTAG_ACTOR, payload, token, timeout=timeout, client=client)


@dataclass(frozen=True)
class RawFind:
    """Один ник, пришедший из сетевого ответа, вместе с доказательством происхождения.

    ``evidence`` — человекочитаемая строка, по которой можно вручную повторить
    находку («поиск "находки wb", позиция 3», «#находкивб, пост DbYYNyOCHjY»).
    Она нужна не для красоты отчёта: без неё нельзя отличить ник, реально
    пришедший от площадки, от придуманного, а именно на этом провалился
    прошлый заход (8 несуществующих аккаунтов из 20).

    ``followers`` — ``None``, когда канал в принципе не отдаёт эту цифру
    (весь ig_hashtag) или отдал ``null`` (ограниченный профиль в поиске).
    ``None`` означает «неизвестно», а не «ноль подписчиков», и путать эти два
    случая нельзя: ноль отсеет кандидата навсегда, неизвестность — отправит
    его на дообогащение.
    """

    handle: str
    channel: str
    evidence: str
    followers: int | None = None
    bio: str | None = None
    payload: dict = field(default_factory=dict)


def _handle_or_none(value: object) -> str | None:
    """Значение поля с ником -> нормализованный ник. Всё непохожее на ник -> None."""
    if not isinstance(value, str):
        return None
    handle = _normalize_handle(value)
    if not handle or not _HANDLE_RE.fullmatch(handle):
        return None
    return handle


def _text_or_none(value: object) -> str | None:
    """Строковое поле -> текст без краёв. Пустая строка и не-строка -> None.

    ``biography`` у пустых аккаунтов приходит именно пустой строкой, а не
    ``null`` — без этой нормализации «био нет» и «био пустое» пришлось бы
    различать в каждом вызывающем месте.
    """
    if not isinstance(value, str):
        return None
    text = value.strip()
    return text or None


def _count_or_none(value: object) -> int | None:
    """Счётчик -> int. ``null``, строка, ``bool`` и прочее -> None («неизвестно»).

    ``bool`` отсекается отдельно: он подкласс ``int``, и ``True`` иначе
    превратился бы в одного подписчика.
    """
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    return None


def parse_search_users(items: list[dict], query: str) -> list[RawFind]:
    """Ответ search-scraper -> находки канала ``ig_search``.

    Позиция в ``evidence`` — номер элемента в выдаче актора как есть
    (1-based, до всякого отсева). Именно порядок актора несёт сигнал
    релевантности, поэтому номера не пересчитываются после выброшенных
    элементов: «позиция 4» должна означать четвёртую строку ответа, а не
    четвёртую уцелевшую.

    Что выбрасывается и что нет:

    * ``error == "not_found"`` — выбрасывается: профиль по нику не
      открывается, разговаривать не с кем;
    * ``error == "Restricted profile"`` (плюс ``restrictionReason`` про
      «13 years old or over») — **остаётся** валидной находкой с
      ``followers=None``: аккаунт существует, ``username`` и ``biography``
      заполнены, скрыт только счётчик;
    * любое другое неизвестное значение ``error`` — тоже остаётся. Цена
      ошибки асимметрична: выброшенный по незнакомой ошибке живой блогер
      теряется навсегда, лишний кандидат отсеется проверкой ниже по пайплайну.
    """
    finds: list[RawFind] = []
    for position, item in enumerate(items, start=1):
        if not isinstance(item, dict):
            continue
        if item.get("error") == _NOT_FOUND_ERROR_MARKER:
            continue

        handle = _handle_or_none(item.get("username"))
        if handle is None:
            continue

        finds.append(
            RawFind(
                handle=handle,
                channel="ig_search",
                evidence=f'поиск "{query}", позиция {position}',
                followers=_count_or_none(item.get("followersCount")),
                bio=_text_or_none(item.get("biography")),
                payload={
                    # searchSource ("threads" / "facebook-ads") — главный
                    # признак того, откуда приехал кандидат: поиск по
                    # пользователям подмешивает Threads и рекламу Facebook,
                    # и мусор оттуда отсеивают выше по стеку.
                    "searchSource": item.get("searchSource"),
                    "searchTerm": item.get("searchTerm"),
                    "fullName": item.get("fullName"),
                    "followsCount": _count_or_none(item.get("followsCount")),
                    "postsCount": _count_or_none(item.get("postsCount")),
                    "verified": item.get("verified"),
                    "private": item.get("private"),
                    "url": item.get("url"),
                    "error": item.get("error"),
                },
            )
        )
    return finds


def _tag_for_post(post: dict, tags: list[str]) -> str:
    """По какому тегу пришёл этот пост — для человекочитаемого ``evidence``.

    Порядок попыток: эхо входа ``inputUrl``
    (``.../explore/tags/находкивб``) -> первый из запрошенных тегов, который
    реально есть в ``hashtags`` поста -> просто первый запрошенный. Дело
    только в тексте доказательства, поэтому пустая строка на выходе допустима
    и ничего не ломает.
    """
    input_url = post.get("inputUrl")
    if isinstance(input_url, str) and "/tags/" in input_url:
        tail = unquote(input_url.rstrip("/").rsplit("/", 1)[-1]).strip()
        if tail:
            return tail

    post_tags = post.get("hashtags")
    if isinstance(post_tags, list):
        lowered = {tag.strip().lower() for tag in post_tags if isinstance(tag, str)}
        for tag in tags:
            clean = tag.strip().lstrip("#").strip()
            if clean and clean.lower() in lowered:
                return clean

    return tags[0].strip().lstrip("#").strip() if tags else ""


def parse_hashtag_posts(
    items: list[dict],
    tags: list[str],
    *,
    take_mentions: bool = True,
) -> list[RawFind]:
    """Ответ hashtag-scraper -> находки канала ``ig_hashtag``.

    У всех находок ``followers=None`` и ``bio=None``: актор отдаёт посты, а не
    профили, данных об авторе в ответе просто нет (см. докстринг модуля).

    Один пост даёт до трёх видов ников:

    * автор (``ownerUsername``) — всегда;
    * ``mentions`` — упоминания через @ в подписи;
    * ``taggedUsers`` — отметки людей на фото; ключ **появляется только когда
      отметки есть**, поэтому читается через ``.get()``, а не напрямую.

    ``mentions`` и ``taggedUsers`` берутся вместе по флагу ``take_mentions``:
    и то и другое — «кто-то ещё, засветившийся в посте», в отличие от автора.
    В пробе они дали больше ников, чем сами авторы, но и качество там ниже:
    отметить можно кого угодно.

    Дубликаты **не убираются**: один автор с тремя постами по тегу даст три
    находки, а автор, упомянувший сам себя, — ещё и находку-упоминание. Это
    сознательно: частота попаданий по тегу — сигнал, а дедупликация с учётом
    всех каналов делается выше, в discovery.py.
    """
    finds: list[RawFind] = []
    for post in items:
        if not isinstance(post, dict):
            continue

        tag = _tag_for_post(post, tags)
        # shortCode короче и читабельнее полного url — по нему пост
        # открывается как instagram.com/p/<shortCode>/.
        shortcode = _text_or_none(post.get("shortCode")) or _text_or_none(post.get("url")) or "?"
        base_payload = {
            "tag": tag,
            "shortCode": post.get("shortCode"),
            "postUrl": post.get("url"),
            "likesCount": _count_or_none(post.get("likesCount")),
            "commentsCount": _count_or_none(post.get("commentsCount")),
            "timestamp": post.get("timestamp"),
            "hashtags": post.get("hashtags"),
            "caption": post.get("caption"),
        }

        author = _handle_or_none(post.get("ownerUsername"))
        if author is not None:
            finds.append(
                RawFind(
                    handle=author,
                    channel="ig_hashtag",
                    evidence=f"#{tag}, пост {shortcode}",
                    payload={
                        **base_payload,
                        "role": "author",
                        "ownerFullName": post.get("ownerFullName"),
                        "ownerId": post.get("ownerId"),
                    },
                )
            )

        if not take_mentions:
            continue

        mentions = post.get("mentions")
        if isinstance(mentions, list):
            for mention in mentions:
                handle = _handle_or_none(mention)
                if handle is None:
                    continue
                finds.append(
                    RawFind(
                        handle=handle,
                        channel="ig_hashtag",
                        evidence=f"#{tag}, упоминание в посте {shortcode}",
                        payload={**base_payload, "role": "mention"},
                    )
                )

        tagged = post.get("taggedUsers")
        if isinstance(tagged, list):
            for user in tagged:
                if not isinstance(user, dict):
                    continue
                handle = _handle_or_none(user.get("username"))
                if handle is None:
                    continue
                finds.append(
                    RawFind(
                        handle=handle,
                        channel="ig_hashtag",
                        evidence=f"#{tag}, отметка на посте {shortcode}",
                        payload={
                            **base_payload,
                            "role": "tagged",
                            "fullName": user.get("full_name"),
                        },
                    )
                )
    return finds


def parse_related(items: list[dict], *, source: str | None = None) -> list[RawFind]:
    """``relatedProfiles`` профиля -> находки канала ``ig_related``.

    Разбор написан полноценно и по данным готов, но **на пробах 2026-07-29
    площадка вернула пустой список у всех проверенных профилей**: у
    ``krrazalia`` ``relatedProfiles`` это ``[]``, у ``natgeo`` ключа нет
    вообще, повторный вызов с дополнительными флагами входа ничего не изменил
    (см. fixtures/apify/README.md). Пустой результат этой функции —
    ожидаемое поведение площадки, а не сбой разбора.

    Форма элемента у Apify не наблюдалась ни разу, поэтому читаются оба
    известных варианта имени поля — ``fullName`` (стиль Apify) и ``full_name``
    (стиль web_profile_info), а также обёртка ``{"node": {...}}`` из edge-формы
    самого Instagram.
    """
    finds: list[RawFind] = []
    evidence = f"похожие у @{source}" if source else "похожие профили Instagram"
    for item in items:
        if not isinstance(item, dict):
            continue
        node = item.get("node") if isinstance(item.get("node"), dict) else item

        handle = _handle_or_none(node.get("username"))
        if handle is None:
            continue

        followers = _count_or_none(node.get("followersCount"))
        if followers is None:
            edge = node.get("edge_followed_by")
            if isinstance(edge, dict):
                followers = _count_or_none(edge.get("count"))

        finds.append(
            RawFind(
                handle=handle,
                channel="ig_related",
                evidence=evidence,
                followers=followers,
                bio=_text_or_none(node.get("biography")),
                payload={
                    "source": source,
                    "fullName": node.get("fullName") or node.get("full_name"),
                    "verified": node.get("verified", node.get("is_verified")),
                    "private": node.get("private", node.get("is_private")),
                },
            )
        )
    return finds


def _related_items(raw: object) -> list[dict]:
    """Достать список похожих профилей из сырой записи кэша ``instagram``.

    Читаются обе формы, которые могут лежать в кэше: ``related_profiles``
    (кладёт ``apify_instagram._build_user_dict``) и edge-форма
    ``edge_related_profiles.edges[].node`` от самого web_profile_info. Любая
    неожиданность по дороге — просто «похожих нет», без исключения: кэш
    накапливался прогонами разных версий, и падать на старой записи нельзя.
    """
    if not isinstance(raw, dict):
        return []
    body = raw.get("json")
    if not isinstance(body, dict):
        return []
    data = body.get("data")
    user = data.get("user") if isinstance(data, dict) else None
    if not isinstance(user, dict):
        return []

    related = user.get("related_profiles")
    if isinstance(related, list):
        return [item for item in related if isinstance(item, dict)]

    edge = user.get("edge_related_profiles")
    if isinstance(edge, dict) and isinstance(edge.get("edges"), list):
        return [item for item in edge["edges"] if isinstance(item, dict)]
    return []


def related_from_cache(handles: list[str], settings: Settings | None = None) -> list[RawFind]:
    """Похожие профили из уже накопленного кэша ``instagram``. НОЛЬ сетевых вызовов.

    Канал бесплатный по определению: он не запускает акторов, а перечитывает
    то, что уже лежит в кэше после проверки эталонов (``ApifyBudget`` считает
    его по нулевому тарифу). Отсутствие записи, протухший TTL, битый JSON и
    отсутствие фикстуры в режиме ``use_fixtures`` — всё это «похожих нет по
    этому нику», а не авария: канал разведки не имеет права ронять прогон,
    который уже что-то нашёл.

    На данных 2026-07-29 закономерно возвращает пустой список — площадка не
    отдаёт ``relatedProfiles`` (см. ``parse_related``).
    """
    settings = settings or get_settings()

    finds: list[RawFind] = []
    for handle in handles:
        norm = _normalize_handle(handle)
        if not norm:
            continue
        try:
            raw = cache.get(_CACHE_NAMESPACE, norm, settings)
        except (cache.FixtureNotFoundError, ValueError, OSError):
            continue
        finds.extend(parse_related(_related_items(raw), source=norm))
    return finds
