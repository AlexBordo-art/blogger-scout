"""Тесты транспорта поисковых акторов Apify и разбора их ответов.

Разбор проверяется на **сохранённых живых ответах** из fixtures/apify/ — тех
самых, что сняты вызовами 2026-07-29. Выдуманные словари используются только
там, где живых данных нет в принципе (relatedProfiles площадка отдаёт пустым)
или где нужно смоделировать поломку схемы.

Сети здесь нет ни в одном тесте: HTTP мокается через httpx.MockTransport —
тот же приём, что в tests/test_apify_instagram.py.

Про ссылки в фикстурах: они содержат подписи CDN Instagram и протухают,
опираться в проверках на них нельзя — только на ники, счётчики и тексты.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import httpx
import pytest

from blogger_scout import cache
from blogger_scout.config import Settings
from blogger_scout.sources import apify_discovery
from blogger_scout.sources.apify_discovery import (
    ApifyBatchError,
    hashtag_posts,
    parse_hashtag_posts,
    parse_related,
    parse_search_users,
    related_from_cache,
    search_users,
)

_FIXTURES = Path(__file__).resolve().parent.parent / "fixtures" / "apify"


def _load(name: str) -> list[dict]:
    """Живой ответ актора как есть, без правок."""
    return json.loads((_FIXTURES / f"{name}.json").read_text(encoding="utf-8"))


def _counting_client(response_factory) -> tuple[httpx.Client, dict]:
    """Подставной httpx-клиент со счётчиком запросов."""
    counter = {"calls": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        counter["calls"] += 1
        return response_factory(request)

    return httpx.Client(transport=httpx.MockTransport(handler)), counter


# --- parse_search_users: живой ответ search-scraper ----------------------


def test_parse_search_users_extracts_real_handles() -> None:
    items = _load("search_users")

    finds = parse_search_users(items, "находки wildberries")

    # 5 элементов ответа, один из них error=not_found — остаётся 4 находки.
    assert [find.handle for find in finds] == [
        "wildberrie.es",
        "typeonigga_tive",
        "wildberries_everyday",
        "revenrise_wildberries",
    ]
    assert {find.channel for find in finds} == {"ig_search"}


def test_parse_search_users_keeps_followers_and_bio() -> None:
    items = _load("search_users")

    finds = {find.handle: find for find in parse_search_users(items, "находки wildberries")}

    assert finds["wildberries_everyday"].followers == 126455
    assert finds["wildberries_everyday"].bio is not None
    assert "Находки WB" in finds["wildberries_everyday"].bio
    # Пустая biography ("" в ответе) -> None, а не пустая строка.
    assert finds["typeonigga_tive"].followers == 11
    assert finds["typeonigga_tive"].bio is None


def test_parse_search_users_keeps_search_source_in_payload() -> None:
    """searchSource нужен для отсева: поиск подмешивает Threads и рекламу Facebook."""
    items = _load("search_users")

    finds = {find.handle: find for find in parse_search_users(items, "находки wildberries")}

    assert finds["wildberrie.es"].payload["searchSource"] == "threads"
    assert finds["typeonigga_tive"].payload["searchSource"] == "facebook-ads"
    assert finds["wildberrie.es"].payload["searchTerm"] == "находки wildberries"


def test_parse_search_users_drops_not_found() -> None:
    items = _load("search_users")

    handles = {find.handle for find in parse_search_users(items, "q")}

    assert "wildberries_ozon_nakhodki" not in handles


def test_parse_search_users_keeps_restricted_profile_with_unknown_followers() -> None:
    """Restricted profile — существующий аккаунт со скрытым счётчиком, не мусор."""
    items = _load("search_users")

    finds = {find.handle: find for find in parse_search_users(items, "q")}
    restricted = finds["revenrise_wildberries"]

    assert restricted.followers is None  # followersCount == null, "неизвестно", не 0
    assert restricted.bio == "Привет из Wibes!\n406999"
    assert restricted.payload["error"] == "Restricted profile"


def test_parse_search_users_evidence_has_query_and_raw_position() -> None:
    """Позиция — номер строки в выдаче актора, отсеянные элементы её не сдвигают."""
    items = _load("search_users")

    finds = {find.handle: find for find in parse_search_users(items, "находки wildberries")}

    assert finds["wildberrie.es"].evidence == 'поиск "находки wildberries", позиция 1'
    # not_found был третьим — следующий за ним остаётся четвёртым.
    assert finds["wildberries_everyday"].evidence == 'поиск "находки wildberries", позиция 4'


def test_parse_search_users_normalizes_handle_case_and_at_sign() -> None:
    finds = parse_search_users([{"username": " @NASA "}, {"username": "Wildberrie.ES"}], "q")

    assert [find.handle for find in finds] == ["nasa", "wildberrie.es"]


def test_parse_search_users_survives_floating_key_sets() -> None:
    """Наборы ключей у natgeo и krrazalia разные и не подмножества — разбор не падает."""
    items = _load("profile_related")  # ответ profile-scraper: ни searchTerm, ни searchSource

    finds = {find.handle: find for find in parse_search_users(items, "q")}

    assert set(finds) == {"natgeo", "krrazalia"}
    assert finds["natgeo"].payload["searchSource"] is None
    assert finds["krrazalia"].followers == 7178


def test_parse_search_users_ignores_garbage_instead_of_inventing_handles() -> None:
    """Ни одного придуманного ника: элемент без пригодного username просто выпадает."""
    items = [
        {"fullName": "Без ника"},
        {"username": None},
        {"username": "Настоящее Имя С Пробелами"},
        "не словарь",
        {"username": "real_one"},
    ]

    finds = parse_search_users(items, "q")

    assert [find.handle for find in finds] == ["real_one"]


# --- parse_hashtag_posts: живой ответ hashtag-scraper --------------------


def test_parse_hashtag_posts_extracts_owner_username_without_followers() -> None:
    items = _load("hashtag_posts")

    finds = parse_hashtag_posts(items, ["находкивб"], take_mentions=False)

    assert [find.handle for find in finds] == [
        "the_fiden",
        "a.n.honey",
        "majorka_co",
        "nastya.theone",
        "wildberriesstilnyi",
    ]
    # Актор отдаёт посты, а не профили: числа подписчиков в ответе нет вообще.
    assert all(find.followers is None for find in finds)
    assert all(find.bio is None for find in finds)
    assert {find.channel for find in finds} == {"ig_hashtag"}


def test_parse_hashtag_posts_keeps_duplicate_authors() -> None:
    """Два поста одного автора — две находки: частота попаданий по тегу это сигнал."""
    items = _load("hashtag_posts")
    extra = copy.deepcopy(items[0])
    extra["shortCode"] = "DbZZZZZZZZZ"

    finds = parse_hashtag_posts([*items, extra], ["находкивб"], take_mentions=False)

    assert [find.handle for find in finds].count("the_fiden") == 2
    assert {find.evidence for find in finds if find.handle == "the_fiden"} == {
        "#находкивб, пост DbYYNyOCHjY",
        "#находкивб, пост DbZZZZZZZZZ",
    }


def test_parse_hashtag_posts_takes_mentions_and_tagged_users() -> None:
    items = _load("hashtag_posts")

    finds = parse_hashtag_posts(items, ["находкивб"], take_mentions=True)
    by_role: dict[str, list[str]] = {}
    for find in finds:
        by_role.setdefault(find.payload["role"], []).append(find.handle)

    assert by_role["mention"] == ["majorka_co"]  # единственный @ в подписях пробы
    assert "ootdmagazine" in by_role["tagged"]  # отметки на фото дали больше ников
    assert len(by_role["tagged"]) == 9


def test_parse_hashtag_posts_ignores_mentions_when_disabled() -> None:
    items = _load("hashtag_posts")

    with_mentions = parse_hashtag_posts(items, ["находкивб"], take_mentions=True)
    without = parse_hashtag_posts(items, ["находкивб"], take_mentions=False)

    assert len(without) == 5
    assert len(with_mentions) == 15
    assert {find.payload["role"] for find in without} == {"author"}


def test_parse_hashtag_posts_survives_post_without_tagged_users() -> None:
    """Ключ taggedUsers появляется только когда отметки есть — обращаться к нему напрямую нельзя."""
    items = _load("hashtag_posts")
    first = items[0]
    assert "taggedUsers" not in first  # именно этот случай и проверяем

    finds = parse_hashtag_posts([first], ["находкивб"], take_mentions=True)

    assert [find.handle for find in finds] == ["the_fiden"]


def test_parse_hashtag_posts_evidence_names_tag_and_post() -> None:
    items = _load("hashtag_posts")

    finds = parse_hashtag_posts(items, ["#находкивб"], take_mentions=False)

    # Тег берётся из эха inputUrl, решётка на входе значения не меняет.
    assert finds[0].evidence == "#находкивб, пост DbYYNyOCHjY"
    assert finds[0].payload["tag"] == "находкивб"


def test_parse_hashtag_posts_survives_broken_items() -> None:
    items = [
        {"ownerUsername": "solo"},  # ни inputUrl, ни hashtags, ни shortCode
        {"mentions": ["ghost"], "taggedUsers": "не список"},
        "не словарь",
    ]

    finds = parse_hashtag_posts(items, ["находкивб"], take_mentions=True)

    assert [find.handle for find in finds] == ["solo", "ghost"]
    assert finds[0].evidence == "#находкивб, пост ?"


# --- parse_related / related_from_cache ---------------------------------


def test_parse_related_on_live_profiles_is_empty_and_that_is_expected() -> None:
    """У krrazalia relatedProfiles == [], у natgeo ключа нет — проверено 2026-07-29."""
    items = _load("profile_related")
    by_username = {item["username"]: item for item in items}

    assert by_username["krrazalia"].get("relatedProfiles") == []
    assert "relatedProfiles" not in by_username["natgeo"]
    assert parse_related(by_username["krrazalia"]["relatedProfiles"]) == []


def test_parse_related_reads_both_field_styles_if_platform_ever_answers() -> None:
    """Данных от площадки нет, но разбор обязан быть готов к обеим формам записи полей."""
    items = [
        {"username": "Apify_Style", "fullName": "A", "followersCount": 100, "biography": "био"},
        {
            "node": {
                "username": "edge_style",
                "full_name": "B",
                "edge_followed_by": {"count": 42},
                "is_verified": True,
            }
        },
        {"full_name": "без ника"},
    ]

    finds = parse_related(items, source="natgeo")

    assert [find.handle for find in finds] == ["apify_style", "edge_style"]
    assert [find.followers for find in finds] == [100, 42]
    assert finds[0].channel == "ig_related"
    assert finds[0].evidence == "похожие у @natgeo"
    assert finds[1].payload["fullName"] == "B"


def test_related_from_cache_handles_entry_with_and_without_field(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Запись с пустым related_profiles и запись без ключа — обе дают пустой список, не падение."""
    monkeypatch.setattr(cache, "CACHE_DIR", tmp_path)
    settings = Settings()

    cache.set(
        "instagram",
        "krrazalia",
        {
            "status_code": 200,
            "json": {"data": {"user": {"id": "1", "related_profiles": []}}},
            "is_html": False,
            "network_error": None,
        },
        settings,
    )
    cache.set(
        "instagram",
        "natgeo",
        {
            "status_code": 200,
            "json": {"data": {"user": {"id": "2"}}},
            "is_html": False,
            "network_error": None,
        },
        settings,
    )

    assert related_from_cache(["krrazalia", "@NatGeo"], settings) == []


def test_related_from_cache_reads_cached_related_profiles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cache, "CACHE_DIR", tmp_path)
    settings = Settings()
    cache.set(
        "instagram",
        "natgeo",
        {
            "status_code": 200,
            "json": {
                "data": {
                    "user": {
                        "id": "2",
                        "related_profiles": [{"username": "nasa", "followersCount": 7}],
                    }
                }
            },
            "is_html": False,
            "network_error": None,
        },
        settings,
    )

    finds = related_from_cache(["natgeo"], settings)

    assert [(find.handle, find.followers, find.evidence) for find in finds] == [
        ("nasa", 7, "похожие у @natgeo")
    ]


def test_related_from_cache_missing_entry_is_not_an_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cache, "CACHE_DIR", tmp_path)

    assert related_from_cache(["never_seen"], Settings()) == []


def test_related_from_cache_survives_missing_fixture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """В режиме фикстур cache.get кидает FixtureNotFoundError — канал разведки не должен падать."""
    monkeypatch.setattr(cache, "FIXTURES_DIR", tmp_path)

    assert related_from_cache(["never_seen"], Settings(use_fixtures=True)) == []


# --- search_users / hashtag_posts: форма запроса и сбои ------------------


def test_search_users_sends_expected_payload_and_accepts_201() -> None:
    captured: dict = {}

    def factory(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["headers"] = dict(request.headers)
        captured["body"] = json.loads(request.content)
        return httpx.Response(201, json=[{"username": "someone"}])

    client, counter = _counting_client(factory)

    items = search_users("находки wb", "TESTTOKEN", limit=20, client=client)

    assert items == [{"username": "someone"}]
    assert counter["calls"] == 1
    assert apify_discovery._SEARCH_ACTOR in captured["url"]
    assert captured["url"].endswith("/run-sync-get-dataset-items")
    assert captured["body"] == {
        "search": "находки wb",
        "searchType": "user",
        "searchLimit": 20,
    }
    assert captured["headers"]["authorization"] == "Bearer TESTTOKEN"
    assert "testtoken" not in captured["url"].lower()  # токен в заголовке, не в URL


def test_search_users_accepts_200_too() -> None:
    client, _ = _counting_client(lambda request: httpx.Response(200, json=[]))

    assert search_users("q", "T", limit=5, client=client) == []


def test_search_users_caps_limit_at_actor_maximum() -> None:
    captured: dict = {}

    def factory(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(201, json=[])

    client, _ = _counting_client(factory)

    search_users("q", "T", limit=10_000, client=client)

    assert captured["body"]["searchLimit"] == apify_discovery.MAX_SEARCH_LIMIT == 250


def test_empty_query_or_zero_limit_makes_no_request() -> None:
    client, counter = _counting_client(lambda request: httpx.Response(201, json=[]))

    assert search_users("", "T", limit=20, client=client) == []
    assert search_users("   ", "T", limit=20, client=client) == []
    assert search_users("q", "T", limit=0, client=client) == []
    assert counter["calls"] == 0


def test_hashtag_posts_sends_expected_payload_and_strips_hash_sign() -> None:
    captured: dict = {}

    def factory(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["body"] = json.loads(request.content)
        return httpx.Response(201, json=[{"ownerUsername": "someone"}])

    client, counter = _counting_client(factory)

    items = hashtag_posts(["#находкивб", " wbнаходки "], "T", results_limit=40, client=client)

    assert items == [{"ownerUsername": "someone"}]
    assert counter["calls"] == 1
    assert apify_discovery._HASHTAG_ACTOR in captured["url"]
    assert captured["body"] == {
        "hashtags": ["находкивб", "wbнаходки"],
        "resultsType": "posts",
        "resultsLimit": 40,
    }
    assert "keywordSearch" not in captured["body"]


def test_hashtag_posts_passes_keyword_search_only_when_enabled() -> None:
    captured: dict = {}

    def factory(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(201, json=[])

    client, _ = _counting_client(factory)

    hashtag_posts(["тег"], "T", results_limit=5, keyword_search=True, client=client)

    assert captured["body"]["keywordSearch"] is True


def test_empty_tags_make_no_request() -> None:
    client, counter = _counting_client(lambda request: httpx.Response(201, json=[]))

    assert hashtag_posts([], "T", results_limit=40, client=client) == []
    assert hashtag_posts(["", "  ", "#"], "T", results_limit=40, client=client) == []
    assert hashtag_posts(["тег"], "T", results_limit=0, client=client) == []
    assert counter["calls"] == 0


def test_actor_http_error_raises_apify_batch_error() -> None:
    for status in (400, 402, 429, 500):
        client, _ = _counting_client(
            lambda request, code=status: httpx.Response(code, text="boom")
        )
        with pytest.raises(ApifyBatchError, match=str(status)):
            search_users("q", "T", limit=5, client=client)


def test_actor_network_error_raises_apify_batch_error() -> None:
    def factory(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("нет сети")

    client, _ = _counting_client(factory)

    with pytest.raises(ApifyBatchError):
        hashtag_posts(["тег"], "T", results_limit=5, client=client)


def test_actor_non_json_body_raises_apify_batch_error() -> None:
    client, _ = _counting_client(lambda request: httpx.Response(201, content=b"not json"))

    with pytest.raises(ApifyBatchError):
        search_users("q", "T", limit=5, client=client)


def test_actor_non_list_body_raises_apify_batch_error() -> None:
    client, _ = _counting_client(
        lambda request: httpx.Response(201, json={"error": "unexpected shape"})
    )

    with pytest.raises(ApifyBatchError):
        hashtag_posts(["тег"], "T", results_limit=5, client=client)
