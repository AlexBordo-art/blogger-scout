"""Тесты транспорта Apify для Instagram: нормализация ответа и форма HTTP-запроса.

Никакой сети: HTTP-вызов мокается через httpx.MockTransport (тот же приём,
что и в tests/test_youtube.py, раздел "Квота и форма запросов через
MockTransport"). Нормализация проверяется как напрямую (структура сырого
словаря), так и через полный разбор InstagramCollector._classify()/
_profile_from_user() — эти функции уже протестированы в test_instagram.py,
здесь мы проверяем, что apify_instagram.py действительно производит формат,
который они понимают, а не выдумываем параллельную проверку.
"""

from __future__ import annotations

from datetime import datetime, timezone

import httpx
import pytest

from blogger_scout.models import FetchStatus, Platform, ProfileRef
from blogger_scout.sources import apify_instagram
from blogger_scout.sources.apify_instagram import (
    ApifyBatchError,
    build_cache_entries,
    fetch_profiles_batch,
    normalize_item,
)
from blogger_scout.sources.instagram import InstagramCollector

# --- normalize_item: три исхода -----------------------------------------


def test_not_found_marker_maps_to_404() -> None:
    item = {
        "url": "https://www.instagram.com/thisaccountdoesnotexist_zzq1",
        "username": "thisaccountdoesnotexist_zzq1",
        "error": "not_found",
        "errorDescription": "Post does not exist",
    }

    raw = normalize_item(item)

    assert raw == {"status_code": 404, "json": None, "is_html": False, "network_error": None}
    assert InstagramCollector._classify(raw) is FetchStatus.NOT_FOUND


def test_unknown_error_marker_is_not_treated_as_not_found() -> None:
    """Только error == "not_found" — надёжный маркер. Любой другой не должен топить кандидата."""
    item = {"username": "someone", "error": "rate_limited", "errorDescription": "try later"}

    raw = normalize_item(item)
    status = InstagramCollector._classify(raw)

    assert raw["json"] == {"data": {"user": None}}
    assert status is FetchStatus.BLOCKED  # "не удалось проверить", не NOT_FOUND


def test_missing_item_is_unknown_not_not_found() -> None:
    raw = normalize_item(None)

    assert InstagramCollector._classify(raw) is FetchStatus.BLOCKED


def test_empty_dict_is_unknown() -> None:
    raw = normalize_item({})

    assert InstagramCollector._classify(raw) is FetchStatus.BLOCKED


def test_sparse_dict_without_profile_signal_is_unknown() -> None:
    """Объект без единого узнаваемого поля профиля — не доверяем, что это факт об аккаунте."""
    item = {"username": "someone", "url": "https://www.instagram.com/someone"}

    raw = normalize_item(item)

    assert InstagramCollector._classify(raw) is FetchStatus.BLOCKED


def test_real_profile_maps_to_ok_and_parses_via_existing_collector() -> None:
    """Объект, близкий по форме к реальному пробному ответу Apify (natgeo, без постов)."""
    item = {
        "id": "787132",
        "username": "natgeo",
        "fullName": "National Geographic",
        "biography": "Step into wonder and find your inner explorer with National Geographic",
        "externalUrl": "http://visitstore.bio/natgeo",
        "followersCount": 268926307,
        "followsCount": 194,
        "isBusinessAccount": True,
        "private": False,
        "verified": True,
        "postsCount": 31841,
        "profilePicUrl": "https://example.com/pic.jpg",
        "profilePicUrlHD": "https://example.com/pic_hd.jpg",
    }

    raw = normalize_item(item)
    assert raw["status_code"] == 200
    assert InstagramCollector._classify(raw) is FetchStatus.OK

    ref = ProfileRef(platform=Platform.INSTAGRAM, handle="natgeo", url="https://instagram.com/natgeo")
    user = raw["json"]["data"]["user"]
    profile = InstagramCollector._profile_from_user(ref, user, datetime.now(timezone.utc))

    assert profile.status is FetchStatus.OK
    assert profile.display_name == "National Geographic"
    assert profile.followers == 268926307
    assert profile.following == 194
    assert profile.is_verified is True
    assert profile.is_business is True
    assert profile.external_url == "http://visitstore.bio/natgeo"
    assert profile.avatar_url == "https://example.com/pic_hd.jpg"
    assert profile.numeric_id == "787132"
    assert profile.posts_count == 31841
    assert profile.posts == []


def test_posts_round_trip_through_existing_post_parser() -> None:
    """latestPosts Apify -> edges -> InstagramCollector._post_from_node(), без правок в instagram.py."""
    item = {
        "id": "1",
        "username": "someone",
        "followersCount": 100,
        "postsCount": 1,
        "latestPosts": [
            {
                "id": "3947535193527528320",
                "type": "Video",
                "shortCode": "DbIdlf0j6uA",
                "caption": "привет мир",
                "likesCount": 21085,
                "commentsCount": 182,
                "videoViewCount": 5202,
                "videoDuration": 36.0,
                "timestamp": "2026-07-23T13:00:03.000Z",
                "displayUrl": "https://example.com/thumb.jpg",
            }
        ],
    }

    raw = normalize_item(item)
    ref = ProfileRef(platform=Platform.INSTAGRAM, handle="someone", url="https://instagram.com/someone")
    profile = InstagramCollector._profile_from_user(
        ref, raw["json"]["data"]["user"], datetime.now(timezone.utc)
    )

    assert len(profile.posts) == 1
    post = profile.posts[0]
    assert post.id == "3947535193527528320"
    assert post.url == "https://www.instagram.com/p/DbIdlf0j6uA/"
    assert post.caption == "привет мир"
    assert post.likes == 21085
    assert post.comments == 182
    assert post.views == 5202
    assert post.is_video is True
    assert post.duration_sec == 36.0
    assert post.is_short is True
    assert post.thumbnail_url == "https://example.com/thumb.jpg"
    assert post.published_at is not None
    assert post.published_at.year == 2026


def test_related_profiles_preserved_in_raw_but_not_wired_into_pipeline() -> None:
    """relatedProfiles сохраняется в Profile.raw про запас — как есть, без интеграции в similar()."""
    item = {
        "id": "1",
        "username": "someone",
        "followersCount": 10,
        "relatedProfiles": [
            {"id": "2", "username": "another", "full_name": "Another", "is_private": False, "is_verified": False}
        ],
    }

    raw = normalize_item(item)
    ref = ProfileRef(platform=Platform.INSTAGRAM, handle="someone", url="https://instagram.com/someone")
    profile = InstagramCollector._profile_from_user(
        ref, raw["json"]["data"]["user"], datetime.now(timezone.utc)
    )

    assert profile.raw["related_profiles"] == item["relatedProfiles"]


# --- build_cache_entries: сопоставление ников с ответом -----------------


def test_build_cache_entries_matches_case_insensitively_and_fills_missing() -> None:
    handles = ["nasa", "missing_one"]
    items = [{"username": "NASA", "followersCount": 5, "postsCount": 1}]

    entries = build_cache_entries(handles, items)

    assert set(entries.keys()) == {"nasa", "missing_one"}
    assert InstagramCollector._classify(entries["nasa"]) is FetchStatus.OK
    # Ник, которого Apify не вернул вообще — "не удалось проверить", а не падение.
    assert InstagramCollector._classify(entries["missing_one"]) is FetchStatus.BLOCKED


# --- fetch_profiles_batch: форма HTTP-запроса и обработка сбоев ---------


def test_empty_usernames_returns_empty_without_request() -> None:
    assert fetch_profiles_batch([], "token") == []


def test_fetch_profiles_batch_sends_expected_request_and_accepts_201() -> None:
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["method"] = request.method
        captured["url"] = str(request.url)
        captured["headers"] = dict(request.headers)
        captured["body"] = httpx.Request.read(request) if False else request.content
        return httpx.Response(201, json=[{"username": "nasa", "followersCount": 1}])

    client = httpx.Client(transport=httpx.MockTransport(handler))

    items = fetch_profiles_batch(["nasa"], "TESTTOKEN", client=client)

    assert items == [{"username": "nasa", "followersCount": 1}]
    assert captured["method"] == "POST"
    assert captured["url"] == apify_instagram._RUN_SYNC_URL
    assert captured["headers"]["authorization"] == "Bearer TESTTOKEN"
    assert "testtoken" not in captured["url"].lower()  # токен не в URL/query, а в заголовке


def test_fetch_profiles_batch_non_2xx_raises() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(402, text="Insufficient funds")

    client = httpx.Client(transport=httpx.MockTransport(handler))

    with pytest.raises(ApifyBatchError, match="402"):
        fetch_profiles_batch(["nasa"], "TESTTOKEN", client=client)


def test_fetch_profiles_batch_network_error_raises() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("boom")

    client = httpx.Client(transport=httpx.MockTransport(handler))

    with pytest.raises(ApifyBatchError):
        fetch_profiles_batch(["nasa"], "TESTTOKEN", client=client)


def test_fetch_profiles_batch_non_list_body_raises() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(201, json={"error": "unexpected shape"})

    client = httpx.Client(transport=httpx.MockTransport(handler))

    with pytest.raises(ApifyBatchError):
        fetch_profiles_batch(["nasa"], "TESTTOKEN", client=client)


def test_fetch_profiles_batch_invalid_json_raises() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(201, content=b"not json")

    client = httpx.Client(transport=httpx.MockTransport(handler))

    with pytest.raises(ApifyBatchError):
        fetch_profiles_batch(["nasa"], "TESTTOKEN", client=client)
