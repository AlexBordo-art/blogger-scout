"""Тесты коллектора Instagram: классификация статусов и разбор ответов, без сети.

Сетевые вызовы (httpx.get) и файловый кэш (cache.get/set) в тестах, где нужен
конкретный сценарий ответа, подменяются моками — тесты не должны ходить в сеть.
Тест на разбор реальной фикстуры использует режим settings.use_fixtures=True,
который тоже не обращается к сети (cache.get читает из fixtures/instagram/).
"""

from __future__ import annotations

import json
from datetime import datetime

import pytest

from blogger_scout.config import Settings
from blogger_scout.models import FetchStatus, Platform
from blogger_scout.sources import instagram as instagram_module
from blogger_scout.sources.base import NotSupportedError
from blogger_scout.sources.instagram import InstagramCollector


class _FakeResponse:
    """Заглушка httpx.Response для тестов классификации."""

    def __init__(self, status_code: int, body: dict | None = None, content_type: str = "application/json"):
        self.status_code = status_code
        self._body = body
        self.headers = {"content-type": content_type}
        self.text = "" if body is None else _dump(body)

    def json(self):
        if self._body is None:
            raise ValueError("no json body")
        return self._body


def _dump(body: dict) -> str:
    return json.dumps(body)


def _no_cache_settings() -> Settings:
    """Настройки для тестов, где кэш и сеть подменяются моками: пауза = 0."""
    return Settings(use_fixtures=False, ig_min_delay_sec=0.0, ig_max_delay_sec=0.0, request_timeout=5)


@pytest.fixture
def stub_cache(monkeypatch: pytest.MonkeyPatch):
    """Кэш ничего не хранит и не отдаёт — используется в тестах, где ответ подменяет httpx.get.

    Не autouse: тест на разбор реальной фикстуры (test_fetch_from_fixture) намеренно НЕ
    запрашивает этот фикстур — там нужен настоящий cache.get() в режиме use_fixtures=True.
    """
    monkeypatch.setattr(instagram_module.cache, "get", lambda *a, **k: None)
    monkeypatch.setattr(instagram_module.cache, "set", lambda *a, **k: None)


def _patch_httpx_get(monkeypatch: pytest.MonkeyPatch, response: _FakeResponse) -> None:
    monkeypatch.setattr(instagram_module.httpx, "get", lambda *a, **k: response)


# --- Классификация статусов --------------------------------------------------


def test_exists_404_not_found(monkeypatch: pytest.MonkeyPatch, stub_cache) -> None:
    _patch_httpx_get(monkeypatch, _FakeResponse(404, {"message": "not found"}))
    collector = InstagramCollector(_no_cache_settings())

    found, status = collector.exists("nesuschestvuyushiy_blogger_12345_qwerty")

    assert found is False
    assert status is FetchStatus.NOT_FOUND


def test_exists_400_asset_deleted_is_platform_error(monkeypatch: pytest.MonkeyPatch, stub_cache) -> None:
    body = {
        "message": "Asset asset://laser.provider/ig_business_category_subvertical has been deleted. "
        "You cannot use this schema",
        "status": "fail",
    }
    _patch_httpx_get(monkeypatch, _FakeResponse(400, body))
    collector = InstagramCollector(_no_cache_settings())

    found, status = collector.exists("some_business_account")

    # PLATFORM_ERROR — аккаунт скорее всего есть, просто метрики недоступны.
    assert found is True
    assert status is FetchStatus.PLATFORM_ERROR


def test_fetch_400_asset_deleted_is_platform_error_profile(monkeypatch: pytest.MonkeyPatch, stub_cache) -> None:
    body = {
        "message": "Asset asset://laser.provider/ig_business_category_subvertical has been deleted. "
        "You cannot use this schema",
        "status": "fail",
    }
    _patch_httpx_get(monkeypatch, _FakeResponse(400, body))
    collector = InstagramCollector(_no_cache_settings())

    profile = collector.fetch("some_business_account")

    assert profile.status is FetchStatus.PLATFORM_ERROR
    assert profile.followers is None
    assert profile.error is not None and "400" in profile.error


def test_exists_html_response_is_blocked(monkeypatch: pytest.MonkeyPatch, stub_cache) -> None:
    response = _FakeResponse(200, body=None, content_type="text/html; charset=utf-8")
    response.text = "<!DOCTYPE html><html><body>login</body></html>"
    _patch_httpx_get(monkeypatch, response)
    collector = InstagramCollector(_no_cache_settings())

    found, status = collector.exists("someone")

    assert found is False
    assert status is FetchStatus.BLOCKED


def test_exists_401_is_blocked(monkeypatch: pytest.MonkeyPatch, stub_cache) -> None:
    _patch_httpx_get(monkeypatch, _FakeResponse(401, {"message": "Please wait a few minutes"}))
    collector = InstagramCollector(_no_cache_settings())

    found, status = collector.exists("someone")

    assert found is False
    assert status is FetchStatus.BLOCKED


def test_exists_429_is_blocked(monkeypatch: pytest.MonkeyPatch, stub_cache) -> None:
    _patch_httpx_get(monkeypatch, _FakeResponse(429, {"message": "rate limited"}))
    collector = InstagramCollector(_no_cache_settings())

    found, status = collector.exists("someone")

    assert found is False
    assert status is FetchStatus.BLOCKED


# --- Транзиентные отказы не попадают в кэш ---------------------------------


@pytest.fixture
def recording_cache(monkeypatch: pytest.MonkeyPatch) -> list[tuple]:
    """Кэш, который ничего не отдаёт, но записывает все вызовы set()."""
    written: list[tuple] = []
    monkeypatch.setattr(instagram_module.cache, "get", lambda *a, **k: None)
    monkeypatch.setattr(
        instagram_module.cache, "set", lambda ns, key, value, *a, **k: written.append((ns, key, value))
    )
    return written


@pytest.mark.parametrize("status_code", [401, 429, 503])
def test_transient_response_is_not_cached(
    monkeypatch: pytest.MonkeyPatch, recording_cache: list[tuple], status_code: int
) -> None:
    """429/401/5xx — состояние канала связи, а не факт об аккаунте.

    Запомнить их в кэше с TTL в днях значит уронить все последующие прогоны:
    именно так один затроттленный прогон отравлял неделю вперёд.
    """
    _patch_httpx_get(monkeypatch, _FakeResponse(status_code, {"message": "nope"}))
    collector = InstagramCollector(_no_cache_settings())

    collector.exists("someone")

    assert recording_cache == []


@pytest.mark.parametrize("status_code", [200, 404])
def test_definitive_response_is_cached(
    monkeypatch: pytest.MonkeyPatch, recording_cache: list[tuple], status_code: int
) -> None:
    """200 и 404 — устойчивые факты об аккаунте, их кэшировать нужно."""
    body = {"data": {"user": {"id": "1", "edge_followed_by": {"count": 5}}}} if status_code == 200 else {}
    _patch_httpx_get(monkeypatch, _FakeResponse(status_code, body))
    collector = InstagramCollector(_no_cache_settings())

    collector.exists("someone")

    assert len(recording_cache) == 1
    assert recording_cache[0][2]["status_code"] == status_code


def test_exists_200_empty_user_is_blocked(monkeypatch: pytest.MonkeyPatch, stub_cache) -> None:
    """200 с валидным JSON, но пустым data.user — не отличить от блокировки, считаем BLOCKED."""
    _patch_httpx_get(monkeypatch, _FakeResponse(200, {"data": {"user": None}}))
    collector = InstagramCollector(_no_cache_settings())

    found, status = collector.exists("someone")

    assert found is False
    assert status is FetchStatus.BLOCKED


def test_exists_200_ok(monkeypatch: pytest.MonkeyPatch, stub_cache) -> None:
    body = {"data": {"user": {"id": "123", "full_name": "Someone", "edge_followed_by": {"count": 10}}}}
    _patch_httpx_get(monkeypatch, _FakeResponse(200, body))
    collector = InstagramCollector(_no_cache_settings())

    found, status = collector.exists("someone")

    assert found is True
    assert status is FetchStatus.OK


# --- Транспорт через Apify (settings.apify_token) ----------------------------
#
# Ветка "если задан APIFY_TOKEN — идём через Apify, иначе напрямую" в
# _fetch_raw(). Нормализация ответа Apify протестирована отдельно и подробно
# в tests/test_apify_instagram.py — здесь только форма интеграции с
# InstagramCollector: какой транспорт выбирается, что httpx.get (прямой
# запрос к instagram.com) в этой ветке не дёргается вообще, и что кэш
# получает тот же формат, что и раньше.


def _apify_settings() -> Settings:
    return Settings(
        use_fixtures=False, ig_min_delay_sec=0.0, ig_max_delay_sec=0.0, request_timeout=5, apify_token="TESTTOKEN"
    )


def _forbid_direct_httpx_get(monkeypatch: pytest.MonkeyPatch) -> None:
    """Уронить тест, если InstagramCollector всё же попробует дёрнуть instagram.com напрямую."""

    def _boom(*args, **kwargs):
        raise AssertionError("прямой httpx.get к instagram.com не должен вызываться при apify_token")

    monkeypatch.setattr(instagram_module.httpx, "get", _boom)


def test_apify_token_set_uses_apify_not_direct_request(
    monkeypatch: pytest.MonkeyPatch, recording_cache: list[tuple]
) -> None:
    _forbid_direct_httpx_get(monkeypatch)

    def fake_fetch_profiles_batch(usernames, token, **kwargs):
        assert usernames == ["someone"]
        assert token == "TESTTOKEN"
        return [{"username": "someone", "followersCount": 42, "postsCount": 0}]

    monkeypatch.setattr(
        "blogger_scout.sources.apify_instagram.fetch_profiles_batch", fake_fetch_profiles_batch
    )
    collector = InstagramCollector(_apify_settings())

    found, status = collector.exists("someone")

    assert found is True
    assert status is FetchStatus.OK
    assert len(recording_cache) == 1
    assert recording_cache[0][2]["status_code"] == 200


def test_apify_not_found_marker_is_not_found_and_no_direct_request(
    monkeypatch: pytest.MonkeyPatch, recording_cache: list[tuple]
) -> None:
    _forbid_direct_httpx_get(monkeypatch)

    def fake_fetch_profiles_batch(usernames, token, **kwargs):
        return [{"username": "someone", "error": "not_found", "errorDescription": "Post does not exist"}]

    monkeypatch.setattr(
        "blogger_scout.sources.apify_instagram.fetch_profiles_batch", fake_fetch_profiles_batch
    )
    collector = InstagramCollector(_apify_settings())

    found, status = collector.exists("someone")

    assert found is False
    assert status is FetchStatus.NOT_FOUND
    assert recording_cache[0][2]["status_code"] == 404


def test_apify_unrecognized_response_is_blocked_not_not_found(
    monkeypatch: pytest.MonkeyPatch, recording_cache: list[tuple]
) -> None:
    """Ник вообще отсутствует в ответе Apify — "не удалось проверить", а не "не существует"."""
    _forbid_direct_httpx_get(monkeypatch)

    def fake_fetch_profiles_batch(usernames, token, **kwargs):
        return []

    monkeypatch.setattr(
        "blogger_scout.sources.apify_instagram.fetch_profiles_batch", fake_fetch_profiles_batch
    )
    collector = InstagramCollector(_apify_settings())

    found, status = collector.exists("someone")

    assert found is False
    assert status is FetchStatus.BLOCKED
    # 200-с-пустым-user — тот же "определённый" факт, что и у прямого транспорта, кэшируется.
    assert len(recording_cache) == 1


def test_apify_batch_error_is_treated_as_network_error_and_not_cached(
    monkeypatch: pytest.MonkeyPatch, recording_cache: list[tuple]
) -> None:
    _forbid_direct_httpx_get(monkeypatch)

    def fake_fetch_profiles_batch(usernames, token, **kwargs):
        from blogger_scout.sources.apify_instagram import ApifyBatchError

        raise ApifyBatchError("Apify вернул HTTP 402: insufficient funds")

    monkeypatch.setattr(
        "blogger_scout.sources.apify_instagram.fetch_profiles_batch", fake_fetch_profiles_batch
    )
    collector = InstagramCollector(_apify_settings())

    found, status = collector.exists("someone")

    assert found is False
    assert status is FetchStatus.ERROR
    # Сетевые/платформенные сбои самого Apify-вызова не кэшируются — как и обрыв соединения
    # у прямого транспорта: один сбойный батч не должен "залипать" в кэше на CACHE_TTL_DAYS.
    assert recording_cache == []


def test_without_apify_token_direct_transport_is_unchanged(
    monkeypatch: pytest.MonkeyPatch, stub_cache
) -> None:
    """settings.apify_token не задан (по умолчанию None) — поведение как до появления Apify."""
    called = {"apify": False}

    def fake_fetch_profiles_batch(*args, **kwargs):
        called["apify"] = True
        return []

    monkeypatch.setattr(
        "blogger_scout.sources.apify_instagram.fetch_profiles_batch", fake_fetch_profiles_batch
    )
    body = {"data": {"user": {"id": "1", "edge_followed_by": {"count": 1}}}}
    _patch_httpx_get(monkeypatch, _FakeResponse(200, body))
    settings = _no_cache_settings()
    assert settings.apify_token is None
    collector = InstagramCollector(settings)

    found, status = collector.exists("someone")

    assert found is True
    assert status is FetchStatus.OK
    assert called["apify"] is False


# --- Разбор постов: правило "нулевые просмотры -> None" ---------------------


def test_post_zero_views_becomes_none() -> None:
    node = {
        "id": "111",
        "shortcode": "AbC123",
        "is_video": True,
        "video_duration": 45.5,
        "video_view_count": 0,
        "edge_liked_by": {"count": 5},
        "edge_media_to_comment": {"count": 1},
        "taken_at_timestamp": 1700000000,
        "display_url": "https://example.com/thumb.jpg",
    }
    post = InstagramCollector._post_from_node(node)

    assert post.views is None
    assert post.likes == 5
    assert post.comments == 1
    assert post.is_video is True
    assert post.duration_sec == 45.5
    assert post.url == "https://www.instagram.com/p/AbC123/"


def test_post_missing_views_is_none() -> None:
    node = {"id": "112", "shortcode": "XyZ", "is_video": True, "video_duration": 10.0}
    post = InstagramCollector._post_from_node(node)

    assert post.views is None


def test_post_positive_views_kept() -> None:
    node = {"id": "113", "shortcode": "Qwe", "is_video": True, "video_duration": 30.0, "video_view_count": 5000}
    post = InstagramCollector._post_from_node(node)

    assert post.views == 5000


def test_post_reel_is_short_when_under_180s() -> None:
    node = {"id": "114", "shortcode": "Rrr", "is_video": True, "video_duration": 59.9}
    post = InstagramCollector._post_from_node(node)

    assert post.is_short is True


def test_post_long_video_is_not_short() -> None:
    node = {"id": "115", "shortcode": "Lll", "is_video": True, "video_duration": 600.0}
    post = InstagramCollector._post_from_node(node)

    assert post.is_short is False


def test_post_photo_is_not_short() -> None:
    node = {"id": "116", "shortcode": "Ppp", "is_video": False}
    post = InstagramCollector._post_from_node(node)

    assert post.is_short is False
    assert post.duration_sec is None


def test_post_caption_from_edges() -> None:
    node = {
        "id": "117",
        "shortcode": "Ccc",
        "is_video": False,
        "edge_media_to_caption": {"edges": [{"node": {"text": "привет мир"}}]},
    }
    post = InstagramCollector._post_from_node(node)

    assert post.caption == "привет мир"


# --- search()/similar() без поддержки -----------------------------------


def test_search_raises_not_supported() -> None:
    collector = InstagramCollector(_no_cache_settings())

    with pytest.raises(NotSupportedError):
        collector.search("путешествия")


def test_similar_without_session_raises_not_supported() -> None:
    settings = _no_cache_settings()
    assert settings.ig_session_path is None
    collector = InstagramCollector(settings)
    ref = instagram_module.ProfileRef(
        platform=Platform.INSTAGRAM, handle="someone", url="https://instagram.com/someone"
    )

    with pytest.raises(NotSupportedError):
        collector.similar(ref)


def test_similar_with_missing_session_file_raises_not_supported(tmp_path) -> None:
    missing_path = tmp_path / "does_not_exist.json"
    settings = Settings(
        use_fixtures=False,
        ig_min_delay_sec=0.0,
        ig_max_delay_sec=0.0,
        ig_session_path=str(missing_path),
    )
    collector = InstagramCollector(settings)
    ref = instagram_module.ProfileRef(
        platform=Platform.INSTAGRAM, handle="someone", url="https://instagram.com/someone"
    )

    with pytest.raises(NotSupportedError):
        collector.similar(ref)


def test_similar_with_valid_session_returns_refs(monkeypatch: pytest.MonkeyPatch, stub_cache, tmp_path) -> None:
    """Полный happy-path similar(): резолв numeric_id + запрос chaining с куками из файла сессии."""
    session_path = tmp_path / "ig_session.json"
    session_path.write_text(
        json.dumps(
            {
                "cookies": [
                    {"name": "sessionid", "value": "sess-123", "domain": ".instagram.com"},
                    {"name": "csrftoken", "value": "csrf-456", "domain": ".instagram.com"},
                    {"name": "ds_user_id", "value": "789", "domain": ".instagram.com"},
                ]
            }
        ),
        encoding="utf-8",
    )
    settings = Settings(
        use_fixtures=False,
        ig_min_delay_sec=0.0,
        ig_max_delay_sec=0.0,
        ig_session_path=str(session_path),
    )
    collector = InstagramCollector(settings)
    ref = instagram_module.ProfileRef(
        platform=Platform.INSTAGRAM, handle="someone", url="https://instagram.com/someone"
    )

    profile_body = {"data": {"user": {"id": "555", "full_name": "Someone"}}}
    chaining_body = {
        "users": [
            {"user": {"username": "Похожий_Ник"}},
            {"user": {"username": "another"}},
        ]
    }

    def fake_get(url, **kwargs):
        if "web_profile_info" in url:
            return _FakeResponse(200, profile_body)
        assert "chaining" in url
        assert kwargs["params"]["target_id"] == "555"
        assert kwargs["cookies"]["sessionid"] == "sess-123"
        assert kwargs["headers"]["x-csrftoken"] == "csrf-456"
        return _FakeResponse(200, chaining_body)

    monkeypatch.setattr(instagram_module.httpx, "get", fake_get)

    refs = collector.similar(ref, limit=10)

    assert [r.handle for r in refs] == ["похожий_ник", "another"]
    assert all(r.platform is Platform.INSTAGRAM for r in refs)


# --- Фикстуры: разбор реального ответа в Profile, без сети ------------------


@pytest.mark.parametrize("handle", ["nasa"])
def test_fetch_from_fixture(handle: str) -> None:
    """Разбор сырого JSON-ответа (сохранённого живым запросом) в Profile — без сети.

    stub_cache тут намеренно не запрашивается: нужен настоящий cache.get(),
    который в режиме use_fixtures=True читает fixtures/instagram/<handle>.json.
    """
    settings = Settings(use_fixtures=True)
    collector = InstagramCollector(settings)

    profile = collector.fetch(handle)

    assert profile.status is FetchStatus.OK
    assert profile.ref.handle == handle
    assert profile.followers is not None and profile.followers > 0
    assert profile.numeric_id is not None
    assert isinstance(profile.fetched_at, datetime)
    assert profile.fetched_at.tzinfo is not None
    # posts_count в фикстуре может отражать реальное общее число постов аккаунта,
    # а не только длину списка posts (эндпоинт отдаёт максимум последние 12).
    assert len(profile.posts) <= 12
    for post in profile.posts:
        if post.is_video:
            assert post.views is None or post.views > 0


def test_fetch_from_fixture_400_platform_error() -> None:
    """Реальный живой ответ HTTP 400 (natgeo, зафиксировано вручную) — PLATFORM_ERROR, не NOT_FOUND."""
    settings = Settings(use_fixtures=True)
    collector = InstagramCollector(settings)

    profile = collector.fetch("natgeo")

    assert profile.status is FetchStatus.PLATFORM_ERROR
    assert profile.followers is None
    assert "ig_business_category_subvertical" in (profile.error or "")

    found, status = collector.exists("natgeo")
    assert found is True
    assert status is FetchStatus.PLATFORM_ERROR
