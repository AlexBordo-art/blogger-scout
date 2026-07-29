"""Тесты YouTubeCollector: разбор ответов API, классификация Shorts, поведение без ключа.

Все тесты офлайн — либо через режим фикстур (settings.use_fixtures=True,
fixtures/youtube/*.json), либо через httpx.MockTransport с фейковым файловым
кэшем в памяти. В сеть никто не ходит.

Живая проверка exists() и определения Shorts на реальных каналах выполняется
отдельно (см. отчёт), т.к. это единственные операции, не требующие API-ключа.
"""

from __future__ import annotations

import logging

import httpx
import pytest

from blogger_scout import cache as cache_module
from blogger_scout.config import Settings
from blogger_scout.models import FetchStatus, Platform, ProfileRef
from blogger_scout.sources.base import NotSupportedError
from blogger_scout.sources.youtube import (
    SHORTS_THRESHOLD_SEC,
    YouTubeApiKeyMissingError,
    YouTubeCollector,
    _is_channel_id,
    parse_iso8601_duration,
)

CHANNEL_ID_INPUT = "UCID00000000000000000001"


# --- Разбор длительности ISO 8601 -------------------------------------------


@pytest.mark.parametrize(
    "raw,expected_seconds",
    [
        ("PT30S", 30.0),
        ("PT1M", 60.0),
        ("PT1M30S", 90.0),
        ("PT1H2M3S", 3723.0),
        ("P1DT2H", 93600.0),
        ("PT180S", 180.0),  # ровно на пороге Shorts
        ("PT2M60S", 180.0),  # тот же порог, другая запись
        ("PT180.5S", 180.5),  # дробные секунды
    ],
)
def test_parse_iso8601_duration(raw: str, expected_seconds: float) -> None:
    assert parse_iso8601_duration(raw) == expected_seconds


@pytest.mark.parametrize("raw", ["garbage", "P", "", "1M30S"])
def test_parse_iso8601_duration_invalid(raw: str) -> None:
    with pytest.raises(ValueError):
        parse_iso8601_duration(raw)


def test_shorts_threshold_is_180_not_60() -> None:
    # Лёгкая ошибка: YouTube поднял лимит Shorts с 60 до 180 сек 15.10.2024.
    assert SHORTS_THRESHOLD_SEC == 180.0


# --- Определение channel id vs handle ---------------------------------------


def test_is_channel_id() -> None:
    assert _is_channel_id("UCX6OQ3DkcsbYNE6H8uQQuVA") is True
    assert _is_channel_id(CHANNEL_ID_INPUT) is True
    assert _is_channel_id("mrbeast") is False
    assert _is_channel_id("UC_too_short") is False


# --- Классификация Shorts по границе порога (белый ящик, без сети) ---------


def test_classify_is_short_boundary() -> None:
    settings = Settings(youtube_api_key=None, use_fixtures=False)
    collector = YouTubeCollector(settings=settings, client=httpx.Client(), shorts_verify_sample=0)
    try:
        # shorts_verify_sample=0 => для длительности <=180 сразу эвристика,
        # HTTP-запрос к /shorts/{id} не выполняется вообще.
        assert collector._classify_is_short("v", 180.0, verified_count=0) is True
        assert collector._classify_is_short("v", 180.01, verified_count=0) is False
        assert collector._classify_is_short("v", None, verified_count=0) is None
    finally:
        collector.close()


# --- fetch(): полная цепочка через фикстуры ---------------------------------


@pytest.fixture
def fixtures_settings() -> Settings:
    # Ключ нужен структурно (fetch()/search() проверяют его наличие до похода
    # в кэш), но в режиме фикстур он никогда не попадает в реальный запрос.
    return Settings(youtube_api_key="FAKEKEY", use_fixtures=True, request_timeout=5)


def test_fetch_full_chain_from_fixtures(fixtures_settings: Settings) -> None:
    collector = YouTubeCollector(settings=fixtures_settings, shorts_verify_sample=1)
    try:
        profile = collector.fetch("demoblogger")
    finally:
        collector.close()

    assert profile.status == FetchStatus.OK
    assert profile.display_name == "Demo Blogger"
    assert profile.bio == "Канал о путешествиях и еде. Новые видео по средам."
    assert profile.followers == 612000
    assert profile.posts_count == 4
    assert profile.numeric_id == "UCDEMOBLOGGER00000000000"
    assert profile.avatar_url == "https://yt3.example.com/demo/high.jpg"  # high > medium > default
    assert len(profile.posts) == 4

    # Фикстуры/кэш обслужили весь запрос — ни одна ед. квоты не потрачена.
    assert collector.quota_used == 0

    short1, long1, short2, nolikes = profile.posts

    assert short1.id == "short_v1"
    assert short1.views == 500000
    assert short1.likes == 42000
    assert short1.comments == 1200
    assert short1.duration_sec == 45.0
    assert short1.is_short is True  # подтверждено через фикстуру shorts_check
    assert short1.url == "https://www.youtube.com/shorts/short_v1"
    assert short1.caption == (
        "Как я потерял чемодан в Стамбуле\n\n"
        "История о том, как аэропорт потерял мой багаж на 3 дня."
    )

    assert long1.id == "long_v1"
    assert long1.duration_sec == 754.0  # 12*60+34, > 180
    assert long1.is_short is False
    assert long1.url == "https://www.youtube.com/watch?v=long_v1"

    # short2 и nolikes идут ПОСЛЕ исчерпания shorts_verify_sample=1 —
    # классифицируются по эвристике длительности БЕЗ HTTP-проверки
    # (для них фикстура shorts_check намеренно не создавалась: если бы код
    # всё же попытался сходить в сеть, тест упал бы с FixtureNotFoundError).
    assert short2.id == "short_v2"
    assert short2.duration_sec == 150.0
    assert short2.is_short is True

    assert nolikes.id == "nolikes_v1"
    assert nolikes.duration_sec == 60.0
    assert nolikes.is_short is True
    # Автор скрыл лайки/комментарии — должно быть None, а не 0.
    assert nolikes.likes is None
    assert nolikes.comments is None
    assert nolikes.views == 50000
    assert nolikes.caption == "Автор скрыл лайки под этим видео"  # описание пустое -> только заголовок


def test_fetch_hidden_subscriber_count(fixtures_settings: Settings) -> None:
    collector = YouTubeCollector(settings=fixtures_settings)
    try:
        profile = collector.fetch("hiddenfollowers")
    finally:
        collector.close()

    assert profile.status == FetchStatus.OK
    assert profile.followers is None  # hiddenSubscriberCount=true
    assert profile.posts == []  # нет relatedPlaylists.uploads -> плейлист не запрашивался


def test_fetch_channel_not_found(fixtures_settings: Settings) -> None:
    collector = YouTubeCollector(settings=fixtures_settings)
    try:
        profile = collector.fetch("doesnotexistxyz")
    finally:
        collector.close()

    assert profile.status == FetchStatus.NOT_FOUND
    assert profile.error is not None
    assert profile.posts == []


def test_fetch_by_channel_id_uses_id_param(fixtures_settings: Settings) -> None:
    collector = YouTubeCollector(settings=fixtures_settings)
    try:
        profile = collector.fetch(CHANNEL_ID_INPUT)
    finally:
        collector.close()

    assert profile.status == FetchStatus.OK
    assert profile.numeric_id == CHANNEL_ID_INPUT
    assert profile.display_name == "Channel Found By Id"
    assert profile.followers == 42
    # Идентификатор канала YouTube регистрозависим, поэтому валидатор ProfileRef
    # оставляет его как есть (в отличие от обычных ников, которые приводит к
    # нижнему регистру). Иначе ломается запрос channels.list?id=.
    assert profile.ref.handle == CHANNEL_ID_INPUT
    assert CHANNEL_ID_INPUT in profile.ref.url


# --- exists(): бесплатная проверка, работает без ключа ----------------------


@pytest.fixture
def no_key_fixtures_settings() -> Settings:
    return Settings(youtube_api_key=None, use_fixtures=True, request_timeout=5)


def test_exists_true_for_real_handle(no_key_fixtures_settings: Settings) -> None:
    collector = YouTubeCollector(settings=no_key_fixtures_settings)
    try:
        found, status = collector.exists("existingchannel")
    finally:
        collector.close()
    assert found is True
    assert status == FetchStatus.OK


def test_exists_false_for_fake_handle(no_key_fixtures_settings: Settings) -> None:
    collector = YouTubeCollector(settings=no_key_fixtures_settings)
    try:
        found, status = collector.exists("missingchannel123xyz")
    finally:
        collector.close()
    assert found is False
    assert status == FetchStatus.NOT_FOUND


def test_exists_works_for_channel_id_without_key(no_key_fixtures_settings: Settings) -> None:
    collector = YouTubeCollector(settings=no_key_fixtures_settings)
    try:
        found, status = collector.exists(CHANNEL_ID_INPUT)
    finally:
        collector.close()
    assert found is True
    assert status == FetchStatus.OK


# --- Поведение без ключа для операций, которым он нужен ----------------------


def test_fetch_without_key_raises_clear_error() -> None:
    settings = Settings(youtube_api_key=None, use_fixtures=False)
    collector = YouTubeCollector(settings=settings, client=httpx.Client())
    try:
        with pytest.raises(YouTubeApiKeyMissingError, match="YOUTUBE_API_KEY"):
            collector.fetch("anything")
    finally:
        collector.close()


def test_search_without_key_raises_clear_error() -> None:
    settings = Settings(youtube_api_key=None, use_fixtures=False)
    collector = YouTubeCollector(settings=settings, client=httpx.Client())
    try:
        with pytest.raises(YouTubeApiKeyMissingError, match="YOUTUBE_API_KEY"):
            collector.search("query")
    finally:
        collector.close()


def test_similar_always_not_supported() -> None:
    settings = Settings(youtube_api_key=None, use_fixtures=False)
    collector = YouTubeCollector(settings=settings, client=httpx.Client())
    ref = ProfileRef(platform=Platform.YOUTUBE, handle="whoever", url="https://youtube.com/@whoever")
    try:
        with pytest.raises(NotSupportedError):
            collector.similar(ref)
    finally:
        collector.close()


# --- Квота и форма запросов через MockTransport + фейковый кэш в памяти -----


def _make_fake_cache() -> tuple:
    store: dict[tuple[str, str], dict] = {}

    def fake_get(namespace: str, key: str, settings: Settings | None = None) -> dict | None:
        return store.get((namespace, key))

    def fake_set(namespace: str, key: str, value: dict, settings: Settings | None = None) -> None:
        store[(namespace, key)] = value

    return fake_get, fake_set


def _quota_test_handler(request: httpx.Request) -> httpx.Response:
    query = dict(request.url.params)
    assert query.get("key") == "TESTKEY"

    if request.url.path.endswith("/channels"):
        assert query.get("forHandle") == "@quotachannel"
        return httpx.Response(
            200,
            json={
                "items": [
                    {
                        "id": "UCQUOTA0000000000000001",
                        "snippet": {"title": "Quota Channel", "description": "d", "thumbnails": {}},
                        "statistics": {
                            "subscriberCount": "10",
                            "hiddenSubscriberCount": False,
                            "videoCount": "1",
                        },
                        "contentDetails": {"relatedPlaylists": {"uploads": "UUQUOTA0000000000000001"}},
                    }
                ]
            },
        )
    if request.url.path.endswith("/playlistItems"):
        assert query.get("playlistId") == "UUQUOTA0000000000000001"
        return httpx.Response(200, json={"items": [{"contentDetails": {"videoId": "longvid1"}}]})
    if request.url.path.endswith("/videos"):
        assert query.get("id") == "longvid1"
        return httpx.Response(
            200,
            json={
                "items": [
                    {
                        "id": "longvid1",
                        "snippet": {
                            "title": "t",
                            "description": "d",
                            "publishedAt": "2026-01-01T00:00:00Z",
                            "thumbnails": {},
                        },
                        "statistics": {"viewCount": "100", "likeCount": "10", "commentCount": "1"},
                        "contentDetails": {"duration": "PT10M0S"},
                    }
                ]
            },
        )
    if request.url.path.endswith("/search"):
        assert query.get("q") == "travel bloggers"
        assert query.get("type") == "channel"
        return httpx.Response(
            200,
            json={
                "items": [
                    {"id": {"channelId": "UCSEARCH000000000000001"}, "snippet": {"title": "Found Channel"}},
                ]
            },
        )
    raise AssertionError(f"неожиданный путь запроса: {request.url.path}")


def test_quota_counting_and_request_shape(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    fake_get, fake_set = _make_fake_cache()
    monkeypatch.setattr(cache_module, "get", fake_get)
    monkeypatch.setattr(cache_module, "set", fake_set)

    client = httpx.Client(transport=httpx.MockTransport(_quota_test_handler))
    settings = Settings(youtube_api_key="TESTKEY", use_fixtures=False, request_timeout=5)
    collector = YouTubeCollector(settings=settings, client=client)

    try:
        profile = collector.fetch("quotachannel")
        assert profile.status == FetchStatus.OK
        assert len(profile.posts) == 1
        assert profile.posts[0].is_short is False  # 600 сек > 180
        # channels.list + playlistItems.list + videos.list = 3 ед. квоты на канал.
        assert collector.quota_used == 3

        with caplog.at_level(logging.WARNING):
            refs = collector.search("travel bloggers", limit=5)
        assert len(refs) == 1
        assert refs[0].handle == "ucsearch000000000000001"
        assert "UCSEARCH000000000000001" in refs[0].url
        # search.list = 100 ед. квоты за вызов — дорого, должно залогироваться warning.
        assert collector.quota_used == 103
        assert any("100" in record.message for record in caplog.records)
    finally:
        collector.close()
