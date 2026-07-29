"""Тесты verify.py: маппинг исходов Collector.exists()/fetch() на Candidate, без сети.

Основные тесты подменяют verify_module.get_collector() фейковым коллектором
(_FakeCollector) — так проверяется только логика verify.py (три исхода,
устойчивость к исключениям, пакетные паузы), не завязываясь на реальные
sources/*.py. Отдельный блок в конце — интеграционный: реальный
InstagramCollector в режиме fixtures (fixtures/instagram/nasa.json,
natgeo.json), чтобы убедиться, что фабрика/протокол Collector совместимы
с verify.py end-to-end, тоже без сети.
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from blogger_scout import verify as verify_module
from blogger_scout.config import Settings
from blogger_scout.models import (
    Candidate,
    CandidateSource,
    FetchStatus,
    Platform,
    Post,
    Profile,
    ProfileRef,
)
from blogger_scout.sources.instagram import InstagramCollector
from blogger_scout.sources.youtube import YouTubeApiError, YouTubeApiKeyMissingError, YouTubeQuotaExceededError
from blogger_scout.verify import verify_candidate, verify_candidates


# --- Тестовые двойники --------------------------------------------------------


class _FakeCollector:
    """Двойник Collector: возвращает заранее заданный exists()/fetch(), считает вызовы."""

    platform: Platform = Platform.INSTAGRAM

    def __init__(
        self,
        exists_result: tuple[bool, FetchStatus] | Exception,
        fetch_result: Profile | Exception | None = None,
    ) -> None:
        self._exists_result = exists_result
        self._fetch_result = fetch_result
        self.exists_calls: list[str] = []
        self.fetch_calls: list[str] = []

    def exists(self, handle: str) -> tuple[bool, FetchStatus]:
        self.exists_calls.append(handle)
        if isinstance(self._exists_result, Exception):
            raise self._exists_result
        return self._exists_result

    def fetch(self, handle: str) -> Profile:
        self.fetch_calls.append(handle)
        if isinstance(self._fetch_result, Exception):
            raise self._fetch_result
        assert self._fetch_result is not None
        return self._fetch_result

    def search(self, query: str, limit: int = 10) -> list[ProfileRef]:
        raise NotImplementedError

    def similar(self, ref: ProfileRef, limit: int = 10) -> list[ProfileRef]:
        raise NotImplementedError


def _ref(handle: str = "blogger", platform: Platform = Platform.INSTAGRAM) -> ProfileRef:
    return ProfileRef(platform=platform, handle=handle, url=f"https://instagram.com/{handle}")


def _candidate(ref: ProfileRef | None = None) -> Candidate:
    return Candidate(
        ref=ref or _ref(),
        source=CandidateSource.LLM_SEARCH,
        profile=None,
        metrics=None,
        score=None,
        reasoning=None,
        rejected_reason=None,
    )


def _profile(status: FetchStatus, followers: int | None = 1000, posts: list[Post] | None = None) -> Profile:
    return Profile(
        ref=_ref(),
        status=status,
        display_name="Someone",
        bio=None,
        followers=followers,
        following=None,
        posts_count=len(posts) if posts else None,
        is_verified=None,
        is_business=None,
        external_url=None,
        avatar_url=None,
        numeric_id="1",
        posts=posts or [],
        fetched_at=datetime.now(timezone.utc),
        raw={},
        error=None,
    )


def _post(likes: int = 10, comments: int = 2) -> Post:
    return Post(
        id="1",
        url="https://instagram.com/p/1/",
        caption=None,
        likes=likes,
        comments=comments,
        views=None,
        published_at=datetime.now(timezone.utc),
        is_video=False,
        duration_sec=None,
        is_short=None,
        thumbnail_url=None,
        video_url=None,
    )


@pytest.fixture
def patch_collector(monkeypatch: pytest.MonkeyPatch):
    """Подменить verify_module.get_collector(), вернув переданный фейковый коллектор."""

    def _apply(fake: _FakeCollector) -> _FakeCollector:
        monkeypatch.setattr(verify_module, "get_collector", lambda platform: fake)
        return fake

    return _apply


# --- Исход 1: подтверждён -----------------------------------------------------


def test_confirmed_ok_fills_profile_and_metrics(patch_collector) -> None:
    profile = _profile(FetchStatus.OK, followers=1000, posts=[_post(10, 2), _post(20, 4)])
    fake = patch_collector(_FakeCollector((True, FetchStatus.OK), profile))

    result = verify_candidate(_candidate())

    assert result.verified is True
    assert result.rejected_reason is None
    assert result.profile is profile
    assert result.metrics is not None
    assert result.metrics.sample_size == 2
    assert result.metrics.avg_likes == 15.0
    assert fake.exists_calls == ["blogger"]
    assert fake.fetch_calls == ["blogger"]


def test_confirmed_platform_error_is_not_treated_as_missing(patch_collector) -> None:
    """PLATFORM_ERROR (HTTP 400 про удалённый ассет Meta) -> verified=True, не отбрасываем."""
    profile = _profile(FetchStatus.PLATFORM_ERROR, followers=None, posts=[])
    patch_collector(_FakeCollector((True, FetchStatus.PLATFORM_ERROR), profile))

    result = verify_candidate(_candidate())

    assert result.verified is True
    assert result.rejected_reason is None
    assert result.profile.status is FetchStatus.PLATFORM_ERROR
    assert result.metrics is not None
    assert result.metrics.sample_size == 0


def test_confirmed_telegram_found_but_blocked_still_fetches(patch_collector) -> None:
    """Telegram: found=True с BLOCKED (приватный канал/нет веб-превью) -> тоже подтверждён."""
    profile = _profile(FetchStatus.BLOCKED, followers=500, posts=[])
    fake = patch_collector(_FakeCollector((True, FetchStatus.BLOCKED), profile))

    result = verify_candidate(_candidate())

    assert result.verified is True
    assert fake.fetch_calls == ["blogger"]


# --- Исход 2: не существует ----------------------------------------------------


def test_not_found_is_rejected_permanently(patch_collector) -> None:
    fake = patch_collector(_FakeCollector((False, FetchStatus.NOT_FOUND)))

    result = verify_candidate(_candidate())

    assert result.verified is False
    assert result.rejected_reason is not None
    assert "не найден" in result.rejected_reason.lower() or "not_found" in result.rejected_reason.lower()
    assert result.profile is None
    assert result.metrics is None
    assert fake.fetch_calls == []  # fetch() не нужен — exists() уже дал однозначный ответ


# --- Исход 3: проверить не удалось (три разных источника сбоя) ---------------


@pytest.mark.parametrize("status", [FetchStatus.BLOCKED, FetchStatus.RATE_LIMITED, FetchStatus.ERROR])
def test_exists_false_non_not_found_is_temporary_failure(patch_collector, status: FetchStatus) -> None:
    fake = patch_collector(_FakeCollector((False, status)))

    result = verify_candidate(_candidate())

    assert result.verified is False
    assert result.rejected_reason is None  # ключевое отличие от "не существует"
    assert fake.fetch_calls == []


def test_exists_raises_is_temporary_failure(patch_collector) -> None:
    patch_collector(_FakeCollector(RuntimeError("network down")))

    result = verify_candidate(_candidate())

    assert result.verified is False
    assert result.rejected_reason is None


def test_fetch_raises_youtube_quota_error_is_temporary_failure(patch_collector) -> None:
    patch_collector(
        _FakeCollector((True, FetchStatus.OK), YouTubeQuotaExceededError("quota exceeded"))
    )

    result = verify_candidate(_candidate())

    assert result.verified is False
    assert result.rejected_reason is None
    assert result.profile is None


def test_fetch_raises_youtube_api_key_missing_is_temporary_failure(patch_collector) -> None:
    patch_collector(
        _FakeCollector((True, FetchStatus.OK), YouTubeApiKeyMissingError("no key"))
    )

    result = verify_candidate(_candidate())

    assert result.verified is False
    assert result.rejected_reason is None


def test_fetch_raises_unexpected_exception_is_temporary_failure(patch_collector) -> None:
    patch_collector(_FakeCollector((True, FetchStatus.OK), ValueError("boom")))

    result = verify_candidate(_candidate())

    assert result.verified is False
    assert result.rejected_reason is None


# --- Не мутирует исходный объект ----------------------------------------------


def test_does_not_mutate_original_candidate(patch_collector) -> None:
    profile = _profile(FetchStatus.OK, posts=[_post()])
    patch_collector(_FakeCollector((True, FetchStatus.OK), profile))
    original = _candidate()

    result = verify_candidate(original)

    assert original.verified is False
    assert original.profile is None
    assert result is not original
    assert result.verified is True


# --- Пакетная проверка: паузы между запросами ---------------------------------


def test_verify_candidates_sleeps_between_but_not_before_first(monkeypatch: pytest.MonkeyPatch, patch_collector) -> None:
    profile = _profile(FetchStatus.OK, posts=[_post()])
    patch_collector(_FakeCollector((True, FetchStatus.OK), profile))

    sleep_calls: list[float] = []
    monkeypatch.setattr(verify_module.time, "sleep", lambda seconds: sleep_calls.append(seconds))
    monkeypatch.setattr(verify_module.random, "uniform", lambda a, b: 0.01)

    settings = Settings(ig_min_delay_sec=0.01, ig_max_delay_sec=0.02)
    candidates = [_candidate(), _candidate(), _candidate()]

    results = verify_candidates(candidates, settings=settings)

    assert len(results) == 3
    assert all(r.verified for r in results)
    # Пауза перед каждым кандидатом, кроме первого.
    assert sleep_calls == [0.01, 0.01]


def test_verify_candidates_empty_list_returns_empty(patch_collector) -> None:
    patch_collector(_FakeCollector((True, FetchStatus.OK), _profile(FetchStatus.OK)))

    assert verify_candidates([]) == []


# --- Интеграция с реальным InstagramCollector в режиме фикстур ---------------


def test_integration_instagram_fixture_ok(monkeypatch: pytest.MonkeyPatch) -> None:
    """nasa.json — живой ответ HTTP 200, реальный сбор через InstagramCollector, без сети."""
    settings = Settings(use_fixtures=True)
    collector = InstagramCollector(settings)
    monkeypatch.setattr(verify_module, "get_collector", lambda platform: collector)

    candidate = _candidate(ref=_ref(handle="nasa"))
    result = verify_candidate(candidate)

    assert result.verified is True
    assert result.rejected_reason is None
    assert result.profile is not None
    assert result.profile.status is FetchStatus.OK
    assert result.profile.followers is not None and result.profile.followers > 0
    assert result.metrics is not None


def test_integration_instagram_fixture_platform_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """natgeo.json — живой ответ HTTP 400 (поломка Meta) -> подтверждён, не отброшен."""
    settings = Settings(use_fixtures=True)
    collector = InstagramCollector(settings)
    monkeypatch.setattr(verify_module, "get_collector", lambda platform: collector)

    candidate = _candidate(ref=_ref(handle="natgeo"))
    result = verify_candidate(candidate)

    assert result.verified is True
    assert result.rejected_reason is None
    assert result.profile is not None
    assert result.profile.status is FetchStatus.PLATFORM_ERROR
