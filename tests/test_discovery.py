"""Тесты discovery.py: ники приходят из ответов площадок, а не от модели.

Всё офлайн. Вместо Gemini — `_FakeLLM` (он отдаёт только ключевые слова: схема
шага keywords не позволяет назвать ник), вместо акторов Apify — подменённые
`search_users`/`hashtag_posts`, возвращающие записанную форму ответа, вместо
площадок — `_FakeCollector` на месте `verify.get_collector` (тот же приём, что
в tests/test_verify.py). Контур верификации при этом работает настоящий —
включая различение «не существует» и «проверить не удалось».

Тесты прежнего поиска через модель (CANDIDATES_SCHEMA, _parse_candidates,
_build_prompt, добор новым заходом к модели) удалены вместе с самим кодом:
кандидатов больше не называет языковая модель.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Iterable

import pytest

from blogger_scout import discovery as discovery_module
from blogger_scout import verify as verify_module
from blogger_scout.budget import ApifyBudget
from blogger_scout.config import Settings
from blogger_scout.discovery import DiscoveryError, DiscoveryResult, discover_candidates
from blogger_scout.models import (
    Audience,
    BrandHypothesis,
    CandidateSource,
    CommonDenominator,
    Confidence,
    Content,
    Delivery,
    FetchStatus,
    OutreachTone,
    Persona,
    Platform,
    Profile,
    ProfileRef,
    QuantRanges,
    Range,
    SearchSeeds,
    VisualStyle,
)


# --- Тестовые двойники --------------------------------------------------------


class _FakeCollector:
    """Двойник Collector: отвечает по таблице ников, считает обращения.

    Ник, о котором тест ничего не сказал, считается несуществующим.
    """

    platform: Platform = Platform.INSTAGRAM

    def __init__(
        self,
        existing: dict[str, Profile] | None = None,
        unavailable: Iterable[str] = (),
    ) -> None:
        self.existing = {handle.lower(): profile for handle, profile in (existing or {}).items()}
        self.unavailable = {handle.lower() for handle in unavailable}
        self.exists_calls: list[str] = []
        self.fetch_calls: list[str] = []

    def exists(self, handle: str) -> tuple[bool, FetchStatus]:
        self.exists_calls.append(handle)
        key = handle.lower()
        if key in self.existing:
            return True, FetchStatus.OK
        if key in self.unavailable:
            return False, FetchStatus.RATE_LIMITED
        return False, FetchStatus.NOT_FOUND

    def fetch(self, handle: str) -> Profile:
        self.fetch_calls.append(handle)
        return self.existing[handle.lower()]

    def search(self, query: str, limit: int = 10) -> list[ProfileRef]:
        raise NotImplementedError

    def similar(self, ref: ProfileRef, limit: int = 10) -> list[ProfileRef]:
        raise NotImplementedError


class _FakeLLM:
    """Двойник GeminiClient. Отдаёт ключевые слова — назвать ник он не может."""

    def __init__(self, payload: dict | None = None) -> None:
        self.payload = payload or {
            "queries": ["обзоры товаров с маркетплейса"],
            "hashtags": ["вбнаходки"],
        }
        self.calls: list[str] = []

    def generate_json(self, prompt: str, schema: dict, **kwargs) -> dict:
        self.calls.append(kwargs.get("cache_prefix", "json"))
        return dict(self.payload)


# --- Фабрики данных -----------------------------------------------------------


def _search_item(handle: str, *, followers: int | None = 8000, bio: str = "обзоры и распаковки") -> dict:
    """Элемент ответа apify/instagram-search-scraper (форма из fixtures/apify/)."""
    return {
        "searchTerm": "обзоры товаров с маркетплейса",
        "searchSource": "instagram",
        "username": handle,
        "url": f"https://www.instagram.com/{handle}",
        "fullName": "Блогер",
        "biography": bio,
        "followersCount": followers,
        "followsCount": 300,
        "postsCount": 100,
        "private": False,
        "verified": False,
    }


def _hashtag_post(owner: str, *, mentions: list[str] | None = None) -> dict:
    """Элемент ответа apify/instagram-hashtag-scraper (посты, без подписчиков)."""
    return {
        "inputUrl": "https://www.instagram.com/explore/tags/вбнаходки",
        "shortCode": f"SC{owner[:6]}",
        "url": f"https://www.instagram.com/p/SC{owner[:6]}/",
        "caption": "распаковка #вбнаходки",
        "hashtags": ["вбнаходки"],
        "mentions": mentions or [],
        "likesCount": 100,
        "commentsCount": 5,
        "timestamp": "2026-07-28T10:15:00.000Z",
        "ownerUsername": owner,
        "ownerFullName": "Блогер",
        "ownerId": "1",
    }


def _profile(
    handle: str,
    *,
    followers: int | None = 8000,
    bio: str | None = "обзоры товаров с маркетплейсов",
    display_name: str | None = "Блогер",
) -> Profile:
    return Profile(
        ref=ProfileRef(
            platform=Platform.INSTAGRAM, handle=handle, url=f"https://instagram.com/{handle}"
        ),
        status=FetchStatus.OK,
        display_name=display_name,
        bio=bio,
        followers=followers,
        following=300,
        posts_count=100,
        is_verified=False,
        is_business=False,
        external_url=None,
        avatar_url=None,
        numeric_id="1",
        posts=[],
        fetched_at=datetime.now(timezone.utc),
        raw={},
        error=None,
    )


def _persona(
    *,
    statement: str = "Русскоязычные микроблогеры про обзоры товаров с маркетплейсов",
    followers: Range | None = None,
    exclude: list[str] | None = None,
    search_seeds: SearchSeeds | None = ...,  # type: ignore[assignment]
) -> Persona:
    if search_seeds is ...:
        search_seeds = SearchSeeds(
            queries=["обзоры вайлдберриз", "хаул с маркетплейса"],
            hashtags=["#wbнаходки"],
            exclude=exclude or [],
        )
    return Persona(
        visual_style=VisualStyle(),
        delivery=Delivery(),
        content=Content(),
        audience=Audience(),
        quant_ranges=QuantRanges(followers=followers),
        common_denominator=CommonDenominator(
            statement=statement,
            what_it_is_not="Не глобальные бренды и не англоязычные аккаунты",
        ),
        stop_factors=[],
        brand_hypothesis=BrandHypothesis(
            reasoning="эстетика и тематика эталонов",
            product_category="уходовая косметика",
            target_audience="женщины 25-35",
            outreach_tone=OutreachTone(statement="по-человечески, без канцелярита"),
            alternatives=[],
            confidence=Confidence.MEDIUM,
        ),
        search_seeds=search_seeds,
    )


@pytest.fixture
def settings() -> Settings:
    """Настройки без пауз и с токеном: платные каналы включены, сеть подменена."""
    return Settings(
        ig_min_delay_sec=0.0,
        ig_max_delay_sec=0.0,
        apify_token="test-token",
        discovery_channels=("related", "search", "hashtag"),
    )


@pytest.fixture
def patch_collector(monkeypatch: pytest.MonkeyPatch):
    """Подменить verify.get_collector() фейковым коллектором."""

    def _apply(fake: _FakeCollector) -> _FakeCollector:
        monkeypatch.setattr(verify_module, "get_collector", lambda platform: fake)
        return fake

    return _apply


@pytest.fixture
def patch_channels(monkeypatch: pytest.MonkeyPatch):
    """Подменить сетевые вызовы акторов и обогащение профилей."""

    def _apply(*, search: list[dict] | None = None, posts: list[dict] | None = None):
        monkeypatch.setattr(discovery_module, "search_users", lambda *a, **kw: list(search or []))
        monkeypatch.setattr(discovery_module, "hashtag_posts", lambda *a, **kw: list(posts or []))
        monkeypatch.setattr(discovery_module, "related_from_cache", lambda *a, **kw: [])
        monkeypatch.setattr(discovery_module, "_cache_search_profiles", lambda items, settings: None)
        monkeypatch.setattr(
            discovery_module, "_prewarm_shortlist", lambda entries, *, budget, settings: 0
        )

    return _apply


def _run(settings: Settings, **kwargs) -> DiscoveryResult:
    """Вызов шага с отключённым чтением notes/ai_traps.md (тесты изолированы)."""
    kwargs.setdefault("use_traps_notes", False)
    kwargs.setdefault("persona", _persona())
    kwargs.setdefault("client", _FakeLLM())
    persona = kwargs.pop("persona")
    return discover_candidates(persona, settings=settings, **kwargs)


# --- Главное правило проекта ----------------------------------------------------


def test_no_candidate_gets_llm_search_source(patch_collector, patch_channels, settings) -> None:
    """Тест-страж: ни один кандидат не помечен источником «поиск моделью».

    Ровно на этом провалили задание в прошлый раз: 20 кандидатов с
    `source=llm_search`, ноль подтверждённых. Источник каждого кандидата обязан
    быть реальным каналом — то есть сетевым ответом площадки.
    """
    patch_collector(_FakeCollector({"alina_wb": _profile("alina_wb")}, unavailable=["dasha_wb"]))
    patch_channels(
        search=[_search_item("alina_wb")],
        posts=[_hashtag_post("dasha_wb", mentions=["vydumka_kotoroy_net"])],
    )

    result = _run(settings, limit=3)

    everyone = result.confirmed + result.unverified + result.rejected + result.filtered
    assert everyone, "кандидатов не собралось — тест-страж проверять нечего"
    for candidate in everyone:
        assert candidate.source is not CandidateSource.LLM_SEARCH
        assert candidate.source in {
            CandidateSource.IG_SEARCH,
            CandidateSource.IG_HASHTAG,
            CandidateSource.IG_RELATED,
            CandidateSource.YT_SEARCH,
        }


def test_model_is_asked_only_for_keywords(patch_collector, patch_channels, settings) -> None:
    """Модель вызывается один раз и только за ключевыми словами."""
    patch_collector(_FakeCollector({"alina_wb": _profile("alina_wb")}))
    patch_channels(search=[_search_item("alina_wb")])
    llm = _FakeLLM()

    result = _run(settings, limit=2, client=llm)

    assert llm.calls == ["keywords"]
    assert result.terms is not None
    assert result.terms.queries == ["обзоры товаров с маркетплейса"]


# --- Каналы, дедуп и исключения --------------------------------------------------


def test_channels_are_reported_with_honest_statuses(patch_collector, patch_channels, settings) -> None:
    """Пустой ig_related показывается как degraded, а не замалчивается."""
    patch_collector(_FakeCollector({"alina_wb": _profile("alina_wb")}))
    patch_channels(search=[_search_item("alina_wb")], posts=[_hashtag_post("dasha_wb")])

    result = _run(settings, limit=2)

    by_name = {run.name: run for run in result.channels}
    assert by_name["ig_related"].status == "degraded"
    assert "пустой список" in (by_name["ig_related"].reason or "")
    assert by_name["ig_search"].status == "ok"
    assert by_name["ig_hashtag"].status == "ok"


def test_same_handle_from_two_channels_is_checked_once(patch_collector, patch_channels, settings) -> None:
    """Дедуп идёт до платных вызовов: один ник проверяется один раз."""
    collector = patch_collector(_FakeCollector({"alina_wb": _profile("alina_wb")}))
    patch_channels(search=[_search_item("alina_wb")], posts=[_hashtag_post("alina_wb")])

    result = _run(settings, limit=3)

    assert collector.exists_calls == ["alina_wb"]
    assert len(result.confirmed) == 1


def test_known_seed_accounts_are_not_offered_as_new(patch_collector, patch_channels, settings) -> None:
    """Эталон заказчика не может стать «новой находкой»."""
    patch_collector(_FakeCollector({"alina_wb": _profile("alina_wb"), "seed_one": _profile("seed_one")}))
    patch_channels(search=[_search_item("alina_wb"), _search_item("seed_one")])

    result = _run(settings, limit=3, known=["instagram:seed_one"])

    assert [c.ref.handle for c in result.confirmed] == ["alina_wb"]


def test_budget_stops_paid_channel(patch_collector, patch_channels, settings) -> None:
    """Исчерпанный бюджет — штатный статус exhausted, а не падение прогона."""
    patch_collector(_FakeCollector())
    patch_channels(search=[_search_item("alina_wb")])

    result = _run(settings, limit=2, budget=ApifyBudget(max_calls=0, max_items=0))

    statuses = {run.name: run.status for run in result.channels}
    assert statuses["ig_search"] == "exhausted"
    assert statuses["ig_hashtag"] == "exhausted"
    assert result.confirmed == []


# --- Три исхода проверки и отсев по портрету ------------------------------------


def test_three_outcomes_land_in_their_own_lists(patch_collector, patch_channels, settings) -> None:
    patch_collector(
        _FakeCollector({"alina_wb": _profile("alina_wb")}, unavailable=["zakrytyi_wb"])
    )
    patch_channels(
        search=[_search_item("alina_wb")],
        posts=[_hashtag_post("zakrytyi_wb", mentions=["vydumka_kotoroy_net"])],
    )

    result = _run(settings, limit=3)

    assert [c.ref.handle for c in result.confirmed] == ["alina_wb"]
    assert [c.ref.handle for c in result.unverified] == ["zakrytyi_wb"]
    assert [c.ref.handle for c in result.rejected] == ["vydumka_kotoroy_net"]
    assert all(c.rejected_reason is None for c in result.unverified)


def test_follower_outlier_is_filtered_not_confirmed(patch_collector, patch_channels, settings) -> None:
    """Аккаунт на порядки крупнее портрета существует, но в confirmed не идёт."""
    patch_collector(_FakeCollector({"mega_shop": _profile("mega_shop", followers=5_000_000)}))
    # Через хэштеговый канал: там подписчики неизвестны, значит отсев может
    # случиться только после проверки — ровно тот путь, который нужен тесту.
    patch_channels(posts=[_hashtag_post("mega_shop")])

    result = _run(settings, limit=2, persona=_persona(followers=Range(min=3000, max=50000, median=None)))

    assert result.confirmed == []
    assert [c.ref.handle for c in result.filtered] == ["mega_shop"]
    assert "5000000" in (result.filtered[0].rejected_reason or "")


def test_known_followers_out_of_range_are_dropped_before_verification(
    patch_collector, patch_channels, settings
) -> None:
    """Поиск отдаёт подписчиков сразу — заведомо чужой аккаунт не доходит до проверки."""
    collector = patch_collector(_FakeCollector({"nasa": _profile("nasa", followers=100_000_000)}))
    patch_channels(search=[_search_item("nasa", followers=100_000_000)])

    result = _run(settings, limit=2, persona=_persona(followers=Range(min=3000, max=50000, median=None)))

    assert collector.exists_calls == []
    assert result.confirmed == []


def test_exclude_from_search_seeds_is_applied(patch_collector, patch_channels, settings) -> None:
    patch_collector(_FakeCollector({"brand_shop_official": _profile("brand_shop_official")}))
    patch_channels(posts=[_hashtag_post("brand_shop_official")])

    result = _run(settings, limit=2, persona=_persona(exclude=["brand_shop"]))

    assert result.confirmed == []


# --- Параметры и ошибки ---------------------------------------------------------


def test_persona_as_dict_is_accepted(patch_collector, patch_channels, settings) -> None:
    patch_collector(_FakeCollector({"alina_wb": _profile("alina_wb")}))
    patch_channels(search=[_search_item("alina_wb")])

    result = _run(settings, limit=1, persona=_persona().model_dump(mode="json"))

    assert len(result.confirmed) == 1


def test_broken_persona_raises_discovery_error(settings) -> None:
    with pytest.raises(DiscoveryError):
        discover_candidates({"нет": "портрета"}, settings=settings, client=_FakeLLM())


@pytest.mark.parametrize("kwargs", [{"limit": 0}, {"max_rounds": 0}])
def test_meaningless_parameters_raise(settings, kwargs) -> None:
    with pytest.raises(DiscoveryError):
        _run(settings, **kwargs)


def test_empty_pool_returns_empty_result_with_channels(patch_collector, patch_channels, settings) -> None:
    """Ни один канал ничего не нашёл — это результат, а не исключение."""
    patch_collector(_FakeCollector())
    patch_channels()

    result = _run(settings, limit=3)

    assert result.confirmed == []
    assert result.rounds == 0
    assert [run.name for run in result.channels] == ["ig_related", "ig_search", "ig_hashtag"]


def test_result_reads_back_from_old_state_file(settings) -> None:
    """Старый файл состояния без каналов/бюджета/слов обязан читаться (--resume)."""
    old = {"confirmed": [], "unverified": [], "rejected": [], "filtered": [], "requested": 5, "rounds": 2}

    result = DiscoveryResult.model_validate(old)

    assert result.channels == []
    assert result.budget is None
    assert result.terms is None
