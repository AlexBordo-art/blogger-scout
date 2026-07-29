"""Тесты учёта платных вызовов Apify: усечение по остатку и живучесть reserve.

Ни сети, ни Apify: модуль только считает. Главное, что здесь проверяется, —
`reserve` не бросает исключений ни на каких входных данных, потому что
исчерпанный бюджет не должен ронять прогон, который уже что-то нашёл.
"""

from __future__ import annotations

from blogger_scout.budget import _PRICE_PER_1000, ApifyBudget, BudgetEvent
from blogger_scout.config import Settings
from blogger_scout.models import BudgetReport


def test_reserve_truncates_to_remaining_items() -> None:
    """Запрос больше остатка усекается до остатка, меньший — проходит как есть."""
    budget = ApifyBudget(max_calls=10, max_items=100, spent_items=70)

    assert budget.reserve("search", 50) == 30
    assert budget.reserve("search", 10) == 10


def test_reserve_returns_zero_when_items_exhausted() -> None:
    """Потолок результатов выбран — 0, даже если запуски ещё остались."""
    budget = ApifyBudget(max_calls=10, max_items=100, spent_calls=1, spent_items=100)

    assert budget.calls_left == 9
    assert budget.reserve("hashtag", 20) == 0


def test_reserve_returns_zero_when_calls_exhausted() -> None:
    """Потолок запусков выбран — 0, даже если оплачиваемых результатов вагон."""
    budget = ApifyBudget(max_calls=2, max_items=1000, spent_calls=2, spent_items=10)

    assert budget.items_left == 990
    assert budget.reserve("search", 20) == 0


def test_reserve_never_raises_on_odd_input() -> None:
    """Ноль, отрицательное, гигантское и вовсе не число — ответ есть всегда.

    Ключевое требование модуля: reserve не бросает исключений ни при каких
    входных данных, вызывающему коду не нужен try/except вокруг него.
    """
    budget = ApifyBudget(max_calls=5, max_items=40)

    assert budget.reserve("search", 0) == 0
    assert budget.reserve("search", -5) == 0
    assert budget.reserve("search", 10**12) == 40
    assert budget.reserve("search", None) == 0  # type: ignore[arg-type]
    assert budget.reserve("search", "не число") == 0  # type: ignore[arg-type]
    # Незнакомый канал — тоже не повод падать.
    assert budget.reserve("выдуманный-канал", 7) == 7


def test_exhausted_budget_does_not_break_run() -> None:
    """Исчерпанный бюджет отвечает нулём сколько угодно раз и ничего не портит."""
    budget = ApifyBudget(max_calls=1, max_items=5)
    budget.record("search", "apify~instagram-search-scraper", requested=5, received=9)

    # Пришло больше, чем просили: остатки уходят в минус только по расчёту,
    # наружу — ноль, а не отрицательное число.
    assert budget.spent_items == 9
    assert budget.items_left == 0
    assert [budget.reserve("hashtag", 10) for _ in range(3)] == [0, 0, 0]
    assert budget.report().calls == 1


def test_record_accumulates_events_and_spent() -> None:
    """record копит события и считает потраченное по тому, что реально пришло."""
    budget = ApifyBudget(max_calls=10, max_items=100)

    budget.record("search", "apify~instagram-search-scraper", requested=20, received=18)
    budget.record("hashtag", "apify~instagram-hashtag-scraper", requested=40, received=31)

    assert budget.spent_calls == 2
    assert budget.spent_items == 49
    assert budget.items_left == 51
    assert budget.events == [
        BudgetEvent(
            channel="search",
            actor="apify~instagram-search-scraper",
            requested=20,
            received=18,
        ),
        BudgetEvent(
            channel="hashtag",
            actor="apify~instagram-hashtag-scraper",
            requested=40,
            received=31,
        ),
    ]
    # Следующий запрос уже урезан накопленным расходом.
    assert budget.reserve("profile", 80) == 51


def test_record_clamps_negative_counts() -> None:
    """Отрицательное «пришло» не должно возвращать бюджет назад."""
    budget = ApifyBudget(max_calls=10, max_items=100)

    budget.record("profile", "apify~instagram-profile-scraper", requested=-1, received=-10)

    assert budget.spent_calls == 1
    assert budget.spent_items == 0
    assert budget.events[0].requested == 0
    assert budget.events[0].received == 0


def test_cost_uses_price_table() -> None:
    """Стоимость считается по _PRICE_PER_1000 и по пришедшим результатам."""
    budget = ApifyBudget(max_calls=10, max_items=10_000)

    budget.record("search", "apify~instagram-search-scraper", requested=1000, received=1000)
    budget.record("profile", "apify~instagram-profile-scraper", requested=500, received=500)

    expected = _PRICE_PER_1000["search"] + _PRICE_PER_1000["profile"] / 2
    assert budget.cost_usd() == round(expected, 4)


def test_cost_of_unknown_channel_uses_max_price() -> None:
    """Канал не из прайса считается по самому дорогому тарифу, а не по нулю.

    Занизить расход опаснее, чем завысить: заниженная оценка тратит настоящие
    деньги молча.
    """
    budget = ApifyBudget(max_calls=10, max_items=10_000)

    budget.record("новый-канал", "apify~что-то-новое", requested=1000, received=1000)

    assert budget.cost_usd() == round(max(_PRICE_PER_1000.values()), 4)


def test_free_channels_cost_nothing() -> None:
    """Бесплатные каналы не стоят ничего и не раздувают оценку расхода.

    `related` читает готовый кэш, `chaining` и `followers` идут через
    instaloader, `yt` тратит квоту YouTube, а не деньги. Без явного нуля в
    прайсе они попали бы под тариф «неизвестный канал» и приписали бы прогону
    расход, которого не было.
    """
    budget = ApifyBudget(max_calls=10, max_items=10_000)

    for channel in ("related", "chaining", "followers", "yt"):
        budget.record(channel, "не-apify", requested=1000, received=1000)

    assert budget.cost_usd() == 0.0


def test_from_settings_reads_settings() -> None:
    """Потолки берутся из настроек прогона, а счётчики начинаются с нуля."""
    settings = Settings(apify_max_calls=3, apify_max_items=42)

    budget = ApifyBudget.from_settings(settings)

    assert (budget.max_calls, budget.max_items) == (3, 42)
    assert (budget.spent_calls, budget.spent_items, budget.events) == (0, 0, [])
    assert budget.reserve("search", 100) == 42


def test_from_settings_uses_defaults() -> None:
    """Значения по умолчанию настроек — те же, что задокументированы в .env.example."""
    budget = ApifyBudget.from_settings(Settings())

    assert (budget.max_calls, budget.max_items) == (10, 250)


def test_report_returns_valid_model() -> None:
    """report() отдаёт валидную pydantic-модель, переживающую сериализацию."""
    budget = ApifyBudget(max_calls=10, max_items=100)
    budget.record("hashtag", "apify~instagram-hashtag-scraper", requested=40, received=25)

    report = budget.report()

    assert isinstance(report, BudgetReport)
    assert (report.calls, report.items) == (1, 25)
    assert report.cost_usd == round(_PRICE_PER_1000["hashtag"] * 25 / 1000, 4)
    assert len(report.events) == 1
    assert report.events[0].channel == "hashtag"
    assert report.events[0].requested == 40

    restored = BudgetReport.model_validate_json(report.model_dump_json())
    assert restored == report


def test_empty_report_is_all_zeros() -> None:
    """Бюджет, который никто не тратил, отдаёт нули, а не пустоту и не None."""
    report = ApifyBudget(max_calls=10, max_items=250).report()

    assert (report.calls, report.items, report.cost_usd, report.events) == (0, 0, 0.0, [])
