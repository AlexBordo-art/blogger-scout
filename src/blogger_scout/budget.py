"""Учёт платных вызовов Apify: сколько ещё можно потратить за один прогон.

Модуль ничего не вызывает и в сеть не ходит — он только считает. Канал поиска
перед платным запросом спрашивает `reserve()`, сколько результатов ему разрешено
запросить, и после ответа актора сообщает `record()`, сколько на самом деле
пришло. Отсюда два правила, на которых модуль держится:

1. **`reserve` не бросает исключений ни при каких входных данных.** Исчерпанный
   бюджет — это штатный исход, а не авария: прогон, который уже что-то нашёл,
   не должен падать из-за того, что следующему каналу не хватило лимита. Канал
   получает 0 и сам записывает себе статус «пропущен по бюджету».

2. **Считается то, что реально пришло, а не то, что просили.** Apify берёт
   деньги за выданные результаты, поэтому в `spent_items` и в стоимость идёт
   `received`; `requested` хранится рядом только для разбора, почему актор
   вернул меньше запрошенного.

Потолков два, и они независимы: `max_calls` ограничивает число запусков актора
(у каждого запуска есть своя минимальная плата и своё время), `max_items` —
число оплачиваемых результатов. Исчерпан любой — `reserve` возвращает 0.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .config import Settings
from .models import BudgetEventReport, BudgetReport

#: Цена за 1000 оплачиваемых результатов, USD — по прайсу акторов Apify,
#: которыми ходят каналы поиска (поисковый, хэштеговый, профильный скраперы).
#: Бесплатные каналы перечислены явно с нулём: `related` читает готовый кэш,
#: `chaining` и `followers` идут через instaloader, `yt` тратит суточную квоту
#: YouTube, а не деньги. Без явного нуля они попали бы под тариф «неизвестный
#: канал» ниже и раздули бы и оценку расхода, и оба потолка.
_PRICE_PER_1000 = {
    "search": 2.70,
    "hashtag": 2.60,
    "profile": 2.60,
    "related": 0.0,
    "chaining": 0.0,
    "followers": 0.0,
    "yt": 0.0,
}


def _price_per_1000(channel: str) -> float:
    """Тариф канала. Неизвестный канал считается по самому дорогому.

    Занизить расход хуже, чем завысить: заниженная оценка тратит настоящие
    деньги молча, завышенная — максимум заставит поднять потолок руками.
    """
    return _PRICE_PER_1000.get(channel, max(_PRICE_PER_1000.values()))


def _as_count(value: object) -> int:
    """Привести что угодно к неотрицательному целому. Ничего не бросает."""
    try:
        number = int(value)  # type: ignore[call-overload]
    except (TypeError, ValueError):
        return 0
    return number if number > 0 else 0


@dataclass
class BudgetEvent:
    """Один состоявшийся вызов актора: сколько просили и сколько пришло."""

    channel: str
    actor: str
    requested: int
    received: int


@dataclass
class ApifyBudget:
    """Потолки прогона по платным вызовам Apify и то, что из них уже потрачено."""

    max_calls: int
    max_items: int
    spent_calls: int = 0
    spent_items: int = 0
    events: list[BudgetEvent] = field(default_factory=list)

    @classmethod
    def from_settings(cls, settings: Settings) -> "ApifyBudget":
        """Собрать бюджет из настроек прогона (APIFY_MAX_CALLS / APIFY_MAX_ITEMS)."""
        return cls(max_calls=settings.apify_max_calls, max_items=settings.apify_max_items)

    @property
    def calls_left(self) -> int:
        """Сколько запусков актора осталось (никогда не отрицательно)."""
        return max(0, self.max_calls - self.spent_calls)

    @property
    def items_left(self) -> int:
        """Сколько оплачиваемых результатов осталось (никогда не отрицательно)."""
        return max(0, self.max_items - self.spent_items)

    def reserve(self, channel: str, want: int) -> int:
        """Сколько результатов каналу можно запросить. Усекает до остатка.

        Возвращает 0, если исчерпан любой из потолков или запрошено не больше
        нуля. НИКОГДА не бросает исключений — см. правило 1 в докстринге модуля.
        """
        if self.calls_left <= 0:
            return 0
        return min(_as_count(want), self.items_left)

    def record(self, channel: str, actor: str, requested: int, received: int) -> None:
        """Записать состоявшийся вызов: +1 к запускам, +received к результатам."""
        event = BudgetEvent(
            channel=channel,
            actor=actor,
            requested=_as_count(requested),
            received=_as_count(received),
        )
        self.events.append(event)
        self.spent_calls += 1
        self.spent_items += event.received

    def cost_usd(self) -> float:
        """Оценка потраченного в долларах по тарифам `_PRICE_PER_1000`."""
        total = sum(event.received * _price_per_1000(event.channel) / 1000 for event in self.events)
        return round(total, 4)

    def report(self) -> BudgetReport:
        """Секция отчёта: что потрачено и на какие вызовы."""
        return BudgetReport(
            calls=self.spent_calls,
            items=self.spent_items,
            cost_usd=self.cost_usd(),
            max_calls=self.max_calls,
            max_items=self.max_items,
            events=[
                BudgetEventReport(
                    channel=event.channel,
                    actor=event.actor,
                    requested=event.requested,
                    received=event.received,
                )
                for event in self.events
            ],
        )
