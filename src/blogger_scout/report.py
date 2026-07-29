"""Итоговый отчёт по сквозному прогону: markdown для человека, JSON для машины.

Отчёт собирается из того, что реально вернули шаги пайплайна, и ни одна цифра
в нём не появляется иначе. Отсюда два принципа, на которых держится модуль:

1. **Чего не было в прогоне, того нет в отчёте.** Каждая секция отчёта —
   отдельное необязательное поле `RunReport`. `None` означает «шаг не
   выполнялся», и в markdown так и написано словами; нулями и прочерками
   невыполненный шаг не изображается. Список `RunReport.steps` отдельно
   фиксирует, что было выполнено, что взято из сохранённого состояния
   прошлого прогона, а что упало и почему.

2. **Правки кода не прячутся.** `scoring.ScoringOutcome` несёт `model_total_score`,
   `model_verdict`, `violations` и `corrected` — ровно для того, чтобы отчёт
   мог показать, где балл модели разошёлся с пересчётом кода и где вердикт
   пришлось править по жёстким правилам раздела 5 `prompts/02_scoring.md`.
   Эти поля переносятся в `ScoringReport` один в один, а раздел «Исправления
   кодом» markdown-отчёта строится только по ним. Если правок не было, раздел
   так и говорит — он не исчезает.

Отчёт ничего не отправляет и не публикует: он пишет два файла (`report.md`,
`report.json`) и возвращает пути. Черновики писем в нём — черновики, решение об
отправке принимает человек (ст. 18 ФЗ «О рекламе», см. docs/automation.md).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel

from .discovery import DiscoveryResult
from .models import BudgetReport, Candidate, ChannelRun, Persona
from .offers import OfferOutcome
from .scoring import ScoringOutcome
from .sheets import SeedTable

#: Насколько сильно балл модели должен разойтись с пересчётом, чтобы это
#: попало в раздел «Исправления кодом» отдельной строкой. Меньшее расхождение —
#: округление, а не правка (`recompute_total_score` округляет до сотых).
SCORE_DIFF_EPSILON = 0.01

#: Предел длины ячейки таблицы в markdown — длинные обоснования ломают вёрстку.
_CELL_MAX_LEN = 160


class StepStatus(StrEnum):
    """Что случилось с одним шагом прогона."""

    DONE = "done"
    """Шаг выполнен в этом прогоне."""

    REUSED = "reused"
    """Результат взят из сохранённого состояния прошлого прогона (шаг не повторялся)."""

    SKIPPED = "skipped"
    """Шаг пропущен осознанно (нечего делать или не запрашивался)."""

    FAILED = "failed"
    """Шаг упал; причина — в `StepReport.detail`."""


class CandidateStatus(StrEnum):
    """Исход кандидата после проверки существования и отсева по портрету.

    Повторяет четыре списка `discovery.DiscoveryResult` — новых состояний тут
    не заводится, чтобы отчёт нельзя было расшить с тем, что вернул шаг поиска.
    """

    CONFIRMED = "confirmed"
    """Аккаунт существует, профиль и метрики собраны."""

    UNVERIFIED = "unverified"
    """Проверить не удалось (сеть, лимит площадки, квота) — не отказ, а отсрочка."""

    REJECTED = "rejected"
    """Площадка ответила, что аккаунта нет: выдумка модели."""

    FILTERED = "filtered"
    """Аккаунт есть, но не проходит проверяемую кодом часть портрета."""


_STATUS_TITLES: dict[CandidateStatus, str] = {
    CandidateStatus.CONFIRMED: "Подтверждены проверкой",
    CandidateStatus.UNVERIFIED: "Проверить не удалось",
    CandidateStatus.REJECTED: "Не существует",
    CandidateStatus.FILTERED: "Отсеяны по портрету кодом",
}


class StepReport(BaseModel):
    """Одна строка журнала прогона: какой шаг, чем кончился, что известно."""

    name: str
    status: StepStatus
    detail: str | None = None


class ScoringReport(BaseModel):
    """Оценка одного кандидата в отчёте — вместе с тем, что в ней исправил код.

    `total_score`/`verdict` — финальные значения (те, что код оставил после
    пересчёта и жёстких правил). `model_total_score`/`model_verdict` — что
    вернула модель ДО правки. `violations` — что нашёл `validate_scoring` на
    исходном ответе. Поля переносятся из `ScoringOutcome` без изменений.

    `error` заполняется, когда оценить кандидата не удалось вовсе (сбой Gemini
    или ответ не по схеме): тогда остальные поля пусты, и отчёт честно говорит
    «оценки нет», а не подставляет ноль.
    """

    total_score: float | None = None
    verdict: str | None = None
    verdict_reason: str | None = None
    model_total_score: float | None = None
    model_verdict: str | None = None
    corrected: bool = False
    violations: list[str] = []
    axes: dict[str, int] = {}
    red_flags: list[str] = []
    error: str | None = None

    @property
    def score_changed(self) -> bool:
        """Разошёлся ли балл модели с пересчётом кода."""
        if self.total_score is None or self.model_total_score is None:
            return False
        return abs(self.total_score - self.model_total_score) > SCORE_DIFF_EPSILON

    @property
    def verdict_changed(self) -> bool:
        """Правился ли вердикт модели жёсткими правилами."""
        if self.verdict is None or self.model_verdict is None:
            return False
        return self.verdict != self.model_verdict

    @classmethod
    def from_outcome(cls, outcome: ScoringOutcome) -> "ScoringReport":
        """Собрать секцию отчёта из результата `scoring.score_candidate`."""
        scoring = outcome.scoring
        axes = scoring.axes
        return cls(
            total_score=scoring.total_score,
            verdict=scoring.verdict.value,
            verdict_reason=scoring.verdict_reason,
            model_total_score=outcome.model_total_score,
            model_verdict=outcome.model_verdict.value,
            corrected=outcome.corrected,
            violations=list(outcome.violations),
            axes={
                "visual": axes.visual.score,
                "delivery": axes.delivery.score,
                "topics": axes.topics.score,
                "audience": axes.audience.score,
                "metrics": axes.metrics.score,
            },
            red_flags=[f"{flag.type.value} ({flag.severity.value}): {flag.detail}" for flag in scoring.red_flags],
        )

    @classmethod
    def failed(cls, error: str) -> "ScoringReport":
        """Кандидата оценить не удалось — сохранить причину, не выдумывая балл."""
        return cls(error=error)


class OfferReport(BaseModel):
    """Черновик письма в отчёте.

    `violations` — что осталось не так после независимой проверки кода
    (`offers.find_banned_content` + `models.check_offer_length`) на финальном
    тексте. Непустой список означает: повтор не помог, письмо возвращено как
    есть и требует глаз человека.

    `skipped_reason` — почему письма нет вовсе (вердикт reject, площадка не
    поддержана и т. п.). `error` — письмо запрашивалось, но шаг упал.
    """

    platform_variant: str | None = None
    subject: str | None = None
    body: str | None = None
    char_count: int | None = None
    attempts: int | None = None
    violations: list[str] = []
    skipped_reason: str | None = None
    error: str | None = None

    @classmethod
    def from_outcome(cls, outcome: OfferOutcome) -> "OfferReport":
        """Собрать секцию отчёта из результата `offers.generate_offer`."""
        offer = outcome.offer
        return cls(
            platform_variant=offer.platform_variant.value,
            subject=offer.subject,
            body=offer.body,
            char_count=len(offer.body),
            attempts=outcome.attempts,
            violations=list(outcome.violations),
        )

    @classmethod
    def skipped(cls, reason: str) -> "OfferReport":
        return cls(skipped_reason=reason)

    @classmethod
    def failed(cls, error: str) -> "OfferReport":
        return cls(error=error)


class CandidateReport(BaseModel):
    """Один кандидат целиком: откуда взялся, чем кончилась проверка, оценка, письмо."""

    platform: str
    handle: str
    url: str
    source: str
    status: CandidateStatus
    reason: str | None = None
    followers: int | None = None
    er: float | None = None
    posts_collected: int | None = None
    why: str | None = None
    scoring: ScoringReport | None = None
    offer: OfferReport | None = None

    @property
    def key(self) -> str:
        """Устойчивый идентификатор кандидата: площадка и ник."""
        return f"{self.platform}/{self.handle}"

    @classmethod
    def from_candidate(cls, candidate: Candidate, status: CandidateStatus) -> "CandidateReport":
        """Перенести кандидата пайплайна в отчёт, ничего не досочиняя."""
        profile = candidate.profile
        metrics = candidate.metrics
        return cls(
            platform=candidate.ref.platform.value,
            handle=candidate.ref.handle,
            url=candidate.ref.url,
            source=candidate.source.value,
            status=status,
            reason=candidate.rejected_reason,
            followers=profile.followers if profile is not None else None,
            er=None if metrics is None or metrics.er is None else round(metrics.er, 2),
            posts_collected=len(profile.posts) if profile is not None else None,
            why=candidate.reasoning,
        )


class PersonaReport(BaseModel):
    """Выжимка портрета для отчёта: полный портрет лежит в своём файле."""

    path: str | None = None
    reused: bool = False
    common_denominator: str | None = None
    what_it_is_not: str | None = None
    product_category: str | None = None
    followers_range: str | None = None
    stop_factors: list[str] = []
    search_queries: list[str] = []
    data_gaps: list[str] = []

    @classmethod
    def from_persona(
        cls, persona: Persona, *, path: str | Path | None = None, reused: bool = False
    ) -> "PersonaReport":
        """Собрать выжимку из разобранного портрета (`persona.build_persona`)."""
        ranges = persona.quant_ranges.followers
        followers_range = None
        if ranges is not None and (ranges.min is not None or ranges.max is not None):
            parts = []
            if ranges.min is not None:
                parts.append(f"от {ranges.min:g}")
            if ranges.max is not None:
                parts.append(f"до {ranges.max:g}")
            if ranges.median is not None:
                parts.append(f"медиана {ranges.median:g}")
            followers_range = ", ".join(parts)

        seeds = persona.search_seeds
        return cls(
            path=None if path is None else str(path),
            reused=reused,
            common_denominator=persona.common_denominator.statement,
            what_it_is_not=persona.common_denominator.what_it_is_not,
            product_category=persona.brand_hypothesis.product_category,
            followers_range=followers_range,
            stop_factors=[f"{f.factor} ({f.severity.value})" for f in persona.stop_factors],
            search_queries=list(seeds.queries) if seeds is not None else [],
            data_gaps=[gap.what_missing for gap in persona.data_gaps],
        )


class DiscoveryReport(BaseModel):
    """Счётчики шага поиска — ровно те, что вернул `DiscoveryResult`.

    Шесть последних полей добавлены вместе с переделкой поиска и все имеют
    значения по умолчанию: секцию конструируют вручную (тесты отчёта), и
    обязательные поля сломали бы существующий код.
    """

    requested: int
    rounds: int
    proposed: int
    confirmed: int
    unverified: int
    rejected: int
    filtered: int
    channels: list[ChannelRun] = []
    budget: BudgetReport | None = None
    terms_source: str | None = None
    queries: list[str] = []
    hashtags: list[str] = []
    apify_items: int = 0

    @classmethod
    def from_result(cls, result: DiscoveryResult) -> "DiscoveryReport":
        terms = result.terms
        return cls(
            requested=result.requested,
            rounds=result.rounds,
            proposed=(
                len(result.confirmed) + len(result.unverified) + len(result.rejected) + len(result.filtered)
            ),
            confirmed=len(result.confirmed),
            unverified=len(result.unverified),
            rejected=len(result.rejected),
            filtered=len(result.filtered),
            channels=list(result.channels),
            budget=result.budget,
            terms_source=terms.source if terms is not None else None,
            queries=list(terms.queries) if terms is not None else [],
            hashtags=list(terms.hashtags) if terms is not None else [],
            apify_items=result.budget.items if result.budget is not None else 0,
        )


class RunReport(BaseModel):
    """Полный результат одного прогона — единственный вход `build_report`.

    Необязательные секции (`seed`, `persona`, `discovery`) равны `None`, если
    соответствующий шаг не выполнялся. `warnings` — предупреждения, собранные
    из журнала самих модулей во время прогона; `errors` — то, из-за чего прогон
    оборвался.
    """

    started_at: datetime
    finished_at: datetime | None = None
    dry_run: bool = False
    limit: int | None = None
    table: str | None = None
    platforms: list[str] = []
    state_dir: str | None = None
    steps: list[StepReport] = []
    seed: SeedTable | None = None
    persona: PersonaReport | None = None
    discovery: DiscoveryReport | None = None
    candidates: list[CandidateReport] = []
    warnings: list[str] = []
    errors: list[str] = []

    def by_status(self, status: CandidateStatus) -> list[CandidateReport]:
        return [c for c in self.candidates if c.status is status]

    @property
    def scored(self) -> list[CandidateReport]:
        """Кандидаты, для которых шаг оценки вообще выполнялся."""
        return [c for c in self.candidates if c.scoring is not None]

    @property
    def corrected(self) -> list[CandidateReport]:
        """Кандидаты, у которых код разошёлся с моделью в балле или вердикте."""
        return [
            c
            for c in self.scored
            if c.scoring is not None
            and (c.scoring.corrected or c.scoring.score_changed or c.scoring.verdict_changed)
        ]

    @property
    def with_offers(self) -> list[CandidateReport]:
        """Кандидаты, для которых письмо действительно сгенерировано."""
        return [c for c in self.candidates if c.offer is not None and c.offer.body]


@dataclass(frozen=True)
class ReportPaths:
    """Куда лёг отчёт. `markdown` — основной вид, `json` — машинный."""

    markdown: Path
    json: Path


# --- Вспомогательное для markdown -------------------------------------------


def _cell(value: object, limit: int = _CELL_MAX_LEN) -> str:
    """Привести значение к безопасной ячейке markdown-таблицы."""
    if value is None or value == "":
        return "—"
    text = " ".join(str(value).split()).replace("|", "\\|")
    if len(text) > limit:
        text = text[: limit - 1].rstrip() + "…"
    return text


def _num(value: object) -> str:
    return "—" if value is None else str(value)


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return lines


def _quote(text: str) -> list[str]:
    """Текст письма — цитатой, чтобы его нельзя было спутать с текстом отчёта."""
    return [f"> {line}" if line.strip() else ">" for line in text.splitlines()]


def _section_seed(report: RunReport) -> list[str]:
    lines = ["## 2. Эталонная таблица", ""]
    seed = report.seed
    if seed is None:
        lines += ["Шаг не выполнялся — таблица не читалась.", ""]
        return lines

    lines += [
        f"Источник: `{report.table}`" if report.table else "Источник: не указан",
        "",
        *_table(
            ["Показатель", "Значение"],
            [
                ["Лист", _cell(seed.sheet_name)],
                ["Строк с данными", _num(seed.data_rows)],
                ["Чистых эталонов", _num(len(seed.refs))],
                ["В карантине", _num(len(seed.quarantined))],
                ["Расхождений текста и адреса ссылки", _num(len(seed.mismatches))],
            ],
        ),
        "",
    ]

    if seed.refs:
        lines += ["### Чистые эталоны", ""]
        lines += _table(
            ["Площадка", "Ник", "Ссылка"],
            [[_cell(r.platform.value), _cell(r.handle), _cell(r.url)] for r in seed.refs],
        )
        lines.append("")

    if seed.mismatches:
        lines += [
            "### Текст ячейки расходится с адресом гиперссылки",
            "",
            "В работу взят ник из гиперссылки — она считается источником истины.",
            "",
        ]
        lines += _table(
            ["Строка", "Вид", "Ник из текста", "Ник из гиперссылки"],
            [
                [
                    f"{m.row} ({m.cell})",
                    _cell(m.kind.value),
                    _cell(m.text_handle) if m.text_handle else "не распознан",
                    _cell(m.link_handle),
                ]
                for m in seed.mismatches
            ],
        )
        lines.append("")

    if seed.quarantined:
        lines += ["### Карантин: строки, не взятые в работу", ""]
        lines += _table(
            ["Строка", "Причина", "Что именно", "Содержимое ячейки"],
            [
                [f"{q.row} ({q.cell})", _cell(q.reason.value), _cell(q.detail), _cell(q.text, 80)]
                for q in seed.quarantined
            ],
        )
        lines.append("")

    if seed.warnings:
        lines += ["### Предупреждения при чтении таблицы", ""]
        lines += [f"- {w}" for w in seed.warnings]
        lines.append("")

    return lines


def _section_persona(report: RunReport) -> list[str]:
    lines = ["## 3. Портрет эталонного блогера", ""]
    persona = report.persona
    if persona is None:
        lines += ["Шаг не выполнялся — портрет не строился.", ""]
        return lines

    if persona.reused:
        lines.append("Портрет взят из сохранённого состояния прошлого прогона, заново не строился.")
        lines.append("")
    if persona.path:
        lines += [f"Файл портрета: `{persona.path}`", ""]

    lines += _table(
        ["Поле", "Значение"],
        [
            ["Общий знаменатель", _cell(persona.common_denominator, 400)],
            ["Чем портрет не является", _cell(persona.what_it_is_not, 400)],
            ["Гипотеза о продукте", _cell(persona.product_category, 200)],
            ["Диапазон подписчиков", _cell(persona.followers_range)],
        ],
    )
    lines.append("")

    if persona.stop_factors:
        lines += ["**Стоп-факторы:**", ""] + [f"- {s}" for s in persona.stop_factors] + [""]
    if persona.search_queries:
        lines += ["**Поисковые запросы из портрета:**", ""] + [f"- {q}" for q in persona.search_queries] + [""]
    if persona.data_gaps:
        lines += ["**Чего не хватило модели:**", ""] + [f"- {g}" for g in persona.data_gaps] + [""]

    return lines


def _section_candidates(report: RunReport) -> list[str]:
    lines = ["## 4. Кандидаты и проверка существования", ""]
    discovery = report.discovery
    if discovery is None:
        lines += ["Шаг не выполнялся — кандидаты не искались.", ""]
        return lines

    lines += _table(
        ["Показатель", "Значение"],
        [
            ["Запрошено подтверждённых", _num(discovery.requested)],
            ["Заходов к модели", _num(discovery.rounds)],
            ["Предложено моделью (после отсева дублей и известных)", _num(discovery.proposed)],
            ["Подтверждено проверкой", _num(discovery.confirmed)],
            ["Не существует", _num(discovery.rejected)],
            ["Проверить не удалось", _num(discovery.unverified)],
            ["Отсеяно по портрету кодом", _num(discovery.filtered)],
        ],
    )
    lines.append("")

    if discovery.confirmed < discovery.requested:
        lines += [
            f"Подтверждённых меньше запрошенного ({discovery.confirmed} из {discovery.requested}). "
            "«Проверить не удалось» — это не отказ: таких кандидатов стоит прогнать повторно.",
            "",
        ]

    for status in CandidateStatus:
        group = report.by_status(status)
        if not group:
            continue
        lines += [f"### {_STATUS_TITLES[status]}: {len(group)}", ""]
        lines += _table(
            ["Кандидат", "Ссылка", "Подписчиков", "ER, %", "Постов собрано", "Причина / чем похож"],
            [
                [
                    _cell(c.key),
                    _cell(c.url),
                    _num(c.followers),
                    _num(c.er),
                    _num(c.posts_collected),
                    _cell(c.reason or c.why),
                ]
                for c in group
            ],
        )
        lines.append("")

    return lines


def _section_scoring(report: RunReport) -> list[str]:
    lines = ["## 5. Оценки кандидатов", ""]
    scored = report.scored
    if not scored:
        lines += ["Шаг не выполнялся — кандидатов не оценивали.", ""]
        return lines

    rows = []
    for c in scored:
        s = c.scoring
        assert s is not None  # гарантируется свойством scored
        if s.error:
            rows.append([_cell(c.key), "—", "—", "—", "—", "нет", _cell(s.error, 120)])
            continue
        rows.append(
            [
                _cell(c.key),
                _num(s.total_score),
                _cell(s.verdict),
                _num(s.model_total_score),
                _cell(s.model_verdict),
                "да" if (s.corrected or s.score_changed or s.verdict_changed) else "нет",
                _cell(s.verdict_reason, 120),
            ]
        )

    lines += _table(
        ["Кандидат", "Балл (код)", "Вердикт (код)", "Балл модели", "Вердикт модели", "Правка кодом", "Обоснование"],
        rows,
    )
    lines.append("")

    detailed = [c for c in scored if c.scoring is not None and c.scoring.axes]
    if detailed:
        lines += ["### Баллы по осям", ""]
        lines += _table(
            ["Кандидат", "Визуал", "Подача", "Темы", "Аудитория", "Метрики"],
            [
                [
                    _cell(c.key),
                    _num(c.scoring.axes.get("visual")),
                    _num(c.scoring.axes.get("delivery")),
                    _num(c.scoring.axes.get("topics")),
                    _num(c.scoring.axes.get("audience")),
                    _num(c.scoring.axes.get("metrics")),
                ]
                for c in detailed
                if c.scoring is not None
            ],
        )
        lines.append("")

    flagged = [c for c in scored if c.scoring is not None and c.scoring.red_flags]
    if flagged:
        lines += ["### Красные флаги", ""]
        for c in flagged:
            assert c.scoring is not None
            lines.append(f"- **{c.key}**")
            lines += [f"  - {flag}" for flag in c.scoring.red_flags]
        lines.append("")

    return lines


def _section_corrections(report: RunReport) -> list[str]:
    """Обязательный раздел: где код разошёлся с моделью и почему.

    Строится только по `ScoringReport`/`OfferReport`, то есть по полям
    `ScoringOutcome` и `OfferOutcome`. Пустой результат тоже проговаривается
    словами — раздел не исчезает из отчёта.
    """
    lines = ["## 6. Исправления кодом", ""]

    if not report.scored:
        lines += ["Оценок в этом прогоне не было — исправлять было нечего.", ""]
        return lines

    corrected = report.corrected
    if not corrected:
        lines += [
            "Ни одной правки: пересчитанный балл совпал с ответом модели, "
            "жёсткие правила раздела 5 `prompts/02_scoring.md` не нарушались.",
            "",
        ]
    else:
        lines += [
            f"Код разошёлся с моделью по {len(corrected)} кандидат(ам) из {len(report.scored)}. "
            "Балл всегда пересчитывается из осей и весов, вердикт приводится к жёстким "
            "правилам раздела 5 `prompts/02_scoring.md`.",
            "",
        ]
        rows = []
        for c in corrected:
            s = c.scoring
            assert s is not None
            what = []
            if s.score_changed:
                what.append(f"балл {s.model_total_score} → {s.total_score}")
            if s.verdict_changed:
                what.append(f"вердикт {s.model_verdict} → {s.verdict}")
            if not what:
                what.append("значения совпали, но нарушения зафиксированы")
            rows.append([_cell(c.key), _cell("; ".join(what), 120), _cell("; ".join(s.violations) or "—", 300)])
        lines += _table(["Кандидат", "Что изменено", "Нарушенные правила"], rows)
        lines.append("")

    dirty = [c for c in report.candidates if c.offer is not None and c.offer.violations]
    if dirty:
        lines += [
            "### Письма, не прошедшие независимую проверку",
            "",
            "Повторный вызов модели нарушения не устранил — письмо сохранено как есть, "
            "с пометкой. Такие черновики нельзя брать не глядя.",
            "",
        ]
        lines += _table(
            ["Кандидат", "Что осталось не так"],
            [
                [_cell(c.key), _cell("; ".join(c.offer.violations), 300)]
                for c in dirty
                if c.offer is not None
            ],
        )
        lines.append("")

    retried = [c for c in report.candidates if c.offer is not None and (c.offer.attempts or 0) > 1]
    if retried:
        lines += [
            "Письма, переписанные повторным вызовом после проверки кодом: "
            + ", ".join(c.key for c in retried)
            + ".",
            "",
        ]

    return lines


def _section_offers(report: RunReport) -> list[str]:
    lines = ["## 7. Черновики писем", ""]
    with_offers = report.with_offers
    skipped = [c for c in report.candidates if c.offer is not None and c.offer.skipped_reason]
    failed = [c for c in report.candidates if c.offer is not None and c.offer.error]

    if not (with_offers or skipped or failed):
        lines += ["Шаг не выполнялся — письма не генерировались.", ""]
        return lines

    lines += [
        "**Письма только сохранены. Инструмент ничего не отправляет** — ни в директ, "
        "ни в мессенджер, ни по почте. Статья 18 ФЗ «О рекламе» требует предварительного "
        "согласия адресата, и доказывать его обязан отправитель. Решение об отправке "
        "принимает человек.",
        "",
    ]

    for c in with_offers:
        offer = c.offer
        assert offer is not None
        lines += [f"### {c.key}", ""]
        lines += _table(
            ["Поле", "Значение"],
            [
                ["Площадка письма", _cell(offer.platform_variant)],
                ["Тема", _cell(offer.subject)],
                ["Длина, знаков", _num(offer.char_count)],
                ["Вызовов модели", _num(offer.attempts)],
                ["Замечания проверки кода", _cell("; ".join(offer.violations) or "нет", 300)],
            ],
        )
        lines.append("")
        lines += _quote(offer.body or "")
        lines.append("")

    if skipped:
        lines += ["### Кому письмо не писалось", ""]
        lines += _table(
            ["Кандидат", "Причина"],
            [[_cell(c.key), _cell(c.offer.skipped_reason, 200)] for c in skipped if c.offer is not None],
        )
        lines.append("")

    if failed:
        lines += ["### Где шаг письма упал", ""]
        lines += _table(
            ["Кандидат", "Ошибка"],
            [[_cell(c.key), _cell(c.offer.error, 300)] for c in failed if c.offer is not None],
        )
        lines.append("")

    return lines


def _section_attention(report: RunReport) -> list[str]:
    """Короткий список того, что человек обязан посмотреть глазами."""
    points: list[str] = []

    seed = report.seed
    if seed is not None and seed.quarantined:
        points.append(
            f"карантин таблицы — {len(seed.quarantined)} строк(и): решение вернуть строку в работу за человеком"
        )
    if seed is not None and seed.mismatches:
        points.append(
            f"восстановленные по гиперссылке ники — {len(seed.mismatches)}: код взял адрес, подтвердить нужно глазами"
        )
    unverified = report.by_status(CandidateStatus.UNVERIFIED)
    if unverified:
        points.append(
            f"кандидаты «проверить не удалось» — {len(unverified)}: это отложенное решение, а не отказ"
        )
    if report.corrected:
        points.append(
            f"правки кода поверх модели — {len(report.corrected)}: расхождение вердиктов стоит читать как "
            "сигнал о слабом месте портрета или промпта"
        )
    if report.with_offers:
        points.append(f"черновики писем — {len(report.with_offers)}: все до единого перед отправкой")

    lines = ["## 8. Что человек должен посмотреть глазами", ""]
    if points:
        lines += [f"{i}. {p}" for i, p in enumerate(points, start=1)]
    else:
        lines.append("Точек контроля не набралось: прогон не дал ни карантина, ни кандидатов, ни писем.")
    lines.append("")
    return lines


def _section_journal(report: RunReport) -> list[str]:
    lines = ["## 9. Журнал прогона", ""]

    if report.steps:
        lines += _table(
            ["Шаг", "Статус", "Подробности"],
            [[_cell(s.name), _cell(s.status.value), _cell(s.detail, 200)] for s in report.steps],
        )
        lines.append("")

    if report.errors:
        lines += ["### Ошибки", ""] + [f"- {e}" for e in report.errors] + [""]
    if report.warnings:
        lines += ["### Предупреждения модулей", ""] + [f"- {w}" for w in report.warnings] + [""]
    if not report.errors and not report.warnings:
        lines += ["Ошибок и предупреждений не зафиксировано.", ""]

    return lines


# --- Публичный интерфейс ------------------------------------------------------


def build_report(report: RunReport) -> str:
    """Сформировать итоговый отчёт по прогону в markdown — основной вид отчёта.

    Заглушка модуля принимала `list[Candidate]`; сигнатура расширена под
    реальные данные прогона: одними кандидатами не описать ни карантин таблицы,
    ни правки кода поверх модели, ни причину, по которой шаг не выполнялся.
    Других вызывающих у прежней сигнатуры не было (`grep build_report`).
    """
    mode = "сухой прогон (без обращений к модели)" if report.dry_run else "боевой прогон"
    finished = report.finished_at or report.started_at

    lines: list[str] = [
        "# Отчёт о прогоне blogger-scout",
        "",
        *_table(
            ["Параметр", "Значение"],
            [
                ["Начало", report.started_at.isoformat(timespec="seconds")],
                ["Окончание", finished.isoformat(timespec="seconds")],
                ["Режим", mode],
                ["Ограничение кандидатов", _num(report.limit)],
                ["Площадки", _cell(", ".join(report.platforms) if report.platforms else None)],
                ["Каталог состояния", _cell(report.state_dir)],
            ],
        ),
        "",
    ]

    if report.dry_run:
        lines += [
            "> Сухой прогон: ответы модели подставные, профили читаются из `fixtures/`. "
            "Он показывает, что цепочка сшита и доходит до конца, но его цифры "
            "**не являются результатом работы по реальным данным**.",
            "",
        ]

    lines += ["## 1. Что было выполнено", ""]
    if report.steps:
        lines += _table(
            ["Шаг", "Статус", "Подробности"],
            [[_cell(s.name), _cell(s.status.value), _cell(s.detail, 200)] for s in report.steps],
        )
    else:
        lines.append("Ни один шаг не отмечен как выполненный.")
    lines.append("")

    lines += _section_seed(report)
    lines += _section_persona(report)
    lines += _section_candidates(report)
    lines += _section_scoring(report)
    lines += _section_corrections(report)
    lines += _section_offers(report)
    lines += _section_attention(report)
    lines += _section_journal(report)

    return "\n".join(lines).rstrip() + "\n"


def build_report_json(report: RunReport) -> str:
    """Тот же отчёт в машинном виде: полный дамп `RunReport` без потерь."""
    return json.dumps(report.model_dump(mode="json"), ensure_ascii=False, indent=2) + "\n"


def save_report(
    report: RunReport, directory: str | Path, *, basename: str = "report"
) -> ReportPaths:
    """Записать отчёт в каталог двумя файлами и вернуть пути к ним."""
    target = Path(directory)
    target.mkdir(parents=True, exist_ok=True)

    markdown_path = target / f"{basename}.md"
    json_path = target / f"{basename}.json"
    markdown_path.write_text(build_report(report), encoding="utf-8")
    json_path.write_text(build_report_json(report), encoding="utf-8")
    return ReportPaths(markdown=markdown_path, json=json_path)
