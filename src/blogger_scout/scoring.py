"""Скоринг кандидатов относительно портрета идеального блогера (prompts/02_scoring.md).

Один вызов модели на одного кандидата — так задумано промптом (см. его шапку):
оценка не должна зависеть от того, каким по счёту кандидат попался и с кем
оказался рядом. Пакетная обработка (`score_candidates`) поэтому просто зовёт
`score_candidate` по одному в цикле, а не собирает кандидатов в один запрос.

``candidate`` здесь — dict, готовый под переменную ``candidate`` промпта 02
(структура описана в его шапке: handle/platform/url/bio/followers/metrics{...}
/posts[]/visual_analysis[]/top_comments). Адаптера из `models.Candidate` в этот
dict модуль не пишет: промпту нужны поля (`top_comments`, `visual_analysis`),
которых у `Candidate`/`Profile`/`Metrics` просто нет — их производят другие
шаги пайплайна (сбор комментариев, `video_analyzer.py`). Тот же приём
использует `persona.py` для `reference_profiles`.

ГЛАВНОЕ ПРАВИЛО (prompts/README.md, «Двойная проверка на стороне кода» +
prompts/02_scoring.md, раздел 5): арифметике и вердикту модели не доверяют.

* ``total_score`` в результате — ВСЕГДА пересчитан кодом из ``axes`` и весов
  (`models.recompute_total_score`), а не то, что вернула модель — это
  безусловно, а не только когда пересчёт разошёлся с ответом.
* Три жёстких правила раздела 5 (потолок 40 при red_flag severity=high,
  потолок 30 + verdict=reject при жёстком стоп-факторе, verdict не выше
  "maybe" при двух и более осях с confidence=low) проверяются
  `models.validate_scoring` и, если нарушены, ПРИМЕНЯЮТСЯ здесь поверх ответа
  модели — но не молча: `ScoringOutcome.corrected` и `.violations` явно
  говорят вызывающему коду и отчёту, что и почему было исправлено.

Правило "total_score >= 70 -> take; 45-69 -> maybe; <45 -> reject" (тоже
раздел 5, но без явного нарушения confidence/red-flag) здесь намеренно не
форсируется отдельно: `validate_scoring` его не проверяет (это базовая
рекомендация модели, а не жёсткое ограничение из трёх выше), и модуль не
изобретает проверку, которой нет в объявленном контракте `models.py`.
"""

from __future__ import annotations

import logging
from typing import Any, Sequence

from pydantic import BaseModel, ValidationError

from .config import Settings, get_settings
from .llm import GeminiClient, LLMError
from .models import (
    AxisWeights,
    Confidence,
    RedFlagSeverity,
    RedFlagType,
    ScoringResult,
    ScoringValidation,
    Verdict,
    _HARD_STOP_FACTOR_SCORE_CAP,
    _HIGH_FLAG_SCORE_CAP,
    _LOW_CONFIDENCE_AXES_THRESHOLD,
    recompute_total_score,
    validate_scoring,
)

logger = logging.getLogger(__name__)

PROMPT_NAME = "02_scoring"


class ScoringError(RuntimeError):
    """Кандидата оценить не удалось: сбой Gemini или ответ не по схеме промпта 02."""


class ScoringOutcome(BaseModel):
    """Результат `score_candidate`: приведённая к жёстким правилам оценка + факт правки.

    `scoring` — финальный результат: `total_score` всегда пересчитан кодом,
    `verdict`/`total_score` приведены в соответствие с жёсткими правилами
    раздела 5, если модель их нарушила.
    `model_total_score`/`model_verdict` — что вернула модель ДО исправления,
    для отчёта/аудита.
    `violations` — нарушения, которые нашёл `validate_scoring` на исходном
    ответе модели (пусто, если модель ничего не нарушила).
    `corrected` — True, если код изменил verdict и/или total_score по
    сравнению с ответом модели. Явный флаг специально для того, чтобы
    вызывающий код не подсовывал исправленный результат как есть — раздел
    задачи прямо требует не молчать об этом.
    """

    scoring: ScoringResult
    model_total_score: float
    model_verdict: Verdict
    violations: list[str] = []
    corrected: bool = False

    @property
    def is_valid(self) -> bool:
        return not self.violations


def _low_confidence_axis_count(scoring: ScoringResult) -> int:
    axes = scoring.axes
    return sum(
        1
        for axis_score in (axes.visual, axes.delivery, axes.topics, axes.audience, axes.metrics)
        if axis_score.confidence == Confidence.LOW
    )


def _apply_hard_rules(scoring: ScoringResult, weights: AxisWeights) -> tuple[float, Verdict]:
    """Пересчитать total_score и привести verdict к жёстким правилам раздела 5.

    Реализует те же три правила, что проверяет `models.validate_scoring`
    (потолок при red_flag high, потолок+reject при жёстком стоп-факторе,
    verdict не выше maybe при >=2 осях с низкой уверенностью) — но не только
    обнаруживает нарушение, а сразу возвращает исправленные значения.
    """
    total = recompute_total_score(scoring.axes, weights)

    has_high_flag = any(flag.severity == RedFlagSeverity.HIGH for flag in scoring.red_flags)
    has_hard_stop = any(
        flag.type == RedFlagType.STOP_FACTOR_HIT and flag.severity == RedFlagSeverity.HIGH
        for flag in scoring.red_flags
    )
    low_confidence_axes = _low_confidence_axis_count(scoring)

    if has_hard_stop:
        # Правило 2 — самое жёсткое: verdict=reject безусловно, независимо от
        # того, что скажут остальные правила.
        total = min(total, _HARD_STOP_FACTOR_SCORE_CAP)
        verdict = Verdict.REJECT
    else:
        verdict = scoring.verdict
        if has_high_flag:
            # Правило 1: потолок 40, verdict не может быть "take". Конкретной
            # замены правило не называет — снижаем на одну ступень до "maybe";
            # если после этого сумма всё равно ниже базового порога "maybe"
            # (45), это уже не наша забота — validate_scoring это не проверяет.
            total = min(total, _HIGH_FLAG_SCORE_CAP)
            if verdict == Verdict.TAKE:
                verdict = Verdict.MAYBE
        if low_confidence_axes >= _LOW_CONFIDENCE_AXES_THRESHOLD and verdict == Verdict.TAKE:
            # Правило 3: verdict не выше "maybe".
            verdict = Verdict.MAYBE

    return round(total, 2), verdict


def score_candidate(
    candidate: dict[str, Any],
    persona: dict[str, Any],
    *,
    weights: AxisWeights | None = None,
    client: GeminiClient | None = None,
    settings: Settings | None = None,
    cache_key: str | None = None,
) -> ScoringOutcome:
    """Оценить одного кандидата по портрету — один вызов промпта 02 на кандидата.

    `candidate`/`persona` — dict под переменные шаблона (см. шапку
    prompts/02_scoring.md); `persona` обычно берётся как есть из
    `persona.json` (`persona.load_persona(...).model_dump(mode="json")`).
    `weights` — веса осей; по умолчанию берутся из `AxisWeights()` (те же,
    что зашиты в шапку промпта) и используются и для рендера таблицы весов
    в самом промпте, и для пересчёта total_score кодом — чтобы одно и то же
    число не разъезжалось между текстом, который видит модель, и проверкой.

    Исключения: `ScoringError` — ответ модели не разобрался в `ScoringResult`;
    наследники `LLMError` — сбой самого вызова Gemini.
    """
    settings = settings or get_settings()
    resolved_weights = weights or AxisWeights()
    llm_client = client or GeminiClient(settings)

    variables = {
        "persona": persona,
        "candidate": candidate,
        "weights": resolved_weights.model_dump(),
    }
    payload = llm_client.run_prompt(PROMPT_NAME, variables, cache_key=cache_key)

    try:
        scoring = ScoringResult.model_validate(payload)
    except ValidationError as exc:
        raise ScoringError(
            f"Ответ Gemini не соответствует схеме промпта {PROMPT_NAME}: {exc}"
        ) from exc

    validation: ScoringValidation = validate_scoring(scoring, resolved_weights)
    corrected_total, corrected_verdict = _apply_hard_rules(scoring, resolved_weights)

    corrected = not validation.is_valid
    final_scoring = scoring
    if corrected:
        note = "; ".join(validation.violations)
        final_scoring = scoring.model_copy(
            update={
                "total_score": corrected_total,
                "verdict": corrected_verdict,
                "verdict_reason": (
                    f"{scoring.verdict_reason} "
                    f"[исправлено кодом по жёстким правилам раздела 5: {note}]"
                ),
            }
        )
    elif abs(corrected_total - scoring.total_score) > 1e-9:
        # Нарушения жёстких правил нет, но total_score всё равно ВСЕГДА берём
        # из пересчёта — арифметике модели не доверяют безусловно, даже когда
        # расхождение укладывается в допуск validate_scoring.
        final_scoring = scoring.model_copy(update={"total_score": corrected_total})

    return ScoringOutcome(
        scoring=final_scoring,
        model_total_score=scoring.total_score,
        model_verdict=scoring.verdict,
        violations=validation.violations,
        corrected=corrected,
    )


def score_candidates(
    candidates: Sequence[dict[str, Any]],
    persona: dict[str, Any],
    *,
    weights: AxisWeights | None = None,
    client: GeminiClient | None = None,
    settings: Settings | None = None,
) -> list[ScoringOutcome | None]:
    """Оценить список кандидатов; сбой на одном не должен ронять остальных.

    Возвращает список той же длины и в том же порядке, что `candidates`.
    `None` на месте кандидата означает, что оценить его не удалось (сбой
    Gemini или невалидный ответ) — причина уходит в лог warning, а не молча
    теряется. Каждый кандидат — отдельный вызов модели (см. модульный
    докстринг), поэтому один сбойный запрос не портит остальные.
    """
    settings = settings or get_settings()
    llm_client = client or GeminiClient(settings)

    results: list[ScoringOutcome | None] = []
    for candidate in candidates:
        handle = candidate.get("handle", "?") if isinstance(candidate, dict) else "?"
        try:
            results.append(
                score_candidate(
                    candidate, persona, weights=weights, client=llm_client, settings=settings
                )
            )
        except (ScoringError, LLMError) as exc:
            logger.warning("score_candidates: кандидат %s не оценён: %s", handle, exc)
            results.append(None)
    return results
