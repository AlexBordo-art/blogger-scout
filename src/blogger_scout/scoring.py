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

* Правило 4 того же раздела ("total_score >= 70 -> take; 45-69 -> maybe;
  <45 -> reject") тоже применяется кодом — `_verdict_from_score`. Раньше оно
  намеренно не форсировалось, и вердикт брался у модели как есть; на живых
  прогонах это давало отчёт, где балл пересчитан кодом, а вердикт рядом —
  от модельной арифметики, которая с этим баллом разошлась. Порог тут ничего
  не ослабляет: границы взяты из промпта и применяются к тому же числу,
  которое показано в отчёте, а потолки правил 1-3 остаются сверху.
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
    _MAYBE_SCORE_THRESHOLD,
    _TAKE_SCORE_THRESHOLD,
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


def _verdict_from_score(total: float) -> Verdict:
    """Правило 4 раздела 5: вердикт по ПЕРЕСЧИТАННОЙ кодом сумме.

    Раньше это правило намеренно не форсировалось, и вердикт брался у модели
    как есть. На живых прогонах это давало прямое противоречие в отчёте:
    total_score в карточке — пересчитанный кодом, а вердикт рядом — от
    модельной арифметики, которая с ним разошлась. Порог здесь ничего не
    ослабляет: границы 70/45 взяты из самого промпта, применяются к тому же
    числу, что показано в отчёте, и остаются под потолками правил 1-3 ниже.
    """
    if total >= _TAKE_SCORE_THRESHOLD:
        return Verdict.TAKE
    if total >= _MAYBE_SCORE_THRESHOLD:
        return Verdict.MAYBE
    return Verdict.REJECT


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
        verdict = _verdict_from_score(total)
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

    # `corrected` = код изменил то, что вернула модель. Считается по факту
    # расхождения, а не по наличию нарушений: теперь вердикт выводится из
    # пересчитанной суммы (правило 4), поэтому он может разойтись с ответом
    # модели и при чистом `validate_scoring` — и молчать об этом нельзя.
    # Порог в сотую — чтобы разница округления не выдавалась за правку.
    corrected = (
        abs(corrected_total - scoring.total_score) > 0.01 or corrected_verdict != scoring.verdict
    )

    # Балл и вердикт в результате — ВСЕГДА из пересчёта, независимо от того,
    # считаем ли расхождение достойным упоминания. Приписку к обоснованию
    # добавляем только когда правка материальная (`corrected`).
    update: dict[str, Any] = {"total_score": corrected_total, "verdict": corrected_verdict}
    if corrected:
        note = "; ".join(validation.violations) if validation.violations else (
            f"вердикт выведен из пересчитанной суммы {corrected_total} "
            f"по правилу 4 раздела 5 (>= {_TAKE_SCORE_THRESHOLD:g} take, "
            f">= {_MAYBE_SCORE_THRESHOLD:g} maybe, ниже — reject)"
        )
        update["verdict_reason"] = (
            f"{scoring.verdict_reason} [исправлено кодом по правилам раздела 5: {note}]"
        )
    final_scoring = scoring.model_copy(update=update)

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
