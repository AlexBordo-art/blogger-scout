"""Тесты scoring.py: пересчёт total_score, жёсткие правила раздела 5, устойчивость пакета.

Офлайн: GeminiClient не создаётся вовсе, вместо него в score_candidate передаётся
`_FakeLLMClient` — заглушка на уровне публичного интерфейса (`run_prompt`), без
подмены genai.Client/кэша (это уже покрыто tests/test_llm.py).
"""

from __future__ import annotations

from typing import Any

import pytest

from blogger_scout.llm import LLMError
from blogger_scout.models import AxisWeights
from blogger_scout.scoring import ScoringError, score_candidate, score_candidates


# --- Заглушка клиента ---------------------------------------------------------


class _FakeLLMClient:
    """Заглушка GeminiClient: отдаёт заранее заданные ответы run_prompt по очереди."""

    def __init__(self, *responses: dict | Exception) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def run_prompt(self, prompt_name, variables, *, images=None, temperature=None, cache_key=None, use_cache=True):
        self.calls.append({"prompt_name": prompt_name, "variables": variables, "cache_key": cache_key})
        if not self._responses:
            raise AssertionError("run_prompt вызван больше раз, чем ожидалось тестом")
        result = self._responses.pop(0)
        if isinstance(result, Exception):
            raise result
        return result


def _axis(score: int, confidence: str = "high") -> dict:
    return {
        "justification": "тест",
        "evidence_refs": ["p1"],
        "confidence": confidence,
        "score": score,
    }


def _scoring_payload(**overrides: Any) -> dict:
    """Базовый валидный ответ промпта 02: все оси по 70, веса по умолчанию -> total=70."""
    payload = {
        "candidate_handle": "blogger1",
        "platform": "instagram",
        "observations": [],
        "axes": {
            "visual": _axis(70),
            "delivery": _axis(70),
            "topics": _axis(70),
            "audience": _axis(70),
            "metrics": _axis(70),
        },
        "red_flags": [],
        "score_breakdown": "0.25*70 + 0.20*70 + 0.20*70 + 0.15*70 + 0.20*70 = 70.0",
        "total_score": 70.0,
        "verdict": "take",
        "verdict_reason": "уверенное совпадение по всем осям",
        "what_would_change_verdict": None,
        "data_gaps": [],
    }
    payload.update(overrides)
    return payload


def _red_flag(type_: str, severity: str) -> dict:
    return {"type": type_, "detail": "числа тут", "evidence": "post p1", "severity": severity}


# --- Пересчёт total_score кодом -----------------------------------------------


def test_total_score_always_taken_from_recompute_not_model() -> None:
    """total_score в результате — не то, что прислала модель, а пересчитанное кодом."""
    payload = _scoring_payload(total_score=70.3)  # расхождение 0.3 — в пределах допуска validate_scoring
    client = _FakeLLMClient(payload)

    outcome = score_candidate({"handle": "blogger1"}, {}, client=client)

    assert outcome.scoring.total_score == pytest.approx(70.0)
    assert outcome.model_total_score == pytest.approx(70.3)
    # Расхождение в пределах допуска validate_scoring — нарушений нет, но сам
    # факт правки балла кодом всё равно фиксируется (corrected=True).
    assert outcome.corrected is True
    assert outcome.violations == []


def test_arithmetic_violation_is_fixed_and_flagged() -> None:
    """Расхождение total_score сверх допуска — жёсткое нарушение, код фиксирует факт правки."""
    payload = _scoring_payload(total_score=10.0)  # реальная сумма по осям — 70.0
    client = _FakeLLMClient(payload)

    outcome = score_candidate({"handle": "blogger1"}, {}, client=client)

    assert outcome.scoring.total_score == pytest.approx(70.0)
    assert outcome.corrected is True
    assert any("расходится" in v for v in outcome.violations)
    assert "исправлено кодом" in outcome.scoring.verdict_reason


# --- Жёсткие правила раздела 5 -------------------------------------------------


def test_high_severity_red_flag_caps_score_and_downgrades_verdict() -> None:
    payload = _scoring_payload(
        red_flags=[_red_flag("engagement_anomaly", "high")],
        verdict="take",
        total_score=70.0,
    )
    client = _FakeLLMClient(payload)

    outcome = score_candidate({"handle": "blogger1"}, {}, client=client)

    assert outcome.corrected is True
    assert outcome.scoring.total_score <= 40.0
    assert outcome.scoring.verdict != "take"
    assert any("severity=high" in v for v in outcome.violations)


def test_hard_stop_factor_forces_reject_and_caps_at_30() -> None:
    payload = _scoring_payload(
        red_flags=[_red_flag("stop_factor_hit", "high")],
        verdict="take",
        total_score=70.0,
    )
    client = _FakeLLMClient(payload)

    outcome = score_candidate({"handle": "blogger1"}, {}, client=client)

    assert outcome.corrected is True
    assert outcome.scoring.verdict == "reject"
    assert outcome.scoring.total_score <= 30.0
    assert any("стоп-фактор" in v for v in outcome.violations)


def test_two_low_confidence_axes_cap_verdict_at_maybe() -> None:
    payload = _scoring_payload(
        axes={
            "visual": _axis(70, confidence="low"),
            "delivery": _axis(70, confidence="low"),
            "topics": _axis(70),
            "audience": _axis(70),
            "metrics": _axis(70),
        },
        verdict="take",
        total_score=70.0,
    )
    client = _FakeLLMClient(payload)

    outcome = score_candidate({"handle": "blogger1"}, {}, client=client)

    assert outcome.corrected is True
    assert outcome.scoring.verdict == "maybe"
    # Правило про confidence не ограничивает total_score, только verdict.
    assert outcome.scoring.total_score == pytest.approx(70.0)
    assert any("confidence='low'" in v for v in outcome.violations)


def test_verdict_follows_recomputed_score_even_without_violations() -> None:
    """Вердикт выводится из пересчитанной суммы (правило 4), а не берётся у модели.

    Модель прислала "maybe" при сумме 70.0 — по правилу 4 раздела 5 это "take".
    Нарушений жёстких правил нет, но расхождение вердикта код показывает явно.
    """
    payload = _scoring_payload(verdict="maybe", total_score=70.0)
    client = _FakeLLMClient(payload)

    outcome = score_candidate({"handle": "blogger1"}, {}, client=client)

    assert outcome.violations == []
    assert outcome.model_verdict == "maybe"
    assert outcome.scoring.verdict == "take"
    assert outcome.corrected is True


def test_custom_weights_are_used_for_recompute_and_rendered_in_prompt() -> None:
    weights = AxisWeights(visual=0.5, delivery=0.2, topics=0.1, audience=0.1, metrics=0.1)
    payload = _scoring_payload(
        axes={
            "visual": _axis(100),
            "delivery": _axis(0),
            "topics": _axis(0),
            "audience": _axis(0),
            "metrics": _axis(0),
        },
        total_score=50.0,
    )
    client = _FakeLLMClient(payload)

    outcome = score_candidate({"handle": "blogger1"}, {}, weights=weights, client=client)

    assert outcome.scoring.total_score == pytest.approx(50.0)
    assert client.calls[0]["variables"]["weights"] == weights.model_dump()


# --- Разбор ответа --------------------------------------------------------------


def test_invalid_response_raises_scoring_error() -> None:
    broken_payload = {"candidate_handle": "x"}  # без обязательных полей схемы
    client = _FakeLLMClient(broken_payload)

    with pytest.raises(ScoringError):
        score_candidate({"handle": "blogger1"}, {}, client=client)


# --- Пакетная обработка ---------------------------------------------------------


def test_score_candidates_is_resilient_to_single_failure() -> None:
    client = _FakeLLMClient(
        _scoring_payload(candidate_handle="ok_one"),
        LLMError("сеть недоступна"),
        _scoring_payload(candidate_handle="ok_two"),
    )

    results = score_candidates(
        [{"handle": "ok_one"}, {"handle": "broken"}, {"handle": "ok_two"}], {}, client=client
    )

    assert len(results) == 3
    assert results[0] is not None and results[0].scoring.candidate_handle == "ok_one"
    assert results[1] is None
    assert results[2] is not None and results[2].scoring.candidate_handle == "ok_two"


def test_score_candidates_one_call_per_candidate_not_batched() -> None:
    """Раздел 'НАЗНАЧЕНИЕ' промпта 02: один кандидат — один запрос, не пачка."""
    client = _FakeLLMClient(_scoring_payload(), _scoring_payload())

    score_candidates([{"handle": "a"}, {"handle": "b"}], {}, client=client)

    assert len(client.calls) == 2
    assert client.calls[0]["variables"]["candidate"] == {"handle": "a"}
    assert client.calls[1]["variables"]["candidate"] == {"handle": "b"}
