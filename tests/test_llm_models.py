"""Тесты моделей выходов языковой модели: портрет, скоринг, оффер.

Проверяется: разбор полного ответа, разбор ответа с null-полями (промпты
явно разрешают модели возвращать null вместо значения), срабатывание
жёстких правил из prompts/README.md («Двойная проверка на стороне кода»)
и пересчёт total_score.
"""

from __future__ import annotations

import copy

import pytest
from pydantic import ValidationError

from blogger_scout.models import (
    Axes,
    AxisWeights,
    Offer,
    OFFER_BODY_LENGTH_LIMITS,
    OFFER_SUBJECT_MAX_LENGTH,
    Persona,
    PlatformVariant,
    PriceSegmentGuess,
    ScoringResult,
    Verdict,
    check_offer_length,
    check_persona_alternatives,
    recompute_total_score,
    validate_scoring,
)


# --- Фикстуры-словари: форма ровно как в схемах промптов -------------------


def _full_persona_dict() -> dict:
    return {
        "visual_style": {
            "palette": {
                "statement": "палитра песочный/охра/молочный, насыщенность приглушена",
                "evidence": [
                    {"handle": "anna_home", "source": "p3", "detail": "кадр без вспышки, тёплый свет"}
                ],
                "prevalence": "most",
                "confidence": "high",
            },
            "lighting": None,
            "composition": None,
            "editing_pace": None,
            "camera_style": None,
        },
        "delivery": {
            "tone": None,
            "address_to_viewer": None,
            "speech_pace": None,
            "staging_level": None,
            "humor": None,
        },
        "content": {"themes": [], "formats": [], "signature_devices": []},
        "audience": {
            "who_watches": None,
            "signals_from_comments": None,
            "inferred_demographics": None,
            "not_derivable": ["пол зрителей", "возраст зрителей"],
        },
        "quant_ranges": {
            "er_basis": "Instagram — (лайки+комментарии)/подписчики*100",
            "followers": {
                "min": 10000,
                "max": 50000,
                "median": 25000,
                "sample_handles": ["anna_home"],
                "note": None,
            },
            "engagement_percent": None,
            "posts_per_week": None,
            "per_platform": [
                {"platform": "instagram", "followers": None, "engagement_percent": None, "note": None}
            ],
        },
        "common_denominator": {
            "statement": "Съёмка при естественном свете без вспышки, приглушённая палитра.",
            "why_it_matters": "узнаваемость в ленте",
            "holds_for": ["anna_home", "lera.slow"],
            "evidence": [
                {"handle": "anna_home", "source": "p3", "detail": "естественный свет"},
                {"handle": "lera.slow", "source": "p2", "detail": "приглушённая палитра"},
            ],
            "counterexamples": [],
            "what_it_is_not": "не про минимализм в целом",
        },
        "stop_factors": [
            {
                "factor": "яркая насыщенная палитра",
                "how_to_detect": "цветовой разбор кадров",
                "severity": "hard",
                "why": "противоречит палитре портрета",
            },
            {
                "factor": "агрессивные продажи в каждом посте",
                "how_to_detect": "текст постов",
                "severity": "soft",
                "why": None,
            },
            {
                "factor": "постановочная студийная съёмка",
                "how_to_detect": "визуальный разбор",
                "severity": "soft",
                "why": "противоречит естественному свету",
            },
        ],
        "brand_hypothesis": {
            "reasoning": "от эстетики и аудитории эталонов к продукту...",
            "product_category": "уходовая косметика",
            "positioning": "натуральность",
            "target_audience": "женщины 25-40",
            "price_segment": {"guess": "средний", "reasoning": "судя по подаче и продукту"},
            "barter_ideas": [
                {
                    "what_we_give": "набор из 4 средств",
                    "what_we_ask": "1 Reels + 2 сторис",
                    "why_fits": "формат совпадает с контентом",
                },
                {
                    "what_we_give": "консультация с косметологом",
                    "what_we_ask": "упоминание в посте",
                    "why_fits": "тематика совпадает",
                },
            ],
            "outreach_tone": {"statement": "на равных", "do": ["коротко"], "dont": ["восклицания"]},
            "alternatives": [{"hypothesis": "бренд одежды", "why_less_likely": "нет упоминаний одежды"}],
            "confidence": "medium",
        },
        "search_seeds": {
            "queries": ["уходовая косметика блогеры"],
            "hashtags": ["#skincare"],
            "platform_priority": [{"platform": "instagram", "reason": "больше эталонов оттуда"}],
            "exclude": ["контент про макияж"],
        },
        "data_gaps": [{"what_missing": "демография аудитории", "impact": "нельзя уточнить возраст"}],
    }


def _axes_dict(scores: tuple[int, int, int, int, int] = (70, 65, 80, 55, 48)) -> dict:
    keys = ["visual", "delivery", "topics", "audience", "metrics"]
    return {
        key: {
            "justification": f"обоснование по оси {key}",
            "evidence_refs": ["p1"],
            "confidence": "high",
            "score": score,
        }
        for key, score in zip(keys, scores)
    }


def _full_scoring_dict(
    total_score: float = 64.35,
    verdict: str = "maybe",
    red_flags: list[dict] | None = None,
    axes_scores: tuple[int, int, int, int, int] = (70, 65, 80, 55, 48),
) -> dict:
    return {
        "candidate_handle": "new_blogger",
        "platform": "instagram",
        "observations": [
            {
                "axis": "visual",
                "what_seen": "естественный свет в кадре",
                "source_ref": "p1",
                "matches_persona": "match",
            },
            {
                "axis": "metrics",
                "what_seen": "ER 3%",
                "source_ref": "metrics",
                "matches_persona": "partial",
            },
            {
                "axis": "delivery",
                "what_seen": "спокойный тон обращения",
                "source_ref": "p2",
                "matches_persona": "match",
            },
            {
                "axis": "topics",
                "what_seen": "тема ухода за собой",
                "source_ref": "p3",
                "matches_persona": "match",
            },
        ],
        "axes": _axes_dict(axes_scores),
        "red_flags": red_flags or [],
        "score_breakdown": "0.25*70 + 0.20*65 + 0.20*80 + 0.15*55 + 0.20*48 = 64.35",
        "total_score": total_score,
        "verdict": verdict,
        "verdict_reason": "частичное совпадение по нескольким осям",
        "what_would_change_verdict": "больше постов для оценки визуала",
        "data_gaps": ["комментарии не собраны"],
    }


def _offer_dict(
    platform_variant: str = "instagram_direct",
    body: str = "Смотрел ваш ролик про утреннюю рутину — зацепило, что без монтажа.",
    subject: str | None = None,
    char_count: int | None = None,
) -> dict:
    return {
        "platform_variant": platform_variant,
        "hooks_used": [
            {
                "detail": "ролик про утреннюю рутину одним кадром",
                "source_ref": "p1",
                "why_it_matters": "показывает продукт в реальном использовании",
            }
        ],
        "barter_offer": {
            "what_we_give": "набор из 4 средств",
            "what_we_ask": "1 Reels и 2 сторис",
            "format": "Reels",
            "timing": "в течение месяца",
        },
        "subject": subject,
        "body": body,
        "char_count": char_count if char_count is not None else len(body),
        "self_check": {
            "banned_phrases_found": [],
            "hooks_are_from_input": True,
            "no_invented_facts": True,
            "length_ok": True,
            "has_concrete_barter": True,
            "has_opt_out": True,
            "notes": None,
        },
    }


# --- Persona -----------------------------------------------------------------


def test_persona_full_response_parses() -> None:
    persona = Persona.model_validate(_full_persona_dict())

    assert persona.visual_style.palette is not None
    assert persona.visual_style.palette.prevalence == "most"
    assert persona.visual_style.lighting is None
    assert len(persona.stop_factors) == 3
    assert persona.brand_hypothesis.price_segment is not None
    assert persona.brand_hypothesis.price_segment.guess == PriceSegmentGuess.MID
    assert persona.search_seeds is not None
    assert persona.search_seeds.queries == ["уходовая косметика блогеры"]
    assert persona.data_gaps[0].what_missing == "демография аудитории"

    # Round-trip через JSON, как будет разбираться настоящий ответ Gemini.
    restored = Persona.model_validate_json(persona.model_dump_json())
    assert restored == persona


def test_persona_null_and_missing_fields_parse() -> None:
    data = copy.deepcopy(_full_persona_dict())

    # search_seeds необязателен по схеме — модель может не прислать ключ вовсе.
    del data["search_seeds"]
    # price_segment не входит в required brand_hypothesis.
    del data["brand_hypothesis"]["price_segment"]
    # alternatives обязателен ключом (раздел 8, п.8 требует альтернативу), но
    # пустой список внутри него не роняет разбор — это ловит check_persona_alternatives.
    data["brand_hypothesis"]["alternatives"] = []
    # Признаков и диапазонов может не быть вовсе — Trait/Range целиком null.
    data["quant_ranges"]["followers"] = None
    data["stop_factors"] = []
    data["common_denominator"]["counterexamples"] = []
    data["audience"]["not_derivable"] = []

    persona = Persona.model_validate(data)

    assert persona.search_seeds is None
    assert persona.brand_hypothesis.price_segment is None
    assert persona.brand_hypothesis.alternatives == []
    assert persona.quant_ranges.followers is None
    assert persona.stop_factors == []
    assert persona.visual_style.lighting is None


def test_persona_brand_hypothesis_requires_alternatives_key() -> None:
    # alternatives обязателен схемой (раздел 6 + чеклист раздела 8, п.8) —
    # отсутствие ключа целиком должно ронять разбор, в отличие от пустого списка.
    data = copy.deepcopy(_full_persona_dict())
    del data["brand_hypothesis"]["alternatives"]

    with pytest.raises(ValidationError):
        Persona.model_validate(data)


def test_check_persona_alternatives_ok_when_present() -> None:
    persona = Persona.model_validate(_full_persona_dict())

    assert check_persona_alternatives(persona) == []


def test_check_persona_alternatives_flags_empty_list() -> None:
    data = copy.deepcopy(_full_persona_dict())
    data["brand_hypothesis"]["alternatives"] = []
    persona = Persona.model_validate(data)

    violations = check_persona_alternatives(persona)
    assert any("alternatives" in v for v in violations)


# --- Scoring -------------------------------------------------------------


def test_scoring_full_response_parses() -> None:
    scoring = ScoringResult.model_validate(_full_scoring_dict())

    assert scoring.candidate_handle == "new_blogger"
    assert scoring.axes.visual.score == 70
    assert scoring.verdict == Verdict.MAYBE
    assert scoring.red_flags == []

    restored = ScoringResult.model_validate_json(scoring.model_dump_json())
    assert restored == scoring


def test_scoring_null_and_missing_fields_parse() -> None:
    data = _full_scoring_dict()
    del data["platform"]  # platform не входит в required схемы
    data["what_would_change_verdict"] = None
    data["data_gaps"] = []
    data["observations"] = []

    scoring = ScoringResult.model_validate(data)

    assert scoring.platform is None
    assert scoring.what_would_change_verdict is None
    assert scoring.data_gaps == []
    assert scoring.observations == []


def test_recompute_total_score_default_weights() -> None:
    axes = Axes.model_validate(_axes_dict((70, 65, 80, 55, 48)))
    # 0.25*70 + 0.20*65 + 0.20*80 + 0.15*55 + 0.20*48 = 64.35
    assert recompute_total_score(axes) == 64.35


def test_recompute_total_score_custom_weights() -> None:
    weights = AxisWeights(visual=0.5, delivery=0.5, topics=0, audience=0, metrics=0)
    axes = Axes.model_validate(_axes_dict((80, 60, 0, 0, 0)))
    assert recompute_total_score(axes, weights) == 70.0


def test_validate_scoring_accepts_matching_total_score() -> None:
    scoring = ScoringResult.model_validate(_full_scoring_dict(total_score=64.35, verdict="maybe"))
    result = validate_scoring(scoring)

    assert result.is_valid
    assert result.violations == []
    assert result.recomputed_total_score == 64.35


def test_validate_scoring_flags_total_score_mismatch() -> None:
    # Арифметике модели не доверяют (prompts/README.md): 90 не сходится с 64.35.
    scoring = ScoringResult.model_validate(_full_scoring_dict(total_score=90.0, verdict="maybe"))
    result = validate_scoring(scoring)

    assert not result.is_valid
    assert any("расходится" in v for v in result.violations)


def test_validate_scoring_high_flag_caps_score_and_forbids_take() -> None:
    high_flag = {
        "type": "bought_followers",
        "detail": "подписок в 10 раз больше подписчиков",
        "evidence": "following=50000, followers=5000",
        "severity": "high",
    }
    scoring = ScoringResult.model_validate(
        _full_scoring_dict(total_score=64.35, verdict="take", red_flags=[high_flag])
    )
    result = validate_scoring(scoring)

    assert not result.is_valid
    assert any("выше потолка" in v for v in result.violations)
    assert any("verdict='take' запрещён" in v for v in result.violations)


def test_validate_scoring_high_flag_within_cap_and_non_take_verdict_is_ok() -> None:
    high_flag = {
        "type": "dead_audience",
        "detail": "комментарии — только эмодзи",
        "evidence": "top_comments",
        "severity": "high",
    }
    low_axes = (30, 30, 30, 30, 30)  # пересчитанный total_score = 30.0, ниже потолка 40
    scoring = ScoringResult.model_validate(
        _full_scoring_dict(
            total_score=30.0, verdict="reject", red_flags=[high_flag], axes_scores=low_axes
        )
    )
    result = validate_scoring(scoring)

    assert result.is_valid
    assert result.violations == []


def test_validate_scoring_hard_stop_factor_hit_caps_score_and_requires_reject() -> None:
    # Раздел 5, правило 2: жёсткий стоп-фактор портрета -> total_score не выше 30
    # и verdict обязан быть "reject". Красный флаг type="stop_factor_hit" с его
    # собственным severity="high" — сигнал именно жёсткого (не мягкого) совпадения.
    hard_stop_flag = {
        "type": "stop_factor_hit",
        "detail": "яркая насыщенная палитра — совпадает со стоп-фактором портрета",
        "evidence": "визуальный разбор p2, p4",
        "severity": "high",
    }
    scoring = ScoringResult.model_validate(
        _full_scoring_dict(total_score=64.35, verdict="maybe", red_flags=[hard_stop_flag])
    )
    result = validate_scoring(scoring)

    assert not result.is_valid
    assert any("выше потолка" in v for v in result.violations)
    assert any("reject" in v for v in result.violations)


def test_validate_scoring_hard_stop_factor_hit_within_cap_and_reject_verdict_is_ok() -> None:
    hard_stop_flag = {
        "type": "stop_factor_hit",
        "detail": "постановочная студийная съёмка — совпадает со стоп-фактором портрета",
        "evidence": "визуальный разбор p1",
        "severity": "high",
    }
    low_axes = (25, 25, 25, 25, 25)  # пересчитанный total_score = 25.0, ниже потолка 30
    scoring = ScoringResult.model_validate(
        _full_scoring_dict(
            total_score=25.0, verdict="reject", red_flags=[hard_stop_flag], axes_scores=low_axes
        )
    )
    result = validate_scoring(scoring)

    assert result.is_valid
    assert result.violations == []


def test_validate_scoring_soft_stop_factor_hit_does_not_force_reject() -> None:
    # stop_factor_hit с severity ниже "high" читаем как совпадение с мягким
    # (severity="soft" в портрете) стоп-фактором — правило 2 на него не действует.
    soft_stop_flag = {
        "type": "stop_factor_hit",
        "detail": "агрессивные продажи в отдельных постах — мягкий стоп-фактор портрета",
        "evidence": "тексты p3, p6",
        "severity": "medium",
    }
    scoring = ScoringResult.model_validate(
        _full_scoring_dict(total_score=64.35, verdict="maybe", red_flags=[soft_stop_flag])
    )
    result = validate_scoring(scoring)

    assert result.is_valid
    assert result.violations == []


def test_validate_scoring_two_low_confidence_axes_forbid_take_verdict() -> None:
    # Раздел 5, правило 3: 2+ оси с confidence="low" -> verdict не выше "maybe".
    data = _full_scoring_dict(total_score=64.35, verdict="take")
    data["axes"]["audience"]["confidence"] = "low"
    data["axes"]["metrics"]["confidence"] = "low"
    scoring = ScoringResult.model_validate(data)
    result = validate_scoring(scoring)

    assert not result.is_valid
    assert any("confidence='low'" in v for v in result.violations)


def test_validate_scoring_two_low_confidence_axes_with_maybe_verdict_is_ok() -> None:
    data = _full_scoring_dict(total_score=64.35, verdict="maybe")
    data["axes"]["audience"]["confidence"] = "low"
    data["axes"]["metrics"]["confidence"] = "low"
    scoring = ScoringResult.model_validate(data)
    result = validate_scoring(scoring)

    assert result.is_valid
    assert result.violations == []


def test_validate_scoring_single_low_confidence_axis_does_not_forbid_take_verdict() -> None:
    # Ровно одна ось с confidence="low" — правило 3 требует "две и более".
    data = _full_scoring_dict(total_score=64.35, verdict="take")
    data["axes"]["metrics"]["confidence"] = "low"
    scoring = ScoringResult.model_validate(data)
    result = validate_scoring(scoring)

    assert result.is_valid
    assert result.violations == []


# --- Offer -----------------------------------------------------------------


def test_offer_full_response_parses_email() -> None:
    data = _offer_dict(
        platform_variant="email",
        body="Смотрел ваш ролик про утреннюю рутину одним кадром — редко кто так снимает.",
        subject="Про уходовую косметику для блога",
    )
    offer = Offer.model_validate(data)

    assert offer.platform_variant == PlatformVariant.EMAIL
    assert offer.subject == "Про уходовую косметику для блога"
    assert offer.hooks_used[0].source_ref == "p1"

    restored = Offer.model_validate_json(offer.model_dump_json())
    assert restored == offer


def test_offer_null_fields_parse() -> None:
    data = _offer_dict(platform_variant="instagram_direct", body="Коротко и по делу.", subject=None)
    data["barter_offer"]["timing"] = None
    data["self_check"]["notes"] = None

    offer = Offer.model_validate(data)

    assert offer.subject is None
    assert offer.barter_offer.timing is None
    assert offer.self_check.notes is None


def test_check_offer_length_ok_within_limits() -> None:
    for variant, limit in OFFER_BODY_LENGTH_LIMITS.items():
        body = "а" * (limit - 10)
        subject = "Тема письма про сотрудничество" if variant == PlatformVariant.EMAIL else None
        offer = Offer.model_validate(_offer_dict(platform_variant=variant.value, body=body, subject=subject))

        assert check_offer_length(offer) == []


def test_check_offer_length_violation_body_too_long() -> None:
    for variant, limit in OFFER_BODY_LENGTH_LIMITS.items():
        body = "а" * (limit + 50)
        subject = "Тема письма про сотрудничество" if variant == PlatformVariant.EMAIL else None
        offer = Offer.model_validate(_offer_dict(platform_variant=variant.value, body=body, subject=subject))

        violations = check_offer_length(offer)
        assert any("body длиннее лимита" in v for v in violations)


def test_check_offer_length_email_requires_subject() -> None:
    offer = Offer.model_validate(_offer_dict(platform_variant="email", body="короткое письмо", subject=None))
    violations = check_offer_length(offer)

    assert any("обязателен subject" in v for v in violations)


def test_check_offer_length_subject_too_long() -> None:
    long_subject = "а" * (OFFER_SUBJECT_MAX_LENGTH + 1)
    offer = Offer.model_validate(_offer_dict(platform_variant="email", body="письмо", subject=long_subject))
    violations = check_offer_length(offer)

    assert any(f"длиннее {OFFER_SUBJECT_MAX_LENGTH}" in v for v in violations)


def test_check_offer_length_subject_forbidden_outside_email() -> None:
    offer = Offer.model_validate(_offer_dict(platform_variant="telegram", body="письмо", subject="Тема"))
    violations = check_offer_length(offer)

    assert any("должен быть null" in v for v in violations)
