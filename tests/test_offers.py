"""Тесты offers.py: отказ для reject, лимиты длины, независимая проверка анти-ИИ-чеклиста.

Офлайн: вместо GeminiClient — `_FakeLLMClient`, заглушка публичного интерфейса
(run_prompt/generate_json), без сети и без файлового кэша.
"""

from __future__ import annotations

from typing import Any

import pytest

from blogger_scout.offers import (
    OfferError,
    OfferNotEligibleError,
    find_banned_content,
    generate_offer,
)
from blogger_scout.models import PlatformVariant


# --- Заглушка клиента ---------------------------------------------------------


class _FakeLLMClient:
    """Заглушка GeminiClient: очереди ответов для run_prompt (попытка 1) и generate_json (повтор)."""

    def __init__(self, run_prompt_responses=(), generate_json_responses=()) -> None:
        self._run_prompt_responses = list(run_prompt_responses)
        self._generate_json_responses = list(generate_json_responses)
        self.run_prompt_calls: list[dict[str, Any]] = []
        self.generate_json_calls: list[dict[str, Any]] = []

    def run_prompt(self, prompt_name, variables, *, images=None, temperature=None, cache_key=None, use_cache=True):
        self.run_prompt_calls.append({"prompt_name": prompt_name, "variables": variables, "cache_key": cache_key})
        if not self._run_prompt_responses:
            raise AssertionError("run_prompt вызван больше раз, чем ожидалось тестом")
        result = self._run_prompt_responses.pop(0)
        if isinstance(result, Exception):
            raise result
        return result

    def generate_json(self, prompt, schema, *, images=None, temperature=None, cache_key=None, cache_prefix="json", use_cache=True):
        self.generate_json_calls.append({"prompt": prompt, "cache_key": cache_key})
        if not self._generate_json_responses:
            raise AssertionError("generate_json вызван больше раз, чем ожидалось тестом")
        result = self._generate_json_responses.pop(0)
        if isinstance(result, Exception):
            raise result
        return result


def _offer_payload(body: str, platform_variant: str = "instagram_direct", subject: str | None = None, **overrides: Any) -> dict:
    payload = {
        "platform_variant": platform_variant,
        "hooks_used": [{"detail": "ролик про завтрак", "source_ref": "p1", "why_it_matters": "совпадает с продуктом"}],
        "barter_offer": {
            "what_we_give": "набор из трёх средств",
            "what_we_ask": "один сторис",
            "format": "сторис",
            "timing": None,
        },
        "subject": subject,
        "body": body,
        "char_count": len(body),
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
    payload.update(overrides)
    return payload


_CLEAN_BODY = (
    "Смотрел ролик, где вы готовите завтрак за пять минут без монтажа. "
    "Мы делаем наборы специй для дома. "
    "Отправим три банки на пробу, взамен один сторис с процессом готовки. "
    "Сроков нет. Если не ваш формат — просто скажите."
)

_SCORING_TAKE = {"verdict": "take", "total_score": 75.0, "axes": {}, "observations": [], "red_flags": []}
_SCORING_MAYBE = {"verdict": "maybe", "total_score": 55.0, "axes": {}, "observations": [], "red_flags": []}
_SCORING_REJECT = {"verdict": "reject", "total_score": 20.0, "axes": {}, "observations": [], "red_flags": []}


# --- Отказ для reject ----------------------------------------------------------


def test_reject_verdict_does_not_call_model() -> None:
    client = _FakeLLMClient()  # пустые очереди: любой вызов -> AssertionError

    with pytest.raises(OfferNotEligibleError):
        generate_offer({"handle": "x"}, {}, _SCORING_REJECT, "instagram_direct", client=client)

    assert client.run_prompt_calls == []
    assert client.generate_json_calls == []


@pytest.mark.parametrize("scoring", [_SCORING_TAKE, _SCORING_MAYBE])
def test_take_and_maybe_verdicts_are_eligible(scoring: dict) -> None:
    client = _FakeLLMClient(run_prompt_responses=[_offer_payload(_CLEAN_BODY)])

    outcome = generate_offer({"handle": "x"}, {}, scoring, "instagram_direct", client=client)

    assert outcome.is_valid
    assert outcome.attempts == 1


def test_unknown_platform_variant_raises_before_calling_model() -> None:
    client = _FakeLLMClient()

    with pytest.raises(OfferError):
        generate_offer({"handle": "x"}, {}, _SCORING_TAKE, "carrier_pigeon", client=client)

    assert client.run_prompt_calls == []


# --- Чистое письмо с первой попытки --------------------------------------------


def test_clean_offer_returned_on_first_attempt() -> None:
    client = _FakeLLMClient(run_prompt_responses=[_offer_payload(_CLEAN_BODY)])

    outcome = generate_offer({"handle": "x"}, {}, _SCORING_TAKE, "instagram_direct", client=client)

    assert outcome.violations == []
    assert outcome.attempts == 1
    assert outcome.offer.body == _CLEAN_BODY
    assert len(client.generate_json_calls) == 0


# --- Независимая проверка не доверяет self_check модели -----------------------


def test_banned_phrase_detected_despite_clean_self_check() -> None:
    """self_check модели пустой (banned_phrases_found=[]), но фраза в body реально есть."""
    dirty_body = "Ваш контент вдохновляет нас каждый день. Отправим набор специй, взамен сторис."
    dirty_payload = _offer_payload(dirty_body)
    assert dirty_payload["self_check"]["banned_phrases_found"] == []  # модель "не заметила"

    client = _FakeLLMClient(
        run_prompt_responses=[dirty_payload],
        generate_json_responses=[_offer_payload(_CLEAN_BODY)],
    )

    outcome = generate_offer({"handle": "x"}, {}, _SCORING_TAKE, "instagram_direct", client=client)

    assert outcome.violations == []
    assert outcome.attempts == 2
    assert len(client.generate_json_calls) == 1
    retry_text = client.generate_json_calls[0]["prompt"]
    assert "ПОВТОРНАЯ ПОПЫТКА" in retry_text
    assert "запрещённый оборот" in retry_text


def test_persistent_violation_is_returned_with_explicit_flag_not_silently() -> None:
    """Повтор тоже не проходит — письмо возвращается, но с непустым violations, не тихо."""
    dirty_payload = _offer_payload("Ваш контент вдохновляет нас каждый день.")

    client = _FakeLLMClient(
        run_prompt_responses=[dirty_payload],
        generate_json_responses=[_offer_payload("И снова: ваш контент вдохновляет.")],
    )

    outcome = generate_offer({"handle": "x"}, {}, _SCORING_TAKE, "instagram_direct", client=client)

    assert outcome.attempts == 2
    assert not outcome.is_valid
    assert outcome.violations != []
    assert outcome.offer is not None  # результат возвращён, а не проглочен


# --- Лимиты длины/темы (models.check_offer_length) -----------------------------


def test_body_over_platform_limit_is_flagged() -> None:
    long_body = _CLEAN_BODY * 5  # заведомо больше 600 знаков директа
    client = _FakeLLMClient(
        run_prompt_responses=[_offer_payload(long_body)],
        generate_json_responses=[_offer_payload(long_body)],
    )

    outcome = generate_offer({"handle": "x"}, {}, _SCORING_TAKE, "instagram_direct", client=client)

    assert not outcome.is_valid
    assert any("длиннее лимита" in v for v in outcome.violations)


def test_email_without_subject_is_flagged() -> None:
    short_email_body = "Пишу коротко: понравился ваш ролик, есть предложение по бартеру."
    client = _FakeLLMClient(
        run_prompt_responses=[_offer_payload(short_email_body, platform_variant="email", subject=None)],
        generate_json_responses=[_offer_payload(short_email_body, platform_variant="email", subject=None)],
    )

    outcome = generate_offer({"handle": "x"}, {}, _SCORING_TAKE, "email", client=client)

    assert not outcome.is_valid
    assert any("обязателен subject" in v for v in outcome.violations)


# --- find_banned_content напрямую ----------------------------------------------


def test_find_banned_content_catches_fixed_phrase() -> None:
    violations = find_banned_content("Мы будем рады сотрудничеству.", PlatformVariant.EMAIL)
    assert any("мы будем рады" in v for v in violations)


def test_find_banned_content_catches_variable_construction() -> None:
    violations = find_banned_content("Это не просто продукт, а стиль жизни.", PlatformVariant.EMAIL)
    assert any("запрещённая конструкция" in v for v in violations)


def test_find_banned_content_catches_placeholder_brackets() -> None:
    violations = find_banned_content("Привет, [имя]! Пишу по поводу бартера.", PlatformVariant.EMAIL)
    assert any("заглушка" in v for v in violations)


def test_find_banned_content_catches_too_many_exclamations() -> None:
    violations = find_banned_content("Очень круто! Пишем вам! Ждём ответа!", PlatformVariant.TELEGRAM)
    assert any("восклицательных" in v for v in violations)


def test_find_banned_content_respects_platform_emoji_limits() -> None:
    body_with_two_emoji = "Понравился ролик 🔥 пишу с предложением 🎉"
    assert find_banned_content(body_with_two_emoji, PlatformVariant.EMAIL)
    # В директе/телеграме один эмодзи ещё можно, лимит только на "больше одного".
    assert not find_banned_content("Понравился ролик 🔥, есть предложение по бартеру.", PlatformVariant.TELEGRAM)


def test_find_banned_content_clean_body_has_no_violations() -> None:
    assert find_banned_content(_CLEAN_BODY, PlatformVariant.INSTAGRAM_DIRECT) == []
