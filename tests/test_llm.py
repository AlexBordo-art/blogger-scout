"""Тесты контура Gemini: разбор промптов, рендер, схема, кэш, повторы — без сети.

Ни один тест не ходит в сеть: genai.Client подменяется заглушкой _FakeClient,
а файловый кэш — моками cache.get/cache.set. Тест офлайн-режима использует
настоящий cache.get с use_fixtures=True на временном каталоге фикстур.
"""

from __future__ import annotations

import json

import httpx
import pytest
from google.genai import errors as genai_errors

from blogger_scout import llm
from blogger_scout.config import Settings
from blogger_scout.llm import (
    ApiKeyMissingError,
    GeminiClient,
    LLMError,
    LLMResponseError,
    PromptNotFoundError,
)


# --- Заглушки ----------------------------------------------------------------


class _FakeResponse:
    """Минимальная заглушка types.GenerateContentResponse."""

    def __init__(self, text: str | None, candidates=None, prompt_feedback=None):
        self.text = text
        self.candidates = candidates or []
        self.prompt_feedback = prompt_feedback


class _FakeClient:
    """Заглушка genai.Client: отдаёт заранее заданные ответы и пишет историю вызовов."""

    def __init__(self, *results):
        self._results = list(results)
        self.calls: list[dict] = []
        self.models = self

    def generate_content(self, *, model, contents, config):
        self.calls.append({"model": model, "contents": contents, "config": config})
        result = self._results.pop(0) if self._results else _FakeResponse("{}")
        if isinstance(result, Exception):
            raise result
        return result


def _api_error(code: int, message: str = "boom") -> genai_errors.APIError:
    """Собрать APIError с нужным HTTP-кодом, не дергая сеть."""
    return genai_errors.APIError(code, {"error": {"code": code, "message": message}})


def _settings(**overrides) -> Settings:
    base = {"gemini_api_key": "test-key", "gemini_model": "gemini-3-flash-preview"}
    base.update(overrides)
    return Settings(**base)


@pytest.fixture
def stub_cache(monkeypatch: pytest.MonkeyPatch) -> dict:
    """Кэш в памяти вместо файлового: тесты не должны писать в cache/."""
    store: dict[tuple[str, str], dict] = {}
    monkeypatch.setattr(llm.cache, "get", lambda ns, key, s=None: store.get((ns, key)))
    monkeypatch.setattr(llm.cache, "set", lambda ns, key, value, s=None: store.__setitem__((ns, key), value))
    return store


# --- Разбор файлов промптов --------------------------------------------------


@pytest.mark.parametrize(
    ("name", "temperature"),
    [("01_persona", 0.2), ("02_scoring", 0.1), ("03_offer", 0.7)],
)
def test_load_prompt_reads_temperature_and_schema(name: str, temperature: float) -> None:
    prompt = llm.load_prompt(name)

    assert prompt.temperature == pytest.approx(temperature)
    assert prompt.schema["type"] == "object"
    assert prompt.schema["properties"]
    # Шапка-комментарий отрезана, а схема в теле осталась: модель должна её видеть.
    assert not prompt.template.lstrip().startswith("<!--")
    assert "```json" in prompt.template


def test_load_prompt_accepts_short_name() -> None:
    assert llm.load_prompt("persona").name == "01_persona"
    assert llm.load_prompt("03_offer.md").name == "03_offer"


def test_load_prompt_unknown_name() -> None:
    with pytest.raises(PromptNotFoundError):
        llm.load_prompt("42_nonexistent")


# --- Рендер ------------------------------------------------------------------


def test_render_prompt_survives_empty_data() -> None:
    """Шаблоны рассчитаны на дыры в данных: ChainableUndefined, а не StrictUndefined."""
    text = llm.render_prompt("01_persona", {"reference_profiles": [], "brand_hint": None})

    assert "О бренде ничего не сообщено" in text
    assert "Всего эталонов: 0" in text


def test_render_prompt_missing_variable_does_not_crash() -> None:
    """Необъявленная переменная не должна ронять рендер — она проходит как undefined."""
    text = llm.render_prompt("02_scoring", {"persona": {}})

    assert "# Задача: оценить одного кандидата" in text


def test_render_prompt_keeps_markdown_lists_separate() -> None:
    """trim_blocks выключен: строки таблицы постов не склеиваются в одну."""
    text = llm.render_prompt(
        "01_persona",
        {
            "reference_profiles": [
                {
                    "handle": "one",
                    "platform": "instagram",
                    "posts": [
                        {"id": "p1", "caption": "первый"},
                        {"id": "p2", "caption": "второй"},
                    ],
                }
            ]
        },
    )
    rows = [line for line in text.splitlines() if line.startswith("| p")]

    assert len(rows) == 2


# --- Приведение схемы --------------------------------------------------------


def test_to_gemini_schema_drops_unsupported_keys() -> None:
    result = llm._to_gemini_schema(
        {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object",
            "additionalProperties": False,
            "properties": {"a": {"type": "string", "examples": ["x"]}},
        }
    )

    assert result == {"type": "object", "properties": {"a": {"type": "string"}}}


def test_to_gemini_schema_translates_dialect() -> None:
    result = llm._to_gemini_schema(
        {
            "type": ["string", "null"],
            "oneOf": [{"const": "a"}, {"allOf": [{"type": "integer"}]}],
        }
    )

    assert result["type"] == "string"
    assert result["nullable"] is True
    assert result["anyOf"] == [{"enum": ["a"]}, {"type": "integer"}]


def test_relax_schema_drops_only_constraints() -> None:
    relaxed = llm._relax_schema(
        {
            "type": "object",
            "properties": {
                "items": {"type": "array", "minItems": 1, "items": {"type": "string"}},
                "score": {"type": "integer", "minimum": 0, "maximum": 100},
            },
            "required": ["items"],
        }
    )

    assert relaxed["required"] == ["items"]
    assert relaxed["properties"]["items"] == {"type": "array", "items": {"type": "string"}}
    assert relaxed["properties"]["score"] == {"type": "integer"}


def test_prompt_schemas_survive_conversion() -> None:
    """Схемы всех трёх промптов проходят приведение и не теряют порядок полей."""
    for name in ("01_persona", "02_scoring", "03_offer"):
        converted = llm._to_gemini_schema(llm.load_prompt(name).schema)
        assert converted["propertyOrdering"]
        assert "$comment" not in json.dumps(converted)


# --- Вызовы модели -----------------------------------------------------------


def test_run_prompt_returns_parsed_json(stub_cache: dict) -> None:
    fake = _FakeClient(_FakeResponse('{"verdict": "take"}'))
    client = GeminiClient(_settings(), client=fake)

    result = client.run_prompt("02_scoring", {"persona": {}, "candidate": {"handle": "x"}})

    assert result == {"verdict": "take"}
    call = fake.calls[0]
    assert call["model"] == "gemini-3-flash-preview"
    assert call["config"].temperature == pytest.approx(0.1)  # из шапки 02_scoring.md
    assert call["config"].response_mime_type == "application/json"
    assert call["contents"][-1].text.startswith("# Задача: оценить одного кандидата")


def test_generate_json_rejects_broken_json(stub_cache: dict) -> None:
    fake = _FakeClient(_FakeResponse("это не json"))
    client = GeminiClient(_settings(), client=fake)

    with pytest.raises(LLMResponseError, match="невалидный JSON"):
        client.generate_json("привет", {"type": "object"})


def test_generate_json_strips_markdown_fence(stub_cache: dict) -> None:
    fake = _FakeClient(_FakeResponse('```json\n{"a": 1}\n```'))
    client = GeminiClient(_settings(), client=fake)

    assert client.generate_json("привет", {"type": "object"}) == {"a": 1}


def test_generate_json_rejects_non_object(stub_cache: dict) -> None:
    fake = _FakeClient(_FakeResponse("[1, 2]"))
    client = GeminiClient(_settings(), client=fake)

    with pytest.raises(LLMResponseError, match="JSON-объект"):
        client.generate_json("привет", {"type": "object"})


def test_schema_rejection_retries_with_relaxed_schema(stub_cache: dict) -> None:
    """400 на схеме -> один повтор без ключей-ограничений, промпт при этом не трогаем."""
    fake = _FakeClient(_api_error(400, "invalid argument"), _FakeResponse('{"ok": true}'))
    client = GeminiClient(_settings(), client=fake)
    schema = {
        "type": "object",
        "properties": {"a": {"type": "array", "minItems": 1, "items": {"type": "string"}}},
    }

    assert client.generate_json("привет", schema) == {"ok": True}
    assert len(fake.calls) == 2
    assert "minItems" in json.dumps(fake.calls[0]["config"].response_schema)
    assert "minItems" not in json.dumps(fake.calls[1]["config"].response_schema)


def test_schema_rejection_without_constraints_is_final(stub_cache: dict) -> None:
    """Ослаблять нечего — второго вызова быть не должно, ошибка уходит наверх."""
    fake = _FakeClient(_api_error(400, "invalid argument"))
    client = GeminiClient(_settings(), client=fake)

    with pytest.raises(LLMError, match="HTTP 400"):
        client.generate_json("привет", {"type": "object"})

    assert len(fake.calls) == 1


def test_retries_on_rate_limit(monkeypatch: pytest.MonkeyPatch, stub_cache: dict) -> None:
    monkeypatch.setattr(llm.time, "sleep", lambda _: None)
    fake = _FakeClient(_api_error(429), _api_error(503), _FakeResponse('{"ok": 1}'))
    client = GeminiClient(_settings(), client=fake)

    assert client.generate_json("привет", {"type": "object"}) == {"ok": 1}
    assert len(fake.calls) == 3


def test_gives_up_after_max_attempts(monkeypatch: pytest.MonkeyPatch, stub_cache: dict) -> None:
    monkeypatch.setattr(llm.time, "sleep", lambda _: None)
    fake = _FakeClient(*[_api_error(503) for _ in range(5)])
    client = GeminiClient(_settings(), client=fake)

    with pytest.raises(LLMError, match="HTTP 503"):
        client.generate_json("привет", {"type": "object"})

    assert len(fake.calls) == llm._MAX_ATTEMPTS


def test_does_not_retry_on_permission_denied(stub_cache: dict) -> None:
    fake = _FakeClient(_api_error(403, "permission denied"))
    client = GeminiClient(_settings(), client=fake)

    with pytest.raises(LLMError, match="HTTP 403"):
        client.generate_json("привет", {"type": "object"})

    assert len(fake.calls) == 1


def test_unknown_model_gives_actionable_error(stub_cache: dict) -> None:
    fake = _FakeClient(_api_error(404, "models/gemini-3-flash is not found for API version v1beta"))
    client = GeminiClient(_settings(gemini_model="gemini-3-flash"), client=fake)

    with pytest.raises(LLMError, match="GEMINI_MODEL"):
        client.generate_json("привет", {"type": "object"})


def test_empty_response_reports_finish_reason(stub_cache: dict) -> None:
    class _Candidate:
        finish_reason = "SAFETY"

    fake = _FakeClient(_FakeResponse(None, candidates=[_Candidate()], prompt_feedback="blocked"))
    client = GeminiClient(_settings(), client=fake)

    with pytest.raises(LLMResponseError, match="SAFETY"):
        client.generate_json("привет", {"type": "object"})


def test_generate_text_returns_plain_text(stub_cache: dict) -> None:
    fake = _FakeClient(_FakeResponse("просто текст"))
    client = GeminiClient(_settings(), client=fake)

    assert client.generate_text("привет") == "просто текст"
    assert fake.calls[0]["config"].response_schema is None


# --- Мультимодальность -------------------------------------------------------


_PNG_BYTES = b"\x89PNG\r\n\x1a\n" + b"0" * 32
_JPEG_BYTES = b"\xff\xd8\xff" + b"0" * 32


def test_images_go_before_text(stub_cache: dict, tmp_path) -> None:
    frame = tmp_path / "frame.jpg"
    frame.write_bytes(_JPEG_BYTES)
    fake = _FakeClient(_FakeResponse('{"palette": "тёплая"}'))
    client = GeminiClient(_settings(), client=fake)

    client.generate_json(
        "опиши кадры", {"type": "object"}, images=[_PNG_BYTES, frame], temperature=0.3
    )

    parts = fake.calls[0]["contents"]
    assert len(parts) == 3
    assert parts[0].inline_data.mime_type == "image/png"
    assert parts[1].inline_data.mime_type == "image/jpeg"
    assert parts[2].text == "опиши кадры"


def test_sniff_mime_by_signature() -> None:
    assert llm._sniff_mime(_PNG_BYTES) == "image/png"
    assert llm._sniff_mime(b"RIFF\x00\x00\x00\x00WEBPVP8 ") == "image/webp"
    assert llm._sniff_mime(b"\x00\x01\x02\x03") == "image/jpeg"


def test_images_change_cache_key(stub_cache: dict) -> None:
    client = GeminiClient(_settings())
    schema = {"type": "object"}
    without = client._cache_key("текст", 0.2, None, schema=schema, prefix="json")
    with_image = client._cache_key("текст", 0.2, [_PNG_BYTES], schema=schema, prefix="json")

    assert without != with_image


# --- Кэш и офлайн ------------------------------------------------------------


def test_second_call_is_served_from_cache(stub_cache: dict) -> None:
    fake = _FakeClient(_FakeResponse('{"a": 1}'), _FakeResponse('{"a": 2}'))
    client = GeminiClient(_settings(), client=fake)

    first = client.generate_json("привет", {"type": "object"})
    second = client.generate_json("привет", {"type": "object"})

    assert first == second == {"a": 1}
    assert len(fake.calls) == 1


def test_cache_key_depends_on_model_and_temperature(stub_cache: dict) -> None:
    fake = _FakeClient(_FakeResponse('{"a": 1}'), _FakeResponse('{"a": 2}'))
    client = GeminiClient(_settings(), client=fake)

    client.generate_json("привет", {"type": "object"}, temperature=0.1)
    client.generate_json("привет", {"type": "object"}, temperature=0.7)

    assert len(fake.calls) == 2


def test_use_cache_false_skips_cache(stub_cache: dict) -> None:
    fake = _FakeClient(_FakeResponse('{"a": 1}'), _FakeResponse('{"a": 2}'))
    client = GeminiClient(_settings(), client=fake)

    assert client.generate_json("привет", {"type": "object"}, use_cache=False) == {"a": 1}
    assert client.generate_json("привет", {"type": "object"}, use_cache=False) == {"a": 2}
    assert stub_cache == {}


def test_fixtures_mode_reads_from_disk_without_network(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    """USE_FIXTURES: ответ берётся с диска, SDK не создаётся и ключ API не нужен."""
    fixtures = tmp_path / "fixtures"
    (fixtures / "gemini").mkdir(parents=True)
    (fixtures / "gemini" / "persona_demo.json").write_text(
        json.dumps({"common_denominator": {"one_sentence": "тест"}}), encoding="utf-8"
    )
    monkeypatch.setattr(llm.cache, "FIXTURES_DIR", fixtures)

    client = GeminiClient(_settings(gemini_api_key=None, use_fixtures=True))
    result = client.run_prompt("01_persona", {"reference_profiles": []}, cache_key="persona_demo")

    assert result == {"common_denominator": {"one_sentence": "тест"}}


def test_fixtures_mode_ignores_use_cache_false(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    """В режиме фикстур сети нет в принципе: use_cache=False не должен пускать в сеть."""
    fixtures = tmp_path / "fixtures"
    (fixtures / "gemini").mkdir(parents=True)
    monkeypatch.setattr(llm.cache, "FIXTURES_DIR", fixtures)

    client = GeminiClient(_settings(gemini_api_key=None, use_fixtures=True))

    with pytest.raises(llm.cache.FixtureNotFoundError):
        client.generate_json("привет", {"type": "object"}, cache_key="нет_такой", use_cache=False)


def test_missing_api_key_is_reported_clearly(stub_cache: dict) -> None:
    client = GeminiClient(_settings(gemini_api_key=None))

    with pytest.raises(ApiKeyMissingError, match="GEMINI_API_KEY"):
        client.generate_json("привет", {"type": "object"})


def test_network_failure_is_wrapped(monkeypatch: pytest.MonkeyPatch, stub_cache: dict) -> None:
    """Сетевой сбой не должен вылезать наружу как исключение httpx."""
    monkeypatch.setattr(llm.time, "sleep", lambda _: None)
    fake = _FakeClient(*[httpx.ConnectError("no route to host") for _ in range(3)])
    client = GeminiClient(_settings(), client=fake)

    with pytest.raises(LLMError, match="Не удалось обратиться к Gemini"):
        client.generate_json("привет", {"type": "object"})

    assert len(fake.calls) == llm._MAX_ATTEMPTS
