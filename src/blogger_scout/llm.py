"""Обращения к Gemini (google-genai): портрет блогера, оценка кандидатов, тексты офферов.

Модуль решает четыре задачи и больше ничего о предметной области не знает:

1. **Загрузка промпта.** Файлы ``prompts/NN_*.md`` — одновременно документация
   и рантайм-шаблон. Разметка у всех трёх одинаковая:

   * ведущий HTML-комментарий-шапка с блоком «ПАРАМЕТРЫ ВЫЗОВА», откуда
     вычитывается ``temperature`` (01 — 0.2, 02 — 0.1, 03 — 0.7). Перед
     отправкой в модель шапка отрезается: это заметки для разработчика;
   * ровно один блок ```` ```json ```` — JSON-схема ответа. Она нужна дважды:
     как ``response_schema`` для SDK и как описание полей внутри самого промпта,
     поэтому из тела шаблона НЕ вырезается;
   * всё остальное — тело шаблона Jinja2.

2. **Рендер.** ``ChainableUndefined``, а не ``StrictUndefined``: шаблоны
   рассчитаны на неполные данные и сами подставляют осмысленные заглушки.
   ``trim_blocks`` включать нельзя — съедаются переносы после блочных тегов
   и Markdown-списки склеиваются в одну строку (см. prompts/README.md).

3. **Вызов модели со структурированным выводом.** Gemini принимает урезанный
   диалект JSON Schema, и ограничение не только в наборе ключевых слов: схема
   компилируется в автомат ограниченного декодирования, у которого есть бюджет
   состояний. Живая проверка (см. «Грабли» ниже) показала, что схема
   ``01_persona.md`` в исходном виде отвергается с 400 INVALID_ARGUMENT, а без
   ключей-ограничений (``minItems`` и родня) проходит. Поэтому схема сначала
   приводится к диалекту (``_to_gemini_schema``), а при отказе 400 один раз
   повторяется в ослабленном виде (``_relax_schema``). Промпты при этом
   не правятся: требования вроде «минимум одна ссылка» остаются в тексте схемы
   внутри промпта, модель их видит.

4. **Кэш и офлайн.** Ответы кладутся в файловый кэш (``cache.py``, namespace
   ``gemini``) по ключу «модель + температура + хэш запроса». При
   ``USE_FIXTURES`` в сеть не ходим вообще — ответ читается из
   ``fixtures/gemini/<ключ>.json``, а его отсутствие это ошибка, а не тихий
   фолбэк на сеть.

Грабли, найденные живой проверкой (2026-07-28, ключ из .env):

* ``GEMINI_MODEL=gemini-3-flash`` из ``.env``/``config.DEFAULT_GEMINI_MODEL``
  не существует: API отдаёт 404. Рабочие имена — ``gemini-3-flash-preview``,
  ``gemini-3.5-flash``, ``gemini-3.6-flash``, ``gemini-flash-latest``.
  Конфиг здесь не правится (его ведут другие), но ошибка 404 переводится
  в понятное сообщение с подсказкой.
* Схема 01 не проходит на ``gemini-2.5-flash`` даже в ослабленном виде
  («too many states for serving») — этот промпт требует модель поколения 3.
* ``$ref``/``$defs`` Gemini принимает (проверено на 2.5, 3-flash-preview,
  3.6-flash), разворачивать их вручную не нужно; разворот только раздувает
  схему втрое и от лимита состояний не спасает.
"""

from __future__ import annotations

import hashlib
import json
import logging
import mimetypes
import re
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Sequence

import httpx
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from jinja2 import ChainableUndefined, Environment

from . import cache
from .config import Settings, get_settings

logger = logging.getLogger(__name__)

# Корень проекта — на три уровня выше этого файла (src/blogger_scout/llm.py).
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
PROMPTS_DIR = _PROJECT_ROOT / "prompts"

_CACHE_NAMESPACE = "gemini"

#: Температура для вызовов без промпт-файла (в файлах она своя, из шапки).
DEFAULT_TEMPERATURE = 0.2

# REQUEST_TIMEOUT=30 в .env подобран под скрейпинг HTTP-эндпоинтов, для генерации
# по схемам промптов он заведомо мал: живой замер на МИНИМАЛЬНЫХ входных данных —
# 44 с на промпт 01 и 207 с на промпт 02. Берём максимум из настройки и этого
# минимума, иначе каждый вызов скоринга падал бы по таймауту.
_MIN_TIMEOUT_SEC = 600

_MAX_ATTEMPTS = 3
_RETRY_BASE_DELAY_SEC = 2.0
_RETRYABLE_STATUS = {408, 429, 500, 502, 503, 504}

# Ведущий комментарий-шапка файла промпта и блок JSON-схемы в его теле.
_HEADER_RE = re.compile(r"^<!--(.*?)-->\s*", re.S)
_SCHEMA_RE = re.compile(r"```json\n(.*?)\n```", re.S)
_TEMPERATURE_RE = re.compile(r"temperature\s*=\s*([0-9]*\.?[0-9]+)")

# Ключевые слова JSON Schema, которые понимает types.Schema из google-genai.
# Всё, чего здесь нет ($schema, additionalProperties, $comment, ...), молча
# отбрасывается: SDK на неизвестном ключе падает валидацией pydantic.
_SUPPORTED_SCHEMA_KEYS = {
    "type",
    "format",
    "title",
    "description",
    "nullable",
    "enum",
    "items",
    "properties",
    "required",
    "propertyOrdering",
    "minimum",
    "maximum",
    "minItems",
    "maxItems",
    "minLength",
    "maxLength",
    "minProperties",
    "maxProperties",
    "pattern",
    "default",
    "example",
    "anyOf",
    "$ref",
    "$defs",
}

# Ключи, под которыми лежит СЛОВАРЬ схем (имя поля -> схема), а не схема.
_SCHEMA_MAP_KEYS = {"properties", "$defs"}

# Ключи-ограничения: именно они раздувают автомат ограниченного декодирования.
# Снимаются только во втором заходе, после отказа 400 на полной схеме.
_CONSTRAINT_SCHEMA_KEYS = {
    "minimum",
    "maximum",
    "minItems",
    "maxItems",
    "minLength",
    "maxLength",
    "minProperties",
    "maxProperties",
    "pattern",
    "format",
}

# Сигнатуры форматов изображений для случая, когда кадр передан голыми байтами.
_IMAGE_MAGIC = (
    (b"\xff\xd8\xff", "image/jpeg"),
    (b"\x89PNG\r\n\x1a\n", "image/png"),
    (b"GIF87a", "image/gif"),
    (b"GIF89a", "image/gif"),
    (b"BM", "image/bmp"),
)


class LLMError(RuntimeError):
    """Общая ошибка контура Gemini."""


class ApiKeyMissingError(LLMError):
    """Операция требует ключ GEMINI_API_KEY, а он не задан в настройках."""


class PromptNotFoundError(LLMError):
    """Файл промпта не найден в prompts/ или размечен не так, как ожидает загрузчик."""


class LLMResponseError(LLMError):
    """Модель вернула пустой ответ или невалидный JSON."""


# --- Промпты ----------------------------------------------------------------


@dataclass(frozen=True)
class Prompt:
    """Разобранный файл промпта: тело шаблона, схема ответа и параметры вызова."""

    name: str
    path: Path
    template: str
    schema: dict
    temperature: float


def _prompt_path(name: str) -> Path:
    """Найти файл промпта по имени: '01_persona', 'persona' или '01_persona.md'."""
    stem = name[:-3] if name.endswith(".md") else name

    direct = PROMPTS_DIR / f"{stem}.md"
    if direct.exists():
        return direct

    matches = sorted(PROMPTS_DIR.glob(f"[0-9][0-9]_{stem}.md"))
    if len(matches) == 1:
        return matches[0]

    available = ", ".join(sorted(p.stem for p in PROMPTS_DIR.glob("[0-9][0-9]_*.md")))
    raise PromptNotFoundError(
        f"Промпт {name!r} не найден в {PROMPTS_DIR}. Доступны: {available or 'ничего'}."
    )


@lru_cache(maxsize=None)
def load_prompt(name: str) -> Prompt:
    """Загрузить и разобрать файл промпта (результат кэшируется на процесс).

    Из шапки берётся рекомендованная температура, из единственного блока
    ```` ```json ```` — схема ответа. Шапка из тела шаблона убирается,
    схема остаётся: модель должна видеть описания полей.
    """
    path = _prompt_path(name)
    raw = path.read_text(encoding="utf-8")

    header_match = _HEADER_RE.match(raw)
    header = header_match.group(1) if header_match else ""
    body = raw[header_match.end():] if header_match else raw

    temperature_match = _TEMPERATURE_RE.search(header)
    temperature = float(temperature_match.group(1)) if temperature_match else DEFAULT_TEMPERATURE

    schema_match = _SCHEMA_RE.search(body)
    if schema_match is None:
        raise PromptNotFoundError(
            f"В {path} нет блока ```json со схемой ответа — загрузчик рассчитан "
            "на разметку промптов 01–03, см. prompts/README.md."
        )
    try:
        schema = json.loads(schema_match.group(1))
    except ValueError as exc:
        raise PromptNotFoundError(f"Схема ответа в {path} — невалидный JSON: {exc}") from exc

    return Prompt(name=path.stem, path=path, template=body, schema=schema, temperature=temperature)


@lru_cache(maxsize=1)
def _jinja_env() -> Environment:
    """Окружение Jinja2 под шаблоны промптов.

    ChainableUndefined (не StrictUndefined): шаблоны рассчитаны на неполные
    данные. trim_blocks и lstrip_blocks остаются выключенными — с ними
    Markdown в промптах разъезжается (проверено, см. prompts/README.md).
    """
    return Environment(undefined=ChainableUndefined, keep_trailing_newline=True)


def render_prompt(name: str, variables: dict[str, Any] | None = None) -> str:
    """Отрендерить промпт с переменными и вернуть готовый текст запроса."""
    prompt = load_prompt(name)
    return _jinja_env().from_string(prompt.template).render(**(variables or {}))


# --- Приведение схемы к диалекту Gemini --------------------------------------


def _to_gemini_schema(node: Any) -> Any:
    """Привести JSON-схему к диалекту, который принимает google-genai.

    Убирает ключи, которых нет в types.Schema, и переводит близкие конструкции
    в поддерживаемые: ``oneOf`` -> ``anyOf``, ``const`` -> ``enum`` из одного
    значения, список типов ``["string", "null"]`` -> тип + ``nullable``.
    ``allOf`` из одного элемента разворачивается, из нескольких — не
    поддерживается и отбрасывается с предупреждением.
    """
    if isinstance(node, list):
        return [_to_gemini_schema(item) for item in node]
    if not isinstance(node, dict):
        return node

    result: dict[str, Any] = {}

    for key, value in node.items():
        if key in _SCHEMA_MAP_KEYS:
            # Значения здесь — схемы, а ключи — имена полей: фильтровать их
            # по списку ключевых слов нельзя, иначе выкосит сами поля.
            result[key] = {name: _to_gemini_schema(sub) for name, sub in (value or {}).items()}
        elif key in _SUPPORTED_SCHEMA_KEYS:
            result[key] = _to_gemini_schema(value)
        elif key == "oneOf":
            result["anyOf"] = _to_gemini_schema(value)
        elif key == "const":
            result["enum"] = [value]
        elif key == "allOf":
            if isinstance(value, list) and len(value) == 1:
                result.update(_to_gemini_schema(value[0]))
            else:
                logger.warning("allOf из нескольких схем не поддерживается Gemini — ключ отброшен")
        # Остальное (в т.ч. $schema, additionalProperties, examples) молча опускаем.

    # Тип списком — способ записать nullable в JSON Schema 2020-12.
    raw_type = result.get("type")
    if isinstance(raw_type, list):
        non_null = [t for t in raw_type if t != "null"]
        if "null" in raw_type:
            result["nullable"] = True
        result["type"] = non_null[0] if non_null else "string"

    return result


def _relax_schema(node: Any) -> Any:
    """Снять с схемы ключи-ограничения — второй заход после отказа 400.

    Требования «минимум N элементов», диапазоны и форматы остаются в тексте
    промпта (схема продублирована там же), поэтому потеря — только в жёсткости
    декодирования, а не в постановке задачи.
    """
    if isinstance(node, list):
        return [_relax_schema(item) for item in node]
    if not isinstance(node, dict):
        return node
    return {k: _relax_schema(v) for k, v in node.items() if k not in _CONSTRAINT_SCHEMA_KEYS}


# --- Изображения -------------------------------------------------------------


def _sniff_mime(data: bytes) -> str:
    """Определить mime-тип кадра по сигнатуре; по умолчанию — JPEG."""
    for magic, mime in _IMAGE_MAGIC:
        if data.startswith(magic):
            return mime
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return "image/jpeg"


def _image_part(image: bytes | str | Path) -> types.Part:
    """Превратить кадр (байты или путь к файлу) в Part для мультимодального запроса."""
    if isinstance(image, (bytes, bytearray)):
        data = bytes(image)
        mime = _sniff_mime(data)
    else:
        path = Path(image)
        try:
            data = path.read_bytes()
        except OSError as exc:
            raise LLMError(f"Не удалось прочитать кадр {path}: {exc}") from exc
        mime = mimetypes.guess_type(path.name)[0] or _sniff_mime(data)
    return types.Part.from_bytes(data=data, mime_type=mime)


# --- Разбор ответа -----------------------------------------------------------


def _parse_json(text: str) -> dict:
    """Разобрать ответ модели в dict с понятной ошибкой вместо голого JSONDecodeError."""
    stripped = text.strip()
    # Структурированный вывод markdown-обёртку не ставит, но при ручном вызове
    # без response_schema она встречается — снимаем, прежде чем сдаваться.
    fenced = re.match(r"^```(?:json)?\s*(.*?)\s*```$", stripped, re.S)
    if fenced:
        stripped = fenced.group(1)

    try:
        parsed = json.loads(stripped)
    except ValueError as exc:
        snippet = stripped[:500] + ("…" if len(stripped) > 500 else "")
        raise LLMResponseError(
            f"Модель вернула невалидный JSON ({exc}). Начало ответа: {snippet!r}"
        ) from exc

    if not isinstance(parsed, dict):
        raise LLMResponseError(
            f"Ожидался JSON-объект, а пришёл {type(parsed).__name__}. "
            "Схема ответа должна описывать объект верхнего уровня."
        )
    return parsed


def _is_retryable(exc: Exception) -> bool:
    """Стоит ли повторить запрос: обрыв сети, таймаут, 429 или 5xx."""
    if isinstance(exc, genai_errors.APIError):
        return exc.code in _RETRYABLE_STATUS
    return isinstance(exc, (httpx.HTTPError, TimeoutError, ConnectionError))


def _is_schema_rejection(exc: Exception) -> bool:
    """Похоже ли на отказ из-за самой схемы (400 INVALID_ARGUMENT), а не из-за данных."""
    return isinstance(exc, genai_errors.APIError) and exc.code == 400


class GeminiClient:
    """Обёртка над google-genai для вызовов Gemini.

    Публичный интерфейс:

    * :meth:`run_prompt` — отрендерить ``prompts/NN_*.md`` и получить dict
      по схеме этого промпта (персона, скоринг, оффер);
    * :meth:`generate_json` — произвольный текст + своя схема (для шагов,
      у которых файла промпта нет: подбор кандидатов, разбор кадров);
    * :meth:`generate_text` — свободный текст без схемы.

    Мультимодальность: у всех трёх методов есть параметр ``images`` — кадры
    (байты или пути к файлам) уезжают в запрос вместе с текстом. Через него
    работает video_analyzer.

    Клиент SDK создаётся лениво, при первом сетевом вызове: в режиме
    ``use_fixtures`` ключ GEMINI_API_KEY не нужен вовсе.
    """

    def __init__(self, settings: Settings | None = None, client: genai.Client | None = None) -> None:
        self.settings = settings or get_settings()
        self.model = self.settings.gemini_model
        self._client = client

    # --- Публичный интерфейс -------------------------------------------------

    def run_prompt(
        self,
        prompt_name: str,
        variables: dict[str, Any] | None = None,
        *,
        images: Sequence[bytes | str | Path] | None = None,
        temperature: float | None = None,
        cache_key: str | None = None,
        use_cache: bool = True,
    ) -> dict:
        """Отрендерить промпт из prompts/ и вернуть разобранный ответ модели.

        ``prompt_name`` — '01_persona' или просто 'persona'. Температура и
        схема ответа берутся из файла промпта; ``temperature`` переопределяет
        рекомендованную, если это зачем-то нужно.

        ``cache_key`` задаёт человекочитаемое имя записи кэша/фикстуры вместо
        хэша запроса — в режиме use_fixtures без него фикстуру не подложить.
        """
        prompt = load_prompt(prompt_name)
        text = self._jinja_render(prompt, variables)
        return self.generate_json(
            text,
            prompt.schema,
            images=images,
            temperature=prompt.temperature if temperature is None else temperature,
            cache_key=cache_key,
            cache_prefix=prompt.name,
            use_cache=use_cache,
        )

    def generate_json(
        self,
        prompt: str,
        schema: dict,
        *,
        images: Sequence[bytes | str | Path] | None = None,
        temperature: float = DEFAULT_TEMPERATURE,
        cache_key: str | None = None,
        cache_prefix: str = "json",
        use_cache: bool = True,
    ) -> dict:
        """Запросить у модели ответ строго по JSON-схеме и вернуть его как dict.

        Схема приводится к диалекту Gemini; при отказе 400 повторяется один раз
        без ключей-ограничений (см. модульный докстринг).
        """
        gemini_schema = _to_gemini_schema(schema)
        key = cache_key or self._cache_key(
            prompt, temperature, images, schema=gemini_schema, prefix=cache_prefix
        )

        cached = self._cache_get(key, use_cache)
        if cached is not None:
            return cached

        contents = self._contents(prompt, images)
        try:
            text = self._call(contents, temperature=temperature, schema=gemini_schema)
        except genai_errors.APIError as exc:
            relaxed = _relax_schema(gemini_schema)
            if not _is_schema_rejection(exc) or relaxed == gemini_schema:
                raise self._friendly_error(exc) from exc
            logger.warning(
                "Gemini отверг схему (400): %s. Повтор без ключей-ограничений "
                "(minItems/minimum/...) — требования остаются в тексте промпта.",
                exc,
            )
            try:
                text = self._call(contents, temperature=temperature, schema=relaxed)
            except genai_errors.APIError as retry_exc:
                raise self._friendly_error(retry_exc) from retry_exc

        result = _parse_json(text)
        self._cache_set(key, result, use_cache)
        return result

    def generate_text(
        self,
        prompt: str,
        *,
        images: Sequence[bytes | str | Path] | None = None,
        temperature: float = DEFAULT_TEMPERATURE,
        cache_key: str | None = None,
        use_cache: bool = True,
    ) -> str:
        """Запросить у модели свободный текст без схемы ответа."""
        key = cache_key or self._cache_key(prompt, temperature, images, schema=None, prefix="text")

        cached = self._cache_get(key, use_cache)
        if cached is not None:
            return str(cached.get("text", ""))

        contents = self._contents(prompt, images)
        try:
            text = self._call(contents, temperature=temperature, schema=None)
        except genai_errors.APIError as exc:
            raise self._friendly_error(exc) from exc

        self._cache_set(key, {"text": text}, use_cache)
        return text

    # --- Внутренняя механика -------------------------------------------------

    @staticmethod
    def _jinja_render(prompt: Prompt, variables: dict[str, Any] | None) -> str:
        return _jinja_env().from_string(prompt.template).render(**(variables or {}))

    def _get_client(self) -> genai.Client:
        """Создать клиент SDK при первом сетевом вызове (в режиме фикстур не нужен)."""
        if self._client is None:
            if not self.settings.gemini_api_key:
                raise ApiKeyMissingError(
                    "Не задан GEMINI_API_KEY — вызовы Gemini недоступны. "
                    "Заполните переменную в .env или включите USE_FIXTURES=true "
                    "для работы на сохранённых ответах."
                )
            timeout_sec = max(self.settings.request_timeout, _MIN_TIMEOUT_SEC)
            self._client = genai.Client(
                api_key=self.settings.gemini_api_key,
                http_options=types.HttpOptions(timeout=timeout_sec * 1000),
            )
        return self._client

    @staticmethod
    def _contents(prompt: str, images: Sequence[bytes | str | Path] | None) -> list[types.Part]:
        """Собрать части запроса: сначала кадры, следом текст с задачей."""
        parts = [_image_part(image) for image in (images or [])]
        parts.append(types.Part.from_text(text=prompt))
        return parts

    def _call(self, contents: list[types.Part], *, temperature: float, schema: dict | None) -> str:
        """Один запрос к модели с повторами по обрывам, таймаутам, 429 и 5xx."""
        config = types.GenerateContentConfig(
            temperature=temperature,
            response_mime_type="application/json" if schema is not None else None,
            response_schema=schema,
        )

        client = self._get_client()
        last_exc: Exception | None = None

        for attempt in range(_MAX_ATTEMPTS):
            try:
                response = client.models.generate_content(
                    model=self.model, contents=contents, config=config
                )
            except Exception as exc:  # noqa: BLE001 - разбираем ниже по типу
                if not _is_retryable(exc) or attempt == _MAX_ATTEMPTS - 1:
                    if isinstance(exc, genai_errors.APIError):
                        # Наверх уходит как есть: generate_json ловит 400,
                        # чтобы повторить с ослабленной схемой.
                        raise
                    raise LLMError(f"Не удалось обратиться к Gemini: {exc}") from exc
                last_exc = exc
                delay = _RETRY_BASE_DELAY_SEC * (2**attempt)
                logger.warning(
                    "Gemini: %s — повтор %d/%d через %.0f с",
                    exc,
                    attempt + 2,
                    _MAX_ATTEMPTS,
                    delay,
                )
                time.sleep(delay)
                continue

            return self._extract_text(response)

        # Недостижимо: последняя попытка либо возвращает текст, либо кидает.
        raise LLMError(f"Не удалось получить ответ Gemini: {last_exc}")

    @staticmethod
    def _extract_text(response: types.GenerateContentResponse) -> str:
        """Достать текст ответа, переведя пустой результат в осмысленную ошибку."""
        text = response.text
        if text:
            return text

        candidates = response.candidates or []
        finish_reason = candidates[0].finish_reason if candidates else None
        if finish_reason == types.FinishReason.MAX_TOKENS:
            raise LLMResponseError(
                "Ответ обрезан по лимиту токенов — JSON заведомо неполный. "
                "Уменьшите объём входных данных или схему ответа."
            )
        feedback = response.prompt_feedback
        raise LLMResponseError(
            f"Модель вернула пустой ответ (finish_reason={finish_reason}, "
            f"prompt_feedback={feedback})."
        )

    def _friendly_error(self, exc: genai_errors.APIError) -> LLMError:
        """Перевести ошибку API в сообщение, по которому понятно, что чинить."""
        if exc.code == 404 and "model" in str(exc).lower():
            return LLMError(
                f"Модель {self.model!r} недоступна для generateContent (HTTP 404). "
                "Проверьте GEMINI_MODEL: рабочие имена — gemini-3-flash-preview, "
                "gemini-3.5-flash, gemini-3.6-flash, gemini-flash-latest."
            )
        if exc.code == 400:
            return LLMError(
                f"Gemini отверг запрос (HTTP 400): {exc}. Обычная причина — схема ответа "
                "слишком сложна для ограниченного декодирования: длинные описания, "
                "вложенные массивы с ограничениями длины, числовые диапазоны."
            )
        if exc.code == 429:
            return LLMError(f"Превышен лимит запросов к Gemini (HTTP 429): {exc}")
        return LLMError(f"Ошибка Gemini (HTTP {exc.code}): {exc}")

    # --- Кэш -----------------------------------------------------------------

    def _cache_key(
        self,
        prompt: str,
        temperature: float,
        images: Sequence[bytes | str | Path] | None,
        *,
        schema: dict | None,
        prefix: str,
    ) -> str:
        """Ключ кэша: модель + температура + хэш отрендеренного запроса со схемой и кадрами."""
        digest = hashlib.sha256()
        digest.update(self.model.encode("utf-8"))
        digest.update(f"|{temperature:.3f}|".encode("utf-8"))
        digest.update(prompt.encode("utf-8"))
        if schema is not None:
            digest.update(json.dumps(schema, sort_keys=True, ensure_ascii=False).encode("utf-8"))
        for image in images or []:
            data = bytes(image) if isinstance(image, (bytes, bytearray)) else Path(image).read_bytes()
            digest.update(hashlib.sha256(data).digest())
        return f"{prefix}_{digest.hexdigest()[:16]}"

    def _cache_get(self, key: str, use_cache: bool) -> dict | None:
        """Прочитать ответ из кэша; в режиме фикстур — всегда, флаг use_cache там не властен."""
        if not use_cache and not self.settings.use_fixtures:
            return None
        return cache.get(_CACHE_NAMESPACE, key, self.settings)

    def _cache_set(self, key: str, value: dict, use_cache: bool) -> None:
        if not use_cache or self.settings.use_fixtures:
            return
        cache.set(_CACHE_NAMESPACE, key, value, self.settings)
