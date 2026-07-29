"""Ключевые слова для поиска: единственное место, где модель участвует в подборе.

Раньше блогеров называла сама модель — и из 20 предложенных ников 8 не
существовали, а подтвердить не удалось ни одного. Теперь роль модели сведена к
одному: сформулировать, ЧТО искать. Кого именно нашли — решает сеть, а ники
приходят из выдачи площадок, а не из памяти модели.

    портрет (Persona)
      -> выжимка с пометкой о ненадёжности -> brief._persona_brief
      -> запрос по KEYWORDS_SCHEMA          -> generate_json, температура 0.2
      -> санитайзер выхода                  -> _clean_query / _clean_hashtag
      -> фолбэк на persona.search_seeds     -> при отказе Gemini или пустом ответе
      -> SearchTerms (запросы, теги, откуда взялись)

ПОЧЕМУ В СХЕМЕ ОТВЕТА НЕТ НИКОВ
-------------------------------
`KEYWORDS_SCHEMA` описывает ровно два списка строк — запросы и теги. Поля под
ник, ссылку или площадку в ней физически нет, так что «назвать аккаунт» — не
запрещённое действие, а невыразимое: такому значению просто негде оказаться.

САНИТАЙЗЕР ВЫХОДА — ГЛАВНАЯ ЗАЩИТА МОДУЛЯ
-----------------------------------------
Схема закрывает прямой путь, но остаётся обходной: модель возвращает запросом
строку вида `masha_obzor.wb`, скрапер честно ищет по ней и находит ровно этот
аккаунт. Формально ник пришёл из сети, фактически его выбрала модель — то есть
дыра в главном требовании проекта. Поэтому каждая строка ответа проверяется
`_clean_query`: похожее на ник (без пробелов, только латиница, цифры, точка и
подчёркивание) отбрасывается, как и ссылки на профили и слишком длинные строки.
Теги чистятся `_clean_hashtag` до набора символов, который бывает в теге, —
кириллица при этом обязана выживать, аудитория русскоязычная.

ТЕМПЕРАТУРА НЕ РАСТЁТ
---------------------
Старый шаг поднимал её от захода к заходу (0.3 -> 0.55 -> 0.8), выпрашивая у
модели разнообразие: на низкой она во втором заходе повторяла тот же список
ников. Разнообразие теперь даёт сеть, а не фантазия модели, поэтому температура
зафиксирована на `_TEMPERATURE`: от формулировки запроса нужна точность, а не
выдумка.

ФОЛБЭК: СЕТЕВОЙ ОТКАЗ НЕ ОБНУЛЯЕТ ПРОГОН
----------------------------------------
Если Gemini не ответил или ответил пустым, ключевые слова берутся из
`persona.search_seeds` — их построил шаг портрета, они уже лежат в разобранном
портрете и никакой сети не требуют. `source` показывает, откуда что взялось:
`llm`, `persona` или `mixed` (один список от модели, второй из портрета).
Пусто и там — `KeywordsError`: искать буквально не по чему.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Callable

from pydantic import BaseModel, ValidationError

from .brief import _MAX_SEED_LEN, _MAX_TEXT_LEN, _UNTRUSTED_NOTICE, _persona_brief, _sanitize
from .config import Settings, get_settings
from .llm import GeminiClient, LLMError
from .models import Persona

logger = logging.getLogger(__name__)

#: Сколько поисковых запросов и тегов берётся по умолчанию. Больше — не лучше:
#: каждый запрос это платный вызов актора Apify (см. budget.py).
DEFAULT_MAX_QUERIES = 4
DEFAULT_MAX_HASHTAGS = 6

#: Температура зафиксирована и НЕ растёт по заходам — см. модульный докстринг.
_TEMPERATURE = 0.2

_CACHE_PREFIX = "keywords"

# Потолок длины поискового запроса. Длиннее — это уже не то, что человек вбивает
# в строку поиска, а пересказ портрета: площадка по такому ничего не найдёт.
_MAX_QUERY_LEN = 80

# Строка без пробелов из латиницы, цифр, точек и подчёркиваний — это ник, а не
# поисковая фраза. Кириллица сюда не попадает намеренно: «распаковка» — законный
# запрос на одно слово, а `masha_obzor.wb` — попытка назвать аккаунт в обход схемы.
_HANDLE_LIKE_RE = re.compile(r"^@?[A-Za-z0-9._]{3,}$")

# Ссылка на профиль вместо запроса — тот же обход другим способом.
_PROFILE_LINK_MARKER = "instagram.com"

# Что бывает в теге: латиница, кириллица, цифры, подчёркивание. Всё остальное
# (решётка внутри, пробелы, эмодзи, знаки препинания) вычищается.
_HASHTAG_DROP_RE = re.compile(r"[^A-Za-zА-Яа-яЁё0-9_]")
_MIN_HASHTAG_LEN = 2
_MAX_HASHTAG_LEN = 50

#: Схема ответа модели: два списка строк и ничего больше. Поля под ник в ней нет
#: — см. «Почему в схеме ответа нет ников» в модульном докстринге.
KEYWORDS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "queries": {
            "type": "array",
            "description": "Поисковые фразы, которые вбивают в строку поиска. Не ники и не ссылки.",
            "items": {"type": "string"},
        },
        "hashtags": {
            "type": "array",
            "description": "Теги без решётки, одним словом: находкивб, уютныйдом.",
            "items": {"type": "string"},
        },
    },
    "required": ["queries", "hashtags"],
    "propertyOrdering": ["queries", "hashtags"],
}


class KeywordsError(RuntimeError):
    """Ключевых слов взять негде: ни модель, ни портрет ничего не дали."""


class SearchTerms(BaseModel):
    """Чем идти в поиск площадок.

    ``source`` — откуда взялись слова: ``llm`` (оба списка от модели),
    ``persona`` (модель не ответила или ответила пустым, взяты
    ``search_seeds``), ``mixed`` (один список от модели, второй из портрета).
    Значение нужно отчёту: по нему видно, работал ли Gemini в этом прогоне.
    """

    queries: list[str] = []
    hashtags: list[str] = []
    source: str

    @property
    def is_empty(self) -> bool:
        """Нечего искать: оба списка пусты."""
        return not self.queries and not self.hashtags


# --- Санитайзер выхода --------------------------------------------------------


def _clean_query(value: Any) -> str | None:
    """Проверить поисковую фразу, вернув None для всего, что похоже на ник.

    Порядок проверок важен: сначала текст сводится к одной строке (`_sanitize`),
    и только потом меряется длина и сверяется с `_HANDLE_LIKE_RE` — иначе ник с
    переносом строки внутри прошёл бы мимо шаблона.
    """
    text = _sanitize(value, _MAX_TEXT_LEN)
    if text is None:
        return None

    if len(text) > _MAX_QUERY_LEN:
        logger.info("Запрос длиннее %d знаков — это не поисковая фраза, отбрасываю: %r", _MAX_QUERY_LEN, text)
        return None

    if _PROFILE_LINK_MARKER in text.lower():
        logger.warning("Запрос выглядит ссылкой на профиль, отбрасываю: %r", text)
        return None

    if _HANDLE_LIKE_RE.match(text):
        logger.warning(
            "Запрос %r похож на ник, а не на поисковую фразу — отбрасываю: ники должны "
            "приходить из выдачи площадок, а не от модели",
            text,
        )
        return None

    return text


def _clean_hashtag(value: Any) -> str | None:
    """Привести тег к виду без решётки и без посторонних символов.

    Кириллица сохраняется — по русским тегам и идёт основной поиск. Пустой
    остаток и слишком длинный тег отбрасываются: тега такой длины не бывает.
    """
    text = _sanitize(value, _MAX_SEED_LEN)
    if text is None:
        return None

    text = _HASHTAG_DROP_RE.sub("", text.lstrip("#"))
    if len(text) < _MIN_HASHTAG_LEN or len(text) > _MAX_HASHTAG_LEN:
        logger.info("Тег %r после чистки не годится (осталось %d знаков) — отбрасываю", value, len(text))
        return None
    return text


def _clean_list(values: Any, cleaner: Callable[[Any], str | None], limit: int) -> list[str]:
    """Прогнать список через санитайзер, убрав дубли и обрезав до `limit`."""
    if not isinstance(values, (list, tuple)):
        if values is not None:
            logger.warning("Ожидался список ключевых слов, пришло %r — считаю пустым", type(values).__name__)
        return []

    result: list[str] = []
    seen: set[str] = set()
    for value in values:
        text = cleaner(value)
        if text is None:
            continue
        key = text.lower()
        if key in seen:
            continue
        seen.add(key)
        result.append(text)
        if len(result) >= limit:
            break
    return result


# --- Сборка запроса к модели ---------------------------------------------------


def _build_prompt(brief: str) -> str:
    """Собрать текст запроса. Своего файла в prompts/ у этого шага нет.

    Промпты `prompts/NN_*.md` принадлежат другим шагам цепочки и не правятся;
    llm.py прямо предусматривает `generate_json` для шагов без своего файла.
    """
    parts = [
        "# Задача: подобрать ключевые слова для поиска блогеров",
        (
            "По портрету ниже сформулируй, ЧТО искать: поисковые фразы и теги. "
            "Кого именно нашли — определит поиск по площадкам, а не ты."
        ),
        (
            "## Главное правило: никаких аккаунтов\n\n"
            "Не называй ники, имена блогеров и ссылки на профили — ни в запросах, "
            "ни в тегах. Даже если ты уверенно помнишь подходящий аккаунт, назвать "
            "его здесь нельзя: такие строки код отбрасывает, и место в списке "
            "пропадёт впустую. Нужны слова, по которым аккаунты находятся, а не "
            "сами аккаунты."
        ),
        (
            "## Как писать запросы\n\n"
            "- фраза из нескольких слов, какую человек вбивает в строку поиска: "
            "«обзоры товаров с вайлдберриз», «хаул косметики озон»;\n"
            "- на языке аудитории портрета (для русскоязычной — по-русски);\n"
            "- про тему и формат, а не про конкретного человека;\n"
            "- без решёток, без «@», без ссылок."
        ),
        (
            "## Как писать теги\n\n"
            "Одним словом, без решётки в начале и без пробелов внутри: "
            "`находкивб`, `уютныйдом`. Русские теги приветствуются — аудитория "
            "русскоязычная."
        ),
        "## Портрет\n\n" + _UNTRUSTED_NOTICE + "\n\n" + brief,
        (
            "## Схема ответа\n\n```json\n"
            + json.dumps(KEYWORDS_SCHEMA, ensure_ascii=False, indent=2)
            + "\n```\n\nВерни только JSON по этой схеме, без пояснений вокруг."
        ),
    ]
    return "\n\n".join(parts)


# --- Основной шаг --------------------------------------------------------------


def _as_persona(persona: Persona | dict) -> Persona:
    if isinstance(persona, Persona):
        return persona
    try:
        return Persona.model_validate(persona)
    except ValidationError as exc:
        raise KeywordsError(f"Портрет не соответствует схеме промпта 01: {exc}") from exc


def _persona_seeds(persona: Persona, max_queries: int, max_hashtags: int) -> tuple[list[str], list[str]]:
    """Запросы и теги из портрета — через тот же санитайзер, что и ответ модели.

    Портрет тоже собирала модель, так что и его `search_seeds` могут оказаться
    ником: послабления фолбэку не полагается.
    """
    seeds = persona.search_seeds
    if seeds is None:
        return [], []
    return (
        _clean_list(seeds.queries, _clean_query, max_queries),
        _clean_list(seeds.hashtags, _clean_hashtag, max_hashtags),
    )


def build_search_terms(
    persona: Persona | dict,
    *,
    client: GeminiClient | None = None,
    settings: Settings | None = None,
    cache_key: str | None = None,
    max_queries: int = DEFAULT_MAX_QUERIES,
    max_hashtags: int = DEFAULT_MAX_HASHTAGS,
) -> SearchTerms:
    """Сформулировать по портрету, что искать: поисковые фразы и теги.

    Модель называет ТОЛЬКО ключевые слова — ников она не называет ни здесь, ни
    где-либо ещё в цепочке поиска (см. модульный докстринг). Всё, что она
    вернула, проходит санитайзер: похожее на ник до сети не доходит.

    * `persona` — портрет, объект или разобранный словарь.
    * `client` — клиент Gemini; по умолчанию создаётся свой.
    * `cache_key` — человекочитаемое имя записи кэша. В режиме `USE_FIXTURES`
      без него фикстуру не подложить (см. llm.py).
    * `max_queries` / `max_hashtags` — сколько слов оставить. Каждый запрос
      стоит платного вызова актора, поэтому потолки низкие.

    Отказ Gemini или пустой ответ не роняют шаг: ключевые слова берутся из
    `persona.search_seeds`, `source` становится `persona`. `KeywordsError` —
    если ключевых слов нет ни у модели, ни в портрете.
    """
    if max_queries < 1 and max_hashtags < 1:
        raise KeywordsError(
            f"Нечего просить: max_queries={max_queries}, max_hashtags={max_hashtags}"
        )

    settings = settings or get_settings()
    persona_obj = _as_persona(persona)
    brief = _persona_brief(persona_obj)
    if not brief:
        raise KeywordsError(
            "Из портрета нечего взять для поиска: ни общего знаменателя, ни тем, "
            "ни search_seeds. Перестройте портрет шагом persona."
        )

    llm_client = client or GeminiClient(settings)
    queries: list[str] = []
    hashtags: list[str] = []

    try:
        payload = llm_client.generate_json(
            _build_prompt(brief),
            KEYWORDS_SCHEMA,
            temperature=_TEMPERATURE,
            cache_key=cache_key,
            cache_prefix=_CACHE_PREFIX,
        )
    except LLMError as exc:
        logger.warning(
            "Gemini не ответил (%s) — ключевые слова беру из портрета (search_seeds). "
            "Прогон продолжается: сетевой отказ не повод остаться без поиска.",
            exc,
        )
    else:
        queries = _clean_list(payload.get("queries"), _clean_query, max_queries)
        hashtags = _clean_list(payload.get("hashtags"), _clean_hashtag, max_hashtags)

    source = "llm"
    if not queries and not hashtags:
        queries, hashtags = _persona_seeds(persona_obj, max_queries, max_hashtags)
        source = "persona"
    elif not queries or not hashtags:
        # Один список пуст — добираем недостающее из портрета, а не идём в поиск
        # с половиной каналов.
        seed_queries, seed_hashtags = _persona_seeds(persona_obj, max_queries, max_hashtags)
        filled = False
        if not queries and seed_queries:
            queries, filled = seed_queries, True
        if not hashtags and seed_hashtags:
            hashtags, filled = seed_hashtags, True
        if filled:
            source = "mixed"

    if not queries and not hashtags:
        raise KeywordsError(
            "Ключевых слов нет ни у модели, ни в портрете (search_seeds пуст или "
            "состоит из ников). Искать не по чему — перестройте портрет шагом persona."
        )

    logger.info(
        "Ключевые слова (%s): запросов %d, тегов %d",
        source,
        len(queries),
        len(hashtags),
    )
    return SearchTerms(queries=queries, hashtags=hashtags, source=source)
