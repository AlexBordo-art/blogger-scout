"""Модели данных проекта: профили, посты, метрики, кандидаты.

Здесь же живёт распознавание ссылок на профили соцсетей (ProfileRef.from_url) —
оно используется как при чтении эталонной таблицы (sheets.py), так и любым
другим кодом, которому нужно превратить произвольную строку в ссылку на профиль.
"""

from __future__ import annotations

import re
from datetime import datetime
from enum import StrEnum
from urllib.parse import urlparse

from pydantic import BaseModel, field_validator


class Platform(StrEnum):
    """Поддерживаемые платформы."""

    INSTAGRAM = "instagram"
    YOUTUBE = "youtube"
    TELEGRAM = "telegram"


class FetchStatus(StrEnum):
    """Результат попытки получить профиль/пост.

    PLATFORM_ERROR — это когда Instagram отдаёт HTTP 400 с ошибкой про удалённый
    ассет (происходит на ~15-20% аккаунтов). Это поломка на стороне Meta,
    НЕ наш rate limit и НЕ признак отсутствия аккаунта — такие аккаунты нужно
    учитывать отдельно от NOT_FOUND и RATE_LIMITED.
    """

    OK = "ok"
    NOT_FOUND = "not_found"
    BLOCKED = "blocked"
    PLATFORM_ERROR = "platform_error"
    RATE_LIMITED = "rate_limited"
    ERROR = "error"


# --- Распознавание ссылок -------------------------------------------------

# Служебные пути Instagram, не являющиеся ссылкой на профиль.
_IG_SERVICE_PATHS = {
    "p",
    "reel",
    "reels",
    "stories",
    "explore",
    "tv",
    "accounts",
    "directory",
    "about",
    "legal",
}

# Служебные пути YouTube, не являющиеся ссылкой на канал.
_YT_SERVICE_PATHS = {"watch", "shorts", "playlist", "results", "embed", "live", "post"}

# Идентификатор канала YouTube: регистрозависим, приводить к lower нельзя.
_YT_CHANNEL_ID_RE = re.compile(r"UC[A-Za-z0-9_-]{22}")

# Служебные пути Telegram, не являющиеся ссылкой на канал.
_TG_SERVICE_PATHS = {"joinchat"}


def _ensure_scheme(raw: str) -> str:
    """Добавить схему http(s), если её нет, чтобы urlparse корректно разобрал строку."""
    if re.match(r"^[a-zA-Z][a-zA-Z0-9+.\-]*://", raw):
        return raw
    return "https://" + raw.lstrip("/")


def _strip_www(host: str) -> str:
    return host[4:] if host.startswith("www.") else host


class ProfileRef(BaseModel):
    """Ссылка на профиль в конкретной соцсети."""

    platform: Platform
    handle: str
    url: str

    @field_validator("handle")
    @classmethod
    def _normalize_handle(cls, value: str) -> str:
        """handle хранится без '@' и без слэшей, в нижнем регистре.

        Исключение — идентификатор канала YouTube (UC + 22 символа): он
        регистрозависим, и приведение к нижнему регистру ломает запрос
        channels.list?id=. Такой handle сохраняется как есть.
        """
        cleaned = value.strip().lstrip("@").strip("/")
        if _YT_CHANNEL_ID_RE.fullmatch(cleaned):
            return cleaned
        return cleaned.lower()

    @classmethod
    def from_url(cls, raw: str) -> "ProfileRef | None":
        """Распознать ссылку на профиль Instagram/YouTube/Telegram из произвольной строки.

        Возвращает None, если платформу или handle определить не удалось
        (в том числе для голого '@nickname' без домена и для служебных путей
        вроде /p/, /reel/, /stories/, /shorts/, /joinchat и т.п.).
        """
        if not raw:
            return None
        text = raw.strip()
        if not text or " " in text or "\t" in text:
            return None

        # Голый '@nickname' — платформу не определить.
        if text.startswith("@"):
            return None

        parsed = urlparse(_ensure_scheme(text))
        host = _strip_www(parsed.netloc.lower())
        path_parts = [p for p in parsed.path.split("/") if p]

        if host in {"instagram.com"}:
            return cls._from_instagram(path_parts)
        if host in {"youtube.com", "m.youtube.com"}:
            return cls._from_youtube(path_parts)
        if host == "youtu.be":
            # Ссылка на видео, канал из неё не извлечь.
            return None
        if host in {"t.me", "telegram.me"}:
            return cls._from_telegram(path_parts)

        return None

    @classmethod
    def _from_instagram(cls, path_parts: list[str]) -> "ProfileRef | None":
        if not path_parts:
            return None
        first = path_parts[0].lower()
        if first in _IG_SERVICE_PATHS:
            return None
        handle = first
        if not handle:
            return None
        return cls(platform=Platform.INSTAGRAM, handle=handle, url=f"https://instagram.com/{handle}")

    @classmethod
    def _from_youtube(cls, path_parts: list[str]) -> "ProfileRef | None":
        if not path_parts:
            return None
        first = path_parts[0]

        if first.startswith("@"):
            handle = first[1:]
            if not handle:
                return None
            return cls(platform=Platform.YOUTUBE, handle=handle, url=f"https://youtube.com/@{handle}")

        if first.lower() in _YT_SERVICE_PATHS:
            return None

        if first == "c" and len(path_parts) > 1:
            handle = path_parts[1]
            if not handle:
                return None
            return cls(platform=Platform.YOUTUBE, handle=handle, url=f"https://youtube.com/c/{handle}")

        if first == "channel" and len(path_parts) > 1:
            handle = path_parts[1]
            if not handle:
                return None
            return cls(
                platform=Platform.YOUTUBE, handle=handle, url=f"https://youtube.com/channel/{handle}"
            )

        return None

    @classmethod
    def _from_telegram(cls, path_parts: list[str]) -> "ProfileRef | None":
        if not path_parts:
            return None
        first = path_parts[0]

        if first in _TG_SERVICE_PATHS or first.startswith("+"):
            return None

        if first == "s" and len(path_parts) > 1:
            handle = path_parts[1]
        else:
            handle = first

        if not handle:
            return None
        return cls(platform=Platform.TELEGRAM, handle=handle, url=f"https://t.me/{handle}")


class Post(BaseModel):
    """Один пост/видео из профиля."""

    id: str
    url: str
    caption: str | None
    likes: int | None
    comments: int | None
    views: int | None
    published_at: datetime | None
    is_video: bool
    duration_sec: float | None
    is_short: bool | None
    thumbnail_url: str | None
    video_url: str | None


class Profile(BaseModel):
    """Профиль блогера на конкретной платформе."""

    ref: ProfileRef
    status: FetchStatus
    display_name: str | None
    bio: str | None
    followers: int | None
    following: int | None
    posts_count: int | None
    is_verified: bool | None
    is_business: bool | None
    external_url: str | None
    avatar_url: str | None
    numeric_id: str | None  # нужен для Instagram chaining
    posts: list[Post] = []
    fetched_at: datetime
    raw: dict = {}
    error: str | None


class Metrics(BaseModel):
    """Агрегированные метрики вовлечённости по выборке постов."""

    er: float | None
    avg_likes: float | None
    avg_comments: float | None
    avg_views: float | None
    posts_per_week: float | None
    shorts_ratio: float | None
    avg_duration_sec: float | None
    sample_size: int


class CandidateSource(StrEnum):
    """Откуда взялся кандидат в блогеры — то есть из какого сетевого ответа его ник.

    Все значения, кроме ``LLM_SEARCH`` и ``SEED``, означают реальный канал
    поиска: ник пришёл из выдачи площадки, а не из памяти модели.

    ``LLM_SEARCH`` **выведено из употребления** и новым кандидатам больше не
    присваивается (тест-страж ``test_no_candidate_gets_llm_search_source``).
    Значение оставлено только ради чтения старых файлов состояния и отчётов,
    сделанных до переделки поиска: удаление сломало бы ``--resume`` на них.
    """

    IG_RELATED = "ig_related"
    IG_SEARCH = "ig_search"
    IG_HASHTAG = "ig_hashtag"
    IG_FOLLOWERS = "ig_followers"
    IG_CHAINING = "ig_chaining"
    YT_SEARCH = "yt_search"
    TG_SEARCH = "tg_search"
    LLM_SEARCH = "llm_search"
    SEED = "seed"


class ChannelRun(BaseModel):
    """Чем закончился один канал поиска — материал для честной таблицы в отчёте.

    ``status``:

    * ``ok`` — канал отработал и что-то вернул (в том числе ноль находок);
    * ``degraded`` — канал доступен, но данных не даёт (``ig_related``:
      площадка возвращает пустой список) либо сорвался на сетевой ошибке;
    * ``exhausted`` — упёрся в потолок бюджета Apify, вызов не делался;
    * ``skipped`` — канал не запускался вовсе (нет ключа, нет сессии,
      площадка не входит в приоритет портрета, набрано достаточно).
    """

    name: str
    status: str
    reason: str | None = None
    found: int = 0
    calls: int = 0
    items: int = 0


class Candidate(BaseModel):
    """Кандидат в похожие блогеры на разных стадиях пайплайна."""

    ref: ProfileRef
    source: CandidateSource
    verified: bool = False
    profile: Profile | None
    metrics: Metrics | None
    score: float | None
    reasoning: str | None
    rejected_reason: str | None


# ============================================================================
# Выходы языковой модели: портрет эталона, скоринг кандидата, оффер.
#
# Источник истины — JSON-схемы, зашитые в prompts/01_persona.md, 02_scoring.md,
# 03_offer.md (раздел «Схема ответа» каждого файла). Имена полей совпадают со
# схемой один в один — от этого зависит разбор ответа Gemini.
#
# LLM-ответ может быть неполным: промпты явно разрешают возвращать null вместо
# значения, когда данных не хватает (Trait и Range целиком nullable, часть
# полей необязательна). Поэтому у полей, не входящих в "required" схемы,
# стоит default — в отличие от остальных моделей файла, где required-поля без
# default обязаны присутствовать в ключе, но могут иметь значение None
# (тот же приём, что у Post/Profile/Metrics выше).
#
# Порядок полей в каждом классе намеренно повторяет propertyOrdering из
# промпта: код, который соберёт response_schema для Gemini из этих моделей,
# унаследует и порядок генерации (см. приём 6 в prompts/README.md).
#
# Жёсткие правила, которые промпты прямо поручают проверять коду, а не
# доверять модели (prompts/README.md, «Двойная проверка на стороне кода»),
# вынесены в функции в самом низу файла: check_persona_alternatives,
# recompute_total_score, validate_scoring, check_offer_length. Они ничего не
# бросают — только возвращают список нарушений, чтобы вызывающий код сам
# решал, что делать с невалидным ответом модели.
# ============================================================================


class Confidence(StrEnum):
    """Уверенность в наблюдении/оценке. Используется в Trait, BrandHypothesis, AxisScore."""

    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class Prevalence(StrEnum):
    """У скольких эталонов подтверждается признак портрета (Trait.prevalence)."""

    ALL = "all"
    MOST = "most"
    SOME = "some"


# --- Портрет эталона (prompts/01_persona.md) --------------------------------


class Evidence(BaseModel):
    """Ссылка на конкретное место во входных данных, подтверждающее наблюдение."""

    handle: str
    source: str
    detail: str


class Trait(BaseModel):
    """Один наблюдаемый признак портрета.

    В промпте `Trait` целиком nullable: если опереться не на что, поле,
    ссылающееся на Trait, приходит как null целиком, а не с пустыми строками
    внутри.
    """

    statement: str
    evidence: list[Evidence] = []
    prevalence: Prevalence
    confidence: Confidence


class Range(BaseModel):
    """Числовой диапазон min/max/median. Целиком nullable, если диапазон не задан."""

    min: float | None
    max: float | None
    median: float | None
    sample_handles: list[str] = []
    note: str | None = None


class VisualStyle(BaseModel):
    palette: Trait | None = None
    lighting: Trait | None = None
    composition: Trait | None = None
    editing_pace: Trait | None = None
    camera_style: Trait | None = None


class Delivery(BaseModel):
    tone: Trait | None = None
    address_to_viewer: Trait | None = None
    speech_pace: Trait | None = None
    staging_level: Trait | None = None
    humor: Trait | None = None


class Content(BaseModel):
    themes: list[Trait] = []
    formats: list[Trait] = []
    signature_devices: list[Trait] = []


class Audience(BaseModel):
    who_watches: Trait | None = None
    signals_from_comments: Trait | None = None
    inferred_demographics: Trait | None = None
    not_derivable: list[str] = []


class PlatformRange(BaseModel):
    """Диапазон подписчиков/вовлечённости для одной площадки (quant_ranges.per_platform)."""

    platform: Platform
    followers: Range | None = None
    engagement_percent: Range | None = None
    note: str | None = None


class QuantRanges(BaseModel):
    er_basis: str | None = None
    followers: Range | None = None
    engagement_percent: Range | None = None
    posts_per_week: Range | None = None
    per_platform: list[PlatformRange] = []


class Counterexample(BaseModel):
    handle: str
    what_differs: str


class CommonDenominator(BaseModel):
    """Общий знаменатель — главное поле портрета."""

    statement: str
    why_it_matters: str | None = None
    holds_for: list[str] = []
    evidence: list[Evidence] = []
    counterexamples: list[Counterexample] = []
    what_it_is_not: str


class StopFactorSeverity(StrEnum):
    HARD = "hard"
    SOFT = "soft"


class StopFactor(BaseModel):
    factor: str
    how_to_detect: str
    severity: StopFactorSeverity
    why: str | None = None


class PriceSegmentGuess(StrEnum):
    MASS_MARKET = "масс-маркет"
    MID = "средний"
    PREMIUM = "премиум"
    UNDEFINED = "не определить"


class PriceSegment(BaseModel):
    guess: PriceSegmentGuess
    reasoning: str


class BarterIdea(BaseModel):
    what_we_give: str
    what_we_ask: str
    why_fits: str


class OutreachTone(BaseModel):
    statement: str
    do: list[str] = []
    dont: list[str] = []


class BrandAlternative(BaseModel):
    hypothesis: str
    why_less_likely: str


class BrandHypothesis(BaseModel):
    reasoning: str
    product_category: str
    positioning: str | None = None
    target_audience: str
    price_segment: PriceSegment | None = None
    barter_ideas: list[BarterIdea] = []
    outreach_tone: OutreachTone
    # required в схеме (prompts/01_persona.md, раздел 6 + чеклист раздела 8, п.8:
    # альтернативная гипотеза обязательна) — поэтому без default, ключ должен
    # присутствовать. Пустой список при этом не роняет разбор — он всё ещё
    # валидный list[BrandAlternative]; отсутствие альтернатив ловит
    # check_persona_alternatives ниже, а не pydantic-исключение.
    alternatives: list[BrandAlternative]
    confidence: Confidence


class PlatformPriority(BaseModel):
    platform: Platform
    reason: str


class SearchSeeds(BaseModel):
    queries: list[str] = []
    hashtags: list[str] = []
    platform_priority: list[PlatformPriority] = []
    exclude: list[str] = []


class DataGap(BaseModel):
    what_missing: str
    impact: str


class Persona(BaseModel):
    """Портрет идеального блогера — ответ prompts/01_persona.md."""

    visual_style: VisualStyle
    delivery: Delivery
    content: Content
    audience: Audience
    quant_ranges: QuantRanges
    common_denominator: CommonDenominator
    stop_factors: list[StopFactor] = []
    brand_hypothesis: BrandHypothesis
    search_seeds: SearchSeeds | None = None
    data_gaps: list[DataGap] = []


# --- Скоринг кандидата (prompts/02_scoring.md) -------------------------------


class Axis(StrEnum):
    VISUAL = "visual"
    DELIVERY = "delivery"
    TOPICS = "topics"
    AUDIENCE = "audience"
    METRICS = "metrics"


class MatchesPersona(StrEnum):
    MATCH = "match"
    PARTIAL = "partial"
    MISMATCH = "mismatch"
    NOT_APPLICABLE = "not_applicable"


class Observation(BaseModel):
    axis: Axis
    what_seen: str
    source_ref: str
    matches_persona: MatchesPersona


class AxisScore(BaseModel):
    """Оценка по одной оси. Порядок полей намеренный: сперва обоснование, балл — последним."""

    justification: str
    evidence_refs: list[str] = []
    confidence: Confidence
    score: int


class Axes(BaseModel):
    visual: AxisScore
    delivery: AxisScore
    topics: AxisScore
    audience: AxisScore
    metrics: AxisScore


class RedFlagType(StrEnum):
    ENGAGEMENT_ANOMALY = "engagement_anomaly"
    BOUGHT_FOLLOWERS = "bought_followers"
    DEAD_AUDIENCE = "dead_audience"
    COMPETITOR_ADS = "competitor_ads"
    TONE_MISMATCH = "tone_mismatch"
    STOP_FACTOR_HIT = "stop_factor_hit"
    CONTENT_GAP = "content_gap"


class RedFlagSeverity(StrEnum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class RedFlag(BaseModel):
    type: RedFlagType
    detail: str
    evidence: str
    severity: RedFlagSeverity


class Verdict(StrEnum):
    TAKE = "take"
    MAYBE = "maybe"
    REJECT = "reject"


class AxisWeights(BaseModel):
    """Веса осей скоринга. Значения по умолчанию — из prompts/02_scoring.md, сумма 1.00."""

    visual: float = 0.25
    delivery: float = 0.20
    topics: float = 0.20
    audience: float = 0.15
    metrics: float = 0.20


class ScoringResult(BaseModel):
    """Оценка одного кандидата по портрету — ответ prompts/02_scoring.md.

    `total_score`, пришедший от модели, при разборе не пересчитывается и не
    проверяется на жёсткие правила автоматически — для этого вызови
    `validate_scoring` отдельно (см. низ файла). Промпт прямо говорит не
    доверять арифметике модели.
    """

    candidate_handle: str
    platform: Platform | None = None
    observations: list[Observation] = []
    axes: Axes
    red_flags: list[RedFlag] = []
    score_breakdown: str
    total_score: float
    verdict: Verdict
    verdict_reason: str
    what_would_change_verdict: str | None = None
    data_gaps: list[str] = []


# --- Оффер (prompts/03_offer.md) ---------------------------------------------


class PlatformVariant(StrEnum):
    INSTAGRAM_DIRECT = "instagram_direct"
    EMAIL = "email"
    TELEGRAM = "telegram"


class Hook(BaseModel):
    detail: str
    source_ref: str
    why_it_matters: str


class BarterOffer(BaseModel):
    what_we_give: str
    what_we_ask: str
    format: str
    timing: str | None = None


class SelfCheck(BaseModel):
    """Самопроверка модели перед выдачей письма.

    Не заменяет проверку кодом (`check_offer_length` ниже) — только дешёвый
    сигнал для повторного вызова, см. prompts/README.md, приём 12.
    """

    banned_phrases_found: list[str] = []
    hooks_are_from_input: bool
    no_invented_facts: bool
    length_ok: bool
    has_concrete_barter: bool
    has_opt_out: bool
    notes: str | None = None


class Offer(BaseModel):
    """Персональный оффер блогеру — ответ prompts/03_offer.md."""

    platform_variant: PlatformVariant
    hooks_used: list[Hook] = []
    barter_offer: BarterOffer
    subject: str | None = None
    body: str
    char_count: int
    self_check: SelfCheck


# --- Жёсткие правила: код не доверяет арифметике и лимитам модели -----------
#
# prompts/README.md, раздел «Двойная проверка на стороне кода»: total_score
# пересчитывается из axes и весов, длина письма и тема сверяются с лимитами
# площадки. Ничего здесь не бросает исключений — функции возвращают списки
# нарушений (или объект с ними), чтобы вызывающий код сам решал, что делать
# с невалидным ответом модели (повторный запрос, понижение балла и т. п.).

# Раздел 5 prompts/02_scoring.md: флаг severity=high ограничивает потолок балла.
_HIGH_FLAG_SCORE_CAP = 40.0

# Раздел 5 prompts/02_scoring.md, правило 2: жёсткий (severity=hard) стоп-фактор
# портрета ограничивает потолок балла и требует verdict="reject".
_HARD_STOP_FACTOR_SCORE_CAP = 30.0

# Раздел 5 prompts/02_scoring.md, правило 3: от скольких осей с confidence="low"
# verdict не может быть выше "maybe".
_LOW_CONFIDENCE_AXES_THRESHOLD = 2

# Раздел 5 prompts/02_scoring.md, правило 4: пороги вердикта по сумме баллов.
# total_score >= 70 -> take; 45..69 -> maybe; ниже 45 -> reject.
_TAKE_SCORE_THRESHOLD = 70.0
_MAYBE_SCORE_THRESHOLD = 45.0

# Раздел 5 prompts/03_offer.md.
OFFER_BODY_LENGTH_LIMITS: dict[PlatformVariant, int] = {
    PlatformVariant.INSTAGRAM_DIRECT: 600,
    PlatformVariant.TELEGRAM: 800,
    PlatformVariant.EMAIL: 1200,
}
OFFER_SUBJECT_MAX_LENGTH = 60


def check_persona_alternatives(persona: Persona) -> list[str]:
    """Проверить чеклист раздела 8 prompts/01_persona.md, пункт 8: у гипотезы
    о бренде должна быть минимум одна конкурирующая альтернатива.

    Схема требует ключ `alternatives` (см. `required` и `minItems: 1` в разделе 6),
    но pydantic-модель это не гарантирует — ключ обязателен, а вот пустой список
    внутри него всё ещё валиден и не роняет разбор. Несоответствие чеклисту
    ловится здесь. Ничего не бросает — возвращает список нарушений.
    """
    if not persona.brand_hypothesis.alternatives:
        return [
            "brand_hypothesis.alternatives пуст — чеклист промпта (раздел 8, п.8) "
            "требует минимум одну альтернативную гипотезу о бренде"
        ]
    return []


def recompute_total_score(axes: Axes, weights: AxisWeights | None = None) -> float:
    """Пересчитать total_score из axes и весов — арифметике модели не доверяют.

    prompts/02_scoring.md: «total_score код пересчитывает сам из axes и весов —
    модели верим в обоснованиях, а не в арифметике.»
    """
    w = weights or AxisWeights()
    total = (
        axes.visual.score * w.visual
        + axes.delivery.score * w.delivery
        + axes.topics.score * w.topics
        + axes.audience.score * w.audience
        + axes.metrics.score * w.metrics
    )
    return round(total, 2)


class ScoringValidation(BaseModel):
    """Результат проверки жёстких правил раздела 5 prompts/02_scoring.md."""

    recomputed_total_score: float
    violations: list[str] = []

    @property
    def is_valid(self) -> bool:
        return not self.violations


def validate_scoring(
    scoring: ScoringResult, weights: AxisWeights | None = None, tolerance: float = 0.5
) -> ScoringValidation:
    """Проверить ответ промпта 02 на арифметику и жёсткие правила раздела 5.

    1. total_score должен совпадать с суммой axes*weights (в пределах tolerance) —
       арифметике модели не доверяют.
    2. Хотя бы один red_flag с severity="high" -> пересчитанный total_score не
       выше 40, а verdict не может быть "take".
    3. Сработал жёсткий (severity="hard") стоп-фактор портрета -> пересчитанный
       total_score не выше 30, а verdict обязан быть "reject". ScoringResult не
       хранит severity исходного StopFactor из persona (её там просто нет —
       модель Persona сюда не передаётся), поэтому признаком служит red_flag с
       type="stop_factor_hit" и его собственным severity="high": по разделу 4
       промпта это и есть сработавший стоп-фактор, а "high" — как модель
       отмечает совпадение именно с жёстким (не мягким) стоп-фактором портрета.
    4. Две и более оси с confidence="low" -> verdict не может быть "take"
       (не выше "maybe").

    Ничего не бросает: `violations` пуст, если ни одно правило не нарушено.
    """
    violations: list[str] = []
    recomputed = recompute_total_score(scoring.axes, weights)

    if abs(recomputed - scoring.total_score) > tolerance:
        violations.append(
            f"total_score модели ({scoring.total_score}) расходится с пересчитанным "
            f"из axes и весов ({recomputed})"
        )

    has_high_flag = any(flag.severity == RedFlagSeverity.HIGH for flag in scoring.red_flags)
    if has_high_flag:
        if recomputed > _HIGH_FLAG_SCORE_CAP:
            violations.append(
                f"есть red_flag severity=high, но пересчитанный total_score ({recomputed}) "
                f"выше потолка {_HIGH_FLAG_SCORE_CAP}"
            )
        if scoring.verdict == Verdict.TAKE:
            violations.append("есть red_flag severity=high, но verdict='take' запрещён этим правилом")

    has_hard_stop_factor_hit = any(
        flag.type == RedFlagType.STOP_FACTOR_HIT and flag.severity == RedFlagSeverity.HIGH
        for flag in scoring.red_flags
    )
    if has_hard_stop_factor_hit:
        if recomputed > _HARD_STOP_FACTOR_SCORE_CAP:
            violations.append(
                f"сработал жёсткий стоп-фактор портрета, но пересчитанный total_score "
                f"({recomputed}) выше потолка {_HARD_STOP_FACTOR_SCORE_CAP}"
            )
        if scoring.verdict != Verdict.REJECT:
            violations.append(
                f"сработал жёсткий стоп-фактор портрета, но verdict='{scoring.verdict.value}' "
                "— по этому правилу verdict обязан быть 'reject'"
            )

    low_confidence_axes = sum(
        1
        for axis_score in (
            scoring.axes.visual,
            scoring.axes.delivery,
            scoring.axes.topics,
            scoring.axes.audience,
            scoring.axes.metrics,
        )
        if axis_score.confidence == Confidence.LOW
    )
    if low_confidence_axes >= _LOW_CONFIDENCE_AXES_THRESHOLD and scoring.verdict == Verdict.TAKE:
        violations.append(
            f"{low_confidence_axes} осей оценены с confidence='low', но verdict='take' — "
            "по этому правилу verdict не может быть выше 'maybe'"
        )

    return ScoringValidation(recomputed_total_score=recomputed, violations=violations)


def check_offer_length(offer: Offer) -> list[str]:
    """Проверить лимиты длины из раздела 5 prompts/03_offer.md.

    Директ Instagram — 600 знаков, Telegram — 800, e-mail — 1200 в теле письма
    и до 60 знаков в теме. Для e-mail тема обязательна, для директа и Telegram
    должна быть null. Ничего не бросает — возвращает список нарушений.
    """
    violations: list[str] = []

    limit = OFFER_BODY_LENGTH_LIMITS[offer.platform_variant]
    body_length = len(offer.body)
    if body_length > limit:
        violations.append(
            f"body длиннее лимита площадки {offer.platform_variant.value}: {body_length} > {limit}"
        )

    if offer.platform_variant == PlatformVariant.EMAIL:
        if not offer.subject:
            violations.append("для email обязателен subject")
        elif len(offer.subject) > OFFER_SUBJECT_MAX_LENGTH:
            violations.append(f"subject длиннее {OFFER_SUBJECT_MAX_LENGTH} знаков: {len(offer.subject)}")
    elif offer.subject is not None:
        violations.append(f"subject должен быть null для площадки {offer.platform_variant.value}")

    return violations


# --- Бюджет платных вызовов Apify (budget.py) --------------------------------
#
# Модели отчёта о бюджете лежат здесь, а не в report.py, из-за направления
# импортов. models.py — лист графа: он не импортирует ни одного модуля пакета,
# поэтому его может тянуть кто угодно. report.py, наоборот, тянет discovery,
# offers, scoring, sheets; положи BudgetReport туда — и budget.py обязан
# импортировать report.py, а как только счётчик бюджета появится в каналах
# поиска, замкнётся цикл discovery -> budget -> report -> discovery. Отсюда же
# и пара моделей: BudgetEvent в budget.py — рабочий dataclass, который канал
# наполняет по ходу прогона, BudgetEventReport — его снимок для отчёта (тот же
# приём, что у ScoringOutcome/ScoringReport в report.py).


class BudgetEventReport(BaseModel):
    """Один платный вызов актора в отчёте: сколько просили, сколько пришло."""

    channel: str
    actor: str
    requested: int
    received: int


class BudgetReport(BaseModel):
    """Итог по бюджету Apify за прогон.

    `calls` — сколько запусков актора состоялось, `items` — сколько
    оплачиваемых результатов пришло (именно пришло, а не было запрошено),
    `cost_usd` — оценка расхода по тарифам `budget._PRICE_PER_1000`.

    `max_calls`/`max_items` — потолки прогона: без них отчёт показывает
    расход без масштаба («150 результатов» — это много или мало?). Оба со
    значением по умолчанию, чтобы читались отчёты, снятые до их появления.
    """

    calls: int
    items: int
    cost_usd: float
    max_calls: int = 0
    max_items: int = 0
    events: list[BudgetEventReport] = []
