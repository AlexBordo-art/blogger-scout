"""Поиск новых кандидатов: ники приходят из сетевых ответов площадок, а не от модели.

Шаг стоит между портретом (persona.py) и скорингом. Раньше кандидатов называла
сама модель — и из 20 предложенных ников 8 не существовали, а подтвердить не
удалось ни одного. Теперь роль модели сведена к одному вызову: сформулировать,
ЧТО искать (`keywords.build_search_terms`). Кого именно нашли — решает выдача
площадок.

    портрет (Persona)
      -> ключевые слова                     -> keywords.build_search_terms  ← единственный вызов модели
      -> каналы поиска в порядке приоритета -> sources/apify_discovery
      -> дедуп и вычитание известных        -> _key / _is_excluded          ← ДО платных вызовов
      -> ранжирование пула кодом            -> _rank_pool
      -> один батч profile-scraper в кэш    -> _prewarm_shortlist
      -> подтверждение существования        -> verify.verify_candidates (сеть уже не нужна)
      -> детерминированный отсев по портрету-> _portrait_violation
      -> DiscoveryResult (четыре списка + каналы + бюджет + слова)

ГЛАВНОЕ ПРАВИЛО
---------------
**Ни один ник в результате не порождён языковой моделью.** Единственное место,
где модель участвует, — `keywords.py`, и её ответ там не может содержать ник:
схема состоит из двух списков строк, а санитайзер отбрасывает всё похожее на
ник или ссылку. `CandidateSource.LLM_SEARCH` новым кандидатам не присваивается
нигде (тест-страж `test_no_candidate_gets_llm_search_source`).

КАНАЛЫ И ИХ ЧЕСТНЫЕ СТАТУСЫ
---------------------------
Каждый канал возвращает `ChannelRun` со статусом `ok` / `degraded` /
`exhausted` / `skipped` и причиной. Пустой и деградировавший канал — это
материал отчёта, а не то, что нужно прятать:

* `ig_search` — apify/instagram-search-scraper. Отдаёт **полный профиль**, поэтому
  его находки кладутся прямо в кэш `instagram` (`_cache_search_profiles`) и
  второго платного обогащения не требуют;
* `ig_hashtag` — apify/instagram-hashtag-scraper. Отдаёт посты, числа подписчиков
  в ответе нет вообще — только этим находкам нужен `_prewarm_shortlist`;
* `ig_related` — бесплатный разбор `relatedProfiles` из накопленного кэша. На
  пробах 2026-07-29 площадка вернула пустой список у всех профилей, поэтому
  статус канала практически всегда `degraded`;
* `yt_search` — YouTubeCollector.search, стоит квоту, а не деньги;
* `ig_chaining` / `ig_followers` — instaloader; за тем же WAF: анонимно ноль,
  с логином 403. Всегда `skipped` с причиной;
* `tg_search` — открытого поиска каналов у Telegram нет. Всегда `skipped`.

ЦЕНА ПРОГОНА
------------
Платные вызовы проходят через `budget.ApifyBudget`: канал спрашивает `reserve()`
перед запросом и сообщает `record()` после. Исчерпанный бюджет — штатный исход
(`exhausted`), а не авария. `verify_candidates` вызывается с обнулёнными
паузами: пауза защищает сеть, а сети в этом вызове уже нет — профили лежат в
кэше после `_prewarm_shortlist`.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field, replace as _replace
from pathlib import Path
from typing import Iterable, Sequence

from pydantic import BaseModel, ValidationError

from . import brief as brief_module
from . import cache as cache_module
from .budget import ApifyBudget
from .config import Settings, get_settings
from .keywords import KeywordsError, SearchTerms, build_search_terms
from .llm import GeminiClient
from .models import (
    BudgetReport,
    Candidate,
    CandidateSource,
    ChannelRun,
    Persona,
    Platform,
    Profile,
    ProfileRef,
    Range,
)
from .persona import load_quarantine_from_notes
from .sources.apify_discovery import (
    RawFind,
    hashtag_posts,
    parse_hashtag_posts,
    parse_search_users,
    related_from_cache,
    search_users,
)
from .sources.apify_instagram import ApifyBatchError, fetch_profiles_batch, normalize_item
from .sources.instagram import _CACHE_NAMESPACE, _normalize_handle
from .verify import verify_candidates

logger = logging.getLogger(__name__)

# Выжимка портрета и обеззараживание ненадёжного текста живут в brief.py: то же
# самое понадобилось шагу keywords.py, а прямой импорт между шагами замкнул бы
# цикл. Имена остаются доступны и отсюда — на них ссылается код этого модуля.
_MAX_TEXT_LEN = brief_module._MAX_TEXT_LEN
_MAX_SEED_LEN = brief_module._MAX_SEED_LEN
_UNTRUSTED_NOTICE = brief_module._UNTRUSTED_NOTICE
_sanitize = brief_module._sanitize
_range_text = brief_module._range_text
_persona_brief = brief_module._persona_brief

#: Сколько кандидатов нужно по заданию заказчика (3-5 новых блогеров).
DEFAULT_LIMIT = 5

#: Сколько раз разрешено добрать кандидатов из уже собранного пула.
DEFAULT_MAX_ROUNDS = 3

# Во сколько раз число подписчиков должно выйти за диапазон портрета, чтобы
# кандидат отсеивался детерминированно. Запас намеренно большой: диапазон
# считается по маленькой эталонной выборке. Ловит класс ошибок уровня
# «nike среди нано-блогеров» (разрыв в тысячи раз).
_FOLLOWERS_TOLERANCE = 10.0

# Мёртвая вовлечённость. Порог не выдуман здесь: это дословно признак
# `engagement_anomaly` из prompts/02_scoring.md, раздел 4 — «Instagram: ER ниже
# 0,5% при аудитории больше 20 тысяч — подозрительно». Промпт этим признаком
# уже пользуется, кандидату с ним ставится флаг severity=high, а флаг по
# правилу 1 раздела 5 роняет балл до 40 и вердикт до reject. То есть такой
# кандидат ГАРАНТИРОВАННО не пройдёт — но узнаём мы это, только потратив на
# него слот из `limit` и полный вызов модели. Проверка тут ничего не ужесточает
# и не ослабляет: она применяет уже объявленный критерий раньше и дешевле, а
# сам кандидат попадает в `filtered` с этой причиной и виден в отчёте.
_DEAD_ER_PERCENT = 0.5
_DEAD_ER_MIN_FOLLOWERS = 20_000

# Сколько ников набирать в пул и сколько из них проверять: пул — с запасом на
# отсев, шортлист — то, за что реально платим обогащением и проверкой.
_POOL_MULTIPLIER = 4
_SHORTLIST_MULTIPLIER = 3

# Сколько поисковых фраз уходит в платный поиск за прогон. Каждая — отдельный
# запуск актора, поэтому потолок низкий (см. HANDOFF: queries[:3]).
_MAX_QUERIES_PER_RUN = 3

# Сколько тегов уходит в хэштеговый актор за вызов. Потолок обязателен:
# ``resultsLimit`` актор применяет К КАЖДОМУ тегу, поэтому шесть тегов по 40
# результатов — это 240 оплачиваемых результатов за один «дешёвый» вызов, и
# ``ApifyBudget.reserve`` такой перерасход поймать уже не успеет (он считает по
# факту ответа). Три тега — верхняя граница, которую бюджет переживёт.
_MAX_TAGS_PER_RUN = 3

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

#: Подставные ответы поисковых акторов для сухого прогона. Это записанные формы
#: реальных ответов, а не выдумка модели: разбираются теми же parse_*-функциями.
DRY_RUN_CHANNELS_FIXTURE = _PROJECT_ROOT / "fixtures" / "dry_run" / "discovery_channels.json"

CHANNEL_IG_RELATED = "ig_related"
CHANNEL_IG_SEARCH = "ig_search"
CHANNEL_IG_HASHTAG = "ig_hashtag"
CHANNEL_IG_CHAINING = "ig_chaining"
CHANNEL_IG_FOLLOWERS = "ig_followers"
CHANNEL_YT_SEARCH = "yt_search"
CHANNEL_TG_SEARCH = "tg_search"

# В .env каналы перечисляются коротко (DISCOVERY_CHANNELS=related,search,...),
# а в отчёте и в CandidateSource у них полные имена.
_CHANNEL_ALIASES = {
    "related": CHANNEL_IG_RELATED,
    "search": CHANNEL_IG_SEARCH,
    "hashtag": CHANNEL_IG_HASHTAG,
    "chaining": CHANNEL_IG_CHAINING,
    "followers": CHANNEL_IG_FOLLOWERS,
    "yt": CHANNEL_YT_SEARCH,
    "youtube": CHANNEL_YT_SEARCH,
    "tg": CHANNEL_TG_SEARCH,
    "telegram": CHANNEL_TG_SEARCH,
}

# Имя канала в тарифах budget.py (там они короткие, см. _PRICE_PER_1000).
_BUDGET_CHANNEL = {
    CHANNEL_IG_SEARCH: "search",
    CHANNEL_IG_HASHTAG: "hashtag",
    CHANNEL_IG_RELATED: "related",
    CHANNEL_IG_CHAINING: "chaining",
    CHANNEL_IG_FOLLOWERS: "followers",
    CHANNEL_YT_SEARCH: "yt",
}

_SEARCH_ACTOR = "apify~instagram-search-scraper"
_HASHTAG_ACTOR = "apify~instagram-hashtag-scraper"
_PROFILE_ACTOR = "apify~instagram-profile-scraper"

_PROFILE_URL: dict[Platform, str] = {
    Platform.INSTAGRAM: "https://instagram.com/{handle}",
    Platform.YOUTUBE: "https://youtube.com/@{handle}",
    Platform.TELEGRAM: "https://t.me/{handle}",
}


class DiscoveryError(RuntimeError):
    """Искать не по чему: портрет не разобрался или параметры вызова бессмысленны."""


class DiscoveryResult(BaseModel):
    """Итог поиска. Четыре списка вместо одного — у каждого свой инвариант.

    * ``confirmed`` — ``verified=True``, ``rejected_reason=None``. Аккаунт
      существует, профиль и метрики собраны. Только эти кандидаты идут дальше
      в скоринг.
    * ``unverified`` — ``verified=False``, ``rejected_reason=None``. Проверить
      не удалось: сеть, лимит площадки, квота YouTube. Это НЕ доказательство
      отсутствия аккаунта — список возвращается, чтобы прогнать его позже, а не
      чтобы выбросить молча.
    * ``rejected`` — ``verified=False``, ``rejected_reason`` задан. Площадка
      детерминированно ответила, что аккаунта нет.
    * ``filtered`` — ``verified=True``, ``rejected_reason`` задан. Аккаунт
      существует, но не проходит детерминированно проверяемую часть портрета
      (см. ``_portrait_violation``).

    ``rounds`` — сколько заходов проверки сделано, ``requested`` — сколько
    подтверждённых кандидатов просили.

    ``channels``, ``budget``, ``terms`` появились вместе с переделкой поиска и
    **обязаны иметь значения по умолчанию**: без них перестали бы читаться файлы
    состояния предыдущих прогонов (``--resume`` по ``cache/run-live``).
    """

    confirmed: list[Candidate] = []
    unverified: list[Candidate] = []
    rejected: list[Candidate] = []
    filtered: list[Candidate] = []
    requested: int
    rounds: int
    channels: list[ChannelRun] = []
    budget: BudgetReport | None = None
    terms: SearchTerms | None = None

    @property
    def is_complete(self) -> bool:
        """Набралось ли запрошенное число подтверждённых кандидатов."""
        return len(self.confirmed) >= self.requested


# --- Кого не предлагать: эталоны, ловушки, дубли -------------------------------


def _key(ref: ProfileRef) -> tuple[str, str]:
    return ref.platform.value, ref.handle.lower()


def _exclusion_keys(entries: Iterable[str | ProfileRef]) -> tuple[set[tuple[str, str]], set[str]]:
    """Разложить записи исключений на пары (площадка, ник) и ники без площадки.

    Принимаются `ProfileRef`, ссылка на профиль, форма `instagram:handle` и
    голый ник с `@` или без. Голый ник исключает профиль на ЛЮБОЙ площадке:
    блогеры дублируют один ник в нескольких соцсетях, да и ловушки в таблице
    заказчика повторяются. Разбор намеренно повторяет правила карантина
    persona.py — оба шага должны понимать один и тот же формат списка.
    """
    pairs: set[tuple[str, str]] = set()
    handles: set[str] = set()

    for entry in entries:
        if isinstance(entry, ProfileRef):
            pairs.add(_key(entry))
            continue

        text = str(entry or "").strip()
        if not text:
            continue

        ref = ProfileRef.from_url(text)
        if ref is not None:
            pairs.add(_key(ref))
            continue

        platform_prefix, _, rest = text.partition(":")
        if rest and platform_prefix.lower() in {p.value for p in Platform}:
            handle = rest.strip().lstrip("@").strip("/").lower()
            if handle:
                pairs.add((platform_prefix.lower(), handle))
                continue

        handle = text.lstrip("@").strip("/").lower()
        if not handle or " " in handle or "/" in handle:
            logger.debug("Запись исключения не распознана, пропускаю: %r", entry)
            continue
        handles.add(handle)

    return pairs, handles


def _is_excluded(ref: ProfileRef, pairs: set[tuple[str, str]], handles: set[str]) -> bool:
    platform, handle = _key(ref)
    return (platform, handle) in pairs or handle in handles


# --- Детерминированная часть портрета -----------------------------------------


def _followers_range(persona: Persona, platform: Platform) -> Range | None:
    """Диапазон подписчиков портрета — по площадке, если он там задан отдельно."""
    for entry in persona.quant_ranges.per_platform:
        if entry.platform is platform and entry.followers is not None:
            return entry.followers
    return persona.quant_ranges.followers


def _exclude_hit_in(parts: Sequence[str | None], excludes: Sequence[str]) -> str | None:
    """Нашлось ли в переданных кусках текста то, что портрет велел исключить."""
    haystack = " ".join(part.lower() for part in parts if part)
    for item in excludes:
        needle = item.strip().lower()
        # Слишком короткие обрывки дают ложные срабатывания на любом тексте.
        if len(needle) < 4:
            continue
        if needle in haystack:
            return item
    return None


def _exclude_hit(profile: Profile, excludes: Sequence[str]) -> str | None:
    """Нашлось ли в нике/имени/био то, что портрет прямо велел исключить."""
    return _exclude_hit_in(
        (profile.ref.handle, profile.display_name, profile.bio),
        excludes,
    )


def _followers_violation(followers: int | None, bounds: Range | None) -> str | None:
    """Выход числа подписчиков за диапазон портрета более чем в `_FOLLOWERS_TOLERANCE` раз."""
    if followers is None or bounds is None:
        return None
    if bounds.max is not None and bounds.max > 0 and followers > bounds.max * _FOLLOWERS_TOLERANCE:
        return (
            f"Подписчиков {followers} — портрет описывает диапазон "
            f"{_range_text(bounds)}, превышение более чем в {_FOLLOWERS_TOLERANCE:g} раз"
        )
    if bounds.min is not None and bounds.min > 0 and followers < bounds.min / _FOLLOWERS_TOLERANCE:
        return (
            f"Подписчиков {followers} — портрет описывает диапазон "
            f"{_range_text(bounds)}, отставание более чем в {_FOLLOWERS_TOLERANCE:g} раз"
        )
    return None


def _dead_engagement_violation(candidate: Candidate) -> str | None:
    """Крупный аккаунт с вовлечённостью ниже порога `engagement_anomaly`.

    Порог — из prompts/02_scoring.md, раздел 4 (см. `_DEAD_ER_PERCENT`). Такой
    кандидат и так получит флаг severity=high и вердикт reject, но уже потратив
    слот и вызов модели; здесь он отсеивается до скоринга и с той же причиной.

    Маленькие аккаунты под эту проверку не попадают намеренно: у них
    вовлечённость скачет от единиц просмотров, а Reels у нано-блогеров вообще
    ломают расчёт от подписчиков (см. тот же раздел 4 промпта).
    """
    metrics = candidate.metrics
    profile = candidate.profile
    if metrics is None or profile is None:
        return None
    if candidate.ref.platform is not Platform.INSTAGRAM:
        return None
    followers = profile.followers
    if followers is None or followers < _DEAD_ER_MIN_FOLLOWERS:
        return None
    if metrics.er is None or metrics.er >= _DEAD_ER_PERCENT:
        return None
    return (
        f"Вовлечённость {metrics.er:.2f}% при {followers} подписчиках — ниже "
        f"{_DEAD_ER_PERCENT:g}% на аудитории больше {_DEAD_ER_MIN_FOLLOWERS}: "
        f"признак engagement_anomaly из prompts/02_scoring.md (раздел 4), "
        f"по которому кандидат всё равно получил бы reject"
    )


def _portrait_violation(candidate: Candidate, persona: Persona) -> str | None:
    """Проверить кандидата по той части портрета, которая проверяется кодом.

    Три проверки, все не требуют модели:

    1. Число подписчиков вне `quant_ranges` более чем в `_FOLLOWERS_TOLERANCE`
       раз. Это ловит подсадных уровня «глобальный бренд среди нано-блогеров».
    2. Мёртвая вовлечённость у крупного аккаунта — `_dead_engagement_violation`.
    3. Совпадение с `search_seeds.exclude` — портрет сам перечислил, кого
       исключать; ищем эти строки в нике, имени и описании профиля.

    Свободные формулировки `stop_factors` («накрученная аудитория»,
    «реклама конкурентов») кодом не проверяются — это работа промпта 02.
    """
    profile = candidate.profile
    if profile is None:
        return None

    violation = _followers_violation(
        profile.followers, _followers_range(persona, candidate.ref.platform)
    )
    if violation is not None:
        return violation

    violation = _dead_engagement_violation(candidate)
    if violation is not None:
        return violation

    seeds = persona.search_seeds
    if seeds is not None and seeds.exclude:
        hit = _exclude_hit(profile, seeds.exclude)
        if hit is not None:
            return f"Профиль попадает под исключение из портрета (search_seeds.exclude): {hit!r}"

    return None


def _target_platforms(persona: Persona, platforms: Sequence[Platform] | None) -> list[Platform]:
    """Площадки поиска: явный список, иначе приоритет из портрета, иначе все три."""
    if platforms:
        ordered = list(dict.fromkeys(platforms))
        if not ordered:
            raise DiscoveryError("Пустой список площадок — искать негде.")
        return ordered

    seeds = persona.search_seeds
    if seeds is not None and seeds.platform_priority:
        ordered = list(dict.fromkeys(entry.platform for entry in seeds.platform_priority))
        if ordered:
            return ordered

    return [Platform.INSTAGRAM, Platform.YOUTUBE, Platform.TELEGRAM]


# --- Пул находок ---------------------------------------------------------------


@dataclass
class _PoolEntry:
    """Один ник в пуле: чем найден, чем подтверждается и что о нём уже известно."""

    handle: str
    platform: Platform
    channel: str
    channels: list[str] = field(default_factory=list)
    evidence: list[str] = field(default_factory=list)
    followers: int | None = None
    bio: str | None = None
    # Кем ник пришёл в хэштеговом канале: автор поста ("author") сильнее, чем
    # упоминание в подписи или отметка на фото — отметить можно кого угодно.
    role: str | None = None
    # Сколько раз находка встретилась вообще (частота попаданий по тегам —
    # сигнал, evidence хранит только первые несколько строк).
    hits: int = 1

    @property
    def key(self) -> tuple[str, str]:
        return self.platform.value, self.handle.lower()

    def ref(self) -> ProfileRef:
        url = _PROFILE_URL[self.platform].format(handle=self.handle)
        return ProfileRef(platform=self.platform, handle=self.handle, url=url)

    def merge(self, other: "_PoolEntry") -> None:
        """Тот же ник из другого канала: копим доказательства, не теряем данные."""
        for channel in other.channels:
            if channel not in self.channels:
                self.channels.append(channel)
        for item in other.evidence:
            if item not in self.evidence and len(self.evidence) < 5:
                self.evidence.append(item)
        if self.followers is None:
            self.followers = other.followers
        if self.bio is None:
            self.bio = other.bio
        if self.role != "author" and other.role == "author":
            self.role = "author"
        self.hits += other.hits


def _entry_from_find(find: RawFind, platform: Platform = Platform.INSTAGRAM) -> _PoolEntry:
    return _PoolEntry(
        handle=find.handle,
        platform=platform,
        channel=find.channel,
        channels=[find.channel],
        evidence=[find.evidence],
        followers=find.followers,
        bio=find.bio,
        role=find.payload.get("role") if isinstance(find.payload, dict) else None,
    )


def _candidate_from_entry(entry: _PoolEntry) -> Candidate:
    """Находка -> кандидат. Источник — реальный канал, никогда не LLM_SEARCH."""
    evidence = "; ".join(entry.evidence) or "канал доказательства не привёл"
    return Candidate(
        ref=entry.ref(),
        source=CandidateSource(entry.channel),
        verified=False,
        profile=None,
        metrics=None,
        score=None,
        reasoning=f"Найден каналом {entry.channel}: {evidence}",
        rejected_reason=None,
    )


def _rank_pool(
    pool: dict[tuple[str, str], _PoolEntry],
    persona: Persona,
    channel_order: Sequence[str],
) -> list[_PoolEntry]:
    """Упорядочить пул кодом (не моделью) и выбросить заведомо негодных.

    Порядок: найденный несколькими каналами идёт первым (совпадение двух
    независимых выдач — сильнейший сигнал из доступных бесплатно), дальше —
    порядок каналов, дальше — ник, чтобы результат был воспроизводим.

    Выбрасываются только те, про кого уже ЕСТЬ данные и они противоречат
    портрету: число подписчиков вне диапазона (с тем же запасом, что и в
    `_portrait_violation`) и попадание в `search_seeds.exclude`. Неизвестное
    число подписчиков (весь `ig_hashtag`) поводом для отсева не является.
    """
    order = {name: index for index, name in enumerate(channel_order)}
    excludes = list(persona.search_seeds.exclude) if persona.search_seeds is not None else []

    kept: list[_PoolEntry] = []
    for entry in pool.values():
        bounds = _followers_range(persona, entry.platform)
        violation = _followers_violation(entry.followers, bounds)
        if violation is not None:
            logger.info("Пул: %s отброшен до проверки — %s", entry.handle, violation)
            continue
        hit = _exclude_hit_in((entry.handle, entry.bio), excludes) if excludes else None
        if hit is not None:
            logger.info("Пул: %s отброшен до проверки — попадает под исключение %r", entry.handle, hit)
            continue
        kept.append(entry)

    # Порядок: несколько каналов -> приоритет канала -> автор поста, а не
    # отметка на чужом фото -> частота попаданий -> ник (для воспроизводимости).
    kept.sort(
        key=lambda item: (
            -len(item.channels),
            order.get(item.channel, 99),
            0 if item.role in (None, "author") else 1,
            -item.hits,
            item.handle,
        )
    )
    return kept


# --- Каналы поиска -------------------------------------------------------------


def _fixture_items(channel: str) -> list[dict]:
    """Записанный ответ актора для сухого прогона. Нет файла — канал пуст."""
    try:
        payload = json.loads(DRY_RUN_CHANNELS_FIXTURE.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        logger.warning("Фикстура каналов сухого прогона не прочиталась (%s)", exc)
        return []
    items = payload.get(channel)
    return [item for item in items if isinstance(item, dict)] if isinstance(items, list) else []


def _cache_search_profiles(items: list[dict], settings: Settings) -> None:
    """Положить профили из выдачи поиска в кэш `instagram`. Главная экономия Ш2.

    search-scraper отдаёт ту же форму, что и profile-scraper, — значит по его
    находкам второе платное обогащение не нужно: `verify_candidates` возьмёт
    профиль из кэша. В режиме фикстур не пишем — там кэш всё равно не читается.
    """
    if settings.use_fixtures:
        return
    for item in items:
        if not isinstance(item, dict):
            continue
        username = item.get("username")
        if not isinstance(username, str) or not username.strip():
            continue
        if item.get("error"):
            continue
        handle = _normalize_handle(username)
        try:
            cache_module.set(_CACHE_NAMESPACE, handle, normalize_item(item), settings)
        except OSError as exc:  # noqa: PERF203 — запись кэша не должна ронять поиск
            logger.warning("Профиль %s не записался в кэш (%s)", handle, exc)


def _collect_ig_search(
    terms: SearchTerms, *, budget: ApifyBudget, settings: Settings
) -> tuple[list[RawFind], ChannelRun]:
    """Поиск по строке: apify/instagram-search-scraper. Отдаёт полные профили."""
    name = CHANNEL_IG_SEARCH

    if settings.use_fixtures:
        finds = parse_search_users(_fixture_items(name), "сухой прогон")
        return finds, ChannelRun(
            name=name,
            status="ok",
            reason="сухой прогон: ответ актора из fixtures/dry_run/discovery_channels.json",
            found=len(finds),
        )

    if not settings.apify_token:
        return [], ChannelRun(name=name, status="skipped", reason="не задан APIFY_TOKEN")

    queries = list(terms.queries)[:_MAX_QUERIES_PER_RUN]
    if not queries:
        return [], ChannelRun(name=name, status="skipped", reason="ключевые слова не дали поисковых фраз")

    finds: list[RawFind] = []
    calls = 0
    received = 0
    exhausted = False
    failure: str | None = None

    for query in queries:
        allowed = budget.reserve(_BUDGET_CHANNEL[name], settings.apify_search_limit)
        if allowed <= 0:
            exhausted = True
            break
        try:
            items = search_users(query, settings.apify_token, limit=allowed)
        except ApifyBatchError as exc:
            failure = str(exc)
            break
        budget.record(_BUDGET_CHANNEL[name], _SEARCH_ACTOR, allowed, len(items))
        calls += 1
        received += len(items)
        _cache_search_profiles(items, settings)
        finds.extend(parse_search_users(items, query))

    if failure is not None:
        status, reason = "degraded", f"актор не ответил: {failure}"
    elif exhausted and not finds:
        status, reason = "exhausted", "бюджет Apify исчерпан — вызов не делался"
    elif exhausted:
        status, reason = "ok", "часть запросов не выполнена: бюджет Apify исчерпан"
    else:
        status, reason = "ok", None

    return finds, ChannelRun(name=name, status=status, reason=reason, found=len(finds), calls=calls, items=received)


def _collect_ig_hashtag(
    terms: SearchTerms, *, budget: ApifyBudget, settings: Settings
) -> tuple[list[RawFind], ChannelRun]:
    """Посты по тегам одним вызовом: apify/instagram-hashtag-scraper."""
    name = CHANNEL_IG_HASHTAG
    tags = list(terms.hashtags)[:_MAX_TAGS_PER_RUN]

    if settings.use_fixtures:
        finds = parse_hashtag_posts(_fixture_items(name), tags or ["сухойпрогон"])
        return finds, ChannelRun(
            name=name,
            status="ok",
            reason="сухой прогон: ответ актора из fixtures/dry_run/discovery_channels.json",
            found=len(finds),
        )

    if not settings.apify_token:
        return [], ChannelRun(name=name, status="skipped", reason="не задан APIFY_TOKEN")
    if not tags:
        return [], ChannelRun(name=name, status="skipped", reason="ключевые слова не дали тегов")

    allowed = budget.reserve(_BUDGET_CHANNEL[name], settings.apify_hashtag_limit)
    if allowed <= 0:
        return [], ChannelRun(name=name, status="exhausted", reason="бюджет Apify исчерпан — вызов не делался")

    try:
        items = hashtag_posts(tags, settings.apify_token, results_limit=allowed)
    except ApifyBatchError as exc:
        return [], ChannelRun(name=name, status="degraded", reason=f"актор не ответил: {exc}")

    budget.record(_BUDGET_CHANNEL[name], _HASHTAG_ACTOR, allowed, len(items))
    finds = parse_hashtag_posts(items, tags)
    return finds, ChannelRun(name=name, status="ok", found=len(finds), calls=1, items=len(items))


def _collect_ig_related(
    seed_profiles: Sequence[str], *, settings: Settings
) -> tuple[list[RawFind], ChannelRun]:
    """Похожие профили из накопленного кэша. Ноль сетевых вызовов и ноль денег.

    Проверено живыми вызовами 2026-07-29: `relatedProfiles` приходит пустым у
    всех проверенных профилей (у `krrazalia` — `[]`, у `natgeo` ключа нет
    вовсе). Канал оставлен в коде и показывается в отчёте честно: это результат
    проверки гипотезы, а не замалчиваемая неудача.
    """
    name = CHANNEL_IG_RELATED
    handles = [str(item) for item in seed_profiles if str(item or "").strip()]
    finds = related_from_cache(handles, settings) if handles else []
    if finds:
        return finds, ChannelRun(name=name, status="ok", found=len(finds))
    return [], ChannelRun(
        name=name,
        status="degraded",
        reason="площадка вернула пустой список (relatedProfiles пуст у всех проверенных профилей)",
    )


def _collect_yt_search(
    terms: SearchTerms, targets: Sequence[Platform], *, settings: Settings
) -> tuple[list[RawFind], ChannelRun]:
    """Поиск каналов YouTube. Стоит квоту Data API (100 единиц за вызов), не деньги."""
    name = CHANNEL_YT_SEARCH
    if Platform.YOUTUBE not in targets:
        return [], ChannelRun(name=name, status="skipped", reason="YouTube не входит в приоритет портрета")
    if settings.use_fixtures:
        return [], ChannelRun(name=name, status="skipped", reason="сухой прогон: YouTube Data API не вызывается")
    if not settings.youtube_api_key:
        return [], ChannelRun(name=name, status="skipped", reason="не задан YOUTUBE_API_KEY")
    queries = list(terms.queries)[:1]
    if not queries:
        return [], ChannelRun(name=name, status="skipped", reason="ключевые слова не дали поисковых фраз")

    from .sources.base import get_collector  # локально: ветка нужна только здесь

    finds: list[RawFind] = []
    try:
        collector = get_collector(Platform.YOUTUBE)
        for ref in collector.search(queries[0], limit=10):
            finds.append(
                RawFind(
                    handle=ref.handle,
                    channel=name,
                    evidence=f'поиск YouTube "{queries[0]}"',
                )
            )
    except Exception as exc:  # noqa: BLE001 — канал разведки не имеет права ронять прогон
        return [], ChannelRun(name=name, status="degraded", reason=f"поиск YouTube не удался: {exc}")

    return finds, ChannelRun(name=name, status="ok", found=len(finds), calls=1)


def _skipped_channel(name: str) -> ChannelRun:
    """Каналы, которые проверены и признаны неприменимыми — с честной причиной."""
    reasons = {
        CHANNEL_IG_CHAINING: (
            "instaloader: похожие профили требуют авторизованную сессию, "
            "площадка отдаёт 403 login_required (issue #2544)"
        ),
        CHANNEL_IG_FOLLOWERS: (
            "выключен по умолчанию (DISCOVERY_FOLLOWERS_LIMIT=0): тысячи запросов "
            "и гарантированный 429"
        ),
        CHANNEL_TG_SEARCH: "у Telegram нет открытого поиска каналов — канала не существует",
    }
    return ChannelRun(name=name, status="skipped", reason=reasons.get(name, "канал не реализован"))


# --- Обогащение шортлиста ------------------------------------------------------


def _prewarm_shortlist(
    entries: Sequence[_PoolEntry], *, budget: ApifyBudget, settings: Settings
) -> int:
    """ОДИН батч profile-scraper на весь шортлист — и всё в кэш `instagram`.

    Главная экономия шага. Раньше `verify_candidates` запускал актор на каждый
    ник отдельно и спал 5-15 с между кандидатами; теперь профили лежат в кэше
    ещё до проверки, и сеть в `verify` не нужна вовсе.

    Прогреваются только те, у кого профиля ещё нет: находки `ig_search`
    отдаются поиском уже полными (см. `_cache_search_profiles`), платить за них
    второй раз незачем. Возвращает число обогащённых ников.
    """
    handles = [
        entry.handle
        for entry in entries
        if entry.platform is Platform.INSTAGRAM and CHANNEL_IG_SEARCH not in entry.channels
    ]
    if not handles:
        return 0
    if settings.use_fixtures:
        logger.info("Сухой прогон: обогащение профилей пропущено, профили читаются из fixtures/")
        return 0
    if not settings.apify_token:
        logger.warning("APIFY_TOKEN не задан — обогащение профилей пропущено")
        return 0

    allowed = budget.reserve("profile", len(handles))
    if allowed <= 0:
        logger.warning("Бюджет Apify исчерпан — обогащение профилей пропущено")
        return 0
    handles = handles[:allowed]

    try:
        items = fetch_profiles_batch(handles, settings.apify_token)
    except ApifyBatchError as exc:
        logger.warning("Батч обогащения профилей не удался (%s) — проверка пойдёт как есть", exc)
        return 0

    budget.record("profile", _PROFILE_ACTOR, len(handles), len(items))

    warmed = 0
    for item in items:
        if not isinstance(item, dict):
            continue
        username = item.get("username")
        if not isinstance(username, str) or not username.strip():
            continue
        handle = _normalize_handle(username)
        try:
            cache_module.set(_CACHE_NAMESPACE, handle, normalize_item(item), settings)
        except OSError as exc:  # noqa: PERF203
            logger.warning("Профиль %s не записался в кэш (%s)", handle, exc)
            continue
        warmed += 1

    logger.info("Обогащено профилей одним батчем: %d из %d запрошенных", warmed, len(handles))
    return warmed


# --- Основной шаг --------------------------------------------------------------


def _as_persona(persona: Persona | dict) -> Persona:
    if isinstance(persona, Persona):
        return persona
    try:
        return Persona.model_validate(persona)
    except ValidationError as exc:
        raise DiscoveryError(f"Портрет не соответствует схеме промпта 01: {exc}") from exc


def _ordered_channels(channels: Sequence[str] | None, settings: Settings) -> list[str]:
    """Список каналов в порядке приоритета, с раскрытием коротких имён из .env."""
    raw = list(channels) if channels else list(settings.discovery_channels)
    ordered: list[str] = []
    for item in raw:
        name = _CHANNEL_ALIASES.get(str(item).strip().lower(), str(item).strip().lower())
        if name and name not in ordered:
            ordered.append(name)
    return ordered


def discover_candidates(
    persona: Persona | dict,
    *,
    limit: int = DEFAULT_LIMIT,
    platforms: Sequence[Platform] | None = None,
    known: Iterable[str | ProfileRef] | None = None,
    use_traps_notes: bool = True,
    max_rounds: int = DEFAULT_MAX_ROUNDS,
    client: GeminiClient | None = None,
    settings: Settings | None = None,
    cache_key: str | None = None,
    seed_profiles: Sequence[str] | None = None,
    budget: ApifyBudget | None = None,
    channels: Sequence[str] | None = None,
) -> DiscoveryResult:
    """Найти `limit` новых блогеров по портрету и подтвердить их существование.

    Ники приходят из выдачи площадок; модель вызывается один раз и только за
    ключевыми словами (`keywords.build_search_terms`).

    * `limit` — сколько подтверждённых кандидатов нужно (по заданию 3-5).
    * `platforms` — где искать; по умолчанию порядок берётся из
      `search_seeds.platform_priority`.
    * `known` — кого не предлагать: эталоны заказчика, уже отработанные ники.
    * `use_traps_notes` — добавить к `known` то, что удалось вычитать из
      `notes/ai_traps.md` (там же выгрузка прошлого прогона инструмента).
    * `max_rounds` — сколько заходов проверки разрешено. Новых платных вызовов
      добор не делает: он берёт следующую порцию уже собранного пула.
    * `seed_profiles` — ники эталонов для бесплатного канала «похожие профили».
    * `budget` — общий на прогон учёт платных вызовов Apify.
    * `channels` — какие каналы включить и в каком порядке (по умолчанию
      `DISCOVERY_CHANNELS` из настроек).

    Ошибки: `DiscoveryError` — портрет не разобрался, параметры бессмысленны
    или искать не по чему.
    """
    if limit < 1:
        raise DiscoveryError(f"limit должен быть положительным, получено {limit}")
    if max_rounds < 1:
        raise DiscoveryError(f"max_rounds должен быть положительным, получено {max_rounds}")

    settings = settings or get_settings()
    persona_obj = _as_persona(persona)
    targets = _target_platforms(persona_obj, platforms)
    budget = budget or ApifyBudget.from_settings(settings)

    notes_entries = load_quarantine_from_notes() if use_traps_notes else []
    exclude_pairs, exclude_handles = _exclusion_keys([*(known or []), *notes_entries])

    # Шаг 1: единственный вызов модели за весь поиск.
    llm_client = client or GeminiClient(settings)
    try:
        terms = build_search_terms(
            persona_obj, client=llm_client, settings=settings, cache_key=cache_key
        )
    except KeywordsError as exc:
        raise DiscoveryError(f"Ключевых слов для поиска взять негде: {exc}") from exc

    logger.info(
        "Поиск кандидатов: нужно %d, площадки %s, слова (%s) — запросов %d, тегов %d, "
        "исключено известных профилей %d",
        limit,
        ", ".join(platform.value for platform in targets),
        terms.source,
        len(terms.queries),
        len(terms.hashtags),
        len(exclude_pairs) + len(exclude_handles),
    )

    # Шаг 2: каналы по приоритету, дедуп и вычитание известных — ДО платных
    # вызовов обогащения и проверки.
    channel_order = _ordered_channels(channels, settings)
    seed_handles = [str(item) for item in (seed_profiles or [])]
    pool: dict[tuple[str, str], _PoolEntry] = {}
    runs: list[ChannelRun] = []
    pool_target = limit * _POOL_MULTIPLIER
    enough = False

    for name in channel_order:
        if enough:
            runs.append(ChannelRun(name=name, status="skipped", reason="набрано достаточно находок"))
            continue

        if name == CHANNEL_IG_SEARCH:
            finds, run = _collect_ig_search(terms, budget=budget, settings=settings)
        elif name == CHANNEL_IG_HASHTAG:
            finds, run = _collect_ig_hashtag(terms, budget=budget, settings=settings)
        elif name == CHANNEL_IG_RELATED:
            finds, run = _collect_ig_related(seed_handles, settings=settings)
        elif name == CHANNEL_YT_SEARCH:
            finds, run = _collect_yt_search(terms, targets, settings=settings)
        else:
            finds, run = [], _skipped_channel(name)

        platform = Platform.YOUTUBE if name == CHANNEL_YT_SEARCH else Platform.INSTAGRAM
        added = 0
        for find in finds:
            entry = _entry_from_find(find, platform)
            if _is_excluded(entry.ref(), exclude_pairs, exclude_handles):
                continue
            existing = pool.get(entry.key)
            if existing is not None:
                existing.merge(entry)
                continue
            pool[entry.key] = entry
            added += 1

        run.found = added
        runs.append(run)
        logger.info(
            "Канал %s: %s, новых ников %d (всего в пуле %d)", name, run.status, added, len(pool)
        )
        if len(pool) >= pool_target:
            enough = True

    if not pool:
        logger.warning(
            "Ни один канал не дал находок — кандидатов нет. Каналы: %s",
            "; ".join(f"{run.name}={run.status}" for run in runs),
        )
        return DiscoveryResult(
            requested=limit,
            rounds=0,
            channels=runs,
            budget=budget.report(),
            terms=terms,
        )

    # Шаг 3: ранжирование кодом, без модели.
    ranked = _rank_pool(pool, persona_obj, channel_order)

    confirmed: list[Candidate] = []
    unverified: list[Candidate] = []
    rejected: list[Candidate] = []
    filtered: list[Candidate] = []
    rounds = 0
    cursor = 0
    # Паузы verify защищают сеть, а сети в этом вызове уже нет: профили лежат в
    # кэше после _prewarm_shortlist. verify.py при этом не правится.
    quiet_settings = _replace(settings, ig_min_delay_sec=0.0, ig_max_delay_sec=0.0)

    while len(confirmed) < limit and rounds < max_rounds and cursor < len(ranked):
        rounds += 1
        chunk = ranked[cursor : cursor + limit * _SHORTLIST_MULTIPLIER]
        cursor += len(chunk)

        # Шаг 4: один батч обогащения на всю порцию.
        _prewarm_shortlist(chunk, budget=budget, settings=settings)

        # Шаг 5-6: проверка существования и детерминированный отсев по портрету.
        for checked in verify_candidates([_candidate_from_entry(e) for e in chunk], settings=quiet_settings):
            handle = f"{checked.ref.platform.value}/{checked.ref.handle}"
            if not checked.verified:
                if checked.rejected_reason:
                    logger.info("Кандидат %s: аккаунта не существует", handle)
                    rejected.append(checked)
                else:
                    logger.warning("Кандидат %s: проверить не удалось — вернётся отдельным списком", handle)
                    unverified.append(checked)
                continue

            violation = _portrait_violation(checked, persona_obj)
            if violation is not None:
                logger.info("Кандидат %s отсеян по портрету: %s", handle, violation)
                filtered.append(checked.model_copy(update={"rejected_reason": violation}))
                continue

            confirmed.append(checked)

        logger.info(
            "Заход %d: подтверждено %d из %d (не существует %d, не проверено %d, отсеяно по портрету %d)",
            rounds,
            len(confirmed),
            limit,
            len(rejected),
            len(unverified),
            len(filtered),
        )

    if len(confirmed) > limit:
        logger.info(
            "Подтверждено %d кандидатов при лимите %d — лишние %d в результат не входят",
            len(confirmed),
            limit,
            len(confirmed) - limit,
        )
        confirmed = confirmed[:limit]

    if len(confirmed) < limit:
        logger.warning(
            "Набрано %d кандидатов из %d за %d заход(ов). Непроверенных %d — их стоит "
            "прогнать повторно, когда площадки перестанут ограничивать доступ.",
            len(confirmed),
            limit,
            rounds,
            len(unverified),
        )

    return DiscoveryResult(
        confirmed=confirmed,
        unverified=unverified,
        rejected=rejected,
        filtered=filtered,
        requested=limit,
        rounds=rounds,
        channels=runs,
        budget=budget.report(),
        terms=terms,
    )
