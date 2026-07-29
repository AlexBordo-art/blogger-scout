"""Верификация кандидатов: подтверждение существования и получение полного профиля.

Поиск кандидатов ведёт LLM, и она периодически выдумывает несуществующие ники
(по наблюдениям — 10-15% выдачи). Этот модуль — детерминированный контур
проверки БЕЗ участия модели: берёт кандидата, спрашивает Collector нужной
площадки (см. sources/base.py), существует ли аккаунт на самом деле, и если
да — дотягивает полный профиль (Collector.fetch) и считает метрики
вовлечённости (metrics.compute_metrics).

Площадка и handle уже нормализованы на уровне ProfileRef (models.py,
field_validator на handle) в момент создания кандидата — свой разбор ссылок
здесь не нужен, просто используем candidate.ref.platform/candidate.ref.handle.

Три исхода проверки, а не два (кодируются полями Candidate.verified и
Candidate.rejected_reason — оба уже есть в модели, новых полей не заводим):

- ПОДТВЕРЖДЁН: verified=True, profile и metrics заполнены. Сюда же попадает
  Instagram PLATFORM_ERROR (HTTP 400 про удалённый ассет Meta, см. models.py)
  и Telegram "found=True, но BLOCKED" (приватный канал/без веб-превью) —
  коллектор считает аккаунт существующим, просто часть данных недоступна.
  Это НЕ повод считать ник выдуманным.
- НЕ СУЩЕСТВУЕТ: verified=False, rejected_reason задан текстом — коллектор
  детерминированно подтвердил отсутствие аккаунта (FetchStatus.NOT_FOUND).
  Кандидата можно отбрасывать окончательно.
- ПРОВЕРИТЬ НЕ УДАЛОСЬ: verified=False, rejected_reason=None — временная
  проблема (сеть, rate limit, квота YouTube, непредвиденная ошибка коллектора).
  Это НЕ доказательство отсутствия аккаунта: кандидата нужно оставить в
  выборке и попробовать провести проверку позже, а не отбрасывать. Отличать
  этот исход от "не существует" удобно именно по rejected_reason is None.

Кэш и режим фикстур (Settings.use_fixtures) уважаются автоматически — этим
занимаются сами коллекторы (см. cache.py), verify.py их только вызывает.
"""

from __future__ import annotations

import logging
import random
import time

from .config import Settings, get_settings
from .metrics import compute_metrics
from .models import Candidate, FetchStatus
from .sources.base import Collector, get_collector
from .sources.youtube import YouTubeApiError, YouTubeApiKeyMissingError

logger = logging.getLogger(__name__)


def verify_candidate(candidate: Candidate) -> Candidate:
    """Проверить кандидата детерминированно (без LLM) и дообогатить полным профилем.

    Возвращает НОВЫЙ объект Candidate (исходный не мутируется) — см. docstring
    модуля про три возможных исхода. Любая ошибка коллектора (сеть, квота,
    неожиданное исключение) гасится здесь же и переводится в исход «проверить
    не удалось»: один сбойный кандидат не должен ронять пакетную проверку
    (см. verify_candidates).
    """
    ref = candidate.ref
    collector: Collector = get_collector(ref.platform)

    try:
        found, status = collector.exists(ref.handle)
    except Exception:  # noqa: BLE001 — сбой коллектора не должен ронять проверку кандидата
        logger.warning(
            "verify_candidate(%s/%s): ошибка exists(), кандидат не проверен",
            ref.platform.value,
            ref.handle,
            exc_info=True,
        )
        return candidate.model_copy(update={"verified": False})

    if status is FetchStatus.NOT_FOUND:
        logger.info("verify_candidate(%s/%s): аккаунт не существует", ref.platform.value, ref.handle)
        return candidate.model_copy(
            update={
                "verified": False,
                "profile": None,
                "metrics": None,
                "rejected_reason": (
                    f"Аккаунт не найден на {ref.platform.value}: exists() -> NOT_FOUND"
                ),
            }
        )

    if not found:
        # BLOCKED (Instagram)/RATE_LIMITED/ERROR — временный сбой проверки,
        # не доказательство отсутствия аккаунта.
        logger.warning(
            "verify_candidate(%s/%s): проверить не удалось (%s)",
            ref.platform.value,
            ref.handle,
            status.value,
        )
        return candidate.model_copy(update={"verified": False})

    # found=True: OK, PLATFORM_ERROR (Instagram) или BLOCKED-с-найденным-каналом
    # (Telegram: приватный канал/без веб-превью) — аккаунт существует,
    # дотягиваем полный профиль.
    try:
        profile = collector.fetch(ref.handle)
    except (YouTubeApiKeyMissingError, YouTubeApiError) as exc:
        # YouTube fetch() кидает исключения вместо FetchStatus (отсутствие ключа,
        # ошибка API, исчерпанная квота) — это тоже "проверить не удалось".
        logger.warning(
            "verify_candidate(%s/%s): аккаунт подтверждён (%s), но fetch() не удался: %s",
            ref.platform.value,
            ref.handle,
            status.value,
            exc,
        )
        return candidate.model_copy(update={"verified": False})
    except Exception:  # noqa: BLE001 — сбой коллектора не должен ронять проверку кандидата
        logger.warning(
            "verify_candidate(%s/%s): непредвиденная ошибка fetch(), кандидат не проверен",
            ref.platform.value,
            ref.handle,
            exc_info=True,
        )
        return candidate.model_copy(update={"verified": False})

    metrics = compute_metrics(profile)
    return candidate.model_copy(
        update={"verified": True, "profile": profile, "metrics": metrics, "rejected_reason": None}
    )


def verify_candidates(candidates: list[Candidate], settings: Settings | None = None) -> list[Candidate]:
    """Пакетно проверить список кандидатов с паузой между запросами.

    Пауза (случайная, settings.ig_min_delay_sec..settings.ig_max_delay_sec)
    выдерживается перед КАЖДЫМ кандидатом, кроме первого — тот же принцип, что
    и в InstagramCollector._throttle. Отдельных настроек задержки под
    verify-контур не заводим: в .env есть только IG_MIN_DELAY_SEC/IG_MAX_DELAY_SEC,
    их и переиспользуем для всех площадок (Instagram и так троттлится изнутри
    своего коллектора — эта пауза защищает последовательность запросов к
    YouTube/Telegram и вообще весь прогон verify в целом).
    """
    settings = settings or get_settings()
    results: list[Candidate] = []
    for index, candidate in enumerate(candidates):
        if index > 0:
            delay = random.uniform(settings.ig_min_delay_sec, settings.ig_max_delay_sec)
            if delay > 0:
                time.sleep(delay)
        results.append(verify_candidate(candidate))
    return results
