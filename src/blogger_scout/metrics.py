"""Расчёт метрик вовлечённости по профилю (ER, средние лайки/просмотры и т.д.).

Формула вовлечённости зависит от площадки и НЕ унифицируется:

- Instagram: ER = (avg_likes + avg_comments) / followers * 100.
  Просмотры видео в Instagram приходят нулями/`None` (ограничение сбора) —
  `avg_views` для Instagram всегда `None`, по нему ничего не считаем.
- YouTube: ER = (avg_likes + avg_comments) / avg_views * 100 — вовлечённость
  к просмотрам, а не к подписчикам (на Shorts они расходятся на порядки).
  Если просмотров нет — считаем к подписчикам (fallback) и это отражено
  в `basis`, который функция логирует (см. примечание о `Metrics` ниже).
- Telegram: лайков и комментариев нет вообще. ER = avg_views / followers * 100
  — это охват (reach), а не вовлечённость, и назван так в логе.

`Metrics` (models.py) сейчас не хранит, какая формула применялась — это поле
не добавляется сюда, т.к. models.py правят другие агенты. Формула логируется
через `logging` при каждом вызове; предложение по доработке модели — в отчёте.
"""

from __future__ import annotations

import logging
from datetime import datetime

from .models import Metrics, Platform, Post, Profile

logger = logging.getLogger(__name__)


def _mean(values: list[float | int | None]) -> float | None:
    """Среднее по непустым значениям; `None`, если данных нет вовсе."""
    present = [v for v in values if v is not None]
    if not present:
        return None
    return sum(present) / len(present)


def _shorts_ratio(posts: list[Post]) -> float | None:
    """Доля постов с `is_short=True` среди постов, где признак вообще известен."""
    flags = [p.is_short for p in posts if p.is_short is not None]
    if not flags:
        return None
    return sum(1 for f in flags if f) / len(flags)


def _posts_per_week(posts: list[Post]) -> float | None:
    """Частота постинга по разбросу дат постов В ВЫБОРКЕ (не по posts_count профиля).

    Неопределима при одном посте (не из чего вывести разброс) и при постах
    с одинаковой датой (нулевой разброс) — в обоих случаях `None`.
    """
    dates: list[datetime] = [p.published_at for p in posts if p.published_at is not None]
    if len(dates) < 2:
        return None
    span_days = (max(dates) - min(dates)).total_seconds() / 86400
    if span_days <= 0:
        return None
    return len(dates) / (span_days / 7)


def _engagement_numerator(avg_likes: float | None, avg_comments: float | None) -> float | None:
    """Сумма лайков и комментариев для ER; `None`, если нет вообще никаких данных."""
    if avg_likes is None and avg_comments is None:
        return None
    return (avg_likes or 0.0) + (avg_comments or 0.0)


def _safe_ratio(numerator: float | None, denominator: float | None) -> float | None:
    """`numerator / denominator * 100`, без деления на ноль/None."""
    if numerator is None or denominator is None or denominator <= 0:
        return None
    return numerator / denominator * 100


def compute_metrics(profile: Profile) -> Metrics:
    """Посчитать метрики вовлечённости по постам профиля.

    Чистая функция: без сети и без LLM, работает только с уже собранными
    данными профиля (`profile.posts`, `profile.followers`).
    """
    posts = profile.posts or []
    sample_size = len(posts)

    avg_likes = _mean([p.likes for p in posts])
    avg_comments = _mean([p.comments for p in posts])
    avg_duration_sec = _mean([p.duration_sec for p in posts])
    shorts_ratio = _shorts_ratio(posts)
    posts_per_week = _posts_per_week(posts)

    platform = profile.ref.platform
    followers = profile.followers
    numerator = _engagement_numerator(avg_likes, avg_comments)

    if platform == Platform.INSTAGRAM:
        # Просмотры Instagram — нули/None по построению сборщика, не признак.
        avg_views = None
        er = _safe_ratio(numerator, followers)
        basis = "instagram: (likes+comments)/followers"
    elif platform == Platform.YOUTUBE:
        avg_views = _mean([p.views for p in posts])
        if avg_views:
            er = _safe_ratio(numerator, avg_views)
            basis = "youtube: (likes+comments)/views"
        else:
            er = _safe_ratio(numerator, followers)
            basis = "youtube: (likes+comments)/followers [fallback — просмотров нет]"
    elif platform == Platform.TELEGRAM:
        avg_views = _mean([p.views for p in posts])
        er = _safe_ratio(avg_views, followers)
        basis = "telegram: views/followers (охват, не вовлечённость)"
    else:  # pragma: no cover - защита на случай появления новой площадки
        avg_views = _mean([p.views for p in posts])
        er = None
        basis = f"неизвестная площадка {platform!r} — ER не считается"

    logger.info(
        "compute_metrics(%s/%s): формула ER = %s, sample_size=%d",
        platform.value,
        profile.ref.handle,
        basis,
        sample_size,
    )

    return Metrics(
        er=er,
        avg_likes=avg_likes,
        avg_comments=avg_comments,
        avg_views=avg_views,
        posts_per_week=posts_per_week,
        shorts_ratio=shorts_ratio,
        avg_duration_sec=avg_duration_sec,
        sample_size=sample_size,
    )
