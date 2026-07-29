"""Общий интерфейс коллекторов данных по платформам + фабрика."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from ..models import FetchStatus, Platform, Profile, ProfileRef


class NotSupportedError(NotImplementedError):
    """Операция не поддерживается конкретной платформой (например, similar() для Telegram)."""


@runtime_checkable
class Collector(Protocol):
    """Интерфейс коллектора данных для одной платформы."""

    platform: Platform

    def exists(self, handle: str) -> tuple[bool, FetchStatus]:
        """Детерминированно проверить существование аккаунта, БЕЗ обращения к LLM."""
        ...

    def fetch(self, handle: str) -> Profile:
        """Получить полный профиль вместе с постами."""
        ...

    def search(self, query: str, limit: int = 10) -> list[ProfileRef]:
        """Найти кандидатов по текстовому запросу."""
        ...

    def similar(self, ref: ProfileRef, limit: int = 10) -> list[ProfileRef]:
        """Найти похожие аккаунты. Может кидать NotSupportedError, если платформа это не умеет."""
        ...


def get_collector(platform: Platform) -> Collector:
    """Фабрика: вернуть коллектор для указанной платформы."""
    if platform is Platform.INSTAGRAM:
        from .instagram import InstagramCollector

        return InstagramCollector()
    if platform is Platform.YOUTUBE:
        from .youtube import YouTubeCollector

        return YouTubeCollector()
    if platform is Platform.TELEGRAM:
        from .telegram import TelegramCollector

        return TelegramCollector()

    raise NotSupportedError(f"Нет коллектора для платформы: {platform}")
