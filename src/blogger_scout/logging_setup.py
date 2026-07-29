"""Настройка логирования через rich.logging.RichHandler."""

from __future__ import annotations

import logging
import os

_CONFIGURED = False


def setup_logging(level: str | None = None) -> None:
    """Настроить корневой логгер с выводом через rich.

    Уровень берётся из аргумента, иначе из переменной окружения LOG_LEVEL,
    иначе используется INFO. Повторные вызовы безопасны (настройка
    выполняется один раз за процесс).
    """
    global _CONFIGURED
    if _CONFIGURED:
        return

    from rich.logging import RichHandler

    resolved_level = (level or os.environ.get("LOG_LEVEL") or "INFO").upper()

    logging.basicConfig(
        level=resolved_level,
        format="%(message)s",
        datefmt="[%X]",
        handlers=[RichHandler(rich_tracebacks=True, show_path=False)],
    )
    _CONFIGURED = True
