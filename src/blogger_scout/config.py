"""Конфигурация приложения: читается из переменных окружения и .env.

Пакет pydantic-settings не входит в зависимости проекта, поэтому настройки
реализованы через dataclass + python-dotenv — этого достаточно для набора
плоских скалярных параметров ниже.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache

from dotenv import load_dotenv

DEFAULT_GEMINI_MODEL = "gemini-3-flash-preview"

#: Каналы поиска кандидатов по умолчанию (порядок значим — в нём они и идут).
#: Заведомо неработающие каналы (chaining за WAF, у Telegram нет поиска) из
#: списка не выброшены намеренно: их статус `skipped` с причиной — это результат
#: проверки гипотезы, который показывается в отчёте, а не умалчивается.
DEFAULT_DISCOVERY_CHANNELS = ("related", "search", "hashtag", "yt", "chaining", "tg")


def _env_str(name: str, default: str | None = None) -> str | None:
    value = os.environ.get(name)
    if value is None or value == "":
        return default
    return value


def _env_bool(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None or value == "":
        return default
    return value.strip().lower() in {"1", "true", "yes", "on", "да"}


def _env_int(name: str, default: int) -> int:
    value = os.environ.get(name)
    if value is None or value == "":
        return default
    return int(value)


def _env_float(name: str, default: float) -> float:
    value = os.environ.get(name)
    if value is None or value == "":
        return default
    return float(value)


def _env_csv(name: str, default: tuple[str, ...]) -> tuple[str, ...]:
    """Список через запятую: "a, b" -> ("a", "b"). Пустые элементы отбрасываются."""
    value = os.environ.get(name)
    if value is None or value == "":
        return default
    items = tuple(part.strip() for part in value.split(",") if part.strip())
    return items or default


@dataclass(frozen=True)
class Settings:
    """Настройки приложения.

    Значения по умолчанию берутся из переменных окружения (см. .env.example).
    """

    gemini_api_key: str | None = field(default=None)
    youtube_api_key: str | None = field(default=None)
    gemini_model: str = DEFAULT_GEMINI_MODEL
    seed_table_url: str | None = field(default=None)
    use_fixtures: bool = False
    cache_ttl_days: int = 7
    ig_min_delay_sec: float = 5.0
    ig_max_delay_sec: float = 15.0
    ig_session_path: str | None = field(default=None)
    ig_proxy_url: str | None = field(default=None)
    apify_token: str | None = field(default=None)
    request_timeout: int = 30
    # Потолки платных вызовов Apify на один прогон (см. budget.ApifyBudget).
    apify_max_calls: int = 10
    apify_max_items: int = 250
    # Сколько результатов канал просит у актора за один вызов.
    apify_search_limit: int = 20
    apify_hashtag_limit: int = 40
    # Какие каналы поиска включены и в каком порядке.
    discovery_channels: tuple[str, ...] = DEFAULT_DISCOVERY_CHANNELS
    # Нижняя граница подписчиков для кандидата; 0 — не отсекать.
    discovery_followers_limit: int = 0

    @classmethod
    def from_env(cls) -> "Settings":
        """Собрать настройки из переменных окружения."""
        return cls(
            gemini_api_key=_env_str("GEMINI_API_KEY"),
            youtube_api_key=_env_str("YOUTUBE_API_KEY"),
            gemini_model=_env_str("GEMINI_MODEL", DEFAULT_GEMINI_MODEL) or DEFAULT_GEMINI_MODEL,
            seed_table_url=_env_str("SEED_TABLE_URL"),
            use_fixtures=_env_bool("USE_FIXTURES", False),
            cache_ttl_days=_env_int("CACHE_TTL_DAYS", 7),
            ig_min_delay_sec=_env_float("IG_MIN_DELAY_SEC", 5.0),
            ig_max_delay_sec=_env_float("IG_MAX_DELAY_SEC", 15.0),
            ig_session_path=_env_str("IG_SESSION_PATH"),
            ig_proxy_url=_env_str("IG_PROXY_URL"),
            apify_token=_env_str("APIFY_TOKEN"),
            request_timeout=_env_int("REQUEST_TIMEOUT", 30),
            apify_max_calls=_env_int("APIFY_MAX_CALLS", 10),
            apify_max_items=_env_int("APIFY_MAX_ITEMS", 250),
            apify_search_limit=_env_int("APIFY_SEARCH_LIMIT", 20),
            apify_hashtag_limit=_env_int("APIFY_HASHTAG_LIMIT", 40),
            discovery_channels=_env_csv("DISCOVERY_CHANNELS", DEFAULT_DISCOVERY_CHANNELS),
            discovery_followers_limit=_env_int("DISCOVERY_FOLLOWERS_LIMIT", 0),
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Вернуть закэшированный объект настроек (читает .env один раз)."""
    load_dotenv()
    return Settings.from_env()
