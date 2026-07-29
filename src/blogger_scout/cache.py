"""Файловый JSON-кэш с TTL и поддержкой режима фикстур для офлайн-тестов."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .config import Settings, get_settings

# Корень проекта — на три уровня выше этого файла (src/blogger_scout/cache.py).
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
CACHE_DIR = _PROJECT_ROOT / "cache"
FIXTURES_DIR = _PROJECT_ROOT / "fixtures"

_SAFE_KEY_RE = re.compile(r"[^A-Za-z0-9_.-]+")

# Предел длины имени файла кэша до расширения. ext4 разрешает 255 байт на имя;
# берём с запасом, чтобы хватило места под хэш и «.json».
_MAX_KEY_LEN = 120

# Транзиентные ответы площадки: это не факт об аккаунте, а состояние канала
# связи в момент запроса — троттлинг (429), стена авторизации у анонимного
# эндпоинта (401), таймаут шлюза и сбои на стороне площадки (5xx).
# Кэшировать их нельзя: TTL измеряется днями (CACHE_TTL_DAYS), поэтому один
# затроттленный прогон «залипал» бы отказом на неделю вперёд и ронял все
# следующие. Коллекторы по этой же причине уже не кэшируют сетевые ошибки —
# правило просто распространено на транзиентные HTTP-статусы.
TRANSIENT_STATUS_CODES = frozenset({401, 408, 429, 500, 502, 503, 504})


def is_transient(status_code: int | None) -> bool:
    """Является ли HTTP-статус временным отказом, который нельзя запоминать."""
    return status_code in TRANSIENT_STATUS_CODES


class FixtureNotFoundError(RuntimeError):
    """Фикстура для запрошенного namespace/key не найдена."""


def _safe_key(key: str) -> str:
    """Санитизировать ключ так, чтобы его можно было безопасно использовать как имя файла."""
    safe = _SAFE_KEY_RE.sub("_", key.strip())
    if not safe:
        return "_"
    if len(safe) > _MAX_KEY_LEN:
        # Составные ключи (например, пачка video_id одним запросом) не влезают
        # в имя файла: ext4 ограничивает его 255 байтами, и запись падала с
        # OSError «File name too long», роняя весь сбор данных по каналу.
        # Обрезаем до предела и дописываем хэш полного ключа: имя остаётся
        # коротким, читаемым и по-прежнему уникальным. Короткие ключи при этом
        # не меняются, поэтому уже накопленный кэш остаётся валидным.
        digest = hashlib.sha256(safe.encode("utf-8")).hexdigest()[:16]
        safe = f"{safe[:_MAX_KEY_LEN]}_{digest}"
    return safe


def _cache_path(namespace: str, key: str, base: Path) -> Path:
    return base / namespace / f"{_safe_key(key)}.json"


def get(namespace: str, key: str, settings: Settings | None = None) -> dict | None:
    """Прочитать значение из кэша (или фикстуры, если включён режим фикстур).

    Возвращает None, если записи нет или она устарела по TTL — это сигнал
    вызывающему коду, что нужно сходить в источник и вызвать set().

    В режиме use_fixtures сеть недоступна в принципе, поэтому отсутствие
    фикстуры — это ошибка (FixtureNotFoundError), а не None: молчаливого
    фолбэка на сеть в этом режиме быть не должно. TTL к фикстурам не применяется.
    """
    settings = settings or get_settings()

    if settings.use_fixtures:
        path = _cache_path(namespace, key, base=FIXTURES_DIR)
        if not path.exists():
            raise FixtureNotFoundError(
                f"Фикстура не найдена: {path}. "
                "В режиме use_fixtures сеть недоступна — добавьте файл фикстуры вручную."
            )
        return json.loads(path.read_text(encoding="utf-8"))

    path = _cache_path(namespace, key, base=CACHE_DIR)
    if not path.exists():
        return None

    payload = json.loads(path.read_text(encoding="utf-8"))
    cached_at_raw = payload.get("_cached_at")
    if cached_at_raw is None:
        return None

    cached_at = datetime.fromisoformat(cached_at_raw)
    ttl = timedelta(days=settings.cache_ttl_days)
    if datetime.now(timezone.utc) - cached_at > ttl:
        return None

    return payload.get("value")


def set(namespace: str, key: str, value: dict, settings: Settings | None = None) -> None:
    """Сохранить значение в файловый кэш (в режиме фикстур не используется)."""
    settings = settings or get_settings()
    path = _cache_path(namespace, key, base=CACHE_DIR)
    path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "_cached_at": datetime.now(timezone.utc).isoformat(),
        "value": value,
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
