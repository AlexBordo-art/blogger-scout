"""Тесты файлового кэша: безопасность имён и правило про транзиентные статусы."""

from __future__ import annotations

import pytest

from blogger_scout import cache
from blogger_scout.config import Settings


def _settings(tmp_path) -> Settings:
    return Settings(use_fixtures=False, cache_ttl_days=7)


def test_short_key_is_unchanged() -> None:
    """Короткие ключи не должны меняться — иначе разом протухнет весь кэш."""
    assert cache._safe_key("exists:mrbeast") == "exists_mrbeast"


def test_long_key_is_shortened_and_stays_unique() -> None:
    """Пачка video_id одним ключом не влезает в имя файла (ext4: 255 байт).

    Регрессия: сбор видео по каналу падал с OSError «File name too long».
    """
    long_key = "videos_" + "_".join(f"vid{i:04d}XYZ" for i in range(60))
    first = cache._safe_key(long_key)
    second = cache._safe_key(long_key + "_tail")

    assert len(first) <= cache._MAX_KEY_LEN + 17
    assert len(f"{first}.json".encode()) < 255
    assert first != second, "разные ключи не должны схлопываться в одно имя файла"


def test_long_key_is_stable() -> None:
    long_key = "videos_" + "_".join(f"vid{i:04d}" for i in range(60))
    assert cache._safe_key(long_key) == cache._safe_key(long_key)


def test_long_key_roundtrips_through_cache(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Запись и чтение по длинному ключу должны работать, а не падать OSError."""
    monkeypatch.setattr(cache, "CACHE_DIR", tmp_path)
    settings = _settings(tmp_path)
    long_key = "videos_" + "_".join(f"vid{i:04d}ABCDE" for i in range(60))

    cache.set("youtube", long_key, {"status_code": 200, "items": [1, 2, 3]}, settings)

    assert cache.get("youtube", long_key, settings) == {"status_code": 200, "items": [1, 2, 3]}


@pytest.mark.parametrize("status_code", [401, 408, 429, 500, 502, 503, 504])
def test_transient_statuses(status_code: int) -> None:
    assert cache.is_transient(status_code) is True


@pytest.mark.parametrize("status_code", [200, 301, 400, 403, 404, None])
def test_non_transient_statuses(status_code: int | None) -> None:
    assert cache.is_transient(status_code) is False
