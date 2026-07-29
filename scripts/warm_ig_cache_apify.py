"""Батч-прогрев файлового кэша Instagram через Apify (apify/instagram-profile-scraper).

Зачем: прямые запросы к web_profile_info с сервера отдают HTTP 429 ещё до
проверки авторизации — WAF Meta режет по репутации подсети дата-центра
независимо от заголовков и пауз (см. IG_MIN_DELAY_SEC/IG_MAX_DELAY_SEC в
scripts/warm_ig_cache.py — там борьба с обычным троттлингом, здесь про другую
стену). Apify ходит на Instagram через свои резидентные прокси одним батч-
вызовом на все ники сразу, и результат раскладывается в тот же файловый кэш
(cache/instagram/), который читает обычный InstagramCollector. После прогрева
обычный прогон работает вообще без сети по Instagram — ни один код в
instagram.py не меняется.

Нормализация ответа Apify в формат кэша — в
src/blogger_scout/sources/apify_instagram.py, там же докстринг про то, как
проверенным пробным вызовом выяснен формат ответа (в документации Apify он
не описан).

Использование:

    # Пробный вызов на 2-3 никах — посмотреть сырой ответ Apify глазами,
    # ничего не пишет в кэш:
    uv run python scripts/warm_ig_cache_apify.py --probe nasa,natgeo,thisaccountdoesnotexist_zzq1

    # Прогрев кэша по эталонам из таблицы (то же множество, что и
    # warm_ig_cache.py, тот же seed.json + карантин):
    uv run python scripts/warm_ig_cache_apify.py --seed cache/run-live/seed.json

    # Прогрев произвольного списка ников (например, кандидатов из discovery):
    uv run python scripts/warm_ig_cache_apify.py --handles nick1,nick2,nick3
    uv run python scripts/warm_ig_cache_apify.py --handles-file cache/run-live/candidates.txt

Источники ников можно комбинировать — итоговый список это объединение всех
указанных флагов, без дублей.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from blogger_scout import cache  # noqa: E402
from blogger_scout.config import get_settings  # noqa: E402
from blogger_scout.models import FetchStatus, Platform, ProfileRef  # noqa: E402
from blogger_scout.persona import _apply_quarantine, load_quarantine_from_notes  # noqa: E402
from blogger_scout.sources.apify_instagram import (  # noqa: E402
    ApifyBatchError,
    build_cache_entries,
    fetch_profiles_batch,
)
from blogger_scout.sources.instagram import InstagramCollector, _normalize_handle  # noqa: E402

_CACHE_NAMESPACE = "instagram"


def log(message: str) -> None:
    print(message, flush=True)


def load_seed_handles(seed_path: Path) -> list[str]:
    """Те же ники, что реально уйдут в портрет — карантин применяется до сети (см. warm_ig_cache.py)."""
    payload = json.loads(seed_path.read_text(encoding="utf-8"))
    refs = [
        ProfileRef(platform=Platform.INSTAGRAM, handle=_normalize_handle(ref["handle"]), url=ref["url"])
        for ref in payload["refs"]
        if ref.get("platform") == "instagram"
    ]
    kept, dropped, _ = _apply_quarantine(refs, [], load_quarantine_from_notes())
    if dropped:
        log(f"в карантине по notes/ai_traps.md: {len(dropped)} — их не греем")
    return [ref.handle for ref in kept]


def gather_handles(args: argparse.Namespace) -> list[str]:
    handles: list[str] = []

    if args.seed:
        seed_path = Path(args.seed)
        if seed_path.exists():
            handles.extend(load_seed_handles(seed_path))
        else:
            log(f"--seed {seed_path} не найден, пропускаю этот источник")

    if args.handles:
        handles.extend(h.strip() for h in args.handles.split(",") if h.strip())

    if args.handles_file:
        path = Path(args.handles_file)
        handles.extend(
            line.strip()
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        )

    normalized = [_normalize_handle(h) for h in handles]
    # Порядок не важен для батч-вызова, но детерминированный вывод удобнее читать.
    return sorted(dict.fromkeys(normalized))


def run_probe(handles: list[str], token: str) -> int:
    """Пробный вызов: сырой ответ Apify на экран, кэш не трогаем."""
    log(f"Пробный вызов Apify на {len(handles)} никах: {', '.join(handles)}")
    try:
        items = fetch_profiles_batch(handles, token)
    except ApifyBatchError as exc:
        log(f"ОШИБКА: {exc}")
        return 1

    log(f"Получено объектов: {len(items)}")
    log(json.dumps(items, ensure_ascii=False, indent=2))
    return 0


def run_warm(handles: list[str], token: str) -> int:
    if not handles:
        log("Список ников пуст — нечего греть (проверьте --seed/--handles/--handles-file)")
        return 1

    log(f"Батч-вызов Apify на {len(handles)} никах")
    try:
        items = fetch_profiles_batch(handles, token)
    except ApifyBatchError as exc:
        # Весь батч не удался — в кэш НИЧЕГО не пишем, чтобы не затереть
        # уже накопленные валидные записи бракованными "не удалось проверить".
        log(f"ОШИБКА: батч-вызов Apify не удался, кэш не тронут: {exc}")
        return 1

    log(f"Apify вернул {len(items)} объектов на {len(handles)} запрошенных ников")

    entries = build_cache_entries(handles, items)

    settings = get_settings()
    ok_handles: list[str] = []
    not_found_handles: list[str] = []
    unknown_handles: list[str] = []

    for handle in handles:
        raw = entries[handle]
        status = InstagramCollector._classify(raw)  # noqa: SLF001 — переиспользуем ту же классификацию
        cache.set(_CACHE_NAMESPACE, handle, raw, settings)
        if status is FetchStatus.OK:
            ok_handles.append(handle)
        elif status is FetchStatus.NOT_FOUND:
            not_found_handles.append(handle)
        else:
            unknown_handles.append(handle)

    log(f"ИТОГ: подтверждено {len(ok_handles)}, профиль не открылся (not_found) {len(not_found_handles)}, "
        f"не удалось проверить {len(unknown_handles)}")
    if ok_handles:
        log(f"  подтверждены: {', '.join(ok_handles)}")
    if not_found_handles:
        log(
            "  профиль не открылся по нику (переименован/удалён/заблокирован — Apify не различает): "
            f"{', '.join(not_found_handles)}"
        )
    if unknown_handles:
        log(f"  не удалось проверить (обычный прогон возьмёт их из кэша как BLOCKED, "
            f"а не полезет в instagram.com): {', '.join(unknown_handles)}")

    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", default=None, help="Путь к seed.json (формат как у warm_ig_cache.py)")
    parser.add_argument("--handles", default=None, help="Ники через запятую")
    parser.add_argument("--handles-file", default=None, help="Файл с никами, по одному на строку")
    parser.add_argument(
        "--probe",
        default=None,
        metavar="HANDLES",
        help=(
            "Пробный вызов на 2-3 никах через запятую (не пишет в кэш, только "
            "печатает сырой ответ Apify — полезно один раз перед боевым прогревом)"
        ),
    )
    args = parser.parse_args()

    settings = get_settings()
    if not settings.apify_token:
        log(
            "ОШИБКА: APIFY_TOKEN не задан (ни в окружении, ни в .env). "
            "Добавьте APIFY_TOKEN=... в .env проекта и запустите снова."
        )
        return 1

    if args.probe:
        probe_handles = [_normalize_handle(h) for h in args.probe.split(",") if h.strip()]
        return run_probe(probe_handles, settings.apify_token)

    handles = gather_handles(args)
    return run_warm(handles, settings.apify_token)


if __name__ == "__main__":
    raise SystemExit(main())
