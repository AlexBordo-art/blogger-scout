"""Медленный прогрев кэша Instagram по эталонам из таблицы.

Зачем: Meta троттлит профильные эндпоинты по IP. Быстрый прогон (23 запроса за
4 минуты) получает сплошные 429 и валит шаг портрета. Этот скрипт ходит по тем же
эталонам поштучно, с адаптивной паузой: после успеха — короткая, после 429 —
растущая (5 -> 10 -> 15 -> 20 минут). Успешные ответы ложатся в тот же файловый
кэш (cache/instagram/), который читает обычный прогон, поэтому после прогрева
шаг портрета проходит мгновенно и без единого сетевого запроса.

Ничего не подделывает: пишет в кэш только то, что реально отдала площадка.
Транзиентные ответы в кэш не попадают (см. cache.is_transient).

Запуск: .venv/bin/python scripts/warm_ig_cache.py --target 8
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from blogger_scout.config import get_settings  # noqa: E402
from blogger_scout.models import Platform, ProfileRef  # noqa: E402
from blogger_scout.persona import _apply_quarantine, load_quarantine_from_notes  # noqa: E402
from blogger_scout.sources.instagram import InstagramCollector, _normalize_handle  # noqa: E402

BACKOFF_STEPS_SEC = [300, 600, 900, 1200]
SUCCESS_PAUSE_RANGE = (75, 130)


def log(message: str) -> None:
    stamp = datetime.now(timezone.utc).strftime("%H:%M:%S")
    print(f"[{stamp}] {message}", flush=True)


def load_handles(seed_path: Path) -> list[str]:
    """Те же ники, что реально уйдут в портрет: карантин применяется до сети.

    Иначе прогрев тратил бы дефицитный лимит запросов на эталоны, которые
    build_persona всё равно отбросит по notes/ai_traps.md.
    """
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


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", default="cache/run-live/seed.json")
    parser.add_argument("--target", type=int, default=8, help="Сколько успешных профилей достаточно.")
    parser.add_argument("--deadline-min", type=int, default=180, help="Максимальная длительность прогрева.")
    args = parser.parse_args()

    settings = get_settings()
    collector = InstagramCollector(settings)
    handles = load_handles(Path(args.seed))
    log(f"эталонов instagram: {len(handles)}, цель: {args.target} подтверждённых")

    deadline = time.monotonic() + args.deadline_min * 60
    queue = list(handles)
    ok: list[str] = []
    not_found: list[str] = []
    throttled = 0
    attempts = 0
    backoff_index = 0

    while queue and len(ok) < args.target and time.monotonic() < deadline:
        handle = queue.pop(0)
        attempts += 1
        raw = collector._fetch_raw(handle)  # noqa: SLF001 — намеренно тот же путь, что и в прогоне
        status = raw.get("status_code")

        if status == 200:
            user = ((raw.get("json") or {}).get("data") or {}).get("user")
            if user:
                ok.append(handle)
                followers = (user.get("edge_followed_by") or {}).get("count")
                log(f"OK  @{handle} followers={followers} | всего OK={len(ok)}")
            else:
                log(f"200 но пустой user @{handle}")
            backoff_index = 0
            time.sleep(random.uniform(*SUCCESS_PAUSE_RANGE))
            continue

        if status == 404:
            not_found.append(handle)
            log(f"404 @{handle} — аккаунта нет")
            backoff_index = 0
            time.sleep(random.uniform(*SUCCESS_PAUSE_RANGE))
            continue

        throttled += 1
        queue.append(handle)  # вернуть в конец очереди, попытка не засчитана
        pause = BACKOFF_STEPS_SEC[min(backoff_index, len(BACKOFF_STEPS_SEC) - 1)]
        backoff_index += 1
        log(f"HTTP {status} @{handle} — троттлинг, пауза {pause // 60} мин (429 всего: {throttled})")
        if time.monotonic() + pause > deadline:
            log("пауза выходит за дедлайн прогрева — останавливаюсь")
            break
        time.sleep(pause)

    log(
        f"ИТОГ: запросов {attempts}, подтверждено {len(ok)}, не существует {len(not_found)}, "
        f"троттлинг {throttled}"
    )
    log(f"подтверждены: {', '.join(ok) if ok else '—'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
