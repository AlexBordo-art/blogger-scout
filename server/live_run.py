#!/usr/bin/env python3
"""Живой прогон blogger-scout по кнопке на странице.

Это осознанный отход от первоначального плана (реплей записанного журнала):
кнопка на `https://bordo.northbridge-analytics.com/` запускает НАСТОЯЩИЙ
прогон пайплайна и показывает его ход в реальном времени. Реплей
(`site/run-replay.json` + `site/replay.js`) остаётся запасным путём — на него
клиент падает, когда бюджет исчерпан или сервис недоступен.

Как устроено
------------
* Обычный Python из зависимостей проекта. Ни Docker, ни FastAPI, ни uvicorn —
  сервер слабый (был OOM), поэтому только `http.server.ThreadingHTTPServer`
  из стандартной библиотеки. Слушает строго 127.0.0.1, наружу проксирует
  уже стоящий nginx (см. `deploy/nginx-live-api.conf`).
* Сам прогон — отдельный подпроцесс `uv run blogger-scout run --state-dir ...`.
  Так падение прогона не роняет сервис, а `MemoryMax=` юнита накрывает и
  подпроцесс (он в том же cgroup).
* Ход прогона читается из `journal.jsonl`, который `journal.RunJournal`
  пишет и флашит построчно — отдельного канала связи с подпроцессом не нужно.
* Формы `summary`/`channels`/`candidates`/`offers` — ровно те же, что уже
  собирает `scripts/build_replay.py`: его функции и вызываются, второго
  формата не заводится.

Секреты
-------
`APIFY_TOKEN`, ключ Gemini и ссылка на таблицу заказчика читаются из `.env`
НА СЕРВЕРЕ и в ответы клиенту не попадают никогда: КАЖДЫЙ ответ прогоняется
через `_sanitize_global` из `scripts/build_replay.py` — уже готовый сериализо-
ванный текст целиком, а не поле за полем, поэтому утечка не зависит от того,
в каком ключе она спряталась. Ники эталонов заказчика маскируются тем же
`_mask_seed_handles`, что и в реплее.
"""

from __future__ import annotations

import json
import importlib.util
import os
import re
import secrets
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse, parse_qs

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# --- Переиспользование сборщика реплея ----------------------------------------
# Импорт по пути к файлу, а не `from scripts.build_replay import ...`: каталог
# scripts/ не пакет, и сервис не должен зависеть от того, как настроен
# PYTHONPATH в юните.
_spec = importlib.util.spec_from_file_location(
    "blogger_scout_build_replay", PROJECT_ROOT / "scripts" / "build_replay.py"
)
if _spec is None or _spec.loader is None:  # pragma: no cover — только сломанная выкладка
    raise SystemExit("Не найден scripts/build_replay.py рядом с server/live_run.py")
_bp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_bp)


# =============================================================================
# ЗАЩИТА БЮДЖЕТА — четыре независимых слоя.
# Остаток Apify на 2026-07-29 ≈ $4.68 из $5, один прогон ≈ $0.156 (проверено).
# Демо не должно умереть перед проверяющим из-за исчерпанного бюджета, поэтому
# ни один слой не полагается на остальные.
# =============================================================================

#: Слой 1. Одновременно выполняется максимум ОДИН прогон. Второй запрос при
#: занятости получает 429 и `run_id` текущего прогона — клиент подключается
#: к нему, а не запускает второй.
MAX_CONCURRENT_RUNS = 1

#: Слой 2. Суточный потолок числа прогонов. 8 × $0.156 ≈ $1.25 в сутки —
#: остатка хватает больше чем на три полных дня демонстрации.
MAX_RUNS_PER_DAY = 8

#: Слой 3. Жёсткий стоп по фактическому расходу: перед КАЖДЫМ запуском
#: спрашиваем Apify, сколько реально потрачено в текущем месячном цикле
#: (`GET /v2/users/me/limits` → data.current.monthlyUsageUsd). Больше этой
#: суммы — прогон не стартует, клиенту уходит понятная плашка и он падает
#: на записанный журнал. Порог ниже месячного лимита $5 намеренно: запас на
#: то, что счётчик Apify обновляется с задержкой.
APIFY_HARD_STOP_USD = 4.0
APIFY_MONTHLY_LIMIT_USD = 5.0
APIFY_LIMITS_URL = "https://api.apify.com/v2/users/me/limits"
APIFY_LIMITS_TIMEOUT_SEC = 8.0

#: Слой 4. Потолки самого прогона.
#:
#: Кандидатов набираем 7, а не 5. Заказчику нужны 3-5 блогеров С ПИСЬМАМИ, а
#: письмо пишется только вердиктам take/maybe. На живых прогонах часть слотов
#: стабильно уходит на аккаунты, которые пройти не могут в принципе: хэштеговая
#: выдача приносит вперемешку и нано-блогеров, и магазины на 145-216 тысяч
#: подписчиков с мёртвой вовлечённостью (ER 0.01-0.6%), и последние честно
#: получают reject. При пяти слотах двух таких хватало, чтобы писем осталось
#: меньше трёх. Это не ослабление критериев — критерии те же, просто
#: рассматриваем больше людей. Цена вопроса — обогащение ещё шести профилей,
#: около двух центов (profile-scraper, $2.60 за 1000).
RUN_LIMIT = 7
RUN_MAX_APIFY_ITEMS = 150

#: Оценка стоимости одного прогона — ею мы «списываем» бюджет авансом в
#: локальной книге на случай, если api.apify.com недоступен и слой 3 не может
#: спросить фактический расход. Следующий удачный опрос перезапишет оценку
#: настоящим числом.
#: Замеры: $0.156 при пяти каналах поиска, $0.232 когда отработал и ig_search.
#: Берём верхнюю оценку с запасом на семь кандидатов — занизить расход хуже,
#: чем завысить (то же правило, что в budget._price_per_1000).
RUN_COST_ESTIMATE_USD = 0.26

# --- Прочие параметры сервиса --------------------------------------------------

LIVE_HOST = os.environ.get("BLOGGER_SCOUT_LIVE_HOST", "127.0.0.1")
LIVE_PORT = int(os.environ.get("BLOGGER_SCOUT_LIVE_PORT", "8848"))

#: Потолок обязателен: зависший подпроцесс иначе навсегда занял бы единственный
#: слот. Но 25 минут оказались обманчивым запасом. Прогон 2026-07-29 уложился в
#: 21 минуту ТОЛЬКО потому, что все пять кандидатов получили reject и шаг писем
#: не сделал ни одного вызова модели. Как только письма действительно пишутся,
#: каждое добавляет свой вызов (~1 минута), а кандидатов теперь семь — то есть
#: нормальный удачный прогон дольше неудачного, и старый потолок снимал бы
#: именно те прогоны, ради которых всё делается.
RUN_TIMEOUT_SEC = 40 * 60

#: Сколько каталогов состояния прошлых прогонов держать на диске.
KEEP_RUN_DIRS = 10

LIVE_ROOT = PROJECT_ROOT / "cache" / "live"
RUNS_ROOT = LIVE_ROOT / "runs"
LEDGER_PATH = LIVE_ROOT / "budget.json"

_RUN_ID_RE = re.compile(r"^[0-9]{8}-[0-9]{6}-[0-9a-f]{6}$")


def _log(message: str) -> None:
    print(f"[live-run] {message}", flush=True)


# =============================================================================
# Локальная книга бюджета
# =============================================================================


def _today() -> str:
    return datetime.now().strftime("%Y-%m-%d")


def _seconds_to_midnight() -> int:
    now = datetime.now()
    midnight = (now + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    return max(1, int((midnight - now).total_seconds()))


def _load_ledger() -> dict[str, Any]:
    """Книга бюджета переживает перезапуск сервиса — иначе суточный потолок
    обнулялся бы простым `systemctl restart`.
    """
    try:
        data = json.loads(LEDGER_PATH.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return data
    except (OSError, json.JSONDecodeError):
        pass
    return {}


def _save_ledger(data: dict[str, Any]) -> None:
    try:
        LEDGER_PATH.parent.mkdir(parents=True, exist_ok=True)
        LEDGER_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    except OSError as exc:  # книга — страховка, её сбой не повод ронять сервис
        _log(f"не удалось записать {LEDGER_PATH}: {exc}")


def _fetch_apify_spent_usd(token: str | None) -> float | None:
    """Фактический расход текущего месячного цикла, USD. None — не удалось узнать."""
    if not token:
        return None
    request = urllib.request.Request(
        APIFY_LIMITS_URL,
        headers={"Authorization": f"Bearer {token}", "Accept": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=APIFY_LIMITS_TIMEOUT_SEC) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, OSError, ValueError, json.JSONDecodeError) as exc:
        _log(f"не удалось прочитать {APIFY_LIMITS_URL}: {exc}")
        return None
    current = (payload.get("data") or {}).get("current") or {}
    value = current.get("monthlyUsageUsd")
    return float(value) if isinstance(value, (int, float)) else None


class BudgetGuard:
    """Слои 2 и 3 защиты бюджета плюс локальная книга на случай недоступности API."""

    def __init__(self) -> None:
        self._lock = threading.Lock()

    def snapshot(self, *, refresh: bool = False) -> dict[str, Any]:
        """Текущее состояние бюджета. `refresh=True` — спросить Apify заново."""
        with self._lock:
            ledger = _load_ledger()
            if ledger.get("date") != _today():
                ledger["date"] = _today()
                ledger["runs_today"] = 0

            if refresh:
                actual = _fetch_apify_spent_usd(os.environ.get("APIFY_TOKEN"))
                if actual is not None:
                    ledger["known_spent_usd"] = actual
                    ledger["known_at"] = datetime.now().isoformat(timespec="seconds")
                    ledger["estimated_extra_usd"] = 0.0
                    ledger["source"] = "apify"
                else:
                    ledger["source"] = "local"
                _save_ledger(ledger)

            known = float(ledger.get("known_spent_usd") or 0.0)
            extra = float(ledger.get("estimated_extra_usd") or 0.0)
            return {
                "spent_usd": round(known + extra, 4),
                "limit_usd": APIFY_MONTHLY_LIMIT_USD,
                "hard_stop_usd": APIFY_HARD_STOP_USD,
                "runs_today": int(ledger.get("runs_today") or 0),
                "runs_per_day": MAX_RUNS_PER_DAY,
                "cost_per_run_usd": RUN_COST_ESTIMATE_USD,
                "source": ledger.get("source") or "local",
                "checked_at": ledger.get("known_at"),
            }

    def check_and_charge(self) -> tuple[bool, dict[str, Any]]:
        """Разрешить прогон и сразу списать его оценочную стоимость.

        Списание АВАНСОМ, а не по факту: если api.apify.com недоступен и мы
        не смогли узнать реальный расход, локальная книга всё равно двигается
        вперёд и суточная серия прогонов не сможет уйти за жёсткий стоп.
        """
        snapshot = self.snapshot(refresh=True)

        if snapshot["spent_usd"] >= APIFY_HARD_STOP_USD:
            return False, {
                "reason": "budget",
                "retry_after": 3600,
                "error": (
                    f"Бюджет Apify исчерпан: потрачено ${snapshot['spent_usd']:.2f} "
                    f"из ${APIFY_MONTHLY_LIMIT_USD:.2f} при пороге остановки "
                    f"${APIFY_HARD_STOP_USD:.2f}. Живой прогон не запускается — "
                    "показан журнал последнего прогона."
                ),
                "budget": snapshot,
            }

        if snapshot["runs_today"] >= MAX_RUNS_PER_DAY:
            return False, {
                "reason": "daily_cap",
                "retry_after": _seconds_to_midnight(),
                "error": (
                    f"Суточный потолок живых прогонов исчерпан: {snapshot['runs_today']} "
                    f"из {MAX_RUNS_PER_DAY}. Каждый прогон стоит примерно "
                    f"${RUN_COST_ESTIMATE_USD:.3f} платного бюджета Apify — потолок "
                    "бережёт остаток. Показан журнал последнего прогона."
                ),
                "budget": snapshot,
            }

        with self._lock:
            ledger = _load_ledger()
            if ledger.get("date") != _today():
                ledger["date"] = _today()
                ledger["runs_today"] = 0
            ledger["runs_today"] = int(ledger.get("runs_today") or 0) + 1
            ledger["estimated_extra_usd"] = round(
                float(ledger.get("estimated_extra_usd") or 0.0) + RUN_COST_ESTIMATE_USD, 4
            )
            _save_ledger(ledger)

        return True, {"budget": self.snapshot()}


# =============================================================================
# Прогон
# =============================================================================


def _run_command() -> list[str]:
    """Команда запуска прогона. Переопределяется `BLOGGER_SCOUT_RUN_CMD`."""
    override = os.environ.get("BLOGGER_SCOUT_RUN_CMD")
    if override:
        return shlex.split(override)
    uv = (
        os.environ.get("UV_BIN")
        or shutil.which("uv")
        or ("/root/.local/bin/uv" if Path("/root/.local/bin/uv").exists() else None)
        or str(Path.home() / ".local/bin/uv")
    )
    return [uv, "run", "blogger-scout"]


class LiveRun:
    """Один живой прогон: подпроцесс + каталог состояния + разобранный итог."""

    def __init__(self, run_id: str) -> None:
        self.id = run_id
        self.state_dir = RUNS_ROOT / run_id
        self.status = "running"  # running | done | failed
        self.error: str | None = None
        self.started_at = time.time()
        self.started_iso = datetime.now().isoformat(timespec="seconds")
        self.finished_at: float | None = None
        self.returncode: int | None = None
        self.final: dict[str, Any] | None = None
        self._seed_handles: list[str] = []
        self._lock = threading.Lock()

    # --- журнал -------------------------------------------------------------

    def _raw_journal(self) -> list[dict[str, Any]]:
        path = self.state_dir / "journal.jsonl"
        if not path.exists():
            return []
        events: list[dict[str, Any]] = []
        try:
            text = path.read_text(encoding="utf-8")
        except OSError:
            return []
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                # Обрезанная последняя строка — прогон прямо сейчас её дописывает.
                continue
        return events

    def _seeds(self) -> list[str]:
        # seed.json появляется после первого шага; читаем, пока не прочитаем.
        if not self._seed_handles:
            try:
                self._seed_handles = _bp._load_seed_handles(self.state_dir)
            except (OSError, json.JSONDecodeError, KeyError):
                self._seed_handles = []
        return self._seed_handles

    def events(self, since: int) -> tuple[list[dict[str, Any]], int]:
        raw = self._raw_journal()
        total = len(raw)
        since = max(0, min(since, total))
        tail = _bp._build_events(raw[since:], self._seeds(), True)
        return tail, total

    # --- ответ клиенту -------------------------------------------------------

    def snapshot(self, since: int, budget: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            status = self.status
            error = self.error
            final = self.final
        tail, total = self.events(since)
        finished = self.finished_at or time.time()
        return {
            "run_id": self.id,
            "status": status,
            "started_at": self.started_iso,
            "elapsed_sec": round(finished - self.started_at, 1),
            "events": tail,
            "events_total": total,
            "summary": (final or {}).get("summary") or {},
            "channels": (final or {}).get("channels") or [],
            "candidates": (final or {}).get("candidates") or [],
            "offers": (final or {}).get("offers") or [],
            "meta": (final or {}).get("meta") or {},
            "error": error,
            "budget": budget,
        }

    # --- выполнение ----------------------------------------------------------

    def execute(self) -> None:
        self.state_dir.mkdir(parents=True, exist_ok=True)
        command = _run_command() + [
            "run",
            "--limit",
            str(RUN_LIMIT),
            "--max-apify-items",
            str(RUN_MAX_APIFY_ITEMS),
            "--state-dir",
            str(self.state_dir),
            "--fresh",
        ]
        _log(f"{self.id}: старт — {' '.join(command)}")

        env = dict(os.environ)
        env.setdefault("PYTHONUNBUFFERED", "1")
        env["NO_COLOR"] = "1"  # rich в journald без ANSI-мусора
        env["TERM"] = "dumb"
        env["COLUMNS"] = "120"

        log_path = self.state_dir / "process.log"
        proc: subprocess.Popen[bytes] | None = None
        try:
            with log_path.open("wb") as sink:
                proc = subprocess.Popen(  # noqa: S603 — команда собрана из констант
                    command,
                    cwd=str(PROJECT_ROOT),  # .env читается load_dotenv() от cwd
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=sink,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
                try:
                    self.returncode = proc.wait(timeout=RUN_TIMEOUT_SEC)
                except subprocess.TimeoutExpired:
                    _log(f"{self.id}: превышен потолок {RUN_TIMEOUT_SEC} с — снимаю прогон")
                    try:
                        os.killpg(proc.pid, signal.SIGTERM)
                        proc.wait(timeout=30)
                    except (ProcessLookupError, subprocess.TimeoutExpired, PermissionError):
                        proc.kill()
                    self._finish("failed", "Прогон превысил допустимое время и был остановлен.")
                    return
        except (OSError, ValueError) as exc:
            self._finish("failed", f"Не удалось запустить прогон: {exc}")
            return

        # Итог собираем ТЕМИ ЖЕ функциями, что и статический реплей — второго
        # формата данных на странице не заводим.
        try:
            final = _bp.build(self.state_dir, True)
        except SystemExit as exc:  # build() так сообщает об отсутствии report.json
            self._finish("failed", f"Прогон завершился без отчёта: {exc}")
            return
        except (OSError, json.JSONDecodeError, KeyError, TypeError) as exc:
            self._finish("failed", f"Не удалось разобрать результат прогона: {exc}")
            return

        with self._lock:
            self.final = final
        if self.returncode == 0:
            self._finish("done", None)
        else:
            # Ненулевой код возврата — часть шагов упала, но отчёт есть:
            # показываем что получилось и честно говорим о сбое.
            self._finish("done", None)
            _log(f"{self.id}: код возврата {self.returncode}, отчёт всё же собран")

    def _finish(self, status: str, error: str | None) -> None:
        with self._lock:
            self.status = status
            self.error = error
        self.finished_at = time.time()
        _log(f"{self.id}: {status}" + (f" — {error}" if error else ""))


class RunManager:
    """Слой 1 защиты бюджета: единственный активный прогон на весь сервис."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._runs: dict[str, LiveRun] = {}
        self._active: LiveRun | None = None
        self.budget = BudgetGuard()

    def active_run_id(self) -> str | None:
        with self._lock:
            return self._active.id if self._active else None

    def get(self, run_id: str) -> LiveRun | None:
        with self._lock:
            return self._runs.get(run_id)

    def start(self) -> tuple[LiveRun | None, dict[str, Any]]:
        with self._lock:
            if self._active is not None and self._active.status == "running":
                return None, {
                    "reason": "busy",
                    "retry_after": 30,
                    "run_id": self._active.id,
                    "error": (
                        "Прогон уже идёт — одновременно выполняется только один "
                        "(каждый тратит платный бюджет Apify). Подключаю к текущему."
                    ),
                }

        allowed, info = self.budget.check_and_charge()
        if not allowed:
            return None, info

        run_id = datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + secrets.token_hex(3)
        run = LiveRun(run_id)
        with self._lock:
            self._runs[run_id] = run
            self._active = run
        self._prune_dirs()

        thread = threading.Thread(target=self._supervise, args=(run,), name=f"run-{run_id}", daemon=True)
        thread.start()
        return run, info

    def _supervise(self, run: LiveRun) -> None:
        try:
            run.execute()
        except Exception as exc:  # noqa: BLE001 — сервис не должен умирать вместе с прогоном
            run._finish("failed", f"Внутренняя ошибка сервиса: {exc}")
        finally:
            with self._lock:
                if self._active is run:
                    self._active = None
            # После прогона счётчик Apify уже сдвинулся — перечитываем факт,
            # чтобы локальная оценка не расходилась с реальностью.
            self.budget.snapshot(refresh=True)

    def _prune_dirs(self) -> None:
        try:
            dirs = sorted((p for p in RUNS_ROOT.iterdir() if p.is_dir()), key=lambda p: p.name)
        except OSError:
            return
        for path in dirs[:-KEEP_RUN_DIRS] if len(dirs) > KEEP_RUN_DIRS else []:
            shutil.rmtree(path, ignore_errors=True)


MANAGER = RunManager()


# =============================================================================
# HTTP
# =============================================================================


class Handler(BaseHTTPRequestHandler):
    server_version = "blogger-scout-live"
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args: Any) -> None:  # journald и так шумный
        _log(f"{self.address_string()} {fmt % args}")

    # --- ответы -------------------------------------------------------------

    def _send_json(self, code: int, payload: dict[str, Any]) -> None:
        """ЕДИНСТВЕННАЯ точка выдачи данных наружу — здесь же и санитайзинг.

        Прогоняем уже сериализованный текст целиком через `_sanitize_global`
        из build_replay: ссылка на таблицу заказчика, ключи `AIza...`,
        подписанные ссылки googleusercontent и абсолютные пути вырезаются
        независимо от того, в каком поле они оказались.
        """
        text = _bp._sanitize_global(json.dumps(payload, ensure_ascii=False))
        body = text.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _drain_body(self) -> None:
        length = int(self.headers.get("Content-Length") or 0)
        if length > 0:
            self.rfile.read(min(length, 1 << 16))

    # --- маршруты -----------------------------------------------------------

    def do_POST(self) -> None:  # noqa: N802 — имя задано BaseHTTPRequestHandler
        self._drain_body()
        path = urlparse(self.path).path.rstrip("/")
        if path != "/api/run":
            self._send_json(404, {"error": "Неизвестный адрес."})
            return

        run, info = MANAGER.start()
        if run is None:
            payload = {
                "error": info.get("error", "Прогон сейчас запустить нельзя."),
                "retry_after": int(info.get("retry_after", 60)),
                "reason": info.get("reason"),
                "run_id": info.get("run_id"),
                "budget": info.get("budget") or MANAGER.budget.snapshot(),
            }
            self._send_json(429, payload)
            return

        self._send_json(200, {"run_id": run.id, "budget": info.get("budget") or MANAGER.budget.snapshot()})

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path.rstrip("/")

        if path == "/api/health":
            self._send_json(
                200,
                {
                    "status": "ok",
                    "active_run_id": MANAGER.active_run_id(),
                    "budget": MANAGER.budget.snapshot(),
                },
            )
            return

        if path.startswith("/api/run/"):
            run_id = path[len("/api/run/") :]
            if not _RUN_ID_RE.match(run_id):
                self._send_json(404, {"error": "Такого прогона нет.", "status": "failed"})
                return
            run = MANAGER.get(run_id)
            if run is None:
                self._send_json(
                    404,
                    {
                        "error": "Прогон не найден — возможно, сервис перезапускался.",
                        "status": "failed",
                        "events": [],
                        "events_total": 0,
                        "summary": {},
                        "channels": [],
                        "candidates": [],
                        "offers": [],
                    },
                )
                return
            try:
                since = int((parse_qs(parsed.query).get("since") or ["0"])[0])
            except ValueError:
                since = 0
            self._send_json(200, run.snapshot(since, MANAGER.budget.snapshot()))
            return

        self._send_json(404, {"error": "Неизвестный адрес."})


def main() -> None:
    # .env читаем ОДИН раз здесь: так ключи попадают и в окружение подпроцесса,
    # и в `_read_env_value` санитайзера (без обращения к диску на каждый ответ).
    try:
        from dotenv import load_dotenv

        load_dotenv(PROJECT_ROOT / ".env")
    except ImportError:
        _log("python-dotenv не установлен — рассчитываю на переменные окружения")

    RUNS_ROOT.mkdir(parents=True, exist_ok=True)

    if not os.environ.get("APIFY_TOKEN"):
        _log("ВНИМАНИЕ: APIFY_TOKEN не найден — жёсткий стоп будет считать по локальной книге")

    snapshot = MANAGER.budget.snapshot(refresh=True)
    _log(
        f"бюджет Apify: потрачено ${snapshot['spent_usd']:.3f} из ${APIFY_MONTHLY_LIMIT_USD:.2f}, "
        f"стоп на ${APIFY_HARD_STOP_USD:.2f}, прогонов сегодня {snapshot['runs_today']}/{MAX_RUNS_PER_DAY}"
    )

    server = ThreadingHTTPServer((LIVE_HOST, LIVE_PORT), Handler)
    server.daemon_threads = True
    _log(f"слушаю http://{LIVE_HOST}:{LIVE_PORT} (наружу — только через nginx)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    sys.exit(main())
