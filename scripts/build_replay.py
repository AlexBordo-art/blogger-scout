#!/usr/bin/env python3
"""Собрать данные для проигрывания реального прогона на презентационной странице.

Страница статическая, бэкенда нет: кнопка «Запустить поиск новых блогеров»
не запускает пайплайн заново, а проигрывает ЗАПИСАННЫЙ прогон — построчно
печатает журнал с настоящими таймингами, потом показывает карточки найденных
кандидатов и черновики писем. Всё, что для этого нужно, должно лежать в одном
JSON-файле — этот модуль его и собирает.

Источники (оба лежат в каталоге состояния прогона, `--state-dir`):

* `journal.jsonl` — машинный журнал (`journal.RunJournal`), одна запись —
  одна JSON-строка `{"t", "level", "logger", "msg"}`, время в секундах от
  старта прогона (`time.monotonic()`).
* `report.json` — дамп `report.RunReport`, полный отчёт о том, что получилось.

Часть данных, которые просит страница (веса осей, лимиты длины письма по
площадке), в `report.json` не хранится — это константы кода, а не результат
конкретного прогона. Веса читаются прямо из `models.AxisWeights` (файл
`src/blogger_scout/models.py`) регулярным выражением, а не переписываются
сюда вручную: если кто-то поменяет веса в коде, скрипт не должен молча
показывать страницу с устаревшей формулой. Лимиты длины письма (раздел 5
`prompts/03_offer.md`, `models.OFFER_BODY_LENGTH_LIMITS`) меняются
несравнимо реже — они зафиксированы константой ниже, со ссылкой на источник.

Модуль не тянет ни `pydantic`, ни сам пакет `blogger_scout` — только то, что
уже лежит в `report.json` как обычный JSON, плюс стандартная библиотека.
Так скрипт не зависит от того, что в проекте вообще установлено окружение.

САНИТАЙЗИНГ ОБЯЗАТЕЛЕН (см. `_sanitize_global` и `_mask_seed_handles` ниже):
ссылка на таблицу заказчика, ключи API, домашние пути и ники эталонов
заказчика не должны попасть в файл, который ляжет в открытый `site/`.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

# Корень проекта — на один уровень выше каталога scripts/.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_MODELS_PY = _PROJECT_ROOT / "src" / "blogger_scout" / "models.py"

DEFAULT_STATE_DIR = _PROJECT_ROOT / "cache" / "run"
DEFAULT_OUT = _PROJECT_ROOT / "site" / "run-replay.json"

# Раздел 5 prompts/03_offer.md, models.OFFER_BODY_LENGTH_LIMITS — лимиты
# длины тела письма меняются не в рантайме прогона, а вместе с промптом,
# поэтому здесь константа, а не разбор кода.
_OFFER_BODY_LENGTH_LIMITS: dict[str, int] = {
    "instagram_direct": 600,
    "telegram": 800,
    "email": 1200,
}

# Запасной вариант весов осей — на случай, если models.py не нашёлся или его
# формат разошёлся с тем, что ждёт регулярка _load_axis_weights. Числа те же,
# что и значения по умолчанию AxisWeights в src/blogger_scout/models.py.
_FALLBACK_AXIS_WEIGHTS: dict[str, float] = {
    "visual": 0.25,
    "delivery": 0.20,
    "topics": 0.20,
    "audience": 0.15,
    "metrics": 0.20,
}

_AXIS_NAMES = ("visual", "delivery", "topics", "audience", "metrics")

# Бесплатный месячный лимит аккаунта Apify, USD (тариф Free, проверено
# `GET /v2/users/me/limits` — maxMonthlyUsageUsd). Это условие тарифа, а не
# результат прогона, поэтому константа, а не поле отчёта.
_APIFY_MONTHLY_LIMIT_USD = 5.0

# --- Санитайзинг --------------------------------------------------------------

# Ключи Google (Gemini/YouTube Data API) — все начинаются с этой сигнатуры.
# Длина взята с запасом (штатная — 35 символов после AIza): точное число
# сделало бы шаблон хрупким, а пропустить ключ страшнее, чем срезать лишнее.
_API_KEY_RE = re.compile(r"AIza[0-9A-Za-z_-]{30,45}")

# Токен Apify — вторая пара ключей проекта. Своей сигнатуры в шаблонах выше
# у него нет, а в лог он попадает так же легко, как и остальные.
_APIFY_TOKEN_RE = re.compile(r"apify_api_[0-9A-Za-z]{20,}")

# Значения этих переменных вырезаются буквально, а не по шаблону: шаблон
# всегда можно обойти нестандартным форматом ключа, точное совпадение — нет.
_SECRET_ENV_NAMES = ("APIFY_TOKEN", "GEMINI_API_KEY", "YOUTUBE_API_KEY")

# Ссылка на таблицу заказчика — с протоколом и без, чтобы не зависеть от того,
# как именно она попала в текст (сырой URL из .env или пересказ в логе).
_GOOGLE_LINK_RE = re.compile(r"(?:https?://)?(?:docs|drive)\.google\.com[^\s\"\\]*")

# Скачивание таблицы идёт через редирект на *.googleusercontent.com с ПОДПИСАННЫМ
# одноразовым путём (`/export/<токен>/...`). В журнале прогона он оседает
# строкой httpx и в docs.google.com не превращается — отдельный шаблон
# обязателен, иначе временный доступ к таблице заказчика уедет в открытый site/.
_GOOGLE_EXPORT_RE = re.compile(r"(?:https?://)?[A-Za-z0-9.-]*googleusercontent\.com[^\s\"\\]*")

# Абсолютный путь внутри чужого домашнего каталога — остаток после того, как
# префикс конкретно этого проекта уже вырезан ниже (_sanitize_global).
_HOME_PATH_RE = re.compile(r"/home/[^/\"\s\\]+")
_ROOT_PATH_RE = re.compile(r"/root(?=$|[/\"\s\\])")


def _read_env_value(name: str) -> str | None:
    """Достать значение переменной окружения — из os.environ или из .env проекта.

    Своего парсера .env достаточно: нужна ровно одна строка вида KEY=VALUE,
    тянуть ради этого python-dotenv в скрипт без зависимостей смысла нет.
    """
    import os

    value = os.environ.get(name)
    if value:
        return value

    env_path = _PROJECT_ROOT / ".env"
    if not env_path.exists():
        return None
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, raw_value = line.partition("=")
        if key.strip() == name:
            value = raw_value.strip().strip('"').strip("'")
            return value or None
    return None


def _sanitize_global(text: str) -> str:
    """Обязательный последний проход по уже сериализованному JSON целиком.

    Работает поверх готового текста, а не поле за полем — так утечка не
    зависит от того, в каком именно ключе она спряталась (сообщение журнала,
    текст письма, что угодно ещё). Порядок замен важен только для домашних
    путей: сначала вырезается точный префикс ЭТОГО проекта (превращая
    абсолютный путь в относительный, как просили), и только потом чужие
    /home/*, /root — их относительным путём не сделать, поэтому просто
    маскируются.
    """
    seed_table_url = _read_env_value("SEED_TABLE_URL")
    if seed_table_url:
        text = text.replace(seed_table_url, "<таблица заказчика>")

    # Точные значения ключей — до шаблонов: даже ключ нестандартного формата
    # (другая длина, другой префикс) не уедет наружу.
    for name in _SECRET_ENV_NAMES:
        value = _read_env_value(name)
        if value and len(value) >= 12:
            text = text.replace(value, "<ключ>")

    text = text.replace(str(_PROJECT_ROOT) + "/", "")
    text = text.replace(str(_PROJECT_ROOT), ".")

    text = _GOOGLE_LINK_RE.sub("<таблица заказчика>", text)
    text = _GOOGLE_EXPORT_RE.sub("<выгрузка таблицы заказчика>", text)
    text = _API_KEY_RE.sub("<ключ>", text)
    text = _APIFY_TOKEN_RE.sub("<ключ>", text)
    text = _HOME_PATH_RE.sub("~", text)
    text = _ROOT_PATH_RE.sub("~", text)
    return text


def _mask_handle(handle: str) -> str:
    """Первые 3 символа ника + '***' — схема маскировки эталонов заказчика."""
    return handle[:3] + "***"


def _mask_seed_handles(text: str | None, seed_handles: list[str]) -> str | None:
    """Заменить упоминания ников эталонов заказчика в свободном тексте.

    Ники кандидатов (найденных блогеров) сюда не попадают — список берётся
    строго из seed.json, не из report.json целиком, поэтому ничего лишнего
    не маскируется.
    """
    if text is None or not seed_handles:
        return text
    for handle in seed_handles:
        pattern = re.compile(r"\b" + re.escape(handle) + r"\b", re.IGNORECASE)
        text = pattern.sub(_mask_handle(handle), text)
    return text


# --- Чтение весов осей из кода ------------------------------------------------


def _load_axis_weights() -> dict[str, float]:
    """Прочитать веса осей формулы прямо из класса AxisWeights в models.py.

    Формула `total = 0.25*visual + ...` — центральный элемент страницы, и
    подставлять её вручную на глазок рискованно: если веса в коде поменяются,
    страница должна показать актуальные, а не устаревшие числа. Если файл не
    нашёлся или формат класса разошёлся с ожидаемым — тихо откатываемся на
    запасной вариант (значения по умолчанию AxisWeights на момент написания
    скрипта), не роняя сборку.
    """
    try:
        source = _MODELS_PY.read_text(encoding="utf-8")
        match = re.search(r"class AxisWeights\(BaseModel\):.*?(?=\nclass )", source, re.DOTALL)
        if match is None:
            return dict(_FALLBACK_AXIS_WEIGHTS)
        block = match.group(0)
        weights: dict[str, float] = {}
        for axis in _AXIS_NAMES:
            axis_match = re.search(rf"\b{axis}\s*:\s*float\s*=\s*([\d.]+)", block)
            if axis_match is None:
                return dict(_FALLBACK_AXIS_WEIGHTS)
            weights[axis] = float(axis_match.group(1))
        return weights
    except OSError:
        return dict(_FALLBACK_AXIS_WEIGHTS)


# --- Вспомогательное для состояния прогона ------------------------------------


_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9_.-]+")


def _safe_name(value: str) -> str:
    """Та же санитизация имени файла, что и в cli.py (_safe_name) — чтобы
    попасть в тот же файл cache/run/scoring/<...>.json, что писал прогон.
    """
    return _SAFE_NAME_RE.sub("_", value.strip()) or "_"


def _load_json(path: Path) -> Any:
    if not path.exists():
        raise SystemExit(f"Не найден обязательный файл: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _read_journal(path: Path) -> list[dict[str, Any]]:
    """Прочитать journal.jsonl построчно. Битую строку пропускаем с предупреждением
    в stderr, а не роняем всю сборку — потерять один лог-тик не страшно.
    """
    if not path.exists():
        raise SystemExit(f"Не найден обязательный файл: {path}")
    events: list[dict[str, Any]] = []
    for lineno, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError as exc:
            print(f"build_replay: {path}:{lineno} — битая строка журнала, пропущена ({exc})", file=sys.stderr)
    return events


def _load_seed_handles(state_dir: Path) -> list[str]:
    """Ники эталонов заказчика — строго из чистого списка seed.json:refs.

    Карантин и расхождения текста/ссылки сюда не входят: это не подтверждённые
    эталоны, а мусор/ловушки таблицы (notes/ai_traps.md), маскировать их не
    просили и не за чем.
    """
    seed_path = state_dir / "seed.json"
    if not seed_path.exists():
        return []
    seed = json.loads(seed_path.read_text(encoding="utf-8"))
    handles = [ref["handle"] for ref in seed.get("refs", []) if ref.get("handle")]
    # Длинные ники — раньше в списке, чтобы короткий ник не подменил кусок
    # более длинного при последовательной замене (мало вероятно на практике,
    # но дёшево подстраховаться).
    return sorted(set(handles), key=len, reverse=True)


# --- Сборка секций выходного JSON ---------------------------------------------


def _build_meta(report: dict[str, Any], journal: list[dict[str, Any]]) -> dict[str, Any]:
    meta: dict[str, Any] = {}
    if report.get("started_at") is not None:
        meta["run_started_at"] = report["started_at"]

    duration_sec = None
    started_at = report.get("started_at")
    finished_at = report.get("finished_at")
    if started_at and finished_at:
        from datetime import datetime

        try:
            duration_sec = (
                datetime.fromisoformat(finished_at) - datetime.fromisoformat(started_at)
            ).total_seconds()
        except ValueError:
            duration_sec = None
    if duration_sec is None and journal:
        duration_sec = journal[-1].get("t")
    if duration_sec is not None:
        meta["duration_sec"] = round(duration_sec, 3)

    if "dry_run" in report:
        meta["dry_run"] = report["dry_run"]
    platforms = report.get("platforms")
    if not platforms:
        # --platforms не передавали: площадки брались из портрета. Тогда
        # фактический список — тот, на котором реально оказались кандидаты.
        seen: list[str] = []
        for candidate in report.get("candidates", []):
            platform = candidate.get("platform")
            if platform and platform not in seen:
                seen.append(platform)
        platforms = seen
    if platforms:
        meta["platforms"] = platforms

    return meta


def _build_summary(report: dict[str, Any]) -> dict[str, Any]:
    summary: dict[str, Any] = {}

    seed = report.get("seed")
    if seed is not None:
        summary["seed_refs"] = len(seed.get("refs", []))
        summary["seed_quarantined"] = len(seed.get("quarantined", []))

    discovery = report.get("discovery")
    if discovery is not None:
        for key in ("proposed", "confirmed", "unverified", "rejected", "filtered"):
            if key in discovery:
                summary[key] = discovery[key]

        # Каналы поиска (Ш4/Ш5, discovery.channels — список ChannelRun) —
        # сколько отработали чисто (status == "ok") из скольких вообще
        # участвовали в этом прогоне. Само содержимое канал за каналом
        # собирает _build_channels ниже, здесь только сводная пара чисел
        # для строки в блоке "Прогон" на странице.
        channels = discovery.get("channels")
        if channels:
            summary["channels_total"] = len(channels)
            summary["channels_ok"] = sum(1 for c in channels if c.get("status") == "ok")

    # Бюджет Apify (Ш1, BudgetReport) — расположение поля в report.json может
    # быть как top-level ("budget"), так и внутри discovery, в зависимости от
    # того, куда именно report.py в итоге его положит; проверяем оба места,
    # не роняя сборку, если бюджет в конкретном прогоне не собирался вовсе
    # (например, --no-apify).
    budget = report.get("budget")
    if budget is None and discovery is not None:
        budget = discovery.get("budget")
    if budget:
        # Имена полей — как их пишет models.BudgetReport (calls/items/cost_usd/
        # max_items). Старые варианты (spent_usd/items_used/items_limit)
        # оставлены на случай отчёта, снятого промежуточной версией.
        for src_keys, dst_key in (
            (("cost_usd", "spent_usd"), "apify_spent_usd"),
            (("items", "items_used"), "apify_items_used"),
            (("max_items", "items_limit"), "apify_items_limit"),
            (("calls",), "apify_calls"),
            (("max_calls",), "apify_calls_limit"),
        ):
            for src_key in src_keys:
                if budget.get(src_key) is not None:
                    summary[dst_key] = budget[src_key]
                    break
        # Потолок в долларах — не результат прогона, а условие тарифа Apify
        # (бесплатный месячный лимит аккаунта), поэтому константа со ссылкой
        # на источник, а не поле отчёта.
        summary["apify_limit_usd"] = _APIFY_MONTHLY_LIMIT_USD

    candidates = report.get("candidates", [])
    scored = [c for c in candidates if c.get("scoring") and not c["scoring"].get("error")]
    corrected = [c for c in scored if c["scoring"].get("corrected")]
    with_offers = [c for c in candidates if c.get("offer") and c["offer"].get("body")]

    summary["scored"] = len(scored)
    summary["corrected"] = len(corrected)
    summary["offers"] = len(with_offers)
    if discovery is not None and "confirmed" in discovery:
        summary["confirmed"] = discovery["confirmed"]

    return summary


def _build_channels(report: dict[str, Any]) -> list[dict[str, Any]]:
    """Статусы каналов поиска — ok/degraded/exhausted/skipped и причина.

    Источник — discovery.channels в report.json (список ChannelRun,
    DiscoveryResult.channels, добавлено в Ш4/Ш5). Поле опционально: файлы
    состояния до Ш4 читаются как прежде, просто без каналов на странице —
    страница обязана не падать на их отсутствии.
    """
    discovery = report.get("discovery") or {}
    channels = discovery.get("channels") or []
    out: list[dict[str, Any]] = []
    for ch in channels:
        if not isinstance(ch, dict) or not ch.get("name"):
            continue
        entry: dict[str, Any] = {"name": ch["name"]}
        if ch.get("status") is not None:
            entry["status"] = ch["status"]
        if ch.get("found") is not None:
            entry["found"] = ch["found"]
        if ch.get("reason"):
            entry["reason"] = ch["reason"]
        # models.ChannelRun называет поле "items" (оплачиваемые результаты
        # этого канала); "items_used" — имя из промежуточной версии контракта.
        items_used = ch.get("items", ch.get("items_used"))
        if items_used is not None:
            entry["items_used"] = items_used
        if ch.get("calls") is not None:
            entry["calls"] = ch["calls"]
        out.append(entry)
    return out


def _build_events(journal: list[dict[str, Any]], seed_handles: list[str], mask_seeds: bool) -> list[dict[str, Any]]:
    events = []
    for item in journal:
        msg = item.get("msg")
        if mask_seeds:
            msg = _mask_seed_handles(msg, seed_handles)
        event: dict[str, Any] = {"t": item.get("t"), "level": item.get("level"), "msg": msg}
        if item.get("logger"):
            event["logger"] = item["logger"]
        events.append(event)
    return events


def _build_axes(scoring_report: dict[str, Any], state_dir: Path, platform: str, handle: str) -> dict[str, Any]:
    """Оси кандидата: score всегда из report.json, confidence — по возможности
    обогащается из cache/run/scoring/<safe_name>.json (полный ScoringOutcome,
    который прогон уже написал на диск). Если файла нет — отдаём только score,
    заглушку для confidence не подставляем.
    """
    scores: dict[str, int] = scoring_report.get("axes", {})
    confidences: dict[str, str] = {}

    key = f"{platform}/{handle}"
    scoring_path = state_dir / "scoring" / f"{_safe_name(key)}.json"
    if scoring_path.exists():
        try:
            full = json.loads(scoring_path.read_text(encoding="utf-8"))
            axes_full = full.get("scoring", {}).get("axes", {})
            for axis in _AXIS_NAMES:
                axis_data = axes_full.get(axis)
                if axis_data and "confidence" in axis_data:
                    confidences[axis] = axis_data["confidence"]
        except (json.JSONDecodeError, OSError):
            pass

    axes: dict[str, Any] = {}
    for axis in _AXIS_NAMES:
        if axis not in scores:
            continue
        entry: dict[str, Any] = {"score": scores[axis]}
        if axis in confidences:
            entry["confidence"] = confidences[axis]
        axes[axis] = entry
    return axes


def _build_candidates(
    report: dict[str, Any], state_dir: Path, weights: dict[str, float], seed_handles: list[str], mask_seeds: bool
) -> list[dict[str, Any]]:
    """Карточки найденных блогеров — только кандидаты, которых реально оценили.

    Неподтверждённые/отклонённые/отсеянные кандидаты в report.json тоже есть
    (их считает summary через discovery), но у них нет ни axes, ни offer —
    показывать на странице как «карточку кандидата» нечего, поэтому в
    выходной массив они не попадают.
    """
    out = []
    for c in report.get("candidates", []):
        scoring = c.get("scoring")
        if not scoring or scoring.get("error"):
            continue

        entry: dict[str, Any] = {"handle": c["handle"], "platform": c["platform"]}
        if c.get("url"):
            entry["url"] = c["url"]
        if c.get("source"):
            # CandidateSource (Ш5): ig_hashtag/ig_search/ig_chaining/ig_related/
            # yt_search/... — какой канал поиска нашёл этого кандидата. На
            # странице это и есть "карточка с указанием канала происхождения".
            entry["source"] = c["source"]
        if c.get("followers") is not None:
            entry["followers"] = c["followers"]
        if c.get("er") is not None:
            entry["er"] = c["er"]
        if c.get("posts_collected") is not None:
            entry["posts_sample"] = c["posts_collected"]

        axes = _build_axes(scoring, state_dir, c["platform"], c["handle"])
        if axes:
            entry["axes"] = axes
            entry["weights"] = weights

        if scoring.get("total_score") is not None:
            entry["code_total"] = scoring["total_score"]
        if scoring.get("model_total_score") is not None:
            entry["model_total"] = scoring["model_total_score"]
        if scoring.get("verdict") is not None:
            entry["code_verdict"] = scoring["verdict"]
        if scoring.get("model_verdict") is not None:
            entry["model_verdict"] = scoring["model_verdict"]
        # Обоснование вердикта показывается на странице ВСЕГДА, а не только у
        # прошедших: отказ — такой же результат работы, и проверяющий должен
        # видеть, почему кандидат отсеян, а не только тех, кому написали.
        if scoring.get("verdict_reason"):
            entry["verdict_reason"] = scoring["verdict_reason"]
        offer = c.get("offer") or {}
        if offer.get("skipped_reason"):
            entry["offer_skipped"] = offer["skipped_reason"]
        entry["corrected"] = bool(scoring.get("corrected"))
        if scoring.get("violations"):
            entry["violations"] = scoring["violations"]
        if scoring.get("red_flags"):
            entry["red_flags"] = scoring["red_flags"]

        out.append(entry)
    return out


def _build_offers(report: dict[str, Any], seed_handles: list[str], mask_seeds: bool) -> list[dict[str, Any]]:
    out = []
    for c in report.get("candidates", []):
        offer = c.get("offer")
        if not offer or not offer.get("body"):
            continue

        variant = offer.get("platform_variant")
        entry: dict[str, Any] = {
            "handle": c["handle"],
            "platform": c["platform"],
            "variant": variant,
        }
        subject = offer.get("subject")
        body = offer.get("body")
        if mask_seeds:
            subject = _mask_seed_handles(subject, seed_handles)
            body = _mask_seed_handles(body, seed_handles)
        if subject is not None:
            entry["subject"] = subject
        entry["body"] = body
        if offer.get("char_count") is not None:
            entry["char_count"] = offer["char_count"]
        if variant in _OFFER_BODY_LENGTH_LIMITS:
            entry["limit"] = _OFFER_BODY_LENGTH_LIMITS[variant]
        if offer.get("attempts") is not None:
            entry["attempts"] = offer["attempts"]

        out.append(entry)
    return out


# --- Точка входа ---------------------------------------------------------------


def build(state_dir: Path, mask_seeds: bool) -> dict[str, Any]:
    report = _load_json(state_dir / "report.json")
    journal = _read_journal(state_dir / "journal.jsonl")
    seed_handles = _load_seed_handles(state_dir) if mask_seeds else []
    weights = _load_axis_weights()

    return {
        "meta": _build_meta(report, journal),
        "summary": _build_summary(report),
        "channels": _build_channels(report),
        "events": _build_events(journal, seed_handles, mask_seeds),
        "candidates": _build_candidates(report, state_dir, weights, seed_handles, mask_seeds),
        "offers": _build_offers(report, seed_handles, mask_seeds),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--state-dir",
        default=str(DEFAULT_STATE_DIR),
        help=f"Каталог состояния прогона (journal.jsonl, report.json, seed.json). По умолчанию {DEFAULT_STATE_DIR}",
    )
    parser.add_argument(
        "--out",
        default=str(DEFAULT_OUT),
        help=f"Куда записать итоговый JSON. По умолчанию {DEFAULT_OUT}",
    )
    parser.add_argument(
        "--mask-seeds",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Маскировать ники эталонов заказчика (--no-mask-seeds — выключить). Включено по умолчанию.",
    )
    args = parser.parse_args()

    state_dir = Path(args.state_dir)
    out_path = Path(args.out)

    data = build(state_dir, args.mask_seeds)

    # Санитайзинг — финальный проход по всему сериализованному тексту, а не
    # только по полям, которые скрипт сам заполнял (см. докстринг модуля).
    serialized = json.dumps(data, ensure_ascii=False, indent=2)
    serialized = _sanitize_global(serialized)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(serialized + "\n", encoding="utf-8")

    size_kb = out_path.stat().st_size / 1024
    print(
        f"build_replay: {out_path} — "
        f"событий {len(data['events'])}, "
        f"каналов {len(data['channels'])}, "
        f"кандидатов {len(data['candidates'])}, "
        f"писем {len(data['offers'])}, "
        f"размер {size_kb:.1f} КБ"
    )


if __name__ == "__main__":
    main()
