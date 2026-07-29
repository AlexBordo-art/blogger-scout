"""CLI-обвязка blogger-scout (typer).

Команда `run` связывает готовые модули в один сквозной прогон:
таблица эталонов → портрет → поиск кандидатов → проверка существования →
оценка → черновики писем → отчёт. Логика шагов живёт в своих модулях, здесь
только их склейка, сохранение промежуточных результатов и разбор ошибок.

**Инструмент ничего не отправляет.** Письма только генерируются и ложатся на
диск рядом с отчётом. Ни почты, ни директа, ни API мессенджеров в этом файле
нет и быть не должно: статья 18 ФЗ «О рекламе» требует предварительного
согласия адресата, доказывать его обязан отправитель, поэтому решение об
отправке принимает человек (см. docs/automation.md).
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
from copy import deepcopy
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import typer
from rich.console import Console
from rich.table import Table

from .budget import ApifyBudget
from .cache import FixtureNotFoundError
from .config import Settings, get_settings
from .discovery import DEFAULT_LIMIT, DiscoveryError, DiscoveryResult, discover_candidates
from .journal import attach_journal
from .llm import GeminiClient, LLMError
from .logging_setup import setup_logging
from .models import Candidate, Persona, Platform, ProfileRef
from .offers import OfferError, generate_offer
from .persona import PersonaError, build_persona, load_persona
# Приватная, но единственная реализация адаптера «профиль -> переменная
# промпта»: промпты 02 и 03 прямо требуют структуру «один в один как
# reference_profiles промпта 01» (см. их шапки), а она собирается здесь —
# вместе с обеззараживанием био и подписей. Своя копия в cli.py разъехалась бы
# с оригиналом и потеряла бы защиту от внедрений в тексте автора.
from .persona import _profile_variables as _prompt_profile_variables
from .report import (
    CandidateReport,
    CandidateStatus,
    DiscoveryReport,
    OfferReport,
    PersonaReport,
    RunReport,
    ScoringReport,
    StepReport,
    StepStatus,
    save_report,
)
from .scoring import ScoringError, ScoringOutcome, score_candidate
from .sheets import QuarantineReason, SeedTable, SheetReadError, read_seed_sheet

app = typer.Typer(
    help=(
        "blogger-scout — подбор блогеров, похожих на эталонную выборку.\n\n"
        "Команд две. `run` делает всю работу одним прогоном: таблица эталонов → "
        "портрет → кандидаты → проверка существования → оценка → черновики писем → "
        "отчёт. `collect` только читает эталонную таблицу и модель не трогает.\n\n"
        "Отдельных команд на каждый шаг нет намеренно: шаги идут одним прогоном, "
        "промежуточные результаты ложатся в каталог состояния (--state-dir), и "
        "повторный `run` продолжает с места остановки, а не считает всё заново "
        "(--fresh — начать с нуля). Отдельный шаг — это `run` с уже готовым "
        "состоянием.\n\n"
        "Инструмент ничего и никому не отправляет: письма только сохраняются на диск, "
        "отправку выполняет человек (ст. 18 ФЗ «О рекламе»)."
    )
)
console = Console()

logger = logging.getLogger(__name__)

# Корень проекта — на три уровня выше этого файла (src/blogger_scout/cli.py).
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

#: Каталог промежуточных результатов по умолчанию. Лежит внутри cache/, который
#: уже исключён из git как «локальные данные рантайма».
DEFAULT_STATE_DIR = _PROJECT_ROOT / "cache" / "run"

#: Подставные ответы модели для сухого прогона. В боевом прогоне не читаются.
DRY_RUN_LLM_FIXTURE = _PROJECT_ROOT / "fixtures" / "dry_run" / "llm.json"

#: Таблица для сухого прогона, если `--table` не задан: та самая, где собраны
#: все ловушки из notes/ai_traps.md (подменённые ссылки, карантин, дубли).
DRY_RUN_TABLE = _PROJECT_ROOT / "fixtures" / "sheets" / "seed_table_traps.xlsx"

_STATE_SEED = "seed.json"
_STATE_PERSONA = "persona.json"
_STATE_DISCOVERY = "discovery.json"
_STATE_SCORING_DIR = "scoring"
_STATE_OFFERS_DIR = "offers"

#: Какой вариант письма писать для площадки кандидата (prompts/03_offer.md).
_OFFER_VARIANT_BY_PLATFORM: dict[Platform, str] = {
    Platform.INSTAGRAM: "instagram_direct",
    Platform.TELEGRAM: "telegram",
    Platform.YOUTUBE: "email",
}

#: Вердикты, для которых письмо вообще пишется (остальным — reject).
_OFFER_VERDICTS = {"take", "maybe"}

_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9_.-]+")

_STEP_SEED = "Чтение эталонной таблицы"
_STEP_PERSONA = "Портрет эталонного блогера"
_STEP_VIDEO = "Разбор роликов (video_analyzer)"
_STEP_DISCOVERY = "Поиск кандидатов и проверка существования"
_STEP_SCORING = "Оценка кандидатов"
_STEP_OFFERS = "Черновики писем"


# --- Сухой прогон -------------------------------------------------------------


class DryRunClient:
    """Подставной GeminiClient: ответы берутся из fixtures/dry_run/llm.json.

    Нужен ровно для одного: показать, что цепочка сшита и доходит до конца, не
    тратя ключи. Повторяет публичный интерфейс `GeminiClient` в той части,
    которой пользуются шаги пайплайна (`run_prompt`, `generate_json`), и
    различает вызовы так же, как их различает кэш: по имени промпта и по
    `cache_prefix`.

    Сеть не трогается вовсе: профили в этом режиме читаются коллекторами из
    `fixtures/` (`USE_FIXTURES=true`, см. `_enable_dry_run_env`).
    """

    def __init__(self, data: dict[str, Any]) -> None:
        self._data = data
        self._last_offer_handle: str | None = None
        self.calls: list[str] = []

    @classmethod
    def load(cls, path: str | Path | None = None) -> "DryRunClient":
        file_path = Path(path or DRY_RUN_LLM_FIXTURE)
        if not file_path.exists():
            raise typer.BadParameter(
                f"Не найден файл подставных ответов для сухого прогона: {file_path}"
            )
        return cls(json.loads(file_path.read_text(encoding="utf-8")))

    # --- Интерфейс GeminiClient ---------------------------------------------

    def run_prompt(
        self,
        prompt_name: str,
        variables: dict[str, Any] | None = None,
        *,
        images: Sequence[Any] | None = None,
        temperature: float | None = None,
        cache_key: str | None = None,
        use_cache: bool = True,
    ) -> dict:
        self.calls.append(prompt_name)
        variables = variables or {}

        if "persona" in prompt_name:
            return deepcopy(self._section("persona"))

        handle = self._handle(variables)
        if "scoring" in prompt_name:
            return deepcopy(self._by_handle("scoring", handle))
        if "offer" in prompt_name:
            self._last_offer_handle = handle
            offers = self._section("offer")
            # Первая попытка может быть намеренно «грязной»: так сухой прогон
            # показывает и повторный вызов после проверки кода.
            first_try = offers.get(f"{handle}_first_try")
            if first_try is not None:
                return deepcopy(first_try)
            return deepcopy(self._by_handle("offer", handle))

        raise typer.BadParameter(
            f"Сухой прогон не знает промпта {prompt_name!r} — добавьте ответ в {DRY_RUN_LLM_FIXTURE.name}"
        )

    def generate_json(
        self,
        prompt: str,
        schema: dict,
        *,
        images: Sequence[Any] | None = None,
        temperature: float | None = None,
        cache_key: str | None = None,
        cache_prefix: str = "json",
        use_cache: bool = True,
    ) -> dict:
        self.calls.append(cache_prefix)

        if cache_prefix == "keywords":
            # Единственный вызов модели в шаге поиска: она называет слова, а не
            # аккаунты. Ники сухого прогона приходят из записанных ответов
            # акторов (fixtures/dry_run/discovery_channels.json).
            return deepcopy(self._section("keywords"))
        if cache_prefix == "discovery":
            # Раздел оставлен для совместимости со старыми файлами состояния:
            # поиск через модель выведен из употребления.
            return deepcopy(self._section("discovery"))
        if "offer" in cache_prefix:
            # Повторный вызов промпта 03 после независимой проверки кода.
            return deepcopy(self._by_handle("offer", self._last_offer_handle))

        raise typer.BadParameter(
            f"Сухой прогон не знает вызова с cache_prefix={cache_prefix!r} — "
            f"добавьте ответ в {DRY_RUN_LLM_FIXTURE.name}"
        )

    def generate_text(self, prompt: str, **kwargs: Any) -> str:
        raise typer.BadParameter("Сухой прогон не поддерживает свободный текст без схемы.")

    # --- Внутреннее ----------------------------------------------------------

    @staticmethod
    def _handle(variables: dict[str, Any]) -> str | None:
        candidate = variables.get("candidate")
        if isinstance(candidate, dict):
            handle = candidate.get("handle")
            if isinstance(handle, str):
                return handle
        return None

    def _section(self, name: str) -> dict:
        section = self._data.get(name)
        if not isinstance(section, dict):
            raise typer.BadParameter(
                f"В {DRY_RUN_LLM_FIXTURE.name} нет раздела {name!r} — сухой прогон неполон."
            )
        return section

    def _by_handle(self, name: str, handle: str | None) -> dict:
        section = self._section(name)
        if handle is not None and handle in section:
            return section[handle]
        default = section.get("default")
        if default is None:
            raise typer.BadParameter(
                f"В {DRY_RUN_LLM_FIXTURE.name}, раздел {name!r}: нет ни записи для {handle!r}, "
                "ни записи 'default'."
            )
        return default


def _enable_dry_run_env() -> Settings:
    """Перевести весь процесс в режим фикстур: без сети и без пауз между запросами.

    Коллекторы создаются фабрикой `get_collector()` без параметров и читают
    настройки сами, поэтому режим включается через окружение, а не аргументом:
    иначе половина цепочки всё равно пошла бы в сеть. Паузы `verify_candidates`
    обнуляются — в сухом прогоне ждать нечего и некого.
    """
    os.environ["USE_FIXTURES"] = "true"
    os.environ["IG_MIN_DELAY_SEC"] = "0"
    os.environ["IG_MAX_DELAY_SEC"] = "0"
    get_settings.cache_clear()
    return get_settings()


# --- Журнал предупреждений ----------------------------------------------------


class _WarningCollector(logging.Handler):
    """Собирает предупреждения модулей во время прогона — они уходят в отчёт."""

    def __init__(self, limit: int = 200) -> None:
        super().__init__(level=logging.WARNING)
        self.messages: list[str] = []
        self._limit = limit

    def emit(self, record: logging.LogRecord) -> None:
        if len(self.messages) >= self._limit:
            return
        try:
            self.messages.append(f"{record.name}: {record.getMessage()}")
        except Exception:  # noqa: BLE001 — сбор предупреждений не должен ронять прогон
            pass


# --- Состояние на диске -------------------------------------------------------


def _safe_name(value: str) -> str:
    return _SAFE_NAME_RE.sub("_", value.strip()) or "_"


def _candidate_key(candidate: Candidate) -> str:
    return f"{candidate.ref.platform.value}/{candidate.ref.handle}"


def _candidate_variables(candidate: Candidate) -> dict[str, Any] | None:
    """Кандидат в виде переменной `candidate` промптов 02 и 03.

    Возвращает None, если профиля нет: подтверждённый кандидат без профиля —
    это рассинхронизация с discovery, и лучше честно пропустить его, чем
    показать модели пустую карточку.
    """
    if candidate.profile is None:
        return None
    return _prompt_profile_variables(candidate.profile, candidate.metrics)


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _clear_state(state_dir: Path) -> None:
    """Удалить сохранённое состояние прошлого прогона (`--fresh`)."""
    for name in (_STATE_SEED, _STATE_PERSONA, _STATE_DISCOVERY):
        (state_dir / name).unlink(missing_ok=True)
    for name in (_STATE_SCORING_DIR, _STATE_OFFERS_DIR):
        target = state_dir / name
        if target.is_dir():
            shutil.rmtree(target)


# --- Мелкие помощники шагов ---------------------------------------------------


def _step(report: RunReport, name: str, status: StepStatus, detail: str | None = None) -> None:
    report.steps.append(StepReport(name=name, status=status, detail=detail))


def _fail_step(report: RunReport, name: str, message: str) -> None:
    report.errors.append(f"{name}: {message}")
    _step(report, name, StepStatus.FAILED, message)
    # markup=False: в тексте ошибки может быть [что угодно в квадратных скобках].
    console.print(f"Шаг не выполнен — {name}: {message}", markup=False, style="red")


def _parse_platforms(raw: str | None) -> list[Platform] | None:
    if not raw:
        return None
    values = [item.strip().lower() for item in raw.split(",") if item.strip()]
    if not values:
        return None
    allowed = [platform.value for platform in Platform]
    result: list[Platform] = []
    for value in values:
        if value not in allowed:
            raise typer.BadParameter(
                f"Неизвестная площадка {value!r}. Допустимые: {', '.join(allowed)}."
            )
        platform = Platform(value)
        if platform not in result:
            result.append(platform)
    return result


def _missing_credentials(settings: Settings, platforms: Sequence[Platform] | None) -> str | None:
    """Проверить ключи ДО первого шага и вернуть текст объяснения, если их нет.

    Возвращает готовое сообщение для человека, а не бросает исключение: падение
    трассировкой на середине прогона — худший способ сообщить, что не заполнен
    .env.
    """
    if settings.use_fixtures:
        return None

    problems: list[str] = []
    if not settings.gemini_api_key:
        problems.append(
            "GEMINI_API_KEY — без него не построить портрет, не найти кандидатов, "
            "не оценить их и не написать письма"
        )
    if platforms is not None and Platform.YOUTUBE in platforms and not settings.youtube_api_key:
        problems.append("YOUTUBE_API_KEY — без него не проверить существование каналов YouTube")

    if not problems:
        return None

    return (
        "Не заданы ключи для боевого прогона:\n"
        + "\n".join(f"  • {item}" for item in problems)
        + f"\n\nЗаполните их в .env (образец — {_PROJECT_ROOT / '.env.example'}) "
        "или запустите сухой прогон:\n"
        "  uv run blogger-scout run --dry-run"
    )


def _resolve_table(table: str | None, settings: Settings, dry_run: bool) -> str | None:
    """Какую таблицу читать: явный `--table`, иначе фикстура (сухой прогон) или .env.

    В сухом прогоне SEED_TABLE_URL намеренно НЕ подставляется: это ссылка на
    Google Sheets, а чтение по ней — сетевой запрос. Сухой прогон обязан
    обходиться без сети, поэтому по умолчанию берётся локальная таблица-фикстура
    со всеми ловушками из notes/ai_traps.md. Явный `--table` уважается всегда —
    это осознанный выбор человека.
    """
    if table:
        return table
    if dry_run:
        return str(DRY_RUN_TABLE)
    return settings.seed_table_url


def _quarantine_refs(seed: SeedTable) -> list[ProfileRef]:
    """Что из карантина таблицы передать в `build_persona` как исключения.

    Строки с причиной `duplicate` в карантин портрета НЕ уходят: это тот же
    профиль, который уже взят в работу выше (`SeedTable.refs`), и исключение по
    нему выбросило бы законный эталон. То же правило страхует и остальные
    причины: ссылка, попавшая в `refs`, из выборки не выбрасывается.
    """
    kept = {(ref.platform.value, ref.handle.lower()) for ref in seed.refs}
    result: list[ProfileRef] = []
    for row in seed.quarantined:
        if row.ref is None:
            continue
        if row.reason is QuarantineReason.DUPLICATE:
            continue
        if (row.ref.platform.value, row.ref.handle.lower()) in kept:
            continue
        result.append(row.ref)
    return result


def _offer_variant(candidate: Candidate, override: str | None) -> str:
    if override:
        return override
    return _OFFER_VARIANT_BY_PLATFORM.get(candidate.ref.platform, "email")


def _write_offer_letter(path: Path, key: str, report: OfferReport) -> None:
    """Положить черновик письма отдельным файлом — читать его будет человек."""
    lines = [
        f"# Черновик письма: {key}",
        "",
        "**Не отправлено и не будет отправлено инструментом.** Решение об отправке "
        "принимает человек (ст. 18 ФЗ «О рекламе»).",
        "",
        f"- Площадка письма: {report.platform_variant}",
        f"- Тема: {report.subject or '—'}",
        f"- Длина, знаков: {report.char_count}",
        f"- Вызовов модели: {report.attempts}",
        f"- Замечания проверки кода: {'; '.join(report.violations) or 'нет'}",
        "",
        "---",
        "",
        report.body or "",
        "",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def _print_summary(report: RunReport) -> None:
    table = Table(title="Итог прогона")
    table.add_column("Показатель")
    table.add_column("Значение", justify="right")

    table.add_row("Шагов выполнено", str(sum(1 for s in report.steps if s.status is StepStatus.DONE)))
    table.add_row("Шагов из состояния", str(sum(1 for s in report.steps if s.status is StepStatus.REUSED)))
    table.add_row("Шагов упало", str(sum(1 for s in report.steps if s.status is StepStatus.FAILED)))
    table.add_row("Кандидатов подтверждено", str(len(report.by_status(CandidateStatus.CONFIRMED))))
    table.add_row("Проверить не удалось", str(len(report.by_status(CandidateStatus.UNVERIFIED))))
    table.add_row("Не существует", str(len(report.by_status(CandidateStatus.REJECTED))))
    table.add_row("Отсеяно по портрету", str(len(report.by_status(CandidateStatus.FILTERED))))
    table.add_row("Оценено", str(len(report.scored)))
    table.add_row("Правок кодом поверх модели", str(len(report.corrected)))
    table.add_row("Черновиков писем", str(len(report.with_offers)))
    console.print(table)


# --- Шаги прогона -------------------------------------------------------------


def _step_seed(
    report: RunReport, state_dir: Path, source: str | None, *, resume: bool
) -> SeedTable | None:
    path = state_dir / _STATE_SEED

    if resume and path.exists():
        try:
            seed = SeedTable.model_validate(_read_json(path))
        except Exception as exc:  # noqa: BLE001 — битое состояние не должно ронять прогон
            logger.warning("Состояние %s не прочиталось (%s) — шаг выполняется заново", path, exc)
        else:
            _step(report, _STEP_SEED, StepStatus.REUSED, f"из {path}")
            report.seed = seed
            return seed

    if not source:
        _fail_step(
            report,
            _STEP_SEED,
            "не указана эталонная таблица: передайте --table либо заполните SEED_TABLE_URL в .env",
        )
        return None

    try:
        seed = read_seed_sheet(source)
    except SheetReadError as exc:
        _fail_step(report, _STEP_SEED, str(exc))
        return None

    _write_json(path, seed.model_dump(mode="json"))
    report.seed = seed
    _step(
        report,
        _STEP_SEED,
        StepStatus.DONE,
        f"эталонов {len(seed.refs)}, в карантине {len(seed.quarantined)}, "
        f"расхождений ссылок {len(seed.mismatches)}",
    )
    return seed


def _step_persona(
    report: RunReport,
    state_dir: Path,
    seed: SeedTable,
    *,
    brand_hint: str | None,
    client: Any,
    settings: Settings,
    resume: bool,
) -> Persona | None:
    path = state_dir / _STATE_PERSONA

    if resume and path.exists():
        try:
            persona = load_persona(path)
        except PersonaError as exc:
            logger.warning("Портрет %s не прочитался (%s) — шаг выполняется заново", path, exc)
        else:
            _step(report, _STEP_PERSONA, StepStatus.REUSED, f"из {path}")
            report.persona = PersonaReport.from_persona(persona, path=path, reused=True)
            return persona

    if not seed.refs:
        _fail_step(report, _STEP_PERSONA, "в таблице не распознано ни одной ссылки на профиль")
        return None

    quarantine = _quarantine_refs(seed)
    try:
        persona = build_persona(
            refs=seed.refs,
            brand_hint=brand_hint,
            quarantine=quarantine,
            output_path=path,
            client=client,
            settings=settings,
        )
    except (PersonaError, LLMError, FixtureNotFoundError) as exc:
        _fail_step(report, _STEP_PERSONA, str(exc))
        return None

    report.persona = PersonaReport.from_persona(persona, path=path, reused=False)
    _step(report, _STEP_PERSONA, StepStatus.DONE, f"портрет сохранён в {path}")
    return persona


def _step_discovery(
    report: RunReport,
    state_dir: Path,
    persona: Persona,
    seed: SeedTable,
    *,
    limit: int,
    platforms: Sequence[Platform] | None,
    client: Any,
    settings: Settings,
    resume: bool,
    budget: ApifyBudget | None = None,
) -> DiscoveryResult | None:
    path = state_dir / _STATE_DISCOVERY
    result: DiscoveryResult | None = None

    if resume and path.exists():
        try:
            result = DiscoveryResult.model_validate(_read_json(path))
        except Exception as exc:  # noqa: BLE001 — битое состояние не должно ронять прогон
            logger.warning("Состояние %s не прочиталось (%s) — шаг выполняется заново", path, exc)
            result = None
        else:
            _step(report, _STEP_DISCOVERY, StepStatus.REUSED, f"из {path}")

    if result is None:
        try:
            result = discover_candidates(
                persona,
                limit=limit,
                platforms=platforms,
                known=seed.refs,
                client=client,
                settings=settings,
                budget=budget,
                # Бесплатный канал «похожие профили» перечитывает кэш эталонов —
                # сети и денег не стоит.
                seed_profiles=[
                    ref.handle for ref in seed.refs if ref.platform is Platform.INSTAGRAM
                ],
            )
        except (DiscoveryError, LLMError, FixtureNotFoundError) as exc:
            _fail_step(report, _STEP_DISCOVERY, str(exc))
            return None

        _write_json(path, result.model_dump(mode="json"))
        channels_note = ", ".join(f"{run.name}={run.status}" for run in result.channels)
        _step(
            report,
            _STEP_DISCOVERY,
            StepStatus.DONE,
            f"подтверждено {len(result.confirmed)} из {result.requested} за {result.rounds} заход(ов); "
            f"не существует {len(result.rejected)}, проверить не удалось {len(result.unverified)}, "
            f"отсеяно по портрету {len(result.filtered)}"
            + (f"; каналы: {channels_note}" if channels_note else "")
            + (
                f"; Apify: вызовов {result.budget.calls}, результатов {result.budget.items}, "
                f"${result.budget.cost_usd:.4f}"
                if result.budget is not None
                else ""
            ),
        )

    report.discovery = DiscoveryReport.from_result(result)
    for status, group in (
        (CandidateStatus.CONFIRMED, result.confirmed),
        (CandidateStatus.UNVERIFIED, result.unverified),
        (CandidateStatus.REJECTED, result.rejected),
        (CandidateStatus.FILTERED, result.filtered),
    ):
        report.candidates.extend(CandidateReport.from_candidate(item, status) for item in group)

    return result


def _step_scoring(
    report: RunReport,
    state_dir: Path,
    candidates: Sequence[Candidate],
    persona_vars: dict[str, Any],
    *,
    client: Any,
    settings: Settings,
    resume: bool,
) -> dict[str, ScoringOutcome]:
    """Оценить подтверждённых кандидатов: один вызов модели на одного кандидата."""
    outcomes: dict[str, ScoringOutcome] = {}
    by_key = {item.key: item for item in report.candidates}
    reused = 0
    failed = 0

    if not candidates:
        _step(report, _STEP_SCORING, StepStatus.SKIPPED, "подтверждённых кандидатов нет")
        return outcomes

    for candidate in candidates:
        key = _candidate_key(candidate)
        target = by_key.get(key)
        path = state_dir / _STATE_SCORING_DIR / f"{_safe_name(key)}.json"
        outcome: ScoringOutcome | None = None

        if resume and path.exists():
            try:
                outcome = ScoringOutcome.model_validate(_read_json(path))
            except Exception as exc:  # noqa: BLE001
                logger.warning("Оценка %s не прочиталась (%s) — считаем заново", path, exc)
                outcome = None
            else:
                reused += 1

        if outcome is None:
            variables = _candidate_variables(candidate)
            if variables is None:
                failed += 1
                if target is not None:
                    target.scoring = ScoringReport.failed(
                        "профиль кандидата не собран — оценивать нечего"
                    )
                continue
            try:
                outcome = score_candidate(
                    variables,
                    persona_vars,
                    client=client,
                    settings=settings,
                )
            except (ScoringError, LLMError, FixtureNotFoundError) as exc:
                failed += 1
                logger.warning("Кандидат %s не оценён: %s", key, exc)
                if target is not None:
                    target.scoring = ScoringReport.failed(str(exc))
                continue
            _write_json(path, outcome.model_dump(mode="json"))

        outcomes[key] = outcome
        if target is not None:
            target.scoring = ScoringReport.from_outcome(outcome)

    corrected = sum(1 for item in outcomes.values() if item.corrected)
    _step(
        report,
        _STEP_SCORING,
        StepStatus.REUSED if reused == len(candidates) and reused else StepStatus.DONE,
        f"оценено {len(outcomes)} из {len(candidates)}"
        + (f", взято из состояния {reused}" if reused else "")
        + (f", не удалось {failed}" if failed else "")
        + f"; правок кодом {corrected}",
    )
    return outcomes


def _step_offers(
    report: RunReport,
    state_dir: Path,
    candidates: Sequence[Candidate],
    outcomes: dict[str, ScoringOutcome],
    persona_vars: dict[str, Any],
    *,
    variant_override: str | None,
    client: Any,
    settings: Settings,
    resume: bool,
) -> None:
    """Написать черновики писем для вердиктов take/maybe. Ничего не отправляет."""
    by_key = {item.key: item for item in report.candidates}
    written = 0
    reused = 0
    failed = 0
    skipped = 0

    if not candidates:
        _step(report, _STEP_OFFERS, StepStatus.SKIPPED, "оценённых кандидатов нет")
        return

    for candidate in candidates:
        key = _candidate_key(candidate)
        target = by_key.get(key)
        outcome = outcomes.get(key)
        if target is None or outcome is None:
            continue

        verdict = outcome.scoring.verdict.value
        if verdict not in _OFFER_VERDICTS:
            skipped += 1
            target.offer = OfferReport.skipped(
                f"вердикт {verdict} — письмо для отказа не пишется (prompts/03_offer.md)"
            )
            continue

        path = state_dir / _STATE_OFFERS_DIR / f"{_safe_name(key)}.json"
        offer_report: OfferReport | None = None

        if resume and path.exists():
            try:
                offer_report = OfferReport.model_validate(_read_json(path))
            except Exception as exc:  # noqa: BLE001
                logger.warning("Письмо %s не прочиталось (%s) — пишем заново", path, exc)
                offer_report = None
            else:
                reused += 1

        if offer_report is None:
            variables = _candidate_variables(candidate)
            if variables is None:
                skipped += 1
                target.offer = OfferReport.skipped("профиль кандидата не собран — письмо не на чем строить")
                continue
            try:
                offer_outcome = generate_offer(
                    variables,
                    persona_vars,
                    outcome.scoring.model_dump(mode="json"),
                    _offer_variant(candidate, variant_override),
                    client=client,
                    settings=settings,
                )
            except (OfferError, LLMError, FixtureNotFoundError) as exc:
                failed += 1
                logger.warning("Письмо для %s не написано: %s", key, exc)
                target.offer = OfferReport.failed(str(exc))
                continue
            offer_report = OfferReport.from_outcome(offer_outcome)
            _write_json(path, offer_report.model_dump(mode="json"))
            written += 1

        target.offer = offer_report
        _write_offer_letter(state_dir / _STATE_OFFERS_DIR / f"{_safe_name(key)}.md", key, offer_report)

    _step(
        report,
        _STEP_OFFERS,
        StepStatus.REUSED if reused and not written else StepStatus.DONE,
        f"написано {written}"
        + (f", взято из состояния {reused}" if reused else "")
        + (f", пропущено по вердикту {skipped}" if skipped else "")
        + (f", не удалось {failed}" if failed else "")
        + "; НИ ОДНО не отправлено — только сохранено на диск",
    )


# --- Команды ------------------------------------------------------------------


@app.callback()
def main() -> None:
    """Общая инициализация (логирование) перед выполнением любой команды."""
    setup_logging()


@app.command()
def run(
    table: str = typer.Option(
        None, "--table", help="Ссылка на Google Sheets или путь к CSV/XLSX с эталонными блогерами."
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Сухой прогон: без обращений к модели и без сети — ответы из fixtures/dry_run/llm.json, "
        "профили из fixtures/. Нужен, чтобы проверить целостность цепочки, не тратя ключи.",
    ),
    limit: int = typer.Option(
        DEFAULT_LIMIT, "--limit", min=1, help="Сколько подтверждённых кандидатов набирать (прогон дорогой)."
    ),
    platforms: str = typer.Option(
        None, "--platforms", help="Площадки через запятую: instagram,youtube,telegram. По умолчанию — из портрета."
    ),
    state_dir: str = typer.Option(
        None,
        "--state-dir",
        help=f"Куда складывать промежуточные результаты, чтобы упавший прогон продолжался. "
        f"По умолчанию {DEFAULT_STATE_DIR}.",
    ),
    out: str = typer.Option(None, "--out", help="Каталог для отчёта. По умолчанию — каталог состояния."),
    fresh: bool = typer.Option(
        False, "--fresh", help="Не продолжать прошлый прогон: удалить сохранённое состояние и начать с нуля."
    ),
    brand_hint: str = typer.Option(
        None, "--brand-hint", help="Что заказчик сообщил о бренде — уходит в промпт портрета."
    ),
    offer_variant: str = typer.Option(
        None,
        "--offer-variant",
        help="Принудительный вариант письма: instagram_direct | email | telegram. "
        "По умолчанию выбирается по площадке кандидата.",
    ),
    no_apify: bool = typer.Option(
        False,
        "--no-apify",
        help="Не тратить Apify: платные каналы поиска не запускаются. Остаются бесплатные "
        "(похожие профили из кэша) и уже сохранённое состояние прошлого прогона.",
    ),
    max_apify_items: int = typer.Option(
        None,
        "--max-apify-items",
        min=0,
        help="Потолок оплачиваемых результатов Apify на прогон (по умолчанию APIFY_MAX_ITEMS).",
    ),
) -> None:
    """Сквозной прогон: таблица → портрет → кандидаты → проверка → оценка → письма → отчёт.

    Письма только сохраняются на диск. Инструмент ничего и никому не отправляет —
    ни почтой, ни в директ, ни через API мессенджеров (ст. 18 ФЗ «О рекламе»).
    """
    started_at = datetime.now()
    target_platforms = _parse_platforms(platforms)

    state_path = Path(state_dir) if state_dir else DEFAULT_STATE_DIR
    out_path = Path(out) if out else state_path
    state_path.mkdir(parents=True, exist_ok=True)

    if fresh:
        _clear_state(state_path)
    resume = not fresh

    if dry_run:
        settings = _enable_dry_run_env()
        client: Any = DryRunClient.load()
        console.print(
            "[yellow]Сухой прогон: обращений к модели нет, профили читаются из fixtures/. "
            "Цифры такого прогона — не результат работы по реальным данным.[/yellow]"
        )
    else:
        settings = get_settings()
        problem = _missing_credentials(settings, target_platforms)
        if problem:
            console.print(problem, markup=False, style="red")
            raise typer.Exit(code=1)
        client = GeminiClient(settings)

    # Потолки платных вызовов Apify: флаги командной строки перекрывают .env.
    # --no-apify гасит токен — платные каналы уходят в skipped с честной
    # причиной, бесплатные продолжают работать.
    if max_apify_items is not None:
        settings = replace(settings, apify_max_items=max_apify_items)
    if no_apify:
        settings = replace(settings, apify_token=None)
        console.print("[yellow]--no-apify: платные каналы поиска не запускаются.[/yellow]")
    budget = ApifyBudget.from_settings(settings)

    source = _resolve_table(table, settings, dry_run)

    report = RunReport(
        started_at=started_at,
        dry_run=dry_run,
        limit=limit,
        table=source,
        platforms=[platform.value for platform in target_platforms] if target_platforms else [],
        state_dir=str(state_path),
    )

    collector = _WarningCollector()
    package_logger = logging.getLogger(__package__ or "blogger_scout")
    package_logger.addHandler(collector)

    # Машинный журнал прогона — реальные тайминги шагов для проигрывания на
    # веб-странице. Чисто аддитивный слой поверх логов, подключается и
    # снимается по тому же принципу, что и _WarningCollector.
    journal = attach_journal(state_path / "journal.jsonl")

    try:
        seed = _step_seed(report, state_path, source, resume=resume)

        persona: Persona | None = None
        if seed is not None:
            persona = _step_persona(
                report,
                state_path,
                seed,
                brand_hint=brand_hint,
                client=client,
                settings=settings,
                resume=resume,
            )
        else:
            _step(report, _STEP_PERSONA, StepStatus.SKIPPED, "таблица не прочитана — портрет строить не на чем")

        _step(
            report,
            _STEP_VIDEO,
            StepStatus.SKIPPED,
            "разбор кадров роликов в сквозной прогон не входит: он требует yt-dlp и ffmpeg "
            "и стоит отдельного запуска (video_analyzer.analyze_video)",
        )

        discovery: DiscoveryResult | None = None
        if seed is not None and persona is not None:
            discovery = _step_discovery(
                report,
                state_path,
                persona,
                seed,
                limit=limit,
                platforms=target_platforms,
                client=client,
                settings=settings,
                resume=resume,
                budget=budget,
            )
        else:
            _step(report, _STEP_DISCOVERY, StepStatus.SKIPPED, "портрета нет — искать не по чему")

        if persona is not None and discovery is not None:
            persona_vars = persona.model_dump(mode="json")
            confirmed = list(discovery.confirmed)[:limit]
            outcomes = _step_scoring(
                report,
                state_path,
                confirmed,
                persona_vars,
                client=client,
                settings=settings,
                resume=resume,
            )
            _step_offers(
                report,
                state_path,
                confirmed,
                outcomes,
                persona_vars,
                variant_override=offer_variant,
                client=client,
                settings=settings,
                resume=resume,
            )
        else:
            _step(report, _STEP_SCORING, StepStatus.SKIPPED, "предыдущие шаги не дали кандидатов")
            _step(report, _STEP_OFFERS, StepStatus.SKIPPED, "оценивать было некого")
    finally:
        package_logger.removeHandler(collector)
        logging.getLogger().removeHandler(journal)
        journal.close()

    report.finished_at = datetime.now()
    report.warnings = collector.messages

    paths = save_report(report, out_path)

    _print_summary(report)
    console.print(
        "[dim]Письма сохранены на диск и никому не отправлены — отправку выполняет человек "
        "(ст. 18 ФЗ «О рекламе»).[/dim]"
    )
    console.print(f"Отчёт: {paths.markdown}", markup=False)
    console.print(f"Он же машинно: {paths.json}", markup=False)

    if any(step.status is StepStatus.FAILED for step in report.steps):
        raise typer.Exit(code=1)


@app.command()
def collect(
    table: str = typer.Option(..., "--table", help="Ссылка на Google Sheets или путь к CSV с эталонными блогерами."),
) -> None:
    """Прочитать эталонную таблицу: показать эталоны, расхождения и карантин."""
    try:
        seed = read_seed_sheet(table)
    except SheetReadError as exc:
        console.print(f"[red]Ошибка чтения таблицы: {exc}[/red]")
        raise typer.Exit(code=1) from exc

    console.print(
        f"[dim]Лист {seed.sheet_name!r}: строк с данными {seed.data_rows}"
        + (f", прочие листы: {', '.join(seed.other_sheets)}" if seed.other_sheets else "")
        + "[/dim]"
    )
    for warning in seed.warnings:
        console.print(f"[yellow]! {warning}[/yellow]")

    if seed.mismatches:
        mismatch_table = Table(
            title=f"Текст ячейки расходится с гиперссылкой: {len(seed.mismatches)} "
            "(в работу взят ник из гиперссылки)"
        )
        mismatch_table.add_column("Строка")
        mismatch_table.add_column("Ник из текста")
        mismatch_table.add_column("Ник из гиперссылки")
        for mismatch in seed.mismatches:
            mismatch_table.add_row(
                f"{mismatch.row} ({mismatch.cell})",
                mismatch.text_handle or "[dim]не распознан[/dim]",
                mismatch.link_handle,
            )
        console.print(mismatch_table)

    if seed.quarantined:
        quarantine_table = Table(title=f"В карантине: {len(seed.quarantined)}")
        quarantine_table.add_column("Строка")
        quarantine_table.add_column("Причина")
        quarantine_table.add_column("Что именно")
        for dropped in seed.quarantined:
            quarantine_table.add_row(f"{dropped.row} ({dropped.cell})", dropped.reason.value, dropped.detail)
        console.print(quarantine_table)

    if not seed.refs:
        console.print("[yellow]В таблице не распознано ни одной ссылки на профиль.[/yellow]")
        raise typer.Exit(code=0)

    result_table = Table(title=f"Чистых эталонов: {len(seed.refs)}")
    result_table.add_column("Платформа")
    result_table.add_column("Handle")
    result_table.add_column("URL")

    for ref in seed.refs:
        result_table.add_row(ref.platform.value, ref.handle, ref.url)

    console.print(result_table)
    console.print(
        "[dim]collect только читает таблицу: профили площадок здесь не запрашиваются. "
        "Их собирают шаги портрета и поиска — uv run blogger-scout run.[/dim]"
    )


# Команд на отдельные шаги (portrait / discovery / offers) здесь нет и заводить их
# не нужно: каждый шаг уже вызывается из `run`, сохраняет свой результат в каталог
# состояния и при повторном запуске берётся оттуда. Отдельная команда была бы
# вторым входом в ту же логику — и первым местом, где эти два входа разъедутся.


if __name__ == "__main__":
    app()
