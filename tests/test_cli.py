"""Тесты команды `run`: сквозной прогон в сухом режиме, продолжение, отсутствие ключей.

Все тесты офлайн. Сухой прогон переводит процесс в режим фикстур (`USE_FIXTURES`),
поэтому окружение и кэш настроек восстанавливаются после каждого теста — иначе
режим протёк бы в соседние тесты.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from typer.testing import CliRunner

from blogger_scout import cli
from blogger_scout.config import get_settings

runner = CliRunner()

_STATE_KEYS = ("USE_FIXTURES", "IG_MIN_DELAY_SEC", "IG_MAX_DELAY_SEC", "GEMINI_API_KEY", "SEED_TABLE_URL")


@pytest.fixture(autouse=True)
def _isolate_settings():
    """Вернуть окружение и кэш настроек в исходное состояние после теста."""
    saved = {key: os.environ.get(key) for key in _STATE_KEYS}
    get_settings.cache_clear()
    yield
    for key, value in saved.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value
    get_settings.cache_clear()


def _dry_run(state: Path, *extra: str):
    return runner.invoke(cli.app, ["run", "--dry-run", "--state-dir", str(state), *extra])


def _report_json(state: Path) -> dict:
    return json.loads((state / "report.json").read_text(encoding="utf-8"))


def _steps(state: Path) -> dict[str, str]:
    return {step["name"]: step["status"] for step in _report_json(state)["steps"]}


# --- Сквозной прогон ------------------------------------------------------------


def test_dry_run_goes_through_the_whole_chain(tmp_path) -> None:
    """Главная проверка: цепочка сшита и доходит до отчёта без ключей и без сети."""
    result = _dry_run(tmp_path)

    assert result.exit_code == 0, result.output
    assert (tmp_path / "report.md").exists()
    assert (tmp_path / "report.json").exists()
    assert "report.md" in result.output  # путь к отчёту напечатан в конце

    payload = _report_json(tmp_path)
    assert payload["dry_run"] is True
    assert payload["errors"] == []

    statuses = _steps(tmp_path)
    assert statuses[cli._STEP_SEED] == "done"
    assert statuses[cli._STEP_PERSONA] == "done"
    assert statuses[cli._STEP_DISCOVERY] == "done"
    assert statuses[cli._STEP_SCORING] == "done"
    assert statuses[cli._STEP_OFFERS] == "done"


def test_dry_run_produces_all_four_candidate_outcomes(tmp_path) -> None:
    """Фикстуры подобраны так, что видны все четыре исхода проверки существования."""
    assert _dry_run(tmp_path).exit_code == 0

    payload = _report_json(tmp_path)
    statuses = {item["status"] for item in payload["candidates"]}

    assert statuses == {"confirmed", "unverified", "rejected", "filtered"}
    assert payload["discovery"]["confirmed"] >= 1


def test_dry_run_shows_code_corrections_over_model(tmp_path) -> None:
    """Правки кода поверх модели доходят до отчёта: и балл, и вердикт."""
    assert _dry_run(tmp_path).exit_code == 0

    payload = _report_json(tmp_path)
    scored = [item for item in payload["candidates"] if item.get("scoring")]
    assert scored, "в сухом прогоне никого не оценили"

    corrected = [item for item in scored if item["scoring"]["corrected"]]
    assert corrected, "правок кодом не зафиксировано — проверьте fixtures/dry_run/llm.json"

    for item in corrected:
        scoring = item["scoring"]
        assert scoring["model_total_score"] is not None
        assert scoring["model_verdict"] is not None
        assert scoring["violations"]

    text = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "## 6. Исправления кодом" in text
    assert "Код разошёлся с моделью" in text


def test_dry_run_writes_letters_to_disk_and_sends_nothing(tmp_path) -> None:
    assert _dry_run(tmp_path).exit_code == 0

    letters = sorted((tmp_path / "offers").glob("*.md"))
    assert letters, "черновики писем не сохранены"
    for letter in letters:
        text = letter.read_text(encoding="utf-8")
        assert "Не отправлено и не будет отправлено инструментом" in text

    report_text = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "Инструмент ничего не отправляет" in report_text
    assert "Статья 18 ФЗ «О рекламе»" in report_text


def test_cli_module_has_no_sending_machinery() -> None:
    """Ст. 18 ФЗ «О рекламе»: отправки в инструменте нет и не должно появиться."""
    source = Path(cli.__file__).read_text(encoding="utf-8")

    for forbidden in ("smtplib", "sendmail", "send_message", "sendMessage", "api.telegram.org", "aiosmtplib"):
        assert forbidden not in source, f"в cli.py появилась отправка: {forbidden}"


def test_letters_are_written_only_for_take_and_maybe(tmp_path) -> None:
    assert _dry_run(tmp_path).exit_code == 0

    payload = _report_json(tmp_path)
    for item in payload["candidates"]:
        offer = item.get("offer")
        if not offer or not offer.get("body"):
            continue
        assert item["scoring"]["verdict"] in {"take", "maybe"}


# --- Ограничение числа кандидатов -----------------------------------------------


def test_limit_is_passed_to_discovery(tmp_path) -> None:
    assert _dry_run(tmp_path, "--limit", "1").exit_code == 0

    payload = _report_json(tmp_path)
    assert payload["limit"] == 1
    assert payload["discovery"]["requested"] == 1
    scored = [item for item in payload["candidates"] if item.get("scoring")]
    assert len(scored) <= 1


def test_platforms_option_is_validated(tmp_path) -> None:
    result = _dry_run(tmp_path, "--platforms", "vkontakte")

    assert result.exit_code != 0
    assert "vkontakte" in result.output


def test_platforms_option_reaches_report(tmp_path) -> None:
    assert _dry_run(tmp_path, "--platforms", "instagram").exit_code == 0

    assert _report_json(tmp_path)["platforms"] == ["instagram"]


# --- Продолжение упавшего прогона -------------------------------------------------


def test_second_run_reuses_saved_state_instead_of_redoing_work(tmp_path) -> None:
    assert _dry_run(tmp_path).exit_code == 0
    assert (tmp_path / "seed.json").exists()
    assert (tmp_path / "persona.json").exists()
    assert (tmp_path / "discovery.json").exists()
    assert list((tmp_path / "scoring").glob("*.json"))

    assert _dry_run(tmp_path).exit_code == 0

    statuses = _steps(tmp_path)
    assert statuses[cli._STEP_SEED] == "reused"
    assert statuses[cli._STEP_PERSONA] == "reused"
    assert statuses[cli._STEP_DISCOVERY] == "reused"
    assert statuses[cli._STEP_SCORING] == "reused"
    assert _report_json(tmp_path)["persona"]["reused"] is True


def test_interrupted_run_continues_from_where_it_stopped(tmp_path) -> None:
    """Потеряна только оценка — таблица, портрет и кандидаты берутся из состояния."""
    assert _dry_run(tmp_path).exit_code == 0
    for path in (tmp_path / "scoring").glob("*.json"):
        path.unlink()

    assert _dry_run(tmp_path).exit_code == 0

    statuses = _steps(tmp_path)
    assert statuses[cli._STEP_SEED] == "reused"
    assert statuses[cli._STEP_DISCOVERY] == "reused"
    assert statuses[cli._STEP_SCORING] == "done"
    assert list((tmp_path / "scoring").glob("*.json"))


def test_broken_state_file_does_not_break_the_run(tmp_path) -> None:
    assert _dry_run(tmp_path).exit_code == 0
    (tmp_path / "discovery.json").write_text("{это не json", encoding="utf-8")

    result = _dry_run(tmp_path)

    assert result.exit_code == 0
    assert _steps(tmp_path)[cli._STEP_DISCOVERY] == "done"


def test_fresh_clears_saved_state(tmp_path) -> None:
    assert _dry_run(tmp_path).exit_code == 0

    assert _dry_run(tmp_path, "--fresh").exit_code == 0

    statuses = _steps(tmp_path)
    assert statuses[cli._STEP_SEED] == "done"
    assert statuses[cli._STEP_PERSONA] == "done"


def test_out_option_separates_report_from_state(tmp_path) -> None:
    state = tmp_path / "state"
    out = tmp_path / "отчёт"

    assert _dry_run(state, "--out", str(out)).exit_code == 0

    assert (out / "report.md").exists()
    assert not (state / "report.md").exists()
    assert (state / "seed.json").exists()


def test_dry_run_writes_a_journal_with_monotonic_timings(tmp_path) -> None:
    """journal.jsonl — сырой лог прогона с настоящими таймингами для веб-плеера."""
    assert _dry_run(tmp_path).exit_code == 0

    journal_path = tmp_path / "journal.jsonl"
    assert journal_path.exists()

    lines = journal_path.read_text(encoding="utf-8").splitlines()
    assert lines, "журнал пуст — за сквозной прогон должна была появиться хотя бы одна запись"

    previous_t = None
    for line in lines:
        record = json.loads(line)  # каждая строка — валидный самостоятельный JSON
        assert record.keys() >= {"t", "level", "logger", "msg"}
        assert isinstance(record["t"], (int, float))
        assert isinstance(record["level"], str)
        assert isinstance(record["logger"], str)
        assert isinstance(record["msg"], str)
        if previous_t is not None:
            assert record["t"] >= previous_t  # время внутри журнала не убывает
        previous_t = record["t"]


# --- Отсутствие ключей ------------------------------------------------------------


def test_missing_gemini_key_is_explained_without_traceback(tmp_path) -> None:
    os.environ["GEMINI_API_KEY"] = ""
    os.environ["USE_FIXTURES"] = "false"
    get_settings.cache_clear()

    result = runner.invoke(
        cli.app,
        ["run", "--state-dir", str(tmp_path), "--table", "fixtures/sheets/seed_table_traps.xlsx"],
    )

    assert result.exit_code == 1
    assert result.exception is None or isinstance(result.exception, SystemExit)
    assert "GEMINI_API_KEY" in result.output
    assert ".env" in result.output
    assert "--dry-run" in result.output
    assert "Traceback" not in result.output
    # До работы дело не дошло — состояние не засоряется недоделанным прогоном.
    assert not (tmp_path / "report.md").exists()


def test_missing_youtube_key_is_reported_when_youtube_requested(tmp_path) -> None:
    os.environ["GEMINI_API_KEY"] = "не-настоящий-ключ"
    os.environ["YOUTUBE_API_KEY"] = ""
    os.environ["USE_FIXTURES"] = "false"
    get_settings.cache_clear()
    try:
        result = runner.invoke(
            cli.app, ["run", "--state-dir", str(tmp_path), "--platforms", "youtube"]
        )
    finally:
        os.environ.pop("YOUTUBE_API_KEY", None)

    assert result.exit_code == 1
    assert "YOUTUBE_API_KEY" in result.output


def test_missing_table_is_explained_and_run_still_produces_report(tmp_path) -> None:
    """Нет таблицы — прогон не падает трассировкой, а объясняет и пишет отчёт."""
    os.environ["USE_FIXTURES"] = "true"
    os.environ["SEED_TABLE_URL"] = ""
    get_settings.cache_clear()

    result = runner.invoke(cli.app, ["run", "--state-dir", str(tmp_path)])

    assert result.exit_code == 1
    assert "--table" in result.output
    assert (tmp_path / "report.md").exists()
    payload = _report_json(tmp_path)
    assert payload["errors"] and "таблиц" in payload["errors"][0]


# --- Подставной клиент сухого прогона ----------------------------------------------


def test_dry_run_client_answers_by_prompt_and_handle() -> None:
    client = cli.DryRunClient.load()

    persona = client.run_prompt("01_persona", {})
    assert "common_denominator" in persona

    known = client.run_prompt("02_scoring", {"candidate": {"handle": "alina_na_wb"}})
    assert known["candidate_handle"] == "alina_na_wb"

    unknown = client.run_prompt("02_scoring", {"candidate": {"handle": "кого-нет-в-фикстуре"}})
    assert unknown["verdict"] == "reject"  # запись default


def test_dry_run_client_returns_retry_answer_for_second_offer_call() -> None:
    """Первый ответ — намеренно «грязный», повтор возвращает вычищенный."""
    client = cli.DryRunClient.load()

    first = client.run_prompt("03_offer", {"candidate": {"handle": "dasha_obzory_wb"}})
    second = client.generate_json("повтор", {}, cache_prefix="03_offer")

    assert first["body"] != second["body"]
    assert first["body"].count("!") > second["body"].count("!")


def test_dry_run_client_refuses_unknown_prompt() -> None:
    client = cli.DryRunClient.load()

    with pytest.raises(Exception):
        client.run_prompt("99_unknown", {})


# --- Мелочи, на которых легко ошибиться ---------------------------------------------


def test_duplicate_row_from_quarantine_does_not_drop_a_good_ref() -> None:
    """Строка-дубль в карантине — тот же профиль, что уже взят в работу: исключать нельзя."""
    from blogger_scout.sheets import QuarantinedRow, QuarantineReason, SeedTable
    from blogger_scout.models import Platform, ProfileRef

    ref = ProfileRef(platform=Platform.INSTAGRAM, handle="goodblogger", url="https://instagram.com/goodblogger")
    brand = ProfileRef(platform=Platform.INSTAGRAM, handle="nike", url="https://instagram.com/nike")
    seed = SeedTable(
        refs=[ref],
        quarantined=[
            QuarantinedRow(
                row=8,
                cell="B8",
                reason=QuarantineReason.DUPLICATE,
                detail="профиль instagram:goodblogger уже встречался выше",
                text="https://www.instagram.com/goodblogger",
                ref=ref,
            ),
            QuarantinedRow(
                row=2,
                cell="B2",
                reason=QuarantineReason.PLANTED_BRAND,
                detail="аккаунт глобального бренда",
                text="https://www.instagram.com/nike",
                ref=brand,
            ),
        ],
    )

    excluded = cli._quarantine_refs(seed)

    assert [item.handle for item in excluded] == ["nike"]


def test_offer_variant_follows_candidate_platform() -> None:
    from blogger_scout.models import Candidate, CandidateSource, Platform, ProfileRef

    def _candidate(platform: Platform, handle: str) -> Candidate:
        urls = {
            Platform.INSTAGRAM: f"https://instagram.com/{handle}",
            Platform.YOUTUBE: f"https://youtube.com/@{handle}",
            Platform.TELEGRAM: f"https://t.me/{handle}",
        }
        return Candidate(
            ref=ProfileRef(platform=platform, handle=handle, url=urls[platform]),
            source=CandidateSource.LLM_SEARCH,
            verified=True,
            profile=None,
            metrics=None,
            score=None,
            reasoning=None,
            rejected_reason=None,
        )

    assert cli._offer_variant(_candidate(Platform.INSTAGRAM, "a"), None) == "instagram_direct"
    assert cli._offer_variant(_candidate(Platform.TELEGRAM, "b"), None) == "telegram"
    assert cli._offer_variant(_candidate(Platform.YOUTUBE, "c"), None) == "email"
    assert cli._offer_variant(_candidate(Platform.INSTAGRAM, "a"), "email") == "email"


def test_candidate_variables_render_in_real_prompts_02_and_03(tmp_path) -> None:
    """Адаптер кандидата проверяется настоящими шаблонами промптов, а не только заглушкой.

    Сухой прогон подменяет клиент целиком и до рендера шаблона не доходит —
    значит, несовпадение имён полей в нём не всплывёт. Здесь переменные
    прогоняются через сами `prompts/02_scoring.md` и `prompts/03_offer.md`
    (офлайн, без модели).
    """
    from datetime import datetime, timezone

    from blogger_scout.llm import render_prompt
    from blogger_scout.models import (
        Candidate,
        CandidateSource,
        FetchStatus,
        Platform,
        Post,
        Profile,
        ProfileRef,
    )
    from blogger_scout.metrics import compute_metrics

    ref = ProfileRef(platform=Platform.INSTAGRAM, handle="alina_na_wb", url="https://instagram.com/alina_na_wb")
    profile = Profile(
        ref=ref,
        status=FetchStatus.OK,
        display_name="Алина",
        bio="обзоры товаров с маркетплейсов",
        followers=18400,
        following=420,
        posts_count=2,
        is_verified=False,
        is_business=False,
        external_url=None,
        avatar_url=None,
        numeric_id="1",
        posts=[
            Post(
                id="Cal0001",
                url="https://instagram.com/p/Cal0001",
                caption="распаковка посылки",
                likes=820,
                comments=45,
                views=None,
                published_at=datetime(2026, 7, 10, tzinfo=timezone.utc),
                is_video=True,
                duration_sec=48.0,
                is_short=True,
                thumbnail_url=None,
                video_url=None,
            )
        ],
        fetched_at=datetime(2026, 7, 28, tzinfo=timezone.utc),
        raw={},
        error=None,
    )
    candidate = Candidate(
        ref=ref,
        source=CandidateSource.LLM_SEARCH,
        verified=True,
        profile=profile,
        metrics=compute_metrics(profile),
        score=None,
        reasoning="распаковки с маркетплейса",
        rejected_reason=None,
    )

    variables = cli._candidate_variables(candidate)
    assert variables is not None and variables["handle"] == "alina_na_wb"

    persona_payload = json.loads((cli.DRY_RUN_LLM_FIXTURE).read_text(encoding="utf-8"))["persona"]

    scoring_text = render_prompt(
        "02_scoring",
        {"persona": persona_payload, "candidate": variables, "weights": {"visual": 0.25}},
    )
    assert "alina_na_wb" in scoring_text
    assert "Cal0001" in scoring_text

    offer_text = render_prompt(
        "03_offer",
        {
            "persona": persona_payload,
            "candidate": variables,
            "scoring": {"verdict": "take", "total_score": 78.0, "axes": {}, "observations": [], "red_flags": []},
            "platform_variant": "instagram_direct",
            "sender": None,
        },
    )
    assert "alina_na_wb" in offer_text
    assert "instagram_direct" in offer_text


# --- Поверхность командной строки ---------------------------------------------------


def _command_names() -> set[str]:
    """Команды так, как их видит пользователь, а не как объявлены функции."""
    import typer.main

    return set(typer.main.get_command(cli.app).commands)


def test_cli_exposes_only_working_commands() -> None:
    """Объявлена ровно та пара команд, которая действительно работает.

    Команда, которая есть в справке и падает при запуске, — худший вид
    документации: проверяющий верит справке.
    """
    assert _command_names() == {"run", "collect"}


@pytest.mark.parametrize("name", ["persona", "discover", "offers"])
def test_step_commands_are_absent_rather_than_broken(name: str) -> None:
    """Шаговых команд нет совсем: их работу делает `run`, второго входа быть не должно."""
    result = runner.invoke(cli.app, [name])

    assert result.exit_code != 0
    assert "No such command" in result.output
    assert "заглушка" not in result.output.lower()
    assert "Traceback" not in result.output


def test_root_help_says_that_run_does_the_whole_chain() -> None:
    result = runner.invoke(cli.app, ["--help"])

    assert result.exit_code == 0
    text = " ".join(result.output.split())  # rich переносит строки по ширине терминала
    assert "run" in text and "collect" in text
    assert "Отдельных команд на каждый шаг нет" in text
    assert "ничего и никому не отправляет" in text


def test_collect_promises_nothing_it_does_not_do(tmp_path) -> None:
    """`collect` читает таблицу — и говорит ровно это, без обещаний на будущее."""
    result = runner.invoke(cli.app, ["collect", "--table", str(cli.DRY_RUN_TABLE)])

    assert result.exit_code == 0, result.output
    text = " ".join(result.output.split())
    assert "заглушка" not in text.lower()
    assert "другим агентом" not in text
    assert "не реализован" not in text
    assert "blogger-scout run" in text  # куда идти за полными профилями


def test_dry_run_does_not_use_seed_table_url_from_env(tmp_path) -> None:
    """Сухой прогон обязан обходиться без сети: ссылка на Google Sheets не подставляется."""
    os.environ["SEED_TABLE_URL"] = "https://docs.google.com/spreadsheets/d/НЕ_ХОДИТЬ_В_СЕТЬ"
    get_settings.cache_clear()

    assert _dry_run(tmp_path).exit_code == 0

    assert _report_json(tmp_path)["table"].endswith("seed_table_traps.xlsx")
