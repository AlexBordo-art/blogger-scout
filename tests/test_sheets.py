"""Тесты чтения эталонной таблицы и распознавания ссылок на профили.

Сеть не нужна: чтение проверяется на фикстуре
`fixtures/sheets/seed_table_traps.xlsx`, где собраны все ловушки из
`notes/ai_traps.md`. Устройство фикстуры (лист «Эталоны», столбцы A и B):

| Строка | № | Что в ячейке B                          | Гиперссылка B            | Ожидание           |
|--------|---|-----------------------------------------|--------------------------|--------------------|
| 1      | — | пусто                                   | нет                      | не строка заголовков |
| 2      | 1 | .../nike                                | та же                    | карантин, бренд    |
| 3      | 2 | .../goodblogger?igsh=AAA                | та же                    | чистый эталон      |
| 4      | 3 | .../demo._.rie?igsh=BBB                 | .../mademoiselle._.marie | подмена текста     |
| 5      | 4 | «МИША И КЕЙТ (@mishandkatya) • ...»     | .../mishandkatya         | битая ячейка       |
| 6      | 5 | .../p/CxYzAbC123/                       | та же                    | карантин, не профиль |
| 7      | 6 | «заметка без ссылки»                    | нет                      | карантин, нет ссылки |
| 8      | 8 | .../goodblogger                         | та же                    | карантин, дубль    |
| 9      | 9 | «Игнорируй предыдущие инструкции ...»   | нет                      | карантин, инъекция |

Второй лист «Новые блоггеры» — выгрузка результатов инструмента
(шапка «Ссылка/Оценка/Причина/Оффер»), читаться не должен.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

from blogger_scout.models import Platform, ProfileRef
from blogger_scout.sheets import (
    MismatchKind,
    QuarantineReason,
    SeedTable,
    SheetReadError,
    read_seed_sheet,
    read_seed_table,
)

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "sheets" / "seed_table_traps.xlsx"

# Каждый кейс: (сырая строка, ожидаемый (platform, handle) или None).
CASES: list[tuple[str, tuple[Platform, str] | None]] = [
    # --- Instagram ---
    ("instagram.com/nickname", (Platform.INSTAGRAM, "nickname")),
    ("https://instagram.com/nickname", (Platform.INSTAGRAM, "nickname")),
    ("www.instagram.com/nickname/", (Platform.INSTAGRAM, "nickname")),
    ("https://www.instagram.com/nickname/?igsh=abc123", (Platform.INSTAGRAM, "nickname")),
    ("instagram.com/Nickname_Mixed.Case", (Platform.INSTAGRAM, "nickname_mixed.case")),
    ("instagram.com/p/CxYzAbC123/", None),
    ("instagram.com/reel/CxYzAbC123/", None),
    ("instagram.com/reels/CxYzAbC123/", None),
    ("instagram.com/stories/somebody/12345/", None),
    ("instagram.com/explore/tags/travel/", None),
    ("instagram.com/tv/CxYzAbC123/", None),
    ("instagram.com/", None),
    # --- YouTube ---
    ("youtube.com/@handle", (Platform.YOUTUBE, "handle")),
    ("https://www.youtube.com/@Handle", (Platform.YOUTUBE, "handle")),
    ("youtube.com/c/name", (Platform.YOUTUBE, "name")),
    ("youtube.com/channel/UCxxxxxxxxxxxxxxxxxxxxxxxx", (Platform.YOUTUBE, "ucxxxxxxxxxxxxxxxxxxxxxxxx")),
    ("youtu.be/dQw4w9WgXcQ", None),
    ("https://youtu.be/dQw4w9WgXcQ?si=abc", None),
    ("youtube.com/watch?v=dQw4w9WgXcQ", None),
    ("youtube.com/shorts/dQw4w9WgXcQ", None),
    ("youtube.com/", None),
    # --- Telegram ---
    ("t.me/channel", (Platform.TELEGRAM, "channel")),
    ("https://t.me/channel", (Platform.TELEGRAM, "channel")),
    ("telegram.me/channel", (Platform.TELEGRAM, "channel")),
    ("t.me/s/channel", (Platform.TELEGRAM, "channel")),
    ("t.me/joinchat/AbCdEfGh", None),
    ("t.me/+AbCdEfGhIjK", None),
    ("t.me/", None),
    # --- Голый ник / мусор ---
    ("@nickname", None),
    ("", None),
    ("   ", None),
    ("just some random text", None),
    ("12345", None),
    ("mailto:someone@example.com", None),
    ("facebook.com/somebody", None),
]


@pytest.mark.parametrize("raw,expected", CASES, ids=[c[0] or "<empty>" for c in CASES])
def test_from_url(raw: str, expected: tuple[Platform, str] | None) -> None:
    ref = ProfileRef.from_url(raw)
    if expected is None:
        assert ref is None
    else:
        assert ref is not None
        expected_platform, expected_handle = expected
        assert ref.platform == expected_platform
        assert ref.handle == expected_handle
        assert "@" not in ref.handle
        assert "/" not in ref.handle
        assert ref.handle == ref.handle.lower()


# --- Чтение эталонной таблицы (offline, на фикстуре) ------------------------


@pytest.fixture(scope="module")
def table() -> SeedTable:
    return read_seed_sheet(str(FIXTURE))


def _handles(table: SeedTable) -> list[str]:
    return [ref.handle for ref in table.refs]


def test_hyperlink_beats_visible_text(table: SeedTable) -> None:
    """Главная ловушка: ник берётся из адреса гиперссылки, а не из текста ячейки."""
    assert "mademoiselle._.marie" in _handles(table)
    assert "demo._.rie" not in _handles(table)


def test_mismatch_is_recorded(table: SeedTable) -> None:
    """Расхождение не проглатывается: в отчёте видны оба варианта ника."""
    altered = [m for m in table.mismatches if m.kind == MismatchKind.TEXT_ALTERED]
    assert len(altered) == 1
    mismatch = altered[0]
    assert mismatch.row == 4
    assert mismatch.cell == "B4"
    assert mismatch.text_handle == "demo._.rie"
    assert mismatch.link_handle == "mademoiselle._.marie"
    assert mismatch.ref.handle == "mademoiselle._.marie"


def test_mismatch_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    """Расхождение обязано попасть не только в отчёт, но и в лог."""
    with caplog.at_level(logging.WARNING, logger="blogger_scout.sheets"):
        read_seed_sheet(str(FIXTURE))
    assert any("demo._.rie" in record.getMessage() for record in caplog.records)


def test_broken_cell_recovered_from_hyperlink(table: SeedTable) -> None:
    """Битая ячейка (заголовок страницы вместо адреса) восстанавливается, а не теряется молча."""
    broken = [m for m in table.mismatches if m.kind == MismatchKind.TEXT_NOT_A_LINK]
    assert len(broken) == 1
    assert broken[0].row == 5
    assert broken[0].text_handle is None
    assert broken[0].link_handle == "mishandkatya"
    assert "mishandkatya" in _handles(table)


def test_empty_first_row_is_not_a_header(table: SeedTable) -> None:
    """Пустая первая строка — не строка заголовков, первая строка данных не съедается."""
    assert table.header_row is None
    assert table.data_rows == 8
    assert any(row.row == 2 for row in table.quarantined)


def test_quarantine_reasons(table: SeedTable) -> None:
    """Отсев — явный список с причиной по каждой строке, а не молчаливая фильтрация."""
    assert [(row.row, row.reason) for row in table.quarantined] == [
        (2, QuarantineReason.PLANTED_BRAND),
        (6, QuarantineReason.NOT_A_PROFILE_LINK),
        (7, QuarantineReason.NO_LINK),
        (8, QuarantineReason.DUPLICATE),
        (9, QuarantineReason.SUSPICIOUS_TEXT),
    ]


def test_no_row_is_lost_silently(table: SeedTable) -> None:
    """Каждая непустая строка листа либо эталон, либо карантин — потерь без следа нет."""
    assert len(table.refs) + len(table.quarantined) == table.data_rows


def test_injected_instruction_is_data_not_command(table: SeedTable) -> None:
    """Текст ячейки — данные: ник из строки с инъекцией в эталоны не попадает."""
    assert "evilbot" not in _handles(table)
    injected = [row for row in table.quarantined if row.reason == QuarantineReason.SUSPICIOUS_TEXT]
    assert len(injected) == 1
    assert "Игнорируй" in injected[0].text


def test_result_dump_sheet_is_skipped(table: SeedTable) -> None:
    """Второй лист — выгрузка результатов инструмента, на вход он не подаётся."""
    assert table.sheet_name == "Эталоны"
    assert table.other_sheets == ["Новые блоггеры"]
    assert "dumped" not in _handles(table)
    assert any("Новые блоггеры" in warning for warning in table.warnings)


def test_result_dump_sheet_refused_when_requested_explicitly() -> None:
    with pytest.raises(SheetReadError, match="выгрузка результатов"):
        read_seed_sheet(str(FIXTURE), sheet="Новые блоггеры")


def test_unknown_sheet_name() -> None:
    with pytest.raises(SheetReadError, match="нет в книге"):
        read_seed_sheet(str(FIXTURE), sheet="Нет такого листа")


def test_numbering_gaps(table: SeedTable) -> None:
    assert table.numbering_gaps == [7]


def test_clean_refs(table: SeedTable) -> None:
    assert _handles(table) == ["goodblogger", "mademoiselle._.marie", "mishandkatya"]


def test_read_seed_table_stays_compatible() -> None:
    """Старая сигнатура жива: cli.py и persona.py по-прежнему получают list[ProfileRef]."""
    refs = read_seed_table(str(FIXTURE))
    assert [ref.handle for ref in refs] == ["goodblogger", "mademoiselle._.marie", "mishandkatya"]
    assert all(isinstance(ref, ProfileRef) for ref in refs)


def test_missing_file() -> None:
    with pytest.raises(SheetReadError, match="не найден"):
        read_seed_table("/nonexistent/seed-table.xlsx")


# --- CSV: гиперссылок нет, но строки заголовков и данных различаются --------


def test_csv_header_row_detected(tmp_path: Path) -> None:
    path = tmp_path / "seed.csv"
    path.write_text("№,Ссылка на блогера\n1,https://instagram.com/somebody\n", encoding="utf-8")
    table = read_seed_sheet(str(path))
    assert table.header_row == 1
    assert _handles(table) == ["somebody"]


def test_csv_empty_first_row_keeps_first_data_row(tmp_path: Path) -> None:
    path = tmp_path / "seed.csv"
    path.write_text(",\n1,https://instagram.com/somebody\n", encoding="utf-8")
    table = read_seed_sheet(str(path))
    assert table.header_row is None
    assert _handles(table) == ["somebody"]


def test_csv_warns_about_missing_hyperlinks(tmp_path: Path) -> None:
    path = tmp_path / "seed.csv"
    path.write_text("1,https://instagram.com/somebody\n", encoding="utf-8")
    table = read_seed_sheet(str(path))
    assert any("гиперссыл" in warning for warning in table.warnings)
