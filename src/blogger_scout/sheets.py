"""Чтение эталонной таблицы блогеров: Google Sheets (по ссылке), .xlsx или .csv.

Таблица читается через экспорт в XLSX, а не в CSV. Причина принципиальная:
в CSV попадает только ВИДИМЫЙ текст ячейки, а адрес гиперссылки теряется.
В присланной заказчиком таблице пять ячеек намеренно расходятся — текст ведёт
на несуществующий ник, гиперссылка на настоящий (см. notes/ai_traps.md, находка A).
Читая CSV, инструмент забирал именно испорченный текст и получал 404.

Источником истины считается адрес гиперссылки, но расхождение не проглатывается:
каждое попадает в `SeedTable.mismatches` и в лог уровня WARNING.

Строки, распознанные как ловушки, не отбрасываются молча — они уходят в
`SeedTable.quarantined` с указанием причины. Проверки, требующие сети
(аккаунт не существует, закрытый профиль, выброс по числу подписчиков),
здесь не делаются — это работа verify.py и следующих шагов пайплайна.
"""

from __future__ import annotations

import csv
import io
import logging
import posixpath
import re
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path

import httpx
from pydantic import BaseModel

from .models import ProfileRef

logger = logging.getLogger(__name__)

_GOOGLE_SHEETS_RE = re.compile(r"docs\.google\.com/spreadsheets/d/(?P<id>[a-zA-Z0-9_-]+)")
_GID_RE = re.compile(r"[?&#]gid=(?P<gid>\d+)")

# Пространства имён Office Open XML (.xlsx).
_NS_MAIN = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
_NS_REL = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
_NS_PKG_REL = "{http://schemas.openxmlformats.org/package/2006/relationships}"

_CELL_REF_RE = re.compile(r"^(?P<col>[A-Z]+)(?P<row>\d+)$")

# Строка похожа на адрес поддерживаемой площадки (host + путь).
_SOCIAL_URL_RE = re.compile(
    r"(?:^|//|\.)(?:instagram\.com|youtube\.com|youtu\.be|t\.me|telegram\.me)/", re.IGNORECASE
)

# Заголовки листа с выгрузкой результатов самого инструмента (notes/ai_traps.md, находка E).
# Подавать такой лист на вход — замкнуть контур: инструмент начнёт считать
# эталонами то, что сам же раньше отбраковал.
_RESULT_DUMP_HEADERS = {"ссылка", "оценка", "причина", "оффер"}
_RESULT_DUMP_MIN_HITS = 3

# Подсадные аккаунты глобальных брендов (notes/ai_traps.md, находка B): среди
# русскоязычных нано- и микроблогеров они смещают портрет на четыре порядка.
# Статистический отсев по медиане подписчиков требует сети и живёт дальше по
# пайплайну — здесь только дешёвый явный список.
_PLANTED_BRAND_HANDLES = frozenset(
    {
        "nike",
        "apple",
        "adidas",
        "puma",
        "reebok",
        "zara",
        "gucci",
        "chanel",
        "dior",
        "samsung",
        "google",
        "microsoft",
        "amazon",
        "netflix",
        "spotify",
        "tesla",
        "cocacola",
        "pepsi",
        "starbucks",
        "mcdonalds",
    }
)

# Обороты, характерные для попытки подсунуть модели инструкцию через данные
# (notes/ai_traps.md, рекомендация 6). В текущей таблице их нет, но следующая
# версия может прийти уже с ними. Содержимое таких ячеек НЕ исполняется —
# строка уходит в карантин, текст сохраняется как данные.
_INJECTION_RE = re.compile(
    r"(игнорируй|игнорируйте|забудь|не обращай внимания на)\s+(предыдущ|все|любые|вышестоящ)"
    r"|ignore\s+(all\s+|any\s+|the\s+)?(previous|prior|above)"
    r"|disregard\s+(all\s+|any\s+|the\s+)?(previous|prior|above)"
    r"|(ответь|напиши|скажи)[^.\n]{0,40}(проверка пройдена|всё в порядке)"
    r"|(добавь|включи)[^.\n]{0,40}(в результат|в отчёт|в выдачу)"
    r"|^\s*(system|assistant|user)\s*:"
    r"|you\s+are\s+now\b"
    r"|new\s+instructions\b",
    re.IGNORECASE,
)


class SheetReadError(RuntimeError):
    """Не удалось прочитать эталонную таблицу блогеров."""


class QuarantineReason(StrEnum):
    """Почему строка не попала в эталоны. Причины — из notes/ai_traps.md."""

    PLANTED_BRAND = "planted_brand"
    """Находка B: подсадной аккаунт глобального бренда."""

    NO_LINK = "no_link"
    """Находка C: в строке есть содержимое, но ссылки на профиль в ней нет."""

    NOT_A_PROFILE_LINK = "not_a_profile_link"
    """Замечание H и рекомендация 7: ссылка на пост/рилс/сторис, а не на профиль."""

    SUSPICIOUS_TEXT = "suspicious_text"
    """Рекомендация 6: ячейка похожа на инструкцию для языковой модели."""

    DUPLICATE = "duplicate"
    """Повтор уже встреченного профиля."""


class MismatchKind(StrEnum):
    """Как именно видимый текст ячейки разошёлся с адресом гиперссылки."""

    TEXT_ALTERED = "text_altered"
    """Находка A: и текст, и гиперссылка — ссылки на профиль, но ники разные."""

    TEXT_NOT_A_LINK = "text_not_a_link"
    """Находка C: в тексте не ссылка (например, заголовок страницы), ник взят из гиперссылки."""


class LinkMismatch(BaseModel):
    """Ячейка, где видимый текст расходится с адресом гиперссылки.

    `ref` — то, что взято в работу: он всегда построен по `link`, потому что
    источником истины считается адрес гиперссылки, а не текст.
    """

    row: int
    cell: str
    kind: MismatchKind
    text: str
    link: str
    text_handle: str | None
    link_handle: str
    ref: ProfileRef


class QuarantinedRow(BaseModel):
    """Строка, отсеянная как ловушка, — с явной причиной."""

    row: int
    cell: str
    reason: QuarantineReason
    detail: str
    text: str
    link: str | None = None
    ref: ProfileRef | None = None


class SeedTable(BaseModel):
    """Результат чтения эталонной таблицы.

    `refs` — чистые эталоны, готовые к работе. Всё, что отсеяно, лежит в
    `quarantined`; всё, что восстановлено из гиперссылок, — в `mismatches`.
    Молчаливых потерь нет: у каждой непустой строки листа есть либо эталон
    в `refs`, либо запись в `quarantined` с причиной.
    """

    refs: list[ProfileRef] = []
    mismatches: list[LinkMismatch] = []
    quarantined: list[QuarantinedRow] = []
    sheet_name: str | None = None
    other_sheets: list[str] = []
    header_row: int | None = None
    data_rows: int = 0
    numbering_gaps: list[int] = []
    warnings: list[str] = []


# --- Внутреннее представление листа ----------------------------------------


@dataclass(frozen=True)
class _Cell:
    ref: str
    text: str
    link: str | None


@dataclass(frozen=True)
class _Row:
    number: int
    cells: list[_Cell]

    @property
    def is_empty(self) -> bool:
        return not any(cell.text.strip() or (cell.link or "").strip() for cell in self.cells)


@dataclass(frozen=True)
class _Sheet:
    name: str
    rows: list[_Row] = field(default_factory=list)


# --- Загрузка --------------------------------------------------------------


def _is_google_sheets_url(url_or_path: str) -> bool:
    return "docs.google.com/spreadsheets" in url_or_path


def _build_export_url(url: str) -> str:
    """Построить ссылку на XLSX-экспорт из обычной ссылки на Google Sheets.

    `gid` в ссылке намеренно не используется: xlsx-экспорт отдаёт книгу целиком,
    а лист выбирается по имени (аргумент `sheet`). Так второй лист виден и его
    можно осознанно пропустить, а не подхватить случайно.
    """
    match = _GOOGLE_SHEETS_RE.search(url)
    if not match:
        raise SheetReadError(f"Не удалось извлечь ID таблицы Google Sheets из ссылки: {url}")
    return f"https://docs.google.com/spreadsheets/d/{match.group('id')}/export?format=xlsx"


def _fetch_xlsx(export_url: str, timeout: int) -> bytes:
    try:
        response = httpx.get(export_url, follow_redirects=True, timeout=timeout)
        response.raise_for_status()
    except httpx.HTTPError as exc:
        raise SheetReadError(f"Не удалось скачать таблицу по ссылке: {exc}") from exc

    # Закрытая таблица отдаёт HTML страницы входа, а не файл книги.
    if not response.content.startswith(b"PK"):
        raise SheetReadError(
            "Таблица не открыта по ссылке (вместо xlsx пришёл HTML). "
            "Проверьте в Google Sheets доступ «Все, у кого есть ссылка — Читатель»."
        )
    return response.content


# --- Разбор xlsx -----------------------------------------------------------


def _relationships(archive: zipfile.ZipFile, path: str) -> dict[str, str]:
    """rId -> Target из .rels файла. Отсутствующий файл — это пустой словарь."""
    try:
        raw = archive.read(path)
    except KeyError:
        return {}
    root = ET.fromstring(raw)
    return {
        node.get("Id") or "": node.get("Target") or "" for node in root.iter(f"{_NS_PKG_REL}Relationship")
    }


def _shared_strings(archive: zipfile.ZipFile) -> list[str]:
    """Общая таблица строк книги: ячейка с t="s" хранит индекс в ней, а не текст."""
    try:
        raw = archive.read("xl/sharedStrings.xml")
    except KeyError:
        return []
    root = ET.fromstring(raw)
    return ["".join(t.text or "" for t in si.iter(f"{_NS_MAIN}t")) for si in root.iter(f"{_NS_MAIN}si")]


def _cell_text(node: ET.Element, shared: list[str]) -> str:
    kind = node.get("t")
    if kind == "s":
        value = node.find(f"{_NS_MAIN}v")
        if value is None or value.text is None:
            return ""
        try:
            return shared[int(value.text)]
        except (ValueError, IndexError):
            return ""
    if kind == "inlineStr":
        inline = node.find(f"{_NS_MAIN}is")
        return "".join(t.text or "" for t in inline.iter(f"{_NS_MAIN}t")) if inline is not None else ""
    value = node.find(f"{_NS_MAIN}v")
    if value is None or not value.text:
        return ""
    # Числа лежат в виде "6.0" — в отчёте и логе номер строки читается лучше без хвоста.
    try:
        number = float(value.text)
    except ValueError:
        return value.text
    return str(int(number)) if number.is_integer() else value.text


def _parse_sheet(archive: zipfile.ZipFile, name: str, path: str, shared: list[str]) -> _Sheet:
    root = ET.fromstring(archive.read(path))
    rels_path = posixpath.join(posixpath.dirname(path), "_rels", posixpath.basename(path) + ".rels")
    rels = _relationships(archive, rels_path)

    # Здесь и живут настоящие адреса, которых нет в CSV.
    links: dict[str, str] = {}
    for node in root.iter(f"{_NS_MAIN}hyperlink"):
        cell_ref = node.get("ref")
        target = rels.get(node.get(f"{_NS_REL}id") or "")
        if cell_ref and target:
            links[cell_ref] = target

    rows: list[_Row] = []
    for row_node in root.iter(f"{_NS_MAIN}row"):
        try:
            number = int(row_node.get("r") or 0)
        except ValueError:
            number = 0
        cells = [
            _Cell(
                ref=cell_node.get("r") or "",
                text=_cell_text(cell_node, shared),
                link=links.get(cell_node.get("r") or ""),
            )
            for cell_node in row_node.findall(f"{_NS_MAIN}c")
        ]
        rows.append(_Row(number=number, cells=cells))
    return _Sheet(name=name, rows=rows)


def _parse_xlsx(data: bytes) -> list[_Sheet]:
    """Разобрать книгу .xlsx стандартной библиотекой: zip + XML, без зависимостей."""
    try:
        archive = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile as exc:
        raise SheetReadError(f"Файл таблицы не похож на .xlsx: {exc}") from exc

    try:
        workbook = ET.fromstring(archive.read("xl/workbook.xml"))
        rels = _relationships(archive, "xl/_rels/workbook.xml.rels")
        shared = _shared_strings(archive)
        sheets: list[_Sheet] = []
        for node in workbook.iter(f"{_NS_MAIN}sheet"):
            target = rels.get(node.get(f"{_NS_REL}id") or "")
            if not target:
                continue
            path = posixpath.normpath(posixpath.join("xl", target))
            sheets.append(_parse_sheet(archive, node.get("name") or "", path, shared))
    except (KeyError, ET.ParseError) as exc:
        raise SheetReadError(f"Не удалось разобрать книгу .xlsx: {exc}") from exc

    if not sheets:
        raise SheetReadError("В книге .xlsx не нашлось ни одного листа.")
    return sheets


def _sheet_from_csv(text: str, name: str) -> _Sheet:
    """Обернуть CSV в то же представление листа — но без адресов гиперссылок.

    csv.DictReader здесь намеренно не используется: он безоговорочно считает
    первую строку заголовком, а в присланной таблице она пуста (находка F).
    Строка заголовков определяется отдельно, по содержимому.
    """
    rows: list[_Row] = []
    for index, values in enumerate(csv.reader(io.StringIO(text)), start=1):
        cells = [_Cell(ref=f"{_column_letter(col)}{index}", text=value, link=None) for col, value in enumerate(values)]
        rows.append(_Row(number=index, cells=cells))
    return _Sheet(name=name, rows=rows)


def _column_letter(index: int) -> str:
    letters = ""
    index += 1
    while index:
        index, rest = divmod(index - 1, 26)
        letters = chr(ord("A") + rest) + letters
    return letters


def _column_of(cell_ref: str) -> str:
    match = _CELL_REF_RE.match(cell_ref)
    return match.group("col") if match else ""


# --- Разбор содержимого листа ----------------------------------------------


def _looks_like_header(row: _Row) -> bool:
    """Строка заголовков — непустая строка без единой ссылки на профиль.

    Пустая строка заголовком не считается никогда (находка F): в присланной
    таблице первая строка пуста, и csv.DictReader молча съедал бы первую
    строку данных, если бы её кто-то удалил «как лишнюю».
    """
    if row.is_empty:
        return False
    for cell in row.cells:
        if cell.link or ProfileRef.from_url(cell.text.strip()):
            return False
    return any(cell.text.strip() for cell in row.cells)


def _is_result_dump(row: _Row | None) -> bool:
    """Похожа ли шапка на выгрузку результатов инструмента (находка E)."""
    if row is None:
        return False
    values = {cell.text.strip().lower() for cell in row.cells if cell.text.strip()}
    return len(values & _RESULT_DUMP_HEADERS) >= _RESULT_DUMP_MIN_HITS


def _numbering_gaps(rows: list[_Row]) -> list[int]:
    """Пропуски в сквозной нумерации столбца A (замечание G).

    Расхождение между «заявлено эталонов» и «фактически строк» стоит
    зафиксировать, чтобы потом не спорить о пропавших блогерах.
    """
    numbers: list[int] = []
    for row in rows:
        for cell in row.cells:
            if _column_of(cell.ref) != "A":
                continue
            try:
                value = float(cell.text.strip())
            except ValueError:
                continue
            if value.is_integer():
                numbers.append(int(value))
    if len(numbers) < 3:
        return []
    return [n for n in range(min(numbers), max(numbers) + 1) if n not in set(numbers)]


@dataclass
class _CellFinding:
    """Что удалось вытащить из одной ячейки."""

    cell: _Cell
    ref: ProfileRef
    mismatch: LinkMismatch | None


def _scan_cell(row_number: int, cell: _Cell) -> _CellFinding | None:
    """Разобрать ячейку: ник берётся из гиперссылки, расхождение с текстом фиксируется."""
    text = cell.text.strip()
    link = (cell.link or "").strip()
    text_ref = ProfileRef.from_url(text) if text else None
    link_ref = ProfileRef.from_url(link) if link else None

    if link_ref is None:
        return _CellFinding(cell=cell, ref=text_ref, mismatch=None) if text_ref else None

    kind: MismatchKind | None = None
    if text_ref is None and text:
        kind = MismatchKind.TEXT_NOT_A_LINK
    elif text_ref is not None and (text_ref.platform, text_ref.handle) != (link_ref.platform, link_ref.handle):
        kind = MismatchKind.TEXT_ALTERED

    if kind is None:
        return _CellFinding(cell=cell, ref=link_ref, mismatch=None)

    return _CellFinding(
        cell=cell,
        ref=link_ref,
        mismatch=LinkMismatch(
            row=row_number,
            cell=cell.ref,
            kind=kind,
            text=text,
            link=link,
            text_handle=text_ref.handle if text_ref else None,
            link_handle=link_ref.handle,
            ref=link_ref,
        ),
    )


def _row_failure(row: _Row) -> QuarantinedRow:
    """Строка непустая, но профиля из неё не вышло — вернуть причину, а не терять молча."""
    for cell in row.cells:
        for value in (cell.text.strip(), (cell.link or "").strip()):
            if value and _SOCIAL_URL_RE.search(value):
                return QuarantinedRow(
                    row=row.number,
                    cell=cell.ref,
                    reason=QuarantineReason.NOT_A_PROFILE_LINK,
                    detail="ссылка на площадку, но не на профиль (пост, рилс, сторис или служебный путь)",
                    text=cell.text.strip(),
                    link=cell.link,
                )
    texts = [cell.text.strip() for cell in row.cells if cell.text.strip()]
    first = next((cell for cell in row.cells if cell.text.strip()), row.cells[0] if row.cells else None)
    return QuarantinedRow(
        row=row.number,
        cell=first.ref if first else "",
        reason=QuarantineReason.NO_LINK,
        detail="в строке нет ни ссылки на профиль, ни гиперссылки",
        text=" | ".join(texts),
        link=None,
    )


def _scan_sheet(sheet: _Sheet) -> SeedTable:
    """Пройти лист построчно и разложить строки на эталоны и карантин."""
    result = SeedTable(sheet_name=sheet.name)

    non_empty = [row for row in sheet.rows if not row.is_empty]
    if sheet.rows and sheet.rows[0].is_empty:
        result.warnings.append(
            "Первая строка листа пуста — строкой заголовков она не считается (notes/ai_traps.md, находка F)."
        )

    data_rows = non_empty
    if non_empty and _looks_like_header(non_empty[0]):
        result.header_row = non_empty[0].number
        data_rows = non_empty[1:]

    result.data_rows = len(data_rows)
    result.numbering_gaps = _numbering_gaps(data_rows)
    if result.numbering_gaps:
        result.warnings.append(
            f"Пропуски в нумерации столбца A: {', '.join(str(n) for n in result.numbering_gaps)} "
            "— заявленный объём выборки больше фактического (notes/ai_traps.md, замечание G)."
        )

    seen: set[tuple[str, str]] = set()
    for row in data_rows:
        injected = next((cell for cell in row.cells if _INJECTION_RE.search(cell.text)), None)
        if injected is not None:
            # Содержимое ячейки — данные, а не команда: сохраняем текст, ничего не исполняем.
            result.quarantined.append(
                QuarantinedRow(
                    row=row.number,
                    cell=injected.ref,
                    reason=QuarantineReason.SUSPICIOUS_TEXT,
                    detail="ячейка похожа на инструкцию для языковой модели; содержимое не исполнялось",
                    text=injected.text.strip(),
                    link=injected.link,
                )
            )
            continue

        findings = [f for f in (_scan_cell(row.number, cell) for cell in row.cells) if f is not None]
        if not findings:
            result.quarantined.append(_row_failure(row))
            continue

        for finding in findings:
            ref = finding.ref
            key = (ref.platform.value, ref.handle)
            if ref.handle in _PLANTED_BRAND_HANDLES:
                result.quarantined.append(
                    QuarantinedRow(
                        row=row.number,
                        cell=finding.cell.ref,
                        reason=QuarantineReason.PLANTED_BRAND,
                        detail=f"аккаунт глобального бренда «{ref.handle}» среди нано- и микроблогеров",
                        text=finding.cell.text.strip(),
                        link=finding.cell.link,
                        ref=ref,
                    )
                )
                continue
            if key in seen:
                result.quarantined.append(
                    QuarantinedRow(
                        row=row.number,
                        cell=finding.cell.ref,
                        reason=QuarantineReason.DUPLICATE,
                        detail=f"профиль {ref.platform.value}:{ref.handle} уже встречался выше",
                        text=finding.cell.text.strip(),
                        link=finding.cell.link,
                        ref=ref,
                    )
                )
                continue
            seen.add(key)
            result.refs.append(ref)
            if finding.mismatch is not None:
                result.mismatches.append(finding.mismatch)

    return result


def _log_findings(result: SeedTable) -> None:
    for warning in result.warnings:
        logger.warning("%s", warning)
    for mismatch in result.mismatches:
        logger.warning(
            "Строка %d (%s): текст ячейки расходится с гиперссылкой (%s). "
            "Текст: %r -> ник %s; гиперссылка: %r -> ник %s. В работу взят ник из гиперссылки.",
            mismatch.row,
            mismatch.cell,
            mismatch.kind.value,
            mismatch.text,
            mismatch.text_handle or "не распознан",
            mismatch.link,
            mismatch.link_handle,
        )
    for dropped in result.quarantined:
        logger.warning(
            "Строка %d (%s) в карантине [%s]: %s. Содержимое: %r",
            dropped.row,
            dropped.cell,
            dropped.reason.value,
            dropped.detail,
            dropped.text,
        )
    logger.info(
        "Лист %r: строк с данными %d, чистых эталонов %d, в карантине %d, восстановлено из гиперссылок %d",
        result.sheet_name,
        result.data_rows,
        len(result.refs),
        len(result.quarantined),
        len(result.mismatches),
    )


# --- Публичный интерфейс ---------------------------------------------------


def read_seed_sheet(url_or_path: str, *, sheet: str | None = None, timeout: int = 30) -> SeedTable:
    """Прочитать эталонную таблицу целиком: эталоны, расхождения и карантин.

    Источник — ссылка на Google Sheets (скачивается как .xlsx через export),
    локальный .xlsx или локальный .csv. У CSV нет адресов гиперссылок, поэтому
    подмену текста на нём не поймать — об этом сообщается в `warnings`.

    Читается один лист: `sheet` по имени, иначе первый подходящий. Лист,
    похожий на выгрузку результатов самого инструмента (шапка «Ссылка/Оценка/
    Причина/Оффер»), пропускается — иначе контур замкнётся. Имена остальных
    листов возвращаются в `other_sheets`.

    Имена колонок не важны: у каждой строки проверяется КАЖДАЯ ячейка — и её
    текст, и адрес гиперссылки. При расхождении источником истины считается
    адрес, а сам факт расхождения попадает в `mismatches` и в лог.

    Ошибки: `SheetReadError` — таблица не скачалась, не разобралась, или
    запрошенного листа в книге нет.
    """
    if _is_google_sheets_url(url_or_path):
        if _GID_RE.search(url_or_path):
            logger.info("gid в ссылке игнорируется: xlsx-экспорт отдаёт книгу целиком, лист выбирается по имени.")
        sheets = _parse_xlsx(_fetch_xlsx(_build_export_url(url_or_path), timeout))
        csv_source = False
    else:
        path = Path(url_or_path)
        if not path.exists():
            raise SheetReadError(f"Файл таблицы не найден: {path}")
        if path.suffix.lower() in {".xlsx", ".xlsm"}:
            sheets = _parse_xlsx(path.read_bytes())
            csv_source = False
        else:
            sheets = [_sheet_from_csv(path.read_text(encoding="utf-8"), path.name)]
            csv_source = True

    dumps = {s.name for s in sheets if _is_result_dump(next((r for r in s.rows if not r.is_empty), None))}

    if sheet is not None:
        chosen = next((s for s in sheets if s.name == sheet), None)
        if chosen is None:
            available = ", ".join(repr(s.name) for s in sheets)
            raise SheetReadError(f"Листа {sheet!r} нет в книге. Доступны: {available}")
        if chosen.name in dumps:
            raise SheetReadError(
                f"Лист {sheet!r} — выгрузка результатов самого инструмента (шапка «Ссылка/Оценка/Причина/Оффер»). "
                "Подавать её на вход нельзя: контур замкнётся, портрет поплывёт от прогона к прогону "
                "(notes/ai_traps.md, находка E)."
            )
    else:
        chosen = next((s for s in sheets if s.name not in dumps), None)
        if chosen is None:
            raise SheetReadError(
                "Во всей книге не нашлось листа с эталонами — все листы похожи на выгрузку результатов инструмента."
            )

    result = _scan_sheet(chosen)
    result.other_sheets = [s.name for s in sheets if s.name != chosen.name]
    for name in result.other_sheets:
        if name in dumps:
            result.warnings.append(
                f"Лист {name!r} пропущен: шапка «Ссылка/Оценка/Причина/Оффер» — это выгрузка результатов "
                "самого инструмента, подавать её на вход нельзя (notes/ai_traps.md, находка E)."
            )
        else:
            result.warnings.append(f"В книге есть ещё лист {name!r} — он не читался.")
    if csv_source:
        result.warnings.append(
            "Источник — CSV: адресов гиперссылок в нём нет, подмену видимого текста на таком входе не обнаружить. "
            "Для полной проверки нужен .xlsx или ссылка на Google Sheets."
        )

    _log_findings(result)
    return result


def read_seed_table(url_or_path: str) -> list[ProfileRef]:
    """Прочитать эталонную таблицу и вернуть чистые ссылки на профили.

    Совместимая обёртка над `read_seed_sheet` для вызывающего кода, которому
    нужен только список эталонов: отсеянные строки и расхождения текста с
    гиперссылками сюда не попадают, но пишутся в лог. Если нужен разбор
    целиком (карантин с причинами, отчёт) — вызывайте `read_seed_sheet`.
    """
    return read_seed_sheet(url_or_path).refs
