"""Машинный журнал прогона: пишет реальные тайминги для последующего проигрывания.

Отчёт (report.py) фиксирует ИТОГ прогона — что получилось на выходе. Этот
модуль фиксирует ЕГО ХОД: каждую записанную в лог строку с точным временем от
старта прогона, в формате jsonl (одна запись — одна строка JSON). Веб-страница
потом читает journal.jsonl и проигрывает прогон с настоящими интервалами между
шагами, а не с придуманной анимацией.

RunJournal — logging.Handler, поэтому подключается и снимается так же, как
_WarningCollector в cli.py: addHandler в начале команды `run`, removeHandler в
finally. В отличие от _WarningCollector (который слушает только пакет
blogger_scout и только WARNING+), журнал вешается на корневой логгер и уровень
INFO — ему нужны все шаги прогона, а не только чужие предупреждения.

Журнал никогда не должен ронять прогон: сбой записи (диск кончился, файл
закрыли) — это потеря одной строки истории, а не повод остановить оценку
кандидатов. Поэтому emit() гасит исключения через self.handleError(), как
предписывает контракт logging.Handler.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path


class RunJournal(logging.Handler):
    """Дописывает в файл по одной JSON-строке на каждую залогированную запись.

    Время в каждой строке — секунды от момента старта прогона (не от эпохи и
    не от старта процесса), чтобы плеер на веб-странице мог просто ждать
    `t[i] - t[i-1]` секунд между записями.
    """

    def __init__(self, path: str | Path, started_at: float) -> None:
        super().__init__(level=logging.INFO)
        self._started_at = started_at
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        # "w", а не "a": журнал описывает КОНКРЕТНЫЙ прогон, тайминги которого
        # отсчитываются от его собственного старта. Дописывание в файл от
        # прошлого прогона (--resume) перепутало бы две временные шкалы.
        self._file = self._path.open("w", encoding="utf-8")

    def emit(self, record: logging.LogRecord) -> None:
        try:
            payload = {
                "t": round(time.monotonic() - self._started_at, 3),
                "level": record.levelname,
                "logger": record.name,
                "msg": record.getMessage(),
            }
            self._file.write(json.dumps(payload, ensure_ascii=False) + "\n")
            self._file.flush()
        except Exception:  # noqa: BLE001 — запись в журнал не должна ронять прогон
            self.handleError(record)

    def close(self) -> None:
        try:
            self._file.close()
        finally:
            super().close()


def attach_journal(path: str | Path) -> RunJournal:
    """Создать RunJournal, подключить его к корневому логгеру и вернуть.

    Момент старта фиксируется здесь же через time.monotonic() — этот вызов
    и есть тот самый "момент старта прогона", от которого потом отсчитывается
    `t` в каждой строке журнала.
    """
    journal = RunJournal(path, started_at=time.monotonic())
    journal.setLevel(logging.INFO)
    logging.getLogger().addHandler(journal)
    return journal
