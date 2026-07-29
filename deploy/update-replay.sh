#!/usr/bin/env bash
# blogger-scout: пересборка демо-реплея без траты платного бюджета Apify.
#
# Порядок:
#   1. Разовая резервная копия текущего /var/www/bordo/ (если копии за
#      сегодня ещё нет) — это ЛИЧНЫЙ сайт пользователя, prototype встаёт
#      на его место по прямому решению пользователя, бэкап — страховка.
#   2. uv run blogger-scout run --limit 5 --no-apify   — прогон БЕЗ живых
#      запросов к Apify (флаг --no-apify критичен: повторные запуски таймера
#      не должны расходовать платный бюджет)
#   3. uv run python scripts/build_replay.py           — сборка санитайзинного
#      журнала реплея из результата прогона
#   4. rsync -a (БЕЗ --delete!) site/ /var/www/bordo/  — публикация статики
#      на уже стоящий веб-сервер (nginx + cloudflared, не наша забота).
#      Без --delete: index.html/style.css/app.js будут перезаписаны новой
#      версией (так и задумано), но portrait.jpg/projects.html/
#      automation.html/uploads/ остаются нетронутыми.
#   5. Выравнивание владельца — сайт на сервере принадлежит uid 1000, этот
#      сервис бежит от root, без chown nginx может перестать отдавать файлы.
#
# Путь проекта берётся из WorkingDirectory юнита (см.
# blogger-scout-replay.service) или переменной BLOGGER_SCOUT_DIR, если
# запускается вручную.

set -euo pipefail

PROJECT_DIR="${BLOGGER_SCOUT_DIR:-$(pwd)}"
TARGET_DIR="/var/www/bordo/"
BACKUP_DIR="/var/www/bordo-backup-$(date +%Y-%m-%d)"

cd "$PROJECT_DIR"

echo "[update-replay] каталог проекта: $PROJECT_DIR"

# Владелец каталога сайта ДО наших изменений — на него же выставим владельца
# после rsync (см. шаг 5). Читаем один раз, до любых записей в TARGET_DIR.
REF_OWNER="$(stat -c '%u:%g' "$TARGET_DIR")"

if [ ! -d "$BACKUP_DIR" ]; then
  echo "[update-replay] резервная копия $TARGET_DIR -> $BACKUP_DIR (один раз за сегодня)"
  cp -a "$TARGET_DIR" "$BACKUP_DIR"
else
  echo "[update-replay] резервная копия за сегодня уже есть: $BACKUP_DIR — пропускаю"
fi

echo "[update-replay] прогон без Apify (--no-apify)"
uv run blogger-scout run --limit 5 --no-apify

echo "[update-replay] сборка статического реплея (scripts/build_replay.py)"
uv run python scripts/build_replay.py

echo "[update-replay] публикация в $TARGET_DIR (без --delete — чужие файлы остаются)"
rsync -a site/ "$TARGET_DIR"

echo "[update-replay] выставляю владельца $REF_OWNER на $TARGET_DIR"
chown -R "$REF_OWNER" "$TARGET_DIR"

echo "[update-replay] готово"
