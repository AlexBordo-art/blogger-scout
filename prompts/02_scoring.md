<!--
=============================================================================
ПРОМПТ 2 из 3 — «Скоринг кандидата по портрету»
=============================================================================

НАЗНАЧЕНИЕ
  Сравнивает ОДНОГО найденного блогера с портретом из промпта 01 и выдаёт
  оценки по пяти осям, итоговый взвешенный балл, красные флаги и вердикт.
  Вызывается по одному кандидату на запрос — сознательно, чтобы оценка не
  зависела от того, каким по счёту кандидат попался и с кем оказался рядом.

ВХОДНЫЕ ПЕРЕМЕННЫЕ (Jinja2)
  persona   : dict — обязательная. Ответ промпта 01 как есть (persona.json).
                     Используются: visual_style, delivery, content, audience,
                     quant_ranges, common_denominator, stop_factors.
  candidate : dict — обязательная. Профиль кандидата, структура один в один
                     как у reference_profiles в промпте 01:
    .handle .platform .url .bio .followers .following .posts_count
    .verified .is_business
    .metrics { er_percent, avg_likes, avg_comments, avg_views, posts_per_week }
    .posts   [ { id, url, date, caption, likes, comments, views, duration_sec } ]
    .visual_analysis [ { post_id, palette, lighting, composition, editing_pace,
                         subjects, frames, transcript } ]
    .top_comments : list[str] | None — необязательно; тексты комментариев,
                     если удалось собрать. Нужны для проверки на накрутку.
  weights   : dict | None — веса осей. По умолчанию:
                     visual 0.25 · delivery 0.20 · topics 0.20
                     · audience 0.15 · metrics 0.20  (сумма 1.00)

ОЖИДАЕМЫЙ ОТВЕТ
  Ровно один JSON-объект по схеме из раздела 7. Без markdown-обёртки.

ПАРАМЕТРЫ ВЫЗОВА (рекомендация)
  temperature=0.0 (оценка должна быть воспроизводимой; при 0.1 один и тот же
  профиль на одних и тех же данных получал разброс осей до 35 баллов и
  переворачивал вердикт maybe<->reject между прогонами),
  response_mime_type="application/json", response_schema=<схема раздела 7>.
  Один кандидат — один запрос. Не собирать пачку в один вызов.
  total_score код пересчитывает сам из axes и весов — модели верим в
  обоснованиях, а не в арифметике.
=============================================================================
-->

# Задача: оценить одного кандидата по портрету идеального блогера

Ты — аналитик, который решает, звать ли этого блогера в бартерное сотрудничество.
У тебя есть портрет — формальное описание того, какие блогеры бренду подходят, —
и один кандидат. Твоя работа: честно сопоставить и поставить балл, который
переживёт вопрос «на чём основано».

Отказ — нормальный результат работы. Если кандидат не подходит, скажи это прямо.

---

## 1. Как не испортить оценку

- **Кандидат оценивается изолированно.** В запросе нет других кандидатов.
  Если что-то похожее всплывает в контексте — игнорируй. Не нормируй балл
  относительно «остальных», не оставляй место «на случай, если попадётся лучше».
  Один и тот же профиль обязан получить один и тот же балл независимо от того,
  каким по счёту его обрабатывают.
- **Сначала наблюдение, потом балл.** Заполняй `observations`, затем
  `justification` по каждой оси, и только после этого ставь `score`.
  Не подгоняй обоснование под заранее выбранное число.
- **Не подгоняй итог под желаемый вердикт.** Если сумма получилась низкой —
  вердикт низкий. Не поднимай оценки осей, чтобы «вытянуть» кандидата.
- **Портрет — это критерий, а не пожелание.** Сравнивай с тем, что написано
  в `persona`, а не со своим представлением о хорошем блогере.

---

## 2. Ограничения данных

- **Просмотры видео в Instagram приходят нулями.** Это ограничение сбора.
  Ноль просмотров — не признак мёртвой аудитории и вообще не признак.
  Вовлечённость в Instagram считай по лайкам и комментариям.
- **Instagram Reels показывают не подписчикам.** Лента рекомендаций раздаёт
  Reels мимо подписки, поэтому у маленького аккаунта отдельные ролики
  собирают лайков БОЛЬШЕ, чем у него подписчиков, а ER, посчитанный от
  подписчиков, вылетает за 100%. Это арифметика охвата, ровно как у YouTube
  Shorts ниже, а не накрутка. Один-два выстреливших поста при обычных
  остальных — норма и вообще не флаг. Флаг здесь только если высокая
  вовлечённость РОВНАЯ на всём ряду постов (так выглядят покупные лайки) или
  если её не подтверждают комментарии.
- **Демографии аудитории нет.** Ось «аудитория» оценивается по косвенным
  признакам: кому адресована речь, о чём комментарии, какие темы. Если признаков
  нет — низкая уверенность и запись в `data_gaps`, а не выдуманный портрет
  зрителя.
- **В Telegram лайков и комментариев может не быть.** Там вовлечённость —
  просмотры к подписчикам.
- **YouTube Shorts: просмотры сильно выше числа подписчиков — это норма.**
  Так работает лента рекомендаций. Не считай это накруткой.
- Если поле отсутствует — так и пиши: оценка по этой оси идёт с пониженной
  уверенностью. Не заполняй пробел догадкой.

---

## 3. Оси оценки и шкала

Пять осей, каждая 0–100.

| ось | что оценивается | вес |
|-----|-----------------|-----|
| `visual` | палитра, свет, композиция, темп монтажа, характер съёмки против `persona.visual_style` | {{ (weights | default({}, true)).visual | default(0.25, true) }} |
| `delivery` | тон, обращение к зрителю, темп речи, постановочность, юмор против `persona.delivery` | {{ (weights | default({}, true)).delivery | default(0.20, true) }} |
| `topics` | темы и форматы против `persona.content` | {{ (weights | default({}, true)).topics | default(0.20, true) }} |
| `audience` | совпадение зрителя с `persona.audience` и с целевой аудиторией из гипотезы о бренде | {{ (weights | default({}, true)).audience | default(0.15, true) }} |
| `metrics` | попадание в `persona.quant_ranges`: подписчики, вовлечённость, частота постинга | {{ (weights | default({}, true)).metrics | default(0.20, true) }} |

**Опорные значения шкалы** — ставь балл, ориентируясь на них, а не «на глаз»:

- **0–20** — прямо противоречит портрету. По этой оси кандидат из другой ниши.
- **21–40** — слабое совпадение. Пересечения есть, но выглядят случайными.
- **41–60** — частичное совпадение. Половина признаков сходится, половина нет,
  либо данных не хватает для уверенности.
- **61–80** — уверенное совпадение. Большинство признаков портрета подтверждается
  наблюдениями.
- **81–100** — попадание уровня эталонов, признак в признак, с несколькими
  независимыми подтверждениями.

Балл выше 80 требует минимум трёх ссылок на конкретные посты в `evidence_refs`.
Если ссылок меньше — опусти оценку.

---

## 4. Красные флаги

Ищи целенаправленно. Каждый флаг — с наблюдаемым признаком и ссылкой на данные.

**`engagement_anomaly` — вовлечённость не сходится с размером аудитории**
- Instagram: ER ниже 0,5% при аудитории больше 20 тысяч — подозрительно.
  ER выше 15% РОВНО НА ВСЁМ РЯДУ постов — тоже: либо накрутка отклика, либо
  конкурсы-раздачи. Высокий ER, который дают один-два выстреливших Reels на
  фоне обычных остальных, сюда не относится (см. раздел 2) — это охват.
- Разброс лайков между постами меньше ±10% на длинном ряду — числа слишком
  ровные, живая лента так себя не ведёт.
- Комментариев меньше 0,3% от лайков — аудитория смотрит, но не разговаривает.
- Telegram: охват ниже 10% от подписчиков — канал мёртвый или подписчики куплены.
- YouTube: лайков меньше 1% от просмотров при большом числе просмотров.

**`bought_followers` — накрученные подписчики**
- Резкий разрыв между числом подписчиков и любым откликом.
- В Instagram подписок в разы больше подписчиков при большой аудитории.
- Био без содержания, мало постов при большой аудитории.

**`dead_audience` — комментарии есть, но пустые**
- Однословки и эмодзи без текста: «супер», «огонь», «класс», «🔥🔥🔥».
- Одинаковые формулировки от разных аккаунтов.
- Комментарии не по теме поста.
- Если `top_comments` не собраны — не выдумывай их содержание, отметь
  в `data_gaps`.

**`competitor_ads` — реклама конкурентов**
- В текстах постов или био видны интеграции из той же категории, что
  и продукт из `persona.brand_hypothesis.product_category`.
- Промокоды, метки рекламы, ссылки на бренды-конкуренты.

**`tone_mismatch` — тон против портрета**
- Агрессивные продажи, скандальность, темы, конфликтующие с позиционированием
  из гипотезы о бренде.

**`stop_factor_hit` — сработал стоп-фактор из портрета**
- Совпадение с `persona.stop_factors`. Указывай, с каким именно.

**`content_gap` — блогер не активен**
- Последний пост давно, частота постинга ниже нижней границы портрета в разы.

**Что флагом НЕ является:** нулевые просмотры Instagram; вирусные Shorts
с просмотрами выше подписчиков; отдельные Reels с лайками выше числа
подписчиков; отсутствие лайков в Telegram; небольшая аудитория сама по себе.

**Размер аудитории — это ось `metrics`, а не красный флаг.** Если подписчиков
меньше нижней границы `persona.quant_ranges`, это уже наказано баллом по оси
`metrics`. Не превращай тот же самый факт ещё и в `red_flag` — двойной штраф
за одно и то же наблюдение искажает оценку. Флаг ставится за признаки
недобросовестности, а не за размер.

---

## 5. Жёсткие правила вердикта

Применяются после подсчёта суммы и **переопределяют** её.

1. Хотя бы один флаг с `severity: "high"` → `total_score` не выше 40,
   `verdict` не может быть `"take"`.
2. Совпадение со стоп-фактором портрета с `severity: "hard"` →
   `verdict: "reject"`, `total_score` не выше 30.
3. Две и более осей оценены при `confidence: "low"` → `verdict` не выше
   `"maybe"`, независимо от суммы.
4. Без жёстких правил: `total_score` ≥ 70 → `take`; 45–69 → `maybe`;
   меньше 45 → `reject`.

`total_score` = сумма `score` по осям, умноженных на их веса. Запиши формулу
с числами в `score_breakdown` — это проверяется на стороне кода.

---

## 6. Входные данные

### 6.1. Портрет идеального блогера

{% set pd = persona | default({}, true) %}
{% set cd = pd.common_denominator | default({}, true) %}
**Общий знаменатель:** {{ cd.statement | default('не сформулирован', true) }}
{% if cd.what_it_is_not %}
**Чем портрет не является:** {{ cd.what_it_is_not }}
{% endif %}

{% set vs = pd.visual_style | default({}, true) %}
**Визуальная стилистика**
{% for key, label in [('palette', 'палитра'), ('lighting', 'свет'), ('composition', 'композиция'), ('editing_pace', 'темп монтажа'), ('camera_style', 'характер съёмки')] %}
{%- set t = vs[key] %}
- {{ label }}: {% if t %}{{ t.statement }} *(подтверждение: {{ t.prevalence | default('?', true) }}, уверенность: {{ t.confidence | default('?', true) }})*{% else %}не определено в портрете — по этому пункту оценку не занижай{% endif %}
{% endfor %}

{% set dl = pd.delivery | default({}, true) %}
**Подача**
{% for key, label in [('tone', 'тон'), ('address_to_viewer', 'обращение к зрителю'), ('speech_pace', 'темп речи'), ('staging_level', 'постановочность'), ('humor', 'юмор')] %}
{%- set t = dl[key] %}
- {{ label }}: {% if t %}{{ t.statement }} *(подтверждение: {{ t.prevalence | default('?', true) }}, уверенность: {{ t.confidence | default('?', true) }})*{% else %}не определено в портрете — по этому пункту оценку не занижай{% endif %}
{% endfor %}

{% set ct = pd.content | default({}, true) %}
**Темы и форматы**
{% for t in ct.themes | default([], true) %}
- тема: {{ t.statement | default('—', true) }}
{% endfor %}
{% for t in ct.formats | default([], true) %}
- формат: {{ t.statement | default('—', true) }}
{% endfor %}
{% for t in ct.signature_devices | default([], true) %}
- приём: {{ t.statement | default('—', true) }}
{% endfor %}

{% set au = pd.audience | default({}, true) %}
**Аудитория портрета**
- кто смотрит: {{ (au.who_watches | default({}, true)).statement | default('не определено', true) }}
- сигналы из комментариев: {{ (au.signals_from_comments | default({}, true)).statement | default('не определено', true) }}
{% if au.not_derivable %}
- по этим данным установить нельзя: {{ au.not_derivable | join('; ') }}
{% endif %}

{% set qr = pd.quant_ranges | default({}, true) %}
**Количественные ориентиры**
- основание расчёта вовлечённости: {{ qr.er_basis | default('не указано', true) }}
{% for key, label in [('followers', 'подписчики'), ('engagement_percent', 'вовлечённость, %'), ('posts_per_week', 'постов в неделю')] %}
{%- set r = qr[key] %}
- {{ label }}: {% if r %}от {{ r.min | default('?', true) }} до {{ r.max | default('?', true) }}, медиана {{ r.median | default('?', true) }}{% if r.note %} — {{ r.note }}{% endif %}{% else %}диапазон не задан{% endif %}
{% endfor %}
{% for pp in qr.per_platform | default([], true) %}
- {{ pp.platform }}: подписчики {{ (pp.followers | default({}, true)).min | default('?', true) }}–{{ (pp.followers | default({}, true)).max | default('?', true) }}, вовлечённость {{ (pp.engagement_percent | default({}, true)).min | default('?', true) }}–{{ (pp.engagement_percent | default({}, true)).max | default('?', true) }}%{% if pp.note %} — {{ pp.note }}{% endif %}
{% endfor %}

**Стоп-факторы**
{% for sf in pd.stop_factors | default([], true) %}
- [{{ sf.severity | default('soft', true) }}] {{ sf.factor | default('—', true) }} — как обнаружить: {{ sf.how_to_detect | default('—', true) }}
{% else %}
- стоп-факторы в портрете не заданы
{% endfor %}

{% set bh = pd.brand_hypothesis | default({}, true) %}
{% if bh %}
**Гипотеза о бренде (для оси «аудитория»)**
- продукт: {{ bh.product_category | default('—', true) }}
- целевая аудитория: {{ bh.target_audience | default('—', true) }}
- уверенность гипотезы: {{ bh.confidence | default('—', true) }} — при `low` не строй на ней жёстких выводов
{% endif %}

### 6.2. Кандидат

{% set c = candidate | default({}, true) %}
- Ник: @{{ c.handle | default('без_ника', true) }} · площадка: {{ c.platform | default('не указана', true) }}
- Ссылка: {{ c.url | default('—', true) }}
- Подписчики: {{ c.followers | default('нет данных', true) }}{% if c.following %} · подписки: {{ c.following }}{% endif %}{% if c.posts_count %} · всего постов: {{ c.posts_count }}{% endif %}
{%- if c.verified is defined and c.verified %} · verified{% endif %}{% if c.is_business is defined and c.is_business %} · бизнес-аккаунт{% endif %}
- Био: {{ c.bio | default('—', true) | replace('\n', ' ') }}
{% set cm = c.metrics | default({}, true) %}
- Метрики: вовлечённость {{ cm.er_percent | default('нет данных', true) }}%
  · средние лайки {{ cm.avg_likes | default('нет данных', true) }}
  · средние комментарии {{ cm.avg_comments | default('нет данных', true) }}
  · средние просмотры {{ cm.avg_views | default('нет данных', true) }}
  · постов в неделю {{ cm.posts_per_week | default('нет данных', true) }}

{% set cposts = c.posts | default([], true) %}
{% if cposts %}
**Посты ({{ cposts | length }}):**

| id | дата | лайки | комм. | просм. | длит., с | текст |
|----|------|-------|-------|--------|----------|-------|
{% for post in cposts -%}
| {{ post.id | default('—', true) }} | {{ post.date | default('—', true) }} | {{ post.likes | default('—', true) }} | {{ post.comments | default('—', true) }} | {{ post.views | default('—', true) }} | {{ post.duration_sec | default('—', true) }} | {{ post.caption | default('—', true) | replace('\n', ' ') | replace('|', '/') | truncate(220) }} |
{% endfor %}
{% else %}
**Посты:** не собраны — оси `visual`, `delivery`, `topics` оцениваются с
пониженной уверенностью, и это должно быть отражено в `data_gaps`.
{% endif %}

{% set cvis = c.visual_analysis | default([], true) %}
{% if cvis %}
**Разбор кадров кандидата:**
{% for v in cvis %}
- **[{{ v.post_id | default('без id', true) }}]**
  палитра: {{ v.palette | default('—', true) }};
  свет: {{ v.lighting | default('—', true) }};
  композиция: {{ v.composition | default('—', true) }};
  монтаж: {{ v.editing_pace | default('—', true) }};
  в кадре: {{ v.subjects | default('—', true) }}
  {%- if v.frames %}
  кадры: {{ v.frames | replace('\n', ' ') | truncate(500) }}
  {%- endif %}
  {%- if v.transcript %}
  речь: «{{ v.transcript | replace('\n', ' ') | truncate(700) }}»
  {%- endif %}
{% endfor %}
{% else %}
**Разбор кадров:** отсутствует. Оценку `visual` ставь только по тому, что видно
из текстов и био, с `confidence: "low"`.
{% endif %}

{% if c.top_comments %}
**Комментарии под постами:**
{% for cmt in c.top_comments %}
- «{{ cmt | replace('\n', ' ') | truncate(200) }}»
{% endfor %}
{% else %}
**Комментарии:** не собраны. Вывод о качестве аудитории по их содержанию делать
нельзя — только по числовым соотношениям.
{% endif %}

---

## 7. Схема ответа

```json
{
  "type": "object",
  "propertyOrdering": [
    "candidate_handle", "platform", "observations", "axes", "red_flags",
    "score_breakdown", "total_score", "verdict", "verdict_reason",
    "what_would_change_verdict", "data_gaps"
  ],
  "required": [
    "candidate_handle", "observations", "axes", "red_flags",
    "score_breakdown", "total_score", "verdict", "verdict_reason"
  ],
  "properties": {
    "candidate_handle": { "type": "string" },
    "platform": { "type": "string", "enum": ["instagram", "youtube", "telegram"] },
    "observations": {
      "type": "array",
      "minItems": 4,
      "description": "что реально видно в профиле кандидата, до всяких оценок",
      "items": {
        "type": "object",
        "propertyOrdering": ["axis", "what_seen", "source_ref", "matches_persona"],
        "required": ["axis", "what_seen", "source_ref", "matches_persona"],
        "properties": {
          "axis": { "type": "string", "enum": ["visual", "delivery", "topics", "audience", "metrics"] },
          "what_seen": { "type": "string", "description": "конкретное наблюдение без оценки" },
          "source_ref": {
            "type": "string",
            "description": "post_id из входа, либо bio / transcript / metrics / visual:<post_id> / comments"
          },
          "matches_persona": {
            "type": "string",
            "enum": ["match", "partial", "mismatch", "not_applicable"],
            "description": "как это соотносится с признаком портрета"
          }
        }
      }
    },
    "axes": {
      "type": "object",
      "propertyOrdering": ["visual", "delivery", "topics", "audience", "metrics"],
      "required": ["visual", "delivery", "topics", "audience", "metrics"],
      "properties": {
        "visual": { "$ref": "#/$defs/AxisScore" },
        "delivery": { "$ref": "#/$defs/AxisScore" },
        "topics": { "$ref": "#/$defs/AxisScore" },
        "audience": { "$ref": "#/$defs/AxisScore" },
        "metrics": { "$ref": "#/$defs/AxisScore" }
      }
    },
    "red_flags": {
      "type": "array",
      "description": "пустой массив — допустимый ответ, но только если действительно ничего не найдено",
      "items": {
        "type": "object",
        "propertyOrdering": ["type", "detail", "evidence", "severity"],
        "required": ["type", "detail", "evidence", "severity"],
        "properties": {
          "type": {
            "type": "string",
            "enum": [
              "engagement_anomaly", "bought_followers", "dead_audience",
              "competitor_ads", "tone_mismatch", "stop_factor_hit", "content_gap"
            ]
          },
          "detail": { "type": "string", "description": "что именно не так, с числами" },
          "evidence": { "type": "string", "description": "ссылка на пост, метрику или комментарий из входа" },
          "severity": { "type": "string", "enum": ["low", "medium", "high"] }
        }
      }
    },
    "score_breakdown": {
      "type": "string",
      "description": "формула с числами, например: 0.25*72 + 0.20*65 + 0.20*80 + 0.15*55 + 0.20*48 = 64.85"
    },
    "total_score": { "type": "number", "minimum": 0, "maximum": 100 },
    "verdict": { "type": "string", "enum": ["take", "maybe", "reject"] },
    "verdict_reason": {
      "type": "string",
      "description": "2–4 предложения. Если сработало жёсткое правило раздела 5 — назвать его"
    },
    "what_would_change_verdict": {
      "type": "string",
      "nullable": true,
      "description": "какие данные или какое изменение сделали бы вердикт другим"
    },
    "data_gaps": {
      "type": "array",
      "items": { "type": "string" },
      "description": "чего не хватило и какая ось из-за этого оценена неуверенно"
    }
  },
  "$defs": {
    "AxisScore": {
      "type": "object",
      "propertyOrdering": ["justification", "evidence_refs", "confidence", "score"],
      "required": ["justification", "evidence_refs", "confidence", "score"],
      "description": "порядок полей намеренный: сначала обоснование и ссылки, балл — последним",
      "properties": {
        "justification": {
          "type": "string",
          "description": "чем кандидат совпал и чем разошёлся с портретом; со ссылкой на наблюдаемое, без общих впечатлений"
        },
        "evidence_refs": {
          "type": "array",
          "minItems": 1,
          "items": { "type": "string" },
          "description": "идентификаторы постов или источников из входных данных"
        },
        "confidence": { "type": "string", "enum": ["high", "medium", "low"] },
        "score": { "type": "integer", "minimum": 0, "maximum": 100 }
      }
    }
  }
}
```

---

## 8. Чеклист перед выдачей ответа

1. В каждом `justification` названо и совпадение, и расхождение — не только
   хорошее. Обоснование ссылается на наблюдаемое, а не на впечатление.
2. Все `evidence_refs` и `source_ref` указывают на существующие во входе
   идентификаторы. Ни одного придуманного поста.
3. Балл выше 80 подкреплён минимум тремя ссылками.
4. Нулевые просмотры Instagram нигде не использованы как аргумент.
5. Вирусные Shorts не помечены как накрутка.
6. Красные флаги содержат числа, а не подозрения.
7. Жёсткие правила раздела 5 применены; при срабатывании — названы
   в `verdict_reason`.
8. `score_breakdown` — арифметически верная формула, дающая `total_score`.
9. Оценка не зависит от порядка обработки: нигде нет сравнений с другими
   кандидатами.
10. Ответ — валидный JSON, один объект, без обёртки в ```` ``` ````.
