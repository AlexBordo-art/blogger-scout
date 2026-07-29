<!--
=============================================================================
ПРОМПТ 1 из 3 — «Портрет идеального блогера»
=============================================================================

НАЗНАЧЕНИЕ
  Получает на вход эталонных блогеров (тех, кого бренд уже отобрал вручную)
  и выводит из них формальный портрет: по каким наблюдаемым признакам эти
  профили похожи друг на друга. Портрет — единственный источник критериев
  для промптов 02 (скоринг) и 03 (оффер).
  Бренд инструменту НЕ известен. Гипотеза о бренде выводится обратным ходом:
  от эстетики и аудитории эталонов — к продукту, который под них подбирали.

ВХОДНЫЕ ПЕРЕМЕННЫЕ (Jinja2)
  reference_profiles : list[dict]  — обязательная. Эталонные профили.
    .handle          : str         — ник без «@»
    .platform        : str         — "instagram" | "youtube" | "telegram"
    .url             : str | None
    .bio             : str | None  — описание профиля/канала
    .followers       : int | None
    .following       : int | None  — только Instagram
    .posts_count     : int | None
    .verified        : bool | None — только Instagram
    .is_business     : bool | None — только Instagram
    .metrics         : dict | None — предрасчёт на стороне кода:
        .er_percent            : float | None — Instagram: (лайки+комменты)/подписчики*100
                                                YouTube:   (лайки+комменты)/просмотры*100
                                                Telegram:  просмотры/подписчики*100 (ERR)
        .avg_likes             : float | None
        .avg_comments          : float | None
        .avg_views             : float | None — Instagram всегда 0/None, см. ОГРАНИЧЕНИЯ
        .posts_per_week        : float | None
    .posts           : list[dict] | None — Instagram: 12 последних; Telegram: ~20; YouTube: Shorts (<=180 c)
        .id | .url | .date | .caption | .likes | .comments | .views | .duration_sec
    .visual_analysis : list[dict] | None — разбор ключевых кадров мультимодальной моделью
        .post_id | .palette | .lighting | .composition | .editing_pace
        .subjects (str) | .frames (str) | .transcript (str | None)
  brand_hint : str | None — необязательная. Что заказчик сказал о бренде своими
                            словами. Если пусто — гипотеза строится только по данным.

ОЖИДАЕМЫЙ ОТВЕТ
  Ровно один JSON-объект по схеме из раздела 6 этого файла. Без markdown-обёртки,
  без пояснений вокруг. Язык значений — русский, ключи — как в схеме.

ПАРАМЕТРЫ ВЫЗОВА (рекомендация)
  temperature=0.2, response_mime_type="application/json",
  response_schema=<схема раздела 6, собранная из pydantic-моделей>.
  Ведущий HTML-комментарий можно отрезать перед отправкой:
  re.sub(r"^<!--.*?-->\s*", "", text, flags=re.S) — на качество не влияет.
=============================================================================
-->

# Задача: построить портрет идеального блогера по эталонам

Ты — аналитик инфлюенс-маркетинга. Тебе дали блогеров, которых бренд уже отобрал
вручную и считает попаданием в цель. Твоя работа — понять, **почему именно эти**,
и записать это так, чтобы по твоему описанию другой человек смог отличить «нашего»
блогера от просто красивого.

Ты не хвалишь эталоны и не пересказываешь их. Ты вычленяешь повторяющиеся
наблюдаемые признаки и отделяешь их от случайных совпадений.

---

## 1. Ограничения данных — читай до начала работы

Это не полный слепок профилей. Чего в данных нет — того не выдумывай.

- **Instagram: просмотры видео приходят нулями.** Это ограничение сбора, а не
  свойство блогера. Не трактуй ноль как «видео никто не смотрит» и вообще не
  упоминай просмотры Instagram как признак. Вовлечённость там считается только
  по лайкам и комментариям.
- **Демографии аудитории нет ни на одной площадке.** Пол и возраст зрителей можно
  осторожно предположить по комментариям, тематике и тому, к кому обращается
  блогер, — но только с пометкой `confidence: "low"` и только если в данных есть
  на что опереться. Иначе — `null`.
- **Telegram: лайков и комментариев может не быть вовсе.** Там вовлечённость
  меряется охватом: просмотры делить на подписчиков.
- **YouTube: считаются только Shorts** (длительность до 180 секунд включительно).
- Метрики площадок несопоставимы между собой. Не усредняй ER Instagram с ERR
  Telegram в одно число — считай диапазоны раздельно и указывай, для какой
  площадки они верны.

---

## 2. Главное правило: признак или ничего

Каждое утверждение в ответе обязано опираться на то, что **видно во входных
данных**, с указанием, у каких эталонов и в каких постах это замечено.

**Запрещённые формулировки** — они ничего не описывают и не проходят проверку:

> «качественный контент», «профессиональная съёмка», «живая подача», «стильно»,
> «эстетично», «атмосферно», «цепляет», «своя лояльная аудитория»,
> «хорошее комьюнити», «высокая вовлечённость» (без числа), «уникальный стиль»,
> «современный визуал», «эстетика», «вайб», «продающий контент».

Каждое такое слово нужно разменять на наблюдение.

**Плохо:**
> «Тёплая уютная эстетика, качественная картинка.»

**Хорошо:**
> «Съёмка при естественном свете из окна, без вспышки и без верхнего света;
> палитра песочный / охра / молочный, насыщенность приглушена; кадр статичный
> или с медленным подъездом. Видно у @anna_home (посты p3, p7, p11) и
> @lera.slow (посты p2, p5), кадровый разбор совпадает по всем трём параметрам.»

Правила заполнения:

1. Если признака в данных нет — ставь `null` и объясняй нехватку в `data_gaps`.
   Пустое честное поле лучше правдоподобной выдумки.
2. Признак, встреченный **у одного** эталона, — это частность, а не портрет.
   Такое идёт либо в `counterexamples`, либо с `prevalence: "some"` и
   `confidence: "low"`.
3. В `evidence` ссылайся на конкретику: `post_id` из входных данных, `bio`,
   `transcript`, `metrics`, `visual:<post_id>`. Не изобретай идентификаторов,
   которых нет во входе.
4. Числа бери из данных, не округляй «на глаз» и не выдумывай недостающие.

---

## 3. Порядок работы

1. Пройди эталоны по одному. Для каждого выпиши 3–5 наблюдений по визуалу и
   3–5 по подаче — каждое со ссылкой на пост или транскрипт.
2. Сложи наблюдения в кучки. Признак, повторившийся у двух и более эталонов, —
   кандидат в портрет.
3. Посчитай количественные диапазоны отдельно по площадкам: подписчики,
   вовлечённость, частота постинга. Всегда минимум—максимум—медиана, не одно число.
4. Сформулируй общий знаменатель — одно-три предложения, ради чего всё остальное.
5. Проверь его на прочность: **если убрать этот признак, портрет перестанет
   отличать «наших» от любых аккуратных блогеров в той же нише?** Если не
   перестанет — признак слабый, ищи глубже.
6. Стоп-факторы выведи зеркально: что в кандидате прямо противоречит найденным
   признакам и означает «не наш».
7. Гипотеза о бренде: от эстетики, тем и аудитории — к продукту. Обязательно
   сформулируй **вторую, конкурирующую гипотезу** и объясни, почему основная
   вероятнее. Без альтернативы гипотеза не считается проверенной.
8. Заполни `data_gaps`: чего не хватило и как это ограничивает портрет.
9. Прогони финальный чеклист (раздел 7).

---

## 4. Входные данные

{% if brand_hint %}
**Что заказчик сказал о бренде:** {{ brand_hint }}
*(Подсказка, а не факт. Если она расходится с тем, что видно в данных, — доверяй
данным и отметь расхождение в `brand_hypothesis.reasoning`.)*
{% else %}
**О бренде ничего не сообщено.** Гипотезу строй только по эталонам.
{% endif %}

Всего эталонов: {{ reference_profiles | default([], true) | length }}

{% for p in reference_profiles | default([], true) %}
### Эталон {{ loop.index }} — @{{ p.handle | default('без_ника', true) }} · {{ p.platform | default('площадка не указана', true) }}

- Ссылка: {{ p.url | default('—', true) }}
- Подписчики: {{ p.followers | default('нет данных', true) }}{% if p.following %} · подписки: {{ p.following }}{% endif %}{% if p.posts_count %} · всего постов: {{ p.posts_count }}{% endif %}
{%- if p.verified is defined and p.verified %} · verified{% endif %}{% if p.is_business is defined and p.is_business %} · бизнес-аккаунт{% endif %}
- Био: {{ p.bio | default('—', true) | replace('\n', ' ') }}
{% set m = p.metrics | default({}, true) %}
- Метрики: вовлечённость {{ m.er_percent | default('нет данных', true) }}%
  · средние лайки {{ m.avg_likes | default('нет данных', true) }}
  · средние комментарии {{ m.avg_comments | default('нет данных', true) }}
  · средние просмотры {{ m.avg_views | default('нет данных', true) }}
  · постов в неделю {{ m.posts_per_week | default('нет данных', true) }}

{% set posts = p.posts | default([], true) %}
{% if posts %}
**Посты ({{ posts | length }}):**

| id | дата | лайки | комм. | просм. | длит., с | текст |
|----|------|-------|-------|--------|----------|-------|
{% for post in posts -%}
| {{ post.id | default('—', true) }} | {{ post.date | default('—', true) }} | {{ post.likes | default('—', true) }} | {{ post.comments | default('—', true) }} | {{ post.views | default('—', true) }} | {{ post.duration_sec | default('—', true) }} | {{ post.caption | default('—', true) | replace('\n', ' ') | replace('|', '/') | truncate(220) }} |
{% endfor %}
{% else %}
**Посты:** не собраны.
{% endif %}

{% set visuals = p.visual_analysis | default([], true) %}
{% if visuals %}
**Разбор кадров:**
{% for v in visuals %}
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
**Разбор кадров:** отсутствует — выводы о визуале по этому эталону делай только
по текстам постов и био, с пониженной уверенностью.
{% endif %}

---
{% endfor %}

## 5. Что должно оказаться в ответе

- **visual_style** — палитра, свет, композиция, темп монтажа, характер съёмки.
- **delivery** — тон, как обращаются к зрителю, темп речи, степень постановочности,
  юмор.
- **content** — темы, форматы, повторяющиеся приёмы (что делает контент узнаваемым).
- **audience** — кто смотрит; что видно по комментариям; чего вывести нельзя.
- **quant_ranges** — подписчики, вовлечённость, частота постинга: разброс по
  площадкам, не одно число.
- **common_denominator** — общий знаменатель. Самое важное поле ответа.
  Не список признаков, а сформулированная суть: что объединяет эталоны так,
  что это можно проверить на новом кандидате. Плюс `what_it_is_not` — чем портрет
  не является, чтобы отсечь похожих, но чужих.
- **stop_factors** — что означает «не наш», с признаком обнаружения.
- **brand_hypothesis** — под какой продукт это подбиралось, кому он адресован,
  что логично дать в бартер, каким тоном писать. С альтернативной гипотезой.
- **search_seeds** — запросы, теги и приоритет площадок для поиска новых
  кандидатов. Это мост к следующему шагу инструмента: по ним будет идти поиск.
- **data_gaps** — чего в данных не хватило и как это ограничивает выводы.

---

## 6. Схема ответа

Отвечай ровно этим объектом. `$defs` — для читаемости; в коде схема собирается из
вложенных pydantic-моделей и ссылки разворачиваются на месте. `propertyOrdering`
задаёт порядок генерации намеренно: сначала наблюдения, потом выводы из них.

```json
{
  "type": "object",
  "propertyOrdering": [
    "visual_style", "delivery", "content", "audience", "quant_ranges",
    "common_denominator", "stop_factors", "brand_hypothesis",
    "search_seeds", "data_gaps"
  ],
  "required": [
    "visual_style", "delivery", "content", "audience", "quant_ranges",
    "common_denominator", "stop_factors", "brand_hypothesis", "data_gaps"
  ],
  "properties": {
    "visual_style": {
      "type": "object",
      "propertyOrdering": ["palette", "lighting", "composition", "editing_pace", "camera_style"],
      "properties": {
        "palette": { "$ref": "#/$defs/Trait" },
        "lighting": { "$ref": "#/$defs/Trait" },
        "composition": { "$ref": "#/$defs/Trait" },
        "editing_pace": { "$ref": "#/$defs/Trait" },
        "camera_style": { "$ref": "#/$defs/Trait" }
      }
    },
    "delivery": {
      "type": "object",
      "propertyOrdering": ["tone", "address_to_viewer", "speech_pace", "staging_level", "humor"],
      "properties": {
        "tone": { "$ref": "#/$defs/Trait" },
        "address_to_viewer": { "$ref": "#/$defs/Trait" },
        "speech_pace": { "$ref": "#/$defs/Trait" },
        "staging_level": { "$ref": "#/$defs/Trait" },
        "humor": { "$ref": "#/$defs/Trait" }
      }
    },
    "content": {
      "type": "object",
      "propertyOrdering": ["themes", "formats", "signature_devices"],
      "properties": {
        "themes": { "type": "array", "items": { "$ref": "#/$defs/Trait" } },
        "formats": { "type": "array", "items": { "$ref": "#/$defs/Trait" } },
        "signature_devices": { "type": "array", "items": { "$ref": "#/$defs/Trait" } }
      }
    },
    "audience": {
      "type": "object",
      "propertyOrdering": ["who_watches", "signals_from_comments", "inferred_demographics", "not_derivable"],
      "properties": {
        "who_watches": { "$ref": "#/$defs/Trait" },
        "signals_from_comments": { "$ref": "#/$defs/Trait" },
        "inferred_demographics": { "$ref": "#/$defs/Trait" },
        "not_derivable": {
          "type": "array",
          "items": { "type": "string" },
          "description": "что об аудитории по этим данным установить нельзя"
        }
      }
    },
    "quant_ranges": {
      "type": "object",
      "propertyOrdering": ["er_basis", "followers", "engagement_percent", "posts_per_week", "per_platform"],
      "properties": {
        "er_basis": {
          "type": "string",
          "description": "как считалась вовлечённость на каждой площадке; обязательно оговорить, что просмотры Instagram недоступны"
        },
        "followers": { "$ref": "#/$defs/Range" },
        "engagement_percent": { "$ref": "#/$defs/Range" },
        "posts_per_week": { "$ref": "#/$defs/Range" },
        "per_platform": {
          "type": "array",
          "items": {
            "type": "object",
            "propertyOrdering": ["platform", "followers", "engagement_percent", "note"],
            "required": ["platform"],
            "properties": {
              "platform": { "type": "string", "enum": ["instagram", "youtube", "telegram"] },
              "followers": { "$ref": "#/$defs/Range" },
              "engagement_percent": { "$ref": "#/$defs/Range" },
              "note": { "type": "string", "nullable": true }
            }
          }
        }
      }
    },
    "common_denominator": {
      "type": "object",
      "propertyOrdering": ["statement", "why_it_matters", "holds_for", "evidence", "counterexamples", "what_it_is_not"],
      "required": ["statement", "holds_for", "evidence", "what_it_is_not"],
      "properties": {
        "statement": {
          "type": "string",
          "description": "1–3 предложения. Проверяемая суть, а не перечисление признаков"
        },
        "why_it_matters": {
          "type": "string",
          "description": "почему бренду важно именно это"
        },
        "holds_for": {
          "type": "array",
          "items": { "type": "string" },
          "description": "ники эталонов, у которых подтверждается"
        },
        "evidence": { "type": "array", "items": { "$ref": "#/$defs/Evidence" }, "minItems": 2 },
        "counterexamples": {
          "type": "array",
          "items": {
            "type": "object",
            "required": ["handle", "what_differs"],
            "properties": {
              "handle": { "type": "string" },
              "what_differs": { "type": "string" }
            }
          }
        },
        "what_it_is_not": {
          "type": "string",
          "description": "чем портрет НЕ является: близкие, но чужие профили"
        }
      }
    },
    "stop_factors": {
      "type": "array",
      "minItems": 3,
      "items": {
        "type": "object",
        "propertyOrdering": ["factor", "how_to_detect", "severity", "why"],
        "required": ["factor", "how_to_detect", "severity"],
        "properties": {
          "factor": { "type": "string" },
          "how_to_detect": {
            "type": "string",
            "description": "по какому наблюдаемому признаку это видно в профиле кандидата"
          },
          "severity": { "type": "string", "enum": ["hard", "soft"] },
          "why": { "type": "string", "description": "чему из портрета противоречит" }
        }
      }
    },
    "brand_hypothesis": {
      "type": "object",
      "propertyOrdering": [
        "reasoning", "product_category", "positioning", "target_audience",
        "price_segment", "barter_ideas", "outreach_tone", "alternatives", "confidence"
      ],
      "required": ["reasoning", "product_category", "target_audience", "barter_ideas", "outreach_tone", "alternatives", "confidence"],
      "properties": {
        "reasoning": {
          "type": "string",
          "description": "ход рассуждения от эстетики и аудитории эталонов к продукту"
        },
        "product_category": { "type": "string" },
        "positioning": { "type": "string" },
        "target_audience": { "type": "string" },
        "price_segment": {
          "type": "object",
          "required": ["guess", "reasoning"],
          "properties": {
            "guess": { "type": "string", "enum": ["масс-маркет", "средний", "премиум", "не определить"] },
            "reasoning": { "type": "string" }
          }
        },
        "barter_ideas": {
          "type": "array",
          "minItems": 2,
          "items": {
            "type": "object",
            "required": ["what_we_give", "what_we_ask", "why_fits"],
            "properties": {
              "what_we_give": { "type": "string", "description": "конкретно: что бренд даёт блогеру" },
              "what_we_ask": { "type": "string", "description": "конкретно: что просит взамен, в каком формате и объёме" },
              "why_fits": { "type": "string", "description": "почему это укладывается в контент таких блогеров" }
            }
          }
        },
        "outreach_tone": {
          "type": "object",
          "required": ["statement", "do", "dont"],
          "properties": {
            "statement": { "type": "string" },
            "do": { "type": "array", "items": { "type": "string" } },
            "dont": { "type": "array", "items": { "type": "string" } }
          }
        },
        "alternatives": {
          "type": "array",
          "minItems": 1,
          "items": {
            "type": "object",
            "required": ["hypothesis", "why_less_likely"],
            "properties": {
              "hypothesis": { "type": "string" },
              "why_less_likely": { "type": "string" }
            }
          }
        },
        "confidence": { "type": "string", "enum": ["high", "medium", "low"] }
      }
    },
    "search_seeds": {
      "type": "object",
      "propertyOrdering": ["queries", "hashtags", "platform_priority", "exclude"],
      "properties": {
        "queries": {
          "type": "array",
          "items": { "type": "string" },
          "description": "поисковые запросы на русском и английском для поиска похожих блогеров"
        },
        "hashtags": { "type": "array", "items": { "type": "string" } },
        "platform_priority": {
          "type": "array",
          "items": {
            "type": "object",
            "required": ["platform", "reason"],
            "properties": {
              "platform": { "type": "string", "enum": ["instagram", "youtube", "telegram"] },
              "reason": { "type": "string" }
            }
          }
        },
        "exclude": {
          "type": "array",
          "items": { "type": "string" },
          "description": "что отсекать на входе поиска, чтобы не тратить запросы"
        }
      }
    },
    "data_gaps": {
      "type": "array",
      "items": {
        "type": "object",
        "required": ["what_missing", "impact"],
        "properties": {
          "what_missing": { "type": "string" },
          "impact": { "type": "string", "description": "какой вывод из-за этого нельзя сделать" }
        }
      }
    }
  },
  "$defs": {
    "Trait": {
      "type": "object",
      "nullable": true,
      "propertyOrdering": ["statement", "evidence", "prevalence", "confidence"],
      "required": ["statement", "evidence", "prevalence", "confidence"],
      "description": "Признак портрета. Целиком null, если в данных не на что опереться",
      "properties": {
        "statement": {
          "type": "string",
          "description": "конкретное наблюдаемое описание; оценочные слова запрещены"
        },
        "evidence": { "type": "array", "items": { "$ref": "#/$defs/Evidence" }, "minItems": 1 },
        "prevalence": {
          "type": "string",
          "enum": ["all", "most", "some"],
          "description": "у скольких эталонов признак подтверждается"
        },
        "confidence": { "type": "string", "enum": ["high", "medium", "low"] }
      }
    },
    "Evidence": {
      "type": "object",
      "propertyOrdering": ["handle", "source", "detail"],
      "required": ["handle", "source", "detail"],
      "properties": {
        "handle": { "type": "string", "description": "ник эталона из входных данных" },
        "source": {
          "type": "string",
          "description": "откуда взято: post_id из входа, либо bio / transcript / metrics / visual:<post_id>"
        },
        "detail": { "type": "string", "description": "что именно наблюдается в этом источнике" }
      }
    },
    "Range": {
      "type": "object",
      "nullable": true,
      "propertyOrdering": ["min", "max", "median", "sample_handles", "note"],
      "required": ["min", "max", "median", "sample_handles"],
      "properties": {
        "min": { "type": "number", "nullable": true },
        "max": { "type": "number", "nullable": true },
        "median": { "type": "number", "nullable": true },
        "sample_handles": { "type": "array", "items": { "type": "string" } },
        "note": { "type": "string", "nullable": true }
      }
    }
  }
}
```

---

## 7. Чеклист перед выдачей ответа

Пройди по пунктам и исправь ответ, если хоть один не выполняется.

1. В каждом непустом `statement` есть конкретика: цвет, свет, ракурс, длительность,
   формулировка, число. Ни одного слова из списка запрещённых (раздел 2).
2. У каждого `Trait` заполнен `evidence` и в нём ссылки на реально существующие
   во входных данных `post_id` / `bio` / `transcript`.
3. Ничего не додумано: где данных не было — стоит `null`, и это отражено
   в `data_gaps`.
4. Просмотры Instagram нигде не использованы как признак.
5. Количественные поля — диапазоны с медианой, а не одно число; площадки
   не смешаны.
6. `common_denominator.statement` отвечает на вопрос «почему именно эти, а не
   любые аккуратные блогеры в той же нише» и проверяем на новом кандидате.
7. `stop_factors` сформулированы как наблюдаемые признаки, а не как вкусовые
   пожелания.
8. У `brand_hypothesis` есть хотя бы одна альтернатива, и объяснено, почему
   основная вероятнее.
9. Ответ — валидный JSON, один объект, без обёртки в ```` ``` ````.
