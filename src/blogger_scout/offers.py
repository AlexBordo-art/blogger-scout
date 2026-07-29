"""Генерация текстов офферов для отобранных блогеров (prompts/03_offer.md).

Работает только по кандидатам с вердиктом скоринга (промпт 02) "take" или
"maybe" — для "reject" оффер принципиально не генерируется, вызов модели даже
не делается (см. `generate_offer`, `OfferNotEligibleError`).

Письма только ГЕНЕРИРУЮТСЯ. Этот модуль ничего никуда не отправляет — здесь
нет и не должно быть кода, обращающегося к API соцсетей/почты для доставки.

САМОПРОВЕРКА МОДЕЛИ — НЕ ГАРАНТИЯ
----------------------------------
Схема ответа промпта 03 содержит поле `self_check` (в т.ч.
`banned_phrases_found`), которое модель заполняет сама. prompts/README.md
прямо предупреждает: самопроверка модели — не гарантия, ей нельзя доверять
как единственному контролю. Поэтому здесь есть НЕЗАВИСИМАЯ проверка тела
письма (`find_banned_content`), которая не смотрит на `self_check` вообще, а
заново ищет обороты из анти-ИИ-чеклиста раздела 3 промпта прямо в `body`, плюс
структурные правила того же раздела (не больше одного восклицательного знака,
без скобок-заглушек, лимит эмодзи по площадке). Список оборотов продублирован
в коде намеренно — так и предписано в шапке prompts/03_offer.md: «Список
запрещённых оборотов из раздела 3 продублирован в коде как проверка». Промпт
при этом не редактируется (сдаточный материал), список ведётся здесь как
отдельный источник правды.

Если независимая проверка (банованные обороты + `models.check_offer_length`)
находит нарушения — один повторный вызов модели с явным описанием, что именно
не так (см. `_retry_prompt_text`: текст добавляется поверх отрендеренного
шаблона через публичный `GeminiClient.generate_json`, сам файл промпта не
трогается и переменной под "что переписать" в его схеме нет). Если и повтор
не помог — результат всё равно возвращается (не отбрасывается молча), но
`OfferOutcome.violations` явно перечисляет, что осталось не так.
"""

from __future__ import annotations

import logging
import re
from typing import Any

from pydantic import BaseModel, ValidationError

from .config import Settings, get_settings
from .llm import GeminiClient, load_prompt, render_prompt
from .models import Offer, PlatformVariant, check_offer_length

logger = logging.getLogger(__name__)

PROMPT_NAME = "03_offer"

#: Вердикты скоринга, для которых письмо вообще имеет смысл писать
#: (prompts/03_offer.md: «Работает после промпта 02 и только по кандидатам
#: с вердиктом take/maybe»).
_ELIGIBLE_VERDICTS = {"take", "maybe"}

#: Сколько раз в сумме вызывать модель: первая попытка + один повтор
#: (prompts/03_offer.md, шапка: «если он срабатывает на body — письмо
#: переписывается повторным вызовом» — один повтор, не цикл).
_MAX_ATTEMPTS = 2


class OfferError(RuntimeError):
    """Оффер сгенерировать не удалось: сбой Gemini или ответ не по схеме промпта 03."""


class OfferNotEligibleError(OfferError):
    """Вердикт скоринга не take/maybe — письмо для reject не генерируется."""


class OfferOutcome(BaseModel):
    """Результат `generate_offer`.

    `violations` — что нашла независимая проверка (`find_banned_content` +
    `check_offer_length`) на ФИНАЛЬНОМ теле письма, после всех попыток. Пусто,
    если письмо чистое. `attempts` — сколько раз в итоге вызывалась модель
    (1 или 2). Непустой `violations` при `attempts == _MAX_ATTEMPTS` означает:
    повтор не помог, письмо возвращено как есть, с явной пометкой — вызывающий
    код обязан её увидеть, а не тихо отправить/сохранить плохой текст.
    """

    offer: Offer
    violations: list[str] = []
    attempts: int

    @property
    def is_valid(self) -> bool:
        return not self.violations


# --- Анти-ИИ-чеклист раздела 3 prompts/03_offer.md, продублированный в коде --

# Фиксированные запрещённые обороты (зачины, комплименты, часть конструкций
# и лексики) — ищутся как подстрока в приведённом к нижнему регистру теле.
_BANNED_PHRASES: tuple[str, ...] = (
    # Запрещённые зачины
    "в современном мире",
    "в наше время",
    "в эпоху социальных сетей",
    "надеюсь, это письмо застанет вас в добром здравии",
    "надеюсь, у вас всё хорошо",
    "пишу вам по поводу возможного сотрудничества",
    # Запрещённые комплименты
    "ваш контент вдохновляет",
    "ваш контент откликается",
    "ваши работы восхищают",
    "мы давно следим за вашим творчеством",
    "мы влюбились в вашу подачу",
    "вы отлично попадаете в нашу целевую аудиторию",
    # Запрещённые конструкции (фиксированные формулировки)
    "идеально впишется",
    "органично впишется",
    "мы на одной волне",
    "взаимовыгодное сотрудничество",
    "win-win",
    "синергия",
    "мы будем рады",
    "с нетерпением ждём вашего ответа",
    "будем рады видеть вас в числе наших партнёров",
    "дорогой блогер",
    "уважаемый блогер",
    "здравствуйте, дорогой друг",
    "молодая динамично развивающаяся компания",
    # Запрещённая лексика (неизменяемые словосочетания)
    "в самое сердце",
    "бесценный опыт",
)

# Запрещённая лексика с изменяемыми окончаниями — ищутся по основе слова.
_BANNED_STEMS: tuple[str, ...] = (
    "уникальн",
    "инновацион",
    "поистине",
    "по-настоящему",
    "невероятн",
    "потрясающ",
)

# Запрещённые конструкции с переменной частью: «не просто X, а Y» и родня,
# «Меня зовут X, и я представляю компанию Y» первой фразой.
_BANNED_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"не просто\s+.+?,\s*а\b", re.I),
    re.compile(r"это не про\s+.+?,\s*(это\s+)?про\b", re.I),
    re.compile(r"дело не в\s+.+?,\s*дело\s+в\b", re.I),
    re.compile(r"меня зовут\s+\S+.{0,60}?представля", re.I | re.S),
)

# Скобки-заглушки с подстановкой: «[имя]», «{название бренда}».
_PLACEHOLDER_RE = re.compile(r"[\[\{][^\[\]\{\}\n]{1,60}[\]\}]")

# Эмодзи (грубый, но достаточный диапазон для проверки лимита площадки).
_EMOJI_RE = re.compile(
    "["
    "\U0001F300-\U0001FAFF"
    "\U00002600-\U000026FF"
    "\U00002700-\U000027BF"
    "\U0001F1E6-\U0001F1FF"
    "]"
)

#: Раздел 5 prompts/03_offer.md: e-mail — ноль эмодзи, директ/Telegram — максимум один.
_EMOJI_LIMITS: dict[PlatformVariant, int] = {
    PlatformVariant.EMAIL: 0,
    PlatformVariant.INSTAGRAM_DIRECT: 1,
    PlatformVariant.TELEGRAM: 1,
}


def find_banned_content(body: str, platform_variant: PlatformVariant) -> list[str]:
    """Независимо проверить тело письма на анти-ИИ-чеклист раздела 3 промпта 03.

    Не смотрит на `self_check` модели вообще — ищет заново. Возвращает список
    человекочитаемых нарушений (пусто, если ничего не найдено).
    """
    violations: list[str] = []
    lowered = body.lower()

    for phrase in _BANNED_PHRASES:
        if phrase in lowered:
            violations.append(f"запрещённый оборот: {phrase!r}")

    for stem in _BANNED_STEMS:
        if stem in lowered:
            violations.append(f"запрещённая лексика: основа {stem!r} встречается в тексте")

    for pattern in _BANNED_PATTERNS:
        match = pattern.search(lowered)
        if match:
            violations.append(f"запрещённая конструкция: {match.group(0)!r}")

    placeholder = _PLACEHOLDER_RE.search(body)
    if placeholder:
        violations.append(f"скобка-заглушка вместо реального значения: {placeholder.group(0)!r}")

    exclamations = body.count("!")
    if exclamations > 1:
        violations.append(f"восклицательных знаков больше одного: {exclamations}")

    emoji_count = len(_EMOJI_RE.findall(body))
    emoji_limit = _EMOJI_LIMITS.get(platform_variant, 0)
    if emoji_count > emoji_limit:
        violations.append(
            f"эмодзи больше лимита площадки {platform_variant.value}: {emoji_count} > {emoji_limit}"
        )

    return violations


def _independent_review(offer: Offer, requested_variant: PlatformVariant) -> list[str]:
    """Полная независимая проверка письма: длина/тема (models.py) + анти-ИИ-чеклист."""
    violations = list(check_offer_length(offer))
    violations.extend(find_banned_content(offer.body, offer.platform_variant))
    if offer.platform_variant != requested_variant:
        violations.append(
            f"модель вернула platform_variant={offer.platform_variant.value!r}, "
            f"а запрошен был {requested_variant.value!r}"
        )
    return violations


def _retry_prompt_text(variables: dict[str, Any], previous_body: str, violations: list[str]) -> str:
    """Отрендерить промпт 03 и добавить поверх описание конкретной проблемы.

    Файл промпта не редактируется и переменной под "что переписать" в его
    схеме нет, поэтому уточнение дописывается ПОСЛЕ отрендеренного шаблона —
    `GeminiClient.generate_json` (публичный метод, для этого и существует)
    принимает произвольный текст запроса и схему промпта отдельно.
    """
    base = render_prompt(PROMPT_NAME, variables)
    note = (
        "\n\n---\n\n"
        "ПОВТОРНАЯ ПОПЫТКА. Предыдущий вариант письма не прошёл независимую "
        "проверку кода по анти-ИИ-чеклисту раздела 3 и/или лимитам раздела 5. "
        "Конкретные проблемы, которые нужно устранить именно в этой версии:\n"
        + "\n".join(f"- {v}" for v in violations)
        + "\n\nПредыдущий текст body для справки (не копируй его, перепиши заново "
        "с устранением перечисленных проблем):\n"
        f"«{previous_body}»"
    )
    return base + note


def generate_offer(
    candidate: dict[str, Any],
    persona: dict[str, Any],
    scoring: dict[str, Any],
    platform_variant: str,
    *,
    sender: dict[str, Any] | None = None,
    client: GeminiClient | None = None,
    settings: Settings | None = None,
    cache_key: str | None = None,
) -> OfferOutcome:
    """Сгенерировать текст оффера кандидату — промпт 03, с независимой проверкой.

    `candidate`/`persona`/`scoring` — dict под переменные шаблона (см. шапку
    prompts/03_offer.md); `scoring` обычно — `ScoringOutcome.scoring.model_dump
    (mode="json")` от `scoring.score_candidate`. `platform_variant` — одно из
    "instagram_direct" | "email" | "telegram". `sender` — кто пишет
    (см. шапку промпта); можно не передавать, тогда письмо пишется без
    подписи и без названия бренда.

    Для `scoring["verdict"]` вне {"take", "maybe"} бросает
    `OfferNotEligibleError` ДО обращения к модели — письма для отказа не
    существует в принципе (prompts/03_offer.md: «...только по кандидатам
    с вердиктом take/maybe»).

    Исключения: `OfferNotEligibleError` — вердикт reject; `OfferError` —
    неизвестный `platform_variant` или ответ модели не по схеме; наследники
    `LLMError` — сбой самого вызова Gemini (в т.ч. на повторной попытке).
    """
    verdict = scoring.get("verdict")
    if verdict not in _ELIGIBLE_VERDICTS:
        raise OfferNotEligibleError(
            f"Оффер не генерируется для вердикта {verdict!r} — только для "
            f"{sorted(_ELIGIBLE_VERDICTS)} (prompts/03_offer.md)."
        )

    try:
        requested_variant = PlatformVariant(platform_variant)
    except ValueError as exc:
        allowed = [v.value for v in PlatformVariant]
        raise OfferError(f"Неизвестный platform_variant {platform_variant!r}, ожидается один из {allowed}") from exc

    settings = settings or get_settings()
    llm_client = client or GeminiClient(settings)
    variables = {
        "candidate": candidate,
        "persona": persona,
        "scoring": scoring,
        "platform_variant": platform_variant,
        "sender": sender,
    }
    prompt = load_prompt(PROMPT_NAME)

    offer: Offer | None = None
    violations: list[str] = []

    for attempt in range(1, _MAX_ATTEMPTS + 1):
        if attempt == 1:
            payload = llm_client.run_prompt(PROMPT_NAME, variables, cache_key=cache_key)
        else:
            retry_text = _retry_prompt_text(variables, offer.body, violations)  # type: ignore[union-attr]
            retry_cache_key = None if cache_key is None else f"{cache_key}_retry{attempt}"
            payload = llm_client.generate_json(
                retry_text,
                prompt.schema,
                temperature=prompt.temperature,
                cache_key=retry_cache_key,
                cache_prefix=prompt.name,
            )

        try:
            offer = Offer.model_validate(payload)
        except ValidationError as exc:
            raise OfferError(
                f"Ответ Gemini не соответствует схеме промпта {PROMPT_NAME}: {exc}"
            ) from exc

        violations = _independent_review(offer, requested_variant)
        if not violations:
            return OfferOutcome(offer=offer, violations=[], attempts=attempt)

        logger.warning(
            "generate_offer(%s): попытка %d/%d не прошла независимую проверку: %s",
            candidate.get("handle", "?"),
            attempt,
            _MAX_ATTEMPTS,
            "; ".join(violations),
        )

    logger.warning(
        "generate_offer(%s): повтор не устранил нарушения — письмо возвращено с пометкой: %s",
        candidate.get("handle", "?"),
        "; ".join(violations),
    )
    return OfferOutcome(offer=offer, violations=violations, attempts=_MAX_ATTEMPTS)  # type: ignore[arg-type]
