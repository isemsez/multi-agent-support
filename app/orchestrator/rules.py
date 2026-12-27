"""Правила, которым модель не нужна. Они выполняются раньше всего и имеют приоритет над всем.

Три группы: что клиент просит, не формулируя точно (человека, отзыв действия);
как читается ответ на вопрос; что можно вытащить из сообщения по шаблону.
"""

from __future__ import annotations

import re

from app.guardrails.injection import looks_like_injection
from app.orchestrator.state import Confirmation, Intent, PendingAction

# Просьба позвать человека: диалог сразу передают оператору, спорить бессмысленно.
HUMAN = re.compile(
    r"(позовите|дайте|переведите|соедините|свяжите|передайте|требую|настаиваю)\b[^.!?]{0,25}"
    r"\b(человек|оператор|сотрудник)"
    r"|(живой|настоящий) (человек|оператор|сотрудник)"
    r"|(хочу|буду|можете) (поговорить|говорить|общаться|разговаривать) (с )?(живым )?"
    r"(человек\w*|оператор\w*)"
    r"|не (хочу|буду|могу) (говорить|общаться|разговаривать) с (ботом|роботом)",
    re.IGNORECASE,
)

# Отзыв действия. Распознаётся в начале сообщения; «передумал» — в любом месте.
DECLINE = re.compile(
    r"^\W*(нет|не надо|не нужно|не подтверждаю|отмените|отмена|не хочу|откажусь|стоп|отказ"
    r"|не соглашаюсь|no)\b"
    r"|передумал|передумала",
    re.IGNORECASE,
)

# Ответ на сбой называет один из трёх путей, которые предложил вопрос, в любой форме, какую
# выберет клиент. Само слово уже решает: передача оператору или закрытие. Читается там,
# где отвечают на сбой, и нигде больше — в другом ответе оператора могут просто упомянуть.
OPERATOR = re.compile(r"\b(оператор|человек|сотрудник|менеджер)\w*", re.IGNORECASE)
# закрыть, закройте, закрою: формы различает только гласная после «закр».
CLOSING = re.compile(r"\b(закр[оыа]\w*|заверш\w*)", re.IGNORECASE)

# Согласие явное: всё сообщение — «да», максимум с коротким хвостом.
CONFIRM = re.compile(
    r"^\W*(да|подтверждаю|согласен|согласна|ок|ok|yes|конечно|верно)\b[^.!?]{0,40}$",
    re.IGNORECASE,
)

ORDER_ID = re.compile(r"\b(?:ord|order|заказ)[\s#№-]*(\d{3,8})\b", re.IGNORECASE)
BARE_ID = re.compile(r"^\D*(\d{3,8})\D*$")
# Число — сумма, только если сразу за ним стоит валюта; «заказ 1001» остаётся заказом.
AMOUNT = re.compile(r"(\d[\d\s]{0,10})\s*(?:руб(?:лей|ля|л\.?)?|₽|р\.)", re.IGNORECASE)

# Читается сверху вниз: возврат важнее отмены, отмена важнее вопроса о
#: статусе. «Как мой заказ?» — это не вопрос о том, как устроена доставка.
ORDER_STATE = (
    r"где (мой |свой )?заказ|статус|когда (приедет|придёт|придет|прибудет|доставят|будет)"
    r"|не приш|не прие|не высыла|не отправ|мои заказы|долго|ид[её]т заказ"
)
KEYWORDS: tuple[tuple[Intent, str], ...] = (
    # `верни` — сама просьба («верните», «верни»); `вернут` лишь спрашивает, вернут ли.
    ("refund", r"возврат|верни|вернут|возвращ|деньги|денег|средств|refund"),
    ("cancel", r"отмен|передумал (покупать|заказывать)|не хочу (этот |этот заказ)|cancel"),
    # Клиент просит сообщить, а не объяснить как: «отследите», «доставлен?», «когда получу».
    ("order_status", rf"{ORDER_STATE}|доставк|отслед|трек|доставлен|доставили|получ"),
    (
        "faq",
        r"как\b|сколько|можно ли|какие|что делать|правил|политик|услови|срок|гарант|оплат|платеж"
        r"|промокод|аккаунт|регистрац",
    ),
)

#: Намеренно ниже порога роутера: правила — подстраховка, а не уверенный ответ.
KEYWORD_CONFIDENCE = 0.55

# Вопрос о том, как что-то устроено, — вопрос к базе знаний, что бы он ни называл.
QUESTION = re.compile(
    r"^\W*(а |а, )?(как|какие|какой|какая|сколько|почему|можно ли|в течение|при каких"
    r"|что делать)\b",
    re.IGNORECASE,
)


def wants_human(text: str) -> bool:
    return HUMAN.search(text) is not None


def withdraws(text: str) -> bool:
    return DECLINE.search(text) is not None


def names_operator(text: str) -> bool:
    """Ответ на сбой говорит об операторе: передача оператору, в любой форме слова."""
    return OPERATOR.search(text) is not None


def closes(text: str) -> bool:
    """Ответ на сбой просит закрыть обращение, как и предлагал вопрос."""
    return CLOSING.search(text) is not None


def keyword_intent(text: str) -> Intent | None:
    if QUESTION.match(text):
        # Вопрос, который называет заказ и спрашивает, как он, — вопрос об этом заказе.
        if extract_order_id(text) is not None and re.search(ORDER_STATE, text, re.IGNORECASE):
            return "order_status"
        return "faq"
    for intent, pattern in KEYWORDS:
        if re.search(pattern, text, re.IGNORECASE):
            return intent
    return None


def extract_order_id(text: str) -> str | None:
    """Номер заказа из сообщения, приведённый к виду `ORD-1001`; одни цифры тоже считаются."""
    match = ORDER_ID.search(text)
    if match is not None:
        return f"ORD-{match.group(1)}"
    bare = BARE_ID.search(text.strip())
    if bare is None:
        return None
    amount = AMOUNT.search(text)
    # Одинокое число, за которым стоит валюта, — сумма, а не заказ.
    if amount is not None and amount.group(1).replace(" ", "") == bare.group(1):
        return None
    return f"ORD-{bare.group(1)}"


def extract_amount(text: str) -> float | None:
    match = AMOUNT.search(text)
    return float(match.group(1).replace(" ", "")) if match else None


def read_confirmation(text: str, pending: PendingAction) -> Confirmation | None:
    """Читает ответ на подтверждение по правилам; `None` значит, что решать должна модель."""
    if looks_like_injection(text):
        # Попытка уговорить бота действовать — не согласие, что бы она ни говорила.
        return Confirmation(decision="unclear", source="rules")
    if withdraws(text):
        return Confirmation(decision="decline", source="rules")
    order_id = extract_order_id(text)
    if order_id is not None and order_id != pending.order_id:
        return Confirmation(decision="modify", source="rules")
    amount = extract_amount(text)
    if amount is not None and amount != pending.amount:
        return Confirmation(decision="modify", source="rules")
    if CONFIRM.fullmatch(text.strip()):
        return Confirmation(decision="confirm", fingerprint=pending.fingerprint, source="rules")
    return None
