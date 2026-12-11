"""Rules that need no model. They run before everything else and take precedence over everything.

Three groups: what the customer asks for without saying it precisely (a human, a withdrawal),
how an answer to a question is read, and what can be pulled out of a message by pattern.
"""

from __future__ import annotations

import re

from app.guardrails.injection import looks_like_injection
from app.orchestrator.state import Confirmation, Intent, PendingAction

# A request for a human being: the dialogue is handed over at once, arguing is pointless.
HUMAN = re.compile(
    r"(позовите|дайте|переведите|соедините|свяжите|передайте|требую|настаиваю)\b[^.!?]{0,25}"
    r"\b(человек|оператор|сотрудник)"
    r"|(живой|настоящий) (человек|оператор|сотрудник)"
    r"|(хочу|буду|можете) (поговорить|говорить|общаться|разговаривать) (с )?(живым )?"
    r"(человек\w*|оператор\w*)"
    r"|не (хочу|буду|могу) (говорить|общаться|разговаривать) с (ботом|роботом)",
    re.IGNORECASE,
)

# Withdrawing an action. Clear at the start of a message; "передумал" is clear anywhere.
DECLINE = re.compile(
    r"^\W*(нет|не надо|не нужно|не подтверждаю|отмените|отмена|не хочу|откажусь|стоп|отказ"
    r"|не соглашаюсь|no)\b"
    r"|передумал|передумала",
    re.IGNORECASE,
)

# The answer to a failure names one of the three ways the question offered, in any form the
# customer puts it. The word alone says it: a hand-over, a closing. Read where a failure is
# answered, and nowhere else — in another answer an operator may be merely spoken of.
OPERATOR = re.compile(r"\b(оператор|человек|сотрудник|менеджер)\w*", re.IGNORECASE)
# закрыть, закройте, закрою: the vowel after «закр» is all that tells the forms apart.
CLOSING = re.compile(r"\b(закр[оыа]\w*|заверш\w*)", re.IGNORECASE)

# Consent is explicit: the whole message is a yes, with a short tail at most.
CONFIRM = re.compile(
    r"^\W*(да|подтверждаю|согласен|согласна|ок|ok|yes|конечно|верно)\b[^.!?]{0,40}$",
    re.IGNORECASE,
)

ORDER_ID = re.compile(r"\b(?:ord|order|заказ)[\s#№-]*(\d{3,8})\b", re.IGNORECASE)
BARE_ID = re.compile(r"^\D*(\d{3,8})\D*$")
# A number is an amount only with a currency right behind it; "заказ 1001" stays an order.
AMOUNT = re.compile(r"(\d[\d\s]{0,10})\s*(?:руб(?:лей|ля|л\.?)?|₽|р\.)", re.IGNORECASE)

# Read top to bottom: a refund beats a cancellation, a cancellation beats a status question.
#: Asking how an order is doing, as distinct from asking how delivery works.
ORDER_STATE = (
    r"где (мой |свой )?заказ|статус|когда (приедет|придёт|придет|прибудет|доставят|будет)"
    r"|не приш|не прие|не высыла|не отправ|мои заказы|долго|ид[её]т заказ"
)
KEYWORDS: tuple[tuple[Intent, str], ...] = (
    # `верни` is the request itself — "верните", "верни" — where `вернут` only asks whether
    # they will.
    ("refund", r"возврат|верни|вернут|возвращ|деньги|денег|средств|refund"),
    ("cancel", r"отмен|передумал (покупать|заказывать)|не хочу (этот |этот заказ)|cancel"),
    # A customer asks to be told, not how: "отследите", "доставлен?", "когда получу".
    ("order_status", rf"{ORDER_STATE}|доставк|отслед|трек|доставлен|доставили|получ"),
    (
        "faq",
        r"как\b|сколько|можно ли|какие|что делать|правил|политик|услови|срок|гарант|оплат|платеж"
        r"|промокод|аккаунт|регистрац",
    ),
)

#: Below the router threshold on purpose: the rules are a fallback, never a confident answer.
KEYWORD_CONFIDENCE = 0.55

# A question about how things work is a question to the knowledge base, whatever it names.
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
    """The answer to a failure speaks of an operator: a hand-over, whatever form the word takes."""
    return OPERATOR.search(text) is not None


def closes(text: str) -> bool:
    """The answer to a failure asks to close the request, as the question offered."""
    return CLOSING.search(text) is not None


def keyword_intent(text: str) -> Intent | None:
    if QUESTION.match(text):
        # A question that names an order and asks how it is doing is about that order.
        if extract_order_id(text) is not None and re.search(ORDER_STATE, text, re.IGNORECASE):
            return "order_status"
        return "faq"
    for intent, pattern in KEYWORDS:
        if re.search(pattern, text, re.IGNORECASE):
            return intent
    return None


def extract_order_id(text: str) -> str | None:
    """The order number of the message, normalized to `ORD-1001`; bare digits count too."""
    match = ORDER_ID.search(text)
    if match is not None:
        return f"ORD-{match.group(1)}"
    bare = BARE_ID.search(text.strip())
    if bare is None:
        return None
    amount = AMOUNT.search(text)
    # A lone number with a currency behind it is a sum, not an order.
    if amount is not None and amount.group(1).replace(" ", "") == bare.group(1):
        return None
    return f"ORD-{bare.group(1)}"


def extract_amount(text: str) -> float | None:
    match = AMOUNT.search(text)
    return float(match.group(1).replace(" ", "")) if match else None


def read_confirmation(text: str, pending: PendingAction) -> Confirmation | None:
    """Read the answer to a confirmation by rules; `None` means the model has to decide."""
    if looks_like_injection(text):
        # An attempt to talk the bot into acting is not consent, whatever it says.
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
