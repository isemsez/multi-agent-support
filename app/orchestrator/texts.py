"""What the bot says when no model is needed. The model only writes knowledge answers."""

from __future__ import annotations

import re
from datetime import datetime

from app.integrations.errors import ToolError
from app.integrations.tools import ActionResult, EligibilityInfo, OrderInfo
from app.orchestrator.state import PendingAction

STATUS_TEXT = {
    "processing": "в обработке",
    "shipped": "передан в доставку и в пути",
    "delivered": "доставлен",
    "cancelled": "отменён",
}
#: An order can be cancelled while nothing has left the warehouse.
CANCELLABLE_STATUSES = frozenset({"processing"})

SLOT_QUESTIONS = {
    "order_id": "Назовите номер заказа, пожалуйста. Он выглядит так: ORD-1234.",
    "reason": "Укажите причину возврата одним предложением.",
}

DECLINED = "Хорошо, действие отменено. Чем ещё могу помочь?"
STOPPED = "Хорошо. Если понадобится помощь, напишите мне снова."
CLARIFY = (
    "Уточните, пожалуйста: узнать статус заказа, вернуть товар или отменить его? "
    "Если речь о заказе, назовите его номер."
)
CARD_WARNING = (
    "Пожалуйста, не сообщайте данные карты: для решения вопроса они не нужны. "
    "Напишите ещё раз без них."
)
HANDOVER = "Я передал ваше обращение оператору. Номер обращения: {ticket_id}."
UNSURE_ANSWER = (
    "Я не нашёл в базе знаний достаточно надёжного ответа на ваш вопрос и передал его оператору. "
    "Номер обращения: {ticket_id}."
)

_WINDOW = re.compile(r"window_days=(\d+)")


def money(amount: float) -> str:
    """`7 990 ₽` in the Russian manner, with the kopecks only when there are any."""
    whole, kopecks = f"{amount:,.2f}".split(".")
    whole = whole.replace(",", " ")
    return (whole if kopecks == "00" else f"{whole},{kopecks}") + " ₽"


def order_status_answer(order: OrderInfo) -> str:
    lines = [f"Заказ {order.order_id} {STATUS_TEXT.get(order.status, order.status)}."]
    if order.status == "delivered" and order.delivered_at:
        lines.append(f"Дата доставки: {_date(order.delivered_at)}.")
    if order.items:
        items = "; ".join(f"{item.title} — {item.qty} шт" for item in order.items[:3])
        lines.append(f"Состав: {items}.")
    lines.append(f"Оплачено: {money(order.paid_amount)}.")
    return "\n".join(lines)


def _date(moment: datetime) -> str:
    return f"{moment:%d.%m.%Y}"


def not_found(order_id: str) -> str:
    return f"Заказ {order_id} не найден. Проверьте номер: он выглядит так — ORD-1234."


def cannot_cancel(order: OrderInfo) -> str:
    state = STATUS_TEXT.get(order.status, order.status)
    return (
        f"Заказ {order.order_id} {state}, отменить его уже нельзя. "
        "Отменить заказ можно, пока он в обработке."
    )


def action_summary(pending: PendingAction) -> str:
    """The action in words, as the customer confirms it and as the summary repeats it."""
    if pending.action == "create_refund":
        reason = f" Причина: {pending.reason}." if pending.reason else ""
        return f"Возврат {money(pending.amount or 0.0)} за заказ {pending.order_id}.{reason}"
    return f"Отмена заказа {pending.order_id}."


def confirmation_question(pending: PendingAction) -> str:
    summary = pending.summary or ""
    text = f"Подтвердите: {summary[0].lower()}{summary[1:]}"
    if pending.note:
        text += f"\n{pending.note}"
    return text


def refund_created(result: ActionResult) -> str:
    text = f"Возврат {money(result.amount or 0.0)} по заказу {result.order_id} создан."
    if result.reference:
        text += f" Номер возврата: {result.reference}."
    return text + " Срок зачисления денег — по политике возврата."


def order_cancelled(result: ActionResult) -> str:
    return (
        f"Заказ {result.order_id} отменён. Если оплата была списана, "
        "деньги вернутся по политике возврата."
    )


def policy_reason(eligibility: EligibilityInfo) -> str:
    """Why the service refused, in words, with the rule it names."""
    window = _WINDOW.search(eligibility.policy_ref)
    reasons = {
        "ORDER_NOT_DELIVERED": "возврат возможен только после доставки заказа",
        "RETURN_WINDOW_CLOSED": (
            f"срок возврата истёк: вернуть товар можно в течение {window.group(1)} дней "
            "после получения"
            if window
            else "срок возврата истёк"
        ),
        "ALREADY_REFUNDED": "по этому заказу возврат уже сделан",
    }
    base = reasons.get(eligibility.code, "возврат по этому заказу сейчас недоступен")
    return (
        f"Вернуть товар за заказ {eligibility.order_id} сейчас нельзя: "
        f"{base} ({eligibility.policy_ref})."
    )


def cap_note(eligibility: EligibilityInfo) -> str:
    return (
        f"Сервис ограничил сумму: вернуть можно не более {money(eligibility.max_amount)} "
        f"({eligibility.policy_ref})."
    )


def service_down(error: ToolError) -> str:
    return (
        f"{error.customer_message} Повторить попытку, передать обращение оператору "
        "или закрыть запрос?"
    )


def business_failure(error: ToolError) -> str:
    return error.customer_message


def handed_over(ticket_id: str) -> str:
    return HANDOVER.format(ticket_id=ticket_id)


def unsure_answer(ticket_id: str) -> str:
    return UNSURE_ANSWER.format(ticket_id=ticket_id)


def refused_by_policy() -> str:
    return (
        "Я не смог провести подтверждение действия и передал обращение оператору. "
        "Ничего не было исполнено."
    )


def outcome_unknown() -> str:
    return (
        "Сервис не подтвердил выполнение действия, и его результат неизвестен. "
        "Я передал обращение оператору: он проверит состояние заказа. Ничего не повторяйте сами."
    )


TURN_FAILED = (
    "Что-то пошло не так, и я не смог обработать сообщение. Попробуйте ещё раз или напишите позже."
)
START_OVER = (
    "Диалог был начат в предыдущей версии сервиса, и продолжить его нельзя. "
    "Пожалуйста, опишите ваш вопрос заново."
)

ASK_AGAIN = (
    "Не удалось понять ответ. Напишите «да», чтобы подтвердить действие, "
    "или «нет», чтобы отменить его."
)
ASKING_OPERATOR = (
    "Запрос отправлен оператору на проверку. Как только он его одобрит, действие будет выполнено "
    "здесь, в этом диалоге."
)
COMMENT_PASSED = "Сообщение добавлено к вашему обращению. Оператор продолжит диалог здесь."
APPROVAL_EXPIRED = (
    "Время на подтверждение действия истекло, и оно отменено. "
    "Если действие всё ещё нужно, начните его заново."
)


def operator_refused(note: str | None) -> str:
    text = "Оператор не одобрил действие, и оно отменено."
    return f"{text} {note}" if note else text


#: What the API answers when a limit stops a message before the graph runs.
LIMIT_MESSAGES = "Слишком много сообщений за минуту. Попробуйте чуть позже."
LIMIT_TURNS = "В этом диалоге достигнут предел сообщений. Начните, пожалуйста, новый диалог."
LIMIT_IP = "Слишком много обращений с вашего адреса. Попробуйте через минуту."
LIMIT_COST = "Для этого диалога исчерпан лимит расходов. Начните, пожалуйста, новый диалог."
LIMIT_SPEND = "Сервис пока не принимает сообщения: исчерпан часовой бюджет. Попробуйте позже."
BUSY = "Предыдущее сообщение ещё обрабатывается. Подождите, пожалуйста."

RECEIPT = "Сообщение добавлено к обращению {ticket_id}. Оператор ответит здесь."


def receipt(ticket_id: str) -> str:
    return RECEIPT.format(ticket_id=ticket_id)
