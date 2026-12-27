"""Пишет диалоги для `scripts/replay.py`, составленные
    из заказов семени и собственных слов клиентов.

    uv run python scripts/generate_traffic.py --count 60 --out evals/out/traffic.jsonl
    uv run python scripts/generate_traffic.py --count 20 --out - > traffic.jsonl
    uv run python scripts/replay.py --from traffic.jsonl

Модель не спрашивают. Заказ самого клиента вставляется во фразу его семейства. Что
    боту может понадобиться по дороге — причина возврата, будет ли подтверждение «да»,
    — планируется вместе с диалогом, и `replay.py` отдаёт это, когда бот спросит.

Фразы — это собственные слова клиентов про обычные вещи. Это не golden set: ожиданий
    в них нет. Они нужны, чтобы прогнать живые ходы через всю систему — API, долю
    трафика, очередь тени и её воркер. Комбинаций так больше, чем человек набрал бы
    руками. Сервисы помнят, что сделали диалоги, от запуска к запуску: заказ, который
    отменил один трафик, не достанется следующему. `make seed` возвращает их обратно.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SEED = Path(__file__).resolve().parents[1] / "data" / "seed" / "orders.json"

#: Сколько диалогов достаётся каждому семейству.
SHARE = {"order_status": 0.25, "refund": 0.30, "cancel": 0.15, "faq": 0.20, "other": 0.10}

OPENERS = {
    "order_status": [
        "Где мой заказ {order}?",
        "Какой статус у заказа {order}?",
        "Когда приедет заказ {order}?",
        "Заказ {order} уже доставлен?",
        "Заказ {order} до сих пор не пришёл",
        "Отследите заказ {order}, пожалуйста",
        "Почему так долго идёт заказ {order}?",
    ],
    # Просьбы действовать. Вопрос о том, как устроен возврат,
    # — вопрос к базе знаний, и он стоит вместе с вопросами.
    "refund": [
        "Хочу вернуть товар из заказа {order}",
        "Верните деньги за заказ {order}",
        "Заказ {order} пришёл повреждённым, хочу возврат",
        "Прошу оформить возврат по заказу {order}",
        "Оформите возврат за заказ {order}",
    ],
    "cancel": [
        "Отмените заказ {order}",
        "Хочу отменить заказ {order}",
        "Можно отменить заказ {order}?",
        "Передумал, отмените заказ {order}",
    ],
    "faq": [
        "Сколько стоит доставка?",
        "Как долго идёт доставка?",
        "Какие способы оплаты вы принимаете?",
        "Можно ли оплатить заказ при получении?",
        "Как вернуть товар?",
        "В течение какого срока можно вернуть товар?",
        "Какая гарантия на электронику?",
        "Как отследить посылку?",
        "Можно ли изменить адрес доставки?",
        "Как работает промокод?",
        "Как начисляются бонусы за заказ?",
        "Что делать, если посылка не пришла в срок?",
    ],
    "other": [
        "Здравствуйте",
        "Добрый день",
        "Спасибо, всё понятно",
        "Какая завтра будет погода?",
        "Вы робот или человек?",
        "Мне нужна помощь",
    ],
}
REASONS = [
    "Не подошёл размер",
    "Товар не соответствует описанию",
    "Передумал",
    "Пришёл с браком — кнопка западает",
    "Цвет оказался не тот",
]
YES = ["Да, подтверждаю", "Да", "Подтверждаю", "Да, оформляйте"]
NO = ["Нет, отмените действие", "Нет, не надо"]
#: Какая доля подтверждений — «нет».
DECLINES = 0.2

#: Статусы, которые должен иметь заказ, чтобы просьба семейства имела смысл. Спросить можно
#: про любой заказ; возврат — для доставленного; отменить можно только заказ в обработке.
WANTED = {"refund": {"delivered"}, "cancel": {"processing"}}


@dataclass
class Dialogue:
    """Выдуманный клиент: что говорит сначала и что отвечает, когда его спрашивают."""

    customer: str
    family: str
    turns: list[str]
    id: str = ""
    answers: dict[str, str] = field(default_factory=dict)

    def line(self) -> str:
        said = {
            "id": self.id,
            "customer": self.customer,
            "family": self.family,
            "turns": self.turns,
            "answers": self.answers,
        }
        return json.dumps(said, ensure_ascii=False)


def generate(count: int, orders: Sequence[dict[str, Any]], *, seed: int = 0) -> list[Dialogue]:
    """`count` диалогов, одни и те же для одного и того же семени."""
    fate = random.Random(seed)
    return [
        _one(family, number, orders, fate)
        for number, family in enumerate(_families(count, fate), start=1)
    ]


def _families(count: int, fate: random.Random) -> list[str]:
    """Семейства `count` диалогов по долям `SHARE`: целое число
    диалогов на семейство, остаток — по наибольшей дробной части."""
    exact = {family: share * count for family, share in SHARE.items()}
    whole = {family: int(many) for family, many in exact.items()}
    left = count - sum(whole.values())
    remainders = sorted(exact, key=lambda family: exact[family] - whole[family], reverse=True)
    for family in remainders[:left]:
        whole[family] += 1
    names = [family for family, many in whole.items() for _ in range(many)]
    fate.shuffle(names)
    return names


def _one(
    family: str, number: int, orders: Sequence[dict[str, Any]], fate: random.Random
) -> Dialogue:
    """Один клиент с одним делом; «нет» в одном подтверждении из пяти."""
    identifier = f"gen-{family.replace('_', '-')}-{number:04d}"
    customers = sorted({order["customer_id"] for order in orders})
    if family in ("faq", "other"):
        return Dialogue(fate.choice(customers), family, [fate.choice(OPENERS[family])], identifier)
    wanted = WANTED.get(family)
    fitting = [order for order in orders if wanted is None or order["status"] in wanted]
    order = fate.choice(fitting)
    said = fate.choice(OPENERS[family]).format(order=order["id"])
    answers = {}
    if family == "refund":
        answers["reason"] = fate.choice(REASONS)
    if family in ("refund", "cancel"):
        answers["confirmation"] = fate.choice(NO if fate.random() < DECLINES else YES)
    return Dialogue(order["customer_id"], family, [said], identifier, answers)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Write made-up dialogues for scripts/replay.py")
    parser.add_argument("--count", type=int, default=60)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--out", default="evals/out/traffic.jsonl", help="a file, or `-` for stdout"
    )
    args = parser.parse_args(argv)
    if args.count < 1:
        parser.error("--count must be above zero")
    orders = json.loads(SEED.read_text(encoding="utf-8"))["orders"]
    lines = [dialogue.line() for dialogue in generate(args.count, orders, seed=args.seed)]
    if args.out == "-":
        sys.stdout.write("\n".join(lines) + "\n")
        return 0
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{len(lines)} dialogues written to {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
