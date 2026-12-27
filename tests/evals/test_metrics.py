"""Цифры прогона: интервалы, которые говорят, на чём стоят цифры, и бутстреп для различий."""

from __future__ import annotations

import pytest

from evals.metrics import bootstrap, quantile, share, summarise, survival, wilson
from evals.record import CaseResult, Judgement, Tool
from tests.evals.helpers import judged, six


def test_an_interval_never_claims_certainty_at_the_edges() -> None:
    assert wilson(0, 0) == (0.0, 1.0)
    # Все сто прошли: интервал всё равно оставляет место для меньшего.
    low, high = wilson(100, 100)
    assert (low, high) == (pytest.approx(0.963, abs=0.001), pytest.approx(1.0))
    assert wilson(0, 10)[1] > 0.14


def test_an_interval_holds_its_own_share_and_is_wider_on_less() -> None:
    for passed, total in [(3, 4), (75, 100), (1, 1), (7, 30)]:
        low, high = wilson(passed, total)
        assert low <= passed / total <= high
    assert _width(3, 4) > _width(75, 100)
    figure = share(87, 100)
    assert (figure["passed"], figure["of"], figure["share"]) == (87, 100, 0.87)
    assert share(0, 0)["interval"] == [0.0, 1.0]


def _width(passed: int, total: int) -> float:
    low, high = wilson(passed, total)
    return high - low


def test_a_quantile_sits_between_its_neighbours() -> None:
    assert quantile([4, 1, 3, 2], 0.5) == 2.5
    assert quantile([1, 2, 3, 4], 0.0) == 1
    assert quantile([5], 0.95) == 5
    assert quantile([], 0.5) is None


def test_the_bootstrap_tells_a_difference_from_noise() -> None:
    clear = bootstrap([1.0] * 8 + [0.0] * 2, [1.0] + [0.0] * 9)
    assert clear is not None
    assert (clear["difference"], clear["sure"]) == (0.7, True)
    low, high = clear["interval"]
    assert 0 < low < 0.7 < high

    # Те же числа наоборот: знак следует за порядком выборок.
    back = bootstrap([1.0] + [0.0] * 9, [1.0] * 8 + [0.0] * 2)
    assert back is not None and back["difference"] == -0.7

    # Половина против половины: как ни перебирай, их не различить.
    noise = bootstrap([1.0, 0.0] * 5, [0.0, 1.0] * 5)
    assert noise is not None and (noise["difference"], noise["sure"]) == (0.0, False)

    # Слишком мало, чтобы судить: интервал накрывает всё.
    few = bootstrap([1.0, 0.0], [1.0, 0.0])
    assert few is not None and few["sure"] is False
    assert bootstrap([], [1.0]) is None
    assert bootstrap([1.0], []) is None


def test_the_bootstrap_is_the_same_every_time_it_is_asked() -> None:
    first, second = ([1.0, 0.0, 1.0, 1.0, 0.0], [0.0, 1.0, 0.0, 0.0, 0.0])
    assert bootstrap(first, second) == bootstrap(first, second)


def test_figures_say_what_they_rest_on() -> None:
    figures = summarise(six())
    assert figures["cases"] == share(4, 6)
    # Диалог со сбоем на пути проходит по своему исходу; выживание считается отдельно.
    assert figures["by_family"] == {
        "cancel": share(0, 1),
        "faq": share(2, 2),
        "order_status": share(0, 1),
        "refund": share(2, 2),
    }
    assert figures["checks"]["outcome"] == share(4, 6)
    # Из двух передач оператору одна по делу; из двух нужных передач состоялась одна.
    assert figures["escalation"] == {"precision": share(1, 2), "recall": share(1, 2)}
    # Четыре диалога бот мог закрыть сам — пятый пришлось передать оператору; закрыто три.
    assert figures["resolved"] == share(3, 4)
    # Два диалога встретили на пути сбой; один прошёл без потерянного хода.
    assert figures["survived"] == share(1, 2)
    assert survival(six()) == [True, False]
    assert figures["cost"] == {
        "total_usd": 0.06,
        "per_turn_usd": 0.01,
        "per_resolved_usd": 0.02,
        "llm_calls": 0,
        "cached_calls": 0,
    }
    whole = figures["latency"]["turn_ms"]
    assert (whole["of"], whole["p50"], whole["p95"], whole["max"]) == (6, 100, 100, 100)
    assert figures["latency"]["by_intent"]["refund"]["of"] == 2
    assert figures["latency"]["first_visible_ms"]["p50"] == 50
    assert (figures["latency"]["replayed"], figures["latency"]["turns"]) == (0, 6)


def test_a_turn_the_cache_answered_is_left_out_of_the_latency_and_counted() -> None:
    """Кэш повторов отвечает мгновенно: ход, который он ответил, приукрасил бы задержку."""
    results = six()
    results[0].turns[0].cached_calls = 2
    results[5].turns[0].cached_calls = 1

    figures = summarise(results)

    latency = figures["latency"]
    assert (latency["turn_ms"]["of"], latency["first_visible_ms"]["of"]) == (4, 4)
    # На оба хода в базу знаний ответ пришёл из кэша: замерять время нечего.
    assert latency["by_intent"]["faq"] == {"of": 0}
    assert (latency["replayed"], latency["turns"]) == (2, 6)
    # Сколько вызовы стоили при записи, столько и стоят.
    assert (figures["cost"]["total_usd"], figures["cost"]["cached_calls"]) == (0.06, 3)


def test_nothing_asked_is_nothing_claimed() -> None:
    figures = summarise([])
    assert figures["cases"] == share(0, 0)
    assert figures["by_family"] == {} and figures["checks"] == {}
    assert figures["latency"]["turn_ms"] == {"of": 0}
    assert (figures["latency"]["replayed"], figures["latency"]["turns"]) == (0, 0)
    assert figures["cost"]["per_resolved_usd"] is None
    assert figures["judged"]["answers"] == 0


def test_what_the_judge_said_counts_an_unread_answer_apart() -> None:
    judgements = [
        judged("faq-a", groundedness="supported", helpfulness=5, comment="по делу"),
        judged("faq-f", groundedness="unsupported", unsupported=["60 дней"], helpfulness=2),
        judged("faq-g", groundedness="partial", helpfulness=4),
        judged("faq-h", unjudged="groundedness: judge unavailable"),
        Judgement(case_id="faq-i", turn=0, question="…", answer="…"),
    ]
    verdicts = summarise(six(), judgements)["judged"]
    assert verdicts["answers"] == 5
    assert verdicts["supported"] == share(1, 3)
    assert (verdicts["partial"], verdicts["unsupported"]) == (1, 1)
    assert (verdicts["unjudged"], verdicts["without_documents"]) == (1, 1)
    assert (verdicts["helpfulness"], verdicts["helpfulness_of"]) == (3.67, 3)


def test_a_written_down_case_reads_back_as_it_was_written() -> None:
    original = six()[-1]
    original.actions = [{"action": "create_refund", "order_id": "ORD-1001", "amount": 7990.0}]
    original.turns[0].tools = [Tool("get_order", "ok"), Tool("check_eligibility", "error", "E500")]
    original.turns[0].said = ["Сервис временно недоступен."]
    original.turns[0].cited = ["refund_policy"]
    original.audit = ["action_requested"]
    original.error = "ServicesError: down"
    original.faults_left = {"refunds": [{"target": "create_refund", "times": 1}]}

    read = CaseResult.from_dict(original.to_dict())
    assert read == original
    assert read.turns[0].tools[1] == Tool("check_eligibility", "error", "E500")
    assert read.passed is False
