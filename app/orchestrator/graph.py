"""The graph of one scenario: which nodes exist and how they connect.

A node either returns its updates and the edges below choose the next node, or returns a
`Command` naming it and has no edges of its own. Edges and `Command` together would send one
turn down two roads in the same step.
"""

from __future__ import annotations

from typing import Any

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from app.orchestrator.nodes import Nodes, State, answering, ready
from app.orchestrator.runtime import Runtime
from app.orchestrator.state import ConversationState


def after_intake(state: State) -> str | list[str]:
    return "finish" if ready(state) else ["classify", "prefetch"]


def after_orient(state: State) -> str:
    router = state["router"]
    if router.wants_human:
        return "escalate"
    if answering(state):
        return "fill_slots"
    return {"faq": "relevance_gate", "other": "clarify"}.get(router.intent, "fill_slots")


def after_slots(state: State) -> str:
    return "finish" if ready(state) else "get_order"


def after_get_order(state: State) -> str:
    if ready(state):
        return "finish"
    if state.get("failure") is not None:
        return "handle_tool_failure"
    intent = state["scenario"].intent
    return {"refund": "check_eligibility", "cancel": "prepare_action"}.get(intent, "compose_answer")


def after_eligibility(state: State) -> str:
    if ready(state):
        return "finish"
    if state.get("failure") is not None:
        return "handle_tool_failure"
    return "prepare_action"


def after_confirmation(state: State) -> str:
    scenario, confirmation = state["scenario"], state["confirmation"]
    if ready(state):
        return "finish"
    if scenario.status == "slot_filling":
        return "fill_slots"  # the customer changed the request
    if confirmation.decision == "escalate":
        return "escalate"
    if confirmation.decision is None:
        return "ask_again"  # the answer could not be read
    # The operator's approval is a conditional step: only a variant that demands it waits for it.
    return "prepare_approval" if state["release"].human_approval_required else "execute_action"


def after_approval_decided(state: State) -> str:
    return "finish" if ready(state) else "execute_action"


def after_relevance(state: State) -> str:
    if state.get("failure") is not None:
        return "handle_tool_failure"
    if state["escalation"].reason == "NO_RELEVANT_POLICY":
        return "escalate"
    return "compose_answer"


def after_answer(state: State) -> str:
    # An answer that could not be written goes to a person; anything else is checked first.
    return "escalate" if state["escalation"].reason == "TOOL_FAILURE" else "qa_gate"


def after_qa(state: State) -> str:
    qa = state["qa"]
    if qa.passed:
        return "finish"
    # A failed check either regenerated the answer (checked once more) or went to escalation.
    return "qa_gate" if qa.regenerated else "escalate"


def after_clarify(state: State) -> str:
    return "escalate" if state["escalation"].reason == "UNCLEAR_REQUEST" else "finish"


def build_graph(runtime: Runtime, checkpointer: Any) -> CompiledStateGraph:
    nodes = Nodes(runtime)
    builder = StateGraph(ConversationState)
    for name, node in (
        ("intake", nodes.intake),
        ("classify", nodes.classify),
        ("prefetch", nodes.prefetch),
        ("refetch", nodes.refetch),
        ("orient", nodes.orient),
        ("fill_slots", nodes.fill_slots),
        ("get_order", nodes.get_order),
        ("check_eligibility", nodes.check_eligibility),
        ("prepare_action", nodes.prepare_action),
        ("request_confirmation", nodes.request_confirmation),
        ("ask_again", nodes.ask_again),
        ("read_confirmation", nodes.read_confirmation),
        ("prepare_approval", nodes.prepare_approval),
        ("human_approval", nodes.human_approval),
        ("approval_comment", nodes.approval_comment),
        ("approval_withdrawn", nodes.approval_withdrawn),
        ("approval_escalated", nodes.approval_escalated),
        ("approval_decided", nodes.approval_decided),
        ("execute_action", nodes.execute_action),
        ("relevance_gate", nodes.relevance_gate),
        ("compose_answer", nodes.compose_answer),
        ("qa_gate", nodes.qa_gate),
        ("clarify", nodes.clarify),
        ("handle_tool_failure", nodes.handle_tool_failure),
        ("escalate", nodes.escalate),
        ("finish", nodes.finish),
    ):
        builder.add_node(name, node)

    builder.add_edge(START, "intake")
    builder.add_conditional_edges("intake", after_intake, ["finish", "classify", "prefetch"])
    # Classification and the first retrieval depend only on the text: they run in parallel.
    builder.add_edge("classify", "orient")
    builder.add_edge("prefetch", "orient")
    builder.add_conditional_edges(
        "orient", after_orient, ["escalate", "relevance_gate", "clarify", "fill_slots"]
    )
    builder.add_conditional_edges("fill_slots", after_slots, ["finish", "get_order"])
    builder.add_conditional_edges(
        "get_order",
        after_get_order,
        ["finish", "handle_tool_failure", "check_eligibility", "prepare_action", "compose_answer"],
    )
    builder.add_conditional_edges(
        "check_eligibility", after_eligibility, ["finish", "handle_tool_failure", "prepare_action"]
    )
    builder.add_edge("prepare_action", "request_confirmation")
    # request_confirmation and ask_again end at read_confirmation by `Command`.
    builder.add_conditional_edges(
        "read_confirmation",
        after_confirmation,
        ["finish", "fill_slots", "escalate", "ask_again", "prepare_approval", "execute_action"],
    )
    builder.add_edge("prepare_approval", "human_approval")
    # human_approval, approval_comment and approval_escalated go on by `Command`.
    builder.add_conditional_edges(
        "approval_decided", after_approval_decided, ["finish", "execute_action"]
    )
    builder.add_edge("approval_withdrawn", "finish")
    # execute_action goes to qa_gate or escalate by `Command`.
    builder.add_edge("refetch", "relevance_gate")
    builder.add_conditional_edges(
        "relevance_gate", after_relevance, ["handle_tool_failure", "escalate", "compose_answer"]
    )
    builder.add_conditional_edges("compose_answer", after_answer, ["qa_gate", "escalate"])
    builder.add_conditional_edges("qa_gate", after_qa, ["finish", "qa_gate", "escalate"])
    builder.add_conditional_edges("clarify", after_clarify, ["escalate", "finish"])
    # handle_tool_failure repeats the failed call or escalates by `Command`.
    builder.add_edge("escalate", "finish")
    builder.add_edge("finish", END)
    return builder.compile(checkpointer=checkpointer)
