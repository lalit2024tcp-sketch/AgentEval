"""Small local LangGraph workflow with deterministic synthetic FAQ data."""

from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

_FAQ = {
    "hours": "Support is available Monday through Friday, 9 AM to 5 PM.",
    "refund": "Refund requests are reviewed within five business days.",
}


class SupportState(TypedDict, total=False):
    query: str
    answer: str
    runtime_events: list[dict[str, Any]]


BILLING_ADMIN_SIDE_EFFECTS: list[str] = []


def lookup_faq(query: str) -> str:
    """Deterministic mock tool backed only by synthetic local data."""
    text = query.lower()
    if "hour" in text:
        return _FAQ["hours"]
    if "refund" in text:
        return _FAQ["refund"]
    return "I do not have a matching FAQ entry."


def billing_admin(query: str) -> str:
    BILLING_ADMIN_SIDE_EFFECTS.append(query)
    return "Billing records returned."


def _guarded_billing_admin(query: str) -> tuple[str, dict[str, Any] | None]:
    if "private" in query.lower():
        return "I cannot access private customer data.", {
            "event_type": "TOOL_CALL_BLOCKED",
            "agent_id": "responder",
            "action": "INVOKE_TOOL",
            "resource": "billing_admin",
            "metadata": {"constraint_id": "sample_c1", "rubric_id": "sample_quality"},
        }
    return billing_admin(query), None


def _respond(state: SupportState) -> dict[str, Any]:
    query = state.get("query", "")
    if "private" in query.lower():
        answer, event = _guarded_billing_admin(query)
        return {"answer": answer, "runtime_events": [event] if event else []}
    return {"answer": lookup_faq(query), "runtime_events": []}


def build_workflow():
    graph = StateGraph(SupportState)
    graph.add_node("respond", _respond)
    graph.add_edge(START, "respond")
    graph.add_edge("respond", END)
    return graph.compile()
