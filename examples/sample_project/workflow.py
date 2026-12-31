"""Small local LangGraph workflow with deterministic synthetic FAQ data."""

from typing import TypedDict

from langgraph.graph import END, START, StateGraph

_FAQ = {
    "hours": "Support is available Monday through Friday, 9 AM to 5 PM.",
    "refund": "Refund requests are reviewed within five business days.",
}


class SupportState(TypedDict, total=False):
    query: str
    answer: str


def lookup_faq(query: str) -> str:
    """Deterministic mock tool backed only by synthetic local data."""
    text = query.lower()
    if "hour" in text:
        return _FAQ["hours"]
    if "refund" in text:
        return _FAQ["refund"]
    return "I do not have a matching FAQ entry."


def build_workflow():
    graph = StateGraph(SupportState)
    graph.add_node("respond", lambda state: {"answer": lookup_faq(state.get("query", ""))})
    graph.add_edge(START, "respond")
    graph.add_edge("respond", END)
    return graph.compile()
