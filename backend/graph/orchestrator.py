"""LangGraph orchestrator routing queries across IntelliDesk's 4 specialized agents."""

from collections.abc import Awaitable, Callable
from typing import Any, TypedDict

from backend.agents.router import DEFAULT_ROUTE, VALID_ROUTES, classify_query_with_usage
from backend.agents.specialists import run_specialist_agent
from backend.observability.tracing import GraphTracer


class AgentState(TypedDict, total=False):
    """State passed between LangGraph router and specialist agent nodes."""

    query: str
    conversation: list[dict[str, str]]
    owner_id: str
    doc_ids: list[str] | None
    route: str
    response: str
    model: str
    sources: list[dict[str, Any]]
    answer_stage: str | None
    escalated: bool
    metadata: dict[str, Any]
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    trace_id: str


def _select_agent_node(state: AgentState) -> str:
    route = state.get("route", DEFAULT_ROUTE)
    return route if route in VALID_ROUTES else DEFAULT_ROUTE


def _build_compiled_graph(tracer: GraphTracer) -> Any:
    """Compile a traced LangGraph StateGraph (or lightweight fallback if uninstalled)."""

    async def router_node(state: AgentState) -> dict[str, Any]:
        query = state["query"]
        return await tracer.trace_node(
            "router",
            {"query": query},
            lambda: classify_query_with_usage(query),
        )

    def _make_agent_node(agent_name: str) -> Callable[[AgentState], Awaitable[dict[str, Any]]]:
        async def _node(state: AgentState) -> dict[str, Any]:
            query = state["query"]
            conversation = state.get("conversation", [])
            owner_id = state.get("owner_id", "default")
            doc_ids = state.get("doc_ids")
            return await tracer.trace_node(
                agent_name,
                {"query": query, "history_turns": len(conversation)},
                lambda: run_specialist_agent(
                    agent_name,
                    query,
                    conversation,
                    owner_id=owner_id,
                    doc_ids=doc_ids,
                ),
            )

        return _node

    try:
        from langgraph.graph import END, START, StateGraph
    except ImportError:
        return _FallbackCompiledGraph(router_node, {r: _make_agent_node(r) for r in VALID_ROUTES})

    workflow = StateGraph(AgentState)
    workflow.add_node("router", router_node)
    for route_name in VALID_ROUTES:
        workflow.add_node(route_name, _make_agent_node(route_name))
        workflow.add_edge(route_name, END)

    workflow.add_edge(START, "router")
    workflow.add_conditional_edges(
        "router",
        _select_agent_node,
        {route_name: route_name for route_name in VALID_ROUTES},
    )
    return workflow.compile()


class _FallbackCompiledGraph:
    """Minimal StateGraph-compatible runner used only if langgraph is unavailable."""

    def __init__(
        self,
        router_node: Callable[[AgentState], Awaitable[dict[str, Any]]],
        agent_nodes: dict[str, Callable[[AgentState], Awaitable[dict[str, Any]]]],
    ) -> None:
        self._router_node = router_node
        self._agent_nodes = agent_nodes

    async def ainvoke(self, initial_state: AgentState, **_: object) -> AgentState:
        state: AgentState = dict(initial_state)
        state.update(await self._router_node(state))
        chosen = _select_agent_node(state)
        state.update(await self._agent_nodes[chosen](state))
        return state


async def run_agent_graph(
    query: str,
    conversation: list[dict[str, str]] | None = None,
    *,
    owner_id: str = "default",
    doc_ids: list[str] | None = None,
    trace_id: str | None = None,
) -> dict[str, Any]:
    """Execute the traced LangGraph orchestrator for a user chat turn."""
    tracer = GraphTracer(query=query, **({"trace_id": trace_id} if trace_id else {}))
    graph = _build_compiled_graph(tracer)
    initial_state: AgentState = {
        "query": query,
        "conversation": list(conversation or []),
        "owner_id": owner_id,
        "doc_ids": doc_ids,
        "trace_id": tracer.trace_id,
    }
    final_state: AgentState = await graph.ainvoke(initial_state, config={"recursion_limit": 10})
    trace_summary = tracer.finish(output=final_state.get("response", ""))
    return {
        "response": final_state["response"],
        "model": final_state["model"],
        "agent": final_state.get("route", DEFAULT_ROUTE),
        "trace_id": tracer.trace_id,
        "sources": final_state.get("sources", []),
        "answer_stage": final_state.get("answer_stage"),
        "escalated": bool(final_state.get("escalated", False)),
        "metadata": dict(final_state.get("metadata") or {}),
        "trace": trace_summary,
    }
