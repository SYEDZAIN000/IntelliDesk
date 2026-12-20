"""LangGraph orchestrator routing queries across IntelliDesk's 4 specialized agents."""

from collections.abc import Awaitable, Callable
from typing import Any, TypedDict

from backend import config
from backend.agents.router import DEFAULT_ROUTE, VALID_ROUTES, classify_query_with_usage
from backend.agents.specialists import run_specialist_agent
from backend.observability.metrics import metrics_registry
from backend.observability.tracing import GraphTracer
from backend.rag.retriever import owner_has_documents


class AgentState(TypedDict, total=False):
    """State passed between LangGraph router and specialist agent nodes."""

    query: str
    conversation: list[dict[str, str]]
    owner_id: str
    doc_ids: list[str] | None
    agent_override: str
    has_documents: bool
    route: str
    routing_method: str
    confidence: float | None
    routing_method_fallback: str | None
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
        override = state.get("agent_override", "auto")
        has_docs = bool(state.get("has_documents", False))
        if override != "auto" and override in VALID_ROUTES:
            async def _override_fn() -> dict[str, Any]:
                return {
                    "route": override,
                    "strategy": "override",
                    "decision_source": "override",
                    "routing_method": "override",
                    "confidence": 1.0,
                    "model": "override",
                    "provider": "client",
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "total_tokens": 0,
                }

            res = await tracer.trace_node(
                "router",
                {"query": query, "override": override},
                _override_fn,
            )
            metrics_registry.record_routing_method("override")
            return res

        res = await tracer.trace_node(
            "router",
            {"query": query, "has_documents": has_docs},
            lambda: classify_query_with_usage(
                query,
                keep_alive=config.OLLAMA_KEEP_ALIVE,
                has_documents=has_docs,
            ),
        )
        metrics_registry.record_routing_method(str(res.get("routing_method", "llm")))
        return res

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
    agent: str = "auto",
    has_documents: bool | None = None,
    trace_id: str | None = None,
) -> dict[str, Any]:
    """Execute the traced LangGraph orchestrator for a user chat turn."""
    resolved_has_docs = (
        owner_has_documents(owner_id=owner_id, doc_ids=doc_ids)
        if has_documents is None
        else bool(has_documents)
    )
    tracer = GraphTracer(query=query, **({"trace_id": trace_id} if trace_id else {}))
    graph = _build_compiled_graph(tracer)
    initial_state: AgentState = {
        "query": query,
        "conversation": list(conversation or []),
        "owner_id": owner_id,
        "doc_ids": doc_ids,
        "agent_override": agent,
        "has_documents": resolved_has_docs,
        "trace_id": tracer.trace_id,
    }
    final_state: AgentState = await graph.ainvoke(initial_state, config={"recursion_limit": 10})
    trace_summary = tracer.finish(output=final_state.get("response", ""))
    routed = final_state.get("route", DEFAULT_ROUTE)
    return {
        "response": final_state["response"],
        "model": final_state["model"],
        "agent": routed,
        "route": routed,
        "routing_method": final_state.get("routing_method"),
        "confidence": final_state.get("confidence"),
        "routing_method_fallback": final_state.get("routing_method_fallback"),
        "trace_id": tracer.trace_id,
        "sources": final_state.get("sources", []),
        "answer_stage": final_state.get("answer_stage"),
        "escalated": bool(final_state.get("escalated", False)),
        "metadata": dict(final_state.get("metadata") or {}),
        "trace": trace_summary,
    }
