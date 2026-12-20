"""In-memory request counters, token counters, and latency histograms."""

import math
import threading
from collections import defaultdict
from typing import Any

LATENCY_BUCKETS_MS: tuple[float, ...] = (
    5.0,
    10.0,
    25.0,
    50.0,
    100.0,
    250.0,
    500.0,
    1000.0,
    2500.0,
    5000.0,
    10000.0,
)


def _percentile(sorted_values: list[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return sorted_values[0]
    rank = (len(sorted_values) - 1) * (pct / 100.0)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return sorted_values[low]
    weight = rank - low
    return sorted_values[low] * (1.0 - weight) + sorted_values[high] * weight


class _LatencyHistogram:
    def __init__(self, buckets: tuple[float, ...] = LATENCY_BUCKETS_MS) -> None:
        self._buckets = buckets
        self._bucket_counts: dict[str, int] = {str(int(b)): 0 for b in buckets}
        self._bucket_counts["+Inf"] = 0
        self._values: list[float] = []
        self._sum_ms = 0.0
        self._count = 0

    def observe(self, duration_ms: float) -> None:
        value = max(0.0, float(duration_ms))
        self._values.append(value)
        self._sum_ms += value
        self._count += 1
        for bound in self._buckets:
            if value <= bound:
                self._bucket_counts[str(int(bound))] += 1
        self._bucket_counts["+Inf"] += 1

    def record_routing_method(self, method: str) -> None:
        with self._lock:
            self._router_methods[method] = self._router_methods.get(method, 0) + 1

    def snapshot(self) -> dict[str, Any]:
        ordered = sorted(self._values)
        return {
            "count": self._count,
            "sum_ms": round(self._sum_ms, 3),
            "min_ms": round(ordered[0], 3) if ordered else 0.0,
            "max_ms": round(ordered[-1], 3) if ordered else 0.0,
            "p50_ms": round(_percentile(ordered, 50.0), 3),
            "p95_ms": round(_percentile(ordered, 95.0), 3),
            "buckets_ms": dict(self._bucket_counts),
        }


class MetricsRegistry:
    """Thread-safe metrics store exposed via /api/metrics."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.reset()

    def reset(self) -> None:
        with self._lock:
            self._total_requests = 0
            self._requests_by_route: dict[str, int] = defaultdict(int)
            self._requests_by_status: dict[str, int] = defaultdict(int)
            self._http_histogram = _LatencyHistogram()
            self._route_histograms: dict[str, _LatencyHistogram] = defaultdict(_LatencyHistogram)
            self._agent_counts: dict[str, int] = defaultdict(int)
            self._node_histograms: dict[str, _LatencyHistogram] = defaultdict(_LatencyHistogram)
            self._tokens: dict[str, int] = {
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
            }
            self._stage1_answers = 0
            self._stage2_escalations = 0
            self._stage2_timeouts = 0
            self._router_methods: dict[str, int] = {
                "rule": 0,
                "knn": 0,
                "llm": 0,
                "override": 0,
            }

    def record_http_request(
        self,
        method: str,
        route_path: str,
        status_code: int,
        duration_ms: float,
    ) -> None:
        route_key = f"{method.upper()} {route_path}"
        with self._lock:
            self._total_requests += 1
            self._requests_by_route[route_key] += 1
            self._requests_by_status[str(status_code)] += 1
            self._http_histogram.observe(duration_ms)
            self._route_histograms[route_key].observe(duration_ms)

    def record_node_execution(
        self,
        node: str,
        duration_ms: float,
        *,
        agent: str | None = None,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        total_tokens: int = 0,
    ) -> None:
        with self._lock:
            self._node_histograms[node].observe(duration_ms)
            if agent and node == agent:
                self._agent_counts[agent] += 1
            self._tokens["prompt_tokens"] += max(0, int(prompt_tokens))
            self._tokens["completion_tokens"] += max(0, int(completion_tokens))
            self._tokens["total_tokens"] += max(0, int(total_tokens))

    def record_cascade(
        self,
        *,
        answer_stage: str | None = None,
        escalated: bool = False,
        stage2_timeout: bool = False,
    ) -> None:
        with self._lock:
            if answer_stage == "stage1":
                self._stage1_answers += 1
            if escalated:
                self._stage2_escalations += 1
            if stage2_timeout:
                self._stage2_timeouts += 1

    def record_routing_method(self, method: str) -> None:
        with self._lock:
            self._router_methods[method] = self._router_methods.get(method, 0) + 1

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "requests": {
                    "total": self._total_requests,
                    "by_route": dict(self._requests_by_route),
                    "by_status": dict(self._requests_by_status),
                },
                "latency_histogram_ms": self._http_histogram.snapshot(),
                "route_latency_histograms_ms": {
                    route: hist.snapshot() for route, hist in self._route_histograms.items()
                },
                "agents": {
                    "routed_counts": dict(self._agent_counts),
                    "tokens": dict(self._tokens),
                    "node_latency_histograms_ms": {
                        node: hist.snapshot() for node, hist in self._node_histograms.items()
                    },
                },
                "cascade": {
                    "stage1_answers": self._stage1_answers,
                    "stage2_escalations": self._stage2_escalations,
                    "stage2_timeouts": self._stage2_timeouts,
                },
                "router": dict(self._router_methods),
            }


metrics_registry = MetricsRegistry()
