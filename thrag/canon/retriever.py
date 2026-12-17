"""Compose independent routing-oriented index, routing, and evidence-allocation stages."""

from __future__ import annotations

from copy import copy
from time import perf_counter
from typing import Any

import numpy as np

from canon.allocation import Allocator
from canon.allocation.materialize import materialize_subgraph
from canon.core.config import CanonConfig
from canon.core.contracts import QueryContext
from canon.core.evidence import EvidenceStore
from canon.core.io import unit_rows
from canon.core.telemetry import record_calls
from canon.hierarchy import HierarchyArtifacts
from canon.routing import make_router


class RetrievalFailure(RuntimeError):
    def __init__(self, cause: Exception, diagnostics: dict[str, Any]) -> None:
        super().__init__(f"Routing failed: {type(cause).__name__}")
        self.error_type = type(cause).__name__
        self.diagnostics = diagnostics


class CanonRetriever:
    def __init__(
        self, store: EvidenceStore, hierarchy: HierarchyArtifacts, encoder: Any,
        config: CanonConfig, runtime: Any, client: Any = None, *, router: Any = None,
        sentence_vectors: np.ndarray | None = None,
    ) -> None:
        self.store, self.hierarchy, self.encoder = store, hierarchy, encoder
        self.sentence_vectors = hierarchy.sentence_vectors if sentence_vectors is None else sentence_vectors
        self.config, self.runtime = config, runtime
        self.router = router if router is not None else make_router(store, hierarchy, config, runtime, client)
        self.allocator = Allocator(store, hierarchy, config)

    def with_routing(self, query: str, routing: Any) -> CanonRetriever:
        from canon.routing.replay import FrozenRouter

        if any(path not in self.hierarchy.branch_entities for path in routing.paths):
            raise ValueError("Replay route references paths outside the current hierarchy")
        cloned = copy(self)
        cloned.router = FrozenRouter(query, routing)
        return cloned

    def retrieve(self, query: str, top_k1: int | None = None, top_k2: int | None = None) -> dict[str, Any]:
        k1 = self.runtime.top_k1 if top_k1 is None else top_k1
        k2 = self.runtime.top_k2 if top_k2 is None else top_k2
        if not query.strip() or not 1 <= k2 <= k1:
            raise ValueError("A nonempty query and 1 <= K2 <= K1 are required")
        started = perf_counter()
        vector = unit_rows(self.encoder.encode_queries([query]))[0]
        if vector.shape != (self.store.dimension,):
            raise ValueError("Query embedding dimension differs from the prepared evidence")
        # One query embedding and one global fused score vector are reused by all stages.
        sentence_scores = self.hierarchy.score_sentences(self.sentence_vectors @ vector, query)
        context = QueryContext(query, vector, sentence_scores)
        scored_at = perf_counter()
        calls: list[dict[str, Any]] = []
        try:
            with record_calls(calls, "routing"):
                routing = self.router.route(context)
        except Exception as exc:
            raise RetrievalFailure(exc, {
                "routing": {"mode": self.config.routing, "failed": True},
                "routing_calls": len(calls), "calls": calls,
                "seconds": {"retrieval": perf_counter() - started},
            }) from exc
        routed_at = perf_counter()
        candidates, materialization = materialize_subgraph(
            context, routing, self.hierarchy, self.store,
            routing_mode=self.config.routing,
            anchor_top_sentences=self.config.bridge_seed_sentences,
        )
        fallback = None
        if not candidates:
            candidates = list(range(len(self.store.records)))
            fallback = "empty_routed_pool_global_evidence"
        selection = self.allocator.select(context, routing, candidates, k1, k2)
        finished = perf_counter()
        topics = list(dict.fromkeys(self.hierarchy.nodes[topic]["label"] for topic, _ in routing.paths))
        subtopics: dict[str, list[str]] = {}
        for topic, subtopic in routing.paths:
            label = self.hierarchy.nodes[topic]["label"]
            values = subtopics.setdefault(label, [])
            child_label = self.hierarchy.nodes[subtopic]["label"]
            if child_label not in values:
                values.append(child_label)
        return {
            "chunks": selection.chunks,
            "edges": [self.store.edge_result(index, selection.scores[index], rank) for rank, index in enumerate(selection.indices, start=1)],
            "topics": topics, "subtopics": subtopics,
            "paths": [
                {
                    "topic_id": topic,
                    "subtopic_id": subtopic,
                    "score": routing.scores.get((topic, subtopic)),
                    **(
                        {"bridge_entity": routing.provenance[(topic, subtopic)]}
                        if (topic, subtopic) in routing.provenance
                        else {}
                    ),
                }
                for topic, subtopic in routing.paths
            ],
            "diagnostics": {
                "index_enriched": self.hierarchy.enriched,
                "routing": routing.diagnostics,
                "materialization": materialization,
                "allocation": selection.diagnostics,
                "fallback": fallback,
                "routing_calls": len(calls),
                "calls": calls,
                "seconds": {
                    "embedding_and_scoring": scored_at - started,
                    "routing": routed_at - scored_at,
                    "allocation": finished - routed_at,
                    "retrieval": finished - started,
                },
                "entity_filter_size": materialization["entity_filter_size"],
            },
        }
