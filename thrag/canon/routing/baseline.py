"""Original GEXF label selectors adapted to path IDs for routing-off (no_r) runs."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from pathlib import Path
from typing import Any

import networkx as nx

from index.json_to_gexf import clean_id
from index.subtopic_choice import choose_subtopics_for_topic
from index.topic_choice import choose_topics_from_graph
from canon.core.contracts import Branch, QueryContext, RoutingResult
from canon.hierarchy import HierarchyArtifacts
from canon.routing.common import limits


class BaselineRouter:
    """Run original TH-RAG two-step label selection on the GEXF graph when available."""

    def __init__(self, hierarchy: HierarchyArtifacts, runtime: Any, client: Any) -> None:
        self.hierarchy, self.runtime, self.client = hierarchy, runtime, client
        gexf_getter = getattr(runtime, "get_graph_gexf_file", None)
        gexf_path = Path(gexf_getter()) if callable(gexf_getter) else None
        if gexf_path is not None and gexf_path.is_file():
            self.graph = nx.read_gexf(str(gexf_path))
            self.graph_source = "gexf"
        else:
            self.graph = hierarchy.graph
            self.graph_source = "hierarchy"

        self.topic_label_to_id = {
            str(data.get("label", "")).strip(): node_id
            for node_id, data in self.graph.nodes(data=True)
            if data.get("type") == "topic" and str(data.get("label", "")).strip()
        }
        self.subtopic_label_to_id = {
            str(data.get("label", "")).strip(): node_id
            for node_id, data in self.graph.nodes(data=True)
            if data.get("type") == "subtopic" and str(data.get("label", "")).strip()
        }

    def route(self, context: QueryContext) -> RoutingResult:
        topic_limit, subtopic_limit = limits(self.runtime)
        topics = choose_topics_from_graph(
            context.query, self.graph, self.client, model=self.runtime.default_model,
            min_topics=self.runtime.topic_choice_min, max_topics=topic_limit, max_retries=self.runtime.max_retries,
        )

        def select(display: str) -> list[Branch]:
            key = display.strip()
            topic = self.topic_label_to_id.get(key) or ("topic_" + clean_id(key))
            if topic not in self.graph or self.graph.nodes[topic].get("type") != "topic":
                return []
            chosen = choose_subtopics_for_topic(
                question=context.query, topic_nid=topic, graph=self.graph, client=self.client,
                model=self.runtime.default_model, min_subtopics=self.runtime.subtopic_choice_min,
                max_subtopics=subtopic_limit,
            )
            selected: list[Branch] = []
            for label in chosen:
                sub_key = label.strip()
                subtopic = self.subtopic_label_to_id.get(sub_key) or ("subtopic_" + clean_id(sub_key))
                path = (topic, subtopic)
                if path in self.hierarchy.branch_entities:
                    selected.append(path)
            return selected

        paths: list[Branch] = []
        if topics:
            with ThreadPoolExecutor(max_workers=max(1, min(self.runtime.max_workers, len(topics)))) as executor:
                futures = [executor.submit(copy_context().run, select, display) for display in topics]
                seen: set[Branch] = set()
                for future in futures:
                    for path in future.result():
                        if path not in seen:
                            seen.add(path)
                            paths.append(path)
        return RoutingResult(paths, diagnostics={"mode": "baseline", "graph_source": self.graph_source})
