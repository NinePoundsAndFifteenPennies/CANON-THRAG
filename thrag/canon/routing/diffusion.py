"""A: dual-seed personalized diffusion over the scoped tri-channel routing graph."""

from __future__ import annotations

from collections import defaultdict
import math
import re
from typing import Any

import numpy as np

from canon.core.config import CanonConfig
from canon.core.contracts import Branch, QueryContext, RoutingResult
from canon.core.evidence import EvidenceStore
from canon.hierarchy import HierarchyArtifacts
from canon.hierarchy.channels import branch_node_id
from canon.routing.common import RouteScores, limits, path_scores, ranked_paths


def _words(text: str) -> str:
    return " " + " ".join(re.findall(r"\w+", text.casefold())) + " "


class DiffusionRouter:
    def __init__(self, store: EvidenceStore, hierarchy: HierarchyArtifacts, config: CanonConfig, runtime: Any) -> None:
        self.store, self.hierarchy, self.config, self.runtime = store, hierarchy, config, runtime
        if hierarchy.enriched:
            self._init_enriched_graph()
        else:
            self._init_basic_graph()

    def _compile_transitions(
        self,
        groups: dict[str, dict[str, dict[str, float]]],
        entity_up_mass: dict[str, float],
    ) -> None:
        group_priors = {
            "across_facts": 0.25,
            "across_chunks": 0.20,
            "alias": 0.35,
        }
        sources, targets, weights = [], [], []
        for source, typed_neighbors in sorted(groups.items()):
            nonempty = {kind: nbrs for kind, nbrs in typed_neighbors.items() if nbrs}
            if not nonempty:
                continue
            masses = {kind: group_priors.get(kind, 1.0) for kind in nonempty}
            if source in entity_up_mass and "up" in masses:
                masses["up"] = entity_up_mass[source]
            denominator = sum(masses.values())
            for kind, neighbors in sorted(nonempty.items()):
                total = sum(neighbors.values())
                if total <= 0.0:
                    continue
                for target, weight in sorted(neighbors.items()):
                    sources.append(self.positions[source])
                    targets.append(self.positions[target])
                    weights.append(masses[kind] / denominator * weight / total)
        self.sources = np.asarray(sources, dtype=np.int64)
        self.targets = np.asarray(targets, dtype=np.int64)
        self.weights = np.asarray(weights, dtype=np.float64)
        self.dangling = np.ones(len(self.order), dtype=bool)
        if len(self.sources):
            self.dangling[self.sources] = False

    def _init_enriched_graph(self) -> None:
        topics = [node for node, meta in self.hierarchy.nodes.items() if meta["kind"] == "topic"]
        branch_nodes = [branch_node_id(path) for path in self.hierarchy.branches]
        entities = sorted(self.store.entity_labels)
        self.order = sorted(set(topics) | set(branch_nodes) | set(entities))
        self.positions = {node: idx for idx, node in enumerate(self.order)}

        groups: dict[str, dict[str, dict[str, float]]] = defaultdict(lambda: defaultdict(lambda: defaultdict(float)))
        entity_up_mass: dict[str, float] = {}

        for path in self.hierarchy.branches:
            topic_id = path[0]
            bnode = branch_node_id(path)
            groups[topic_id]["down"][bnode] += 1.0
            groups[bnode]["up"][topic_id] += 1.0
            for entity_id in self.hierarchy.scoped_members.get(path, ()):
                spec = self.hierarchy.entity_specificity.get(entity_id, 1.0)
                groups[bnode]["down"][entity_id] += spec
                groups[entity_id]["up"][bnode] += spec
                entity_up_mass[entity_id] = spec * math.log2(3.0)

        for source, target, relation, weight in self.hierarchy.edges:
            if relation == "predicate" and source != target:
                groups[source]["predicate"][target] += weight
                groups[target]["predicate"][source] += weight

        for u, v, weight in self.hierarchy.alias_edges:
            if u != v:
                groups[u]["alias"][v] += weight
                groups[v]["alias"][u] += weight

        for bnode, neighbors in self.hierarchy.entity_transitions.items():
            for other, weight in neighbors:
                if other != bnode and weight > 0.0:
                    groups[bnode]["across_facts"][other] += weight

        for bnode, neighbors in self.hierarchy.chunk_transitions.items():
            for other, weight in neighbors:
                if other != bnode and weight > 0.0:
                    groups[bnode]["across_chunks"][other] += weight

        self._compile_transitions(groups, entity_up_mass)

    def _init_basic_graph(self) -> None:
        self.order = sorted(self.hierarchy.graph.nodes)
        self.positions = {node: idx for idx, node in enumerate(self.order)}
        groups: dict[str, dict[str, dict[str, float]]] = defaultdict(lambda: defaultdict(lambda: defaultdict(float)))
        for source, target, relation, weight in self.hierarchy.edges:
            if source == target:
                continue
            if relation == "predicate":
                groups[source]["predicate"][target] += weight
                groups[target]["predicate"][source] += weight
            else:
                groups[source]["down"][target] += weight
                groups[target]["up"][source] += weight
        self._compile_transitions(groups, {})

    @staticmethod
    def _positive(values: np.ndarray) -> np.ndarray:
        values = np.maximum(np.asarray(values, dtype=np.float64), 0)
        return values / values.sum() if values.sum() else np.full(len(values), 1 / len(values))

    def seeds(self, context: QueryContext) -> np.ndarray:
        bottom, top = np.zeros(len(self.order)), np.zeros(len(self.order))
        indices = sorted(
            range(len(self.store.records)),
            key=lambda i: (-float(context.sentence_scores[i]), self.store.records[i].id),
        )[:self.config.seed_sentences]
        if indices:
            masses = self._positive(context.sentence_scores[indices])
            for index, mass in zip(indices, masses, strict=True):
                entities = sorted(self.store.records[index].entity_ids)
                for entity in entities:
                    bottom[self.positions[entity]] += mass / len(entities)

        branch_sem = self.hierarchy.semantic_scores(context)
        if self.hierarchy.enriched:
            topic_max: dict[str, float] = {}
            for path, val in zip(self.hierarchy.branches, branch_sem, strict=True):
                topic_max[path[0]] = max(topic_max.get(path[0], -np.inf), float(val))
            top_topics = sorted(topic_max, key=lambda node: (-topic_max[node], node))[:self.config.seed_labels]
            if top_topics:
                masses = self._positive(np.asarray([topic_max[node] for node in top_topics]))
                for node, mass in zip(top_topics, masses, strict=True):
                    top[self.positions[node]] += mass / 2
            ranked_b = sorted(
                range(len(self.hierarchy.branches)),
                key=lambda idx: (-float(branch_sem[idx]), self.hierarchy.branches[idx]),
            )[:self.config.seed_labels]
            if ranked_b:
                masses = self._positive(branch_sem[ranked_b])
                for idx, mass in zip(ranked_b, masses, strict=True):
                    bnode = branch_node_id(self.hierarchy.branches[idx])
                    top[self.positions[bnode]] += mass / 2
        else:
            labels = self.hierarchy.node_maxima(branch_sem)
            for kind in ("topic", "subtopic"):
                candidates = [node for node in self.hierarchy.order if self.hierarchy.nodes[node]["kind"] == kind]
                candidates.sort(key=lambda node: (-float(labels[self.hierarchy.positions[node]]), node))
                candidates = candidates[:self.config.seed_labels]
                if candidates:
                    masses = self._positive(np.asarray([labels[self.hierarchy.positions[node]] for node in candidates]))
                    for node, mass in zip(candidates, masses, strict=True):
                        top[self.positions[node]] += mass / 2

        seed = self.config.bottom_up_weight * bottom + (1 - self.config.bottom_up_weight) * top
        if seed.sum() == 0:
            raise ValueError("No nonzero diffusion seeds")
        return seed / seed.sum()

    def _extract_provenance(self, context: QueryContext, current: np.ndarray) -> dict[Branch, str]:
        if not self.hierarchy.enriched:
            return {}
        query_words = _words(context.query)
        bridge_strength: dict[str, float] = {}
        for entity_id, deg in self.hierarchy.entity_branch_degree.items():
            if deg < 2:
                continue
            mass = float(current[self.positions[entity_id]]) * self.hierarchy.entity_specificity.get(entity_id, 0.0)
            if mass <= 0.0:
                continue
            if any(_words(name).strip() and _words(name) in query_words for name in self.store.entity_labels[entity_id]):
                continue
            bridge_strength[entity_id] = mass

        if not bridge_strength:
            return {}

        provenance: dict[Branch, str] = {}
        for path in self.hierarchy.branches:
            candidates = [ent for ent in self.hierarchy.scoped_members.get(path, ()) if ent in bridge_strength]
            if candidates:
                provenance[path] = min(candidates, key=lambda ent: (-bridge_strength[ent], ent))
        return provenance

    def score(self, context: QueryContext) -> tuple[RouteScores, dict[str, Any]]:
        seed = self.seeds(context)
        current = seed.copy()
        converged = False
        residual = float("inf")
        iteration = 0
        for iteration in range(1, self.config.diffusion_iterations + 1):
            incoming = np.bincount(self.targets, weights=current[self.sources] * self.weights, minlength=len(seed))
            incoming += float(current[self.dangling].sum()) * seed
            following = self.config.restart * seed + (1 - self.config.restart) * incoming
            residual = float(np.abs(following - current).sum())
            current = following
            if residual < self.config.diffusion_tolerance:
                converged = True
                break
        current /= current.sum()

        if self.hierarchy.enriched:
            topics = {topic: float(current[self.positions[topic]]) for topic in self.hierarchy.children}
            paths = {
                path: 0.35 * topics[path[0]] + 0.65 * float(current[self.positions[branch_node_id(path)]])
                for path in self.hierarchy.branches
            }
            provenance = self._extract_provenance(context, current)
        else:
            nodes = {node: float(current[self.positions[node]]) for node in self.hierarchy.order}
            topics = {topic: nodes[topic] for topic in self.hierarchy.children}
            paths = {path: (nodes[path[0]] + nodes[path[1]]) / 2 for path in self.hierarchy.branches}
            provenance = {}

        return RouteScores(topics, paths, provenance), {
            "iterations": iteration,
            "converged": converged,
            "residual_l1": residual,
            "scoped_graph": self.hierarchy.enriched,
        }

    def route(self, context: QueryContext) -> RoutingResult:
        scores, diagnostics = self.score(context)
        topic_limit, subtopic_limit = limits(self.runtime)
        paths = ranked_paths(self.hierarchy, scores, topic_limit, subtopic_limit)
        selected_prov = {path: scores.provenance[path] for path in paths if path in scores.provenance}
        return RoutingResult(
            paths,
            path_scores(paths, scores),
            {"mode": "a", "bridge_provenance_paths": len(selected_prov), **diagnostics},
            selected_prov,
        )
