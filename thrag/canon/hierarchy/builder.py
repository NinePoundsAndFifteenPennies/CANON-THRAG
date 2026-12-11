"""Assemble and persist the zero-LLM routing-oriented index (or basic index when off)."""

from __future__ import annotations

from collections import Counter, defaultdict
import math
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np

from canon.core.contracts import Branch, QueryContext, RoutingResult
from canon.core.evidence import EvidenceStore
from canon.core.io import atomic_array, atomic_json, read_json
from canon.hierarchy.channels import (
    branch_node_id,
    build_chunk_transitions,
    build_entity_alias_edges,
    build_entity_bridge_transitions,
    compute_entity_specificity,
)
from canon.hierarchy.encoding import LEXICAL_FILES, LexicalIndex, build_anchor_vectors
from canon.hierarchy.postings import (
    build_provenance_postings,
    format_bridge_preview,
    materialize_candidates,
)
from canon.hierarchy.sketch import MEDOID_SLOTS, build_branch_sketches
from index.json_to_gexf import clean_id

ENRICHED_INDEX_FILES = (
    "hierarchy.json",
    "anchor_sentences.npy",
    "path_vectors.npy",
    "medoid_ptr.npy",
    *LEXICAL_FILES,
)
BASIC_INDEX_FILES = ("hierarchy.json",)


def index_artifact_files(enriched: bool) -> tuple[str, ...]:
    return ENRICHED_INDEX_FILES if enriched else BASIC_INDEX_FILES


class HierarchyArtifacts:
    def __init__(
        self,
        *,
        enriched: bool,
        nodes: dict[str, dict[str, Any]],
        edges: list[tuple[str, str, str, float]],
        occurrence_paths: dict[str, list[Branch]],
        branches: list[Branch],
        store: EvidenceStore,
        anchor_vectors: np.ndarray | None = None,
        lexical_index: LexicalIndex | None = None,
        path_vectors: np.ndarray | None = None,
        medoid_ptr: np.ndarray | None = None,
        entity_transitions: dict[str, list[tuple[str, float]]] | None = None,
        chunk_transitions: dict[str, list[tuple[str, float]]] | None = None,
        alias_edges: list[tuple[str, str, float]] | None = None,
        provenance_postings: dict[str, dict[str, int]] | None = None,
    ) -> None:
        self.enriched = bool(enriched)
        self.nodes = nodes
        self.edges = [tuple(edge) for edge in edges]
        self.occurrence_paths = occurrence_paths
        self.branches = [tuple(path) for path in branches]
        self.branch_index = {path: idx for idx, path in enumerate(self.branches)}
        self.order = sorted(nodes)
        self.positions = {node: idx for idx, node in enumerate(self.order)}
        self.label_vectors = np.stack([store.text_vector(nodes[node]["label"]) for node in self.order])
        self.branch_node_indices = np.asarray([(self.positions[t], self.positions[s]) for t, s in self.branches])

        self.graph = nx.Graph()
        for node in sorted(nodes, key=lambda key: nodes[key]["order"]):
            self.graph.add_node(node, type=nodes[node]["kind"], label=nodes[node]["label"])
        for entity, names in store.entity_labels.items():
            self.graph.add_node(entity, type="entity", label=min(names))

        self.children: dict[str, list[str]] = defaultdict(list)
        unscoped_members: dict[str, set[str]] = defaultdict(set)
        for source, target, relation, weight in self.edges:
            self.graph.add_edge(source, target, relation_type=relation, weight=weight)
            if relation == "hierarchy":
                self.children[source].append(target)
            elif relation == "membership":
                unscoped_members[source].add(target)
        self.unscoped_members = {sub: frozenset(ents) for sub, ents in unscoped_members.items()}

        scoped_members: dict[Branch, set[str]] = defaultdict(set)
        entity_branches: dict[str, set[Branch]] = defaultdict(set)
        branch_sentences: dict[Branch, set[int]] = defaultdict(set)
        for sent_idx, record in enumerate(store.records):
            for occ in record.occurrences:
                paths = occurrence_paths[occ.id]
                for path, entity_id in zip(paths, (occ.source_id, occ.target_id), strict=True):
                    scoped_members[path].add(entity_id)
                    entity_branches[entity_id].add(path)
                for path in paths:
                    branch_sentences[path].add(sent_idx)

        self.scoped_members = {path: frozenset(scoped_members.get(path, ())) for path in self.branches}
        self.branch_entities = (
            self.scoped_members
            if self.enriched
            else {path: self.unscoped_members.get(path[1], frozenset()) for path in self.branches}
        )
        self.entity_branches = {entity: frozenset(paths) for entity, paths in entity_branches.items()}
        self.entity_branch_degree = {entity: len(paths) for entity, paths in entity_branches.items()}
        self.entity_specificity = compute_entity_specificity(entity_branches)
        self.branch_sentences = {path: sorted(indices) for path, indices in branch_sentences.items()}

        self.sentence_vectors = store.vectors if anchor_vectors is None else anchor_vectors
        if self.sentence_vectors.shape != store.vectors.shape:
            raise ValueError("Anchor sentence vectors are misaligned with EvidenceStore")
        self.lexical_index = lexical_index
        self.path_vectors = path_vectors
        self.medoid_ptr = medoid_ptr
        if self.enriched:
            if self.path_vectors is None or self.path_vectors.shape != (len(self.branches), store.dimension):
                raise ValueError("Enriched index requires aligned path_vectors")
            if self.medoid_ptr is None or self.medoid_ptr.shape != (len(self.branches), MEDOID_SLOTS):
                raise ValueError("Enriched index requires aligned medoid_ptr")
        self.entity_transitions = entity_transitions or {}
        self.chunk_transitions = chunk_transitions or {}
        self.alias_edges = [tuple(item) for item in (alias_edges or [])]
        self.provenance_postings = provenance_postings or {}

    def score_sentences(self, dense_scores: np.ndarray, query: str) -> np.ndarray:
        if self.enriched and self.lexical_index is not None:
            return self.lexical_index.fuse_scores(dense_scores, query)
        return dense_scores

    def semantic_scores(self, context: QueryContext) -> np.ndarray:
        if not self.enriched or self.path_vectors is None or self.medoid_ptr is None:
            return (self.label_vectors @ context.vector)[self.branch_node_indices].mean(axis=1)
        path_cos = self.path_vectors @ context.vector
        medoid_max = context.sentence_scores[self.medoid_ptr].max(axis=1)
        return 0.40 * path_cos + 0.60 * medoid_max

    def node_maxima(self, branch_scores: np.ndarray) -> np.ndarray:
        maxima = np.full(len(self.order), -np.inf, dtype=branch_scores.dtype)
        for endpoints in self.branch_node_indices.T:
            np.maximum.at(maxima, endpoints, branch_scores)
        return maxima

    def entities_for(self, paths: list[Branch]) -> set[str]:
        return {entity for path in paths for entity in self.branch_entities.get(path, ())}

    def provenance_fact_index(self, path: Branch, entity_id: str) -> int | None:
        return self.provenance_postings.get(branch_node_id(path), {}).get(entity_id)

    def format_bridge_slot(self, store: EvidenceStore, path: Branch, entity_id: str) -> str | None:
        sent_idx = self.provenance_fact_index(path, entity_id)
        if sent_idx is None:
            return None
        return format_bridge_preview(store, self.occurrence_paths, path, entity_id, sent_idx)

    def materialize_candidates(self, routing: RoutingResult, store: EvidenceStore) -> tuple[list[int], dict[str, Any]]:
        return materialize_candidates(
            routing.paths,
            routing.provenance,
            self.branch_sentences,
            self.scoped_members,
            self.unscoped_members,
            self.entity_branch_degree,
            store,
            enriched=self.enriched,
        )

    def save(self, directory: Path) -> None:
        payload: dict[str, Any] = {
            "enriched": self.enriched,
            "nodes": self.nodes,
            "edges": [list(edge) for edge in self.edges],
            "occurrence_paths": {key: [list(path) for path in paths] for key, paths in self.occurrence_paths.items()},
            "branches": [list(path) for path in self.branches],
        }
        if self.enriched:
            if self.path_vectors is None or self.medoid_ptr is None or self.lexical_index is None:
                raise ValueError("Cannot save incomplete enriched index artifacts")
            payload.update({
                "entity_transitions": self.entity_transitions,
                "chunk_transitions": self.chunk_transitions,
                "alias_edges": [list(item) for item in self.alias_edges],
                "provenance_postings": self.provenance_postings,
            })
            atomic_array(directory / "anchor_sentences.npy", np.asarray(self.sentence_vectors, dtype=np.float32))
            atomic_array(directory / "path_vectors.npy", self.path_vectors)
            atomic_array(directory / "medoid_ptr.npy", self.medoid_ptr)
            self.lexical_index.save(directory)
        atomic_json(directory / "hierarchy.json", payload)

    @classmethod
    def load(cls, directory: Path, store: EvidenceStore) -> HierarchyArtifacts:
        data = read_json(directory / "hierarchy.json")
        enriched = bool(data.get("enriched", True))
        common = dict(
            enriched=enriched,
            nodes=data["nodes"],
            edges=[tuple(edge) for edge in data["edges"]],
            occurrence_paths={
                key: [tuple(path) for path in paths]
                for key, paths in data["occurrence_paths"].items()
            },
            branches=[tuple(path) for path in data["branches"]],
            store=store,
        )
        if not enriched:
            return cls(**common)
        return cls(
            **common,
            anchor_vectors=np.load(directory / "anchor_sentences.npy", allow_pickle=False, mmap_mode="r"),
            lexical_index=LexicalIndex.load(directory),
            path_vectors=np.load(directory / "path_vectors.npy", allow_pickle=False, mmap_mode="r"),
            medoid_ptr=np.load(directory / "medoid_ptr.npy", allow_pickle=False),
            entity_transitions={
                key: [(target, float(weight)) for target, weight in items]
                for key, items in data.get("entity_transitions", {}).items()
            },
            chunk_transitions={
                key: [(target, float(weight)) for target, weight in items]
                for key, items in data.get("chunk_transitions", {}).items()
            },
            alias_edges=[(u, v, float(w)) for u, v, w in data.get("alias_edges", [])],
            provenance_postings={
                key: {ent: int(idx) for ent, idx in mapping.items()}
                for key, mapping in data.get("provenance_postings", {}).items()
            },
        )


def build_hierarchy(
    store: EvidenceStore,
    encoder: Any = None,
    *,
    enriched: bool = True,
    source_order: dict[str, int] | None = None,
) -> HierarchyArtifacts:
    """Construct either the zero-LLM routing-oriented index (enriched=True) or basic graph (enriched=False)."""
    nodes: dict[str, dict[str, Any]] = {}
    occurrence_paths: dict[str, list[Branch]] = {}
    unscoped_members: dict[str, set[str]] = defaultdict(set)
    unscoped_memberships: dict[str, set[str]] = defaultdict(set)
    scoped_members: dict[Branch, set[str]] = defaultdict(set)
    entity_branches: dict[str, set[Branch]] = defaultdict(set)
    branch_entity_counts: dict[Branch, Counter[str]] = defaultdict(Counter)
    entity_name_branches: dict[str, set[Branch]] = defaultdict(set)
    branch_chunks: dict[Branch, set[str]] = defaultdict(set)
    chunk_branches: dict[str, set[Branch]] = defaultdict(set)
    predicates: set[tuple[str, str]] = set()

    occurrences = [item for record in store.records for item in record.occurrences]
    if source_order is not None:
        occurrences.sort(key=lambda item: source_order[item.id])

    for rank, item in enumerate(occurrences):
        paths: list[Branch] = []
        endpoints = (
            (item.subject_topic, item.subject_subtopic, item.source_id, item.source),
            (item.object_topic, item.object_subtopic, item.target_id, item.target),
        )
        for side, (topic, subtopic, entity_id, surface_name) in enumerate(endpoints):
            order = 2 * rank + side
            topic_id, child_id = "topic_" + clean_id(topic), "subtopic_" + clean_id(subtopic)
            for node_id, kind, label in ((topic_id, "topic", topic), (child_id, "subtopic", subtopic)):
                nodes.setdefault(node_id, {"kind": kind, "order": order})["label"] = label
            path = (topic_id, child_id)
            paths.append(path)
            unscoped_members[child_id].add(entity_id)
            unscoped_memberships[entity_id].add(child_id)
            scoped_members[path].add(entity_id)
            entity_branches[entity_id].add(path)
            branch_entity_counts[path][surface_name] += 1
            entity_name_branches[surface_name].add(path)
            branch_chunks[path].add(item.chunk_id)
            chunk_branches[item.chunk_id].add(path)
        occurrence_paths[item.id] = paths
        if item.source_id != item.target_id:
            predicates.add(tuple(sorted((item.source_id, item.target_id))))

    path_order = dict.fromkeys(path for paths in occurrence_paths.values() for path in paths)
    branches = sorted(path_order)

    # Preserve original BaselineRouter graph structure while weighting membership by specificity when enriched.
    specificity = compute_entity_specificity(entity_branches)
    edges: list[tuple[str, str, str, float]] = [(topic, child, "hierarchy", 1.0) for topic, child in path_order]
    edges.extend(
        (sub, ent, "membership", specificity[ent] if enriched else 1.0)
        for sub in sorted(unscoped_members)
        for ent in sorted(unscoped_members[sub])
    )
    edges.extend((u, v, "predicate", 1.0) for u, v in sorted(predicates))

    if not enriched:
        return HierarchyArtifacts(
            enriched=False,
            nodes=nodes,
            edges=edges,
            occurrence_paths=occurrence_paths,
            branches=branches,
            store=store,
        )

    if encoder is None:
        raise ValueError("Building the enriched routing index requires an embedding encoder")

    anchor_vectors, anchor_texts = build_anchor_vectors(store, encoder)
    lexical_index = LexicalIndex.build(anchor_texts)

    branch_sentences_sets: dict[Branch, set[int]] = defaultdict(set)
    for sent_idx, record in enumerate(store.records):
        for occ in record.occurrences:
            for path in occurrence_paths[occ.id]:
                branch_sentences_sets[path].add(sent_idx)
    branch_sentences = {path: sorted(indices) for path, indices in branch_sentences_sets.items()}

    name_specificity = {
        name: 1.0 / math.log2(2.0 + len(paths))
        for name, paths in entity_name_branches.items()
    }
    path_vectors, medoid_ptr = build_branch_sketches(
        branches,
        nodes,
        branch_sentences,
        branch_entity_counts,
        name_specificity,
        store,
        anchor_vectors,
    )
    entity_transitions = build_entity_bridge_transitions(
        branches,
        scoped_members,
        entity_branches,
        specificity,
        store.entity_neighbors,
    )
    chunk_transitions = build_chunk_transitions(
        branches,
        branch_chunks,
        chunk_branches,
        total_chunks=len(store.chunk_map),
    )
    alias_edges = build_entity_alias_edges(store)
    provenance_postings = build_provenance_postings(branches, occurrence_paths, store, anchor_vectors)

    return HierarchyArtifacts(
        enriched=True,
        nodes=nodes,
        edges=edges,
        occurrence_paths=occurrence_paths,
        branches=branches,
        store=store,
        anchor_vectors=anchor_vectors,
        lexical_index=lexical_index,
        path_vectors=path_vectors,
        medoid_ptr=medoid_ptr,
        entity_transitions=entity_transitions,
        chunk_transitions=chunk_transitions,
        alias_edges=alias_edges,
        provenance_postings=provenance_postings,
    )
