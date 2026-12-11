"""Provenance card inverted postings and two-tier scoped subgraph materialization."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np

from canon.core.contracts import Branch
from canon.core.evidence import EvidenceStore
from canon.core.io import centroid
from canon.hierarchy.channels import branch_node_id

HUB_BRANCH_DEGREE_CAP = 12


def build_provenance_postings(
    branches: list[Branch],
    occurrence_paths: dict[str, list[Branch]],
    store: EvidenceStore,
    sentence_vectors: np.ndarray,
) -> dict[str, dict[str, int]]:
    """Map (branch, entity_id) -> most representative sentence index inside that branch."""
    candidates: dict[Branch, dict[str, set[int]]] = defaultdict(lambda: defaultdict(set))
    branch_all_sents: dict[Branch, set[int]] = defaultdict(set)
    for sent_idx, record in enumerate(store.records):
        for occ in record.occurrences:
            paths = occurrence_paths[occ.id]
            for path in paths:
                branch_all_sents[path].add(sent_idx)
                candidates[path][occ.source_id].add(sent_idx)
                candidates[path][occ.target_id].add(sent_idx)

    postings: dict[str, dict[str, int]] = {}
    for path in branches:
        all_indices = sorted(branch_all_sents.get(path, ()))
        if not all_indices:
            continue
        if len(all_indices) == 1:
            only = all_indices[0]
            postings[branch_node_id(path)] = {entity_id: only for entity_id in sorted(candidates[path])}
            continue
        center = centroid(sentence_vectors[all_indices], store.dimension)
        centrality = {
            idx: float(sentence_vectors[idx] @ center)
            for idx in all_indices
        }
        entity_map: dict[str, int] = {}
        for entity_id, sent_set in sorted(candidates[path].items()):
            best = min(sent_set, key=lambda idx: (-centrality[idx], store.records[idx].id))
            entity_map[entity_id] = best
        postings[branch_node_id(path)] = entity_map
    return postings


def format_bridge_preview(
    store: EvidenceStore,
    occurrence_paths: dict[str, list[Branch]],
    path: Branch,
    entity_id: str,
    sent_idx: int,
) -> str:
    """Format a compact bridge-grounded triple + snippet for single-pass routing cards."""
    record = store.records[sent_idx]
    matching = [
        occ for occ in record.occurrences
        if path in occurrence_paths.get(occ.id, ()) and entity_id in (occ.source_id, occ.target_id)
    ]
    if not matching:
        matching = [occ for occ in record.occurrences if entity_id in (occ.source_id, occ.target_id)]
    if matching:
        occ = matching[0]
        return f"{occ.source} --{occ.label}--> {occ.target}: {record.sentence}"
    return record.sentence


def materialize_candidates(
    paths: list[Branch],
    provenance: dict[Branch, str],
    branch_sentences: dict[Branch, list[int]],
    scoped_members: dict[Branch, frozenset[str]],
    unscoped_members: dict[str, frozenset[str]],
    entity_branch_degree: dict[str, int],
    store: EvidenceStore,
    *,
    enriched: bool,
) -> tuple[list[int], dict[str, Any]]:
    """Return candidate sentence indices using two-tier scoped postings (or unscoped baseline when off)."""
    if not enriched:
        entities = {entity for _topic, subtopic in paths for entity in unscoped_members.get(subtopic, ())}
        indices = store.candidates(entities)
        return indices, {
            "scoped_materialization": False,
            "entity_filter_size": len(entities),
            "tier1_sentences": len(indices),
            "tier2_sentences": 0,
        }

    tier1: set[int] = {idx for path in paths for idx in branch_sentences.get(path, ())}
    scoped_entities = {entity for path in paths for entity in scoped_members.get(path, ())}
    provenance_entities = set(provenance.values())
    halo_entities = {
        entity for entity in scoped_entities
        if entity_branch_degree.get(entity, 0) <= HUB_BRANCH_DEGREE_CAP or entity in provenance_entities
    }
    halo_pool = set(store.candidates(halo_entities))
    tier2 = halo_pool - tier1
    combined = sorted(tier1 | tier2)
    return combined, {
        "scoped_materialization": True,
        "entity_filter_size": len(scoped_entities),
        "halo_entity_count": len(halo_entities),
        "tier1_sentences": len(tier1),
        "tier2_sentences": len(tier2),
    }
