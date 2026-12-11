"""One-hop bonuses from actual fact endpoints, reinforced by diffusion bridge provenance."""

from __future__ import annotations

import math
import re
from collections import defaultdict

from canon.core.config import CanonConfig
from canon.core.contracts import QueryContext, RoutingResult
from canon.core.evidence import EvidenceStore
from canon.hierarchy import HierarchyArtifacts


def _words(text: str) -> str:
    return " " + " ".join(re.findall(r"\w+", text.casefold())) + " "


def bridge_scores(
    context: QueryContext, routing: RoutingResult, indices: list[int], store: EvidenceStore,
    hierarchy: HierarchyArtifacts, config: CanonConfig,
) -> tuple[dict[int, float], list[str]]:
    scores = {index: float(context.sentence_scores[index]) for index in indices}
    if not config.bridge or config.bridge_weight == 0:
        return scores, []
    selected = set(routing.paths)
    anchors = sorted(indices, key=lambda index: (-scores[index], store.records[index].id))[:config.bridge_seed_sentences]
    support: dict[str, list[tuple[int, float, frozenset[str]]]] = defaultdict(list)
    query = _words(context.query)
    for index in anchors:
        strength = max(0.0, min(1.0, scores[index]))
        if strength == 0:
            continue
        for occurrence in store.records[index].occurrences:
            branches = selected.intersection(hierarchy.occurrence_paths[occurrence.id])
            if not branches:
                continue
            subtopics = frozenset(path[1] for path in branches)
            for entity in (occurrence.source_id, occurrence.target_id):
                if any(_words(name).strip() and _words(name) in query for name in store.entity_labels[entity]):
                    continue
                degree = len(store.entity_neighbors[entity])
                support[entity].append((index, strength / math.log2(2 + degree), subtopics))

    # Reinforce cross-hop bridge entities tracked by Diffusion A if top-N raw anchors missed them.
    if routing.provenance:
        provenance_entities = {
            ent for ent in routing.provenance.values()
            if ent not in support
            and not any(_words(name).strip() and _words(name) in query for name in store.entity_labels[ent])
        }
        if provenance_entities:
            candidate_set = set(indices)
            for ent in sorted(provenance_entities):
                ent_indices = [idx for idx in store.entity_to_indices.get(ent, ()) if idx in candidate_set]
                if not ent_indices:
                    continue
                best_idx = min(ent_indices, key=lambda idx: (-scores[idx], store.records[idx].id))
                strength = max(0.0, min(1.0, scores[best_idx]))
                if strength <= 0.0:
                    continue
                seed_subs = frozenset(
                    path[1]
                    for occ in store.records[best_idx].occurrences
                    if ent in (occ.source_id, occ.target_id)
                    for path in selected.intersection(hierarchy.occurrence_paths[occ.id])
                )
                if seed_subs:
                    degree = len(store.entity_neighbors[ent])
                    support[ent].append((best_idx, 0.85 * strength / math.log2(2 + degree), seed_subs))

    for index in indices:
        bonus = 0.0
        for occurrence in store.records[index].occurrences:
            branches = selected.intersection(hierarchy.occurrence_paths[occurrence.id])
            for entity in (occurrence.source_id, occurrence.target_id):
                for seed_index, strength, seed_subtopics in support.get(entity, ()):
                    if index == seed_index:
                        continue
                    if any(path[1] != previous for path in branches for previous in seed_subtopics):
                        bonus = max(bonus, strength)
        scores[index] += config.bridge_weight * bonus
    return scores, sorted(support)
