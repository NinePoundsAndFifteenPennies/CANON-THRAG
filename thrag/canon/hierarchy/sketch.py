"""Pointer-based adaptive multi-medoid branch sketching with zero LLM calls."""

from __future__ import annotations

from collections import Counter

import numpy as np

from canon.core.contracts import Branch
from canon.core.evidence import EvidenceStore
from canon.core.io import centroid, unit_rows

MEDOID_SLOTS = 4
REDUNDANT_MEDOID_COSINE = 0.95


def select_branch_medoids(indices: list[int], sentence_vectors: np.ndarray, slots: int = MEDOID_SLOTS) -> list[int]:
    """Pick centrality medoid first, then diverse sub-event medoids via farthest-point greedy selection."""
    if not indices:
        raise ValueError("A branch must contain at least one sentence index")
    if len(indices) == 1:
        return [indices[0]] * slots

    sub_vectors = np.asarray(sentence_vectors[indices], dtype=np.float32)
    center = centroid(sub_vectors, sub_vectors.shape[1])
    center_sims = sub_vectors @ center
    first_local = int(np.argmax(center_sims))
    chosen_local = [first_local]
    max_sim_to_chosen = sub_vectors @ sub_vectors[first_local]

    limit = min(slots, len(indices))
    while len(chosen_local) < limit:
        # Mask already chosen positions with +inf so argmin never re-picks them.
        masked = max_sim_to_chosen.copy()
        for pos in chosen_local:
            masked[pos] = np.inf
        next_local = int(np.argmin(masked))
        if float(masked[next_local]) > REDUNDANT_MEDOID_COSINE:
            break
        chosen_local.append(next_local)
        np.maximum(max_sim_to_chosen, sub_vectors @ sub_vectors[next_local], out=max_sim_to_chosen)

    chosen_global = [indices[pos] for pos in chosen_local]
    # Pad unused slots with the primary medoid so online `.max(axis=1)` is branchless.
    while len(chosen_global) < slots:
        chosen_global.append(chosen_global[0])
    return chosen_global


def build_branch_sketches(
    branches: list[Branch],
    nodes: dict[str, dict],
    branch_sentences: dict[Branch, list[int]],
    branch_entity_counts: dict[Branch, Counter[str]],
    entity_name_specificity: dict[str, float],
    store: EvidenceStore,
    sentence_vectors: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compose context-disambiguated path concept vectors and adaptive medoid index pointers."""
    dim = store.dimension
    path_vectors = np.empty((len(branches), dim), dtype=np.float32)
    medoid_ptr = np.empty((len(branches), MEDOID_SLOTS), dtype=np.int32)

    for row_idx, path in enumerate(branches):
        topic_id, subtopic_id = path
        v_topic = store.text_vector(nodes[topic_id]["label"])
        v_subtopic = store.text_vector(nodes[subtopic_id]["label"])

        entity_counts = branch_entity_counts.get(path)
        if entity_counts:
            ranked_names = sorted(
                entity_counts,
                key=lambda name: (-entity_counts[name] * entity_name_specificity.get(name, 1.0), name),
            )[:6]
            weights = np.asarray(
                [entity_counts[name] * entity_name_specificity.get(name, 1.0) for name in ranked_names],
                dtype=np.float32,
            )
            weights /= max(float(weights.sum()), 1e-12)
            ent_vecs = np.stack([store.text_vector(name) for name in ranked_names])
            v_entities = (weights[:, None] * ent_vecs).sum(axis=0)
            combined = 0.35 * v_topic + 0.45 * v_subtopic + 0.20 * v_entities
        else:
            combined = 0.45 * v_topic + 0.55 * v_subtopic

        path_vectors[row_idx] = combined
        medoid_ptr[row_idx] = select_branch_medoids(branch_sentences[path], sentence_vectors, MEDOID_SLOTS)

    return unit_rows(path_vectors), medoid_ptr
