"""Tri-channel coupled routing transitions: entity specificity, chunk co-occurrence, and entity aliases."""

from __future__ import annotations

from collections import defaultdict
import math
import re

from canon.core.contracts import Branch
from canon.core.evidence import EvidenceStore

ALIAS_TOKEN_RE = re.compile(r"[a-z0-9]+")
DIGIT_RE = re.compile(r"\d+")
ALIAS_STOPWORDS = frozenset({
    "a", "an", "and", "at", "by", "ceo", "chair", "chairman", "co", "company", "corp",
    "corporation", "department", "director", "dr", "for", "from", "group", "in", "inc",
    "incorporated", "judge", "limited", "llc", "ltd", "mr", "mrs", "ms", "of", "on",
    "organization", "party", "player", "president", "prof", "senator", "sir", "state",
    "states", "team", "the", "to", "university",
})
ALIAS_MIN_COSINE = 0.92
ALIAS_MAX_BUCKET = 40
ALIAS_TOP_K = 3
TRANSITION_TOP_K = 5


def branch_node_id(path: Branch) -> str:
    return f"branch::{path[0]}::{path[1]}"


def compute_entity_specificity(entity_branches: dict[str, set[Branch]]) -> dict[str, float]:
    return {
        entity: 1.0 / math.log2(2.0 + len(branches))
        for entity, branches in entity_branches.items()
    }


def build_entity_bridge_transitions(
    branches: list[Branch],
    scoped_members: dict[Branch, set[str]],
    entity_branches: dict[str, set[Branch]],
    specificity: dict[str, float],
    entity_neighbors: dict[str, set[str]],
) -> dict[str, list[tuple[str, float]]]:
    """Project shared high-specificity entities and 1-hop predicate links across scoped branches."""
    transitions: dict[str, list[tuple[str, float]]] = {}
    for path in branches:
        node = branch_node_id(path)
        entities = scoped_members.get(path, set())
        strengths: dict[str, float] = defaultdict(float)
        for entity in sorted(entities):
            spec = specificity.get(entity, 0.0)
            for other in entity_branches.get(entity, ()):
                if other != path:
                    strengths[branch_node_id(other)] += spec
            neighbors = entity_neighbors.get(entity, ())
            if not neighbors:
                continue
            deg_u = len(neighbors)
            for neighbor in sorted(neighbors):
                deg_v = len(entity_neighbors.get(neighbor, ()))
                if deg_v == 0:
                    continue
                weight = 0.5 * (spec + specificity.get(neighbor, 0.0)) / math.sqrt(deg_u * deg_v)
                for other in entity_branches.get(neighbor, ()):
                    if other != path:
                        strengths[branch_node_id(other)] += weight
        transitions[node] = sorted(strengths.items(), key=lambda pair: (-pair[1], pair[0]))[:TRANSITION_TOP_K]
    return transitions


def build_chunk_transitions(
    branches: list[Branch],
    branch_chunks: dict[Branch, set[str]],
    chunk_branches: dict[str, set[Branch]],
    total_chunks: int,
) -> dict[str, list[tuple[str, float]]]:
    """Project intra-chunk discourse co-occurrence as hyperedge transitions between branches."""
    denom_chunks = max(1, total_chunks)
    branch_icf = {
        path: math.log(1.0 + denom_chunks / (1.0 + len(branch_chunks.get(path, ()))))
        for path in branches
    }
    transitions: dict[str, list[tuple[str, float]]] = {}
    for path in branches:
        node = branch_node_id(path)
        strengths: dict[str, float] = defaultdict(float)
        for chunk_id in branch_chunks.get(path, ()):
            co_branches = chunk_branches.get(chunk_id, ())
            if len(co_branches) <= 1:
                continue
            hyperedge_norm = 1.0 / (len(co_branches) - 1)
            for other in co_branches:
                if other != path:
                    strengths[branch_node_id(other)] += hyperedge_norm * branch_icf[other]
        transitions[node] = sorted(strengths.items(), key=lambda pair: (-pair[1], pair[0]))[:TRANSITION_TOP_K]
    return transitions


def _alias_compatible(name_a: str, tokens_a: set[str], name_b: str, tokens_b: set[str]) -> bool:
    digits_a = tuple(DIGIT_RE.findall(name_a))
    digits_b = tuple(DIGIT_RE.findall(name_b))
    if digits_a != digits_b:
        return False
    if not tokens_a or not tokens_b:
        return False
    if tokens_a == tokens_b:
        return True
    smaller, larger = (tokens_a, tokens_b) if len(tokens_a) <= len(tokens_b) else (tokens_b, tokens_a)
    # Require >=2 core tokens for subset matching so 1-token orgs ("Google") do not merge with products ("Google Cloud").
    if len(smaller) >= 2 and smaller.issubset(larger) and len(larger) - len(smaller) <= 2:
        return True
    overlap = len(tokens_a & tokens_b) / len(tokens_a | tokens_b)
    return len(smaller) >= 2 and overlap >= 0.67


def build_entity_alias_edges(store: EvidenceStore) -> list[tuple[str, str, float]]:
    """Link fine-grained near-alias entity nodes via rare-token blocking + dense cosine verification."""
    canonical_name: dict[str, str] = {}
    entity_tokens: dict[str, set[str]] = {}
    buckets: dict[str, list[str]] = defaultdict(list)

    for entity_id in sorted(store.entity_labels):
        name = min(store.entity_labels[entity_id])
        lowered = name.casefold()
        tokens = {
            tok for tok in ALIAS_TOKEN_RE.findall(lowered)
            if len(tok) >= 3 and tok not in ALIAS_STOPWORDS and not tok.isdigit()
        }
        if not tokens:
            continue
        canonical_name[entity_id] = lowered
        entity_tokens[entity_id] = tokens
        for tok in tokens:
            buckets[tok].append(entity_id)

    candidate_pairs: set[tuple[str, str]] = set()
    for members in buckets.values():
        if 2 <= len(members) <= ALIAS_MAX_BUCKET:
            for idx, first in enumerate(members):
                for second in members[idx + 1:]:
                    pair = (first, second) if first < second else (second, first)
                    candidate_pairs.add(pair)

    if not candidate_pairs:
        return []

    per_entity: dict[str, list[tuple[str, float]]] = defaultdict(list)
    for first, second in sorted(candidate_pairs):
        if not _alias_compatible(
            canonical_name[first], entity_tokens[first],
            canonical_name[second], entity_tokens[second],
        ):
            continue
        cosine = float(store.text_vector(min(store.entity_labels[first])) @ store.text_vector(min(store.entity_labels[second])))
        if cosine >= ALIAS_MIN_COSINE:
            per_entity[first].append((second, cosine))
            per_entity[second].append((first, cosine))

    kept: dict[tuple[str, str], float] = {}
    for entity_id, neighbors in per_entity.items():
        for other, weight in sorted(neighbors, key=lambda item: (-item[1], item[0]))[:ALIAS_TOP_K]:
            pair = (entity_id, other) if entity_id < other else (other, entity_id)
            kept[pair] = max(kept.get(pair, 0.0), weight)
    return [(u, v, weight) for (u, v), weight in sorted(kept.items())]
