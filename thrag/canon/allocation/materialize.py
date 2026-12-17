"""Query- and entity-specificity-aware two-tier subgraph materialization."""

from __future__ import annotations

import re
from typing import Any

from canon.core.contracts import QueryContext, RoutingResult
from canon.core.evidence import EvidenceStore
from canon.hierarchy import HierarchyArtifacts

WORD_RE = re.compile(r"\w+")
LEADING_PREP_RE = re.compile(r"^(?:a|an|the|in|on|at|of|to|for|by|from)\s+", re.IGNORECASE)
PURE_NUMERIC_OR_DATE_RE = re.compile(
    r"^(?:in\s+|on\s+|around\s+|circa\s+)?[\d\s,./:%$+-]+(?:st|nd|rd|th|s|%)?$",
    re.IGNORECASE,
)

NON_ENTITY_STOPWORDS = frozenset({
    "a", "an", "the", "he", "him", "his", "she", "her", "hers", "it", "its",
    "they", "them", "their", "theirs", "this", "that", "these", "those",
    "true", "false", "yes", "no", "none", "null", "unknown",
    "sentence", "sentences", "document", "article", "articles", "report", "reports",
    "story", "text", "quote", "statement", "claim", "fact", "information", "data",
    "people", "person", "individual", "individuals", "man", "woman", "men", "women",
    "user", "users", "player", "players", "team", "teams", "club", "company", "companies",
    "firm", "organization", "group", "game", "games", "match", "ball", "play", "season",
    "actor", "actress", "producer", "director", "author", "writer", "singer", "artist",
    "time", "year", "years", "month", "months", "week", "weeks", "day", "days",
    "today", "yesterday", "tomorrow", "last week", "this week", "next week",
    "this season", "last season", "this year", "last year",
})

ANCHORED_MAX_BRANCH_DEG = 45
ANCHORED_MAX_SENTENCES = 300
UNANCHORED_MAX_BRANCH_DEG = 20
UNANCHORED_MAX_SENTENCES = 90


def normalize_words(text: str) -> str:
    return " " + " ".join(WORD_RE.findall(text.casefold())) + " "


def is_informative_entity(labels: set[str], total_sentences: int = 0) -> bool:
    """Filter extraction noise, pronouns, bare dates/numbers, and generic stopwords."""
    del total_sentences
    if not labels:
        return False
    primary = min(labels).strip()
    if not primary:
        return False
    stripped = LEADING_PREP_RE.sub("", primary).strip()
    lowered = stripped.casefold()
    if not lowered or lowered in NON_ENTITY_STOPWORDS or primary.casefold() in NON_ENTITY_STOPWORDS:
        return False
    if PURE_NUMERIC_OR_DATE_RE.match(stripped):
        return False
    return True


def materialize_subgraph(
    context: QueryContext,
    routing: RoutingResult,
    hierarchy: HierarchyArtifacts,
    store: EvidenceStore,
    *,
    routing_mode: str | None = None,
    anchor_top_sentences: int = 5,
) -> tuple[list[int], dict[str, Any]]:
    """Materialize candidate sentences matching the active index and router contract.

    When the enriched index is disabled (no_i) or when using the original GEXF label-only
    BaselineRouter (no_r, where same-named subtopics are merged into global subtopic nodes),
    expand directly from merged subtopic nodes to all connected entities as in original TH-RAG.
    Otherwise, use two-tier branch-scoped postings (Tier-1 branch sentences + Tier-2 entity halo).
    """
    paths = routing.paths
    effective_mode = routing_mode or str(routing.diagnostics.get("mode", ""))
    is_baseline_router = effective_mode == "baseline" or routing.diagnostics.get("mode") == "baseline"
    if not hierarchy.enriched or is_baseline_router:
        entities = {entity for _topic, subtopic in paths for entity in hierarchy.unscoped_members.get(subtopic, ())}
        indices = store.candidates(entities)
        return indices, {
            "scoped_materialization": False,
            "baseline_unscoped": is_baseline_router,
            "entity_filter_size": len(entities),
            "tier1_sentences": len(indices),
            "tier2_sentences": 0,
        }

    tier1: set[int] = {idx for path in paths for idx in hierarchy.branch_sentences.get(path, ())}
    scoped_entities = {entity for path in paths for entity in hierarchy.scoped_members.get(path, ())}

    query_words = normalize_words(context.query)
    anchored_entities = set(routing.provenance.values())
    for entity in scoped_entities:
        if any(
            normalize_words(name).strip() and normalize_words(name) in query_words
            for name in store.entity_labels.get(entity, ())
        ):
            anchored_entities.add(entity)

    if tier1 and anchor_top_sentences > 0:
        top_t1 = sorted(
            tier1,
            key=lambda idx: (-float(context.sentence_scores[idx]), store.records[idx].id),
        )[:anchor_top_sentences]
        selected_set = set(paths)
        for idx in top_t1:
            for occ in store.records[idx].occurrences:
                if selected_set.intersection(hierarchy.occurrence_paths.get(occ.id, ())):
                    anchored_entities.add(occ.source_id)
                    anchored_entities.add(occ.target_id)

    halo_entities: set[str] = set()
    for entity in scoped_entities:
        total_sents = len(store.entity_to_indices.get(entity, ()))
        if not is_informative_entity(store.entity_labels.get(entity, set()), total_sents):
            continue
        deg = hierarchy.entity_branch_degree.get(entity, 0)
        if entity in anchored_entities:
            if deg <= ANCHORED_MAX_BRANCH_DEG and total_sents <= ANCHORED_MAX_SENTENCES:
                halo_entities.add(entity)
        else:
            if deg <= UNANCHORED_MAX_BRANCH_DEG and total_sents <= UNANCHORED_MAX_SENTENCES:
                halo_entities.add(entity)

    halo_pool = set(store.candidates(halo_entities))
    tier2 = halo_pool - tier1
    combined = sorted(tier1 | tier2)
    return combined, {
        "scoped_materialization": True,
        "entity_filter_size": len(scoped_entities),
        "halo_entity_count": len(halo_entities),
        "anchored_halo_entities": len(halo_entities & anchored_entities),
        "tier1_sentences": len(tier1),
        "tier2_sentences": len(tier2),
    }
