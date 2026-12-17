"""Server-only regression cases; clients and embeddings are local test doubles."""

from __future__ import annotations

from dataclasses import replace
import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from canon.allocation import Allocator
from canon.allocation.bridge import bridge_scores
from canon.allocation.materialize import materialize_subgraph
from canon.core.artifacts import finish_cache, valid_cache
from canon.core.config import CanonConfig
from canon.core.contracts import QueryContext, RoutingResult
from canon.core.evidence import EvidenceStore
from canon.core.io import atomic_json, unit_rows
from canon.core.telemetry import MeteredClient, record_calls
from canon.hierarchy import HierarchyArtifacts, build_hierarchy
from canon.hierarchy.channels import branch_node_id
from canon.hierarchy.encoding import anchor_texts_for_store
from canon.hierarchy.source_order import occurrence_order
from canon.pipeline import build_parser, load_questions, run_questions
from canon.retriever import CanonRetriever
from canon.routing.baseline import BaselineRouter
from canon.routing.diffusion import DiffusionRouter
from canon.routing.hybrid import HybridRouter
from canon.routing.preview import EvidencePreviewRouter
from canon.routing.replay import ReplayOnlyRouter, RoutingReplay


class Encoder:
    def __init__(self, values=None):
        self.values = values or {}
        self.passage_calls = []

    def _lookup(self, text: str):
        if text in self.values:
            return self.values[text]
        for key, vec in self.values.items():
            if key and key in text:
                return vec
        return [1.0, 0.0, 0.0]

    def encode_passages(self, texts, show_progress=False):
        self.passage_calls.append(list(texts))
        return unit_rows(np.asarray([self._lookup(text) for text in texts]))

    def encode_queries(self, texts):
        return unit_rows(np.asarray([self._lookup(text) for text in texts]))


def fact(source, target, sentence, topic="Research", subtopic="Methods", object_topic=None, object_subtopic=None):
    return {
        "triple": [source, "related_to", target], "sentence": sentence,
        "subject": {"main_topic": topic, "subtopic": subtopic},
        "object": {"main_topic": object_topic or topic, "subtopic": object_subtopic or subtopic},
    }


def make_store(chunks, values=None):
    chunk_map = {chunk: f"Content for {chunk}" for chunk in chunks}
    blocks = [{"chunk_id": chunk, "content": chunk_map[chunk], "triples": triples} for chunk, triples in chunks.items()]
    return EvidenceStore.build(blocks, chunk_map, Encoder(values))


def make_hierarchy(store, values=None, *, enriched=True, source_order=None):
    return build_hierarchy(store, Encoder(values), enriched=enriched, source_order=source_order)


def method(**kwargs):
    return replace(CanonConfig(index=True, routing="a", bridge=False, balance=False), **kwargs)


def runtime(**kwargs):
    values = dict(
        topic_choice_min=1, topic_choice_max=2, subtopic_choice_min=1, subtopic_choice_max=2,
        max_retries=3, retry_backoff=0.0, max_workers=2, default_model="mock", answer_temperature=0.0,
        max_context_length=10000, chat_tokenizer_path="mock", top_k1=2, top_k2=2,
        llm_extra_body=lambda: {}, llm_base_url="http://mock.invalid",
    )
    values.update(kwargs)
    return SimpleNamespace(**values)


def query(store, scores=None, text="Which fact?", vector=None):
    vec = np.asarray([1, 0, 0] if vector is None else vector, dtype=np.float32)
    vec = vec / max(float(np.linalg.norm(vec)), 1e-12)
    return QueryContext(text, vec, np.asarray(scores if scores is not None else [1.0] * len(store.records)))


def path_named(hierarchy, topic, subtopic):
    return next(
        path for path in hierarchy.branches
        if hierarchy.nodes[path[0]]["label"] == topic and hierarchy.nodes[path[1]]["label"] == subtopic
    )


class Tokenizer:
    def encode(self, text):
        return list(text)

    def decode(self, tokens):
        return "".join(tokens)

    def count_messages(self, messages, **kwargs):
        return sum(len(message["content"]) for message in messages) // 4 + 24


def completion(content, reason="stop"):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content), finish_reason=reason)],
                           usage=SimpleNamespace(prompt_tokens=20, completion_tokens=5, total_tokens=25))


def client_for(content):
    client = MagicMock()
    client.with_options.return_value = client
    client.chat.completions.create.return_value = completion(content)
    return client


def test_sentence_keeps_all_fact_endpoints_and_separate_chunk_associations(tmp_path):
    text = "A bought B / C funded A."
    store = make_store({
        "c1": [fact("A", "B", text), fact("C", "A", text)],
        "c2": [fact("D", "E", text)],
    })
    assert len(store.records) == 1
    assert store.candidates({"entity_c"}) == [0]
    assert store.records[0].sentence == text
    payload = store.edge_result(0, 0.9, 1)
    assert payload["chunk_ids"] == ["c1", "c2"]
    assert {(item["chunk_id"], item["source_id"], item["target_id"]) for item in payload["occurrences"]} == {
        ("c1", "entity_a", "entity_b"), ("c1", "entity_c", "entity_a"), ("c2", "entity_d", "entity_e"),
    }
    store.save(tmp_path)
    loaded = EvidenceStore.load(tmp_path, store.chunk_map)
    assert loaded.edge_result(0, 0.9, 1) == payload


def test_exact_candidate_pool_retains_sentence_below_global_prefix():
    store = make_store({f"c{i}": [fact(f"A{i}", f"B{i}", f"A{i} linked B{i}", subtopic=f"Branch {i}")] for i in range(12)})
    config = method()
    hierarchy = make_hierarchy(store)
    desired = next(index for index, record in enumerate(store.records) if record.sentence == "A9 linked B9")
    scores = np.ones(len(store.records))
    scores[desired] = 0.01
    indices = store.candidates({"entity_a9"})
    result = Allocator(store, hierarchy, config).select(query(store, scores), RoutingResult(hierarchy.branches), indices, 1, 1)
    assert result.indices == [desired]
    assert result.chunks == ["c9"]


def test_anchor_encoding_backfills_pronoun_sentences_without_llm_and_fuses_lexical_match():
    explicit = "Ada Lovelace published notes in 1843."
    pronominal = "She joined the board in 2023."
    vectors = {
        explicit: [0.0, 1.0, 0.0],
        pronominal: [0.0, 1.0, 0.0],
        "Mira Murati - related_to - OpenAI Board": [1.0, 0.0, 0.0],
        "Who joined the OpenAI Board in 2023?": [1.0, 0.0, 0.0],
    }
    store = make_store({
        "c1": [fact("Ada Lovelace", "1843", explicit, "History", "Computing")],
        "c2": [fact("Mira Murati", "OpenAI Board", pronominal, "Technology", "Leadership")],
    }, vectors)
    texts, changed = anchor_texts_for_store(store)
    explicit_idx = next(i for i, r in enumerate(store.records) if r.sentence == explicit)
    pronoun_idx = next(i for i, r in enumerate(store.records) if r.sentence == pronominal)
    assert explicit_idx not in changed
    assert pronoun_idx in changed
    assert "Mira Murati" in texts[pronoun_idx]

    enc = Encoder(vectors)
    hierarchy = build_hierarchy(store, enc, enriched=True)
    # Only the pronominal sentence needed re-encoding.
    assert len(enc.passage_calls) == 1 and len(enc.passage_calls[0]) == 1
    retriever = CanonRetriever(store, hierarchy, enc, method(), runtime(top_k1=1, top_k2=1))
    result = retriever.retrieve("Who joined the OpenAI Board in 2023?", 1, 1)
    assert result["edges"][0]["sentence"] == pronominal
    assert result["chunks"] == ["c2"]


def test_adaptive_multi_medoid_sketch_captures_diverse_events_in_same_branch():
    s1 = "Alpha acquired Beta."
    s2 = "Gamma sued Delta."
    s3 = "Epsilon merged with Zeta."
    vectors = {
        s1: [1.0, 0.0, 0.0],
        s2: [0.0, 1.0, 0.0],
        s3: [0.0, 0.0, 1.0],
        "Business": [0.5, 0.5, 0.0],
        "Events": [0.5, 0.5, 0.0],
    }
    store = make_store({
        "c1": [fact("Alpha", "Beta", s1, "Business", "Events")],
        "c2": [fact("Gamma", "Delta", s2, "Business", "Events")],
        "c3": [fact("Epsilon", "Zeta", s3, "Business", "Events")],
    }, vectors)
    hierarchy = make_hierarchy(store, vectors, enriched=True)
    assert len(set(hierarchy.medoid_ptr[0].tolist())) == 3
    q_vec = np.asarray([0.0, 0.0, 1.0], dtype=np.float32)
    ctx = QueryContext("Epsilon merger", q_vec, hierarchy.sentence_vectors @ q_vec)
    assert float(hierarchy.semantic_scores(ctx)[0]) > 0.55


def test_scoped_hierarchy_isolates_shared_subtopic_entities_while_basic_mode_merges_them(tmp_path):
    store = make_store({
        "bio": [fact("Species", "Trait", "Species evolved Trait.", "Biology", "Adaptation")],
        "film": [fact("Novel", "Movie", "Novel inspired Movie.", "Film", "Adaptation")],
    })
    enriched = make_hierarchy(store, enriched=True)
    basic = make_hierarchy(store, enriched=False)
    bio = path_named(enriched, "Biology", "Adaptation")
    film = path_named(enriched, "Film", "Adaptation")
    assert bio[1] == film[1]
    assert enriched.branch_entities[bio] == frozenset({"entity_species", "entity_trait"})
    assert enriched.branch_entities[film] == frozenset({"entity_novel", "entity_movie"})
    assert basic.branch_entities[bio] == basic.branch_entities[film]

    cands_enriched, diag_enriched = enriched.materialize_candidates(RoutingResult([bio]), store)
    cands_basic, diag_basic = basic.materialize_candidates(RoutingResult([bio]), store)
    assert len(cands_enriched) == 1 and diag_enriched["scoped_materialization"] is True
    assert len(cands_basic) == 2 and diag_basic["scoped_materialization"] is False

    enriched.save(tmp_path / "enriched")
    restored = HierarchyArtifacts.load(tmp_path / "enriched", store)
    assert restored.enriched is True
    assert restored.branch_entities[bio] == enriched.branch_entities[bio]


def test_tri_channel_transitions_include_chunk_cooccurrence_and_entity_aliases():
    vectors = {
        "OpenAI": [1.0, 0.0, 0.0],
        "OpenAI Inc.": [0.99, 0.14, 0.0],
        "Pixel 7": [1.0, 0.0, 0.0],
        "Pixel 8": [1.0, 0.0, 0.0],
    }
    store = make_store({
        "c1": [
            fact("OpenAI", "ChatGPT", "OpenAI released ChatGPT.", "Tech", "Models"),
            fact("Pixel 7", "Google", "Pixel 7 was built by Google.", "Hardware", "Phones"),
        ],
        "c2": [
            fact("OpenAI Inc.", "Board", "OpenAI Inc. restructured Board.", "Business", "Governance"),
            fact("Pixel 8", "Google", "Pixel 8 was built by Google.", "Hardware", "Phones"),
        ],
    }, vectors)
    hierarchy = make_hierarchy(store, vectors, enriched=True)
    b_models = branch_node_id(path_named(hierarchy, "Tech", "Models"))
    b_phones = branch_node_id(path_named(hierarchy, "Hardware", "Phones"))
    assert dict(hierarchy.chunk_transitions[b_models]).get(b_phones, 0.0) > 0.0
    alias_pairs = {(u, v) for u, v, _ in hierarchy.alias_edges}
    assert tuple(sorted(("entity_openai", "entity_openai_inc."))) in alias_pairs
    assert tuple(sorted(("entity_pixel_7", "entity_pixel_8"))) not in alias_pairs


def test_diffusion_conserves_mass_and_exposes_truncation():
    store = make_store({
        "a": [fact("A", "B", "A related_to B.")],
        "b": [fact("B", "C", "B related_to C.", subtopic="Other")],
    })
    config = method(bottom_up_weight=1.0, seed_sentences=1, diffusion_iterations=1, diffusion_tolerance=1e-12)
    hierarchy = make_hierarchy(store, enriched=True)
    router = DiffusionRouter(store, hierarchy, config, runtime())
    first, second = (branch_node_id(path) for path in hierarchy.branches)
    assert dict(hierarchy.entity_transitions[first])[second] > 0
    prob = {(router.order[s], router.order[t]): w for s, t, w in zip(router.sources, router.targets, router.weights)}
    methods = branch_node_id(path_named(hierarchy, "Research", "Methods"))
    assert prob[methods, "entity_a"] > prob[methods, "entity_b"]
    assert prob["entity_a", methods] > prob["entity_b", first] + prob["entity_b", second]
    assert prob[first, second] > 0
    assert router.seeds(query(store)).sum() == pytest.approx(1.0)
    outgoing = np.bincount(router.sources, weights=router.weights, minlength=len(router.order))
    assert np.allclose(outgoing[~router.dangling], 1)
    scores, diagnostics = router.score(query(store, text="Tell me about A"))
    assert diagnostics["iterations"] == 1
    assert diagnostics["converged"] is False
    assert scores.provenance.get(path_named(hierarchy, "Research", "Other")) == "entity_b"


def test_hybrid_surfaces_dual_slot_bridge_preview_on_second_hop_card(monkeypatch):
    monkeypatch.setattr("canon.routing.preview.get_chat_tokenizer", lambda path: Tokenizer())
    s_hop1 = "Beloved was written by Toni Morrison."
    s_hop2 = "She was born in Lorain."
    s_decoy = "Another author was born in Paris."
    vectors = {
        s_hop1: [1.0, 0.0, 0.0],
        s_decoy: [0.8, 0.6, 0.0],
        s_hop2: [0.1, 0.99, 0.0],
        "Toni Morrison - related_to - Lorain": [0.1, 0.99, 0.0],
    }
    store = make_store({
        "c1": [fact("Beloved", "Toni Morrison", s_hop1, "Literature", "Authorship")],
        "c2": [
            fact("Toni Morrison", "Lorain", s_hop2, "Biography", "Birthplaces"),
            fact("Other Author", "Paris", s_decoy, "Biography", "Birthplaces"),
        ],
    }, vectors)
    hierarchy = make_hierarchy(store, vectors, enriched=True)
    client = client_for('{"paths":[1,2]}')
    ctx = query(
        store,
        scores=[
            0.95 if r.sentence == s_hop1 else (0.70 if r.sentence == s_decoy else 0.30)
            for r in store.records
        ],
        text="In which city was the author of Beloved born?",
        vector=[1.0, 0.0, 0.0],
    )
    result = HybridRouter(store, hierarchy, method(routing="hybrid", preview_sentence_tokens=80), runtime(), client).route(ctx)
    assert result.diagnostics["bridge_preview_cards"] >= 1
    payload = json.loads(client.chat.completions.create.call_args.kwargs["messages"][1]["content"].split("\n", 1)[1])
    bio_cards = [card for topic in payload["topics"] if topic["topic"] == "Biography" for card in topic["paths"]]
    assert len(bio_cards) == 1
    assert "Toni Morrison" in bio_cards[0].get("bridge", "")
    assert "Lorain" in bio_cards[0].get("bridge", "")


def test_a_uses_the_prepared_index_without_online_chat():
    store = make_store({"a": [fact("A", "B", "A linked B.")]})
    config = method()
    retriever = CanonRetriever(store, make_hierarchy(store), Encoder(), config, runtime(), client=None)
    result = retriever.retrieve("Question")
    assert result["chunks"] == ["a"]
    assert result["diagnostics"]["routing_calls"] == 0


def test_b_uses_one_joint_call_and_validates_path_ids(monkeypatch):
    monkeypatch.setattr("canon.routing.preview.get_chat_tokenizer", lambda path: Tokenizer())
    store = make_store({"a": [fact("A", "B", "A linked B.", "Biology", "History")],
                        "b": [fact("C", "D", "C linked D.", "Film", "History")]})
    config = method(routing="b")
    hierarchy = make_hierarchy(store)
    client = client_for('{"paths":[2]}')
    retriever = CanonRetriever(store, hierarchy, Encoder(), config, runtime(), MeteredClient(client))
    result = retriever.retrieve("Question")
    assert len(result["paths"]) == 1
    assert result["diagnostics"]["routing_calls"] == 1
    assert client.chat.completions.create.call_count == 1
    payload = json.loads(client.chat.completions.create.call_args.kwargs["messages"][1]["content"].split("\n", 1)[1])
    selected_topic = next(topic for topic in payload["topics"] if any(card["id"] == 2 for card in topic["paths"]))
    assert hierarchy.nodes[result["paths"][0]["topic_id"]]["label"] == selected_topic["topic"]
    assert all(card["preview"] for topic in payload["topics"] for card in topic["paths"])


def test_preview_failures_have_finite_budget_and_deterministic_fallback(monkeypatch):
    monkeypatch.setattr("canon.routing.preview.get_chat_tokenizer", lambda path: Tokenizer())
    store = make_store({"a": [fact("A", "B", "One")]})
    config = method(routing="b")
    hierarchy = make_hierarchy(store)
    client = client_for('{"paths":[true]}')
    router = EvidencePreviewRouter(store, hierarchy, config, runtime(), client)
    result = router.route(query(store))
    assert client.chat.completions.create.call_count == 3
    assert result.diagnostics["fallback"] == "candidate_scores"
    assert result.paths == hierarchy.branches


def test_hybrid_composes_diffusion_with_exactly_one_joint_call(monkeypatch):
    monkeypatch.setattr("canon.routing.preview.get_chat_tokenizer", lambda path: Tokenizer())
    store = make_store({"a": [fact("A", "B", "One")], "b": [fact("C", "D", "Two", subtopic="Other")]})
    config = method(routing="hybrid")
    client = client_for('{"paths":[1]}')
    result = HybridRouter(store, make_hierarchy(store), config, runtime(), client).route(query(store))
    assert result.diagnostics["mode"] == "hybrid"
    assert "iterations" in result.diagnostics
    assert client.chat.completions.create.call_count == 1


def test_preview_trimming_keeps_ids_valid_with_a_bounded_input(monkeypatch):
    class BudgetTokenizer(Tokenizer):
        def count_messages(self, messages, **kwargs):
            payload = json.loads(messages[1]["content"].split("\n", 1)[1])
            return 200 + 100 * sum(len(topic["paths"]) for topic in payload["topics"])

    monkeypatch.setattr("canon.routing.preview.get_chat_tokenizer", lambda path: BudgetTokenizer())
    store = make_store({str(i): [fact(f"A{i}", f"B{i}", f"Sentence {i}", subtopic=f"Branch {i}")] for i in range(6)})
    config = method(routing="b", preview_input_tokens=500)
    client = client_for('{"paths":[3]}')
    result = EvidencePreviewRouter(store, make_hierarchy(store), config, runtime(topic_choice_max=1), client).route(query(store))
    assert result.diagnostics["candidate_paths"] == 4
    assert result.diagnostics["prompt_paths"] == 3
    assert result.diagnostics["input_tokens_estimate"] <= 500
    assert result.diagnostics["previews_removed"] is False
    assert result.diagnostics["retained_previews"] == 3
    assert len(result.paths) == 1


def test_permanent_routing_error_keeps_usage_without_retry_or_fallback(monkeypatch):
    class PermanentAPIError(Exception):
        status_code = 401

    monkeypatch.setattr("canon.routing.preview.APIStatusError", PermanentAPIError)
    monkeypatch.setattr("canon.routing.preview.get_chat_tokenizer", lambda path: Tokenizer())
    store = make_store({"a": [fact("A", "B", "One")]})
    config = method(routing="b")
    raw = client_for("")
    raw.chat.completions.create.side_effect = PermanentAPIError("private response body")
    retriever = CanonRetriever(store, make_hierarchy(store), Encoder(), config, runtime(), MeteredClient(raw))
    with pytest.raises(RuntimeError) as captured:
        retriever.retrieve("Question")
    assert raw.chat.completions.create.call_count == 1
    assert captured.value.diagnostics["routing_calls"] == 1
    assert "private response body" not in str(captured.value.diagnostics)


def test_unfit_preview_is_rejected_before_remote_call(monkeypatch):
    monkeypatch.setattr("canon.routing.preview.get_chat_tokenizer", lambda path: Tokenizer())
    store = make_store({"a": [fact("A", "B", "One")]})
    config = method(routing="b", preview_input_tokens=1)
    client = client_for('{"paths":[1]}')
    with pytest.raises(ValueError, match="input budget"):
        EvidencePreviewRouter(store, make_hierarchy(store), config, runtime(), client).route(query(store))
    client.chat.completions.create.assert_not_called()


def test_baseline_adapter_resolves_same_label_within_its_parent(monkeypatch):
    store = make_store({"a": [fact("A", "B", "One", "Biology", "History")], "b": [fact("C", "D", "Two", "Film", "History")]})
    hierarchy = make_hierarchy(store)
    monkeypatch.setattr("canon.routing.baseline.choose_topics_from_graph", lambda *args, **kwargs: ["Film"])
    monkeypatch.setattr("canon.routing.baseline.choose_subtopics_for_topic", lambda **kwargs: [
        kwargs["graph"].nodes[child]["label"] for child in hierarchy.children[kwargs["topic_nid"]]
    ])
    result = BaselineRouter(hierarchy, runtime(), object()).route(query(store))
    assert result.paths == [path_named(hierarchy, "Film", "History")]


def test_branch_balance_protects_other_branch_before_k1_truncation():
    store = make_store({"a": [fact("A", "B", "One", subtopic="First")],
                        "b": [fact("C", "D", "Two", subtopic="First")],
                        "c": [fact("E", "F", "Three", subtopic="Second")]})
    config = method(balance=True)
    hierarchy = make_hierarchy(store)
    values = {"One": 0.99, "Two": 0.98, "Three": 0.95}
    context = query(store, [values[record.sentence] for record in store.records])
    routes = RoutingResult(hierarchy.branches)
    plain = Allocator(store, hierarchy, replace(config, balance=False)).select(context, routes, list(range(3)), 2, 2)
    assert plain.chunks == ["a", "b"]
    balanced = Allocator(store, hierarchy, config).select(context, routes, list(range(3)), 2, 2)
    assert balanced.chunks == ["a", "c"]
    assert len(balanced.indices) == 2
    assert all(any(occ.chunk_id == chunk for index in balanced.indices for occ in store.records[index].occurrences) for chunk in balanced.chunks)


def test_bridge_bonus_uses_real_shared_entity_in_a_different_branch():
    store = make_store({"a": [fact("Anchor", "Relay", "First", subtopic="Hop1")],
                        "b": [fact("Relay", "Answer", "Second", subtopic="Hop2")],
                        "c": [fact("Noise", "Other", "Third", subtopic="Hop2")]})
    config = method(bridge=True, bridge_seed_sentences=1)
    hierarchy = make_hierarchy(store)
    raw = {"First": 0.9, "Second": 0.5, "Third": 0.6}
    context = query(store, [raw[record.sentence] for record in store.records], "Tell me about Anchor")
    scores, entities = bridge_scores(context, RoutingResult(hierarchy.branches), list(range(3)), store, hierarchy, config)
    assert "entity_anchor" not in entities
    assert "entity_relay" in entities
    by_text = {record.sentence: scores[index] for index, record in enumerate(store.records)}
    assert by_text["Second"] > 0.5
    assert by_text["Third"] == 0.6


def test_invalid_k_budgets_fail_before_routing():
    store = make_store({"a": [fact("A", "B", "One")]})
    config = method()
    retriever = CanonRetriever(store, make_hierarchy(store), Encoder(), config, runtime())
    retriever.router = MagicMock()
    with pytest.raises(ValueError):
        retriever.retrieve("Question", top_k1=1, top_k2=2)
    retriever.router.route.assert_not_called()


def test_usage_counts_stay_in_their_query_scope():
    raw = client_for('{"paths":[1]}')
    client = MeteredClient(raw)
    first, second = [], []
    with record_calls(first, "routing"):
        client.with_options(max_retries=0).chat.completions.create(model="mock")
    with record_calls(second, "answer"):
        client.chat.completions.create(model="mock")
    assert first[0]["stage"] == "routing" and second[0]["stage"] == "answer"
    assert first[0]["total_tokens"] == 25


def test_cache_identity_and_corruption_are_rejected(tmp_path):
    atomic_json(tmp_path / "data.json", {"value": 1})
    finish_cache(tmp_path, {"method": "a"}, ("data.json",), 0.0)
    assert valid_cache(tmp_path, {"method": "a"}, ("data.json",))
    with pytest.raises(ValueError, match="identity"):
        valid_cache(tmp_path, {"method": "b"}, ("data.json",))
    atomic_json(tmp_path / "data.json", {"value": 2})
    with pytest.raises(ValueError, match="corrupt"):
        valid_cache(tmp_path, {"method": "a"}, ("data.json",))


def test_duplicate_queries_keep_distinct_ids_and_positions(tmp_path):
    atomic_json(tmp_path / "qa.json", [{"query": "Same", "answer": "A"}, {"query": "Same", "answer": "B"}])
    config = SimpleNamespace(dataset_name="demo", get_questions_file=lambda: tmp_path / "qa.json", get_dataset_dir=lambda: tmp_path)
    questions, _ = load_questions(config, None, None)
    assert len({question["qid"] for question in questions}) == 2
    assert [question["row_index"] for question in questions] == [0, 1]


def test_checkpoints_resume_successes_without_retrieval(tmp_path):
    questions = [{"qid": "demo:hash:0", "query": "Q", "row_index": 0, "source_id": None}]
    directory = tmp_path / "retrieve"
    atomic_json(directory / "questions/000000.json", {
        **questions[0], "run_fingerprint": "fingerprint", "status": "ok", "retrieval": {"chunks": ["c"]},
    })
    retriever = MagicMock()
    result = run_questions("retrieve", directory, "fingerprint", questions, runtime(), None, retriever, None, False)
    assert result["failed"] == 0
    retriever.retrieve.assert_not_called()


def test_answerer_injection_keeps_all_source_chunks_without_constructing_old_retriever(monkeypatch):
    from generate import graph_rag

    original_constructor = MagicMock(side_effect=AssertionError("Old retriever must not be created"))
    monkeypatch.setattr(graph_rag, "Retriever", original_constructor)
    monkeypatch.setattr(graph_rag, "get_chat_tokenizer", lambda path: SimpleNamespace(count_text=lambda text: len(text)))
    client = client_for("Answer")
    config = runtime(chat_model="mock", dataset_name="demo")
    retrieval = {"chunks": ["a", "b"], "edges": [{
        "source": "A", "target": "B", "label": "related_to", "sentence": "Evidence",
        "chunk_id": "a", "chunk_ids": ["a", "b"],
    }]}
    retriever = SimpleNamespace(retrieve=lambda *args, **kwargs: retrieval)
    rag = graph_rag.GraphRAG(
        dataset_name="demo", answer_prompt="{{question}}\n{{context}}", system_prompt="Use evidence",
        default_top_k1=2, default_top_k2=2, temperature=0, max_output_tokens=64,
        retriever=retriever, client=client, config=config, chunk_map={"a": "First chunk", "b": "Second chunk"},
    )
    answer, _, _ = rag.answer("Question")
    assert answer == "Answer"
    assert rag.all_sentence_chunk_ids == ["a", "b"]
    assert rag.last_retrieval is retrieval
    original_constructor.assert_not_called()


def test_source_order_survives_sentence_sorting_and_artifact_round_trip(tmp_path):
    blocks = [
        {"chunk_id": "c0", "content": "First", "triples": [fact("A", "B", "Zebra evidence", "Business", "Zulu role")]},
        {"chunk_id": "c1", "content": "Second", "triples": [fact("C", "D", "Alpha evidence", "Business", "Alpha role"),
                                                               fact("E", "F", "Other evidence", "Academia", "Shared")]},
    ]
    chunks = {block["chunk_id"]: block["content"] for block in blocks}
    store = EvidenceStore.build(blocks, chunks, Encoder())
    assert store.records[0].sentence == "Alpha evidence"
    hierarchy = make_hierarchy(store, source_order=occurrence_order(blocks))
    hierarchy.save(tmp_path)
    restored = HierarchyArtifacts.load(tmp_path, store)
    for graph in (hierarchy, restored):
        assert [data["label"] for _, data in graph.graph.nodes(data=True) if data["type"] == "topic"] == ["Business", "Academia"]
        assert [graph.nodes[child]["label"] for child in graph.children["topic_business"]] == ["Zulu role", "Alpha role"]


def test_raw_node_keeps_last_display_label_from_extraction():
    blocks = [{"chunk_id": "c", "content": "Content", "triples": [
        fact("A", "B", "One", "Business"), fact("C", "D", "Two", "Business"),
        fact("E", "F", "Three", "business"),
    ]}]
    store = EvidenceStore.build(blocks, {"c": "Content"}, Encoder())
    hierarchy = make_hierarchy(store, source_order=occurrence_order(blocks))
    assert hierarchy.nodes["topic_business"]["label"] == "business"


def test_coverage_cannot_win_just_by_accumulating_many_low_quality_branches():
    noise = [fact(f"N{i}", f"M{i}", "Noise", subtopic=f"Noise branch {i}") for i in range(20)]
    store = make_store({"relevant": [fact("A", "B", "Relevant", subtopic="Target")], "noise": noise})
    config = method(balance=True, coverage_anchor_fraction=0.0)
    hierarchy = make_hierarchy(store)
    scores = [0.95 if record.sentence == "Relevant" else 0.3 for record in store.records]
    result = Allocator(store, hierarchy, config).select(query(store, scores), RoutingResult(hierarchy.branches), [0, 1], 1, 1)
    assert result.chunks == ["relevant"]
    assert result.diagnostics["coverage_path_weight_sum"] == pytest.approx(1)


def test_half_budget_protects_raw_relevance_and_keeps_k1_k2_limits():
    store = make_store({str(i): [fact(f"A{i}", f"B{i}", f"Sentence {i}", subtopic=f"Branch {i}")] for i in range(6)})
    config = method(balance=True)
    hierarchy = make_hierarchy(store)
    values = {f"Sentence {i}": 1 - i * 0.05 for i in range(6)}
    scores = [values[record.sentence] for record in store.records]
    result = Allocator(store, hierarchy, config).select(query(store, scores), RoutingResult(hierarchy.branches), list(range(6)), 4, 4)
    assert result.diagnostics["protected_chunks"] == ["0", "1"]
    assert len(result.chunks) == 4 and len(result.indices) == 4


def test_route_replay_is_per_question_and_makes_no_routing_call(tmp_path):
    store = make_store({"a": [fact("A", "B", "One")], "b": [fact("B", "C", "Two", subtopic="Other")]})
    config = method()
    hierarchy = make_hierarchy(store)
    topic, subtopic = hierarchy.branches[0]
    question = {"qid": "demo:hash:0", "row_index": 0, "query": "Question"}
    atomic_json(tmp_path / "manifest.json", {"fingerprint": "source", "identity": {"routing_signature": "signature"}})
    atomic_json(tmp_path / "generate_short/questions/000000.json", {
        **question, "run_fingerprint": "source", "status": "ok", "result": "Not used by replay",
        "retrieval": {"paths": [{"topic_id": topic, "subtopic_id": subtopic, "score": 1.0, "bridge_entity": "entity_b"}],
                      "diagnostics": {"routing": {"mode": "a"}, "routing_calls": 0}},
    })
    replay = RoutingReplay(tmp_path, "signature")
    base = CanonRetriever(store, hierarchy, Encoder(), config, runtime(), router=ReplayOnlyRouter())
    fixed = base.with_routing(question["query"], replay.load(question))
    result = fixed.retrieve(question["query"])
    assert result["diagnostics"]["routing_calls"] == 0
    assert result["diagnostics"]["routing"]["replayed"] is True
    assert replay.load(question).provenance[(topic, subtopic)] == "entity_b"
    assert isinstance(base.router, ReplayOnlyRouter)
    with pytest.raises(ValueError, match="matching question"):
        replay.load({**question, "qid": "another-question"})
    with pytest.raises(ValueError, match="same routing index"):
        RoutingReplay(tmp_path, "other-signature")
    source_path = tmp_path / "generate_short/questions/000000.json"
    rewritten = json.loads(source_path.read_text(encoding="utf-8"))
    rewritten["retrieval"]["paths"][0]["score"] = 0.5
    atomic_json(source_path, rewritten)
    new_snapshot = RoutingReplay(tmp_path, "signature")
    assert replay.load(question).scores[(topic, subtopic)] == 1.0
    assert new_snapshot.load(question).scores[(topic, subtopic)] == 0.5
    assert replay.metadata()["routes_sha256"] != new_snapshot.metadata()["routes_sha256"]


def test_failed_replay_cannot_reuse_previous_questions_retrieval(tmp_path, monkeypatch):
    questions = [{"qid": f"demo:hash:{i}", "query": f"Question {i}", "row_index": i} for i in range(2)]
    replay = MagicMock()
    replay.load.side_effect = [RoutingResult([]), ValueError("Missing replay checkpoint")]
    retriever = MagicMock()
    rag = SimpleNamespace(last_retrieval={}, retriever=retriever)

    def answer(_query):
        rag.last_retrieval = {"chunks": ["first-question-only"], "diagnostics": {"seconds": {"retrieval": 0.1}}}
        return "Answer", 0.1, 1

    rag.answer = MagicMock(side_effect=answer)
    monkeypatch.setattr("canon.pipeline.make_answerer", lambda *args, **kwargs: rag)
    result = run_questions("generate_long", tmp_path, "target", questions, runtime(max_workers=1),
                           None, retriever, None, False, replay=replay)
    failed = json.loads((tmp_path / "questions/000001.json").read_text(encoding="utf-8"))
    assert result["failed"] == 1 and failed["status"] == "error"
    assert failed["retrieval"] == {}
    assert rag.answer.call_count == 1


def test_e_switches_do_not_change_routing_replay_settings_while_index_switch_does():
    base = CanonConfig()
    assert base.bridge is False and base.balance is True
    changed = replace(base, bridge=not base.bridge, balance=not base.balance, coverage_weight=0.1, coverage_anchor_fraction=0.0)
    assert base.routing_settings() == changed.routing_settings()
    assert base.routing_settings() != replace(base, index=False).routing_settings()
    parsed = build_parser().parse_args(["--dataset", "multihop_1000", "--index", "off", "--routing", "hybrid"])
    assert parsed.index is False and parsed.routing == "hybrid"


def test_tier2_materialization_rescues_high_degree_named_entity_and_filters_generic_noise():
    # Build >13 branches touching 'Taylor Swift' and generic noise 'last week' so deg > 12.
    chunks = {
        f"noise_{i}": [
            fact("Taylor Swift", f"Venue{i}", f"Taylor Swift performed at Venue{i}.", f"Music{i}", "Tour"),
            fact("last week", f"Event{i}", f"It happened last week at Event{i}.", f"News{i}", "Report"),
        ]
        for i in range(15)
    }
    chunks["hop1"] = [fact("Taylor Swift", "Travis Kelce", "Taylor Swift attended with Travis Kelce.", "Entertainment", "Couples")]
    chunks["hop2_target"] = [fact("Travis Kelce", "Chiefs", "Travis Kelce plays tight end for Chiefs.", "Sports", "Roster")]
    chunks["tier1_filler_a"] = [fact("CoupleA", "StoryA", "CoupleA appeared in StoryA.", "Entertainment", "Couples")]
    chunks["tier1_filler_b"] = [fact("CoupleB", "StoryB", "CoupleB appeared in StoryB.", "Entertainment", "Couples")]
    store = make_store(chunks)
    hierarchy = make_hierarchy(store, enriched=True)

    selected_path = path_named(hierarchy, "Entertainment", "Couples")
    assert hierarchy.entity_branch_degree["entity_taylor_swift"] > 12
    assert hierarchy.entity_branch_degree["entity_last_week"] > 12

    raw_by_chunk = {
        "hop1": 0.92,
        "hop2_target": 0.78,
        "tier1_filler_a": 0.70,
        "tier1_filler_b": 0.69,
    }
    scores_vec = np.asarray([
        raw_by_chunk.get(rec.occurrences[0].chunk_id, 0.20)
        for rec in store.records
    ])
    ctx = query(store, scores_vec, text="What team does Taylor Swift's partner play for?")
    routing = RoutingResult([selected_path], {selected_path: 1.0}, {"mode": "hybrid"})

    cands, mat = materialize_subgraph(ctx, routing, hierarchy, store, routing_mode="hybrid")
    cand_entities = {e for idx in cands for e in store.records[idx].entity_ids}
    assert "entity_taylor_swift" in cand_entities
    assert "entity_travis_kelce" in cand_entities
    assert not any(
        store.records[idx].occurrences[0].chunk_id.startswith("noise_")
        and "last_week" in store.records[idx].occurrences[0].source_id
        for idx in cands
    )
    assert mat["scoped_materialization"] is True and mat["tier2_sentences"] > 0

    selection = Allocator(store, hierarchy, method(routing="hybrid", bridge=False, balance=True)).select(
        ctx, routing, cands, k1=3, k2=2,
    )
    assert selection.chunks == ["hop1", "hop2_target"]
    assert selection.diagnostics["active_coverage_paths"] == 1


def test_baseline_router_reads_gexf_and_uses_unscoped_subtopics_with_enriched_index(tmp_path, monkeypatch):
    from index.json_to_gexf import convert_json_to_gexf

    pronominal_target = "It acquired DeepMind in 2014."
    vectors = {
        "Finance mention of Acme.": [0.4, 0.9, 0.0],
        "Google": [1.0, 0.0, 0.0],
        pronominal_target: [0.1, 0.99, 0.0],
        "Who acquired DeepMind in 2014?": [1.0, 0.0, 0.0],
    }
    blocks = [
        {"chunk_id": "c_fin", "content": "Finance text", "triples": [
            fact("Acme", "Stocks", "Finance mention of Acme.", "Finance", "Company"),
        ]},
        {"chunk_id": "c_tech", "content": "Tech text", "triples": [
            fact("Google", "DeepMind", pronominal_target, "Technology", "Company"),
        ]},
    ]
    graph_json = tmp_path / "graph.json"
    gexf_file = tmp_path / "graph.gexf"
    atomic_json(graph_json, blocks)
    convert_json_to_gexf(str(graph_json), str(gexf_file))

    chunk_map = {b["chunk_id"]: b["content"] for b in blocks}
    enc = Encoder(vectors)
    store = EvidenceStore.build(blocks, chunk_map, enc)
    hierarchy = build_hierarchy(store, enc, enriched=True, source_order=occurrence_order(blocks))

    # Blind label router guesses wrong parent topic ('Finance' > 'Company'), while gold fact lives under 'Technology' > 'Company'.
    monkeypatch.setattr("canon.routing.baseline.choose_topics_from_graph", lambda *args, **kwargs: ["Finance"])
    monkeypatch.setattr("canon.routing.baseline.choose_subtopics_for_topic", lambda **kwargs: ["Company"])

    rt = runtime(top_k1=2, top_k2=1, get_graph_gexf_file=lambda: gexf_file)
    cfg = method(index=True, routing="baseline", bridge=False, balance=True)
    retriever = CanonRetriever(store, hierarchy, enc, cfg, rt, client=object())
    result = retriever.retrieve("Who acquired DeepMind in 2014?", top_k1=2, top_k2=1)

    assert result["diagnostics"]["routing"]["graph_source"] == "gexf"
    assert result["diagnostics"]["index_enriched"] is True
    assert result["diagnostics"]["materialization"]["scoped_materialization"] is False
    assert result["diagnostics"]["materialization"]["baseline_unscoped"] is True
    # Merged GEXF subtopic 'Company' pulls in c_tech, and enriched anchor+lexical scoring ranks c_tech #1!
    assert result["chunks"] == ["c_tech"]



def test_null_queries_remain_regular_questions(tmp_path):
    atomic_json(tmp_path / "qa.json", [{"query": "Known", "answer": "A"},
                                      {"query": "Unanswerable", "answer": "Insufficient information."}])
    atomic_json(tmp_path / "metadata.json", [{"query": "Known", "question_type": "inference_query"},
                                            {"query": "Unanswerable", "question_type": "null_query"}])
    config = SimpleNamespace(dataset_name="demo", get_questions_file=lambda: tmp_path / "qa.json", get_dataset_dir=lambda: tmp_path)
    questions, _ = load_questions(config, None, None)
    assert [question["query"] for question in questions] == ["Known", "Unanswerable"]
