"""Offline tests for fact selection and fixed-fact placement."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from canon.allocation.facts import FactOrganizer, fact_cards
from canon.core.config import CanonConfig
from canon.core.io import atomic_json, atomic_jsonl, file_digest, read_json
from canon.core.telemetry import MeteredClient, record_calls
from canon.pipeline import build_parser, run
from evaluate.compare_route_a import BASELINE, compare
from generate.short_prompt import load_short_prompt


def occurrence(n, source, label, target):
    return {"chunk_id": f"c{n}", "source": source, "label": label, "target": target}


def retrieval():
    first = occurrence(1, "Film", "producer", "M")
    other = occurrence(1, "Film", "starred", "Jones")
    career = occurrence(2, "Jones", "former job", "footballer")
    extra = occurrence(3, "Another film", "director", "Jane")
    edges = [
        {**first, "sentence": "Film starred Jones.", "occurrences": [first, first, other]},
        {**career, "sentence": "Jones was a footballer.", "occurrences": [career]},
        {**extra, "sentence": "Jane directed another film.", "occurrences": [extra]},
    ]
    return {"chunks": ["c1", "c2"], "edges": edges, "paths": [],
            "diagnostics": {"index_enriched": True, "routing": {"mode": "a"}, "materialization": {},
                            "allocation": {"bridge": False, "balance": True}, "fallback": None,
                            "entity_filter_size": 3, "seconds": {"retrieval": 2.5}}}


def completion(content):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content), finish_reason="stop")],
                           usage=SimpleNamespace(prompt_tokens=100, completion_tokens=10, total_tokens=110))


@pytest.fixture
def tokenizer(monkeypatch):
    tok = SimpleNamespace(count_messages=lambda messages, **kw: sum(len(m["content"]) for m in messages),
                          count_text=len)
    monkeypatch.setattr("canon.allocation.facts.get_chat_tokenizer", lambda path: tok)
    monkeypatch.setattr("generate.graph_rag.get_chat_tokenizer", lambda path: tok)
    return tok


def organizer(content, **overrides):
    client = MagicMock()
    client.with_options.return_value = client
    client.chat.completions.create.return_value = completion(content)
    config = CanonConfig.from_env(**{"fact_mode": "chain", **overrides})
    runtime = SimpleNamespace(chat_model="mock", chat_tokenizer_path="local",
                              llm_extra_body=lambda: {}, max_context_length=49152)
    return FactOrganizer(config, runtime, MeteredClient(client)), client


def test_chain_preserves_id_order_and_mentions_only_real_links(tokenizer):
    r = retrieval()
    cards, ids = fact_cards(r["edges"])
    assert list(ids) == ["1.1", "1.3", "2.1", "3.1"]
    assert cards[0].count("producer") == 1
    organize, raw = organizer('{"groups":[["1.3","2.1"],["3.1"]]}', fact_layout="front")
    answer_calls = []
    with record_calls(answer_calls, "answer"):
        prefix, remaining, suffix = organize("What was the actor's previous job?", r)
    assert not suffix
    assert "producer" not in prefix and "starred" in prefix and "former job" in prefix
    assert "Shared entity: Jones" in prefix and prefix.count("Shared entity:") == 1
    assert "Fact 1.3, Chunk 1" in prefix and "Fact 3.1, c3" in prefix
    assert not remaining and len(r["edges"]) == 3
    assert answer_calls == []
    diag = r["diagnostics"]["fact_selection"]
    assert diag["calls"][0]["stage"] == "fact_selection"
    raw.with_options.assert_called_once_with(max_retries=0)
    request = raw.chat.completions.create.call_args.kwargs
    assert request["max_tokens"] == 512
    assert request["response_format"]["json_schema"]["strict"]


@pytest.mark.parametrize("text", ['{"groups":[["1.2"]]}', '{"groups":[["9.9"]]}',
                                   '{"groups":[[true]]}', '{"groups":[],"answer":"invented"}'])
def test_invalid_fact_cannot_reach_answerer(tokenizer, text):
    organize, _ = organizer(text)
    with pytest.raises(ValueError):
        organize("Q", retrieval())


@pytest.mark.parametrize("layout", ["front", "tail", "notes"])
def test_empty_selection_preserves_original_context(tokenizer, layout):
    organize, _ = organizer('{"groups":[]}', fact_layout=layout)
    r = retrieval()
    assert organize("Q", r) == ("", r["edges"], "")


def test_trimming_preserves_tail_for_the_answerer(tokenizer):
    tokenizer.count_messages = lambda messages, **kw: 200 if "3.1 " in messages[1]["content"] else 80
    organize, raw = organizer('{"groups":[["2.1","1.3"]]}', fact_mode="rank", fact_input_tokens=100, fact_layout="front")
    r = retrieval()
    prefix, remaining, _ = organize("Q", r)
    assert "Ranked facts" in prefix and "Shared entity" not in prefix
    assert prefix.index("2.1") < prefix.index("1.3")
    assert remaining == r["edges"][2:]
    assert r["diagnostics"]["fact_selection"]["shown_sentences"] == 2
    assert "3.1" not in str(raw.chat.completions.create.call_args.kwargs["response_format"])


def test_position_only_keeps_chain_and_other_evidence_identical(tokenizer):
    selected = '{"groups":[["2.1","1.3"]]}'
    front, _ = organizer(selected, fact_layout="front")
    tail, _ = organizer(selected, fact_layout="tail")
    before, rest, after = front("Q", retrieval())
    begin, same_rest, end = tail("Q", retrieval())
    assert not begin and not after
    assert rest == same_rest == retrieval()["edges"][2:]
    assert before == end[2:] + "\n\n"


def test_notes_keep_all_sentences_and_avoid_false_chains(tokenizer):
    org, raw = organizer('{"groups":[["1.1","1.3"],["3.1","1.3"]]}', fact_layout="notes")
    r = retrieval()
    pre, edges, post = org("Q", r)
    assert raw.chat.completions.create.call_count == 1
    assert not pre and edges == retrieval()["edges"]
    assert post.count("See Evidence 1:") == 1 and "See Evidence 3:" in post
    assert "producer" in post and post.count("starred") == 1
    assert "Shared entity" not in post and "Evidence chain" not in post
    assert all(e["sentence"] not in post for e in edges)


@pytest.mark.parametrize("groups", [[], [["1.3", "2.1"]]])
def test_saved_groups_never_call_selector(groups):
    org, raw = organizer("unreachable", fact_layout="notes")
    r = retrieval()
    r["diagnostics"]["saved_fact_groups"] = groups
    _, _, notes = org("Q", r)
    raw.chat.completions.create.assert_not_called()
    diag = r["diagnostics"]["fact_selection"]
    assert diag["replayed"] and diag["groups"] == groups and diag["calls"] == []
    assert bool(notes) == bool(groups)


@pytest.mark.parametrize("invalid", [None, [["1.2"]], [["99.9"]], [[True]]])
def test_bad_saved_ids_fail_without_retry(invalid):
    org, raw = organizer("unreachable")
    r = retrieval()
    r["diagnostics"]["saved_fact_groups"] = invalid
    with pytest.raises(ValueError):
        org("Q", r)
    raw.chat.completions.create.assert_not_called()


def test_replay_cli_aligned_scoring_and_resume(tmp_path, monkeypatch, tokenizer):
    from canon import pipeline
    monkeypatch.setenv("THRAG_STORAGE_ROOT", str(tmp_path))
    monkeypatch.setenv("CANON_ROUTING", "hybrid")
    monkeypatch.setenv("CANON_BRIDGE", "true")
    monkeypatch.setenv("CANON_FACT_MODE", "off")
    runtime = pipeline.get_config("demo")
    qa = runtime.get_questions_file()
    atomic_json(qa, [{"query": " Question? ", "answer": "footballer"}])
    questions, qa_hash = pipeline.load_questions(runtime, None, None)
    kv = runtime.get_kv_store_file()
    atomic_json(kv, {"c1": {"content": "First chunk"}, "c2": {"content": "Second chunk"}})
    base = runtime.results_dir / "canon/runs/demo"
    source = base / BASELINE
    atomic_json(source / "manifest.json", {"fingerprint": "ref", "identity": {
        "qa_sha256": qa_hash, "runtime": {"dataset_name": "demo", "top_k1": runtime.top_k1, "top_k2": runtime.top_k2},
        "method": CanonConfig().to_dict(), "short_prompt": load_short_prompt().snapshot(),
        "artifacts": {"evidence": {"kv_sha256": file_digest(kv)}},
    }})
    row = {**questions[0], "status": "ok"}
    atomic_jsonl(source / "generate_short/retrievals.jsonl", [{**row, "retrieval": retrieval()}])
    atomic_json(source / "generate_short/answers.json", [{**row, "result": "old answer", "meta": {"answer_calls": []}}])
    raw = MagicMock()
    raw.with_options.return_value = raw
    raw.chat.completions.create.side_effect = [completion('{"groups":[["1.3","2.1"]]}'), completion("footballer")]
    monkeypatch.setattr(pipeline, "create_chat_client", lambda runtime: raw)
    monkeypatch.setattr(pipeline, "prepare_artifacts", MagicMock(side_effect=AssertionError("No rebuild")))
    name = "v4_3_route_a_chain_short"
    args = build_parser().parse_args([
        "--dataset", "demo", "--run-id", name, "--steps", "generate_short", "--index", "on",
        "--routing", "a", "--bridge", "off", "--balance", "on", "--fact-mode", "chain",
        "--evidence-from", str(source), "--fact-layout", "front", "--short-prompt", "prompt/answer_short.py",
    ])
    assert run(args)["generate_short"]["completed"]
    assert run(args)["generate_short"]["completed"]
    assert raw.chat.completions.create.call_count == 2
    prompt = raw.chat.completions.create.call_args.kwargs["messages"][1]["content"]
    assert "old answer" not in prompt and "First chunk" in prompt and "Second chunk" in prompt
    assert prompt.index("starred") < prompt.index("First chunk")
    for edge in retrieval()["edges"]:
        assert prompt.count(edge["sentence"]) == 1
    checkpoint = read_json(base / name / "generate_short/questions/000000.json")
    assert checkpoint["retrieval"]["edges"] == retrieval()["edges"]
    assert checkpoint["retrieval"]["diagnostics"]["routing_calls"] == 0
    assert [c["stage"] for c in checkpoint["meta"]["fact_calls"]] == ["fact_selection"]
    assert [c["stage"] for c in checkpoint["meta"]["answer_calls"]] == ["answer"]
    comparison = compare(base, qa, name)
    assert comparison["em_win_ids"] == [0]
    assert comparison[name]["fact_calls"] == comparison[name]["answer_calls"] == 1
    args.facts_from = base / name
    args.fact_layout = "notes"
    args.run_id = "v4_4_route_a_notes_short"
    raw.chat.completions.create.side_effect = [completion("footballer")]
    assert run(args)["generate_short"]["completed"]
    assert run(args)["generate_short"]["completed"]
    assert raw.chat.completions.create.call_count == 3
    new_prompt = raw.chat.completions.create.call_args.kwargs["messages"][1]["content"]
    assert new_prompt.index("First chunk") < new_prompt.index("producer") < new_prompt.index("[Evidence 3]")
    assert new_prompt.index("[Evidence 3]") < new_prompt.index("See Evidence 1:") < new_prompt.index("Question?")
    assert "old answer" not in new_prompt
    new_checkpoint = read_json(base / args.run_id / "generate_short/questions/000000.json")
    assert new_checkpoint["meta"]["fact_calls"] == []
    assert new_checkpoint["retrieval"]["diagnostics"]["fact_selection"]["groups"] == [["1.3", "2.1"]]
    assert compare(base, qa, args.run_id)[args.run_id]["fact_calls"] == 0
    args.fact_layout = "tail"
    with pytest.raises(ValueError, match="Run ID"):
        run(args)
    args.fact_mode = "rank"
    with pytest.raises(ValueError, match="mode"):
        run(args)
    args.fact_mode = "chain"
    original_log = source / "generate_short/retrievals.jsonl"
    original = original_log.read_bytes()
    original_log.write_bytes(b" " + original)
    with pytest.raises(ValueError, match="different evidence"):
        run(args)
    original_log.write_bytes(original)
    args.balance = False
    with pytest.raises(ValueError, match="balance"):
        run(args)
