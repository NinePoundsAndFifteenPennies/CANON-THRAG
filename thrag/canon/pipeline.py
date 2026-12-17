"""Server entrypoint for optional enhancements; never runs author comparisons."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import fields
from pathlib import Path
import re
import subprocess
import sys
import threading
from time import perf_counter
from typing import Any

from config import get_config
from model_services import create_chat_client, get_cpu_e5_encoder
from generate.short_prompt import ShortAnswerPrompt, add_short_prompt_argument, load_short_prompt
from canon.core.artifacts import PreparedArtifacts, artifact_lock, dependency_versions, model_fingerprint, prepare_artifacts, source_fingerprint
from canon.core.config import CanonConfig, parse_bool
from canon.core.io import atomic_json, atomic_jsonl, digest, file_digest, read_json
from canon.core.telemetry import MeteredClient, record_calls
from canon.allocation.facts import FactOrganizer
from canon.evidence_replay import EvidenceReplay
from canon.retriever import CanonRetriever
from canon.routing.replay import ReplayOnlyRouter, RoutingReplay, routing_signature

STEPS = ("prepare", "retrieve", "generate_short", "generate_long")


def safe_name(value: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", value):
        raise argparse.ArgumentTypeError("Use a dataset/run name containing letters, digits, '.', '_' or '-'; no directory paths")
    return value


def git_identity(root: Path) -> dict[str, Any]:
    def read(*args: str) -> str | None:
        try:
            result = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, check=False)
            return result.stdout.strip() if result.returncode == 0 else None
        except OSError:
            return None
    status = read("status", "--porcelain")
    return {"commit": read("rev-parse", "HEAD"), "working_tree_dirty": bool(status) if status is not None else None}


def runtime_identity(runtime: Any) -> dict[str, Any]:
    # Explicit allowlist: never serialize the runtime object or .env wholesale.
    names = (
        "dataset_name", "default_model", "chat_model", "llm_thinking", "e5_model_path", "e5_batch_size",
        "e5_max_length", "chat_tokenizer_path", "answer_temperature", "answer_max_tokens", "max_workers",
        "topic_choice_min", "topic_choice_max", "subtopic_choice_min", "subtopic_choice_max",
        "max_retries", "retry_backoff", "top_k1", "top_k2", "top_k1_long", "top_k2_long", "max_context_length",
    )
    identity = {name: getattr(runtime, name) for name in names}
    identity["llm_endpoint_sha256"] = digest(runtime.llm_base_url)
    identity["python_version"] = sys.version
    identity["libraries"] = dependency_versions(("numpy", "networkx", "faiss-cpu", "faiss-gpu", "openai", "transformers", "tokenizers"))
    tokenizer = Path(runtime.chat_tokenizer_path)
    identity["chat_tokenizer_fingerprint"] = model_fingerprint(tokenizer) if tokenizer.is_dir() else None
    return identity


def load_questions(runtime: Any, indices: list[int] | None, limit: int | None) -> tuple[list[dict[str, Any]], str]:
    path = runtime.get_questions_file()
    raw = read_json(path)
    if not isinstance(raw, list) or any(not isinstance(item, dict) or not isinstance(item.get("query"), str) or not item["query"].strip() for item in raw):
        raise ValueError("qa.json must contain a list of nonempty query strings")
    selected = list(range(len(raw))) if indices is None else indices
    if len(set(selected)) != len(selected) or any(index < 0 or index >= len(raw) for index in selected):
        raise ValueError("Question indices must be unique, valid zero-based qa.json positions")
    if limit is not None:
        if limit < 1:
            raise ValueError("--limit must be positive")
        selected = selected[:limit]
    if not selected:
        raise ValueError("No questions selected")
    metadata_path = runtime.get_dataset_dir() / "metadata.json"
    metadata = read_json(metadata_path) if metadata_path.exists() else [{} for _ in raw]
    if not isinstance(metadata, list) or len(metadata) != len(raw):
        raise ValueError("metadata.json and qa.json must have the same number of rows")
    qa_hash = file_digest(path)
    questions = []
    for index in selected:
        item, details = raw[index], metadata[index]
        if not isinstance(details, dict) or ("query" in details and details["query"] != item["query"]):
            raise ValueError(f"QA/metadata alignment mismatch at row {index}")
        questions.append({
            "qid": f"{runtime.dataset_name}:{qa_hash[:12]}:{index}", "row_index": index,
            "query": item["query"].strip(),
            "source_id": item.get("id", details.get("id", details.get("source_record_id", details.get("source_index")))),
        })
    return questions, qa_hash


def make_answerer(
    runtime: Any, prepared: PreparedArtifacts | EvidenceReplay, retriever: Any, client: Any, stage: str,
    short_prompt: ShortAnswerPrompt | None = None,
    organizer: FactOrganizer | None = None,
) -> Any:
    from generate.graph_rag import GraphRAG

    if stage == "generate_short":
        selected = load_short_prompt(short_prompt)
        system, prompt = selected.system_prompt, selected.answer_prompt
        k1, k2, temperature = runtime.top_k1, runtime.top_k2, 0.0
        output_tokens = max(64, min(256, runtime.answer_max_tokens))
    else:
        from generate.graph_based_rag_long import LONG_SYSTEM_PROMPT as system
        from prompt.answer import ANSWER_PROMPT as prompt
        k1, k2, temperature = runtime.top_k1_long, runtime.top_k2_long, runtime.answer_temperature
        output_tokens = runtime.answer_max_tokens
    return GraphRAG(
        dataset_name=runtime.dataset_name, answer_prompt=prompt, system_prompt=system,
        default_top_k1=k1, default_top_k2=k2, temperature=temperature, max_output_tokens=output_tokens,
        retriever=retriever, client=client, config=runtime, evidence_organizer=organizer,
        chunk_map=prepared.chunk_map if isinstance(prepared, EvidenceReplay) else prepared.store.chunk_map,
    )


def run_questions(
    stage: str, directory: Path, fingerprint: str, questions: list[dict[str, Any]], runtime: Any,
    prepared: PreparedArtifacts | EvidenceReplay, retriever: CanonRetriever | None, client: Any, force: bool,
    short_prompt: ShortAnswerPrompt | None = None,
    replay: RoutingReplay | None = None,
    organizer: FactOrganizer | None = None,
) -> dict[str, Any]:
    selected = load_short_prompt(short_prompt) if stage == "generate_short" else None
    prompt_meta = {"short_prompt": selected.metadata()} if selected is not None else {}
    directory.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = directory / "questions"
    checkpoint_dir.mkdir(exist_ok=True)
    rows: dict[str, dict[str, Any]] = {}
    pending = []
    for question in questions:
        path = checkpoint_dir / f"{question['row_index']:06d}.json"
        if path.exists() and not force:
            row = read_json(path)
            if row.get("run_fingerprint") != fingerprint or row.get("qid") != question["qid"]:
                raise ValueError(f"Question checkpoint identity mismatch: {path}")
            if row.get("status") == "ok":
                rows[question["qid"]] = row
                continue
        pending.append(question)
    local = threading.local()

    def process(question: dict[str, Any]) -> dict[str, Any]:
        calls: list[dict[str, Any]] = []
        started = perf_counter()
        row: dict[str, Any] = {**question, "run_fingerprint": fingerprint}
        if hasattr(local, "rag"):
            local.rag.last_retrieval = {}
        try:
            if isinstance(prepared, EvidenceReplay):
                query_retriever = prepared.for_question(question)
            elif replay is not None:
                query_retriever = retriever.with_routing(question["query"], replay.load(question))
            else:
                query_retriever = retriever
            if stage == "retrieve":
                retrieval = query_retriever.retrieve(question["query"])
                answer, context_tokens = None, 0
            else:
                if not hasattr(local, "rag"):
                    local.rag = make_answerer(runtime, prepared, query_retriever, client, stage, selected, organizer)
                local.rag.retriever = query_retriever
                with record_calls(calls, "answer"):
                    answer, _elapsed, context_tokens = local.rag.answer(question["query"])
                retrieval = local.rag.last_retrieval
            fact_selection = retrieval["diagnostics"].get("fact_selection")
            row.update(status="ok", result=answer, retrieval=retrieval, meta={
                "total_spent": retrieval["diagnostics"]["seconds"]["retrieval"],
                "context_tokens": context_tokens, "answer_calls": calls,
                **({"fact_calls": fact_selection["calls"]} if fact_selection is not None else {}),
                "wall_seconds": perf_counter() - started,
                **prompt_meta,
            })
        except Exception as exc:
            error_type = getattr(exc, "error_type", type(exc).__name__)
            partial = getattr(exc, "diagnostics", None)
            retrieval = {"diagnostics": partial} if partial is not None else getattr(getattr(local, "rag", None), "last_retrieval", None)
            row.update(status="error", result=f"[Error] {error_type}", error_type=error_type, retrieval=retrieval, meta={
                "answer_calls": calls, "wall_seconds": perf_counter() - started,
                **prompt_meta,
            })
            print(f"{stage} question={question['qid']} failed: {error_type}", flush=True)
        return row

    with ThreadPoolExecutor(max_workers=max(1, runtime.max_workers)) as executor:
        futures = {executor.submit(process, question): question for question in pending}
        for future in as_completed(futures):
            row = future.result()
            rows[row["qid"]] = row
            atomic_json(checkpoint_dir / f"{row['row_index']:06d}.json", row)
            print(f"{stage}: saved {len(rows)}/{len(questions)}", flush=True)
    ordered = [rows[question["qid"]] for question in questions]
    if stage != "retrieve":
        atomic_json(directory / "answers.json", [
            {key: row.get(key) for key in ("qid", "row_index", "source_id", "query", "result", "status", "meta")}
            for row in ordered
        ])
    atomic_jsonl(directory / "retrievals.jsonl", (
        {"qid": row["qid"], "row_index": row["row_index"], "query": row["query"],
         "status": row["status"], "retrieval": row.get("retrieval"), "error_type": row.get("error_type")}
        for row in ordered
    ))
    failed = sum(row["status"] != "ok" for row in ordered)
    return {"completed": failed == 0, "total": len(ordered), "failed": failed, "directory": str(directory)}


def run(args: argparse.Namespace) -> dict[str, Any]:
    runtime = get_config(args.dataset)
    cli_short_prompt = getattr(args, "short_prompt", None)
    replay_source = getattr(args, "routing_from", None)
    evidence_source = getattr(args, "evidence_from", None)
    facts_source = getattr(args, "facts_from", None)
    if facts_source and not evidence_source:
        raise ValueError("--facts-from requires --evidence-from to bind IDs to their original evidence")
    if evidence_source and args.steps not in (["generate_short"], ["generate_long"]):
        raise ValueError("--evidence-from requires a single generate_short or generate_long step")
    if cli_short_prompt is not None and "generate_short" not in args.steps:
        raise ValueError("--short-prompt requires the generate_short stage.")
    if replay_source is not None and not any(step in args.steps for step in ("retrieve", "generate_short", "generate_long")):
        raise ValueError("--routing-from requires a retrieval or answer-generation stage")
    selected_prompt = None
    if "generate_short" in args.steps:
        selected_prompt = load_short_prompt(cli_short_prompt)
        print(f"Short-answer prompt: {selected_prompt.source}", flush=True)
    overrides = {field.name: getattr(args, field.name) for field in fields(CanonConfig) if getattr(args, field.name, None) is not None}
    method = CanonConfig.from_env(**overrides)
    steps = [step for step in STEPS if step in args.steps and step != "prepare"]
    if getattr(args, "fact_mode", None) in ("chain", "rank") and not any(s.startswith("generate_") for s in steps):
        raise ValueError("Fact selection runs during generate_short or generate_long")
    print(f"CANON index={method.index} routing={method.routing} bridge={method.bridge} "
          f"balance={method.balance} fact_mode={method.fact_mode} fact_layout={method.fact_layout}", flush=True)
    if not evidence_source:
        encoder = get_cpu_e5_encoder(runtime.e5_model_path, runtime.e5_batch_size, runtime.e5_max_length)
        prepared = prepare_artifacts(runtime, method, encoder, force=args.force and "prepare" in args.steps)
        print(f"Evidence artifacts: {prepared.evidence_dir}\nRouting index: {prepared.hierarchy_dir}", flush=True)
        if not steps:
            return {"prepared": True}
    questions, qa_hash = load_questions(runtime, args.question_indices, args.limit)
    root = runtime.project_root
    source_files = list((root / "canon").rglob("*.py")) + [
        root / "prompt/topic_choice.py", root / "prompt/subtopic_choice.py", root / "prompt/answer.py",
        root / "generate/graph_rag.py", root / "generate/graph_based_rag_short.py", root / "generate/graph_based_rag_long.py",
        root / "generate/short_prompt.py",
        root / "index/topic_choice.py", root / "index/subtopic_choice.py", root / "index/label_selection.py",
        root / "config.py", root / "model_services.py",
    ]
    runtime_info = runtime_identity(runtime)
    if evidence_source:
        prepared = EvidenceReplay(evidence_source, steps[0], qa_hash, method, runtime)
        print(f"Replaying exact evidence from {evidence_source}", flush=True)
        if facts_source:
            prepared.load_facts(facts_source, method.fact_mode, questions)
            print(f"Replaying saved fact groups from {facts_source} (no selection calls)", flush=True)
        artifacts, route_signature = prepared.artifacts, None
    else:
        artifacts = prepared.identity
        route_signature = routing_signature(runtime, method, prepared, runtime_info)
    replay = RoutingReplay(Path(replay_source), route_signature) if replay_source is not None else None
    identity = {
        "schema": 2, "method": method.to_dict(), "runtime": runtime_info,
        "artifacts": artifacts, "qa_sha256": qa_hash, "questions": questions,
        "source_sha256": source_fingerprint(source_files, root),
        "routing_signature": route_signature, "routing_replay": replay.metadata() if replay is not None else None,
    }
    if evidence_source:
        identity["evidence_replay"] = prepared.metadata
    if selected_prompt is not None:
        identity["short_prompt"] = selected_prompt.snapshot()
    fingerprint = digest(identity)
    run_id = args.run_id or f"{method.routing}-{fingerprint[:20]}"
    directory = runtime.results_dir / "canon" / "runs" / runtime.dataset_name / run_id
    directory.mkdir(parents=True, exist_ok=True)
    manifest_path = directory / "manifest.json"
    if manifest_path.exists():
        manifest = read_json(manifest_path)
        if manifest.get("fingerprint") != fingerprint:
            raise ValueError("Run ID already belongs to another configuration/input; select a different --run-id")
    else:
        manifest = {"fingerprint": fingerprint, "identity": identity, "git": git_identity(root), "stages": {}}
    raw_client = None
    try:
        if (replay is None and method.routing != "a") or any(step.startswith("generate_") for step in steps):
            raw_client = create_chat_client(runtime)
        client = MeteredClient(raw_client) if raw_client is not None else None
        organizer = FactOrganizer(method, runtime, client) if method.fact_mode != "off" else None
        retriever = None
        if not evidence_source:
            retriever = CanonRetriever(
                prepared.store, prepared.hierarchy, encoder, method, runtime, client,
                router=ReplayOnlyRouter() if replay is not None else None, sentence_vectors=prepared.sentence_vectors,
            )
        with artifact_lock(directory):
            atomic_json(manifest_path, manifest)
            for step in steps:
                manifest["stages"][step] = {"completed": False}
                atomic_json(manifest_path, manifest)
                result = run_questions(
                    step, directory / step, fingerprint, questions, runtime, prepared, retriever, client,
                    args.force, short_prompt=selected_prompt, replay=replay, organizer=organizer,
                )
                manifest["stages"][step] = result
                atomic_json(manifest_path, manifest)
        print(f"CANON outputs: {directory}", flush=True)
        return manifest["stages"]
    finally:
        if raw_client is not None:
            raw_client.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=safe_name, required=True)
    add_short_prompt_argument(parser)
    parser.add_argument("--steps", nargs="+", choices=STEPS, default=["prepare", "generate_short"])
    parser.add_argument("--run-id", type=safe_name)
    replay = parser.add_mutually_exclusive_group()
    replay.add_argument("--routing-from", type=Path, help="Reuse per-question routes from the same index and router")
    replay.add_argument("--evidence-from", type=Path, help="Reuse saved chunks and evidence sentences from a CANON run")
    parser.add_argument("--facts-from", type=Path, help="Reuse fact IDs selected on the same --evidence-from run")
    parser.add_argument("--force", action="store_true", help="Repeat selected stages. Include prepare to rebuild the offline index.")
    parser.add_argument("--index", type=parse_bool, metavar="on|off", help="Zero-LLM routing-oriented enriched index")
    parser.add_argument("--routing", choices=("baseline", "a", "b", "hybrid"))
    parser.add_argument("--fact-mode", choices=("off", "chain", "rank"), help="Organize selected facts before answering")
    parser.add_argument("--fact-layout", choices=("front", "tail", "notes"), help="Place selected facts in the answer context")
    parser.add_argument("--fact-input-tokens", type=int)
    parser.add_argument("--fact-output-tokens", type=int)
    for name in ("bridge", "balance"):
        parser.add_argument(f"--{name}", type=parse_bool, metavar="on|off")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--limit", type=int)
    selection.add_argument("--question-indices", type=int, nargs="+")
    return parser


def main() -> None:
    result = run(build_parser().parse_args())
    if any(isinstance(value, dict) and value.get("failed", 0) for value in result.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
