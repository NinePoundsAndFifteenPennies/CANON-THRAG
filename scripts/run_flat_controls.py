"""Server entrypoint for flat (non-routed / no-graph) retrieval and QA controls.

Modes:
- naive_chunks: Chunk-level Dense NaiveRAG over <dataset>_kv_store.json (no graph extraction, no BM25).
- global_raw: Global extracted-sentence E5 retrieval (no hierarchy/triple anchor prefix, no BM25, no graph routing).
- global_raw_bm25: Global extracted-sentence E5 + raw-sentence BM25 fusion (no hierarchy/triple anchor prefix, no graph routing).
- global_fused: Global anchor-backfilled sentence E5 + BM25 fusion (uses graph anchor text, skips online graph routing & balance).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import sys
from time import perf_counter
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
THRAG_ROOT = REPO_ROOT / "thrag"
if str(THRAG_ROOT) not in sys.path:
    sys.path.insert(0, str(THRAG_ROOT))

from canon.allocation import Allocator  # noqa: E402
from canon.core.artifacts import (  # noqa: E402
    PreparedArtifacts,
    artifact_lock,
    dependency_versions,
    finish_cache,
    model_fingerprint,
    prepare_artifacts,
    source_fingerprint,
    valid_cache,
)
from canon.core.config import CanonConfig  # noqa: E402
from canon.core.contracts import QueryContext, RoutingResult  # noqa: E402
from canon.core.io import atomic_array, atomic_json, digest, file_digest, read_json, unit_rows  # noqa: E402
from canon.core.telemetry import MeteredClient  # noqa: E402
from canon.hierarchy.encoding import LexicalIndex  # noqa: E402

MODES = ("naive_chunks", "global_raw", "global_raw_bm25", "global_fused")
NAIVE_CHUNK_SCHEMA = 1
NAIVE_CHUNK_FILES = ("chunk_ids.json", "chunk_vectors.npy")


@dataclass
class ChunkOnlyStore:
    chunk_map: dict[str, str]
    dimension: int


@dataclass
class ChunkOnlyArtifacts:
    store: ChunkOnlyStore
    artifact_dir: Path
    chunk_ids: list[str]
    chunk_vectors: np.ndarray
    identity: dict[str, Any]


def prepare_naive_chunks(runtime: Any, encoder: Any, *, force: bool = False) -> ChunkOnlyArtifacts:
    kv_path = runtime.get_kv_store_file()
    if not kv_path.is_file():
        raise FileNotFoundError(
            f"KV store not found: {kv_path}. Run TH-RAG chunking/graph_build on the server first so chunk IDs align."
        )
    raw_kv = read_json(kv_path)
    if not isinstance(raw_kv, dict) or not raw_kv:
        raise ValueError(f"Expected a non-empty chunk dictionary in {kv_path}")
    chunk_ids: list[str] = []
    chunk_map: dict[str, str] = {}
    for chunk_id, block in raw_kv.items():
        if not isinstance(chunk_id, str) or not chunk_id or not isinstance(block, dict) or not isinstance(block.get("content"), str):
            raise ValueError(f"Invalid chunk entry {chunk_id!r} in {kv_path}")
        chunk_ids.append(chunk_id)
        chunk_map[chunk_id] = block["content"]

    e5_dir = Path(runtime.e5_model_path).expanduser().resolve()
    embedding = {
        "path": str(e5_dir),
        "fingerprint": model_fingerprint(e5_dir),
        "batch_size": runtime.e5_batch_size,
        "max_length": runtime.e5_max_length,
        "libraries": dependency_versions(("numpy", "sentence-transformers", "torch", "transformers", "tokenizers")),
    }
    inputs = {
        "schema": NAIVE_CHUNK_SCHEMA,
        "kv_sha256": file_digest(kv_path),
        "embedding": embedding,
        "source": source_fingerprint(
            [THRAG_ROOT / "model_services.py", THRAG_ROOT / "canon/core/io.py"],
            THRAG_ROOT,
        ),
    }
    cache_root = runtime.results_dir / "canon" / "artifacts" / runtime.dataset_name
    artifact_dir = cache_root / f"naive-chunks-{digest(inputs)[:24]}"

    if force or not valid_cache(artifact_dir, inputs, NAIVE_CHUNK_FILES):
        with artifact_lock(artifact_dir):
            started = perf_counter()
            texts = [chunk_map[cid] for cid in chunk_ids]
            vectors = unit_rows(np.asarray(encoder.encode_passages(texts, show_progress=True), dtype=np.float32))
            if vectors.ndim != 2 or vectors.shape[0] != len(chunk_ids):
                raise ValueError(f"Unexpected chunk embedding shape: {vectors.shape}")
            atomic_json(artifact_dir / "chunk_ids.json", chunk_ids)
            atomic_array(artifact_dir / "chunk_vectors.npy", vectors)
            finish_cache(artifact_dir, inputs, NAIVE_CHUNK_FILES, perf_counter() - started)

    loaded_ids = read_json(artifact_dir / "chunk_ids.json")
    vectors = np.load(artifact_dir / "chunk_vectors.npy", allow_pickle=False, mmap_mode="r")
    if loaded_ids != chunk_ids or vectors.ndim != 2 or vectors.shape[0] != len(chunk_ids):
        raise ValueError(f"Cached chunk vectors are misaligned with {kv_path}; rerun with --force")
    identity = {
        "naive_chunks": inputs,
        "artifact_path": str(artifact_dir),
        "artifact_content": read_json(artifact_dir / "manifest.json")["files"],
    }
    return ChunkOnlyArtifacts(
        store=ChunkOnlyStore(chunk_map=chunk_map, dimension=int(vectors.shape[1])),
        artifact_dir=artifact_dir,
        chunk_ids=chunk_ids,
        chunk_vectors=vectors,
        identity=identity,
    )


class NaiveChunkRetriever:
    """Standard chunk-level Dense NaiveRAG (top-K2 chunks by E5 cosine, no graph triples)."""

    def __init__(self, artifacts: ChunkOnlyArtifacts, encoder: Any, runtime: Any) -> None:
        self.artifacts = artifacts
        self.encoder = encoder
        self.runtime = runtime

    def retrieve(self, query: str, top_k1: int | None = None, top_k2: int | None = None) -> dict[str, Any]:
        del top_k1
        k2 = self.runtime.top_k2 if top_k2 is None else top_k2
        if not query.strip() or k2 < 1:
            raise ValueError("A nonempty query and K2 >= 1 are required")
        started = perf_counter()
        vector = unit_rows(self.encoder.encode_queries([query]))[0]
        if vector.shape != (self.artifacts.store.dimension,):
            raise ValueError("Query embedding dimension differs from cached chunk embeddings")
        scores = np.asarray(self.artifacts.chunk_vectors @ vector, dtype=np.float32)
        scored_at = perf_counter()

        limit = min(k2, len(self.artifacts.chunk_ids))
        if len(scores) <= limit:
            candidate_indices = list(range(len(scores)))
        else:
            threshold = float(np.partition(scores, -limit)[-limit])
            candidate_indices = np.flatnonzero(scores >= threshold).tolist()
        ranked = sorted(candidate_indices, key=lambda idx: (-float(scores[idx]), self.artifacts.chunk_ids[idx]))[:limit]
        chosen_chunks = [self.artifacts.chunk_ids[idx] for idx in ranked]
        finished = perf_counter()

        return {
            "chunks": chosen_chunks,
            "edges": [],
            "topics": [],
            "subtopics": {},
            "paths": [],
            "diagnostics": {
                "index_enriched": False,
                "routing": {"mode": "naive_chunks"},
                "allocation": {
                    "bridge": False,
                    "balance": False,
                    "candidate_chunks": len(self.artifacts.chunk_ids),
                    "unique_chunks": len(chosen_chunks),
                },
                "fallback": None,
                "routing_calls": 0,
                "calls": [],
                "seconds": {
                    "embedding_and_scoring": scored_at - started,
                    "routing": 0.0,
                    "allocation": finished - scored_at,
                    "retrieval": finished - started,
                },
            },
        }


class GlobalSentenceRetriever:
    """Global flat sentence ranking over extracted sentences without graph routing or balance."""

    def __init__(
        self,
        prepared: PreparedArtifacts,
        encoder: Any,
        method: CanonConfig,
        runtime: Any,
        *,
        mode: str,
        raw_lexical: LexicalIndex | None = None,
    ) -> None:
        if method.bridge or method.balance:
            raise ValueError("Global flat sentence controls must keep bridge=False and balance=False")
        self.prepared = prepared
        self.encoder = encoder
        self.runtime = runtime
        self.mode = mode
        self.raw_lexical = raw_lexical
        self.allocator = Allocator(prepared.store, prepared.hierarchy, method)

    def _score_sentences(self, dense_scores: np.ndarray, query: str) -> np.ndarray:
        if self.mode == "global_raw":
            return dense_scores
        if self.mode == "global_raw_bm25":
            if self.raw_lexical is None:
                raise ValueError("global_raw_bm25 requires a raw-sentence lexical index")
            return self.raw_lexical.fuse_scores(dense_scores, query)
        if self.mode == "global_fused":
            return self.prepared.hierarchy.score_sentences(dense_scores, query)
        raise ValueError(f"Unsupported sentence mode: {self.mode}")

    def retrieve(self, query: str, top_k1: int | None = None, top_k2: int | None = None) -> dict[str, Any]:
        k1 = self.runtime.top_k1 if top_k1 is None else top_k1
        k2 = self.runtime.top_k2 if top_k2 is None else top_k2
        if not query.strip() or not 1 <= k2 <= k1:
            raise ValueError("A nonempty query and 1 <= K2 <= K1 are required")
        started = perf_counter()
        vector = unit_rows(self.encoder.encode_queries([query]))[0]
        if vector.shape != (self.prepared.store.dimension,):
            raise ValueError("Query embedding dimension differs from the prepared evidence")
        dense = np.asarray(self.prepared.sentence_vectors @ vector, dtype=np.float32)
        scores = self._score_sentences(dense, query)
        context = QueryContext(query, vector, scores)
        scored_at = perf_counter()

        if len(scores) <= k1:
            indices = list(range(len(scores)))
        else:
            threshold = float(np.partition(scores, -k1)[-k1])
            indices = np.flatnonzero(scores >= threshold).tolist()
        selection = self.allocator.select(context, RoutingResult([]), indices, k1, k2)
        finished = perf_counter()

        return {
            "chunks": selection.chunks,
            "edges": [
                self.prepared.store.edge_result(idx, selection.scores[idx], rank)
                for rank, idx in enumerate(selection.indices, start=1)
            ],
            "topics": [],
            "subtopics": {},
            "paths": [],
            "diagnostics": {
                "index_enriched": self.mode == "global_fused",
                "routing": {"mode": self.mode},
                "allocation": {
                    **selection.diagnostics,
                    "total_corpus_sentences": len(scores),
                },
                "fallback": None,
                "routing_calls": 0,
                "calls": [],
                "seconds": {
                    "embedding_and_scoring": scored_at - started,
                    "routing": 0.0,
                    "allocation": finished - scored_at,
                    "retrieval": finished - started,
                },
            },
        }


def verify_reference_run(
    reference_dir: Path,
    *,
    mode: str,
    qa_hash: str,
    questions: list[dict[str, Any]],
    runtime_info: dict[str, Any],
    selected_prompt: Any | None,
    artifacts_identity: dict[str, Any],
) -> str:
    manifest_path = reference_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Reference run manifest not found: {manifest_path}")
    reference = read_json(manifest_path)
    ref_id = reference["identity"]
    if qa_hash != ref_id["qa_sha256"] or questions != ref_id["questions"]:
        raise ValueError(f"Questions differ from reference run {reference_dir}")
    for field in ("top_k1", "top_k2", "chat_model", "llm_thinking", "answer_max_tokens"):
        if runtime_info[field] != ref_id["runtime"][field]:
            raise ValueError(f"Runtime {field!r} differs from reference run {reference_dir}")
    if selected_prompt is not None and "short_prompt" in ref_id:
        if selected_prompt.sha256 != ref_id["short_prompt"]["sha256"]:
            raise ValueError(f"Short-answer prompt differs from reference run {reference_dir}")
    ref_evidence = ref_id.get("artifacts", {}).get("evidence", {})
    if mode == "naive_chunks":
        kv_sha = artifacts_identity["naive_chunks"]["kv_sha256"]
        if ref_evidence and kv_sha != ref_evidence.get("kv_sha256"):
            raise ValueError(f"KV store SHA256 differs from reference run {reference_dir}")
    else:
        if ref_evidence and artifacts_identity["evidence"] != ref_evidence:
            raise ValueError(f"Evidence artifacts differ from reference run {reference_dir}")
    return str(reference["fingerprint"])


def _safe_name(value: str) -> str:
    import re

    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", value):
        raise argparse.ArgumentTypeError("Use a dataset/run name containing letters, digits, '.', '_' or '-'; no directory paths")
    return value


STEPS = ("prepare", "retrieve", "generate_short", "generate_long")


def build_parser() -> argparse.ArgumentParser:
    from generate.short_prompt import add_short_prompt_argument

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=_safe_name, required=True)
    parser.add_argument("--mode", choices=MODES, required=True, help="Flat retrieval control mode")
    add_short_prompt_argument(parser)
    parser.add_argument(
        "--steps",
        nargs="+",
        choices=STEPS,
        default=["prepare", "generate_short"],
    )
    parser.add_argument("--run-id", type=_safe_name)
    parser.add_argument(
        "--reference-run",
        type=Path,
        help="Optional existing CANON run directory (e.g. v4_2_route_a_short) to verify identical QA/KV/model/prompt settings",
    )
    parser.add_argument("--force", action="store_true", help="Repeat selected stages; rebuild cache when prepare is included")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--limit", type=int)
    selection.add_argument("--question-indices", type=int, nargs="+")
    return parser


def run(args: argparse.Namespace) -> dict[str, Any]:
    from canon import pipeline as canon_pipeline
    from config import get_config
    from generate.short_prompt import load_short_prompt
    from model_services import create_chat_client, get_cpu_e5_encoder

    runtime = get_config(args.dataset)
    cli_short_prompt = getattr(args, "short_prompt", None)
    if cli_short_prompt is not None and "generate_short" not in args.steps:
        raise ValueError("--short-prompt requires the generate_short stage.")
    selected_prompt = load_short_prompt(cli_short_prompt) if "generate_short" in args.steps else None
    if selected_prompt is not None:
        print(f"Short-answer prompt: {selected_prompt.source}", flush=True)

    steps = [step for step in canon_pipeline.STEPS if step in args.steps and step != "prepare"]
    force_prepare = bool(args.force and "prepare" in args.steps)
    encoder = get_cpu_e5_encoder(runtime.e5_model_path, runtime.e5_batch_size, runtime.e5_max_length)

    print(f"Flat control mode={args.mode} dataset={args.dataset}", flush=True)
    if args.mode == "naive_chunks":
        prepared: Any = prepare_naive_chunks(runtime, encoder, force=force_prepare)
        print(f"Naive chunk artifacts: {prepared.artifact_dir} ({len(prepared.chunk_ids)} chunks)", flush=True)
        retriever: Any = NaiveChunkRetriever(prepared, encoder, runtime)
        method_dict: dict[str, Any] = {
            "control_mode": "naive_chunks",
            "index": False,
            "lexical_bm25": False,
            "routing": "naive_chunks",
            "bridge": False,
            "balance": False,
        }
    else:
        use_enriched = args.mode == "global_fused"
        method = CanonConfig(index=use_enriched, routing="a", bridge=False, balance=False)
        prepared = prepare_artifacts(runtime, method, encoder, force=force_prepare)
        print(f"Evidence artifacts: {prepared.evidence_dir}\nHierarchy artifacts: {prepared.hierarchy_dir}", flush=True)
        raw_lexical = (
            LexicalIndex.build([record.sentence for record in prepared.store.records])
            if args.mode == "global_raw_bm25"
            else None
        )
        retriever = GlobalSentenceRetriever(
            prepared,
            encoder,
            method,
            runtime,
            mode=args.mode,
            raw_lexical=raw_lexical,
        )
        method_dict = {
            "control_mode": args.mode,
            "index": use_enriched,
            "lexical_bm25": args.mode in {"global_raw_bm25", "global_fused"},
            "routing": args.mode,
            "bridge": False,
            "balance": False,
        }

    if not steps:
        return {"prepared": True}

    questions, qa_hash = canon_pipeline.load_questions(runtime, args.question_indices, args.limit)
    runtime_info = canon_pipeline.runtime_identity(runtime)
    reference_fingerprint = None
    if args.reference_run is not None:
        reference_fingerprint = verify_reference_run(
            args.reference_run.expanduser().resolve(),
            mode=args.mode,
            qa_hash=qa_hash,
            questions=questions,
            runtime_info=runtime_info,
            selected_prompt=selected_prompt,
            artifacts_identity=prepared.identity,
        )
        print(f"Verified alignment against reference run: {args.reference_run}", flush=True)

    script_path = Path(__file__).resolve()
    thrag_sources = [
        THRAG_ROOT / "prompt/answer.py",
        THRAG_ROOT / "generate/graph_rag.py",
        THRAG_ROOT / "generate/graph_based_rag_short.py",
        THRAG_ROOT / "generate/graph_based_rag_long.py",
        THRAG_ROOT / "generate/short_prompt.py",
        THRAG_ROOT / "canon/allocation/__init__.py",
        THRAG_ROOT / "canon/core/evidence.py",
        THRAG_ROOT / "canon/hierarchy/encoding.py",
        THRAG_ROOT / "config.py",
        THRAG_ROOT / "model_services.py",
    ]
    identity: dict[str, Any] = {
        "schema": 2,
        "method": method_dict,
        "runtime": runtime_info,
        "artifacts": prepared.identity,
        "qa_sha256": qa_hash,
        "questions": questions,
        "source_sha256": digest({
            "thrag": source_fingerprint(thrag_sources, THRAG_ROOT),
            "control_script": file_digest(script_path),
        }),
        "reference_fingerprint": reference_fingerprint,
    }
    if selected_prompt is not None:
        identity["short_prompt"] = selected_prompt.snapshot()

    fingerprint = digest(identity)
    run_id = args.run_id or f"{args.mode}-{fingerprint[:20]}"
    directory = runtime.results_dir / "canon" / "runs" / runtime.dataset_name / run_id
    directory.mkdir(parents=True, exist_ok=True)
    manifest_path = directory / "manifest.json"
    if manifest_path.exists():
        manifest = read_json(manifest_path)
        if manifest.get("fingerprint") != fingerprint:
            raise ValueError("Run ID already belongs to another configuration/input; select a different --run-id")
    else:
        manifest = {
            "fingerprint": fingerprint,
            "identity": identity,
            "git": canon_pipeline.git_identity(REPO_ROOT),
            "stages": {},
        }

    raw_client = None
    try:
        if any(step.startswith("generate_") for step in steps):
            raw_client = create_chat_client(runtime)
        client = MeteredClient(raw_client) if raw_client is not None else None
        with artifact_lock(directory):
            atomic_json(manifest_path, manifest)
            for step in steps:
                manifest["stages"][step] = {"completed": False}
                atomic_json(manifest_path, manifest)
                result = canon_pipeline.run_questions(
                    step,
                    directory / step,
                    fingerprint,
                    questions,
                    runtime,
                    prepared,
                    retriever,
                    client,
                    args.force,
                    short_prompt=selected_prompt,
                )
                manifest["stages"][step] = result
                atomic_json(manifest_path, manifest)
        print(f"Flat control outputs: {directory}", flush=True)
        return manifest["stages"]
    finally:
        if raw_client is not None:
            raw_client.close()


def main() -> None:
    result = run(build_parser().parse_args())
    if any(isinstance(value, dict) and value.get("failed", 0) for value in result.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
