"""Replay an existing answer run's exact K1/K2 evidence, without its answers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from canon.core.io import file_digest, read_json


class EvidenceReplay:
    def __init__(self, source: Path, stage: str, qa_hash: str, method, runtime) -> None:
        root = source.expanduser().resolve()
        manifest = read_json(root / "manifest.json")
        identity = manifest["identity"]
        if identity["qa_sha256"] != qa_hash or identity["runtime"]["dataset_name"] != runtime.dataset_name:
            raise ValueError("Evidence replay requires the same dataset and question set")
        for key in ("index", "routing", "bridge", "balance"):
            if identity["method"][key] != getattr(method, key):
                raise ValueError(f"Evidence replay requires the source run's {key} setting")
        budgets = ("top_k1", "top_k2") if stage == "generate_short" else ("top_k1_long", "top_k2_long")
        for key in budgets:
            if identity["runtime"][key] != getattr(runtime, key):
                raise ValueError(f"Evidence replay requires the source run's {key}")
        kv = runtime.get_kv_store_file()
        self.artifacts = identity["artifacts"]
        if file_digest(kv) != self.artifacts["evidence"]["kv_sha256"]:
            raise ValueError("Evidence replay requires the original KV store")
        self.chunk_map = {key: item["content"] for key, item in read_json(kv).items()}
        path = root / stage / "retrievals.jsonl"
        self.metadata = {
            "source_run": str(root), "stage": stage, "fingerprint": manifest["fingerprint"],
            "retrievals_sha256": file_digest(path),
        }
        self.rows = {}
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                if row["qid"] in self.rows:
                    raise ValueError("Repeated question ID in evidence replay")
                self.rows[row["qid"]] = row

    def load_facts(self, source: Path, mode: str, questions: list[dict[str, Any]]) -> None:
        """Fact IDs are positions in one question's ordered edges and occurrences."""
        root = source.expanduser().resolve()
        manifest = read_json(root / "manifest.json")
        identity = manifest["identity"]
        if mode == "off" or identity["method"]["fact_mode"] != mode:
            raise ValueError("--facts-from requires the original chain or rank mode")
        origin = identity.get("evidence_replay") or {}
        if any(origin.get(k) != self.metadata[k] for k in ("stage", "fingerprint", "retrievals_sha256")):
            raise ValueError("Saved facts were selected on different evidence")
        path = root / self.metadata["stage"] / "retrievals.jsonl"
        self.metadata["facts_from"] = {
            "source_run": str(root), "fingerprint": manifest["fingerprint"], "retrievals_sha256": file_digest(path),
        }
        wanted = {q["qid"] for q in questions}
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                qid = row["qid"]
                if qid not in wanted:
                    continue
                original = self.rows[qid]
                if row["status"] != "ok" or "saved_fact_groups" in original:
                    raise ValueError(f"Failed or duplicate fact selection for {qid}")
                if any(row[k] != original[k] for k in ("row_index", "query")) or any(
                    row["retrieval"][k] != original["retrieval"][k] for k in ("chunks", "edges")
                ):
                    raise ValueError(f"Evidence order or contents differ for {qid}")
                selection = row["retrieval"]["diagnostics"]["fact_selection"]
                if selection["mode"] != mode:
                    raise ValueError(f"Fact selection mode differs for {qid}")
                original["saved_fact_groups"] = selection["groups"]
        for qid in wanted:
            if "saved_fact_groups" not in self.rows[qid]:
                raise ValueError(f"Missing saved facts for {qid}")

    def for_question(self, question: dict[str, Any]) -> FrozenRetrieval:
        row = self.rows[question["qid"]]
        if row["status"] != "ok" or row["row_index"] != question["row_index"] or row["query"] != question["query"]:
            raise ValueError("Expected matching successful evidence for this question")
        return FrozenRetrieval(row)


class FrozenRetrieval:
    def __init__(self, row: dict[str, Any]) -> None:
        self.row = row

    def retrieve(self, query: str, top_k1: int, top_k2: int) -> dict[str, Any]:
        if query != self.row["query"]:
            raise ValueError("Replayed evidence belongs to another query")
        original = self.row["retrieval"]
        previous = original["diagnostics"]
        # Keep the original evidence and allocation, never charge the original calls a second time.
        diagnostics = {
            "index_enriched": previous["index_enriched"],
            "routing": {"mode": previous["routing"]["mode"], "replayed": True},
            "materialization": previous["materialization"], "allocation": previous["allocation"],
            "fallback": previous["fallback"], "entity_filter_size": previous["entity_filter_size"],
            "evidence_replayed": True, "calls": [], "routing_calls": 0,
            "seconds": {"retrieval": 0.0},
        }
        if "saved_fact_groups" in self.row:
            diagnostics["saved_fact_groups"] = self.row["saved_fact_groups"]
        return {**original, "diagnostics": diagnostics}
