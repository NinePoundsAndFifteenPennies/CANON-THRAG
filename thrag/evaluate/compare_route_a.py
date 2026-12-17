"""Paired short-answer comparison with the saved 4.2 route_a run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean

from canon.core.io import atomic_json, file_digest, read_json
from canon.pipeline import safe_name
from config import get_config
from evaluate.judge_F1 import compute_metrics, normalize

BASELINE = "v4_2_route_a_short"


def scores(run: Path, qa: list[dict], indices: list[int]) -> dict:
    rows = read_json(run / "generate_short" / "answers.json")
    by_index = {row["row_index"]: row for row in rows}
    if len(by_index) != len(rows):
        raise ValueError(f"Duplicate answer in {run.name}")
    result, fact_calls, answer_calls = {}, [], []
    for i in indices:
        row = by_index[i]
        if row["status"] != "ok" or row["query"] != qa[i]["query"].strip():
            raise ValueError(f"Failed or mismatched prediction in {run.name}, row {i}")
        pred, gold = row["result"], qa[i]["answer"]
        em, f1, *_ = compute_metrics(pred, gold)
        refused = normalize(pred) == "insufficient information"
        null = normalize(gold) == "insufficient information"
        result[i] = (em, f1, refused and not null, refused and null, not pred.strip())
        answer_calls.extend(row["meta"]["answer_calls"])
        fact_calls.extend(row["meta"].get("fact_calls", []))
    usage = {
        "fact_calls": len(fact_calls), "answer_calls": len(answer_calls),
        "fact_input_tokens": sum(c["prompt_tokens"] for c in fact_calls),
        "fact_output_tokens": sum(c["completion_tokens"] for c in fact_calls),
    }
    return result, usage


def compare(root: Path, qa_path: Path, run_id: str) -> dict:
    baseline = read_json(root / BASELINE / "manifest.json")
    run = read_json(root / run_id / "manifest.json")
    info = run["identity"]
    if info["evidence_replay"]["fingerprint"] != baseline["fingerprint"]:
        raise ValueError(f"Expected evidence replay from {BASELINE}")
    if (info["qa_sha256"] != file_digest(qa_path)
            or info["short_prompt"]["sha256"] != baseline["identity"]["short_prompt"]["sha256"]):
        raise ValueError("Expected identical questions and answer prompt")
    qa = read_json(qa_path)
    indices = [q["row_index"] for q in info["questions"]]
    (a, usage_a), (b, usage_b) = (scores(root / key, qa, indices) for key in (BASELINE, run_id))

    def metrics(data):
        em, f1, false_refusals, correct_refusals, empty = zip(*data.values())
        return dict(em=mean(em), f1=mean(f1), false_refusals=sum(false_refusals),
                    correct_refusals=sum(correct_refusals), empty=sum(empty))

    return {
        "n": len(indices), BASELINE: {**metrics(a), **usage_a}, run_id: {**metrics(b), **usage_b},
        "em_win_ids": [i for i in indices if b[i][0] > a[i][0]],
        "em_loss_ids": [i for i in indices if b[i][0] < a[i][0]],
        "correct_to_false_refusal_ids": [i for i in indices if a[i][0] and b[i][2]],
        "false_refusal_to_correct_ids": [i for i in indices if a[i][2] and b[i][0]],
        "delta_em_points": 100 * mean(b[i][0] - a[i][0] for i in indices),
        "delta_f1_points": 100 * mean(b[i][1] - a[i][1] for i in indices),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=safe_name, required=True)
    parser.add_argument("--run-id", type=safe_name, required=True)
    args = parser.parse_args()
    runtime = get_config(args.dataset)
    root = runtime.results_dir / "canon" / "runs" / args.dataset
    result = compare(root, runtime.get_questions_file(), args.run_id)
    dest = runtime.evaluated_results_dir / f"{args.dataset}_{args.run_id}_vs_{BASELINE}.json"
    atomic_json(dest, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(dest)


if __name__ == "__main__":
    main()
