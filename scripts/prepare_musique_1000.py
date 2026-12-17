"""Prepare 1,000 MuSiQue-Ans dev rows from local JSONL only.

Default seed: 42. Sample from all source queries without replacement. Paragraphs
are deduplicated across the sampled rows by exact paragraph text in first-occurrence
order. Rows with supporting-paragraph or decomposition inconsistencies are retained,
reported, and marked in metadata; there is no resampling. Duplicate question texts
in the source are retained and flagged in metadata.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from _prepare_common import (
    DEFAULT_SEED,
    SAMPLE_SIZE,
    PreparationError,
    absolute_path,
    check_output_directory,
    print_summary,
    require_input_file,
    require_text,
    sample_indices,
    validate_questions,
    warn,
    write_outputs,
)


DEFAULT_INPUT = Path(
    "/home/data/panzheng/canon-thrag/datasets/MuSiQue/musique_ans_v1.0_dev.jsonl"
)
DEFAULT_OUTPUT = Path("/home/data/panzheng/canon-thrag/data/musique_1000")


def read_jsonl_records(path: Path) -> list[dict[str, Any]]:
    require_input_file(path)
    records: list[dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8-sig") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    raise PreparationError(f"{path}: blank line at line {line_number}")
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise PreparationError(
                        f"{path}: invalid JSON at line {line_number}: {exc}"
                    ) from exc
                if not isinstance(record, dict):
                    raise PreparationError(f"{path}: line {line_number} must be a JSON object")
                records.append(record)
    except OSError as exc:
        raise PreparationError(f"Cannot read {path}: {exc}") from exc
    if not records:
        raise PreparationError(f"{path} has no records")
    return records


def parse_paragraphs(row: dict[str, Any], source_index: int) -> list[dict[str, Any]]:
    label = f"MuSiQue record {source_index}, id={row['id']!r}"
    raw = row.get("paragraphs")
    if not isinstance(raw, list) or not raw:
        raise PreparationError(f"{label}: paragraphs must be a nonempty list")
    paragraphs: list[dict[str, Any]] = []
    seen_indices: set[int] = set()
    for paragraph_index, item in enumerate(raw):
        if not isinstance(item, dict):
            raise PreparationError(f"{label}: paragraph {paragraph_index} must be an object")
        idx = item.get("idx")
        if isinstance(idx, bool) or not isinstance(idx, int):
            raise PreparationError(f"{label}: paragraph {paragraph_index} idx must be an integer")
        if idx in seen_indices:
            raise PreparationError(f"{label}: duplicate paragraph idx {idx}")
        seen_indices.add(idx)
        title = require_text(item.get("title"), f"{label} paragraph {paragraph_index} title")
        text = require_text(
            item.get("paragraph_text"), f"{label} paragraph {paragraph_index} paragraph_text"
        )
        is_supporting = item.get("is_supporting")
        if not isinstance(is_supporting, bool):
            raise PreparationError(
                f"{label}: paragraph {paragraph_index} is_supporting must be a boolean"
            )
        paragraphs.append({
            "idx": idx,
            "title": title,
            "text": text,
            "is_supporting": is_supporting,
        })
    return paragraphs


def validate_decomposition(
    row: dict[str, Any], source_index: int, paragraphs: list[dict[str, Any]]
) -> tuple[Any, list[dict[str, Any]]]:
    label = f"MuSiQue record {source_index}, id={row['id']!r}"
    decomp = row.get("question_decomposition")
    if not isinstance(decomp, list) or not decomp:
        raise PreparationError(f"{label}: question_decomposition must be a nonempty list")
    paragraph_ids = {paragraph["idx"] for paragraph in paragraphs}
    issues: list[dict[str, Any]] = []
    for step_index, step in enumerate(decomp):
        if not isinstance(step, dict):
            raise PreparationError(f"{label}: question_decomposition[{step_index}] must be an object")
        for key in ("id", "question", "answer", "paragraph_support_idx"):
            if key not in step:
                raise PreparationError(
                    f"{label}: question_decomposition[{step_index}] is missing {key}"
                )
        if isinstance(step["id"], bool) or not isinstance(step["id"], int):
            raise PreparationError(f"{label}: question_decomposition[{step_index}] id invalid")
        require_text(step["question"], f"{label} decomposition step {step_index} question")
        require_text(step["answer"], f"{label} decomposition step {step_index} answer")
        support_idx = step["paragraph_support_idx"]
        if isinstance(support_idx, bool) or not isinstance(support_idx, int):
            raise PreparationError(
                f"{label}: question_decomposition[{step_index}] paragraph_support_idx invalid"
            )
        if support_idx not in paragraph_ids:
            issues.append({
                "kind": "question_decomposition",
                "step_index": step_index,
                "reason": "paragraph_support_idx is absent from paragraphs",
                "paragraph_support_idx": support_idx,
            })
    return decomp, issues


def parse_answer_aliases(row: dict[str, Any], source_index: int) -> list[str]:
    label = f"MuSiQue record {source_index}, id={row['id']!r}"
    aliases = row.get("answer_aliases")
    if not isinstance(aliases, list):
        raise PreparationError(f"{label}: answer_aliases must be a list")
    for alias_index, alias in enumerate(aliases):
        require_text(alias, f"{label} answer_aliases[{alias_index}]")
    return aliases


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=absolute_path, default=DEFAULT_INPUT, help="Source JSONL path")
    parser.add_argument(
        "--output-dir", type=absolute_path, default=DEFAULT_OUTPUT, help="Destination directory"
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Sampling seed (default: 42)")
    parser.add_argument(
        "--force", action="store_true", help="Replace the three output files in an existing directory"
    )
    return parser


def prepare(args: argparse.Namespace) -> None:
    check_output_directory(args.output_dir, args.force)
    rows = read_jsonl_records(args.input)
    print(f"MuSiQue input: {args.input}\nSource rows: {len(rows)}", flush=True)
    summary: dict[str, Any] = validate_questions(rows, "question", require_ids=True)

    query_positions: dict[str, list[int]] = defaultdict(list)
    for source_index, row in enumerate(rows):
        query_positions[row["question"]].append(source_index)
    duplicate_groups = {
        query: positions for query, positions in query_positions.items() if len(positions) > 1
    }
    for query, positions in duplicate_groups.items():
        warn(
            f"MuSiQue duplicate question at source indices {positions}: {query!r}; "
            "selected records are flagged in metadata"
        )

    source_hops: Counter[int] = Counter()
    extracted: list[tuple[
        Any, list[str], bool, list[dict[str, Any]], list[dict[str, Any]]
    ]] = []
    for source_index, row in enumerate(rows):
        paragraphs = parse_paragraphs(row, source_index)
        decomp, decomp_issues = validate_decomposition(row, source_index, paragraphs)
        aliases = parse_answer_aliases(row, source_index)
        answerable = row.get("answerable")
        if not isinstance(answerable, bool):
            raise PreparationError(
                f"MuSiQue record {source_index}, id={row['id']!r}: answerable must be a boolean"
            )
        supporting = [paragraph for paragraph in paragraphs if paragraph["is_supporting"]]
        supporting_issues: list[dict[str, Any]] = []
        if answerable and not supporting:
            supporting_issues.append({
                "kind": "supporting_paragraphs",
                "reason": "answerable row has no is_supporting paragraph",
            })
        decomp_indices = [
            step["paragraph_support_idx"]
            for step in decomp
            if isinstance(step.get("paragraph_support_idx"), int)
            and not isinstance(step.get("paragraph_support_idx"), bool)
        ]
        if supporting and set(decomp_indices) != {paragraph["idx"] for paragraph in supporting}:
            supporting_issues.append({
                "kind": "supporting_paragraphs",
                "reason": "is_supporting paragraph indices differ from question_decomposition",
            })
        issues = decomp_issues + supporting_issues
        source_hops[len(decomp)] += 1
        extracted.append((decomp, aliases, answerable, decomp_issues, supporting_issues))
        if issues:
            warn(
                f"MuSiQue source_index={source_index}, id={row['id']!r}: "
                f"{json.dumps(issues, ensure_ascii=False)}; retained if sampled, without replacement"
            )

    selected_indices = sample_indices(len(rows), args.seed)
    selected_set = set(selected_indices)
    sample_duplicate_groups = {
        query: [position for position in positions if position in selected_set]
        for query, positions in duplicate_groups.items()
        if sum(position in selected_set for position in positions) > 1
    }
    qa: list[dict[str, Any]] = []
    metadata: list[dict[str, Any]] = []
    contexts: list[str] = []
    block_positions: dict[str, int] = {}
    sample_hops: Counter[int] = Counter()
    referenced_paragraphs = 0
    for source_index in selected_indices:
        row = rows[source_index]
        paragraphs = parse_paragraphs(row, source_index)
        decomp, aliases, answerable, decomp_issues, supporting_issues = extracted[source_index]
        candidate_indices: list[int] = []
        index_to_document: dict[int, int] = {}
        for paragraph in paragraphs:
            block = paragraph["title"] + "\n" + paragraph["text"]
            position = block_positions.get(block)
            if position is None:
                position = len(contexts)
                block_positions[block] = position
                contexts.append(block)
            candidate_indices.append(position)
            index_to_document[paragraph["idx"]] = position
        referenced_paragraphs += len(candidate_indices)

        supporting_paragraphs = [
            {
                "idx": paragraph["idx"],
                "title": paragraph["title"],
                "text": paragraph["text"],
                "context_document_index": index_to_document[paragraph["idx"]],
            }
            for paragraph in paragraphs
            if paragraph["is_supporting"]
        ]
        positions = query_positions[row["question"]]
        sample_hops[len(decomp)] += 1
        qa.append({"query": row["question"], "answer": row["answer"]})
        metadata.append({
            "id": row["id"],
            "query": row["question"],
            "answer": row["answer"],
            "answer_aliases": aliases,
            "answerable": answerable,
            "hop_count": len(decomp),
            "question_decomposition": decomp,
            "source_index": source_index,
            "sampling_seed": args.seed,
            "sample_retained": True,
            "supporting_paragraphs": supporting_paragraphs,
            "supporting_paragraphs_complete": bool(supporting_paragraphs) and not supporting_issues,
            "supporting_paragraph_issues": supporting_issues,
            "decomposition_complete": not decomp_issues,
            "decomposition_issues": decomp_issues,
            "preparation_issues": decomp_issues + supporting_issues,
            "context_document_indices": candidate_indices,
            "duplicate_query_in_source": len(positions) > 1,
            "duplicate_query_source_indices": [
                position for position in positions if position != source_index
            ],
            "duplicate_query_in_sample": any(
                position in selected_set for position in positions if position != source_index
            ),
        })

    outputs = write_outputs(args.output_dir, contexts, qa, metadata, force=args.force)
    summary.update({
        "dataset": "musique_ans",
        "input": str(args.input),
        "seed": args.seed,
        "sample_size": SAMPLE_SIZE,
        "sampling": "without replacement; preserve random.sample order; no replacement of error rows",
        "source_hops": dict(sorted(source_hops.items())),
        "source_duplicate_query_groups": len(duplicate_groups),
        "source_records_in_duplicate_query_groups": sum(
            len(positions) for positions in duplicate_groups.values()
        ),
        "source_rows_with_preparation_issues": sum(
            bool(item[3] or item[4]) for item in extracted
        ),
        "sample_hops": dict(sorted(sample_hops.items())),
        "sample_duplicate_query_groups": len(sample_duplicate_groups),
        "sample_records_in_duplicate_query_groups": sum(
            1
            for source_index in selected_indices
            if any(
                position in selected_set
                for position in query_positions[rows[source_index]["question"]]
                if position != source_index
            )
        ),
        "sample_rows_with_preparation_issues": sum(
            bool(row["preparation_issues"]) for row in metadata
        ),
        "sample_supporting_paragraphs_extracted": sum(
            len(row["supporting_paragraphs"]) for row in metadata
        ),
        "sample_answer_aliases_nonempty": sum(bool(row["answer_aliases"]) for row in metadata),
        "context_paragraphs_referenced": referenced_paragraphs,
        "context_paragraphs_written": len(contexts),
        "duplicate_context_paragraphs_removed": referenced_paragraphs - len(contexts),
        "context_document_order": "first appearance in sampled question/paragraph order; unique exact paragraph text",
        "qa_metadata_order_consistent": True,
        "outputs": outputs,
    })
    print_summary(summary)


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    try:
        prepare(args)
    except (PreparationError, OSError) as exc:
        parser.exit(2, f"ERROR: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
