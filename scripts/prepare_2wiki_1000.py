"""Prepare 1,000 2WikiMultiHopQA dev rows without calling models or downloading data.

Default seed: 42. All source rows are checked, then sampled without replacement.
The source Parquet stores context, supporting_facts and evidences as JSON strings.
Candidate paragraphs are deduplicated across the sampled rows by exact paragraph
text in first-occurrence order. Supporting-fact errors do not trigger dropping
or replacement sampling: the row is retained if sampled, with all extractable
facts and explicit metadata issues. Malformed QA/context structures and duplicate
IDs stop before output is written.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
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
    "/home/data/panzheng/canon-thrag/datasets/2WikiMultiHopQA/dev.parquet"
)
DEFAULT_OUTPUT = Path("/home/data/panzheng/canon-thrag/data/2wiki_1000")
INPUT_COLUMNS = (
    "_id", "type", "question", "context", "supporting_facts", "evidences", "answer"
)


def read_2wiki(path: Path) -> list[dict[str, Any]]:
    require_input_file(path)
    try:
        import pyarrow.parquet as parquet
    except ImportError as exc:
        raise PreparationError(
            "2WikiMultiHopQA Parquet reading requires pyarrow in the server environment; "
            "this script does not install dependencies"
        ) from exc
    try:
        return parquet.read_table(path, columns=list(INPUT_COLUMNS)).to_pylist()
    except Exception as exc:
        raise PreparationError(f"Cannot read 2WikiMultiHopQA Parquet {path}: {exc}") from exc


def parse_json_field(value: Any, label: str) -> Any:
    if isinstance(value, str):
        try:
            return json.loads(value)
        except json.JSONDecodeError as exc:
            raise PreparationError(f"{label}: invalid JSON: {exc}") from exc
    return value


def parse_context(row: dict[str, Any], source_index: int) -> list[tuple[str, list[str]]]:
    label = f"2WikiMultiHopQA record {source_index}, _id={row['_id']!r}"
    raw = parse_json_field(row.get("context"), f"{label} context")
    if not isinstance(raw, list) or not raw:
        raise PreparationError(f"{label}: context must be a nonempty list")
    paragraphs: list[tuple[str, list[str]]] = []
    for paragraph_index, item in enumerate(raw):
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise PreparationError(
                f"{label}: context paragraph {paragraph_index} must be [title, sentences]"
            )
        title, sentences = item
        if not isinstance(title, str) or not title.strip():
            raise PreparationError(
                f"{label}: context paragraph {paragraph_index} title must be a nonempty string"
            )
        if not isinstance(sentences, list) or not all(isinstance(sentence, str) for sentence in sentences):
            raise PreparationError(
                f"{label}: context paragraph {paragraph_index} sentences must be a list of strings"
            )
        paragraphs.append((title, sentences))
    return paragraphs


def extract_supporting_facts(
    row: dict[str, Any], source_index: int, paragraphs: list[tuple[str, list[str]]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], Any]:
    label = f"2WikiMultiHopQA record {source_index}, _id={row['_id']!r}"
    raw_facts = parse_json_field(row.get("supporting_facts"), f"{label} supporting_facts")
    facts: list[dict[str, Any]] = []
    issues: list[dict[str, Any]] = []
    if not isinstance(raw_facts, list):
        return facts, [{"reason": "supporting_facts is not a list"}], raw_facts
    if not raw_facts:
        issues.append({"reason": "supporting_facts is empty"})

    title_positions: dict[str, list[int]] = {}
    for paragraph_index, (title, _sentences) in enumerate(paragraphs):
        title_positions.setdefault(title, []).append(paragraph_index)

    for fact_index, fact in enumerate(raw_facts):
        title = sent_id = text = None
        paragraph_index = None
        reason = None
        if not isinstance(fact, (list, tuple)) or len(fact) != 2:
            reason = "supporting fact must be [title, sent_id]"
        else:
            title, sent_id = fact
            if not isinstance(title, str) or not title.strip():
                reason = "supporting title is missing or invalid"
            elif title not in title_positions:
                reason = "supporting title is absent from context"
            elif len(title_positions[title]) != 1:
                reason = "supporting title matches multiple context paragraphs"
            elif isinstance(sent_id, bool) or not isinstance(sent_id, int):
                reason = "sent_id is missing or is not an integer"
            else:
                paragraph_index = title_positions[title][0]
                sentences = paragraphs[paragraph_index][1]
                if sent_id < 0 or sent_id >= len(sentences):
                    reason = "sent_id is outside the paragraph's zero-based sentence range"
                else:
                    text = sentences[sent_id]
        if reason is None:
            facts.append({
                "title": title,
                "sent_id": sent_id,
                "text": text,
                "paragraph_index": paragraph_index,
            })
        else:
            issues.append({
                "fact_index": fact_index,
                "title": title,
                "sent_id": sent_id,
                "reason": reason,
            })
    return facts, issues, raw_facts


def parse_evidences(row: dict[str, Any], source_index: int) -> tuple[Any, list[dict[str, Any]]]:
    label = f"2WikiMultiHopQA record {source_index}, _id={row['_id']!r}"
    raw = parse_json_field(row.get("evidences"), f"{label} evidences")
    issues: list[dict[str, Any]] = []
    if not isinstance(raw, list):
        return raw, [{"reason": "evidences is not a list"}]
    for evidence_index, item in enumerate(raw):
        if (
            not isinstance(item, (list, tuple))
            or len(item) != 3
            or not all(isinstance(part, str) for part in item)
        ):
            issues.append({
                "evidence_index": evidence_index,
                "reason": "evidence must be [subject, relation, object] strings",
            })
    return raw, issues


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=absolute_path, default=DEFAULT_INPUT, help="Source Parquet path")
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
    rows = read_2wiki(args.input)
    print(f"2WikiMultiHopQA input: {args.input}\nSource rows: {len(rows)}", flush=True)
    summary: dict[str, Any] = validate_questions(
        rows, "question", require_ids=True, id_field="_id"
    )

    source_types: Counter[str] = Counter()
    extracted: list[tuple[list[dict[str, Any]], list[dict[str, Any]], Any, Any, list[dict[str, Any]]]] = []
    for source_index, row in enumerate(rows):
        row_type = require_text(row.get("type"), f"2WikiMultiHopQA record {source_index} type")
        source_types[row_type] += 1
        paragraphs = parse_context(row, source_index)
        facts, fact_issues, raw_facts = extract_supporting_facts(row, source_index, paragraphs)
        evidences, evidence_issues = parse_evidences(row, source_index)
        extracted.append((facts, fact_issues, raw_facts, evidences, evidence_issues))
        issues = fact_issues + evidence_issues
        if issues:
            warn(
                f"2WikiMultiHopQA source_index={source_index}, _id={row['_id']!r}: "
                f"{json.dumps(issues, ensure_ascii=False)}; retained if sampled, without replacement"
            )

    selected_indices = sample_indices(len(rows), args.seed)
    qa: list[dict[str, Any]] = []
    metadata: list[dict[str, Any]] = []
    contexts: list[str] = []
    block_positions: dict[str, int] = {}
    sample_types: Counter[str] = Counter()
    referenced_paragraphs = 0
    for source_index in selected_indices:
        row = rows[source_index]
        paragraphs = parse_context(row, source_index)
        facts, fact_issues, raw_facts, evidences, evidence_issues = extracted[source_index]
        candidate_indices: list[int] = []
        for title, sentences in paragraphs:
            block = "\n".join([title, *sentences])
            position = block_positions.get(block)
            if position is None:
                position = len(contexts)
                block_positions[block] = position
                contexts.append(block)
            candidate_indices.append(position)
        referenced_paragraphs += len(candidate_indices)

        supporting_facts = []
        for fact in facts:
            supporting_facts.append({
                "title": fact["title"],
                "sent_id": fact["sent_id"],
                "text": fact["text"],
                "context_document_index": candidate_indices[fact["paragraph_index"]],
            })
        sample_types[row["type"]] += 1
        qa.append({"query": row["question"], "answer": row["answer"]})
        metadata.append({
            "id": row["_id"],
            "query": row["question"],
            "answer": row["answer"],
            "type": row["type"],
            "source_index": source_index,
            "sampling_seed": args.seed,
            "sample_retained": True,
            "supporting_facts": supporting_facts,
            "supporting_facts_raw": raw_facts,
            "supporting_facts_complete": not fact_issues,
            "supporting_fact_issues": fact_issues,
            "evidences": evidences,
            "evidences_complete": not evidence_issues,
            "preparation_issues": evidence_issues,
            "context_document_indices": candidate_indices,
        })

    outputs = write_outputs(args.output_dir, contexts, qa, metadata, force=args.force)
    summary.update({
        "dataset": "2wiki_multihopqa",
        "input": str(args.input),
        "seed": args.seed,
        "sample_size": SAMPLE_SIZE,
        "sampling": "without replacement; preserve random.sample order; no replacement of error rows",
        "source_type_counts": dict(sorted(source_types.items())),
        "source_rows_with_supporting_fact_issues": sum(bool(item[1]) for item in extracted),
        "source_supporting_fact_issues": sum(len(item[1]) for item in extracted),
        "source_rows_with_evidence_issues": sum(bool(item[4]) for item in extracted),
        "sample_type_counts": dict(sorted(sample_types.items())),
        "sample_rows_with_supporting_fact_issues": sum(
            bool(row["supporting_fact_issues"]) for row in metadata
        ),
        "sample_supporting_facts_extracted": sum(len(row["supporting_facts"]) for row in metadata),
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
