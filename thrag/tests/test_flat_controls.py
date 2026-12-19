"""Regression tests for scripts/run_flat_controls.py across all flat control modes."""

from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import run_flat_controls as flat_controls  # noqa: E402
from canon.core.io import atomic_json, read_json, unit_rows  # noqa: E402
import evaluate.judge_F1 as judge_f1  # noqa: E402
from evaluate.retrieval.logs import load_rankings  # noqa: E402


class FakeEncoder:
    def _vec(self, text: str) -> list[float]:
        lowered = text.casefold()
        if "tokarev" in lowered or "1755" in lowered:
            return [1.0, 0.2, 0.0]
        if "moscow" in lowered:
            return [0.8, 0.6, 0.0]
        return [0.0, 1.0, 0.1]

    def encode_passages(self, texts: list[str], show_progress: bool = False) -> np.ndarray:
        del show_progress
        return unit_rows(np.asarray([self._vec(t) for t in texts], dtype=np.float32))

    def encode_queries(self, texts: list[str]) -> np.ndarray:
        return unit_rows(np.asarray([self._vec(t) for t in texts], dtype=np.float32))


class FakeChatCompletions:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="1755"))],
            usage=SimpleNamespace(prompt_tokens=120, completion_tokens=2, total_tokens=122),
        )


class FakeChatClient:
    def __init__(self) -> None:
        self.completions = FakeChatCompletions()
        self.chat = SimpleNamespace(completions=self.completions)
        self.closed = False

    def close(self) -> None:
        self.closed = True


def _setup_fixture_dataset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[str, Path]:
    dataset = "mini_bench"
    monkeypatch.setenv("THRAG_STORAGE_ROOT", str(tmp_path))
    e5_dir = tmp_path / "models" / "e5"
    e5_dir.mkdir(parents=True)
    (e5_dir / "config.json").write_text('{"hidden_size": 3}', encoding="utf-8")
    monkeypatch.setenv("E5_MODEL_PATH", str(e5_dir))
    monkeypatch.setenv("TOP_K1", "3")
    monkeypatch.setenv("TOP_K2", "2")
    monkeypatch.setenv("LLM_API_KEY", "test-key")

    data_dir = tmp_path / "data" / dataset
    data_dir.mkdir(parents=True)
    atomic_json(
        data_dir / "qa.json",
        [
            {"query": "When was the university where Tokarev taught founded?", "answer": "1755"},
            {"query": "Which city hosts Moscow State University?", "answer": "Moscow"},
        ],
    )
    (data_dir / "contexts.txt").write_text("Tokarev taught at MSU.\n\nIt was founded in 1755 in Moscow.\n", encoding="utf-8")

    index_dir = tmp_path / "results" / "index"
    index_dir.mkdir(parents=True)
    kv_store = {
        "chunk-00000": {"content": "Sergei Tokarev was a professor at Moscow State University."},
        "chunk-00001": {"content": "It was founded on January 25, 1755 in Moscow."},
        "chunk-00002": {"content": "Unrelated botany passage about ferns."},
    }
    atomic_json(index_dir / f"{dataset}_kv_store.json", kv_store)
    graph_blocks = [
        {
            "chunk_id": "chunk-00000",
            "content": kv_store["chunk-00000"]["content"],
            "triples": [
                {
                    "triple": ["Sergei Tokarev", "professor_at", "Moscow State University"],
                    "sentence": "Sergei Tokarev was a professor at Moscow State University.",
                    "subject": {"main_topic": "Academia", "subtopic": "Historians"},
                    "object": {"main_topic": "Education", "subtopic": "Universities"},
                }
            ],
        },
        {
            "chunk_id": "chunk-00001",
            "content": kv_store["chunk-00001"]["content"],
            "triples": [
                {
                    "triple": ["Moscow State University", "founded_in", "1755"],
                    "sentence": "It was founded on January 25, 1755 in Moscow.",
                    "subject": {"main_topic": "Education", "subtopic": "Universities"},
                    "object": {"main_topic": "History", "subtopic": "Founding Dates"},
                }
            ],
        },
        {
            "chunk_id": "chunk-00002",
            "content": kv_store["chunk-00002"]["content"],
            "triples": [
                {
                    "triple": ["Phlebodium", "is_a", "Fern"],
                    "sentence": "Unrelated botany passage about ferns.",
                    "subject": {"main_topic": "Biology", "subtopic": "Plants"},
                    "object": {"main_topic": "Biology", "subtopic": "Ferns"},
                }
            ],
        },
    ]
    atomic_json(index_dir / f"{dataset}_graph.json", graph_blocks)
    return dataset, tmp_path


@pytest.mark.parametrize("mode", flat_controls.MODES)
def test_flat_control_modes_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    dataset, storage_root = _setup_fixture_dataset(tmp_path, monkeypatch)
    fake_client = FakeChatClient()

    with (
        patch("model_services.get_cpu_e5_encoder", return_value=FakeEncoder()),
        patch("model_services.create_chat_client", return_value=fake_client),
        patch("generate.graph_rag.GraphRAG._count_tokens", return_value=42),
    ):
        parser = flat_controls.build_parser()
        args = parser.parse_args(
            ["--dataset", dataset, "--mode", mode, "--run-id", f"test_{mode}", "--steps", "prepare", "generate_short"]
        )
        stages = flat_controls.run(args)

    assert stages["generate_short"]["completed"] is True
    assert stages["generate_short"]["failed"] == 0
    assert len(fake_client.completions.calls) == 2

    run_dir = storage_root / "results" / "canon" / "runs" / dataset / f"test_{mode}"
    manifest = read_json(run_dir / "manifest.json")
    assert manifest["identity"]["method"]["control_mode"] == mode

    answers_path = run_dir / "generate_short" / "answers.json"
    retrievals_path = run_dir / "generate_short" / "retrievals.jsonl"
    assert answers_path.is_file()
    assert retrievals_path.is_file()

    # Verify compatibility with judge_F1 and retrieval log loader
    f1_report = judge_f1.main(dataset, str(answers_path))
    assert f1_report["compared"] == 2
    assert f1_report["missing"] == 0

    rankings = load_rankings(
        retrievals_path,
        [
            "When was the university where Tokarev taught founded?",
            "Which city hosts Moscow State University?",
        ],
        {"chunk-00000", "chunk-00001", "chunk-00002"},
    )
    assert set(rankings) == {0, 1}
    assert all(1 <= len(chunks) <= 2 for chunks in rankings.values())

    if mode == "naive_chunks":
        # NaiveRAG chunk control passes only [Chunk k] blocks with no extracted triples
        user_msg = fake_client.completions.calls[0]["messages"][1]["content"]
        assert "[Chunk 1]" in user_msg
        assert "[Evidence 1]" not in user_msg
    else:
        user_msg = fake_client.completions.calls[0]["messages"][1]["content"]
        assert "[Chunk 1]" in user_msg
        assert "[Evidence 1]" in user_msg


def test_naive_chunks_runs_without_graph_json(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dataset, storage_root = _setup_fixture_dataset(tmp_path, monkeypatch)
    # Remove _graph.json to prove naive_chunks only needs _kv_store.json
    (storage_root / "results" / "index" / f"{dataset}_graph.json").unlink()

    with patch("model_services.get_cpu_e5_encoder", return_value=FakeEncoder()):
        parser = flat_controls.build_parser()
        args = parser.parse_args(
            ["--dataset", dataset, "--mode", "naive_chunks", "--run-id", "naive_retrieve_only", "--steps", "prepare", "retrieve"]
        )
        stages = flat_controls.run(args)

    assert stages["retrieve"]["completed"] is True
    retrievals_path = storage_root / "results" / "canon" / "runs" / dataset / "naive_retrieve_only" / "retrieve" / "retrievals.jsonl"
    assert retrievals_path.is_file()
