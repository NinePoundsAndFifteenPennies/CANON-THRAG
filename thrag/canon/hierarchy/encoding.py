"""Zero-LLM anchor-backfilled sentence encoding and lightweight lexical scoring."""

from __future__ import annotations

from collections import Counter, defaultdict
import math
from pathlib import Path
import re
from typing import Any

import numpy as np

from canon.core.evidence import EvidenceStore
from canon.core.io import atomic_array, atomic_json, read_json, unit_rows

PRONOUN_RE = re.compile(
    r"\b(he|him|his|she|her|hers|it|its|they|them|their|theirs|this|that|these|those)\b",
    re.IGNORECASE,
)
TOKEN_RE = re.compile(r"[a-z0-9]+")
STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "been", "by", "for", "from", "had", "has",
    "have", "he", "her", "his", "in", "into", "is", "it", "its", "of", "on", "or", "she",
    "that", "the", "their", "them", "they", "this", "to", "was", "were", "which", "who",
    "will", "with", "what", "when", "where", "how", "why", "did", "does", "do",
})
LEXICAL_FILES = ("lexical_meta.json", "lexical_indptr.npy", "lexical_indices.npy", "lexical_data.npy")
LEXICAL_WEIGHT = 0.12
BM25_K1 = 1.2
BM25_B = 0.75


def _contains_phrase(sentence: str, phrase: str) -> bool:
    cleaned = phrase.strip()
    if not cleaned:
        return True
    pattern = r"(?<!\w)" + re.escape(cleaned) + r"(?!\w)"
    return re.search(pattern, sentence, re.IGNORECASE) is not None


def _tokenize(text: str) -> list[str]:
    return [tok for tok in TOKEN_RE.findall(text.casefold()) if tok not in STOPWORDS and len(tok) >= 2]


def anchor_texts_for_store(store: EvidenceStore) -> tuple[list[str], list[int]]:
    """Prepend extraction-resolved hierarchy and triple anchors when raw sentence lacks them."""
    texts: list[str] = []
    changed: list[int] = []
    for index, record in enumerate(store.records):
        sentence = record.sentence
        has_pronoun = PRONOUN_RE.search(sentence) is not None
        missing_triples: list[tuple[str, str, str]] = []
        all_triples: list[tuple[str, str, str]] = []
        paths: list[str] = []
        seen_triples: set[tuple[str, str, str]] = set()
        seen_paths: set[str] = set()
        for occ in sorted(
            record.occurrences,
            key=lambda item: (item.subject_topic, item.subject_subtopic, item.source, item.label, item.target),
        ):
            for topic, subtopic in (
                (occ.subject_topic, occ.subject_subtopic),
                (occ.object_topic, occ.object_subtopic),
            ):
                path_label = f"{topic} / {subtopic}"
                if path_label not in seen_paths:
                    seen_paths.add(path_label)
                    paths.append(path_label)
            triple = (occ.source, occ.label, occ.target)
            if triple not in seen_triples:
                seen_triples.add(triple)
                all_triples.append(triple)
                if not (_contains_phrase(sentence, occ.source) and _contains_phrase(sentence, occ.target)):
                    missing_triples.append(triple)

        if has_pronoun or missing_triples:
            chosen_triples = (missing_triples or all_triples)[:3]
            path_header = "; ".join(paths[:2])
            triple_header = "; ".join(f"{src} - {rel} - {dst}" for src, rel, dst in chosen_triples)
            texts.append(f"[{path_header} | {triple_header}] {sentence}")
            changed.append(index)
        else:
            texts.append(sentence)
    return texts, changed


def build_anchor_vectors(store: EvidenceStore, encoder: Any) -> tuple[np.ndarray, list[str]]:
    """Reuse existing sentence vectors for self-contained sentences; encode only anchored ones."""
    texts, changed = anchor_texts_for_store(store)
    vectors = np.array(store.vectors, dtype=np.float32, copy=True)
    if changed:
        encoded = unit_rows(encoder.encode_passages([texts[i] for i in changed], show_progress=True))
        vectors[changed] = encoded
    vectors.flags.writeable = False
    return vectors, texts


class LexicalIndex:
    """Compact CSR inverted index for exact entity, year, and numeric token matching."""

    def __init__(
        self,
        vocab: dict[str, int],
        idf: np.ndarray,
        indptr: np.ndarray,
        indices: np.ndarray,
        data: np.ndarray,
        num_docs: int,
    ) -> None:
        self.vocab = vocab
        self.idf = np.asarray(idf, dtype=np.float32)
        self.indptr = np.asarray(indptr, dtype=np.int32)
        self.indices = np.asarray(indices, dtype=np.int32)
        self.data = np.asarray(data, dtype=np.float32)
        self.num_docs = int(num_docs)

    @classmethod
    def build(cls, texts: list[str]) -> LexicalIndex:
        num_docs = len(texts)
        tokenized = [_tokenize(text) for text in texts]
        lengths = np.asarray([len(tokens) for tokens in tokenized], dtype=np.float32)
        avg_len = float(lengths.mean()) if num_docs and float(lengths.mean()) > 0 else 1.0

        postings: dict[str, list[tuple[int, float]]] = defaultdict(list)
        for doc_id, tokens in enumerate(tokenized):
            if not tokens:
                continue
            counts = Counter(tokens)
            norm = BM25_K1 * (1.0 - BM25_B + BM25_B * float(lengths[doc_id]) / avg_len)
            for term, tf in counts.items():
                tf_weight = (tf * (BM25_K1 + 1.0)) / (tf + norm)
                postings[term].append((doc_id, tf_weight))

        terms = sorted(postings)
        vocab = {term: idx for idx, term in enumerate(terms)}
        idf = np.empty(len(terms), dtype=np.float32)
        indptr = np.zeros(len(terms) + 1, dtype=np.int32)
        flat_indices: list[int] = []
        flat_data: list[float] = []
        for idx, term in enumerate(terms):
            entries = postings[term]
            df = len(entries)
            idf_val = math.log(1.0 + (num_docs - df + 0.5) / (df + 0.5))
            idf[idx] = idf_val
            for doc_id, tf_weight in entries:
                flat_indices.append(doc_id)
                flat_data.append(idf_val * tf_weight)
            indptr[idx + 1] = len(flat_indices)

        return cls(
            vocab=vocab,
            idf=idf,
            indptr=indptr,
            indices=np.asarray(flat_indices, dtype=np.int32),
            data=np.asarray(flat_data, dtype=np.float32),
            num_docs=num_docs,
        )

    def fuse_scores(self, dense_scores: np.ndarray, query: str) -> np.ndarray:
        tokens = list(dict.fromkeys(_tokenize(query)))
        if not tokens or self.num_docs == 0:
            return dense_scores
        term_ids = [self.vocab[tok] for tok in tokens if tok in self.vocab]
        if not term_ids:
            return dense_scores
        bm25 = np.zeros(self.num_docs, dtype=np.float32)
        idf_budget = 0.0
        for term_id in term_ids:
            start, end = int(self.indptr[term_id]), int(self.indptr[term_id + 1])
            bm25[self.indices[start:end]] += self.data[start:end]
            idf_budget += float(self.idf[term_id]) * (BM25_K1 + 1.0)
        peak = float(bm25.max())
        if peak <= 0.0 or idf_budget <= 0.0:
            return dense_scores
        # Normalize against query IDF capacity so single-common-word hits stay small
        # while rare-entity/year multi-token matches approach 1.0.
        lexical_norm = np.minimum(1.0, bm25 / max(idf_budget * 0.5, peak))
        fused = (1.0 - LEXICAL_WEIGHT) * np.asarray(dense_scores, dtype=np.float32) + LEXICAL_WEIGHT * lexical_norm
        return np.clip(fused, -1.0, 1.0)

    def save(self, directory: Path) -> None:
        terms = [term for term, _ in sorted(self.vocab.items(), key=lambda pair: pair[1])]
        atomic_json(directory / "lexical_meta.json", {
            "num_docs": self.num_docs,
            "terms": terms,
            "idf": [float(x) for x in self.idf],
        })
        atomic_array(directory / "lexical_indptr.npy", self.indptr)
        atomic_array(directory / "lexical_indices.npy", self.indices)
        atomic_array(directory / "lexical_data.npy", self.data)

    @classmethod
    def load(cls, directory: Path) -> LexicalIndex:
        meta = read_json(directory / "lexical_meta.json")
        vocab = {term: idx for idx, term in enumerate(meta["terms"])}
        return cls(
            vocab=vocab,
            idf=np.asarray(meta["idf"], dtype=np.float32),
            indptr=np.load(directory / "lexical_indptr.npy", allow_pickle=False),
            indices=np.load(directory / "lexical_indices.npy", allow_pickle=False),
            data=np.load(directory / "lexical_data.npy", allow_pickle=False),
            num_docs=int(meta["num_docs"]),
        )
