"""Agentic RAG evaluator: TF-IDF retrieval + measured quality metrics.

Pipeline: chunk -> index (TF-IDF cosine) -> retrieve -> extractive answer
-> evaluate (recall@k, MRR, faithfulness) -> reformulate and retry when
retrieval confidence is low. No external model or API is used; answers are
extractive sentences from retrieved chunks, so faithfulness is checkable.
"""
from __future__ import annotations

import math
import re
import time
from collections import Counter
from dataclasses import dataclass, field

_STOP = set("a an the is are was were of to in on for and or with at by from as it its this that be".split())


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in _STOP and len(t) > 1]


def chunk_text(text: str, size: int = 60, overlap: int = 12) -> list[str]:
    words = text.split()
    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError("require 0 <= overlap < size")
    if len(words) <= size:
        return [text] if words else []
    chunks, start = [], 0
    while start < len(words):
        chunks.append(" ".join(words[start:start + size]))
        if start + size >= len(words):
            break
        start += size - overlap
    return chunks


@dataclass
class Document:
    doc_id: str
    text: str


@dataclass
class Retrieved:
    doc_id: str
    chunk: str
    score: float


class TfidfIndex:
    def __init__(self, documents: list[Document], chunk_size: int = 60) -> None:
        self.entries: list[tuple[str, str, Counter]] = []
        df: Counter = Counter()
        for doc in documents:
            for chunk in chunk_text(doc.text, chunk_size):
                counts = Counter(tokenize(chunk))
                self.entries.append((doc.doc_id, chunk, counts))
                df.update(counts.keys())
        n = max(len(self.entries), 1)
        self.idf = {term: math.log((n + 1) / (c + 1)) + 1.0 for term, c in df.items()}
        self._vectors = [self._vector(counts) for _, _, counts in self.entries]

    def _vector(self, counts: Counter) -> dict[str, float]:
        vec = {t: (1 + math.log(c)) * self.idf.get(t, 1.0) for t, c in counts.items()}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {t: v / norm for t, v in vec.items()}

    def search(self, query: str, k: int = 3) -> list[Retrieved]:
        qvec = self._vector(Counter(tokenize(query)))
        scored = []
        for (doc_id, chunk, _), vec in zip(self.entries, self._vectors):
            score = sum(qvec.get(t, 0.0) * v for t, v in vec.items())
            if score > 0:
                scored.append(Retrieved(doc_id, chunk, round(score, 6)))
        scored.sort(key=lambda r: (-r.score, r.doc_id))
        # One chunk per document keeps recall@k meaningful.
        seen, out = set(), []
        for item in scored:
            if item.doc_id not in seen:
                seen.add(item.doc_id)
                out.append(item)
            if len(out) == k:
                break
        return out


def extractive_answer(query: str, retrieved: list[Retrieved]) -> str:
    qterms = set(tokenize(query))
    best, best_score = "", -1
    for item in retrieved:
        for sentence in re.split(r"(?<=[.!?])\s+", item.chunk):
            score = len(qterms & set(tokenize(sentence)))
            if score > best_score:
                best, best_score = sentence.strip(), score
    return best


def faithfulness(answer: str, retrieved: list[Retrieved]) -> float:
    """Fraction of answer content tokens present in retrieved context."""
    answer_tokens = set(tokenize(answer))
    if not answer_tokens:
        return 0.0
    context = set()
    for item in retrieved:
        context.update(tokenize(item.chunk))
    return round(len(answer_tokens & context) / len(answer_tokens), 6)


@dataclass
class EvalCase:
    query: str
    relevant_doc_ids: set[str]


@dataclass
class EvalReport:
    cases: int
    recall_at_k: float
    mrr: float
    mean_faithfulness: float
    mean_latency_ms: float
    per_case: list[dict] = field(default_factory=list)


class AgenticRag:
    """Retrieve, check confidence, reformulate once if weak, then answer."""

    def __init__(self, index: TfidfIndex, k: int = 3, confidence: float = 0.08) -> None:
        self.index, self.k, self.confidence = index, k, confidence

    def answer(self, query: str) -> dict:
        attempts = [query]
        retrieved = self.index.search(query, self.k)
        if not retrieved or retrieved[0].score < self.confidence:
            # Reformulation: drop question words, keep content terms, retry.
            reformulated = " ".join(tokenize(query))
            if reformulated and reformulated != query.lower():
                attempts.append(reformulated)
                retry = self.index.search(reformulated, self.k)
                if retry and (not retrieved or retry[0].score > retrieved[0].score):
                    retrieved = retry
        answer = extractive_answer(query, retrieved)
        return {
            "query": query,
            "attempts": attempts,
            "retrieved": [{"doc_id": r.doc_id, "score": r.score} for r in retrieved],
            "answer": answer,
            "faithfulness": faithfulness(answer, retrieved),
        }


def evaluate(index: TfidfIndex, cases: list[EvalCase], k: int = 3) -> EvalReport:
    if not cases:
        raise ValueError("at least one evaluation case is required")
    recalls, reciprocal_ranks, faiths, latencies, per_case = [], [], [], [], []
    agent = AgenticRag(index, k=k)
    for case in cases:
        start = time.perf_counter()
        result = agent.answer(case.query)
        latencies.append((time.perf_counter() - start) * 1000)
        found_ids = [r["doc_id"] for r in result["retrieved"]]
        hits = [d for d in found_ids if d in case.relevant_doc_ids]
        recall = len(set(hits)) / len(case.relevant_doc_ids) if case.relevant_doc_ids else 0.0
        rr = next((1.0 / (i + 1) for i, d in enumerate(found_ids) if d in case.relevant_doc_ids), 0.0)
        recalls.append(recall)
        reciprocal_ranks.append(rr)
        faiths.append(result["faithfulness"])
        per_case.append({"query": case.query, "found": found_ids, "recall": round(recall, 4),
                         "reciprocal_rank": round(rr, 4), "faithfulness": result["faithfulness"]})
    mean = lambda xs: round(sum(xs) / len(xs), 6)
    return EvalReport(len(cases), mean(recalls), mean(reciprocal_ranks), mean(faiths),
                      round(sum(latencies) / len(latencies), 4), per_case)
