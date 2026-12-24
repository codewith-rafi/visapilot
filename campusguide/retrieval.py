"""Hybrid search: BM25 for exact words, vectors for meaning and for
English questions over Chinese text. The two rankings are merged with RRF."""
import hashlib
import re

import jieba
from rank_bm25 import BM25Okapi

from . import config
from .ingest import Chunk, load_chunks

jieba.setLogLevel(60)
COLLECTION = "policies"
RRF_K = 60


def tokenize(text: str) -> list[str]:
    return [t for t in jieba.cut_for_search(text.lower()) if re.search(r"\w", t)]


def rrf(rankings: list[list[int]], k: int = RRF_K) -> list[int]:
    """Reciprocal Rank Fusion: score = sum of 1 / (k + rank).

    It uses ranks only, so BM25 scores and cosine scores never have to be
    put on the same scale."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking, start=1):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank)
    return sorted(scores, key=scores.get, reverse=True)


class BM25Index:
    def __init__(self, chunks: list[Chunk]):
        self.bm25 = BM25Okapi([tokenize(c.search_text) for c in chunks])

    def search(self, query: str, n: int) -> list[int]:
        scores = self.bm25.get_scores(tokenize(query))
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        return [i for i in order[:n] if scores[i] > 0]


def estimate_tokens(text: str) -> int:
    """Rough and on the high side: one per Chinese character, one per 3 others."""
    chinese = len(re.findall(r"[\u4e00-\u9fff]", text))
    return chinese + (len(text) - chinese) // 3 + 1


def windows(chunk: Chunk, max_tokens: int) -> list[str]:
    """Small pieces to embed. The model ignores text past its token limit, so
    embedding a long chunk whole would lose its end. Search matches a small
    piece, then returns the whole chunk ("small-to-big")."""
    room = max_tokens - estimate_tokens(chunk.heading) - 8
    parts = [p for p in re.split(r"(?<=[。;；!?！？\n])|(?<=\. )", chunk.text) if p.strip()]
    pieces, current = [], ""
    for part in parts:
        while estimate_tokens(part) > room:  # one very long sentence
            cut = max(1, len(part) * room // estimate_tokens(part) - 1)
            head, part = part[:cut], part[cut:]
            pieces += [current] if current else []
            pieces.append(head)
            current = ""
        if current and estimate_tokens(current + part) > room:
            pieces.append(current)
            current = ""
        current += part
    if current.strip():
        pieces.append(current)
    return [f"{chunk.heading}\n{p.strip()}" for p in pieces]


class VectorIndex:
    """Embeddings from fastembed, stored in an on-disk Qdrant collection."""

    def __init__(self, chunks: list[Chunk], model_name: str = config.EMBED_MODEL, path=None):
        from fastembed import TextEmbedding
        from qdrant_client import QdrantClient, models

        self.model = TextEmbedding(model_name)
        # e5 models were trained with these prefixes; other models do not need them.
        self.q_prefix, self.d_prefix = ("query: ", "passage: ") if "e5" in model_name else ("", "")
        pieces = [(i, w) for i, c in enumerate(chunks) for w in windows(c, config.EMBED_TOKENS)]
        texts = [self.d_prefix + w for _, w in pieces]
        # A new folder per model + corpus, so a changed document is re-indexed.
        key = hashlib.sha1("\x00".join([model_name, *texts]).encode()).hexdigest()[:12]
        self.client = QdrantClient(path=str((path or config.INDEX_DIR) / key))
        if self.client.collection_exists(COLLECTION):
            if self.client.count(COLLECTION).count == len(pieces):
                return
            self.client.delete_collection(COLLECTION)
        vectors = list(self.model.embed(texts))
        self.client.create_collection(
            COLLECTION,
            vectors_config=models.VectorParams(
                size=len(vectors[0]), distance=models.Distance.COSINE
            ),
        )
        self.client.upsert(COLLECTION, [
            models.PointStruct(id=n, vector=v.tolist(), payload={"chunk": i})
            for n, (v, (i, _)) in enumerate(zip(vectors, pieces))
        ])

    def search(self, query: str, n: int) -> list[int]:
        vector = next(iter(self.model.embed([self.q_prefix + query]))).tolist()
        hits = self.client.query_points(COLLECTION, query=vector, limit=4 * n).points
        return list(dict.fromkeys(p.payload["chunk"] for p in hits))[:n]  # best piece per chunk


class Retriever:
    def __init__(self, chunks: list[Chunk], bm25: BM25Index | None, vectors: VectorIndex | None):
        self.chunks, self.bm25, self.vectors = chunks, bm25, vectors

    @classmethod
    def build(cls, mode: str = "hybrid") -> "Retriever":
        chunks = load_chunks()
        return cls(
            chunks,
            BM25Index(chunks) if mode in ("bm25", "hybrid") else None,
            VectorIndex(chunks) if mode in ("dense", "hybrid") else None,
        )

    def search(self, queries: list[str], k: int = config.TOP_K, pool: int = 20) -> list[Chunk]:
        """Every query goes to every index; RRF merges all the rankings."""
        rankings = [
            index.search(q, pool)
            for q in queries
            if q.strip()
            for index in (self.bm25, self.vectors)
            if index is not None
        ]
        return [self.chunks[i] for i in rrf(rankings)[:k]]

    def article(self, doc: str, name: str) -> list[Chunk]:
        return [c for c in self.chunks if c.doc == doc and c.locator == name]
