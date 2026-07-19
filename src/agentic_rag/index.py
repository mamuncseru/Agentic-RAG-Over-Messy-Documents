"""Hybrid index: BM25 + dense vectors in embedded Qdrant, fused with RRF.

Persistence layout under ``persist_dir``:
    chunks.jsonl   one chunk per line (BM25 side is rebuilt from this at load)
    meta.json      embedder name + collection info
    qdrant/        embedded Qdrant storage
"""

import json
import uuid
from dataclasses import dataclass
from pathlib import Path

from qdrant_client import QdrantClient, models
from rank_bm25 import BM25Okapi

from .chunking import Chunk
from .config import Config
from .embeddings import Embedder, embedder_by_name, get_embedder, tokenize

COLLECTION = "chunks"


@dataclass
class SearchHit:
    chunk: Chunk
    score: float          # fused RRF score
    dense_rank: int | None
    bm25_rank: int | None


def _point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


class HybridIndex:
    def __init__(self, chunks: list[Chunk], embedder: Embedder,
                 client: QdrantClient, config: Config):
        self.chunks = chunks
        self.by_id = {c.chunk_id: c for c in chunks}
        self.embedder = embedder
        self.client = client
        self.config = config
        self._bm25 = BM25Okapi([tokenize(c.text) for c in chunks])

    # -- construction -------------------------------------------------------

    @classmethod
    def build(cls, chunks: list[Chunk], config: Config | None = None,
              embedder: Embedder | None = None,
              persist_dir: Path | None = None) -> "HybridIndex":
        if not chunks:
            raise ValueError("cannot build an index over zero chunks")
        config = config or Config()
        embedder = embedder or get_embedder(config)

        if persist_dir is not None:
            persist_dir.mkdir(parents=True, exist_ok=True)
            client = QdrantClient(path=str(persist_dir / "qdrant"))
        else:
            client = QdrantClient(location=":memory:")

        if client.collection_exists(COLLECTION):
            client.delete_collection(COLLECTION)
        client.create_collection(
            COLLECTION,
            vectors_config=models.VectorParams(size=embedder.dim,
                                               distance=models.Distance.COSINE),
        )
        vectors = embedder.embed([c.text for c in chunks])
        client.upsert(COLLECTION, points=[
            models.PointStruct(id=_point_id(c.chunk_id), vector=v, payload=c.to_dict())
            for c, v in zip(chunks, vectors)
        ])

        if persist_dir is not None:
            with open(persist_dir / "chunks.jsonl", "w") as f:
                for c in chunks:
                    f.write(json.dumps(c.to_dict()) + "\n")
            (persist_dir / "meta.json").write_text(
                json.dumps({"embedder": embedder.name, "dim": embedder.dim,
                            "n_chunks": len(chunks)}))
        return cls(chunks, embedder, client, config)

    @classmethod
    def load(cls, persist_dir: Path, config: Config | None = None) -> "HybridIndex":
        config = config or Config()
        meta = json.loads((persist_dir / "meta.json").read_text())
        chunks = [Chunk.from_dict(json.loads(line))
                  for line in (persist_dir / "chunks.jsonl").read_text().splitlines()]
        embedder = embedder_by_name(meta["embedder"])
        client = QdrantClient(path=str(persist_dir / "qdrant"))
        return cls(chunks, embedder, client, config)

    def close(self):
        self.client.close()

    # -- search --------------------------------------------------------------

    def _dense_ranking(self, query: str, limit: int) -> list[str]:
        vector = self.embedder.embed([query])[0]
        points = self.client.query_points(COLLECTION, query=vector, limit=limit).points
        return [p.payload["chunk_id"] for p in points]

    def _bm25_ranking(self, query: str, limit: int) -> list[str]:
        scores = self._bm25.get_scores(tokenize(query))
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        return [self.chunks[i].chunk_id for i in ranked[:limit] if scores[i] > 0]

    def search(self, query: str, top_k: int | None = None) -> list[SearchHit]:
        cfg = self.config
        top_k = top_k or cfg.top_k
        dense = self._dense_ranking(query, cfg.dense_candidates)
        sparse = self._bm25_ranking(query, cfg.bm25_candidates)

        fused: dict[str, float] = {}
        for ranking in (dense, sparse):
            for rank, cid in enumerate(ranking):
                fused[cid] = fused.get(cid, 0.0) + 1.0 / (cfg.rrf_k + rank + 1)

        dense_pos = {cid: r for r, cid in enumerate(dense)}
        sparse_pos = {cid: r for r, cid in enumerate(sparse)}
        best = sorted(fused, key=fused.__getitem__, reverse=True)[:top_k]
        return [SearchHit(chunk=self.by_id[cid], score=fused[cid],
                          dense_rank=dense_pos.get(cid), bm25_rank=sparse_pos.get(cid))
                for cid in best]
