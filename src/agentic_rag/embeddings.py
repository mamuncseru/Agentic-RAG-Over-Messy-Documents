"""Embedding backends behind one tiny protocol.

Default is FastEmbed (local ONNX model, downloaded on first use). Environments
without network access — like the offline test suite — use HashingEmbedder, a
deterministic word/char-n-gram hashing vectorizer. Retrieval quality is lower
but behaviour is fully reproducible without downloads.
"""

import hashlib
import math
import re
from typing import Protocol

from .config import Config


class Embedder(Protocol):
    name: str
    dim: int

    def embed(self, texts: list[str]) -> list[list[float]]: ...


_WORD_RE = re.compile(r"[a-z]+|\d+(?:\.\d+)?")


def tokenize(text: str) -> list[str]:
    """Shared tokenizer for BM25 and the hashing embedder; keeps decimals whole."""
    return _WORD_RE.findall(text.lower())


class HashingEmbedder:
    name = "hash"

    def __init__(self, dim: int = 384):
        self.dim = dim

    def _features(self, text: str) -> dict[int, float]:
        feats: dict[int, float] = {}

        def bump(token: str, weight: float):
            h = int.from_bytes(hashlib.md5(token.encode()).digest()[:4], "big")
            feats[h % self.dim] = feats.get(h % self.dim, 0.0) + weight

        for word in tokenize(text):
            bump(word, 2.0)
            padded = f"#{word}#"
            for i in range(len(padded) - 2):
                bump(padded[i:i + 3], 1.0)
        return feats

    def embed(self, texts: list[str]) -> list[list[float]]:
        out = []
        for text in texts:
            vec = [0.0] * self.dim
            for idx, val in self._features(text).items():
                vec[idx] = val
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            out.append([v / norm for v in vec])
        return out


class FastEmbedEmbedder:
    name = "fastembed"

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5"):
        from fastembed import TextEmbedding  # deferred: heavy import, needs model files

        self._model = TextEmbedding(model_name=model_name)
        self.dim = len(next(iter(self._model.embed(["probe"]))))

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [vec.tolist() for vec in self._model.embed(texts)]


def get_embedder(config: Config | None = None) -> Embedder:
    """Resolve the configured embedder; ``auto`` degrades gracefully to hashing."""
    config = config or Config()
    choice = config.embedder
    if choice == "hash":
        return HashingEmbedder()
    if choice == "fastembed":
        return FastEmbedEmbedder()
    try:  # auto
        return FastEmbedEmbedder()
    except Exception as exc:  # no package, no network, no model cache …
        print(f"[embeddings] fastembed unavailable ({type(exc).__name__}); using hashing fallback")
        return HashingEmbedder()


def embedder_by_name(name: str) -> Embedder:
    if name == "hash":
        return HashingEmbedder()
    if name == "fastembed":
        return FastEmbedEmbedder()
    raise ValueError(f"unknown embedder {name!r}")
