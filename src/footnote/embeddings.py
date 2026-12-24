"""ONNX models on CPU: one bi-encoder for retrieval, one cross-encoder for reranking."""

from collections.abc import Sequence
from functools import cached_property
from typing import Protocol

import numpy as np
import numpy.typing as npt

Vector = npt.NDArray[np.float32]


class Encoder(Protocol):
    def passages(self, texts: Sequence[str]) -> list[Vector]: ...
    def query(self, text: str) -> Vector: ...
    def rerank(self, query: str, texts: Sequence[str]) -> list[float]: ...


class OnnxEncoder:
    def __init__(self, embedding_model: str, rerank_model: str) -> None:
        self._embedding_name = embedding_model
        self._rerank_name = rerank_model

    @cached_property
    def _embedder(self):  # type: ignore[no-untyped-def]
        from fastembed import TextEmbedding

        return TextEmbedding(self._embedding_name)

    @cached_property
    def _reranker(self):  # type: ignore[no-untyped-def]
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        return TextCrossEncoder(self._rerank_name)

    def passages(self, texts: Sequence[str]) -> list[Vector]:
        # Batches are padded to their longest text, so group texts of similar length.
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        vectors = self._embedder.passage_embed([texts[i] for i in order], batch_size=16)
        by_index = dict(zip(order, vectors, strict=True))
        return [by_index[i] for i in range(len(texts))]

    def query(self, text: str) -> Vector:
        vector: Vector = next(iter(self._embedder.query_embed(text)))
        return vector

    def rerank(self, query: str, texts: Sequence[str]) -> list[float]:
        return [float(s) for s in self._reranker.rerank(query, list(texts), batch_size=16)]
