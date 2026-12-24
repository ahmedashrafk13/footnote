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
        return list(self._embedder.passage_embed(list(texts), batch_size=16))

    def query(self, text: str) -> Vector:
        vector: Vector = next(iter(self._embedder.query_embed(text)))
        return vector

    def rerank(self, query: str, texts: Sequence[str]) -> list[float]:
        return [float(s) for s in self._reranker.rerank(query, list(texts), batch_size=16)]
