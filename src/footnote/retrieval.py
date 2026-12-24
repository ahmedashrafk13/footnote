"""Hybrid retrieval. Every query here must run inside `db.as_user`."""

import asyncio
import time
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field

from footnote.db import Conn
from footnote.embeddings import Encoder, Vector

CANDIDATES = 50
RERANK_DEPTH = 30
RRF_K = 60
MAX_PER_DOCUMENT = 3

# Document frequency is counted over the rows this caller can see. A corpus-wide count
# would be cheaper, but it would let anyone probe whether a word occurs in hidden documents
# by watching how the scores of visible ones move.
_BM25 = """
WITH hits AS MATERIALIZED (
    SELECT p.lexeme, p.tf, c.id, c.n_terms
    FROM postings p JOIN chunks c ON c.id = p.chunk_id
    WHERE p.lexeme = ANY(tsvector_to_array(to_tsvector('english', %(q)s)))
), stats AS (
    SELECT count(*)::float8 AS n, greatest(avg(n_terms), 1)::float8 AS avgdl FROM chunks
), df AS (
    SELECT lexeme, count(*)::float8 AS df FROM hits GROUP BY lexeme
)
SELECT h.id, sum(ln(1 + (s.n - d.df + 0.5) / (d.df + 0.5))
           * h.tf * 2.2 / (h.tf + 1.2 * (0.25 + 0.75 * h.n_terms / s.avgdl))) AS score
FROM hits h JOIN df d USING (lexeme) CROSS JOIN stats s
GROUP BY h.id ORDER BY score DESC, h.id LIMIT %(k)s
"""

DENSE = "SELECT id FROM chunks ORDER BY embedding <=> %s::vector LIMIT %s"


@dataclass(frozen=True)
class Passage:
    chunk_id: int
    document_id: str
    title: str
    url: str
    heading: str
    body: str
    score: float = 0.0


@dataclass
class Retrieval:
    passages: list[Passage]
    timings_ms: dict[str, float] = field(default_factory=dict)


async def bm25(conn: Conn, query: str, k: int = CANDIDATES) -> list[int]:
    rows = await conn.execute(_BM25, {"q": query, "k": k})
    return [r[0] for r in await rows.fetchall()]


async def dense(conn: Conn, vector: Vector, k: int = CANDIDATES) -> list[int]:
    # A plain HNSW scan collects ef_search neighbours and only then drops the ones the
    # caller may not read, so a user with narrow access can get an empty page. Iterative
    # scan keeps walking the graph until k readable rows are found.
    await conn.execute("SET LOCAL hnsw.iterative_scan = strict_order")
    await conn.execute("SET LOCAL hnsw.ef_search = 100")
    # Row security makes the planner misjudge the index. Left alone it reads and sorts the whole
    # table, 65 ms on 33,706 chunks. The index takes under 1 ms for a reader who may see
    # everything and, in evals/filtered_search.py, 35 ms for one who may see 1 chunk in 200.
    await conn.execute("SET LOCAL enable_seqscan = off")
    await conn.execute("SET LOCAL enable_sort = off")
    literal = "[" + ",".join(f"{x:.6g}" for x in vector) + "]"
    rows = await conn.execute(DENSE, (literal, k))
    ids = [r[0] for r in await rows.fetchall()]
    await conn.execute("SET LOCAL enable_seqscan = on")
    await conn.execute("SET LOCAL enable_sort = on")
    return ids


def fuse(rankings: Sequence[Sequence[int]], k: int = RRF_K) -> list[int]:
    """Reciprocal rank fusion: uses ranks only, so the two score scales never have to match."""
    scores: defaultdict[int, float] = defaultdict(float)
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] += 1 / (k + rank)
    return sorted(scores, key=lambda item: (-scores[item], item))


async def load(conn: Conn, ids: Sequence[int]) -> list[Passage]:
    rows = await conn.execute(
        "SELECT c.id, c.document_id, d.title, d.url, c.heading, c.body "
        "FROM chunks c JOIN documents d ON d.id = c.document_id WHERE c.id = ANY(%s)",
        (list(ids),),
    )
    found = {r[0]: Passage(*r) for r in await rows.fetchall()}
    return [found[i] for i in ids if i in found]


def limit_per_document(passages: Sequence[Passage], k: int) -> list[Passage]:
    taken: defaultdict[str, int] = defaultdict(int)
    out: list[Passage] = []
    for passage in passages:
        if len(out) == k:
            break
        if taken[passage.document_id] < MAX_PER_DOCUMENT:
            taken[passage.document_id] += 1
            out.append(passage)
    return out


async def retrieve(conn: Conn, encoder: Encoder, query: str, k: int = 8) -> Retrieval:
    timings: dict[str, float] = {}
    clock = time.perf_counter()

    def lap(name: str) -> None:
        nonlocal clock
        now = time.perf_counter()
        timings[name] = round((now - clock) * 1000, 1)
        clock = now

    vector = await asyncio.to_thread(encoder.query, query)
    lap("embed")
    keyword_ids = await bm25(conn, query)
    lap("keyword")
    vector_ids = await dense(conn, vector)
    lap("vector")
    candidates = await load(conn, fuse([keyword_ids, vector_ids])[:RERANK_DEPTH])
    if not candidates:
        return Retrieval([], timings)
    scores = await asyncio.to_thread(
        encoder.rerank, query, [f"{p.heading}\n{p.body}" for p in candidates]
    )
    lap("rerank")
    ranked = {p.chunk_id: (p, s) for p, s in zip(candidates, scores, strict=True)}
    by_reranker = sorted(ranked, key=lambda i: -ranked[i][1])
    # On both question sets the reranker alone was no better than the ranking it was given,
    # and the two combined were.
    final = [ranked[i] for i in fuse([[p.chunk_id for p in candidates], by_reranker])]
    scored = [Passage(**{**vars(p), "score": round(s, 3)}) for p, s in final]
    return Retrieval(limit_per_document(scored, k), timings)
