"""Does each retrieval stage earn its place? 400 real support questions, article-level labels.

python -m evals.retrieval data/expert.jsonl data/simulated.jsonl
"""

import argparse
import asyncio
import math
import sys
import time
from collections.abc import Sequence
from pathlib import Path

import psycopg_pool

from evals.common import Question, bootstrap, mean, questions, write
from footnote.config import Settings
from footnote.db import Conn, as_user, resolve_url
from footnote.embeddings import OnnxEncoder
from footnote.retrieval import RERANK_DEPTH, bm25, dense, fuse, load

# What you get from Postgres full-text search without writing a BM25 query.
TS_RANK = """
SELECT c.id FROM chunks c,
  to_tsquery('english', array_to_string(tsvector_to_array(to_tsvector('english', %(q)s)), ' | ')) q
WHERE c.id IN (SELECT chunk_id FROM postings
               WHERE lexeme = ANY(tsvector_to_array(to_tsvector('english', %(q)s))))
ORDER BY ts_rank_cd(to_tsvector('english', c.heading || ' ' || c.body), q, 1) DESC, c.id LIMIT 50
"""
SYSTEMS = ("ts_rank", "bm25", "dense", "hybrid", "hybrid+rerank")


def articles(chunk_ids: Sequence[int], owner: dict[int, str]) -> list[str]:
    return list(dict.fromkeys(owner[c] for c in chunk_ids))[:10]


def scores(ranked: Sequence[str], gold: Sequence[str]) -> dict[str, float]:
    hits = [1.0 if a in gold else 0.0 for a in ranked]
    dcg = sum(h / math.log2(i + 2) for i, h in enumerate(hits))
    ideal = sum(1 / math.log2(i + 2) for i in range(min(len(gold), 10)))
    return {
        "recall@5": sum(hits[:5]) / len(gold),
        "recall@10": sum(hits) / len(gold),
        "ndcg@10": dcg / ideal,
        "mrr": next((1 / (i + 1) for i, h in enumerate(hits) if h), 0.0),
    }


async def rank(
    conn: Conn, encoder: OnnxEncoder, question: Question, owner: dict[int, str], skip_slow: bool
) -> tuple[dict[str, list[str]], dict[str, float]]:
    ranked: dict[str, list[int]] = {}
    spent: dict[str, float] = {}
    clock = time.perf_counter()
    vector = encoder.query(question.text)
    spent["embed"] = time.perf_counter() - clock
    for name, call in (("bm25", bm25(conn, question.text)), ("dense", dense(conn, vector))):
        clock = time.perf_counter()
        ranked[name] = await call
        spent[name] = time.perf_counter() - clock
    if not skip_slow:
        rows = await conn.execute(TS_RANK, {"q": question.text})
        ranked["ts_rank"] = [r[0] for r in await rows.fetchall()]
    ranked["hybrid"] = fuse([ranked["bm25"], ranked["dense"]])
    passages = await load(conn, ranked["hybrid"][:RERANK_DEPTH])
    clock = time.perf_counter()
    relevance = encoder.rerank(question.text, [f"{p.heading}\n{p.body}" for p in passages])
    spent["rerank"] = time.perf_counter() - clock
    order = sorted(range(len(passages)), key=lambda i: -relevance[i])
    ranked["hybrid+rerank"] = [passages[i].chunk_id for i in order]
    return {name: articles(ids, owner) for name, ids in ranked.items()}, spent


async def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("files", type=Path, nargs="+")
    parser.add_argument("--out", default="retrieval.json")
    parser.add_argument("--min-ndcg", type=float, help="exit 1 if hybrid+rerank falls below this")
    args = parser.parse_args()
    settings = Settings()
    encoder = OnnxEncoder(settings.embedding_model, settings.rerank_model)
    asked = [q for f in args.files for q in questions(f)]
    per_question: dict[str, dict[str, list[str]]] = {}
    timings: dict[str, list[float]] = {}
    async with psycopg_pool.AsyncConnectionPool(
        resolve_url(settings.database_url), min_size=1, max_size=1, open=False
    ) as pool:
        async with pool.connection() as conn:
            rows = await conn.execute("SELECT id, document_id FROM chunks")
            owner = dict(await rows.fetchall())
        for number, question in enumerate(asked, start=1):
            async with as_user(pool, "amara") as conn:
                per_question[question.id], spent = await rank(conn, encoder, question, owner, False)
            for name, seconds in spent.items():
                timings.setdefault(name, []).append(seconds * 1000)
            print(f"{number}/{len(asked)}", end="\r", flush=True)

    table: dict[str, dict[str, object]] = {}
    values = {s: [scores(per_question[q.id][s], q.gold) for q in asked] for s in SYSTEMS}
    for system in SYSTEMS:
        table[system] = {}
        for metric in ("recall@5", "recall@10", "ndcg@10", "mrr"):
            v = [row[metric] for row in values[system]]
            table[system][metric] = {"mean": round(mean(v), 4), "ci95": bootstrap(v)}
    steps = {}
    for before, after in (
        ("ts_rank", "bm25"),
        ("bm25", "hybrid"),
        ("dense", "hybrid"),
        ("hybrid", "hybrid+rerank"),
    ):
        gaps = [
            a["ndcg@10"] - b["ndcg@10"] for a, b in zip(values[after], values[before], strict=True)
        ]
        steps[f"{before} -> {after}"] = {"ndcg@10": round(mean(gaps), 4), "ci95": bootstrap(gaps)}
    latency = {
        name: {
            "p50_ms": round(sorted(v)[len(v) // 2], 1),
            "p95_ms": round(sorted(v)[int(len(v) * 0.95)], 1),
        }
        for name, v in timings.items()
    }
    write(
        args.out,
        {
            "questions": len(asked),
            "chunks": len(owner),
            "documents": len(set(owner.values())),
            "systems": table,
            "paired_steps": steps,
            "latency": latency,
            "ranked_articles": per_question,
        },
    )
    for system in SYSTEMS:
        print(system.ljust(16), {m: r["mean"] for m, r in table[system].items()})  # type: ignore[index]
    print(steps, latency, sep="\n")
    final = mean([row["ndcg@10"] for row in values["hybrid+rerank"]])
    return 1 if args.min_ndcg is not None and final < args.min_ndcg else 0


if __name__ == "__main__":
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    raise SystemExit(asyncio.run(main()))
