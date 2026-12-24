"""Does each retrieval stage earn its place?

Choices are made on the development questions; the test questions are only reported.

    python -m evals.retrieval --dev data/simulated.jsonl --test data/expert.jsonl
"""

import argparse
import asyncio
import json
import math
import re
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import psycopg_pool

from evals.common import Question, bootstrap, mean, questions, write
from footnote.config import Settings
from footnote.db import Conn, as_user, resolve_url
from footnote.embeddings import OnnxEncoder, Vector
from footnote.retrieval import DENSE, RERANK_DEPTH, bm25, dense, fuse, load

# What you get from Postgres full-text search without writing a BM25 query.
TS_RANK = """
SELECT c.id FROM chunks c,
  to_tsquery('english', array_to_string(tsvector_to_array(to_tsvector('english', %(q)s)), ' | ')) q
WHERE c.id IN (SELECT chunk_id FROM postings
               WHERE lexeme = ANY(tsvector_to_array(to_tsvector('english', %(q)s))))
ORDER BY ts_rank_cd(to_tsvector('english', c.heading || ' ' || c.body), q, 1) DESC, c.id LIMIT 50
"""
METRICS = ("recall@5", "recall@10", "ndcg@10", "mrr")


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
    conn: Conn, encoders: dict[str, OnnxEncoder], question: Question, spent: dict[str, list[float]]
) -> dict[str, list[int]]:
    clock = time.perf_counter()

    def lap(name: str) -> None:
        nonlocal clock
        now = time.perf_counter()
        spent.setdefault(name, []).append((now - clock) * 1000)
        clock = now

    vector = next(iter(encoders.values())).query(question.text)
    lap("embed")
    ranked = {"bm25": await bm25(conn, question.text)}
    lap("bm25")
    ranked["dense"] = await dense(conn, vector)
    lap("dense")
    rows = await conn.execute(TS_RANK, {"q": question.text})
    ranked["ts_rank"] = [r[0] for r in await rows.fetchall()]
    ranked["hybrid"] = fuse([ranked["bm25"], ranked["dense"]])
    for name, encoder in encoders.items():
        # "dense" without BM25 shows whether keyword search still matters once there is a reranker.
        for source in ("hybrid", "dense"):
            shortlist = ranked[source][:RERANK_DEPTH]
            passages = await load(conn, shortlist)
            clock = time.perf_counter()
            relevance = encoder.rerank(question.text, [f"{p.heading}\n{p.body}" for p in passages])
            lap(f"rerank {name}")
            order = sorted(range(len(passages)), key=lambda i: -relevance[i])
            alone = [passages[i].chunk_id for i in order]
            if source == "hybrid":
                ranked[f"rerank {name}"] = alone
            ranked[f"{source} + rerank {name}"] = fuse([shortlist, alone])
    return ranked


async def dense_plans(conn: Conn, vector: Vector) -> dict[str, Any]:
    """The plan Postgres picks for vector search under row security, and the index if forced."""
    out = {}
    for name, seqscan in (("chosen", "on"), ("index forced", "off")):
        await conn.execute(f"SET LOCAL enable_seqscan = {seqscan}")
        await conn.execute(f"SET LOCAL enable_sort = {seqscan}")
        literal = "[" + ",".join(f"{x:.6g}" for x in vector) + "]"
        query = "EXPLAIN (ANALYZE, FORMAT JSON) " + DENSE
        runs = []
        for _ in range(5):
            row = await (await conn.execute(query, (literal, 50))).fetchone()
            assert row
            runs.append(row[0][0])
        runs.sort(key=lambda r: r["Execution Time"])
        out[name] = {
            "median_ms": round(runs[2]["Execution Time"], 1),
            "nodes": re.findall(r'"Node Type": "([^"]+)"', json.dumps(runs[2])),
        }
    return out


def report(asked: Sequence[Question], ranked: dict[str, dict[str, list[str]]]) -> dict[str, Any]:
    systems = list(ranked[asked[0].id])
    values = {s: [scores(ranked[q.id][s], q.gold) for q in asked] for s in systems}
    table: dict[str, dict[str, Any]] = {}
    for system, rows in values.items():
        table[system] = {}
        for metric in METRICS:
            v = [row[metric] for row in rows]
            table[system][metric] = {"mean": round(mean(v), 4), "ci95": bootstrap(v)}
    steps = {}
    small = [s.removeprefix("hybrid + ") for s in systems if s.startswith("hybrid + ")]
    pairs = [("ts_rank", "bm25"), ("bm25", "hybrid"), ("dense", "hybrid")]
    pairs += [("hybrid", s) for s in systems if "rerank" in s]
    pairs += [(f"dense + {s}", f"hybrid + {s}") for s in small]
    for before, after in pairs:
        both = zip(values[after], values[before], strict=True)
        gaps = [a["ndcg@10"] - b["ndcg@10"] for a, b in both]
        steps[f"{before} -> {after}"] = {"ndcg@10": round(mean(gaps), 4), "ci95": bootstrap(gaps)}
    return {"questions": len(asked), "systems": table, "paired_steps": steps}


async def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dev", type=Path)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--rerankers", nargs="*", default=[Settings().rerank_model])
    parser.add_argument("--out", default="retrieval.json")
    parser.add_argument("--min-ndcg", type=float, help="exit 1 if hybrid scores below this")
    args = parser.parse_args()
    settings = Settings()
    encoders = {
        name.rsplit("/", 1)[-1]: OnnxEncoder(settings.embedding_model, name)
        for name in args.rerankers
    }
    splits = {"dev": args.dev, "test": args.test}
    asked = {name: questions(path) for name, path in splits.items() if path}
    ranked: dict[str, dict[str, list[str]]] = {}
    spent: dict[str, list[float]] = {}
    async with psycopg_pool.AsyncConnectionPool(
        resolve_url(settings.database_url), min_size=1, max_size=1, open=False
    ) as pool:
        async with pool.connection() as conn:
            rows = await conn.execute("SELECT id, document_id FROM chunks")
            owner: dict[int, str] = dict(await rows.fetchall())
        for question in [q for split in asked.values() for q in split]:
            async with as_user(pool, "amara") as conn:
                found = await rank(conn, encoders, question, spent)
            ranked[question.id] = {
                system: list(dict.fromkeys(owner[c] for c in ids))[:10]
                for system, ids in found.items()
            }

        async with as_user(pool, "amara") as conn:
            await dense(conn, probe := next(iter(encoders.values())).query("connect my domain"))
            plans = await dense_plans(conn, probe)

    latency = {}
    for name, times in spent.items():
        times.sort()
        latency[name] = {
            "p50_ms": round(times[len(times) // 2], 1),
            "p95_ms": round(times[int(len(times) * 0.95)], 1),
        }
    reports = {name: report(split, ranked) for name, split in asked.items()}
    write(
        args.out,
        {
            "chunks": len(owner),
            "documents": len(set(owner.values())),
            **reports,
            "latency": latency,
            "dense_plans": plans,
        },
    )
    ranking = json.dumps(ranked, separators=(",", ":"))
    Path("results", args.out).with_suffix(".ranked.json").write_text(ranking, "utf-8")
    for split, result in reports.items():
        print(f"\n{split}: {result['questions']} questions")
        for system, row in result["systems"].items():
            print(f"  {system:44}", {m: r["mean"] for m, r in row.items()})
        for step, row in result["paired_steps"].items():
            print(f"  {step:60}", row["ndcg@10"], [round(x, 3) for x in row["ci95"]])
    print("\n", latency, "\n", plans)
    final: float = reports["test"]["systems"]["hybrid"]["ndcg@10"]["mean"]
    return 1 if args.min_ndcg is not None and final < args.min_ndcg else 0


if __name__ == "__main__":
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    raise SystemExit(asyncio.run(main()))
