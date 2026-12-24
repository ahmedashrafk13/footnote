"""What happens to vector search when a reader may see only a small share of the corpus?

Copies the real embeddings into a scratch table where a random share of rows is readable,
then compares index search (with and without iterative scan) with an exact scan. The query
plan is checked, so a mode can not silently fall back to another one.

    python -m evals.filtered_search
"""

import asyncio
import random
import sys
import time
from typing import Any

import psycopg

from evals.common import SEED, bootstrap, mean, write
from footnote.config import Settings
from footnote.db import resolve_url

SHARES = (0.005, 0.02, 0.1, 0.5, 1.0)
QUERIES = 60
K = 10
SEARCH = "SELECT id FROM bench WHERE r < %s AND id <> %s ORDER BY embedding <=> %s::vector LIMIT %s"
FORCE_INDEX = ("enable_seqscan = off", "enable_bitmapscan = off", "enable_sort = off")
MODES: dict[str, tuple[str, ...]] = {
    "exact": ("enable_indexscan = off",),
    "index": (*FORCE_INDEX, "hnsw.iterative_scan = off"),
    "index, iterative": (*FORCE_INDEX, "hnsw.iterative_scan = strict_order"),
    "planner's choice, iterative": ("hnsw.iterative_scan = strict_order",),
}


async def main() -> None:
    rng = random.Random(SEED)
    async with await psycopg.AsyncConnection.connect(
        resolve_url(Settings().database_url), autocommit=True
    ) as conn:
        await conn.execute("CREATE TEMP TABLE bench (id bigint, r float8, embedding vector(384))")
        await conn.execute(f"SELECT setseed({SEED / 100})")
        await conn.execute("INSERT INTO bench SELECT id, random(), embedding FROM chunks")
        await conn.execute("SET maintenance_work_mem = '512MB'")
        await conn.execute("CREATE INDEX ON bench USING hnsw (embedding vector_cosine_ops)")
        await conn.execute("ANALYZE bench")
        rows = await conn.execute("SELECT id, embedding::text FROM bench ORDER BY id")
        vectors: dict[int, str] = dict(await rows.fetchall())
        # Real chunk vectors serve as queries; each one is excluded from its own results.
        probes = rng.sample(sorted(vectors), QUERIES)

        async def run(share: float, mode: str) -> tuple[list[set[int]], dict[str, Any]]:
            async with conn.transaction():
                await conn.execute("SET LOCAL hnsw.ef_search = 100")
                for setting in MODES[mode]:
                    await conn.execute(f"SET LOCAL {setting}")
                example = (share, probes[0], vectors[probes[0]], K)
                rows = await conn.execute("EXPLAIN " + SEARCH, example)
                plan = " ".join(r[0] for r in await rows.fetchall())
                used_index = "bench_embedding_idx" in plan
                assert used_index == mode.startswith("index") or mode.startswith("planner"), plan
                found, times = [], []
                for probe in probes:
                    clock = time.perf_counter()
                    rows = await conn.execute(SEARCH, (share, probe, vectors[probe], K))
                    found.append({r[0] for r in await rows.fetchall()})
                    times.append((time.perf_counter() - clock) * 1000)
            times.sort()
            return found, {
                "uses_index": used_index,
                "p50_ms": round(times[len(times) // 2], 1),
                "p95_ms": round(times[int(len(times) * 0.95)], 1),
            }

        table = []
        for share in SHARES:
            truth, _ = await run(share, "exact")
            row: dict[str, Any] = {"readable_share": share}
            for mode in MODES:
                found, stats = await run(share, mode)
                pairs = zip(found, truth, strict=True)
                recall = [len(a & b) / max(len(b), 1) for a, b in pairs]
                row[mode] = {
                    "recall@10": round(mean(recall), 3),
                    "ci95": bootstrap(recall),
                    "pages_not_full": sum(len(f) < K for f in found),
                    **stats,
                }
                print(share, mode, row[mode], flush=True)
            table.append(row)
        write("filtered_search.json", {"rows": len(vectors), "queries": QUERIES, "table": table})


if __name__ == "__main__":
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    asyncio.run(main())
