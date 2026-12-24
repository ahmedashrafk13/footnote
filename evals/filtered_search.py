"""What happens to vector search when a reader may see only a small share of the corpus?

Copies the real embeddings into a scratch table where a random share of rows is readable,
then compares index search (with and without iterative scan) with an exact scan.

    python -m evals.filtered_search
"""

import asyncio
import random
import sys
import time

import psycopg

from evals.common import SEED, bootstrap, mean, write
from footnote.config import Settings
from footnote.db import resolve_url

SHARES = (0.005, 0.02, 0.1, 0.5, 1.0)
QUERIES = 60
K = 10


async def main() -> None:
    rng = random.Random(SEED)
    async with await psycopg.AsyncConnection.connect(resolve_url(Settings().database_url)) as conn:
        await conn.execute("CREATE TEMP TABLE bench (id bigint, r float8, embedding vector(384))")
        await conn.execute(f"SELECT setseed({SEED / 100})")
        await conn.execute("INSERT INTO bench SELECT id, random(), embedding FROM chunks")
        await conn.execute("CREATE INDEX ON bench USING hnsw (embedding vector_cosine_ops)")
        await conn.execute("ANALYZE bench")
        rows = await conn.execute("SELECT id FROM bench ORDER BY id")
        ids = [r[0] for r in await rows.fetchall()]
        # Real chunk vectors serve as queries; each one is excluded from its own results.
        probes = rng.sample(ids, QUERIES)

        async def search(probe: int, share: float) -> tuple[set[int], float]:
            clock = time.perf_counter()
            rows = await conn.execute(
                "SELECT id FROM bench WHERE r < %s AND id <> %s ORDER BY embedding <=> "
                "(SELECT embedding FROM bench WHERE id = %s) LIMIT %s",
                (share, probe, probe, K),
            )
            return {r[0] for r in await rows.fetchall()}, (time.perf_counter() - clock) * 1000

        async def run(share: float, *setup: str) -> list[tuple[set[int], float]]:
            for statement in setup:
                await conn.execute(statement)
            return [await search(p, share) for p in probes]

        table = []
        for share in SHARES:
            exact = await run(share, "SET enable_indexscan = off")
            modes = {}
            for mode in ("off", "strict_order"):
                got = await run(
                    share,
                    "SET enable_indexscan = on",
                    "SET enable_seqscan = off",
                    "SET hnsw.ef_search = 100",
                    f"SET hnsw.iterative_scan = {mode}",
                )
                recall = [
                    len(a & b) / max(len(b), 1) for (a, _), (b, _) in zip(got, exact, strict=True)
                ]
                times = sorted(t for _, t in got)
                modes[mode] = {
                    "recall@10": round(mean(recall), 3),
                    "ci95": bootstrap(recall),
                    "short_pages": sum(len(a) < K for a, _ in got),
                    "p50_ms": round(times[len(times) // 2], 1),
                    "p95_ms": round(times[int(len(times) * 0.95)], 1),
                }
            await conn.execute("SET enable_seqscan = on")
            times = sorted(t for _, t in exact)
            modes["exact"] = {"p50_ms": round(times[len(times) // 2], 1)}
            table.append({"readable_share": share, **modes})
            print(share, modes)
        write("filtered_search.json", {"rows": len(ids), "queries": QUERIES, "table": table})


if __name__ == "__main__":
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    asyncio.run(main())
