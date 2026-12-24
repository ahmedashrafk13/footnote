"""How much embedding work does an edit cost? Edits one paragraph in each of 200 long articles.

python -m evals.update_cost data/corpus.jsonl
"""

import asyncio
import random
import sys
import time
from dataclasses import replace
from pathlib import Path

import psycopg

from evals.common import SEED, write
from footnote.chunking import chunk_html, clean
from footnote.config import Settings
from footnote.db import resolve_url
from footnote.demo import read_corpus
from footnote.embeddings import OnnxEncoder
from footnote.ingest import ingest


async def main() -> None:
    rng = random.Random(SEED)
    docs = [d for d in read_corpus(Path(sys.argv[1])) if d.html.count("</li>") >= 10]
    docs = rng.sample(docs, 200)
    edited = [
        replace(d, html=d.html.replace("</li>", " (updated in this release)</li>", 1)) for d in docs
    ]
    total = sum(len(chunk_html(clean(d.title), d.html)) for d in edited)
    settings = Settings()
    encoder = OnnxEncoder(settings.embedding_model, settings.rerank_model)
    encoder.passages(["warm up"])
    async with await psycopg.AsyncConnection.connect(resolve_url(settings.database_url)) as conn:
        clock = time.perf_counter()
        async with conn.transaction(force_rollback=True):
            report = await ingest(conn, edited, encoder)
        seconds = time.perf_counter() - clock
        clock = time.perf_counter()
        async with conn.transaction(force_rollback=True):
            await conn.execute("DELETE FROM documents WHERE id = ANY(%s)", ([d.id for d in docs],))
            full = await ingest(conn, edited, encoder)
        full_seconds = time.perf_counter() - clock
    assert report.updated == 200 and full.chunks_embedded == total
    write(
        "update_cost.json",
        {
            "documents_edited": 200,
            "chunks_total": total,
            "incremental": {
                "chunks_embedded": report.chunks_embedded,
                "chunks_reused": report.chunks_reused,
                "seconds": round(seconds, 1),
            },
            "full_rebuild": {
                "chunks_embedded": full.chunks_embedded,
                "seconds": round(full_seconds, 1),
            },
        },
    )


if __name__ == "__main__":
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    asyncio.run(main())
