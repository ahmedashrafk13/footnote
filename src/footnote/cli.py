import argparse
import asyncio
import sys
import time
from pathlib import Path

import psycopg

from footnote.config import Settings
from footnote.db import migrate, resolve_url
from footnote.demo import read_corpus, seed_users
from footnote.embeddings import OnnxEncoder
from footnote.ingest import IngestReport, ingest

BATCH = 64


async def _seed(settings: Settings, corpus: Path, limit: int | None) -> None:
    encoder = OnnxEncoder(settings.embedding_model, settings.rerank_model)
    docs = list(read_corpus(corpus))[:limit]
    total = IngestReport()
    started = time.perf_counter()
    async with await psycopg.AsyncConnection.connect(resolve_url(settings.database_url)) as conn:
        await migrate(conn)
        await seed_users(conn)
        for start in range(0, len(docs), BATCH):
            report = await ingest(conn, docs[start : start + BATCH], encoder)
            for name in ("created", "updated", "acl_only", "unchanged", "chunks_embedded"):
                setattr(total, name, getattr(total, name) + getattr(report, name))
            await conn.commit()
            print(f"{min(start + BATCH, len(docs))}/{len(docs)} documents", end="\r", flush=True)
        await conn.execute("ANALYZE")
        await conn.commit()
    print(
        f"{len(docs)} documents in {time.perf_counter() - started:.0f}s: {total.created} new, "
        f"{total.updated} updated, {total.unchanged} unchanged, "
        f"{total.chunks_embedded} chunks embedded"
    )


def main() -> None:
    parser = argparse.ArgumentParser(prog="footnote")
    commands = parser.add_subparsers(dest="command", required=True)
    seed = commands.add_parser("seed", help="load a WixQA-format corpus and the demo users")
    seed.add_argument("corpus", type=Path)
    seed.add_argument("--limit", type=int)
    serve = commands.add_parser("serve", help="run the API and the web interface")
    serve.add_argument("--port", type=int, default=8080)
    serve.add_argument("--host", default="127.0.0.1")
    args = parser.parse_args()

    if sys.platform == "win32":  # psycopg's async mode needs a selector loop
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    if args.command == "seed":
        asyncio.run(_seed(Settings(), args.corpus, args.limit))
        return
    import uvicorn

    from footnote.api import create_app

    config = uvicorn.Config(create_app(), host=args.host, port=args.port)
    asyncio.run(uvicorn.Server(config).serve())


if __name__ == "__main__":
    main()
