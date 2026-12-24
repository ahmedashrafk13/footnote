"""Retrieve passages for every expert question twice, as two different readers.

"permitted" may read everything. "blocked" may read everything except the articles that the
experts used to answer that question, which is what a missing permission looks like.
evals/answers.py feeds both sets to the answer model.

    python -m evals.passages data/expert.jsonl
"""

import argparse
import asyncio
import json
import sys
from dataclasses import asdict
from pathlib import Path

import psycopg

from evals.common import questions
from footnote.config import Settings
from footnote.db import resolve_url
from footnote.embeddings import OnnxEncoder
from footnote.ingest import ensure_groups
from footnote.retrieval import retrieve


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("file", type=Path)
    parser.add_argument("--out", type=Path, default=Path("data/passages.jsonl"))
    args = parser.parse_args()
    settings = Settings()
    encoder = OnnxEncoder(settings.embedding_model, settings.rerank_model)
    asked = questions(args.file)
    args.out.parent.mkdir(exist_ok=True)
    async with await psycopg.AsyncConnection.connect(resolve_url(settings.database_url)) as conn:
        locked = (await ensure_groups(conn, ["nobody"]))["nobody"]
        await conn.commit()
        with args.out.open("w", encoding="utf-8", newline="\n") as out:
            for number, question in enumerate(asked, start=1):
                gold = list(question.gold)
                for reader in ("permitted", "blocked"):
                    # Rolled back afterwards, so each question starts from the same corpus.
                    async with conn.transaction(force_rollback=True):
                        if reader == "blocked":
                            await conn.execute(
                                "UPDATE documents SET acl = %s WHERE id = ANY(%s)", ([locked], gold)
                            )
                        await conn.execute("SELECT set_config('footnote.user_id', 'amara', true)")
                        await conn.execute("SET LOCAL ROLE footnote_app")
                        found = await retrieve(conn, encoder, question.text)
                    seen = {p.document_id for p in found.passages}
                    assert reader == "permitted" or not seen & set(gold), "permission leak"
                    row = {
                        "id": question.id,
                        "reader": reader,
                        "question": question.text,
                        "reference": question.reference,
                        "gold_retrieved": len(seen & set(gold)) / len(gold),
                        "passages": [asdict(p) for p in found.passages],
                    }
                    out.write(json.dumps(row, ensure_ascii=False) + "\n")
                print(f"{number}/{len(asked)}", end="\r", flush=True)


if __name__ == "__main__":
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    asyncio.run(main())
