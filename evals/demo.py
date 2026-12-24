"""Record the public demo in two steps, because the corpus and the model key live apart.

python -m evals.demo retrieve results/demo-passages.json     # where the database is
python -m evals.demo answer results/demo-passages.json       # where the model key is
"""

import asyncio
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import psycopg_pool

from footnote.answer import Answer, Claim, Missing, Refusal, Withheld, answer
from footnote.config import Settings
from footnote.db import as_user, resolve_url
from footnote.demo import USERS
from footnote.embeddings import OnnxEncoder
from footnote.models import build_model
from footnote.retrieval import Passage, retrieve

QUESTIONS = (
    "Can I start accepting payments while my Wix Payments account is still being verified?",
    "How do I set up shipping rules for my store?",
    "How do I stop visitors from seeing the content of a CMS collection?",
    "Can I upload my own fonts in Wix ADI?",
    "How do I connect a domain that I bought somewhere else?",
    "How do I refund a customer?",
)


async def collect(path: Path) -> None:
    settings = Settings()
    encoder = OnnxEncoder(settings.embedding_model, settings.rerank_model)
    readers, found = [], {}
    async with psycopg_pool.AsyncConnectionPool(
        resolve_url(settings.database_url), min_size=1, max_size=1, open=False
    ) as pool:
        for user, (name, is_editor, groups) in USERS.items():
            async with as_user(pool, user) as conn:
                row = await (await conn.execute("SELECT count(*) FROM documents")).fetchone()
            readers.append(
                {
                    "id": user,
                    "name": name,
                    "is_editor": is_editor,
                    "groups": sorted(groups),
                    "readable_documents": (row or (0,))[0],
                }
            )
            for question in QUESTIONS:
                async with as_user(pool, user) as conn:
                    result = await retrieve(conn, encoder, question)
                found[f"{user}|{question}"] = asdict(result)
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps({"readers": readers, "found": found}, ensure_ascii=False), "utf-8")


async def record(path: Path) -> None:
    settings = Settings()
    model = build_model(settings)
    data = json.loads(path.read_text("utf-8"))
    answers: dict[str, list[dict[str, Any]]] = {}
    for key, found in data["found"].items():
        passages = [Passage(**p) for p in found["passages"]]
        sources = [{"number": i, **asdict(p)} for i, p in enumerate(passages, start=1)]
        first = {"sources": sources, "timings_ms": found["timings_ms"]}
        events: list[dict[str, Any]] = [{"event": "sources", "data": first}]
        result = Answer()
        async for event in answer(model, key.split("|", 1)[1], passages, result):
            match event:
                case Claim():
                    events.append({"event": "claim", "data": asdict(event)})
                case Withheld():
                    count = {"count": len(result.withheld)}
                    events.append({"event": "withheld", "data": count})
                case Refusal():
                    events.append({"event": "refusal", "data": asdict(event)})
                case Missing():
                    events.append({"event": "missing", "data": asdict(event)})
        events.append({"event": "done", "data": asdict(result.usage)})
        answers[key] = events
        print(key[:70], [e["event"] for e in events[1:-1]])
    demo = {
        "model": settings.model,
        "readers": data["readers"],
        "questions": QUESTIONS,
        "answers": answers,
    }
    text = json.dumps(demo, ensure_ascii=False, separators=(",", ":"))
    Path("web/public/demo.json").write_text(text, "utf-8", newline="\n")


if __name__ == "__main__":
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    asyncio.run({"retrieve": collect, "answer": record}[sys.argv[1]](Path(sys.argv[2])))
