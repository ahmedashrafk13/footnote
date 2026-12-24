import json
import secrets
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Annotated, Any

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from psycopg_pool import AsyncConnectionPool
from pydantic import BaseModel, Field

from footnote import auth
from footnote.answer import Answer, AnswerModel, Claim, Missing, Refusal, Withheld, answer
from footnote.config import Settings
from footnote.db import Conn, as_user, resolve_url
from footnote.embeddings import Encoder, OnnxEncoder
from footnote.ingest import SourceDocument, delete_documents, ingest, set_groups
from footnote.models import build_model
from footnote.retrieval import Passage, retrieve


class AskBody(BaseModel):
    question: str = Field(min_length=3, max_length=1000)


class DocumentBody(BaseModel):
    title: str = Field(min_length=1, max_length=300)
    html: str = Field(max_length=500_000)
    groups: list[str] = Field(min_length=1)
    url: str = ""


class GroupsBody(BaseModel):
    groups: list[str] = Field(min_length=1)


class LoginBody(BaseModel):
    user_id: str


def _sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _source(number: int, passage: Passage) -> dict[str, Any]:
    return {"number": number, **asdict(passage)}


def create_app(
    settings: Settings | None = None,
    *,
    encoder: Encoder | None = None,
    model: AnswerModel | None = None,
) -> FastAPI:
    settings = settings or Settings()
    # A random secret is safe by default: tokens simply stop working after a restart.
    secret = settings.jwt_secret or secrets.token_urlsafe(32)
    encoder = encoder or OnnxEncoder(settings.embedding_model, settings.rerank_model)
    model = model or build_model(settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        pool: AsyncConnectionPool[Conn] = AsyncConnectionPool(
            resolve_url(settings.database_url), min_size=1, max_size=8, open=False
        )
        async with pool:
            app.state.pool = pool
            yield

    app = FastAPI(title="Footnote", lifespan=lifespan)

    def get_pool(request: Request) -> AsyncConnectionPool[Conn]:
        pool: AsyncConnectionPool[Conn] = request.app.state.pool
        return pool

    def current_user(authorization: Annotated[str, Header()] = "") -> str:
        scheme, _, token = authorization.partition(" ")
        try:
            if scheme.lower() != "bearer":
                raise auth.InvalidToken("missing bearer token")
            return auth.verify(token, secret)
        except auth.InvalidToken as exc:
            raise HTTPException(401, str(exc), {"WWW-Authenticate": "Bearer"}) from exc

    Pool = Annotated[AsyncConnectionPool[Conn], Depends(get_pool)]
    User = Annotated[str, Depends(current_user)]

    async def caller(conn: Conn, user_id: str) -> tuple[str, bool, set[str]]:
        rows = await conn.execute(
            "SELECT u.name, u.is_editor, coalesce(array_agg(g.name) FILTER (WHERE g.id IS NOT "
            "NULL), '{}') FROM users u LEFT JOIN memberships m ON m.user_id = u.id "
            "LEFT JOIN groups g ON g.id = m.group_id WHERE u.id = %s GROUP BY u.id",
            (user_id,),
        )
        row = await rows.fetchone()
        if row is None:
            raise HTTPException(401, "unknown user")
        return row[0], row[1], set(row[2])

    async def require_editor(
        pool: AsyncConnectionPool[Conn], user_id: str, document_id: str, groups: set[str] | None
    ) -> None:
        """Editors may only touch documents they can read, and only share with their groups."""
        async with pool.connection() as conn:
            _, is_editor, own = await caller(conn, user_id)
            rows = await conn.execute("SELECT 1 FROM documents WHERE id = %s", (document_id,))
            exists = await rows.fetchone() is not None
        if not is_editor:
            raise HTTPException(403, "editor role required")
        if groups is not None and not groups <= own:
            raise HTTPException(403, "you can only share with groups you belong to")
        if exists:
            async with as_user(pool, user_id) as conn:
                rows = await conn.execute("SELECT 1 FROM documents WHERE id = %s", (document_id,))
                if await rows.fetchone() is None:
                    raise HTTPException(404, "not found")
        elif groups is None:
            raise HTTPException(404, "not found")

    @app.get("/healthz")
    async def healthz(pool: Pool) -> dict[str, str]:
        async with pool.connection() as conn:
            await conn.execute("SELECT 1")
        return {"status": "ok"}

    @app.get("/api/me")
    async def me(pool: Pool, user_id: User) -> dict[str, Any]:
        async with pool.connection() as conn:
            name, is_editor, groups = await caller(conn, user_id)
        async with as_user(pool, user_id) as conn:
            rows = await conn.execute("SELECT count(*) FROM documents")
            readable = (await rows.fetchone() or (0,))[0]
        return {
            "id": user_id,
            "name": name,
            "is_editor": is_editor,
            "groups": sorted(groups),
            "readable_documents": readable,
        }

    @app.post("/api/ask")
    async def ask(body: AskBody, pool: Pool, user_id: User) -> StreamingResponse:
        async with as_user(pool, user_id) as conn:
            found = await retrieve(conn, encoder, body.question)

        async def events() -> AsyncIterator[str]:
            sources = [_source(i, p) for i, p in enumerate(found.passages, start=1)]
            yield _sse("sources", {"sources": sources, "timings_ms": found.timings_ms})
            result = Answer()
            try:
                async for event in answer(model, body.question, found.passages, result):
                    match event:
                        case Claim(text, citations):
                            cites = [asdict(c) for c in citations]
                            yield _sse("claim", {"text": text, "citations": cites})
                        case Withheld():
                            yield _sse("withheld", {"count": len(result.withheld)})
                        case Refusal(reason):
                            yield _sse("refusal", {"reason": reason})
                        case Missing(text):
                            yield _sse("missing", {"text": text})
            except Exception:  # the response has started, so the status code is already sent
                yield _sse("error", {"message": "The answer model failed. Try again."})
                raise
            yield _sse("done", asdict(result.usage))

        return StreamingResponse(
            events(), media_type="text/event-stream", headers={"Cache-Control": "no-store"}
        )

    @app.get("/api/documents/{document_id}")
    async def document(document_id: str, pool: Pool, user_id: User) -> dict[str, Any]:
        async with as_user(pool, user_id) as conn:
            rows = await conn.execute(
                "SELECT title, url, version, updated_at FROM documents WHERE id = %s",
                (document_id,),
            )
            row = await rows.fetchone()
            if row is None:
                # Same reply for "does not exist" and "not yours", so ids cannot be probed.
                raise HTTPException(404, "not found")
            rows = await conn.execute(
                "SELECT id, heading, body FROM chunks WHERE document_id = %s ORDER BY ordinal",
                (document_id,),
            )
            sections = [
                {"chunk_id": r[0], "heading": r[1], "body": r[2]} for r in await rows.fetchall()
            ]
        return {
            "id": document_id,
            "title": row[0],
            "url": row[1],
            "version": row[2],
            "updated_at": row[3].isoformat(),
            "sections": sections,
        }

    @app.put("/api/documents/{document_id}")
    async def put_document(
        document_id: str, body: DocumentBody, pool: Pool, user_id: User
    ) -> dict[str, Any]:
        await require_editor(pool, user_id, document_id, set(body.groups))
        doc = SourceDocument(document_id, body.title, body.html, frozenset(body.groups), body.url)
        async with pool.connection() as conn:
            return asdict(await ingest(conn, [doc], encoder))

    @app.put("/api/documents/{document_id}/groups", status_code=204)
    async def put_groups(document_id: str, body: GroupsBody, pool: Pool, user_id: User) -> None:
        await require_editor(pool, user_id, document_id, set(body.groups))
        async with pool.connection() as conn:
            await set_groups(conn, document_id, body.groups)

    @app.delete("/api/documents/{document_id}", status_code=204)
    async def delete_document(document_id: str, pool: Pool, user_id: User) -> None:
        await require_editor(pool, user_id, document_id, None)
        async with pool.connection() as conn:
            await delete_documents(conn, [document_id])

    if settings.demo_logins:

        @app.get("/api/demo/users")
        async def demo_users(pool: Pool) -> list[dict[str, Any]]:
            async with pool.connection() as conn:
                rows = await conn.execute(
                    "SELECT u.id, u.name, u.is_editor, array_agg(g.name ORDER BY g.name) "
                    "FROM users u JOIN memberships m ON m.user_id = u.id "
                    "JOIN groups g ON g.id = m.group_id GROUP BY u.id ORDER BY count(*) DESC, u.id"
                )
                return [
                    {"id": r[0], "name": r[1], "is_editor": r[2], "groups": r[3]}
                    for r in await rows.fetchall()
                ]

        @app.post("/api/demo/login")
        async def demo_login(body: LoginBody, pool: Pool) -> dict[str, str]:
            async with pool.connection() as conn:
                await caller(conn, body.user_id)
            return {"token": auth.issue(body.user_id, secret)}

    web = Path("web/dist")
    if web.is_dir():
        app.mount("/", StaticFiles(directory=web, html=True))
    return app
