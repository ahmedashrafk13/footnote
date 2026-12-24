"""Connections. `as_user` is the only way request handlers reach documents."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from importlib.resources import files
from pathlib import Path
from typing import Any

import psycopg
from psycopg_pool import AsyncConnectionPool

Conn = psycopg.AsyncConnection[Any]
SCHEMA = files("footnote").joinpath("sql/schema.sql").read_text("utf-8")


def resolve_url(database_url: str) -> str:
    if database_url:
        return database_url
    try:
        import pixeltable_pgserver
    except ImportError as exc:
        raise SystemExit(
            "Set FOOTNOTE_DATABASE_URL, or `pip install -e .[localdb]` to use a local Postgres."
        ) from exc
    server = pixeltable_pgserver.get_server(Path(".localdb").absolute(), cleanup_mode="stop")
    return str(server.get_uri())


async def migrate(conn: Conn) -> None:
    await conn.execute(SCHEMA)
    await conn.commit()


@asynccontextmanager
async def as_user(pool: AsyncConnectionPool[Conn], user_id: str) -> AsyncIterator[Conn]:
    """A read-only transaction in which Postgres only shows what `user_id` may read.

    Both settings are transaction-local, so a pooled connection cannot carry one user's
    identity into the next request.
    """
    async with pool.connection() as conn, conn.transaction():
        await conn.execute("SET TRANSACTION READ ONLY")
        await conn.execute("SELECT set_config('footnote.user_id', %s, true)", (user_id,))
        await conn.execute("SET LOCAL ROLE footnote_app")
        yield conn
