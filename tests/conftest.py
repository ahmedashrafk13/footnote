import asyncio
import hashlib
import os
import re
import sys
import uuid
from collections.abc import AsyncIterator, Iterator, Sequence

import numpy as np
import psycopg
import pytest
from psycopg.conninfo import make_conninfo
from psycopg_pool import AsyncConnectionPool

from footnote.db import SCHEMA, resolve_url
from footnote.demo import seed_users

if sys.platform == "win32":  # psycopg's async mode needs a selector loop
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())


class WordEncoder:
    """Hashed bag of words: deterministic, and close texts really are close."""

    def __init__(self) -> None:
        self.embedded = 0

    def _vector(self, text: str) -> np.ndarray:
        vector = np.full(384, 1e-3, dtype=np.float32)
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            vector[int(hashlib.md5(word.encode()).hexdigest(), 16) % 384] += 1  # noqa: S324
        return vector / np.linalg.norm(vector)

    def passages(self, texts: Sequence[str]) -> list[np.ndarray]:
        self.embedded += len(texts)
        return [self._vector(t) for t in texts]

    def query(self, text: str) -> np.ndarray:
        return self._vector(text)

    def rerank(self, query: str, texts: Sequence[str]) -> list[float]:
        q = self._vector(query)
        return [float(q @ self._vector(t)) for t in texts]


@pytest.fixture
def encoder() -> WordEncoder:
    return WordEncoder()


@pytest.fixture(scope="session")
def database_url() -> Iterator[str]:
    """A throwaway database on the configured server, dropped afterwards."""
    base = resolve_url(os.environ.get("FOOTNOTE_DATABASE_URL", ""))
    name = f"footnote_test_{uuid.uuid4().hex[:8]}"
    with psycopg.connect(base, autocommit=True) as conn:
        conn.execute(f'CREATE DATABASE "{name}"')
    with psycopg.connect(make_conninfo(base, dbname=name)) as conn:
        conn.execute(SCHEMA)
    yield make_conninfo(base, dbname=name)
    with psycopg.connect(base, autocommit=True) as conn:
        conn.execute(f'DROP DATABASE "{name}" WITH (FORCE)')


@pytest.fixture
async def pool(database_url: str) -> AsyncIterator[AsyncConnectionPool]:
    async with AsyncConnectionPool(database_url, min_size=1, max_size=6, open=False) as pool:
        async with pool.connection() as conn:
            await conn.execute("TRUNCATE documents, users, groups RESTART IDENTITY CASCADE")
            await seed_users(conn)
        yield pool
