import asyncio

import pytest

from footnote.chunking import MAX_WORDS, chunk_html
from footnote.db import as_user
from footnote.ingest import SourceDocument, ingest
from footnote.retrieval import bm25, load

SECTION = "<h2>{}</h2><p>{}</p>"


def page(*sections: tuple[str, str], id: str = "d", groups=("everyone",)) -> SourceDocument:
    return SourceDocument(
        id, "Refund guide", "".join(SECTION.format(*s) for s in sections), frozenset(groups)
    )


async def chunks(pool) -> list[tuple[int, int, str]]:
    async with pool.connection() as conn:
        rows = await conn.execute("SELECT id, ordinal, heading FROM chunks ORDER BY ordinal")
        return await rows.fetchall()


async def test_editing_one_section_embeds_one_chunk(pool, encoder):
    sections = [(f"Part {i}", f"Body number {i} text") for i in range(10)]
    async with pool.connection() as conn:
        await ingest(conn, [page(*sections)], encoder)
        assert encoder.embedded == 10
        sections[4] = ("Part 4", "Completely rewritten paragraph")
        report = await ingest(conn, [page(*sections)], encoder)
    assert (report.chunks_embedded, report.chunks_reused, report.chunks_deleted) == (1, 9, 1)
    assert encoder.embedded == 11
    async with as_user(pool, "dana") as conn:
        assert await bm25(conn, "rewritten")
        found = await load(conn, await bm25(conn, "number"))
        assert len(found) == 9, "the replaced text must be gone from the keyword index"


async def test_reordering_sections_embeds_nothing_and_keeps_order(pool, encoder):
    sections = [("One", "alpha text"), ("Two", "beta text"), ("Three", "gamma text")]
    async with pool.connection() as conn:
        await ingest(conn, [page(*sections)], encoder)
        report = await ingest(conn, [page(*reversed(sections))], encoder)
    assert report.chunks_embedded == 0
    assert [h for _, _, h in await chunks(pool)] == [
        "Refund guide > Three",
        "Refund guide > Two",
        "Refund guide > One",
    ]


async def test_unchanged_and_permission_only_changes_do_no_model_work(pool, encoder):
    async with pool.connection() as conn:
        await ingest(conn, [page(("A", "alpha text"))], encoder)
        assert (await ingest(conn, [page(("A", "alpha text"))], encoder)).unchanged == 1
        report = await ingest(conn, [page(("A", "alpha text"), groups=("payments",))], encoder)
    assert report.acl_only == 1
    assert encoder.embedded == 1
    async with as_user(pool, "dana") as conn:
        assert await bm25(conn, "alpha") == []
    async with as_user(pool, "bilal") as conn:
        assert len(await bm25(conn, "alpha")) == 1


async def test_failed_embedding_leaves_the_old_version_in_place(pool, encoder):
    async with pool.connection() as conn:
        await ingest(conn, [page(("A", "alpha text"))], encoder)

    class Broken(type(encoder)):
        def passages(self, texts):
            raise RuntimeError("model crashed")

    with pytest.raises(RuntimeError):
        async with pool.connection() as conn:
            await ingest(conn, [page(("A", "omega text"))], Broken())
    async with as_user(pool, "dana") as conn:
        assert await bm25(conn, "alpha")
        assert not await bm25(conn, "omega")


async def test_concurrent_writers_do_not_duplicate_chunks(pool, encoder):
    async def write(body: str) -> None:
        async with pool.connection() as conn:
            await ingest(conn, [page(("A", body), ("B", "shared text"))], encoder)

    await asyncio.gather(*(write(f"version {i} text") for i in range(5)))
    assert [o for _, o, _ in await chunks(pool)] == [0, 1]


async def test_document_without_groups_is_rejected(pool, encoder):
    async with pool.connection() as conn:
        with pytest.raises(ValueError, match="at least one group"):
            await ingest(conn, [page(("A", "text"), groups=())], encoder)


def test_chunks_follow_headings_and_respect_the_size_limit():
    long = " ".join(f"word{i}" for i in range(900))
    html = f"<h2>Setup</h2><ol><li>First step</li><li>Second step</li></ol><h2>Limits</h2>{long}"
    out = chunk_html("Guide", html)
    assert out[0].heading == "Guide > Setup"
    assert out[0].body == "First step\nSecond step"
    assert all(len(c.body.split()) <= MAX_WORDS for c in out)
    assert " ".join(c.body for c in out[1:]).split() == long.split(), "no words lost"
