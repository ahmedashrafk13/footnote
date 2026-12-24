"""The guarantee the project rests on: nothing from an unreadable document reaches a caller."""

import asyncio

import psycopg
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from footnote.db import as_user
from footnote.demo import GROUPS, USERS
from footnote.ingest import SourceDocument, delete_documents, ingest, set_groups
from footnote.retrieval import bm25, dense, retrieve

WORDS = ["refund", "invoice", "domain", "booking", "menu", "voucher", "theme", "gallery"]


def doc(id: str, text: str, *groups: str, title: str = "Guide") -> SourceDocument:
    return SourceDocument(id, title, f"<p>{text}</p>", frozenset(groups or {"everyone"}))


async def visible_ids(pool, user: str) -> set[str]:
    async with as_user(pool, user) as conn:
        rows = await conn.execute("SELECT id FROM documents")
        return {r[0] for r in await rows.fetchall()}


operations = st.lists(
    st.one_of(
        st.tuples(
            st.just("put"),
            st.integers(0, 5),
            st.lists(st.sampled_from(WORDS), min_size=3, max_size=8),
            st.sets(st.sampled_from(GROUPS), min_size=1, max_size=2),
        ),
        st.tuples(
            st.just("share"),
            st.integers(0, 5),
            st.just([]),
            st.sets(st.sampled_from(GROUPS), min_size=1, max_size=2),
        ),
        st.tuples(st.just("delete"), st.integers(0, 5), st.just([]), st.just(set())),
    ),
    min_size=1,
    max_size=12,
)


@settings(
    max_examples=25,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@given(ops=operations, question=st.lists(st.sampled_from(WORDS), min_size=1, max_size=3))
def test_no_read_path_leaks_under_any_history(ops, question, database_url, encoder):
    """Random edits, re-shares and deletes, checked against a model kept in Python."""

    async def scenario() -> None:
        from psycopg_pool import AsyncConnectionPool

        from footnote.demo import seed_users

        async with AsyncConnectionPool(database_url, min_size=1, max_size=2, open=False) as pool:
            async with pool.connection() as conn:
                await conn.execute("TRUNCATE documents CASCADE")
                await seed_users(conn)
            truth: dict[str, set[str]] = {}
            async with pool.connection() as conn:
                for kind, number, words, groups in ops:
                    key = f"d{number}"
                    if kind == "put":
                        await ingest(conn, [doc(key, " ".join(words), *groups)], encoder)
                        truth[key] = groups
                    elif kind == "share" and key in truth:
                        await set_groups(conn, key, groups)
                        truth[key] = groups
                    elif kind == "delete":
                        await delete_documents(conn, [key])
                        truth.pop(key, None)
            query = " ".join(question)
            for user, (_, _, member_of) in USERS.items():
                allowed = {k for k, groups in truth.items() if groups & set(member_of)}
                assert await visible_ids(pool, user) == allowed
                async with as_user(pool, user) as conn:
                    found = await retrieve(conn, encoder, query, k=50)
                    assert {p.document_id for p in found.passages} <= allowed
                    chunk_ids = await bm25(conn, query) + await dense(conn, encoder.query(query))
                async with pool.connection() as conn:  # owner connection sees everything
                    rows = await conn.execute(
                        "SELECT DISTINCT document_id FROM chunks WHERE id = ANY(%s)", (chunk_ids,)
                    )
                    assert {r[0] for r in await rows.fetchall()} <= allowed

    policy = asyncio.get_event_loop_policy()
    loop = (
        asyncio.SelectorEventLoop()
        if hasattr(asyncio, "WindowsSelectorEventLoopPolicy")
        else policy.new_event_loop()
    )
    try:
        loop.run_until_complete(scenario())
    finally:
        loop.close()


async def test_hidden_documents_do_not_move_visible_scores(pool, encoder):
    """Scores must not reveal that a word occurs in documents the caller cannot read."""
    async with pool.connection() as conn:
        await ingest(
            conn, [doc("a", "voucher rules explained"), doc("b", "domain rules explained")], encoder
        )

    async def scores() -> list[tuple[int, float]]:
        from footnote.retrieval import _BM25

        async with as_user(pool, "dana") as conn:
            rows = await conn.execute(_BM25, {"q": "voucher rules", "k": 10})
            return await rows.fetchall()

    before = await scores()
    async with pool.connection() as conn:
        secret = [doc(f"s{i}", "voucher voucher acquisition", "payments") for i in range(20)]
        await ingest(conn, secret, encoder)
    assert await scores() == before


async def test_revoking_membership_applies_to_the_next_query(pool, encoder):
    async with pool.connection() as conn:
        await ingest(conn, [doc("p", "refund window is thirty days", "payments")], encoder)
    assert await visible_ids(pool, "bilal") == {"p"}
    async with pool.connection() as conn:
        await conn.execute("DELETE FROM memberships WHERE user_id = 'bilal'")
    assert await visible_ids(pool, "bilal") == set()


async def test_identity_does_not_leak_between_pooled_connections(pool, encoder):
    async with pool.connection() as conn:
        await ingest(conn, [doc("p", "refund window", "payments")], encoder)

    async def check(user: str, expected: set[str]) -> None:
        for _ in range(15):
            assert await visible_ids(pool, user) == expected

    await asyncio.gather(check("bilal", {"p"}), check("dana", set()), check("amara", {"p"}))
    async with pool.connection() as conn:
        rows = await conn.execute("SELECT current_setting('footnote.user_id', true)")
        assert not (await rows.fetchone())[0]


@pytest.mark.parametrize(
    "statement",
    [
        "SELECT * FROM memberships",
        "SELECT * FROM users",
        "UPDATE documents SET acl = '{1}'",
        "INSERT INTO memberships VALUES ('dana', 2)",
    ],
)
async def test_app_role_cannot_read_or_change_permissions(pool, statement):
    with pytest.raises(psycopg.Error):
        async with as_user(pool, "dana") as conn:
            await conn.execute(statement)


async def test_unknown_or_missing_user_sees_nothing(pool, encoder):
    async with pool.connection() as conn:
        await ingest(conn, [doc("a", "public text")], encoder)
    assert await visible_ids(pool, "nobody") == set()
    assert await visible_ids(pool, "") == set()


async def test_narrow_reader_still_gets_a_full_page(pool, encoder):
    """400 closer but unreadable neighbours must not crowd out the readable ones."""
    async with pool.connection() as conn:
        near = [doc(f"n{i}", f"refund refund refund case {i}", "payments") for i in range(400)]
        far = [doc(f"f{i}", f"refund gallery theme menu item {i}") for i in range(12)]
        await ingest(conn, near + far, encoder)
        await conn.execute("ANALYZE chunks")
    async with as_user(pool, "dana") as conn:
        await conn.execute("SET LOCAL enable_seqscan = off")
        await conn.execute("SET LOCAL enable_sort = off")
        assert len(await dense(conn, encoder.query("refund"), k=10)) == 10


@pytest.mark.parametrize("table", ["documents", "chunks", "postings"])
async def test_every_table_is_protected_on_its_own(pool, encoder, table):
    """A future query that forgets to join a protected table must still see nothing."""
    async with pool.connection() as conn:
        await ingest(conn, [doc("p", "refund window", "payments")], encoder)
    async with as_user(pool, "dana") as conn:
        rows = await conn.execute(f"SELECT count(*) FROM {table}")  # noqa: S608
        assert await rows.fetchone() == (0,)
