"""Incremental ingestion: only chunks whose text changed are embedded again."""

import hashlib
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

from footnote.chunking import Chunk, chunk_html, clean
from footnote.db import Conn
from footnote.embeddings import Encoder


@dataclass(frozen=True)
class SourceDocument:
    id: str
    title: str
    html: str
    groups: frozenset[str]
    url: str = ""

    @property
    def content_hash(self) -> str:
        return hashlib.sha256(f"{self.title}\x00{self.url}\x00{self.html}".encode()).hexdigest()


@dataclass
class IngestReport:
    created: int = 0
    updated: int = 0
    acl_only: int = 0
    unchanged: int = 0
    chunks_embedded: int = 0
    chunks_reused: int = 0
    chunks_deleted: int = 0
    changed_ids: list[str] = field(default_factory=list)


async def ensure_groups(conn: Conn, names: Iterable[str]) -> dict[str, int]:
    wanted = sorted(set(names))
    await conn.execute(
        "INSERT INTO groups (name) SELECT unnest(%s::text[]) ON CONFLICT DO NOTHING", (wanted,)
    )
    rows = await conn.execute("SELECT name, id FROM groups WHERE name = ANY(%s)", (wanted,))
    return dict(await rows.fetchall())


async def ingest(conn: Conn, docs: Sequence[SourceDocument], encoder: Encoder) -> IngestReport:
    """Apply one batch atomically: readers see all of it or none of it."""
    if len({d.id for d in docs}) != len(docs):
        raise ValueError("a batch must not contain the same document twice")
    if any(not d.groups for d in docs):
        raise ValueError("every document needs at least one group; refusing to guess who may read")

    report = IngestReport()
    async with conn.transaction():
        ids = [d.id for d in docs]
        # Serialises writers per document, including two that both think it is new.
        # Sorted, so that two overlapping batches cannot deadlock.
        await conn.execute(
            "SELECT pg_advisory_xact_lock(hashtextextended(id, 0)) "
            "FROM (SELECT unnest(%s::text[]) AS id ORDER BY 1) s",
            (ids,),
        )
        groups = await ensure_groups(conn, (g for d in docs for g in d.groups))
        rows = await conn.execute(
            "SELECT id, content_hash, acl FROM documents WHERE id = ANY(%s)", (ids,)
        )
        known = {r[0]: (r[1], set(r[2])) for r in await rows.fetchall()}

        changed: list[SourceDocument] = []
        for doc in docs:
            acl = sorted(groups[g] for g in doc.groups)
            old = known.get(doc.id)
            if old is None:
                report.created += 1
            elif old[0] != doc.content_hash:
                report.updated += 1
            elif old[1] != set(acl):
                report.acl_only += 1
                await conn.execute("UPDATE documents SET acl = %s WHERE id = %s", (acl, doc.id))
                continue
            else:
                report.unchanged += 1
                continue
            changed.append(doc)
            await conn.execute(
                "INSERT INTO documents (id, title, url, acl, content_hash) "
                "VALUES (%s, %s, %s, %s, %s) ON CONFLICT (id) DO UPDATE SET "
                "title = EXCLUDED.title, url = EXCLUDED.url, acl = EXCLUDED.acl, "
                "content_hash = EXCLUDED.content_hash, version = documents.version + 1, "
                "updated_at = now()",
                (doc.id, clean(doc.title), doc.url, acl, doc.content_hash),
            )
        report.changed_ids = [d.id for d in changed]
        await _replace_chunks(conn, changed, encoder, report)
    return report


async def _replace_chunks(
    conn: Conn, docs: Sequence[SourceDocument], encoder: Encoder, report: IngestReport
) -> None:
    if not docs:
        return
    rows = await conn.execute(
        "SELECT document_id, body_hash, id FROM chunks WHERE document_id = ANY(%s) ORDER BY id",
        ([d.id for d in docs],),
    )
    reusable: defaultdict[tuple[str, str], list[int]] = defaultdict(list)
    for document_id, body_hash, chunk_id in await rows.fetchall():
        reusable[document_id, body_hash].append(chunk_id)

    kept: list[tuple[int, int]] = []
    fresh: list[tuple[str, int, Chunk]] = []
    for doc in docs:
        for ordinal, chunk in enumerate(chunk_html(clean(doc.title), doc.html)):
            same = reusable[doc.id, chunk.hash]
            if same:
                kept.append((ordinal, same.pop(0)))
            else:
                fresh.append((doc.id, ordinal, chunk))
    stale = [chunk_id for left in reusable.values() for chunk_id in left]

    await conn.execute("DELETE FROM chunks WHERE id = ANY(%s)", (stale,))
    async with conn.cursor() as cur:
        await cur.executemany("UPDATE chunks SET ordinal = %s WHERE id = %s", kept)

    vectors = encoder.passages([f"{c.heading}\n{c.body}" for _, _, c in fresh]) if fresh else []
    new_ids: list[int] = []
    async with conn.cursor() as cur:
        for (document_id, ordinal, chunk), vector in zip(fresh, vectors, strict=True):
            # The ACL is filled in by a trigger from the parent document.
            await cur.execute(
                "INSERT INTO chunks (document_id, ordinal, heading, body, body_hash, n_terms, acl,"
                " embedding) VALUES (%s, %s, %s, %s, %s, 0, '{}', %s::vector) RETURNING id",
                (
                    document_id,
                    ordinal,
                    chunk.heading,
                    chunk.body,
                    chunk.hash,
                    "[" + ",".join(f"{x:.6g}" for x in vector) + "]",
                ),
            )
            row = await cur.fetchone()
            assert row is not None  # noqa: S101 - INSERT ... RETURNING yields one row
            new_ids.append(row[0])
    await conn.execute(
        "INSERT INTO postings (lexeme, chunk_id, tf) "
        "SELECT t.lexeme, c.id, cardinality(t.positions) FROM chunks c, "
        "unnest(to_tsvector('english', c.heading || ' ' || c.body)) t WHERE c.id = ANY(%s)",
        (new_ids,),
    )
    await conn.execute(
        "UPDATE chunks c SET n_terms = s.n FROM (SELECT chunk_id, sum(tf) AS n FROM postings "
        "WHERE chunk_id = ANY(%s) GROUP BY chunk_id) s WHERE c.id = s.chunk_id",
        (new_ids,),
    )
    counts = Counter(reused=len(kept), embedded=len(fresh), deleted=len(stale))
    report.chunks_reused += counts["reused"]
    report.chunks_embedded += counts["embedded"]
    report.chunks_deleted += counts["deleted"]


async def delete_documents(conn: Conn, ids: Sequence[str]) -> int:
    cur = await conn.execute("DELETE FROM documents WHERE id = ANY(%s)", (list(ids),))
    return cur.rowcount


async def set_groups(conn: Conn, document_id: str, groups: Iterable[str]) -> None:
    names = set(groups)
    if not names:
        raise ValueError("a document needs at least one group")
    async with conn.transaction():
        ids = await ensure_groups(conn, names)
        await conn.execute(
            "UPDATE documents SET acl = %s WHERE id = %s", (sorted(ids.values()), document_id)
        )
