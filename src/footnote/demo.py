"""Load the WixQA help-centre corpus (MIT licence) and give it a plausible set of permissions.

The articles are public in reality. The groups below are invented so that access control has
something to do; they are assigned by topic, the way a company would split its own handbook.
"""

import json
import re
from collections.abc import Iterator
from pathlib import Path

from footnote.db import Conn
from footnote.ingest import SourceDocument, ensure_groups

EVERYONE = "everyone"
_TOPICS = {
    "payments": "payment payments pos checkout billing invoice invoices refund refunds payout "
    "payouts tax chargeback chargebacks premium voucher vouchers",
    "commerce": "store stores product products order orders restaurants menu bookings hotels "
    "events shipping inventory",
    "developers": "velo cms studio blocks code api collection collections dns records",
    "marketing": "seo email ads campaign campaigns analytics google facebook instagram social",
}
_WORDS = {group: frozenset(words.split()) for group, words in _TOPICS.items()}
ROADMAP = "roadmap"
GROUPS = (EVERYONE, *_WORDS, ROADMAP)

USERS = {
    "amara": ("Amara Okafor", True, GROUPS),
    "bilal": ("Bilal Siddiqui", False, (EVERYONE, "payments")),
    "chen": ("Chen Wei", False, (EVERYONE, "developers", ROADMAP)),
    "dana": ("Dana Kovac", False, (EVERYONE,)),
}


def group_for(slug: str, article_type: str) -> str:
    if article_type != "article":
        return ROADMAP
    words = set(re.split(r"[^a-z0-9]+", slug.lower()))
    return next((g for g, topic in _WORDS.items() if words & topic), EVERYONE)


def read_corpus(path: Path) -> Iterator[SourceDocument]:
    with path.open(encoding="utf-8") as lines:
        for line in lines:
            row = json.loads(line)
            group = group_for(row["url"].rsplit("/", 1)[-1], row["article_type"])
            yield SourceDocument(
                row["id"], row["title"], row["html_content"], frozenset({group}), row["url"]
            )


async def seed_users(conn: Conn) -> None:
    async with conn.transaction():
        groups = await ensure_groups(conn, GROUPS)
        for user_id, (name, is_editor, member_of) in USERS.items():
            await conn.execute(
                "INSERT INTO users (id, name, is_editor) VALUES (%s, %s, %s) "
                "ON CONFLICT (id) DO UPDATE SET name = EXCLUDED.name, "
                "is_editor = EXCLUDED.is_editor",
                (user_id, name, is_editor),
            )
            await conn.execute("DELETE FROM memberships WHERE user_id = %s", (user_id,))
            await conn.execute(
                "INSERT INTO memberships SELECT %s, unnest(%s::int[])",
                (user_id, [groups[g] for g in member_of]),
            )
