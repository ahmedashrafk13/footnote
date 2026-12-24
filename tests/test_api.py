import json
import time

import httpx
import jwt
import pytest

from footnote import auth
from footnote.api import create_app
from footnote.config import Settings
from footnote.models import ExtractiveModel

SECRET = "test-secret-that-is-long-enough-for-hs256"


@pytest.fixture
async def client(pool, database_url, encoder):
    settings = Settings(database_url=database_url, jwt_secret=SECRET, demo_logins=True)
    app = create_app(settings, encoder=encoder, model=ExtractiveModel())
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            yield client


def as_(user: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {auth.issue(user, SECRET)}"}


DOC = {
    "title": "Refund policy",
    "html": "<h2>Timing</h2><p>Refunds take five business days to arrive.</p>",
    "groups": ["payments"],
}


def events(text: str) -> list[tuple[str, dict]]:
    blocks = [b.split("\n", 1) for b in text.strip().split("\n\n")]
    return [(e.removeprefix("event: "), json.loads(d.removeprefix("data: "))) for e, d in blocks]


async def ask(client, user: str) -> list[tuple[str, dict]]:
    body = {"question": "How long do refunds take to arrive?"}
    response = await client.post("/api/ask", json=body, headers=as_(user))
    assert response.status_code == 200
    return events(response.text)


async def test_same_question_different_reader(client):
    assert (await client.put("/api/documents/r", json=DOC, headers=as_("amara"))).status_code == 200
    seen = await ask(client, "bilal")
    assert [e for e, _ in seen] == ["sources", "claim", "done"]
    assert seen[1][1]["citations"][0]["quote"] == "Refunds take five business days to arrive."

    blocked = await ask(client, "dana")
    assert [e for e, _ in blocked] == ["sources", "refusal", "done"]
    assert blocked[0][1]["sources"] == []
    assert (await client.get("/api/documents/r", headers=as_("bilal"))).status_code == 200
    hidden = await client.get("/api/documents/r", headers=as_("dana"))
    absent = await client.get("/api/documents/zzz", headers=as_("dana"))
    assert (hidden.status_code, hidden.json()) == (absent.status_code, absent.json())


async def test_edit_reshare_and_delete_are_visible_at_once(client):
    await client.put("/api/documents/r", json=DOC, headers=as_("amara"))
    edited = DOC | {"html": "<h2>Timing</h2><p>Refunds take nine business days to arrive.</p>"}
    await client.put("/api/documents/r", json=edited, headers=as_("amara"))
    assert "nine" in (await ask(client, "bilal"))[1][1]["text"]
    path = "/api/documents/r/groups"
    await client.put(path, json={"groups": ["marketing"]}, headers=as_("amara"))
    assert (await ask(client, "bilal"))[1][0] == "refusal"
    assert (await client.delete("/api/documents/r", headers=as_("amara"))).status_code == 204
    assert (await ask(client, "amara"))[1][0] == "refusal"


async def test_writes_need_the_editor_role(client):
    for user in ("bilal", "dana"):
        response = await client.put("/api/documents/x", json=DOC, headers=as_(user))
        assert response.status_code == 403
        assert (await client.delete("/api/documents/x", headers=as_(user))).status_code == 403


async def test_editor_cannot_share_outside_or_touch_unreadable(client, pool):
    await client.put("/api/documents/r", json=DOC, headers=as_("amara"))
    async with pool.connection() as conn:
        await conn.execute("UPDATE users SET is_editor = true WHERE id = 'dana'")
    outside = await client.put("/api/documents/new", json=DOC, headers=as_("dana"))
    assert outside.status_code == 403
    take = DOC | {"groups": ["everyone"]}
    assert (await client.put("/api/documents/r", json=take, headers=as_("dana"))).status_code == 404
    assert (await client.delete("/api/documents/r", headers=as_("dana"))).status_code == 404


async def test_bad_tokens_are_rejected(client):
    now = int(time.time())
    good = {"sub": "amara", "aud": auth.AUDIENCE, "exp": now + 60}
    bad = [
        jwt.encode(good, "some-other-secret-of-sufficient-length", algorithm="HS256"),
        jwt.encode(good | {"exp": now - 1}, SECRET, algorithm="HS256"),
        jwt.encode(good | {"aud": "another-service"}, SECRET, algorithm="HS256"),
        jwt.encode({"sub": "amara", "aud": auth.AUDIENCE}, SECRET, algorithm="HS256"),
        jwt.encode(good, "", algorithm="none"),
        "",
    ]
    for token in bad:
        response = await client.get("/api/me", headers={"Authorization": f"Bearer {token}"})
        assert response.status_code == 401


async def test_demo_login_is_off_unless_enabled(pool, database_url, encoder):
    settings = Settings(database_url=database_url, jwt_secret=SECRET, demo_logins=False)
    app = create_app(settings, encoder=encoder, model=ExtractiveModel())
    paths = {getattr(r, "path", "") for r in app.routes}
    assert not any(p.startswith("/api/demo") for p in paths)
