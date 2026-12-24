"""Black-box check of a running server: same question, two readers, two outcomes.

python -m evals.smoke http://localhost:8080
"""

import json
import sys
import urllib.error
import urllib.request
from typing import Any

BASE = sys.argv[1]
QUESTION = (
    "Can I start accepting payments on my site while my Wix Payments account is still under "
    "verification?"
)


def call(path: str, body: dict[str, Any] | None = None, token: str = "") -> str:
    request = urllib.request.Request(  # noqa: S310 - the caller chooses the server
        BASE + path,
        data=json.dumps(body).encode() if body else None,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {token}"},
    )
    with urllib.request.urlopen(request, timeout=60) as response:  # noqa: S310
        return str(response.read().decode())


def ask(user: str) -> tuple[list[dict[str, Any]], list[str]]:
    token = json.loads(call("/api/demo/login", {"user_id": user}))["token"]
    blocks = call("/api/ask", {"question": QUESTION}, token).strip().split("\n\n")
    events = [block.split("\n")[0].removeprefix("event: ") for block in blocks]
    sources = json.loads(blocks[0].split("\n")[1].removeprefix("data: "))["sources"]
    return sources, events


if __name__ == "__main__":
    allowed, events = ask("bilal")
    urls = {s["url"] for s in allowed}
    print("bilal:", len(allowed), "sources,", events)
    assert "claim" in events, "a permitted reader should get an answer"
    denied, events = ask("dana")
    print("dana:", len(denied), "sources,", events)
    hidden = [s for s in allowed if s["url"] not in {d["url"] for d in denied}]
    assert hidden, "the two readers should not see the same sources"
    token = json.loads(call("/api/demo/login", {"user_id": "dana"}))["token"]
    for source in hidden:
        try:
            call(f"/api/documents/{source['document_id']}", token=token)
        except urllib.error.HTTPError as error:
            assert error.code == 404
        else:
            readable = {d["document_id"] for d in denied}
            assert source["document_id"] in readable or "payment" not in source["url"], source
    assert '<div id="root">' in call("/")
    print("ok")
