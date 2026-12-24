"""Are the answers right, are the quotes real support, and does a blocked reader get a refusal?

Needs an OpenAI-compatible endpoint (FOOTNOTE_MODEL, FOOTNOTE_MODEL_BASE_URL,
FOOTNOTE_MODEL_API_KEY). Grades come from a model, so a second, different model grades the same
answers and the agreement between the two is reported next to the scores.

    python -m evals.answers results/passages.jsonl
    python -m evals.answers results/passages-dev.jsonl --limit 120 --quick --out answers-dev.json
"""

import argparse
import asyncio
import hashlib
import json
from collections import Counter
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from pathlib import Path
from typing import Any

from openai import AsyncOpenAI

from evals.common import bootstrap, mean, write
from footnote.answer import SYSTEM_PROMPT, Answer, Usage, answer
from footnote.config import Settings
from footnote.models import ChatModel, user_prompt
from footnote.retrieval import Passage

CONCURRENCY = 3

GRADE = """\
Grade a support answer against the reference written by a support expert.
correct: gives the asker the same resolution as the reference, with no contradiction.
partial: compatible with the reference but misses something the asker needs to act.
wrong: contradicts the reference, or resolves a different problem.
Extra detail that does not contradict the reference is fine.
Reply with JSON: {"grade": "correct" | "partial" | "wrong"}"""

SUPPORT = """\
Does the quoted text, read on its own with its section heading, support the whole sentence?
yes: everything the sentence states is stated or directly implied.
no: the sentence adds, changes or generalises something.
Reply with JSON: {"supported": "yes" | "no"}"""


class Memo:
    """Finished calls on disk, so a run stopped by a rate limit resumes without paying twice."""

    def __init__(self, path: Path) -> None:
        rows = path.read_text("utf-8").splitlines() if path.exists() else []
        self._known: dict[str, Any] = dict(json.loads(row) for row in rows)
        path.parent.mkdir(exist_ok=True)
        self._file = path.open("a", encoding="utf-8", newline="\n")

    async def get(self, call: Callable[[], Awaitable[Any]], *key: str) -> Any:
        name = hashlib.sha256("\x00".join(key).encode()).hexdigest()
        if name not in self._known:
            self._known[name] = await call()
            self._file.write(json.dumps([name, self._known[name]], ensure_ascii=False) + "\n")
            self._file.flush()
        return self._known[name]


class Client:
    """Counts tokens per model so that the cost of a run is on record."""

    def __init__(self, client: AsyncOpenAI, memo: Memo) -> None:
        self._client = client
        self._memo = memo
        self._slots = asyncio.Semaphore(CONCURRENCY)
        self.tokens: Counter[str] = Counter()

    async def ask(self, model: str, system: str, user: str, *, as_json: bool = True) -> Any:
        extra: dict[str, Any] = (
            {"reasoning_effort": "none"} if model.startswith("gpt-6") else {"temperature": 0}
        )
        if as_json:
            extra["response_format"] = {"type": "json_object"}

        async def call() -> list[Any]:
            async with self._slots:
                reply = await self._client.chat.completions.create(
                    model=model,
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                    max_completion_tokens=500,
                    **extra,
                )
            assert reply.usage is not None
            content = reply.choices[0].message.content or ""
            return [content, reply.usage.prompt_tokens, reply.usage.completion_tokens]

        content, tokens_in, tokens_out = await self._memo.get(call, model, system, user)
        self.tokens[f"{model} input"] += tokens_in
        self.tokens[f"{model} output"] += tokens_out
        return json.loads(content) if as_json else content


def grading_input(row: dict[str, Any], text: str) -> str:
    return f"Question: {row['question']}\n\nReference: {row['reference']}\n\nAnswer: {text}"


def kappa(a: Sequence[str], b: Sequence[str]) -> float:
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b, strict=True)) / n
    ca, cb = Counter(a), Counter(b)
    expected = sum(ca[label] * cb[label] for label in ca) / n**2
    return (observed - expected) / (1 - expected) if expected < 1 else 1.0


def summary(values: Sequence[float]) -> dict[str, Any]:
    low, high = bootstrap(values)
    return {
        "mean": round(mean(values), 3),
        "ci95": [round(low, 3), round(high, 3)],
        "n": len(values),
    }


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("passages", type=Path)
    parser.add_argument("--judge", default="gpt-6-sol", help="grades the answers")
    parser.add_argument("--second-judge", default="gpt-4.1-mini")
    parser.add_argument("--support-judge", default="gpt-4.1-mini", help="checks each quote")
    parser.add_argument("--quick", action="store_true", help="skip the baseline and second judge")
    parser.add_argument("--out", default="answers.json")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    settings = Settings()
    memo = Memo(Path("data/answers-memo.jsonl"))
    openai = AsyncOpenAI(
        api_key=settings.model_api_key, base_url=settings.model_base_url, max_retries=30
    )
    client = Client(openai, memo)
    live = ChatModel(openai, settings.model, settings.reasoning_effort)
    slots = asyncio.Semaphore(CONCURRENCY)

    class Recorded:
        """The production model, with its raw output kept so that reruns replay it."""

        async def stream(
            self, question: str, passages: Sequence[Passage], usage: Usage
        ) -> AsyncIterator[str]:
            async def call() -> list[Any]:
                used = Usage()
                async with slots:
                    parts = [part async for part in live.stream(question, passages, used)]
                return ["".join(parts), used.input_tokens, used.output_tokens]

            prompt = user_prompt(question, passages)
            text, tokens_in, tokens_out = await memo.get(
                call, settings.model, SYSTEM_PROMPT, prompt
            )
            usage.input_tokens += tokens_in
            usage.output_tokens += tokens_out
            yield text

    model = Recorded()
    rows = [json.loads(line) for line in args.passages.read_text("utf-8").splitlines()]
    rows = rows[: args.limit]

    async def one(row: dict[str, Any]) -> dict[str, Any]:
        passages = [Passage(**p) for p in row["passages"]]
        result = Answer()
        async for _ in answer(model, row["question"], passages, result):
            pass
        client.tokens[f"{settings.model} input"] += result.usage.input_tokens
        client.tokens[f"{settings.model} output"] += result.usage.output_tokens
        text = " ".join(c.text for c in result.claims)
        out: dict[str, Any] = {
            "id": row["id"],
            "reader": row["reader"],
            "gold_retrieved": row["gold_retrieved"],
            "answer": text,
            "claims": [
                {"text": c.text, "quotes": [[q.source, q.quote] for q in c.citations]}
                for c in result.claims
            ],
            "withheld": result.withheld,
            "refusal": result.refusal,
        }
        if result.claims:
            out["grade"] = (await client.ask(args.judge, GRADE, grading_input(row, text)))["grade"]
            verdicts = await asyncio.gather(
                *(
                    client.ask(
                        args.support_judge,
                        SUPPORT,
                        "\n".join(
                            f"Heading: {passages[q.source - 1].heading}\nQuote: {q.quote}"
                            for q in c.citations
                        )
                        + f"\n\nSentence: {c.text}",
                    )
                    for c in result.claims
                )
            )
            out["supported"] = [v["supported"] == "yes" for v in verdicts]
        return out

    graded = await asyncio.gather(*(one(r) for r in rows))
    by_id = {(r["id"], r["reader"]): r for r in rows}

    async def closed_book(row: dict[str, Any]) -> str:
        system = "You are a Wix support agent. Answer in at most 6 sentences."
        text = await client.ask(settings.model, system, row["question"], as_json=False)
        grade = await client.ask(args.judge, GRADE, grading_input(row, text))
        return str(grade["grade"])

    allowed = [r for r in rows if r["reader"] == "permitted" and not args.quick]
    no_sources = await asyncio.gather(*(closed_book(r) for r in allowed))

    answered = [g for g in graded if g["claims"]]
    sample = [] if args.quick else answered
    second = await asyncio.gather(
        *(
            client.ask(
                args.second_judge, GRADE, grading_input(by_id[g["id"], g["reader"]], g["answer"])
            )
            for g in sample
        )
    )
    first_labels = [g["grade"] for g in sample]
    second_labels = [s["grade"] for s in second]
    agree = [float(a == b) for a, b in zip(first_labels, second_labels, strict=True)]

    readers: dict[str, Any] = {}
    for reader in ("permitted", "blocked"):
        mine = [g for g in graded if g["reader"] == reader]
        spoke = [g for g in mine if g["claims"]]
        sentences = [ok for g in spoke for ok in g["supported"]]
        written = sum(len(g["claims"]) + len(g["withheld"]) for g in mine)
        readers[reader] = {
            "refused": summary([float(not g["claims"]) for g in mine]),
            "correct": summary([float(g.get("grade") == "correct") for g in mine]),
            "correct_or_partial": summary(
                [float(g.get("grade") in ("correct", "partial")) for g in mine]
            ),
            "wrong": summary([float(g.get("grade") == "wrong") for g in mine]),
            "sentences_supported_by_quote": summary([float(s) for s in sentences]),
            "sentences_withheld": {
                "count": sum(len(g["withheld"]) for g in mine),
                "of": written,
            },
        }
    full: dict[str, Any] = {}
    if not args.quick:
        full = {
            "closed_book_correct": summary([float(g == "correct") for g in no_sources]),
            "closed_book_wrong": summary([float(g == "wrong") for g in no_sources]),
            "judge_agreement": {
                "second_judge": args.second_judge,
                "n": len(sample),
                "raw": round(mean(agree), 3),
                "kappa": round(kappa(first_labels, second_labels), 3),
                "first": Counter(first_labels),
                "second": Counter(second_labels),
            },
        }
    write(
        args.out,
        {
            "model": settings.model,
            "judge": args.judge,
            "support_judge": args.support_judge,
            "readers": readers,
            **full,
            "tokens": dict(client.tokens),
            "answers": graded,
        },
    )
    print(json.dumps(readers, indent=1), no_sources.count("correct"), client.tokens)


if __name__ == "__main__":
    asyncio.run(main())
