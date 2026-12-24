"""Are the answers right, are the quotes real support, and does a blocked reader get a refusal?

Needs an OpenAI-compatible endpoint (FOOTNOTE_MODEL, FOOTNOTE_MODEL_BASE_URL,
FOOTNOTE_MODEL_API_KEY). Grades come from a model, so a second, different model regrades a
sample and the agreement between the two is reported next to the scores.

    python -m evals.answers results/passages.jsonl --judge gpt-4.1-mini
"""

import argparse
import asyncio
import json
import random
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from openai import AsyncOpenAI

from evals.common import SEED, bootstrap, mean, write
from footnote.answer import Answer, answer
from footnote.config import Settings
from footnote.models import build_model
from footnote.retrieval import Passage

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


class Client:
    """Counts tokens per model so that the cost of a run is on record."""

    def __init__(self, client: AsyncOpenAI) -> None:
        self._client = client
        self._slots = asyncio.Semaphore(8)
        self.tokens: Counter[str] = Counter()

    async def ask(self, model: str, system: str, user: str, *, as_json: bool = True) -> Any:
        extra: dict[str, Any] = (
            {"reasoning_effort": "none"} if model.startswith("gpt-6") else {"temperature": 0}
        )
        if as_json:
            extra["response_format"] = {"type": "json_object"}
        async with self._slots:
            reply = await self._client.chat.completions.create(
                model=model,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                max_completion_tokens=500,
                **extra,
            )
        assert reply.usage is not None
        self.tokens[f"{model} input"] += reply.usage.prompt_tokens
        self.tokens[f"{model} output"] += reply.usage.completion_tokens
        content = reply.choices[0].message.content or ""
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
    parser.add_argument("--judge", default="gpt-4.1-mini")
    parser.add_argument("--second-judge", default="gpt-6-sol")
    parser.add_argument("--second-sample", type=int, default=60)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    settings = Settings()
    model = build_model(settings)
    client = Client(
        AsyncOpenAI(api_key=settings.model_api_key, base_url=settings.model_base_url, max_retries=6)
    )
    rows = [json.loads(line) for line in args.passages.read_text("utf-8").splitlines()]
    rows = rows[: args.limit]
    slots = asyncio.Semaphore(8)

    async def one(row: dict[str, Any]) -> dict[str, Any]:
        passages = [Passage(**p) for p in row["passages"]]
        result = Answer()
        async with slots:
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
                        args.judge,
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

    allowed = [r for r in rows if r["reader"] == "permitted"]
    no_sources = await asyncio.gather(*(closed_book(r) for r in allowed))

    answered = [g for g in graded if g["claims"]]
    sample = random.Random(SEED).sample(answered, min(args.second_sample, len(answered)))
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
    write(
        "answers.json",
        {
            "model": settings.model,
            "judge": args.judge,
            "readers": readers,
            "closed_book_correct": summary([float(g == "correct") for g in no_sources]),
            "closed_book_wrong": summary([float(g == "wrong") for g in no_sources]),
            "judge_agreement": {
                "second_judge": args.second_judge,
                "n": len(sample),
                "raw": round(
                    mean([float(a == b) for a, b in zip(first_labels, second_labels, strict=True)]),
                    3,
                ),
                "kappa": round(kappa(first_labels, second_labels), 3),
                "first": Counter(first_labels),
                "second": Counter(second_labels),
            },
            "tokens": dict(client.tokens),
            "answers": graded,
        },
    )
    print(json.dumps(readers, indent=1), no_sources.count("correct"), client.tokens)


if __name__ == "__main__":
    asyncio.run(main())
