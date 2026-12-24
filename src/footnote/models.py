"""Answer models: any OpenAI-compatible chat endpoint, or a keyless extractive baseline."""

import json
import re
from collections.abc import AsyncIterator, Sequence
from typing import Any

from openai import AsyncOpenAI

from footnote.answer import SYSTEM_PROMPT, AnswerModel, Usage
from footnote.config import Settings
from footnote.retrieval import Passage


def user_prompt(question: str, passages: Sequence[Passage]) -> str:
    sources = "\n\n".join(
        f'<source number="{i}" heading={json.dumps(p.heading, ensure_ascii=False)}>\n'
        f"{p.body}\n</source>"
        for i, p in enumerate(passages, start=1)
    )
    return f"{sources}\n\nQuestion: {question}"


class ChatModel:
    def __init__(self, client: AsyncOpenAI, model: str, reasoning_effort: str = "") -> None:
        self._client = client
        self._model = model
        self._extra: dict[str, Any] = (
            {"reasoning_effort": reasoning_effort} if reasoning_effort else {"temperature": 0}
        )

    async def stream(
        self, question: str, passages: Sequence[Passage], usage: Usage
    ) -> AsyncIterator[str]:
        response: Any = await self._client.chat.completions.create(
            model=self._model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt(question, passages)},
            ],
            max_completion_tokens=1200,
            stream=True,
            stream_options={"include_usage": True},
            **self._extra,
        )
        async for part in response:
            if part.usage:
                usage.input_tokens += part.usage.prompt_tokens
                usage.output_tokens += part.usage.completion_tokens
            if part.choices and part.choices[0].delta.content:
                yield part.choices[0].delta.content


_WORD = re.compile(r"[a-z0-9]+")
_STOP_TEXT = """
a an and are as at be but by can do does for from get how i if in is it me my of on or so that
the there this to was what when where which why will with you your
"""
_STOP = frozenset(_STOP_TEXT.split())


class ExtractiveModel:
    """Quotes the sentences that share the most words with the question. Needs no key."""

    async def stream(
        self, question: str, passages: Sequence[Passage], usage: Usage
    ) -> AsyncIterator[str]:
        wanted = set(_WORD.findall(question.lower())) - _STOP
        ranked: list[tuple[float, int, str]] = []
        for number, passage in enumerate(passages[:3], start=1):
            for sentence in re.split(r"(?<=[.!?])\s+|\n", passage.body):
                words = set(_WORD.findall(sentence.lower())) - _STOP
                if 4 <= len(sentence.split()) <= 40 and wanted & words:
                    overlap = len(wanted & words) / len(wanted)
                    ranked.append((overlap - 0.05 * number, number, sentence.strip()))
        ranked.sort(key=lambda r: (-r[0], r[1]))
        if not ranked or ranked[0][0] < 0.25:
            yield json.dumps({"refuse": "No passage shares enough with the question."}) + "\n"
            return
        for _, number, sentence in ranked[:2]:
            cite = {"source": number, "quote": sentence}
            yield json.dumps({"text": sentence, "cites": [cite]}) + "\n"


def build_model(settings: Settings) -> AnswerModel:
    if settings.model == "extractive":
        return ExtractiveModel()
    client = AsyncOpenAI(
        api_key=settings.model_api_key, base_url=settings.model_base_url or None, timeout=60
    )
    return ChatModel(client, settings.model, settings.reasoning_effort)
