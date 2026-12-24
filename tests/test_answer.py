import json

from hypothesis import given
from hypothesis import strategies as st

from footnote.answer import Answer, Claim, Refusal, Withheld, answer, check_line, normalise
from footnote.models import ExtractiveModel
from footnote.retrieval import Passage

BODY = "Refunds take 5–10 business days.\nPartial refunds aren't available for gift cards."


def passage(body: str = BODY, number: int = 1) -> Passage:
    return Passage(number, f"d{number}", "Refunds", "", "Refunds > Timing", body)


def line(text: str, quote: str, source: int = 1) -> str:
    return json.dumps({"text": text, "cites": [{"source": source, "quote": quote}]})


class Scripted:
    def __init__(self, text: str, size: int = 7) -> None:
        self.text, self.size = text, size

    async def stream(self, question, passages, usage):
        for i in range(0, len(self.text), self.size):
            yield self.text[i : i + self.size]


async def run(text: str, passages=None, size: int = 7) -> tuple[list, Answer]:
    result = Answer()
    passages = [passage()] if passages is None else passages
    return [e async for e in answer(Scripted(text, size), "q", passages, result)], result


async def test_invented_quote_is_withheld_and_real_one_released():
    events, result = await run(
        line("Refunds take up to ten days.", "Refunds take 5-10 business days")
        + "\n"
        + line("Refunds are instant.", "refunds are processed instantly")
    )
    assert [type(e) for e in events] == [Claim, Withheld]
    assert result.withheld == ["Refunds are instant."]


async def test_answer_with_no_verifiable_sentence_becomes_a_refusal():
    events, result = await run(line("Refunds are instant.", "refunds are processed instantly"))
    assert isinstance(events[-1], Refusal)
    assert result.claims == []


async def test_no_passages_refuses_without_calling_the_model():
    class Exploding:
        def stream(self, *_):
            raise AssertionError("model must not be called")

    result = Answer()
    events = [e async for e in answer(Exploding(), "q", [], result)]
    assert [type(e) for e in events] == [Refusal]


def test_quote_credited_to_the_wrong_source_is_reattributed():
    sources = [normalise("nothing relevant here"), normalise(BODY)]
    event = check_line(line("x", "aren’t available for gift cards", source=1), sources)
    assert isinstance(event, Claim)
    assert event.citations[0].source == 2


def test_altered_number_and_partial_word_do_not_match():
    sources = [normalise("The fee is 25 percent of the order total")]
    assert isinstance(check_line(line("x", "The fee is 2"), sources), Withheld)
    assert isinstance(check_line(line("x", "The fee is 5 percent of the order"), sources), Withheld)
    assert isinstance(check_line(line("x", "fee"), sources), Withheld), "too short to mean much"


def test_malformed_model_output_never_raises_or_becomes_a_claim():
    for bad in ('{"text": 5}', '{"text": "a", "cites": "x"}', '{"text": "a"', "[]", "```", "hi"):
        assert not isinstance(check_line(bad, [normalise(BODY)]), Claim)


@given(st.text(max_size=200), st.text(max_size=80), st.integers(-3, 5))
def test_every_released_quote_occurs_in_its_source(body, quote, source):
    sources = [normalise(body), normalise(BODY)]
    event = check_line(line("claim", quote, source), sources)
    if isinstance(event, Claim):
        for c in event.citations:
            assert normalise(c.quote).strip(" .…") in sources[c.source - 1]


@given(st.integers(1, 60))
async def test_result_does_not_depend_on_how_the_stream_is_cut(size):
    text = line("a b", "Refunds take 5-10 business days") + "\n" + line("c", "made up words here")
    events, _ = await run(text, size=size)
    assert [type(e) for e in events] == [Claim, Withheld]


async def test_extractive_model_quotes_verifiably_and_refuses_off_topic():
    result = Answer()
    _ = [e async for e in answer(ExtractiveModel(), "how long are refunds", [passage()], result)]
    assert result.claims and not result.withheld
    result = Answer()
    _ = [e async for e in answer(ExtractiveModel(), "capital of France", [passage()], result)]
    assert result.refusal
