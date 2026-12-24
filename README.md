# Footnote

[![ci](https://github.com/ahmedashrafk13/footnote/actions/workflows/ci.yml/badge.svg)](https://github.com/ahmedashrafk13/footnote/actions/workflows/ci.yml)

Ask a question about a company's documents and get an answer in which every sentence carries a
quote from its source. Two things are enforced by code, not by asking the model nicely:

- **You only get answers from documents you may open.** Postgres applies the permissions to every
  query, so a forgotten filter in the application cannot leak a document.
- **A sentence without a real quote is never shown.** The model must copy the words that support each
  sentence. The server looks them up in the source and holds back any sentence whose quote is not
  there.

**[Try the demo](https://ahmedashrafk13.github.io/footnote/)**: ask a question, then switch the
reader and watch the answer change. It replays recorded answers, so it needs no key.

| A reader with access | The same question, a reader without |
|---|---|
| ![An answer next to its source, with the quoted words highlighted](docs/answer.jpg) | ![No answer from these documents](docs/refusal.jpg) |

## Results

Measured on [WixQA](https://huggingface.co/datasets/Wix/WixQA): 6,221 help-centre articles in
33,706 chunks, with questions that real customers asked and support experts answered.

### Answers

200 questions, each asked twice: by a reader who may open the article an expert would use, and by one
who may not. gpt-4.1-mini writes the answers and gpt-6-sol compares them with the expert's.

| | Reader has access | Reader does not | Model alone, no documents |
|---|---:|---:|---:|
| Fully correct | 29% | 18% | 17% |
| Correct or partly correct | 79% | 61% | 58% |
| Wrong | 20% | 35% | 42% |
| Restricted article retrieved | | 0 of 200 | |

- **Without access, the answers are about as good as the model's own knowledge.** The restricted
  article adds nothing, because it never reaches the model.
- **It should refuse more often.** Asked about something it cannot see, it usually answers from a
  related article instead (4% refusals). Those answers carry real quotes and are wrong a third of the
  time. The page cannot say "there is a document you may not open", since that is a leak too.
- **A real quote is not always enough.** 4% of drafted sentences were held back because the quote was
  not in the source. Of those shown, 81% are fully supported by their quote. The rest mostly add a
  detail the quote leaves out.
- **The graders disagree.** gpt-4.1-mini gives the same grade to 62% of the answers (κ = 0.39) and
  calls far fewer of them wrong. Trust the differences between columns more than the levels.

The prompt was changed after a first look at these results: the model now writes the quote before the
sentence and may add nothing to it. On separate development questions that raised supported sentences
from 65% to 79%, and probably costs some fully correct answers (−10 points for the reader with
access, −20 to 0).

### Finding the right article

200 expert-answered questions, reported once. Choices were made on a separate set of 200.

| Ranking | nDCG@10 | Recall@10 | p50 added |
|---|---:|---:|---:|
| Postgres `ts_rank` | 0.250 | 0.378 | |
| BM25, written in SQL | 0.442 | 0.649 | 123 ms |
| Vectors (bge-small) | 0.553 | 0.782 | 13 ms |
| BM25 + vectors | 0.551 | 0.802 | |
| Vectors, then reranker | 0.590 | 0.803 | |
| **BM25 + vectors, then reranker** | **0.591** | **0.824** | 437 ms |

- **Full-text search in Postgres is not BM25.** Replacing `ts_rank` added 0.192 nDCG (95% interval
  0.134 to 0.248).
- **The reranker helps only as a second opinion.** Its order alone was no better than the ranking it
  received (+0.008, −0.028 to 0.043). Fusing the two orders was (+0.040, 0.018 to 0.062).
- **Keyword search did not earn its place on these questions.** With the reranker, dropping BM25
  changes nDCG by 0.002 (−0.025 to 0.028). It stays because customers here describe problems in
  sentences, and I expect searches for an exact error code to behave differently. That is a belief,
  not a result.

### Permissions and vector search

A vector index finds the nearest neighbours first and applies permissions afterwards. For a reader
with narrow access, almost all of them are thrown away. Recall@10 against an exact search:

| Share of chunks the reader may see | Index alone | Index, iterative scan | p50 |
|---:|---:|---:|---:|
| 0.5% | **0.04** | 0.98 | 35 ms |
| 2% | 0.19 | 0.98 | 11 ms |
| 10% | 0.86 | 0.98 | 3 ms |
| 50% | 0.99 | 0.99 | 2 ms |
| 100% | 0.99 | 0.99 | 2 ms |

Row security also makes the query planner avoid the index and sort the whole table. Forcing the
index took vector search from 60 ms to 5 ms with the same ranking quality.

### Keeping up with edits

After editing 200 of the articles in a sample, 204 of 1,952 chunks were embedded again and the
update took 12 s, against 72 s for a rebuild. A change of permissions alone embeds nothing.

## Run it

```bash
git clone https://github.com/ahmedashrafk13/footnote && cd footnote
docker compose up --build        # then open http://localhost:8080
```

This loads 414 articles and answers by quoting the best-matching sentences, with no key. For written
answers, point it at any OpenAI-compatible endpoint first:

```bash
export FOOTNOTE_MODEL=gpt-4.1-mini FOOTNOTE_MODEL_BASE_URL=https://api.openai.com/v1 FOOTNOTE_MODEL_API_KEY=...
```

## How it works

```mermaid
flowchart LR
  ask[Question + signed token] --> api[API]
  api -->|"SET LOCAL ROLE, user id"| pg
  subgraph pg[Postgres 16 + pgvector]
    rls{{Row-level security}} --> bm25[BM25 over postings]
    rls --> hnsw[HNSW, iterative scan]
  end
  bm25 --> fuse[Rank fusion]
  hnsw --> fuse --> rerank[Cross-encoder, fused again]
  rerank --> model[Language model:<br/>one JSON claim per line]
  model --> check{Quote in<br/>the source?}
  check -->|yes| show[Streamed sentence]
  check -->|no| hold[Held back, counted]
```

## Design decisions

**Permissions live in the database.** The API connects as a role that owns nothing and has no way
around row security. A test generates random users, groups and documents and compares what each
person can retrieve with a separate model of the rules; another checks every table on its own. The
cost is that each query pays for the permission check.

**Scores do not leak either.** BM25 weighs a word by how many documents contain it. Counting over all
documents would let anyone detect a word in hidden documents by watching visible scores move, so the
count covers only what the reader can see. That count is why BM25 costs 123 ms.

**One JSON claim per line.** The server can check and release each sentence while the model is still
writing the next. The reader never sees text that is later taken back.

**Chunks are keyed by content.** An edit embeds only the paragraphs that changed.

**One database.** Vectors, keywords, documents and permissions commit in the same transaction. A
separate vector store would need its own copy of the permissions, and the two would drift.

## Checks

CI runs lint and strict types, 35 tests against a real Postgres on Python 3.11 and 3.13, a retrieval
gate on a 60-question subset that fails if quality drops, the web tests, and the whole stack from
`docker compose`. The numbers above come from the [eval workflow](.github/workflows/eval.yml) and
from `evals/answers.py`; raw files are in [results/](results).

## Limits

- **The permissions are invented.** WixQA is public, so the groups and readers were made up for the
  demo. The rules are tested; the access patterns are not real ones.
- **Grades come from models.** No person graded the answers, and whether a quote supports its sentence
  is also a model's judgement.
- Demo logins are for the demo only. Tokens are signed with a shared secret; a company would connect
  its identity provider.
- Each question stands alone. There is no conversation, no upload page and no connector to a real
  document store.
- Measured with one corpus, in English, with one user at a time.

Code is MIT. WixQA is by Wix, MIT licensed.
