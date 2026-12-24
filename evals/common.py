"""Shared by the evaluation scripts: questions, paired statistics and result files."""

import json
import platform
import random
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

RESULTS = Path("results")
SEED = 7


@dataclass(frozen=True)
class Question:
    id: str
    text: str
    reference: str
    gold: tuple[str, ...]


def questions(path: Path) -> list[Question]:
    rows = [json.loads(line) for line in path.read_text("utf-8").splitlines() if line]
    return [
        Question(f"{path.stem}-{i:03d}", r["question"], r["answer"], tuple(r["article_ids"]))
        for i, r in enumerate(rows)
    ]


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def bootstrap(values: Sequence[float], rounds: int = 5000) -> tuple[float, float]:
    """95% percentile interval of the mean. Pass differences to get a paired interval."""
    rng = random.Random(SEED)
    n = len(values)
    means = sorted(mean(rng.choices(values, k=n)) for _ in range(rounds))
    return means[int(0.025 * rounds)], means[int(0.975 * rounds)]


def write(name: str, payload: dict[str, Any]) -> None:
    RESULTS.mkdir(exist_ok=True)
    body = {"machine": f"{platform.system()} {platform.machine()}", "seed": SEED, **payload}
    text = json.dumps(body, indent=2, ensure_ascii=False) + "\n"
    (RESULTS / name).write_text(text, "utf-8", newline="\n")
    print(f"wrote results/{name}")
