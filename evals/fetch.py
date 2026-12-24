"""Download the WixQA corpus and questions (MIT licence) at a pinned revision into data/."""

import urllib.request
from pathlib import Path

REVISION = "d662dc42479c14e202eccd832f8c4b66a035c4cc"
BASE = f"https://huggingface.co/datasets/Wix/WixQA/resolve/{REVISION}"
FILES = {
    "corpus.jsonl": "wix_kb_corpus/wix_kb_corpus.jsonl",
    "expert.jsonl": "wixqa_expertwritten/test.jsonl",
    "simulated.jsonl": "wixqa_simulated/test.jsonl",
}

if __name__ == "__main__":
    Path("data").mkdir(exist_ok=True)
    for name, path in FILES.items():
        target = Path("data") / name
        if not target.exists():
            urllib.request.urlretrieve(f"{BASE}/{path}", target)  # noqa: S310 - fixed https URL
        print(f"{target}  {target.stat().st_size / 1e6:.1f} MB")
