"""HTML to heading-aware chunks."""

import hashlib
import re
from dataclasses import dataclass

from bs4 import BeautifulSoup, Tag
from bs4.element import NavigableString

TARGET_WORDS = 180
MAX_WORDS = 260

_BLOCKS = {"p", "div", "li", "tr", "pre", "blockquote", "section", "article", "table", "ul", "ol"}
_HEADINGS = {"h1", "h2", "h3", "h4", "h5", "h6"}
_SKIP = {"script", "style", "img", "svg", "iframe", "noscript"}
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class Chunk:
    heading: str
    body: str

    @property
    def hash(self) -> str:
        return hashlib.sha256(f"{self.heading}\x00{self.body}".encode()).hexdigest()


def clean(text: str) -> str:
    text = text.replace("�", " ").replace("\u200b", "")
    return re.sub(r"\s+", " ", text).strip()


def _blocks(html: str) -> list[tuple[str, str]]:
    """Flatten HTML into (kind, text) pairs where kind is 'heading' or 'text'."""
    out: list[tuple[str, str]] = []
    buffer: list[str] = []

    def flush(kind: str = "text") -> None:
        text = clean("".join(buffer))
        buffer.clear()
        if text:
            out.append((kind, text))

    def walk(node: Tag) -> None:
        for child in node.children:
            if isinstance(child, NavigableString):
                buffer.append(str(child))
            elif isinstance(child, Tag) and child.name not in _SKIP:
                if child.name in _HEADINGS:
                    flush()
                    walk(child)
                    flush("heading")
                elif child.name in _BLOCKS:
                    flush()
                    walk(child)
                    flush()
                elif child.name == "br":
                    flush()
                elif child.name in {"td", "th"}:
                    walk(child)
                    buffer.append(" | ")
                else:
                    walk(child)

    walk(BeautifulSoup(html, "lxml"))
    flush()
    return out


def _split_long(text: str) -> list[str]:
    """Break an oversized block at sentence ends, or by word count if it has none."""
    if len(text.split()) <= MAX_WORDS:
        return [text]
    parts: list[str] = []
    current: list[str] = []
    for sentence in _SENTENCE_END.split(text):
        words = sentence.split()
        if current and len(current) + len(words) > TARGET_WORDS:
            parts.append(" ".join(current))
            current = []
        current.extend(words)
        while len(current) > MAX_WORDS:
            parts.append(" ".join(current[:MAX_WORDS]))
            current = current[MAX_WORDS:]
    if current:
        parts.append(" ".join(current))
    return parts


def chunk_html(title: str, html: str) -> list[Chunk]:
    """Chunks never cross a heading, because the heading is what gives a step its meaning."""
    chunks: list[Chunk] = []
    heading = title
    current: list[str] = []
    size = 0

    def flush() -> None:
        nonlocal size
        if current:
            chunks.append(Chunk(heading, "\n".join(current)))
            current.clear()
            size = 0

    for kind, text in _blocks(html):
        if kind == "heading":
            flush()
            heading = title if text == title else f"{title} > {text}"
            continue
        for part in _split_long(text):
            words = len(part.split())
            if size and size + words > MAX_WORDS:
                flush()
            current.append(part)
            size += words
            if size >= TARGET_WORDS:
                flush()
    flush()
    return chunks or [Chunk(title, title)]
