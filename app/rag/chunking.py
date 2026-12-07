"""Markdown with YAML front matter, split into chunks that keep their heading path."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Any

import yaml

FRONT_MATTER = re.compile(r"\A---\s*\n(.*?)\n---\s*\n", re.DOTALL)
HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*$", re.MULTILINE)

MAX_WORDS = 450
# About 15% of a full chunk: the tail of one chunk starts the next one.
OVERLAP_WORDS = 60


@dataclass(slots=True)
class KnowledgeDocument:
    doc_id: str
    title: str
    version: str
    source_path: str
    effective_from: str | None
    active: bool
    body: str
    checksum: str


@dataclass(slots=True)
class Chunk:
    position: int
    heading_path: list[str]
    content: str

    @property
    def embedding_input(self) -> str:
        """Headings give the embedding the context the section was written in."""
        return "\n".join([*self.heading_path, self.content])


def word_count(text: str) -> int:
    return len(text.split())


def parse_document(raw: str, source_path: str) -> KnowledgeDocument:
    match = FRONT_MATTER.match(raw)
    if not match:
        raise ValueError(f"{source_path}: expected YAML front matter between --- lines")
    meta: dict[str, Any] = yaml.safe_load(match.group(1)) or {}
    for key in ("doc_id", "title", "version"):
        if not meta.get(key):
            raise ValueError(f"{source_path}: front matter is missing '{key}'")
    return KnowledgeDocument(
        doc_id=str(meta["doc_id"]),
        title=str(meta["title"]),
        version=str(meta["version"]),
        source_path=source_path,
        effective_from=str(meta["effective_from"]) if meta.get("effective_from") else None,
        active=bool(meta.get("active", True)),
        body=raw[match.end() :],
        checksum=hashlib.sha256(raw.encode("utf-8")).hexdigest(),
    )


def split_sections(body: str) -> list[tuple[list[str], str]]:
    """Return (heading path, text) for every section, including text before the first heading."""
    sections: list[tuple[list[str], str]] = []
    stack: list[tuple[int, str]] = []
    current: list[str] = []
    current_path: list[str] = []

    def flush() -> None:
        text = "\n".join(current).strip()
        if text:
            sections.append((list(current_path), text))
        current.clear()

    for line in body.splitlines():
        heading = HEADING.match(line)
        if heading:
            flush()
            level = len(heading.group(1))
            title = heading.group(2).strip()
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, title))
            current_path = [item[1] for item in stack]
        else:
            current.append(line)
    flush()
    return sections


def _pack(text: str) -> list[str]:
    """Split a long section into parts of at most MAX_WORDS, each starting with the tail
    of the previous one."""
    words = text.split()
    if len(words) <= MAX_WORDS:
        return [text]
    parts: list[str] = []
    start = 0
    while start < len(words):
        end = min(start + MAX_WORDS, len(words))
        parts.append(" ".join(words[start:end]))
        if end == len(words):
            break
        start = end - OVERLAP_WORDS
    return parts


def chunk_document(document: KnowledgeDocument) -> list[Chunk]:
    chunks: list[Chunk] = []
    for heading_path, text in split_sections(document.body):
        for part in _pack(text):
            chunks.append(Chunk(position=len(chunks), heading_path=heading_path, content=part))
    if not chunks:
        raise ValueError(f"{document.source_path}: document has no text")
    return chunks
