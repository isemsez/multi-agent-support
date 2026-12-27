"""Нарезка на чанки: front matter, пути заголовков, пределы размера с перекрытием."""

from __future__ import annotations

import pytest

from app.rag import chunking
from app.rag.chunking import chunk_document, parse_document, split_sections

DOC = """---
doc_id: refund_policy
title: Политика возврата
version: "2"
effective_from: 2026-06-01
active: true
---

# Политика возврата

Вводный абзац до первого раздела.

## Сроки возврата

Вернуть товар можно в течение 14 дней.

### Исключение

Брак принимается в течение 12 месяцев.

## Отмена заказа

Заказ можно отменить в обработке.
"""


def test_parse_document_reads_front_matter() -> None:
    document = parse_document(DOC, "refund_policy.md")

    assert document.doc_id == "refund_policy"
    assert document.title == "Политика возврата"
    assert document.version == "2"
    assert document.effective_from == "2026-06-01"
    assert document.active is True
    assert len(document.checksum) == 64
    assert not document.body.startswith("---")


@pytest.mark.parametrize(
    "raw",
    [
        "# No front matter\n\ntext\n",
        "---\ntitle: x\n---\nbody\n",
        "---\ndoc_id: a\nversion: 1\n---\n",
    ],
)
def test_parse_document_requires_doc_id_title_and_version(raw: str) -> None:
    with pytest.raises(ValueError):
        parse_document(raw, "doc.md")


def test_active_defaults_to_true() -> None:
    document = parse_document("---\ndoc_id: a\ntitle: t\nversion: 1\n---\nТекст\n", "doc.md")
    assert document.active is True


def test_split_sections_tracks_nested_headings() -> None:
    document = parse_document(DOC, "doc.md")
    sections = split_sections(document.body)

    assert [path for path, _ in sections] == [
        ["Политика возврата"],
        ["Политика возврата", "Сроки возврата"],
        ["Политика возврата", "Сроки возврата", "Исключение"],
        ["Политика возврата", "Отмена заказа"],
    ]
    assert "14 дней" in sections[1][1]


def test_chunk_positions_are_sequential_and_context_is_prefixed() -> None:
    chunks = chunk_document(parse_document(DOC, "doc.md"))

    assert [chunk.position for chunk in chunks] == list(range(4))
    assert chunks[2].embedding_input.startswith("Политика возврата\nСроки возврата\nИсключение")
    assert all(chunk.content for chunk in chunks)


def test_long_section_is_split_with_overlap(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(chunking, "MAX_WORDS", 20)
    monkeypatch.setattr(chunking, "OVERLAP_WORDS", 4)
    words = [f"word{index}" for index in range(50)]
    parts = chunking._pack(" ".join(words))

    assert [len(part.split()) for part in parts] == [20, 20, 18]
    # Следующая часть начинается с хвоста предыдущей.
    assert parts[1].split()[:4] == parts[0].split()[-4:]
    assert parts[-1].split()[-1] == "word49"


def test_empty_document_is_rejected() -> None:
    document = parse_document("---\ndoc_id: a\ntitle: t\nversion: 1\n---\n\n", "doc.md")
    with pytest.raises(ValueError):
        chunk_document(document)
