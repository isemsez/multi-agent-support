"""Файлы промптов: front matter, выбор версии, переменные шаблона."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.prompts import PromptError, PromptRegistry

SAMPLE = """---
id: router.classify
version: 2
---
Ты маршрутизатор. Роли: {{ roles | join(", ") }}.
%%%
Обращение: {{ text }}
"""


def write(directory: Path, name: str, text: str) -> None:
    path = directory / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_render_fills_the_system_and_the_user_part(tmp_path: Path) -> None:
    write(tmp_path, "router/classify.v2.md", SAMPLE)

    prompt = PromptRegistry(tmp_path).render(
        "router.classify", roles=["возврат", "статус"], text="Привет"
    )

    assert (prompt.id, prompt.version) == ("router.classify", 2)
    assert prompt.messages == (
        {"role": "system", "content": "Ты маршрутизатор. Роли: возврат, статус."},
        {"role": "user", "content": "Обращение: Привет"},
    )


def test_a_prompt_without_a_separator_has_only_the_system_part(tmp_path: Path) -> None:
    write(tmp_path, "guard.md", "---\nid: guard.check\nversion: 1\n---\nПроверь текст.\n")

    prompt = PromptRegistry(tmp_path).render("guard.check")

    assert prompt.messages == ({"role": "system", "content": "Проверь текст."},)


def test_the_latest_version_wins(tmp_path: Path) -> None:
    write(tmp_path, "a.v3.md", "---\nid: p\nversion: 3\n---\nтретья\n")
    write(tmp_path, "b.v1.md", "---\nid: p\nversion: 1\n---\nпервая\n")
    registry = PromptRegistry(tmp_path)

    assert registry.versions("p") == [1, 3]
    assert registry.render("p").messages[0]["content"] == "третья"
    assert registry.render("p", version=1).messages[0]["content"] == "первая"


def test_a_variant_override_beats_the_latest_version(tmp_path: Path) -> None:
    write(tmp_path, "a.v2.md", "---\nid: p\nversion: 2\n---\nновая\n")
    write(tmp_path, "b.v1.md", "---\nid: p\nversion: 1\n---\nстарая\n")
    registry = PromptRegistry(tmp_path, overrides={"p": 1})

    assert registry.render("p").messages[0]["content"] == "старая"
    assert registry.render("p", version=2).messages[0]["content"] == "новая"


def test_the_versions_of_a_variant_are_a_view_of_the_same_prompts(tmp_path: Path) -> None:
    write(tmp_path, "p.v2.md", "---\nid: p\nversion: 2\n---\nновая\n")
    write(tmp_path, "p.v1.md", "---\nid: p\nversion: 1\n---\nстарая\n")
    write(tmp_path, "q.v1.md", "---\nid: q\nversion: 1\n---\nвопрос\n")
    registry = PromptRegistry(tmp_path)

    candidate = registry.with_versions({"p": 1})

    assert candidate.render("p").version == 1  # версия, которую называет вариант
    assert candidate.render("q").version == 1  # промпт, которого оно не называет, держит последнюю
    assert registry.render("p").version == 2  # сам реестр остался как был
    assert registry.ids() == ["p", "q"]
    assert registry.active_versions() == {"p": 2, "q": 1}
    assert candidate.active_versions() == {"p": 1, "q": 1}


def test_a_missing_variable_is_an_error(tmp_path: Path) -> None:
    write(tmp_path, "p.md", SAMPLE)

    with pytest.raises(PromptError, match="text"):
        PromptRegistry(tmp_path).render("router.classify", roles=["a"])


def test_an_unknown_prompt_or_version_is_an_error(tmp_path: Path) -> None:
    write(tmp_path, "p.md", "---\nid: p\nversion: 1\n---\nтекст\n")
    registry = PromptRegistry(tmp_path)

    with pytest.raises(PromptError, match="does not exist"):
        registry.render("missing")
    with pytest.raises(PromptError, match="no version 7"):
        registry.render("p", version=7)


def test_a_version_defined_twice_is_an_error(tmp_path: Path) -> None:
    write(tmp_path, "a.md", "---\nid: p\nversion: 1\n---\nодин\n")
    write(tmp_path, "b.md", "---\nid: p\nversion: 1\n---\nдругой один\n")

    with pytest.raises(PromptError, match="twice"):
        PromptRegistry(tmp_path)


@pytest.mark.parametrize(
    "text",
    ["Без front matter\n", "---\nversion: 1\n---\nтекст\n", "---\nid: p\n---\nтекст\n"],
)
def test_front_matter_needs_an_id_and_a_version(tmp_path: Path, text: str) -> None:
    write(tmp_path, "p.md", text)

    with pytest.raises(PromptError):
        PromptRegistry(tmp_path)


def test_a_broken_template_is_reported_with_the_prompt_id(tmp_path: Path) -> None:
    write(tmp_path, "p.md", "---\nid: p\nversion: 4\n---\n{% if x %}текст\n")

    with pytest.raises(PromptError, match="p v4"):
        PromptRegistry(tmp_path)


def test_the_shipped_prompt_files_load() -> None:
    registry = PromptRegistry()

    assert registry.versions("no.such.prompt") == []
