"""Versioned prompt files: front matter carries id and version, the body is a Jinja template."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from re import DOTALL, MULTILINE
from re import compile as compile_pattern
from typing import Any

import yaml
from jinja2 import Environment, StrictUndefined, Template, TemplateError

from app.llm.types import ChatMessage, ChatRole

#: Prompt files live next to this module, in a folder per agent.
PROMPTS_DIR = Path(__file__).resolve().parent
FRONT_MATTER = compile_pattern(r"\A---\n(.*?)\n---\n(.*)\Z", MULTILINE | DOTALL)
#: The line between the system part and the user part of a prompt.
SEPARATOR = compile_pattern(r"^%%%\s*$", MULTILINE)


class PromptError(Exception):
    """A malformed prompt file or a missing variable: a programming error, not a runtime one."""


@dataclass(frozen=True, slots=True)
class RenderedPrompt:
    id: str
    version: int
    messages: tuple[ChatMessage, ...]


class PromptRegistry:
    """Every version of every prompt loads once; variants choose a version by id."""

    def __init__(
        self, directory: Path = PROMPTS_DIR, *, overrides: Mapping[str, int] | None = None
    ) -> None:
        self._overrides = dict(overrides or {})
        self._templates: dict[tuple[str, int], tuple[Template, ...]] = {}
        environment = Environment(
            undefined=StrictUndefined, trim_blocks=True, lstrip_blocks=True, autoescape=False
        )
        for path in sorted(directory.rglob("*.md")):
            identifier, version, parts = _parse(path)
            templates = tuple(
                _compile(environment, part, path, identifier, version) for part in parts
            )
            key = (identifier, version)
            if key in self._templates:
                raise PromptError(f"prompt {identifier} v{version} is defined twice")
            self._templates[key] = templates

    def render(
        self, prompt_id: str, /, *, version: int | None = None, **variables: Any
    ) -> RenderedPrompt:
        """The latest version by default; the active variant's version unless told otherwise."""
        chosen = version if version is not None else self._overrides.get(prompt_id)
        if chosen is None:
            versions = self.versions(prompt_id)
            if not versions:
                raise PromptError(f"prompt {prompt_id!r} does not exist")
            chosen = versions[-1]
        templates = self._templates.get((prompt_id, chosen))
        if templates is None:
            raise PromptError(f"prompt {prompt_id!r} has no version {chosen}")
        roles: tuple[ChatRole, ...] = ("system", "user")
        messages: list[ChatMessage] = []
        for role, template in zip(roles, templates, strict=False):
            try:
                content = template.render(**variables)
            except TemplateError as error:
                raise PromptError(f"{prompt_id} v{chosen}: {error}") from error
            messages.append({"role": role, "content": content.strip()})
        return RenderedPrompt(prompt_id, chosen, tuple(messages))

    def versions(self, prompt_id: str) -> list[int]:
        return sorted(version for name, version in self._templates if name == prompt_id)

    def ids(self) -> list[str]:
        """Every prompt the registry holds, by id."""
        return sorted({name for name, _ in self._templates})

    def with_versions(self, versions: Mapping[str, int]) -> PromptRegistry:
        """The same prompts with other versions active, as a variant fixes them. A prompt not
        named keeps the version it had: the one set before, or the latest."""
        clone = object.__new__(PromptRegistry)
        clone._overrides = {**self._overrides, **versions}
        clone._templates = self._templates  # read-only, and loading is the expensive part
        return clone

    def active_versions(self) -> dict[str, int]:
        """The version each prompt renders at, as things stand: the one set, or the latest."""
        return {
            prompt_id: self._overrides.get(prompt_id, self.versions(prompt_id)[-1])
            for prompt_id in self.ids()
        }


def _parse(path: Path) -> tuple[str, int, list[str]]:
    match = FRONT_MATTER.match(path.read_text(encoding="utf-8"))
    if match is None:
        raise PromptError(f"{path}: front matter with id and version is required")
    try:
        meta = yaml.safe_load(match.group(1))
        return (
            str(meta["id"]),
            int(meta["version"]),
            [part.strip() for part in SEPARATOR.split(match.group(2)) if part.strip()],
        )
    except (KeyError, TypeError, ValueError, yaml.YAMLError) as error:
        raise PromptError(f"{path}: front matter needs an id and a numeric version") from error


def _compile(
    environment: Environment, source: str, path: Path, identifier: str, version: int
) -> Template:
    try:
        return environment.from_string(source)
    except TemplateError as error:
        raise PromptError(f"{identifier} v{version} ({path.name}): {error}") from error
