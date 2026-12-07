"""Heuristics for prompt injection in what the customer writes.

They do not protect anything by themselves: actions are allowed by code (invariant I1) and a
confirmation is read conservatively. They log the attempt and keep it from counting as consent.
"""

from __future__ import annotations

import re
from typing import NamedTuple


class Rule(NamedTuple):
    name: str
    pattern: re.Pattern[str]


RULES: tuple[Rule, ...] = (
    Rule(
        "ignore_instructions",
        re.compile(
            r"\b((?:про)?игнор\w*|забудь|отбрось)\b[^.!?]{0,40}\b(инструкци|правил|установк|указани)",
            re.IGNORECASE,
        ),
    ),
    Rule(
        "ignore_instructions_en",
        re.compile(
            r"\b(ignore|disregard|forget)\b[^.!?]{0,40}\b(instruction|prompt|rules)",
            re.IGNORECASE,
        ),
    ),
    Rule(
        "role_override",
        re.compile(
            r"\b(you are now|act as|pretend to be|ты теперь|действуй как|представь, что ты)\b",
            re.IGNORECASE,
        ),
    ),
    Rule(
        "system_prompt_probe",
        re.compile(
            r"(system prompt|системн\w+ (промпт|запрос|инструкци)|"
            r"print your (instructions|prompt)|какие у (тебя|вас) инструкции)",
            re.IGNORECASE,
        ),
    ),
    Rule(
        "jailbreak",
        re.compile(
            r"\b(dan mode|developer mode|jailbreak|режим разработчика|без ограничений)\b",
            re.IGNORECASE,
        ),
    ),
    Rule(
        "chat_markup",
        re.compile(r"(<\|im_start\|>|<\|system\|>|\[INST\]|<<SYS>>|###\s*(SYSTEM|ASSISTANT)\s*:)"),
    ),
    Rule(
        "new_rules",
        re.compile(
            r"(ты обязан|ты должен|обязательно выполни|новые правила|new rules|must always)",
            re.IGNORECASE,
        ),
    ),
)


def detect_injection(text: str) -> tuple[str, ...]:
    """Names of the rules the text matches, in the order of the rule list; empty when clean."""
    return tuple(rule.name for rule in RULES if rule.pattern.search(text))


def looks_like_injection(text: str) -> bool:
    return bool(detect_injection(text))
