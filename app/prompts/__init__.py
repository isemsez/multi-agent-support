"""Файлы промптов и реестр, который их рендерит;
каждый промпт версионирован в своём front matter."""

from app.prompts.registry import PROMPTS_DIR, PromptError, PromptRegistry, RenderedPrompt

__all__ = ["PROMPTS_DIR", "PromptError", "PromptRegistry", "RenderedPrompt"]
