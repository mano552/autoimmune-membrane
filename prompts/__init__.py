"""YAML-based prompt template system with Jinja2 rendering."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from jinja2 import Environment, BaseLoader
from pydantic import BaseModel, Field


PROMPTS_DIR = Path(__file__).resolve().parent


class PromptTemplate(BaseModel):
    """A single prompt template loaded from a YAML file."""

    name: str
    description: str = ""
    system_prompt: str = ""
    prompts: dict[str, str] = Field(default_factory=dict)

    @classmethod
    def from_yaml(cls, path: Path) -> PromptTemplate:
        """Load a prompt template from a YAML file."""
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        return cls(**data)

    def render(self, prompt_name: str, **kwargs: Any) -> str:
        """Render a named prompt template with Jinja2."""
        template_str = self.prompts[prompt_name]
        env = Environment(loader=BaseLoader(), keep_trailing_newline=True)
        template = env.from_string(template_str)
        return template.render(**kwargs).strip()

    def render_system(self, **kwargs: Any) -> str:
        """Render the system prompt with Jinja2 (usually no variables)."""
        env = Environment(loader=BaseLoader(), keep_trailing_newline=True)
        template = env.from_string(self.system_prompt)
        return template.render(**kwargs).strip()


class PromptLibrary:
    """Lazy-loading library of all prompt templates from YAML files."""

    def __init__(self, prompts_dir: Path = PROMPTS_DIR) -> None:
        self._dir = prompts_dir
        self._cache: dict[str, PromptTemplate] = {}

    def get(self, name: str) -> PromptTemplate:
        """Get a prompt template by name (loads from YAML on first access)."""
        if name not in self._cache:
            path = self._dir / f"{name}.yaml"
            if not path.exists():
                raise FileNotFoundError(f"Prompt template '{name}' not found at {path}")
            self._cache[name] = PromptTemplate.from_yaml(path)
        return self._cache[name]


prompts = PromptLibrary()
