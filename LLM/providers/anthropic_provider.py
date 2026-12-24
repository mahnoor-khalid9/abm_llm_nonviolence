"""
providers/anthropic_provider.py — Anthropic Claude provider.

Credentials come from .env (see .env.example):
    ANTHROPIC_API_KEY  required
    ANTHROPIC_MODEL    optional model override
"""

from __future__ import annotations
import os
import re
from typing import Optional, Type
from LLM.base import BaseProvider
from LLM.env import get_secret, load_project_env


class AnthropicProvider(BaseProvider):
    """Wraps the Anthropic Messages API. Returns the model's JSON text."""

    DEFAULT_MODEL = "claude-sonnet-5-6"

    def __init__(
        self,
        prompt_dir: str = "./Prompts",
        prompt_type: str = "ZeroShot",
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        **kwargs,
    ):
        import anthropic

        load_project_env()
        api_key = api_key or get_secret("ANTHROPIC_API_KEY", purpose="the Anthropic provider")
        self.client       = anthropic.Anthropic(api_key=api_key)
        self.active_model = model or os.environ.get("ANTHROPIC_MODEL") or self.DEFAULT_MODEL
        self.max_tokens   = max_tokens
        self._last_token_count = 0
        self._load_prompts(prompt_dir=prompt_dir, prompt_type=prompt_type)
        self.temperature  = temperature

    def _call_api(self, prompt: str, response_model: Type, **kwargs) -> str:
        message = self.client.messages.create(
            model=self.active_model,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            system=self.system_prompt,
            messages=[{"role": "user", "content": prompt}],
        )
        self._last_token_count = getattr(message.usage, "output_tokens", 0) or 0
        text = "".join(b.text for b in message.content if getattr(b, "type", "") == "text")
        # Strip accidental markdown fences around the JSON payload
        text = re.sub(r"^```(?:json)?\s*", "", text.strip())
        text = re.sub(r"\s*```$", "", text)
        return text.strip()
