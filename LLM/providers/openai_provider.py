"""
providers/openai_provider.py — OpenAI (and OpenAI-compatible) provider.

Credentials and endpoint come from .env (see .env.example):
    OPENAI_API_KEY   required
    OPENAI_MODEL     optional, default "gpt-4o"
    OPENAI_BASE_URL  optional, any OpenAI-compatible endpoint
                     (e.g. OpenRouter, Together, Azure OpenAI proxy)
"""

from __future__ import annotations
import os
import time
from typing import Optional, Type
from openai import OpenAI, BadRequestError
from LLM.base import BaseProvider
from LLM.env import get_secret, load_project_env


class OpenAIProvider(BaseProvider):
    """
    Wraps OpenAI chat completions.

    The model is fixed for the whole run so results are attributable to one
    model. Set allow_model_fallback=True to try CANDIDATE_MODELS when the
    requested model is rejected (each switch is printed).
    """

    DEFAULT_MODEL = "gpt-4o"
    CANDIDATE_MODELS = ["gpt-4o-mini", "gpt-4-turbo", "gpt-3.5-turbo"]

    def __init__(
        self,
        prompt_dir: str = "./Prompts",
        prompt_type: str = "ZeroShot",
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: Optional[int] = None,
        retries: int = 3,
        warmup_wait: int = 15,
        allow_model_fallback: bool = False,
        **kwargs,
    ):
        load_project_env()
        api_key  = api_key or get_secret("OPENAI_API_KEY", purpose="the OpenAI provider")
        base_url = base_url or os.environ.get("OPENAI_BASE_URL") or None

        self.client       = OpenAI(api_key=api_key, base_url=base_url)
        self.active_model = model or os.environ.get("OPENAI_MODEL") or self.DEFAULT_MODEL
        self.max_tokens   = max_tokens
        self.retries      = retries
        self.warmup_wait  = warmup_wait
        self.allow_model_fallback = allow_model_fallback
        self._last_token_count = 0
        self._candidates  = [self.active_model] + [
            m for m in self.CANDIDATE_MODELS if m != self.active_model
        ]

        self._load_prompts(prompt_dir=prompt_dir, prompt_type=prompt_type)
        self.temperature = temperature

    # ── BaseProvider contract ────────────────────────────────────────────────

    def _call_api(self, prompt: str, response_model: Type, **kwargs) -> str:
        for attempt in range(self.retries):
            try:
                request = dict(
                    model=self.active_model,
                    messages=[
                        {"role": "system", "content": self.system_prompt},
                        {"role": "user",   "content": prompt},
                    ],
                    temperature=self.temperature,
                )
                if self.max_tokens:
                    request["max_tokens"] = self.max_tokens
                completion = self.client.chat.completions.create(**request)
                self._last_token_count = getattr(
                        getattr(completion, "usage", None),
                        "completion_tokens", 0
                    ) or 0
                return completion.choices[0].message.content

            except BadRequestError as e:
                msg = str(e)
                if "model_pending_deploy" in msg:
                    time.sleep(self.warmup_wait)
                    continue
                next_model = self._next_model() if self.allow_model_fallback else None
                if next_model:
                    print(f"[OpenAIProvider] switching model "
                          f"{self.active_model} -> {next_model}", flush=True)
                    self.active_model = next_model
                    continue
                raise

        raise RuntimeError(f"OpenAI provider failed after {self.retries} retries.")

    # ── Helpers ──────────────────────────────────────────────────────────────

    def _next_model(self) -> str | None:
        try:
            idx = self._candidates.index(self.active_model)
            return self._candidates[idx + 1] if idx + 1 < len(self._candidates) else None
        except ValueError:
            return None
