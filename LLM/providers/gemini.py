"""
providers/gemini.py — Google Gemini provider.

Credentials come from .env (see .env.example). Either key works:
    GOOGLE_CLOUD_API_KEY  Vertex AI express-mode key (used first if set)
    GEMINI_API_KEY        Google AI Studio key
    GEMINI_MODEL          optional model override
"""

from __future__ import annotations
import os
from typing import Optional, Type
import google.genai as genai
from google.genai import types
from LLM.base import BaseProvider
from LLM.env import get_secret, load_project_env


class GeminiProvider(BaseProvider):
    """
    Wraps Google Gemini with structured JSON output via response_json_schema.
    """

    DEFAULT_MODEL = "gemini-3.1-flash-lite"
    CANDIDATE_MODELS = [
        "gemini-2.5-flash",
        "gemini-3.1-flash-lite",
        "gemini-3-flash-preview",
        "gemini-2.0-flash-exp",
        "gemini-2.5-pro",
    ]

    def __init__(
        self,
        prompt_dir: str = "./Prompts",
        prompt_type: str = "ZeroShot",
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        vertexai: Optional[bool] = None,   # None = Vertex if GOOGLE_CLOUD_API_KEY is set
        temperature: float = 0.0,
        thinking_budget: int = -1,   # -1 = dynamic thinking, 0 = disabled
        **kwargs,
    ):
        load_project_env()
        if api_key is None:
            vertex_key = os.environ.get("GOOGLE_CLOUD_API_KEY")
            if vertexai is not False and vertex_key:
                api_key, vertexai = vertex_key, True
            else:
                api_key = get_secret(
                    "GEMINI_API_KEY", "GOOGLE_CLOUD_API_KEY", purpose="the Gemini provider"
                )
        self.client          = genai.Client(vertexai=bool(vertexai), api_key=api_key)
        self.active_model    = model or os.environ.get("GEMINI_MODEL") or self.DEFAULT_MODEL
        self.thinking_budget = thinking_budget
        self._last_token_count = 0
        self._load_prompts(prompt_dir=prompt_dir, prompt_type=prompt_type)
        self.temperature     = temperature

    # ── BaseProvider contract ────────────────────────────────────────────────

    def _call_api(self, prompt: str, response_model: Type, **kwargs) -> str:
        response = self.client.models.generate_content(
            model=self.active_model,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=self.temperature,
                system_instruction=self.system_prompt,
                thinking_config=types.ThinkingConfig(
                    include_thoughts=False,
                    thinking_budget=self.thinking_budget,
                ),
                response_mime_type="application/json",
                response_json_schema=response_model.model_json_schema(),
            ),
        )
        self._last_token_count = getattr(
            getattr(response, "usage_metadata", None),
            "candidates_token_count", 0
        ) or 0
        return response.text.strip()
