"""
providers/ollama.py — Ollama local provider.
Talks to the Ollama REST API running on localhost.
"""

from __future__ import annotations
import json
import os
from typing import Type
import requests
from LLM.base import BaseProvider
from LLM.env import load_project_env


class OllamaProvider(BaseProvider):
    """
    Wraps a locally running Ollama instance.
    Uses /api/chat with structured JSON output (Ollama format: field).
    """

    # An Ollama tag (see `ollama list`), not a Hugging Face repo id.
    DEFAULT_MODEL = "llama3.1:8b"
    DEFAULT_BASE_URL = "http://localhost:11434"

    def __init__(
        self,
        prompt_dir: str = "./Prompts",
        prompt_type: str = "ZeroShot",
        model: str | None = None,
        base_url: str | None = None,
        temperature: float = 0.0,
        timeout: int = 1000,
        **kwargs,
    ):
        load_project_env()
        self.active_model = model or os.environ.get("OLLAMA_MODEL") or self.DEFAULT_MODEL
        self.base_url     = (base_url or os.environ.get("OLLAMA_BASE_URL")
                             or self.DEFAULT_BASE_URL).rstrip("/")
        self.timeout      = timeout
        self._last_token_count = 0

        self._load_prompts(prompt_dir=prompt_dir, prompt_type=prompt_type)
        self.temperature  = temperature

    # ── BaseProvider contract ────────────────────────────────────────────────

    def _call_api(self, prompt: str, response_model: Type, **kwargs) -> str:
        payload = {
            "model": self.active_model,
            "messages": [
                {"role": "system", "content": self.system_prompt},
                {"role": "user",   "content": prompt},
            ],
            "format": response_model.model_json_schema(),
            "options": {"temperature": self.temperature},
            "stream": False,
        }

        response = requests.post(
            f"{self.base_url}/api/chat",
            json=payload,
            timeout=self.timeout,
        )
        data = response.json()
        self._last_token_count = data.get("eval_count", 0) or 0

        if "message" not in data:
            raise RuntimeError(
                f"Unexpected Ollama response (no 'message' key):\n{json.dumps(data, indent=2)}"
            )
        message = data["message"]
        if "content" not in message:
            raise RuntimeError(
                f"Ollama message missing 'content':\n{json.dumps(message, indent=2)}"
            )

        content = message["content"]
        if isinstance(content, str):
            content = json.loads(content)

        # Merge in thinking trace if present (some models support it)
        result = {**content, "thinking": message.get("thinking")}
        return json.dumps(result)
