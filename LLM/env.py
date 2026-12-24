"""
env.py — Load configuration and secrets from the project's .env file.

All credentials (API keys, tokens) and machine-specific settings are read
from environment variables. This module fills those variables from
`<project root>/.env` so that Python entry points, notebooks and SLURM jobs
behave the same way. See `.env.example` for the supported keys.

Rules
-----
- Variables already set in the environment are never overwritten.
- Only literal KEY=value lines are read; nothing is executed.
- Values are never printed or logged.
"""

from __future__ import annotations

import os
import stat
import warnings
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]
_LOADED = False


def _parse_line(line: str) -> Optional[tuple[str, str]]:
    line = line.strip()
    if not line or line.startswith("#") or "=" not in line:
        return None
    if line.startswith("export "):
        line = line[len("export "):].lstrip()
    key, value = line.split("=", 1)
    key, value = key.strip(), value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
        value = value[1:-1]
    return (key, value) if key else None


def load_project_env(path: Optional[os.PathLike] = None) -> None:
    """Populate os.environ from .env once per process (no-op if absent)."""
    global _LOADED
    if _LOADED and path is None:
        return
    env_path = Path(path) if path else PROJECT_ROOT / ".env"
    _LOADED = True
    if not env_path.is_file():
        return

    # Warn (do not fail) if the secrets file is readable by group/others.
    if os.name == "posix":
        mode = env_path.stat().st_mode
        if mode & (stat.S_IRWXG | stat.S_IRWXO):
            warnings.warn(
                f"{env_path.name} is readable by other users; run `chmod 600 .env`.",
                stacklevel=2,
            )

    with open(env_path, "r", encoding="utf-8") as fh:
        for raw in fh:
            parsed = _parse_line(raw)
            if parsed is None:
                continue
            key, value = parsed
            if value and not os.environ.get(key):
                os.environ[key] = value


def get_secret(*names: str, required: bool = True, purpose: str = "") -> Optional[str]:
    """
    Return the first non-empty environment variable among `names`.

    Raises EnvironmentError naming the expected variables (never the value)
    when `required` is True and none is set.
    """
    load_project_env()
    for name in names:
        value = os.environ.get(name)
        if value:
            return value
    if required:
        what = f" for {purpose}" if purpose else ""
        raise EnvironmentError(
            f"Missing credential{what}. Set {' or '.join(names)} in .env "
            "(see .env.example) or in the environment."
        )
    return None
