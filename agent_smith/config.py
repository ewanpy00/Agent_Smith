"""Loading of configuration files: sandbox JSON into Pydantic models, .env into os.environ."""
from __future__ import annotations

import os
from pathlib import Path
from typing import List

from models import SandboxConfig


def load_sandbox_config(path: str | Path | None = None) -> SandboxConfig:
    """Load a SandboxConfig from a JSON file; without a path use the model defaults."""
    if path is None:
        return SandboxConfig()
    return SandboxConfig.model_validate_json(Path(path).read_text())


def load_env_file(path: str | Path) -> List[str]:
    """Put KEY=VALUE lines of a .env file into os.environ; return the names that were set.

    Variables already present in the environment win (the exam passes its keys that
    way). Supports comments, blank lines, `export KEY=...` and quoted values.
    Missing file: nothing happens.
    """
    file = Path(path)
    if not file.is_file():
        return []
    loaded: List[str] = []
    for raw in file.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export "):]
        name, value = (part.strip() for part in line.split("=", 1))
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        elif " #" in value:
            value = value.split(" #", 1)[0].rstrip()
        if name and name not in os.environ:
            os.environ[name] = value
            loaded.append(name)
    return loaded
