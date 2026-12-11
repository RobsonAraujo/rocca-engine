"""
env.py: loads keys from a .env file into the environment.

Shared by scripts/quickstart.py and the HTTP API (api/). Keys are never printed.
"""

from __future__ import annotations

import os


def load_dotenv(path: str = ".env") -> list[str]:
    """Minimal .env loader: KEY=VALUE lines; existing environment variables win. Returns key NAMES."""
    loaded = []
    if not os.path.exists(path):
        return loaded
    for line in open(path):
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip().strip('"').strip("'")
        if v and k not in os.environ:
            os.environ[k] = v
            loaded.append(k)
    return loaded
