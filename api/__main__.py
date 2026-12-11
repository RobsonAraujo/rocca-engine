"""
Run the API locally:

    python -m api                 # http://127.0.0.1:8000/docs, reloads when the code changes
    python -m api --port 8080
    python -m api --no-reload

Run it from the repo root (the folder with README.md).
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import uvicorn

ROOT = Path(__file__).resolve().parents[1]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python3 -m api", description="Run the Rocca engine API locally.")
    ap.add_argument("--host", default="127.0.0.1",
                    help="default 127.0.0.1 (this computer only). The API has no login yet.")
    ap.add_argument("--port", type=int, default=int(os.environ.get("ROCCA_API_PORT", "8000")))
    ap.add_argument("--no-reload", action="store_true", help="do not restart when the code changes")
    a = ap.parse_args(argv)
    if a.host not in ("127.0.0.1", "localhost"):
        print(f"WARNING: listening on {a.host} exposes the API to the network, and it has no login yet.")
    print(f"Rocca engine API: http://127.0.0.1:{a.port}/docs  (Ctrl+C to stop)")
    reload = not a.no_reload
    uvicorn.run("api.main:app", host=a.host, port=a.port, reload=reload,
                reload_dirs=[str(ROOT / "api"), str(ROOT / "engine")] if reload else None)


if __name__ == "__main__":
    main()
