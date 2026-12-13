"""Starts the app. Usage: .venv/bin/python run.py   then open http://127.0.0.1:7860"""
import os
import sys
from pathlib import Path

import uvicorn

if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    os.chdir(root)
    sys.path.insert(0, str(root))
    port = int(os.environ.get("PORT", 7860))
    print(f"Open http://127.0.0.1:{port}", flush=True)
    uvicorn.run("server.app:app", host="127.0.0.1", port=port, log_level="warning")
