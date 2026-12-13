"""Where the checks find the app, the trip's videos and the songs on this computer.

    BEATCUT_TRIP   the folder of trip videos the checks edit (required for the checks that use footage)
    BEATCUT_DEAM   the folder of DEAM audio (default: data/deam/audio/MEMD_audio, see the README)

Results are written to cache/checks/, which is not kept in git.
"""
import os
import sys
from pathlib import Path

APP = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(APP))
OUT = APP / "cache" / "checks"
OUT.mkdir(parents=True, exist_ok=True)
DEAM = Path(os.environ.get("BEATCUT_DEAM", APP / "data" / "deam" / "audio" / "MEMD_audio"))
BASE = "http://127.0.0.1:7860"   # the running app, for the checks that make films through it


def trip() -> Path:
    folder = os.environ.get("BEATCUT_TRIP")
    if not folder:
        raise SystemExit("set BEATCUT_TRIP to the folder of trip videos")
    return Path(folder).expanduser().resolve()


def library() -> Path:
    """Where the app keeps what it knows about the trip folder (its small copies and analysis)."""
    from server import footage

    return footage.library(trip())


def songs() -> dict:
    """The songs uploaded to the app, by title: {title: path}."""
    import json

    found = {}
    for note in (APP / "cache" / "songs").glob("*.json"):
        audio = [p for p in note.parent.glob(note.stem + ".*") if p.suffix != ".json"]
        if audio:
            found[json.loads(note.read_text())["title"]] = audio[0]
    return found
