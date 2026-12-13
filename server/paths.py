"""Where things live. Everything the app writes goes under cache/, which can be deleted at any time."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / "web"
CACHE = ROOT / "cache"
LIBRARY = CACHE / "library"  # per folder of clips: index, proxies, analysis, thumbnails
SONGS = CACHE / "songs"      # songs the user chose
FILMS = CACHE / "films"      # one folder per film made
STATE = CACHE / "state.json"  # the folder and song used last, so the app reopens where it was left

for folder in (LIBRARY, SONGS, FILMS):
    folder.mkdir(parents=True, exist_ok=True)
