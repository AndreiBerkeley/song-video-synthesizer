"""The user's song: kept as given, plus its length and a loudness outline for drawing the waveform."""
import hashlib
import json
import re
import subprocess
from pathlib import Path

import numpy as np

from beatcut.media import ffmpeg_path

from .paths import SONGS

PEAKS = 720  # points in the loudness outline


class SongError(Exception):
    pass


def path_of(song_id):
    # Ids are made by `save`: 16 hex digits. Anything else is not a song of ours (and must not reach the glob).
    if not re.fullmatch(r"[0-9a-f]{16}", str(song_id)):
        raise SongError("That song is no longer available. Choose it again.")
    found = [p for p in SONGS.glob(f"{song_id}.*") if p.suffix != ".json"]
    if not found:
        raise SongError("That song is no longer available. Choose it again.")
    return found[0]


def info(song_id):
    path = path_of(song_id)
    raw = subprocess.run([ffmpeg_path(), "-v", "error", "-i", str(path), "-ac", "1", "-ar", "4000", "-f", "f32le", "-"],
                         capture_output=True).stdout
    samples = np.frombuffer(raw, np.float32)
    if len(samples) < 4000:
        raise SongError("That file could not be read as audio.")
    loudness = np.array([np.sqrt(np.mean(chunk ** 2)) for chunk in np.array_split(samples, PEAKS)])
    loudness = np.clip(loudness / max(np.percentile(loudness, 98), 1e-6), 0, 1)
    title = json.loads((SONGS / f"{song_id}.json").read_text())["title"]
    return {"id": song_id, "title": title, "duration": round(len(samples) / 4000, 2),
            "peaks": [round(float(v), 3) for v in loudness]}


def save(data, filename):
    """Keep an uploaded song under a name made from its contents, so the same song is stored once."""
    song_id = hashlib.sha1(data).hexdigest()[:16]
    suffix = Path(filename or "song").suffix.lower() or ".audio"
    for old in SONGS.glob(f"{song_id}.*"):
        old.unlink()
    (SONGS / f"{song_id}{suffix}").write_bytes(data)
    (SONGS / f"{song_id}.json").write_text(json.dumps({"title": Path(filename or "Untitled").stem.replace("_", " ")}))
    try:
        return info(song_id)
    except SongError:
        for bad in SONGS.glob(f"{song_id}.*"):
            bad.unlink()
        raise
