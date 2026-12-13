"""Small helpers around ffmpeg and folders of clips.

ffmpeg is taken from the PATH if it is installed, and otherwise from the
imageio-ffmpeg package, so the app needs nothing beyond `pip install`. ffprobe
is not used: the few facts needed about a file are read from ffmpeg's own report.
"""
from __future__ import annotations

import functools
import re
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".mkv", ".avi"}


@functools.lru_cache(maxsize=1)
def ffmpeg_path() -> str:
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as error:
        raise RuntimeError("ffmpeg not found: install it, or `pip install imageio-ffmpeg`") from error


def require_tools() -> None:
    ffmpeg_path()


def run(cmd: list) -> subprocess.CompletedProcess:
    """Run a command quietly; on failure raise with the last lines of its stderr."""
    cmd = [str(c) for c in cmd]
    if cmd[0] == "ffmpeg":
        cmd[0] = ffmpeg_path()
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode != 0:
        tail = proc.stderr.decode("utf-8", "replace").strip().splitlines()[-8:]
        raise RuntimeError("command failed: " + " ".join(cmd) + "\n" + "\n".join(tail))
    return proc


def report(path: str | Path) -> str:
    """What ffmpeg prints about a file: its length, streams and tags."""
    proc = subprocess.run([ffmpeg_path(), "-hide_banner", "-i", str(path)],
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return proc.stderr.decode("utf-8", "replace")


def list_clips(folder: str | Path) -> list[Path]:
    """All video files directly inside `folder`, sorted by name.

    The file name without extension is the clip id used everywhere else, so
    it has to be unique. Hidden files (macOS writes "._NAME.MP4" on SSDs) are
    skipped.
    """
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"clip folder not found: {folder}")
    clips = sorted(
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in VIDEO_EXTS and not p.name.startswith(".")
    )
    stems = [p.stem for p in clips]
    duplicates = sorted({s for s in stems if stems.count(s) > 1})
    if duplicates:
        raise ValueError(
            f"clip names must be unique, but {folder} has several files named: "
            + ", ".join(duplicates)
        )
    return clips


def clip_index(folder: str | Path) -> dict[str, Path]:
    return {p.stem: p for p in list_clips(folder)}


def probe_duration(path: str | Path, text: str | None = None) -> float:
    found = re.search(r"Duration: (\d+):(\d+):(\d+(?:\.\d+)?)", text if text is not None else report(path))
    if not found:
        raise RuntimeError(f"could not read the length of {path}")
    hours, minutes, seconds = found.groups()
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def count_frames(path: str | Path) -> int | None:
    """Number of video frames in a file, counted without decoding them."""
    proc = subprocess.run([ffmpeg_path(), "-hide_banner", "-i", str(path), "-map", "0:v:0",
                           "-c", "copy", "-f", "null", "-"],
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    found = re.findall(r"frame=\s*(\d+)", proc.stderr.decode("utf-8", "replace"))
    return int(found[-1]) if found else None


def creation_time(path: str | Path, text: str | None = None) -> float | None:
    """Recording time the camera wrote into the file, as a POSIX timestamp.

    This is the `creation_time` tag inside the video container, not the file
    date on disk, so it survives copying. Returns None when the tag is missing
    (some apps drop it when they re-export a video). Only the order of the
    timestamps is used, so a camera clock in the wrong time zone does not matter.
    """
    for value in re.findall(r"creation_time\s*:\s*(\S+)", text if text is not None else report(path)):
        try:
            stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            continue
        if stamp.tzinfo is None:
            stamp = stamp.replace(tzinfo=timezone.utc)
        if stamp.year > 1971:  # some exporters write 1970-01-01 instead of nothing
            return stamp.timestamp()
    return None
    data = json.loads(out)
    tags = [data.get("format", {}).get("tags", {})]
    tags += [s.get("tags", {}) for s in data.get("streams", [])]
    for tag in tags:
        value = tag.get("creation_time")
        if not value:
            continue
        try:
            stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            continue
        if stamp.tzinfo is None:
            stamp = stamp.replace(tzinfo=timezone.utc)
        if stamp.year > 1971:  # some exporters write 1970-01-01 instead of nothing
            return stamp.timestamp()
    return None
