"""The user's folder of clips: which videos are in it, when each was filmed, and a small picture of each.

Nothing in the user's folder is changed. What the app works out about a folder is kept under
cache/library/<key>, where the key is made from the folder's path: an index of the clips, small copies
for analysis (proxies), one analysis file per clip (scores) and the thumbnails.
"""
import hashlib
import json
import re
import shutil
import sys
import urllib.parse
import subprocess
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

from beatcut import content
from beatcut.analysis import _is_current
from beatcut.media import VIDEO_EXTS, creation_time, ffmpeg_path, probe_duration, report
from beatcut.selection import _name_time

from .paths import LIBRARY


class FolderError(Exception):
    pass


def library(folder):
    """Where the app keeps what it knows about this folder."""
    key = hashlib.sha1(str(Path(folder).expanduser().resolve()).encode()).hexdigest()[:12]
    return LIBRARY / key


def find_clips(folder):
    folder = Path(folder).expanduser()
    if not folder.is_dir():
        raise FolderError("That folder could not be found.")
    clips = sorted(p for p in folder.iterdir()
                   if p.is_file() and p.suffix.lower() in VIDEO_EXTS and not p.name.startswith("."))
    names = [p.stem for p in clips]
    twice = sorted({n for n in names if names.count(n) > 1})
    if twice:
        raise FolderError(f"Two videos share the name {twice[0]}. Every video needs its own name.")
    return clips


def signature(path):
    stat = path.stat()
    return f"{stat.st_size}|{stat.st_mtime_ns}"


def describe(path):
    """Length, picture size and recording time of a video, from one look at its header."""
    text = report(path)
    size = re.search(r"Video:.*?\b(\d{2,5})x(\d{2,5})\b", text)
    try:
        seconds = probe_duration(path, text)
    except RuntimeError:
        seconds = 0.0
    return {"path": str(path.resolve()), "file": path.name, "signature": signature(path), "seconds": round(seconds, 2),
            "width": int(size.group(1)) if size else 0, "height": int(size.group(2)) if size else 0,
            "created": creation_time(path, text)}


def forget(lib, name):
    """Drop everything worked out for a clip, because its file changed or left the folder."""
    for proxy in (lib / "proxies").glob("*"):
        if proxy.stem == name:
            proxy.unlink(missing_ok=True)
    (lib / "scores" / f"{name}.npz").unlink(missing_ok=True)
    (lib / "content" / f"{name}.npz").unlink(missing_ok=True)
    (lib / "thumbs" / f"{name}.jpg").unlink(missing_ok=True)


def read_index(lib):
    path = lib / "index.json"
    return json.loads(path.read_text()) if path.exists() else {}


def filming_order(index):
    """Clip names in the order they were filmed, the same way the engine orders them.

    Clips with a recording time go by that time. A clip without one keeps the place its name gives it
    among the others, so a folder with no times at all is simply in name order.
    """
    names = sorted(index)
    known = [n for n in names if index[n]["created"] is not None]
    if not known:
        return names
    order = sorted(known, key=lambda n: (index[n]["created"], n))
    for name in names:
        if name not in order:
            before = [n for n in names if n < name and n in order]
            order.insert(order.index(before[-1]) + 1 if before else 0, name)
    return order


def analyzed(lib, name):
    """Whether a clip has an analysis made by this version of the engine; older ones are redone."""
    path = lib / "scores" / f"{name}.npz"
    return path.exists() and _is_current(path)


_looking = {}   # library key -> the process describing that folder's clips
_tried = {}     # library key -> clips already handed to such a process, so one that cannot be read is not retried


def look(lib, index):
    """Start describing what a folder's clips show, in the background, if any are not described yet.

    This is what lets the page say "7 videos look filmed from the car" before the first film is made.
    Returns whether a process is at work on this folder. Needs the recognition model; without it, nothing.
    """
    running = _looking.get(lib.name)
    if running is not None and running.poll() is None:
        return True
    if not content.model_is_here():
        return False
    described = {p.stem for p in (lib / "content").glob("*.npz") if not p.name.startswith(".")}
    todo = [name for name in index if name not in described and name not in _tried.get(lib.name, set())]
    if not todo:
        return False
    _tried.setdefault(lib.name, set()).update(todo)
    (lib / "content").mkdir(parents=True, exist_ok=True)
    small = {p.stem: p for p in (lib / "proxies").glob("*") if not p.name.startswith(".")}
    listing = lib / "content" / ".clips.json"   # all the clips, so the kinds are worked out for the whole folder
    listing.write_text(json.dumps([str(small.get(name, index[name]["path"])) for name in index]))
    _looking[lib.name] = subprocess.Popen([sys.executable, "-m", "beatcut.content", str(lib / "content"), str(listing)],
                                          cwd=Path(__file__).resolve().parent.parent,
                                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return True


def stop_looking():
    """Stop describing clips: a film is about to be made, and its own analysis describes what is left."""
    for process in _looking.values():
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
    _looking.clear()
    _tried.clear()


def scan(folder, may_look=True):
    """Read a folder: every clip in filming order, with its length, day and whether it is already analyzed."""
    folder = Path(folder).expanduser()
    clips = find_clips(folder)
    lib = library(folder)
    for part in ("proxies", "scores", "thumbs", "content"):
        (lib / part).mkdir(parents=True, exist_ok=True)
    index = read_index(lib)
    present = {p.stem: p for p in clips}
    for name in set(index) - set(present):
        forget(lib, name)
        del index[name]
    changed = [p for p in clips if index.get(p.stem, {}).get("signature") != signature(p)]
    for path in changed:
        forget(lib, path.stem)
    with ThreadPoolExecutor(8) as pool:
        for path, info in zip(changed, pool.map(describe, changed)):
            index[path.stem] = info
    (lib / "index.json").write_text(json.dumps(index, indent=1))

    looking = look(lib, index) if may_look else False
    found = []
    kinds = content.load_kinds(lib / "content")
    for name in filming_order(index):
        info = index[name]
        kind, share = kinds.get(name, (None, 0.0))
        # The camera's own clock, from a DJI-style file name, is the better time to show; the tag is in UTC.
        when = _name_time(name) or info["created"]
        stamp = datetime.fromtimestamp(when) if when else None
        found.append({"id": name, "seconds": info["seconds"],
                      "day": stamp.strftime("%Y-%m-%d") if stamp else None,
                      "time": stamp.strftime("%H:%M") if stamp else None,
                      "thumb": thumb_url(lib.name, name, info),
                      "ready": analyzed(lib, name),
                      # what the clip shows, only where the recognition model is sure of it
                      "kind": kind if share >= content.SURE else None})
    return {"path": str(folder.resolve()), "home": str(Path.home()), "key": lib.name, "clips": found,
            "aside": list(content.ASIDE), "recognised": bool(kinds), "looking": looking,
            "seconds": round(sum(c["seconds"] for c in found), 1),
            "dated": sum(1 for c in found if c["day"])}


def thumb_url(key, name, info=None):
    """Where the page finds a clip's picture. The name is escaped (a # or a quote in it would break the address),
    and the address changes when the file does, so a browser never shows the picture of an older file."""
    if info is None:
        info = read_index(LIBRARY / key).get(name, {})
    version = hashlib.sha1(str(info.get("signature", "")).encode()).hexdigest()[:8]
    return f"/api/thumb/{key}/{urllib.parse.quote(name, safe='')}?v={version}"


def thumbnail(key, name):
    """A small frame from about a third of the way into a clip, made the first time it is asked for."""
    lib = LIBRARY / key
    out = lib / "thumbs" / f"{name}.jpg"
    if not out.exists():
        info = read_index(lib).get(name)
        if info is None:
            return None
        subprocess.run([ffmpeg_path(), "-v", "error", "-y", "-ss", f"{info['seconds'] * 0.35:.2f}", "-i", info["path"],
                        "-frames:v", "1", "-vf", "scale=320:-2", "-q:v", "5", str(out)], capture_output=True)
    return out if out.exists() else None


def playable(key, name):
    """A file of this clip that the page can play: its small copy if one was made, else the clip itself."""
    lib = LIBRARY / key
    info = read_index(lib).get(name)
    if info is None:
        return None
    for proxy in (lib / "proxies").glob("*"):
        if proxy.stem == name:
            return proxy
    path = Path(info["path"])
    return path if path.exists() else None


def similar(key, name):
    """The clips of a folder that look like this one, most alike first."""
    lib = LIBRARY / key
    return [other for other, _ in content.look_alikes(lib / "content", name, among=sorted(read_index(lib)))]


def clear(folder):
    """Forget everything worked out for a folder."""
    shutil.rmtree(library(folder), ignore_errors=True)
