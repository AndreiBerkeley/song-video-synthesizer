"""Makes one film: prepares the footage, lets the engine choose the shots, and renders.

The engine is the beatcut package, run as separate commands so that every step reports its progress as it
goes and can be stopped. Each film gets its own folder under cache/films holding its settings (config.yaml),
the edit the engine chose (edit.json), the log and the film itself.
"""
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import yaml

from beatcut.media import ffmpeg_path

from . import footage
from .paths import FILMS, ROOT

PROXY_HEIGHT = 720
SHOT_RANGE = (6.0, 2.5)   # seconds per shot in the calmest and the most energetic music, before the pace setting
SHOT_LIMITS = (2.0, 8.0)  # no shot shorter or longer than this
PACE = {"slower": 2.0, "auto": 1.0, "faster": 0.5}  # slower doubles the length of the shots, faster halves it
TRANSITIONS = {"cuts": "Cuts", "dissolve": "Slow dissolves", "blend": "AI blends"}
DISSOLVE_PACE = 1.5  # with dissolves the shots are this much longer, so that each is still seen on its own for a while
PAIRING_FOLLOWS = 0.5  # how much looser the match between neighbouring shots is where the film's song is at its fullest
                       # (and at the start of a new section) than where it is calmest. At 0.8 a lively song's cuts
                       # went back to joining unrelated pictures (8 of 16); at 0.5 the match holds overall.
DISSOLVE_FOLLOWS = 0.6  # how much shorter a dissolve is where the song is at full energy. At 0.8 a lively song's
                        # dissolves shrank to 0.3 s, which is a cut in all but name.
CONTENT_PAIRING = 1.0  # how much it counts that the next shot shows the same kind of thing as the one before (needs the
                       # recognition model). At 1 neighbouring shots on the road trip are 0.24 to 0.46 alike in what
                       # they show, from 0.07 to 0.25 without; at 2 they are 0.34 to 0.50 alike but fit the music less.
DAY_WEIGHT = 0.75  # how much it costs to take a clip from another day than the one this part of the song belongs to.
                   # Every day of the trip gets the same share of the film; without this cost a whole day was skipped.
CUT_PAIRING = 1.0  # for plain cuts, how much it counts that the next shot is laid out like the one before (skyline at
                   # the same height, light and dark in the same places). Without it most cuts on the road trip
                   # joined shots whose layouts had nothing in common (18 of 24); with it, 3 of 24.
DISSOLVE_PAIRING = 2.0  # and clips are chosen so that neighbouring shots will dissolve well: the comparison the
                        # dissolve itself uses to line two shots up counts this much in the choice. On the road
                        # trip this took the cuts that line up well from 7 of 15 to 11 of 15, with none left poor.

BLEND_MEMORY_GB = 7.0  # free memory an AI blend needs: the model peaks at about 6 GB. With less, the computer
                       # swaps and one transition was measured at 28 minutes instead of one.


def free_memory_gb():
    """Memory that can be had without pushing other apps into swap, in GB; None where it cannot be told."""
    try:
        import psutil  # Windows and Linux (and macOS), if installed
        return psutil.virtual_memory().available / 2 ** 30
    except ImportError:
        pass
    try:
        text = subprocess.run(["vm_stat"], capture_output=True, text=True, timeout=5).stdout
        size = int(re.search(r"page size of (\d+) bytes", text).group(1))
        pages = sum(int(re.search(rf"Pages {name}:\s+(\d+)", text).group(1))
                    for name in ("free", "inactive", "speculative", "purgeable"))
        return pages * size / 2 ** 30
    except (OSError, AttributeError, ValueError, subprocess.SubprocessError):
        return None


_process = None
_stop = threading.Event()


class Stopped(Exception):
    pass


class Failed(Exception):
    """Something the user can act on; the message is shown on the page."""


def stop():
    _stop.set()
    if _process is not None and _process.poll() is None:
        _process.terminate()


def run(cmd, log, on_line=None):
    """Run one command, writing its output to the log line by line. Raises if it fails or the user stops it."""
    global _process
    if _stop.is_set():
        raise Stopped()
    log.write("$ " + " ".join(str(c) for c in cmd) + "\n")
    _process = subprocess.Popen([str(c) for c in cmd], cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, encoding="utf-8", errors="replace",
                                env=dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8"))
    last = ""
    for line in _process.stdout:
        line = line.rstrip()
        if line:
            last = line
            log.write(line + "\n")
            log.flush()
            if on_line:
                on_line(line)
    code = _process.wait()
    _process = None
    if _stop.is_set():
        raise Stopped()
    if code:
        raise Failed(last.removeprefix("error: ") or f"{Path(str(cmd[0])).name} stopped unexpectedly")


def engine(config, *args):
    return [sys.executable, "-m", "beatcut", "--config", config, *args]


def prepare(folder, job, log):
    """Give every clip a copy the engine can analyze: a link if it is small already, else a 720p copy."""
    lib = footage.library(folder)
    index = footage.read_index(lib)
    have = {p.stem for p in (lib / "proxies").iterdir() if not p.name.startswith(".")}
    todo = [name for name in index if name not in have]
    for number, name in enumerate(todo, 1):
        info = index[name]
        source = Path(info["path"])
        if 0 < info["height"] <= PROXY_HEIGHT:
            target = lib / "proxies" / source.name
            try:
                target.symlink_to(source)
            except OSError:  # Windows without Developer Mode may not make links
                try:
                    os.link(source, target)  # a hard link, when the cache is on the same drive
                except OSError:
                    shutil.copy2(source, target)
            continue
        job.update(detail=f"Making a small copy of clip {number} of {len(todo)}")
        partial = lib / "proxies" / f".{name}.tmp.mp4"
        # -map_metadata 0 keeps the recording time, which decides the order of the film.
        try:
            run([ffmpeg_path(), "-v", "error", "-y", "-i", source, "-map_metadata", "0", "-vf", f"scale=-2:{PROXY_HEIGHT}",
                 "-c:v", "libx264", "-crf", "23", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-an", partial], log)
        except Failed:  # a file that cannot be read is left out of the film; the others still make one
            log.write(f"skipped {source.name}: it could not be read\n")
            partial.unlink(missing_ok=True)
            continue
        partial.replace(lib / "proxies" / f"{name}.mp4")
    return lib


def make(order, song, run_dir, job):
    """The whole job. `order` is what the page asked for; `job` is the progress the page reads."""
    log = (run_dir / "log.txt").open("w", encoding="utf-8")
    try:
        if order.transitions == "blend":
            free = free_memory_gb()
            if free is not None and free < BLEND_MEMORY_GB:
                raise Failed(f"AI blend needs about {BLEND_MEMORY_GB:.0f} GB of free memory and this computer has "
                             f"{free:.0f} GB free right now. Closing other apps frees memory. Slow dissolve needs none.")
        job.update(stage="footage", title="Studying the footage", detail="")
        lib = prepare(order.folder, job, log)
        config = run_dir / "config.yaml"
        dissolve = order.transitions in ("dissolve", "blend")  # a blend is a dissolve, repainted
        pace = PACE[order.pace] * (DISSOLVE_PACE if dissolve else 1.0)
        config.write_text(yaml.safe_dump({
            "paths": {"originals": str(Path(order.folder).expanduser().resolve()), "proxies": str(lib / "proxies"),
                      "scores": str(lib / "scores"), "content": str(lib / "content"), "song": str(song),
                      "out": str(run_dir)},
            "beats": {"mood": order.mood, "shot_range": [SHOT_RANGE[0] * pace, SHOT_RANGE[1] * pace],
                      "shot_limits": [SHOT_LIMITS[0] * pace, SHOT_LIMITS[1] * pace],
                      "song_start": float(order.start), "max_duration": float(order.length) if order.length else None},
            "selection": {"skip": list(order.skip), "split": "days",  # every day of the trip gets its share of the film
                          "story_weights": {"dissolve": DISSOLVE_PAIRING if dissolve else CUT_PAIRING, "section": DAY_WEIGHT,
                                            "pairing_energy": PAIRING_FOLLOWS, "content": CONTENT_PAIRING}},
            "render": {"transition": {"cuts": "cut"}.get(order.transitions, order.transitions),
                       "dissolve": {"energy": DISSOLVE_FOLLOWS}},
        }))

        new = sum(1 for name in footage.read_index(lib) if not footage.analyzed(lib, name))
        seen = [0]

        def analyzed(line):
            if line.startswith("["):
                seen[0] += 1
                job.update(detail=f"Clip {seen[0]} of {new}, studied once and remembered")
            elif line.startswith("described "):  # "described 3/182 name: ..."
                job.update(detail=f"Looking at what clip {line.split()[1].replace('/', ' of ')} shows")
        if new:
            job.update(detail=f"{new} new clips, studied once and remembered")
        run(engine(config, "analyze"), log, analyzed)

        job.update(stage="music", title="Listening to the song", detail="")

        def chosen(line):
            if " BPM, " in line:
                job.update(stage="shots", title="Choosing every shot", detail=line.split(": ", 1)[-1].split(", valence")[0])
        run(engine(config, "edit", "--out", run_dir / "edit.json"), log, chosen)
        edit = json.loads((run_dir / "edit.json").read_text())
        beats = json.loads(next(run_dir.glob("beats_*.json")).read_text())
        segments = edit["segments"]
        fps = edit["fps"]
        places = []
        for segment in segments:
            if segment.get("place") and segment["place"] not in places:
                places.append(segment["place"])
        named = [p for p in places if not p.startswith("section ")]  # days of the trip, or places the user named
        lengths = [s["frames"] / fps for s in segments]
        job["meta"] = {
            "seconds": round(edit["duration"], 1), "shots": len(segments),
            # what the song asked for; the film is shorter if the videos ran out before it was full
            "planned": round(edit.get("planned", edit["duration"]), 1),
            "shot_min": round(min(lengths), 1), "shot_max": round(max(lengths), 1),
            "clips": len({s["clip"] for s in segments}), "tempo": round(beats["tempo"]), "key": beats["key"],
            "mood": beats["valence"], "mood_chosen": order.mood != "auto", "places": named, "parts": len(places),
            "energy": round(sum(s.get("arousal", 0.0) * s["frames"] for s in segments) / max(sum(s["frames"] for s in segments), 1), 2),
            "sections": len({s.get("section", 0) for s in segments}),
            "transitions": TRANSITIONS[order.transitions],
        }
        job["shots"] = [{"clip": s["clip"], "seconds": round(s["frames"] / fps, 2), "energy": s.get("arousal"),
                         "day": s.get("place") if s.get("place") in named else None,
                         "thumb": footage.thumb_url(lib.name, s["clip"])} for s in segments]
        # How energetic the song is over the film, beat by beat, and where its sections change.
        begin, finish = float(order.start), float(order.start) + edit["duration"]
        job["energy"] = {
            "seconds": round(edit["duration"], 2),
            "points": [[round(t - begin, 2), a] for t, a in zip(beats["beat_times"], beats["beat_arousal"])
                       if begin <= t <= finish],
            "sections": [round(t - begin, 2) for t in beats["section_times"] if begin < t < finish],
        }

        job.update(stage="render", title="Rendering the film", detail="")

        def rendered(line):
            if "loading the painting model" in line:
                job.update(title="Painting the transitions", detail="Loading the model" + (
                    ". The first time it downloads 2.4 GB" if "downloading" in line else ""))
            if "lining" in line:
                job.update(detail="Lining the shots up so their skylines meet")
            if "blended" in line:
                job.update(detail=line.strip().replace("blended", "Transition").replace("/", " of ").replace(" transitions", ""))
                return
            if "rendered" in line:
                job.update(detail=line.strip().replace("rendered", "Shot").replace("/", " of ").replace(" segments", ""))
        film = run_dir / "film.mp4"
        run(engine(config, "render", run_dir / "edit.json", "--out", film), log, rendered)
        subprocess.run([ffmpeg_path(), "-v", "error", "-y", "-ss", "1.0", "-i", str(film), "-frames:v", "1", "-q:v", "3",
                        str(run_dir / "poster.jpg")], capture_output=True)
        job.update(state="done", video=f"/films/{run_dir.name}/film.mp4", poster=f"/films/{run_dir.name}/poster.jpg")
    except Stopped:
        job.update(state="stopped")
    except Failed as error:
        job.update(state="error", title="This film could not be made", detail=str(error))
    except Exception as error:  # a fault in the app itself: say where the details are
        log.write(f"{type(error).__name__}: {error}\n")
        job.update(state="error", title="Something went wrong", detail=f"The details are in {run_dir / 'log.txt'}")
    finally:
        log.close()
        job["finished"] = time.time()


def new_run():
    folder = FILMS / time.strftime("%Y%m%d-%H%M%S")
    folder.mkdir(parents=True, exist_ok=True)
    return folder
