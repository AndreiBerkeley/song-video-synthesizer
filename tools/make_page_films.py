"""Make the films of the project page again, from the same videos and songs, and say whether they came out the same.

    .venv/bin/python run.py                                       (in another terminal: the app must be running)
    .venv/bin/python tools/make_page_films.py ~/Videos/the-trip

The recipe is site/films.json: which videos were left out, and for each film the song, the style and the
shots we got. The songs are named by their contents, so upload the same two audio files in the app first.
The films land in cache/films/<run>/film.mp4 like any other film made by the app.
"""
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASE = "http://127.0.0.1:" + __import__("os").environ.get("PORT", "7860")


def call(path, body=None):
    request = urllib.request.Request(BASE + path, data=None if body is None else json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(request))


def main():
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    folder = str(Path(sys.argv[1]).expanduser().resolve())
    recipe = json.loads((ROOT / "site" / "films.json").read_text())
    try:
        found = call("/api/folder?path=" + urllib.parse.quote(folder))
    except urllib.error.URLError:
        raise SystemExit("The app is not running. Start it with: .venv/bin/python run.py")

    # The same videos? By name and by size: a copy made with other settings is not the same video.
    ours, theirs = recipe["videos"], {clip["id"]: clip for clip in found["clips"]}
    missing = sorted(set(ours) - set(theirs))
    extra = sorted(set(theirs) - set(ours))
    index = json.loads((ROOT / "cache" / "library" / found["key"] / "index.json").read_text())
    changed = sorted(name for name in set(ours) & set(theirs) if int(index[name]["signature"].split("|")[0]) != ours[name]["bytes"])
    print(f"{len(theirs)} videos in the folder; ours had {len(ours)}.")
    for label, names in (("missing here", missing), ("not in ours", extra), ("same name, different file", changed)):
        if names:
            print(f"  {len(names)} {label}: {', '.join(names[:4])}{' ...' if len(names) > 4 else ''}")
    if missing or extra or changed:
        print("  The films can still be made, but they will not be the same as ours.")
    if not found.get("recognised") and not found.get("looking"):
        print("  The recognition model is not on this computer (tools/get_models.py): the app will choose somewhat different shots.")

    for name, film in recipe["films"].items():
        try:
            urllib.request.urlopen(f"{BASE}/api/song/{film['song']}/audio").close()
        except urllib.error.HTTPError:
            print(f"{name}: upload the song '{film['song_title']}' in the app first (the same file we used), then run this again.")
            continue
        started = time.time()
        job = call("/api/generate", {"folder": folder, "song": film["song"], "transitions": film["transitions"],
                                     "start": film["start"], "length": film["length"], "skip": recipe["left_out"]["clips"]})
        while job["state"] == "running":
            time.sleep(2)
            job = call("/api/job")
        if job["state"] != "done":
            print(f"{name}: {job.get('title')}. {job.get('detail')}")
            continue
        run = ROOT / "cache" / "films" / job["run"]
        edit = json.loads((run / "edit.json").read_text())
        made = [[s["clip"], s["start"], s["frames"]] for s in edit["segments"]]
        same = sum(1 for a, b in zip(made, film["shots"]) if a == b)
        verdict = "the same film as ours" if made == film["shots"] else f"{same} of {len(film['shots'])} shots the same as ours"
        print(f"{name}: {verdict} ({len(made)} shots, {time.time() - started:.0f} s)  ->  {run / 'film.mp4'}", flush=True)


if __name__ == "__main__":
    main()
