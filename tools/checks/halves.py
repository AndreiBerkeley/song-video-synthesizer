"""Split the trip's videos into two halves, make a film from each half separately through the app, and compare."""
import json, sys, time, urllib.request, random
from collections import Counter
from pathlib import Path
import numpy as np
from _here import APP, BASE, OUT, library, trip
from beatcut import transitions
FOLDER = str(trip())
SONGS = {a.split("=")[0]: a.split("=")[1] for a in sys.argv[1:] if "=" in a}   # name=song id in the app, e.g. sad=e06861...
def call(path, body=None):
    req = urllib.request.Request(BASE + path, data=None if body is None else json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req))
clips = [c["id"] for c in call(f"/api/folder?path={urllib.request.quote(FOLDER)}")["clips"]]   # in filming order
rng = random.Random(180)
shuffled = clips[:]; rng.shuffle(shuffled)
splits = {"random": (set(shuffled[: len(clips) // 2]), set(shuffled[len(clips) // 2:])),
          "every other": (set(clips[0::2]), set(clips[1::2])),
          "first / second half of the trip": (set(clips[: len(clips) // 2]), set(clips[len(clips) // 2:]))}
footage = transitions.Footage(library() / "proxies", 30, 640, 360, "crop")
r = lambda x, y: float(np.corrcoef(x, y)[0, 1]) if len(x) > 2 and np.std(x) > 0 and np.std(y) > 0 else float("nan")
def make(song, style, keep):
    skip = [c for c in clips if c not in keep]
    job = call("/api/generate", {"folder": FOLDER, "song": SONGS[song], "transitions": style, "length": 60, "skip": skip})
    while job["state"] == "running":
        time.sleep(2); job = call("/api/job")
    if job["state"] != "done": return None, job
    return job["run"], json.load(open(APP / "cache/films" / job["run"] / "edit.json"))
def facts(e, keep):
    seg = e["segments"]; fps = e["fps"]
    key = "agreement_before" if e["transition"] == "cut" else "agreement_after"
    _, _, found = transitions.meeting_offsets(footage, seg, fps, 1.12)
    a = np.array([f[key] for f in found]); L = np.array([s["frames"] / fps for s in seg]); ar = np.array([s["arousal"] for s in seg]); cam = np.array([s["camera"] for s in seg])
    al = np.array([s["content_alike"] for s in seg[1:]], float); d = np.array([2 * s["handle_in"] / fps for s in seg[1:]])
    used = [s["clip"] for s in seg]; days = Counter(c[4:12] for c in used)
    return {"film": e["duration"], "planned": e["planned"], "shots": len(seg), "len": (round(float(L.min()), 1), round(float(L.max()), 1)), "days": [days[k] for k in sorted(days)],
            "outside": sum(c not in keep for c in used), "twice": len(used) - len(set(used)), "ordered": used == sorted(used),
            "layout": round(float(a.mean()), 2), "poor": int((a < 0.3).sum()), "alike": round(float(al.mean()), 2), "unrelated": int((al < 0).sum()),
            "fit": round(float(np.mean([s["score"] for s in seg])), 2), "r_cam": round(r(ar, cam), 2), "cam": round(float(cam.mean()), 3), "light": round(float(np.mean([s["lightness"] for s in seg])), 2),
            "dissolve": (round(float(d.min()), 1), round(float(d.max()), 1)) if d.max() > 0 else None, "clips": used}
results = {}
want = [a for a in sys.argv[1:] if "=" not in a] or list(splits)
for name in want:
    a, b = splits[name]
    print(f"\n=== {name}: {len(a)} and {len(b)} videos; days in A {dict(sorted(Counter(c[4:12][-4:] for c in a).items()))}, in B {dict(sorted(Counter(c[4:12][-4:] for c in b).items()))}", flush=True)
    for song in SONGS:
        for style in ("cuts", "dissolve"):
            row = {}
            for label, keep in (("A", a), ("B", b)):
                run, e = make(song, style, keep)
                if run is None: print(song, style, label, "FAILED", e.get("title"), e.get("detail")); continue
                row[label] = dict(facts(e, keep), run=run)
            if len(row) == 2:
                shared = set(row["A"]["clips"]) & set(row["B"]["clips"])
                for label in "AB":
                    f = row[label]
                    print(f"{song:8s}{style:9s}{label}: film {f['film']:.1f}/{f['planned']:.1f}s, {f['shots']} shots {f['len'][0]}-{f['len'][1]}s, per day {f['days']} | from the other half {f['outside']}, a clip twice {f['twice']}, filming order {f['ordered']} | layout {f['layout']} ({f['poor']} poor), shown alike {f['alike']} ({f['unrelated']} unrelated), fit {f['fit']}, energy~camera {f['r_cam']:+.2f}, camera {f['cam']}, light {f['light']}" + (f", dissolves {f['dissolve'][0]}-{f['dissolve'][1]}s" if f["dissolve"] else ""), flush=True)
                print(f"{'':17s}videos in both takes: {len(shared)}", flush=True)
            results[f"{name}|{song}|{style}"] = row
json.dump(results, open(OUT / "halves.json", "w"))
