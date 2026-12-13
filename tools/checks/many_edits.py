"""Whole edits (song analysis + choice of shots) of the road trip for many different songs, as the app makes them."""
import sys, json, glob, os, subprocess, tempfile, yaml
import numpy as np
from pathlib import Path
from _here import APP, DEAM, OUT, library
LIB = library()
ids = [int(a) for a in sys.argv[1:]]
r = lambda x, y: float(np.corrcoef(x, y)[0, 1]) if len(x) > 3 and np.std(x) > 0 and np.std(y) > 0 else float("nan")
out_rows = []
for song in ids:
    for style in ("cuts", "dissolve"):
        out = Path(tempfile.mkdtemp(prefix="me_")); pace = 1.5 if style == "dissolve" else 1.0
        full = song > 2000
        cfg = {"paths": {"originals": str(LIB / "proxies"), "proxies": str(LIB / "proxies"), "scores": str(LIB / "scores"), "content": str(LIB / "content"),
                         "song": str(DEAM / f"{song}.mp3"), "out": str(out)},
               "beats": {"mood": "auto", "shot_range": [6.0 * pace, 2.5 * pace], "shot_limits": [2.0 * pace, 8.0 * pace], "song_start": 30.0 if full else 0.0, "max_duration": 60.0 if full else None},
               "selection": {"skip": [], "split": "days", "story_weights": {"dissolve": 2.0 if style == "dissolve" else 1.0, "section": 0.75, "pairing_energy": 0.5, "content": 1.0}},
               "render": {"transition": "cut" if style == "cuts" else "dissolve", "dissolve": {"energy": 0.6}}}
        (out / "config.yaml").write_text(yaml.safe_dump(cfg))
        p = subprocess.run([str(APP / ".venv/bin/python"), "-m", "beatcut", "--config", str(out / "config.yaml"), "edit", "--out", str(out / "edit.json")], cwd=APP, capture_output=True, text=True)
        if p.returncode:
            print(song, style, "FAILED", (p.stdout + p.stderr)[-300:], flush=True); out_rows.append({"song": song, "style": style, "failed": True}); continue
        e = json.load(open(out / "edit.json")); seg = e["segments"]; fps = e["fps"]
        L = np.array([s["frames"] / fps for s in seg]); en = np.array([s["arousal"] for s in seg]); cam = np.array([s.get("camera", 0) for s in seg])
        alike = np.array([s["content_alike"] for s in seg[1:]], float)
        row = {"song": song, "style": style, "shots": len(seg), "film": round(e["duration"], 1), "planned": e["planned"], "min": round(float(L.min()), 1), "max": round(float(L.max()), 1),
               "mood": e["mood"], "energy": [round(float(en.min()), 2), round(float(en.max()), 2)], "light": round(float(np.mean([s["lightness"] for s in seg])), 3),
               "camera": round(float(cam.mean()), 3), "r_energy_len": round(r(en, L), 2), "r_energy_cam": round(r(en, cam), 2), "days": len({s["clip"][4:12] for s in seg}),
               "distinct": len({s["clip"] for s in seg}) == len(seg), "ordered": [s["clip"] for s in seg] == sorted(s["clip"] for s in seg),
               "alike": round(float(alike.mean()), 2), "shortened": "shortened" in p.stdout}
        if style == "dissolve": d = np.array([2 * s["handle_in"] / fps for s in seg[1:]]); row["dissolve"] = [round(float(d.min()), 1), round(float(d.max()), 1)]; row["r_energy_dissolve"] = round(r(en[1:], d), 2)
        out_rows.append(row); print(json.dumps(row), flush=True)
json.dump(out_rows, open(OUT / "many_edits.json", "w"))
