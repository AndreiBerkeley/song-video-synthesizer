"""Make films from other folders through the running app and check each result against its own edit list."""
import json, sys, time, urllib.request, subprocess, re
from pathlib import Path
import numpy as np
from _here import APP, BASE
def call(path, body=None):
    req = urllib.request.Request(BASE + path, data=None if body is None else json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        return json.load(urllib.request.urlopen(req))
    except urllib.error.HTTPError as e:
        return {"state": "refused", "error": e.read().decode()[:300]}
def film_facts(path):
    sys.path.insert(0, str(APP))
    from beatcut.media import ffmpeg_path
    out = subprocess.run([ffmpeg_path(), "-i", str(path)], capture_output=True, text=True).stderr
    dur = re.search(r"Duration: (\d+):(\d+):([\d.]+)", out); size = re.search(r"Video:.*?(\d{3,5})x(\d{3,5})", out); fps = re.search(r"([\d.]+) fps", out)
    return {"seconds": int(dur.group(1)) * 3600 + int(dur.group(2)) * 60 + float(dur.group(3)) if dur else None, "size": size.group(0)[-9:] if size else None,
            "fps": float(fps.group(1)) if fps else None, "audio": "Audio:" in out}
for spec in sys.argv[1:]:
    folder, song, style, length = (spec.split(":") + ["60"])[:4]   # song: its id in the app
    scan = call(f"/api/folder?path={urllib.request.quote(folder)}")
    if "clips" not in scan: print(Path(folder).name, "SCAN FAILED", scan); continue
    t0 = time.time()
    job = call("/api/generate", {"folder": folder, "song": song, "transitions": style, "length": float(length)})
    while job.get("state") == "running":
        time.sleep(2); job = call("/api/job")
    name = f"{Path(folder).name:14s} {song:7s} {style:8s} {length:>3s}s"
    if job.get("state") != "done":
        print(name, "->", job.get("state"), "|", (job.get("error") or job.get("detail") or "")[:260], flush=True); continue
    run = APP / "cache/films" / job["run"]
    edit = json.load(open(run / "edit.json")); seg = edit["segments"]; fps = edit["fps"]
    facts = film_facts(run / "film.mp4")
    planned = sum(s["frames"] for s in seg) / fps
    order = [s["clip"] for s in seg]
    index = json.load(open(next((APP / "cache/library").glob(f"{scan['key']}/index.json"))))
    inside = all(s["start"] - s.get("handle_in", 0) / fps >= -1e-3 and s["start"] + (s["frames"] + s.get("handle_out", 0)) / fps <= index[s["clip"]]["seconds"] + 0.05 for s in seg)
    print(name, f"-> {len(seg)} shots from {len(set(order))} of {len(scan['clips'])} clips, {time.time() - t0:.0f}s | film {facts['seconds']:.2f}s vs planned {planned:.2f}s, {facts['size']}, {facts['fps']} fps, audio {facts['audio']} | "
          f"no clip twice {len(set(order)) == len(order)}, shots inside their clips {inside}, days {len({s.get('place') for s in seg})} | kinds now {sum(1 for c in call(f'/api/folder?path={urllib.request.quote(folder)}')['clips'] if c['kind'])}", flush=True)
