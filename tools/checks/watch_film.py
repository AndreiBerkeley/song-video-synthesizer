"""'Watch and listen to' a finished film by measurement: where the picture really cuts, and where the beats of its own sound track really are."""
import sys, json, subprocess, warnings
warnings.filterwarnings("ignore")
import numpy as np, cv2, librosa
from _here import APP
from beatcut.media import ffmpeg_path
for run in sys.argv[1:]:
    d = str(APP / "cache" / "films" / run)
    e = json.load(open(d + "/edit.json")); fps = e["fps"]
    cap = cv2.VideoCapture(d + "/film.mp4"); prev = None; diffs = []
    while True:
        ok, f = cap.read()
        if not ok: break
        g = cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (160, 90)).astype(np.float32)
        diffs.append(0.0 if prev is None else float(np.abs(g - prev).mean())); prev = g
    diffs = np.array(diffs); n = len(diffs)
    planned = np.cumsum([s["frames"] for s in e["segments"]])[:-1]
    base = np.median(diffs) + 1e-6
    seen = [int(c) for c in planned if diffs[max(c - 1, 0):c + 2].max() > 4 * base]          # a jump in the picture at the planned frame
    raw = subprocess.run([ffmpeg_path(), "-v", "error", "-i", d + "/film.mp4", "-ac", "1", "-ar", "22050", "-f", "f32le", "-"], capture_output=True).stdout
    y = np.frombuffer(raw, np.float32)
    _, beats = librosa.beat.beat_track(y=y, sr=22050, trim=False)
    bt = librosa.frames_to_time(beats, sr=22050)
    off = np.array([np.min(np.abs(bt - c / fps)) for c in planned])
    dark = int((np.array([0])).sum())
    print(f"{run}: {n} frames = {n / fps:.2f}s picture, {len(y) / 22050:.2f}s sound | planned cuts {len(planned)}, seen as a jump in the picture {len(seen)} | "
          f"each cut to the nearest beat heard in the film's own sound: median {np.median(off) * 1000:.0f} ms, worst {off.max() * 1000:.0f} ms | frozen stretches (20+ identical frames): {int(sum(1 for i in range(20, n) if diffs[i - 19:i + 1].max() < 0.02))}")
