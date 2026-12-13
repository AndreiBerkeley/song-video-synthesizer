"""Run the song analysis and shot planning, as the app does, on many songs of the DEAM set; check every plan."""
import sys, os, json, glob, time, warnings, traceback
import numpy as np
warnings.filterwarnings("ignore")
from _here import APP, DEAM, OUT, library
from beatcut import beats as B, transitions
from beatcut.analysis import load_scores
from beatcut.selection import longest_shot
from beatcut.config import DEFAULTS
FPS = 30
files = {int(os.path.basename(p)[:-4]): p for p in glob.glob(str(DEAM / "*.mp3"))}
ids = sorted(files)
short = [i for i in ids if i <= 2000][:: int(sys.argv[1]) if len(sys.argv) > 1 else 30]
full = [i for i in ids if i > 2000][:: int(sys.argv[2]) if len(sys.argv) > 2 else 3]
scores = load_scores(library() / "scores")
import copy
sel = copy.deepcopy(DEFAULTS["selection"])
caps = {"cuts": longest_shot(scores, sel, 0.0), "dissolve": longest_shot(scores, sel, 0.5)}
print("shot caps from the footage:", caps, flush=True)
rows = []
for n, song in enumerate(short + full):
    is_full = song > 2000
    row = {"song": song, "full": is_full}
    try:
        t0 = time.time()
        b = B.detect_beats(files[song])
        row["seconds"] = round(time.time() - t0, 1)
        times = np.asarray(b["beat_times"], float)
        gaps = np.diff(times)
        row.update(duration=round(float(b["duration"]), 1), tempo=round(float(b["tempo"]), 1), beats=len(times),
                   gap_cv=round(float(np.std(gaps) / np.mean(gaps)), 3) if len(gaps) > 2 else None,
                   sections=len(b["section_beats"]), energy_from=b.get("energy_from"))
        start = 30.0 if is_full else 0.0
        length = 60.0 if is_full else None
        for style in ("cuts", "dissolve"):
            pace = 1.5 if style == "dissolve" else 1.0
            limits = [2.0 * pace, 8.0 * pace]
            if caps[style] < limits[1]:
                limits = [min(limits[0], 0.5 * caps[style]), caps[style]]
            bb = dict(b)
            tone = B.song_valence(bb, "auto")
            bb["beat_arousal"] = B.film_energy(bb, tone, start, length, 0.0)
            from beatcut.cli import squeezed
            slots = B.make_music_slots(bb, FPS, tuple(squeezed((6.0 * pace, 2.5 * pace), limits)), tuple(limits), start, length, 0.0)
            if style == "dissolve":
                transitions.plan(slots, FPS, 0.5, 4.0, 0.6)
            lens = np.array([s.frames / FPS for s in slots])
            ar = np.array([s.arousal for s in slots])
            asked = (min(b["duration"], start + length) if length else b["duration"]) - start
            bars = times[int(b["bar_phase"])::int(b["beats_per_bar"])]
            starts = np.array([s.start + start for s in slots[1:]])
            off = np.array([np.min(np.abs(bars - c)) for c in starts]) if len(starts) and len(bars) else np.array([0.0])
            bar = float(np.median(np.diff(bars))) if len(bars) > 2 else None
            r = {"shots": len(slots), "min": round(float(lens.min()), 2), "max": round(float(lens.max()), 2), "limits": [round(v, 2) for v in limits],
                 "film": round(float(lens.sum()), 2), "asked": round(float(asked), 2), "bar": None if bar is None else round(bar, 2),
                 "off_bar_max": round(float(off.max()), 3), "energy": [round(float(ar.min()), 2), round(float(ar.max()), 2)],
                 "tone": round(float(tone), 2),
                 "r_len_energy": round(float(np.corrcoef(lens, ar)[0, 1]), 2) if len(slots) > 3 and lens.std() > 0 and ar.std() > 0 else None,
                 "contiguous": bool(all(abs(slots[i].start + slots[i].frames / FPS - slots[i + 1].start) < 1e-6 for i in range(len(slots) - 1)))}
            if style == "dissolve":
                hi = np.array([s.handle_in for s in slots]); ho = np.array([s.handle_out for s in slots]); fr = np.array([s.frames for s in slots])
                d = 2 * hi[1:] / FPS
                r.update(dissolve=[round(float(d.min()), 2), round(float(d.max()), 2)] if len(d) else None,
                         handles_fit=bool(np.all(hi + ho <= fr)), handles_pair=bool(np.all(ho[:-1] == hi[1:])), edge_handles=[int(hi[0]), int(ho[-1])],
                         cuts_instead=int((d == 0).sum()))
            row[style] = r
    except Exception as e:
        row["error"] = f"{type(e).__name__}: {e}"; row["trace"] = traceback.format_exc()[-600:]
    rows.append(row)
    print(n + 1, len(short) + len(full), json.dumps({k: v for k, v in row.items() if k != "trace"}), flush=True)
json.dump(rows, open(OUT / "many_songs.json", "w"), indent=1)
