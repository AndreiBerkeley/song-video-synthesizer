"""Checks how well the song's mood (sad to happy) can be read from the sound, against listeners' ratings.

Usage:
    .venv/bin/python tools/fit_mood.py measure   # once: a few minutes
    .venv/bin/python tools/fit_mood.py fit

DEAM (see tools/fit_energy.py) also holds, for each of its 1,802 pieces, how positive listeners found it
(valence). The app reads mood as how major the song sounds (beatcut.beats.detect_key). This script asks how
well that follows the ratings, and whether the measures that predict energy say anything about mood too.
Every comparison is made on pieces the formula was not fitted on (five folds).
"""
import csv
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
DEAM = ROOT / "data" / "deam"
MEASURES = DEAM / "mood_measures.npz"
MODEL = ROOT / "beatcut" / "mood_model.json"


def ratings():
    """{song id: mean valence over the piece}, from the per-second ratings averaged over listeners."""
    path = next(DEAM.glob("annotations/**/annotations averaged per song/dynamic*/valence.csv"))
    with open(path, newline="") as handle:
        rows = csv.reader(handle)
        next(rows)
        return {int(row[0]): float(np.mean([float(v) for v in row[1:] if v.strip()])) for row in rows}


def measure(job):
    song, path = job
    import librosa

    from beatcut.beats import HOP, SAMPLE_RATE, detect_key, frame_measures, load_audio
    y = load_audio(path)
    if y.size < SAMPLE_RATE * 10:
        return None
    _, major = detect_key(librosa.feature.chroma_cqt(y=y, sr=SAMPLE_RATE, hop_length=HOP * 4))
    frames = frame_measures(y)
    tempo = float(np.atleast_1d(librosa.beat.beat_track(onset_envelope=frames["flux"], sr=SAMPLE_RATE,
                                                        hop_length=HOP, trim=False)[0])[0])
    return song, major, float(np.median(frames["centroid"])), float(np.median(frames["flux"])), tempo


def do_measure():
    rated = ratings()
    audio = {int(p.stem): p for p in DEAM.glob("audio/**/*.mp3")}
    jobs = [(song, str(audio[song])) for song in rated if song in audio]
    rows = []
    with Pool(3) as pool:
        for n, result in enumerate(pool.imap_unordered(measure, jobs, chunksize=8), 1):
            if result is not None:
                rows.append(result)
            if n % 300 == 0:
                print(f"  {n} of {len(jobs)}", flush=True)
    rows = np.array(sorted(rows))
    np.savez_compressed(MEASURES, song=rows[:, 0].astype(int), major=rows[:, 1], centroid=rows[:, 2],
                        flux=rows[:, 3], tempo=rows[:, 4], valence=np.array([rated[int(s)] for s in rows[:, 0]]))
    print(f"written to {MEASURES}")


def do_fit():
    data = dict(np.load(MEASURES))
    truth = data["valence"]
    cols = {"how major": data["major"], "brightness": data["centroid"], "flux": data["flux"],
            "tempo": np.log2(np.clip(data["tempo"], 30, 300))}
    order = np.random.default_rng(0).permutation(len(truth))
    print(f"{len(truth)} pieces\n\n{'read from':44s} {'agreement with ratings':>24}")
    for names in [("how major",), ("brightness",), ("flux",), ("tempo",), ("how major", "brightness"),
                  ("how major", "brightness", "flux", "tempo")]:
        x = np.stack([cols[n] for n in names], axis=1)
        guess = np.zeros(len(truth))
        for k in range(5):
            held = np.zeros(len(truth), dtype=bool)
            held[order[k::5]] = True
            a = np.column_stack([x[~held], np.ones((~held).sum())])
            guess[held] = np.column_stack([x[held], np.ones(held.sum())]) @ np.linalg.lstsq(a, truth[~held], rcond=None)[0]
        print(f"{' + '.join(names):44s} {np.corrcoef(truth, guess)[0, 1]:24.2f}")
    major = data["major"] > 0.5
    print(f"\npieces read as major: {major.mean():.0%}; their mean rating {truth[major].mean():+.2f}, "
          f"of those read as minor {truth[~major].mean():+.2f} (scale -1 to 1)")
    print("(agreement: correlation with listeners' mean rating of each piece, on pieces not used for the fit)")

    # What the app uses: a line through the ratings against the brightness of the sound. How major the piece
    # sounds adds nothing measurable, so it is left out.
    centroid = data["centroid"]
    slope, offset = np.polyfit(centroid - centroid.mean(), truth, 1)
    levels = offset + slope * (centroid - centroid.mean())
    guess = np.zeros(len(truth))
    for k in range(5):
        held = np.zeros(len(truth), dtype=bool)
        held[order[k::5]] = True
        b, a = np.polyfit(centroid[~held] - centroid[~held].mean(), truth[~held], 1)
        guess[held] = a + b * (centroid[held] - centroid[~held].mean())
    model = {"centroid": float(centroid.mean()), "offset": float(offset), "per_octave": float(slope),
             "scale": [float(v) for v in np.percentile(levels, [5, 95])],
             "checked": {"agreement": round(float(np.corrcoef(truth, guess)[0, 1]), 2),
                         "how_major_alone": round(float(np.corrcoef(truth, data["major"])[0, 1]), 2), "pieces": int(len(truth))},
             "source": ("Fitted by tools/fit_mood.py on DEAM (Aljanaki, Yang and Soleymani 2017). Valence is on DEAM's scale of "
                        "-1 to 1; `scale` holds the values the formula gives the saddest and the happiest 5% of the pieces.")}
    MODEL.write_text(json.dumps(model, indent=1) + "\n")
    print(f"\nwritten to {MODEL}: {json.dumps({k: v for k, v in model.items() if k != 'source'})}")


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in ("measure", "fit"):
        raise SystemExit(__doc__)
    do_measure() if sys.argv[1] == "measure" else do_fit()
