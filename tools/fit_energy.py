"""Fits the song-energy formula to listeners' ratings, so that it is measured and not chosen.

Usage:
    .venv/bin/python tools/fit_energy.py measure    # once: measure every DEAM clip (a few minutes)
    .venv/bin/python tools/fit_energy.py fit        # compare formulas, write beatcut/energy_model.json

DEAM (Aljanaki, Yang and Soleymani 2017) has 1,802 pieces of music for which listeners rated, twice a
second, how energetic the music sounded (arousal, from -1 to 1): 1,744 clips of 45 s rated from second 15
on, and 58 whole songs. This script measures each piece exactly as the app measures a song
(beatcut.beats.frame_measures), then asks which measures predict the ratings.

Two questions are kept apart, because the app needs both and they have different answers:
  between songs   which songs are more energetic than others (one number per song)
  within a song   where a song is more energetic than its own average (the curve over time)
Every comparison is made on songs the formula was not fitted on (five folds, split by song).

The dataset goes in data/deam (see README); it is not part of the repository.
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
import os
WINDOW = float(os.environ.get("FIT_WINDOW", 3.0))  # seconds of sound before each rating that are averaged:
                                                   # ratings trail the music; 1, 3 and 6 s were compared
MEASURES = DEAM / ("measures.npz" if WINDOW == 3.0 else f"measures_{WINDOW:g}s.npz")
MODEL = ROOT / "beatcut" / "energy_model.json"
NAMES = ("level", "flux", "centroid", "tempo")


def ratings():
    """{song id: (times in seconds, arousal ratings)} from the ratings averaged over listeners."""
    path = next(DEAM.glob("annotations/**/annotations averaged per song/dynamic*/arousal.csv"))
    found = {}
    with open(path, newline="") as handle:
        rows = csv.reader(handle)
        header = next(rows)
        times = np.array([int(name.split("_")[1][:-2]) / 1000.0 for name in header[1:]])
        for row in rows:
            values = np.array([float(v) for v in row[1:] if v.strip()])
            found[int(row[0])] = (times[:len(values)], values)
    return found


def measure(job):
    """The measures of one piece, averaged over the WINDOW seconds before each rating."""
    song, path, times = job
    import librosa

    from beatcut.beats import HOP, SAMPLE_RATE, frame_measures, load_audio
    y = load_audio(path)
    if y.size < SAMPLE_RATE * 10:
        return None
    frames = frame_measures(y)
    tempo = float(np.atleast_1d(librosa.beat.beat_track(onset_envelope=frames["flux"], sr=SAMPLE_RATE,
                                                        hop_length=HOP, trim=False)[0])[0])
    rate = SAMPLE_RATE / HOP
    rows = []
    for t in times:
        a, b = int(max(t - WINDOW, 0) * rate), int(t * rate)
        if b > len(frames["level"]) or b - a < rate:
            rows.append([np.nan] * 3)
        else:
            rows.append([float(frames[name][a:b].mean()) for name in ("level", "flux", "centroid")])
    whole = [float(np.median(frames[name])) for name in ("level", "flux", "centroid")]
    return song, np.array(rows), np.array(whole), tempo


def do_measure():
    rated = ratings()
    audio = {int(p.stem): p for p in DEAM.glob("audio/**/*.mp3")}
    jobs = [(song, str(audio[song]), times) for song, (times, _) in rated.items() if song in audio]
    print(f"{len(rated)} rated pieces, {len(audio)} sound files, measuring {len(jobs)}", flush=True)
    songs, rows, wholes, tempi, targets, when = [], [], [], [], [], []
    with Pool(6) as pool:
        for n, result in enumerate(pool.imap_unordered(measure, jobs, chunksize=8), 1):
            if result is not None:
                song, values, whole, tempo = result
                times, arousal = rated[song]
                keep = np.isfinite(values).all(axis=1)
                songs.append(np.full(keep.sum(), song))
                rows.append(values[keep])
                wholes.append(np.tile(whole, (keep.sum(), 1)))
                tempi.append(np.full(keep.sum(), tempo))
                targets.append(arousal[keep])
                when.append(times[keep])
            if n % 200 == 0:
                print(f"  {n} of {len(jobs)}", flush=True)
    np.savez_compressed(MEASURES, song=np.concatenate(songs), moment=np.concatenate(rows),
                        whole=np.concatenate(wholes), tempo=np.concatenate(tempi),
                        arousal=np.concatenate(targets), time=np.concatenate(when))
    print(f"written to {MEASURES}")


def columns(data):
    """Everything a formula may use, as named columns with one row per rating."""
    moment, whole = data["moment"], data["whole"]
    tempo = np.log2(np.clip(data["tempo"], 30, 300))
    cols = {"tempo": tempo}
    for i, name in enumerate(("level", "flux", "centroid")):
        cols[name] = whole[:, i]                       # the song as a whole
        cols[name + " now"] = moment[:, i] - whole[:, i]  # this moment against the song as a whole
    return cols


def ridge(x, y, strength=1.0):
    mean, spread = x.mean(axis=0), x.std(axis=0) + 1e-9
    z = (x - mean) / spread
    weights = np.linalg.solve(z.T @ z + strength * np.eye(z.shape[1]), z.T @ (y - y.mean()))
    return {"mean": mean, "spread": spread, "weights": weights, "offset": float(y.mean())}


def predict(model, x):
    return ((x - model["mean"]) / model["spread"]) @ model["weights"] + model["offset"]


def scores(song, truth, guess):
    """Agreement with the ratings: over everything, between songs, and within songs over time."""
    ids = np.unique(song)
    means = np.array([[truth[song == s].mean(), guess[song == s].mean()] for s in ids])
    within = []
    for s in ids:
        t, g = truth[song == s], guess[song == s]
        if len(t) >= 20 and t.std() > 0.03 and g.std() > 1e-9:  # only pieces whose rating moves at all
            within.append(np.corrcoef(t, g)[0, 1])
    r = lambda a, b: float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else float("nan")
    return r(truth, guess), r(means[:, 0], means[:, 1]), float(np.mean(within)) if within else float("nan"), len(within)


def cross_validated(cols, names, song, truth, folds=5):
    ids = np.unique(song)
    order = np.random.default_rng(0).permutation(ids)
    x = np.stack([cols[n] for n in names], axis=1)
    guess = np.zeros(len(truth))
    for k in range(folds):
        held = np.isin(song, order[k::folds])
        guess[held] = predict(ridge(x[~held], truth[~held]), x[held])
    return guess


def hand_formula(data):
    """The formula the app used before this fit: half tempo (70 to 140 BPM), half loudness within the song."""
    guess = np.zeros(len(data["arousal"]))
    for s in np.unique(data["song"]):
        rows = data["song"] == s
        level = data["moment"][rows, 0]
        quiet, loud = np.percentile(level, [5, 95])
        loudness = np.clip(0.5 + (level - 0.5 * (quiet + loud)) / max(loud - quiet, 6.0), 0, 1)
        guess[rows] = 0.5 * np.clip((data["tempo"][rows] - 70) / 70, 0, 1) + 0.5 * loudness
    return guess


def two_part(data, cols, train):
    """The formula the app uses, fitted on the pieces in `train` (a mask over ratings).

    Level of the song: a line through the pieces' mean rating against the brightness of their sound.
    Ups and downs within a song: how the rating moves around the piece's own mean when loudness and
    brightness move around the piece's own level. This part is fitted on the whole songs only; in a
    45-second clip little changes, and the clips would outvote the songs thirty to one.
    """
    song, truth = data["song"], data["arousal"]
    ids = np.unique(song[train])
    means = np.array([[cols["centroid"][song == s][0], truth[song == s].mean()] for s in ids])
    slope, offset = np.polyfit(means[:, 0] - means[:, 0].mean(), means[:, 1], 1)
    x, y = [], []
    for s in ids[ids > 2000]:
        rows = song == s
        x.append(np.stack([cols["level now"][rows], cols["centroid now"][rows]], axis=1))
        y.append(truth[rows] - truth[rows].mean())
    x, y = np.concatenate(x), np.concatenate(y)
    per_db, per_octave = np.linalg.lstsq(x - x.mean(axis=0), y, rcond=None)[0]
    return {"centroid": float(means[:, 0].mean()), "offset": float(offset), "per_octave_song": float(slope),
            "per_db": float(per_db), "per_octave": float(per_octave)}


def apply(model, cols):
    return (model["offset"] + model["per_octave_song"] * (cols["centroid"] - model["centroid"])
            + model["per_db"] * cols["level now"] + model["per_octave"] * cols["centroid now"])


def whole_songs(song, truth, guess):
    """Mean agreement over time within each of the 58 whole songs."""
    return float(np.mean([np.corrcoef(truth[song == s], guess[song == s])[0, 1] for s in np.unique(song[song > 2000])]))


def do_fit():
    data = dict(np.load(MEASURES))
    song, truth = data["song"], data["arousal"]
    cols = columns(data)
    print(f"{len(np.unique(song))} pieces, {len(truth)} ratings, averaging window {WINDOW:g} s\n")
    print(f"{'formula':58s} {'all':>6} {'between':>8} {'in songs':>9}")
    def line(name, guess):
        s = scores(song, truth, guess)
        steady = np.mean([guess[song == x].std() for x in np.unique(song[song > 2000])]) < 1e-9
        print(f"{name:58s} {s[0]:6.2f} {s[1]:8.2f} {'    -' if steady else f'{whole_songs(song, truth, guess):9.2f}'}")
        return s
    line("before: half tempo, half loudness within the song", hand_formula(data))
    for names in [("tempo",), ("level",), ("flux",), ("centroid",), ("level now",), ("flux now",), ("centroid now",),
                  ("tempo", "level", "flux", "centroid"), ("centroid", "level now"),
                  ("centroid", "level now", "centroid now"),
                  ("tempo", "level", "flux", "centroid", "level now", "flux now", "centroid now")]:
        line(" + ".join(names), cross_validated(cols, names, song, truth))

    # The formula for the app, checked the same way: fitted on four fifths of the pieces, tried on the rest.
    order = np.random.default_rng(0).permutation(np.unique(song))
    guess = np.zeros(len(truth))
    for k in range(5):
        held = np.isin(song, order[k::5])
        guess[held] = apply(two_part(data, cols, ~held), {n: c[held] for n, c in cols.items()})
    checked = line("for the app: song brightness; loudness and brightness now", guess)
    print("\nall: every rating; between: the pieces' means; in songs: over time within each of the 58 whole "
          "songs.\nEvery number is a correlation with listeners' ratings on pieces the formula was not fitted on.")

    model = two_part(data, cols, np.ones(len(truth), dtype=bool))
    levels = np.array([apply(model, {n: c[song == s][:1] * (0 if n.endswith("now") else 1) for n, c in cols.items()})[0]
                       for s in np.unique(song)])
    model["scale"] = [float(v) for v in np.percentile(levels, [5, 95])]
    model["checked"] = {"between_songs": round(checked[1], 2), "within_whole_songs": round(whole_songs(song, truth, guess), 2),
                        "pieces": int(len(np.unique(song))), "ratings": int(len(truth)), "window_s": WINDOW}
    model["source"] = ("Fitted by tools/fit_energy.py on DEAM (Aljanaki, Yang and Soleymani 2017, "
                       "doi:10.1371/journal.pone.0173392). Arousal is on DEAM's scale of -1 to 1; `scale` holds the "
                       "values the formula gives the calmest and the most energetic 5% of the pieces.")
    MODEL.write_text(json.dumps(model, indent=1) + "\n")
    print(f"\nwritten to {MODEL}:")
    print(json.dumps({k: v for k, v in model.items() if k != "source"}, indent=1))


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in ("measure", "fit"):
        raise SystemExit(__doc__)
    do_measure() if sys.argv[1] == "measure" else do_fit()
