import json, sys, numpy as np
from _here import OUT
rows = json.load(open(sys.argv[1] if len(sys.argv) > 1 else OUT / "many_songs.json"))
ok = [r for r in rows if "error" not in r]
print(f"{len(rows)} songs ({sum(r['full'] for r in rows)} whole songs with a 60 s film from 0:30, the rest 45 s excerpts used whole); crashed: {len(rows) - len(ok)}")
for r in rows:
    if "error" in r: print("  ERROR", r["song"], r["error"])
t = np.array([r["tempo"] for r in ok]); cv = np.array([r["gap_cv"] or 0 for r in ok])
print("tempo percentiles 0/10/50/90/100:", np.percentile(t, [0, 10, 50, 90, 100]).round(0), "| uneven beat (gap spread > 10%):", int((cv > 0.10).sum()), "| no sections found:", sum(r["sections"] == 0 for r in ok))
for style in ("cuts", "dissolve"):
    R = [r[style] for r in ok]; ids = [r["song"] for r in ok]
    lo = lambda x: min(max(x["tone"] - 0.25, 0.0), 0.5)
    fallback = [i for i, x in zip(ids, R) if x["energy"][0] < lo(x) - 0.011 or x["energy"][1] > lo(x) + 0.511]
    short = [(i, x["min"], x["limits"][0]) for i, x in zip(ids, R) if x["min"] < x["limits"][0] - 0.02]
    long_ = [(i, x["max"], x["limits"][1]) for i, x in zip(ids, R) if x["max"] > 1.15 * x["limits"][1] + 0.02]
    offbar = [i for i, x in zip(ids, R) if x["off_bar_max"] > 0.5 / 30 + 1e-3]
    gap = np.array([x["asked"] - x["film"] for x in R]); bars = np.array([x["bar"] or 0 for x in R])
    rr = np.array([x["r_len_energy"] for x in R if x["r_len_energy"] is not None])
    same = sum(x["min"] == x["max"] for x in R)
    print(f"\n{style}: shots per film {min(x['shots'] for x in R)}-{max(x['shots'] for x in R)} (median {int(np.median([x['shots'] for x in R]))})")
    print(f"  energy outside the mood's band (the fallback): {len(fallback)} {fallback[:12]}")
    print(f"  a shot under the lower limit: {len(short)} {short[:8]}")
    print(f"  a shot over the upper limit by more than 15%: {len(long_)} {long_[:8]}")
    print(f"  a cut more than half a frame off a bar line: {len(offbar)} {offbar[:8]}")
    print(f"  film shorter than asked: median {np.median(gap):.2f}s, max {gap.max():.2f}s; longer than asked by more than a frame: {int((gap < -0.04).sum())}; short by more than a bar: {int((gap > bars + 0.05).sum())}")
    print(f"  not contiguous: {sum(not x['contiguous'] for x in R)}; every shot the same length: {same}")
    print(f"  energy vs shot length (where shots differ): {len(rr)} films, median r {np.median(rr):+.2f}, negative in {int((rr < 0).sum())}")
    if style == "dissolve":
        d = [x["dissolve"] for x in R if x.get("dissolve")]
        print(f"  dissolves: shortest {min(a for a, b in d):.2f}s, longest {max(b for a, b in d):.2f}s, median longest {np.median([b for a, b in d]):.2f}s; handles do not fit: {sum(not x['handles_fit'] for x in R)}; unpaired: {sum(not x['handles_pair'] for x in R)}; edge handles not 0: {sum(any(x['edge_handles']) for x in R)}; films where some dissolve became a cut: {sum(x['cuts_instead'] > 0 for x in R)}")
