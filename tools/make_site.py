"""Build the project page: draw its figures from the films' own data and put them into site/index.src.html.

    PYTHONPATH=. .venv/bin/python tools/make_site.py     ->  site/index.html

The figures are drawn here as plain SVG (no plotting library): the song's energy over each film with the
cuts on it, what follows listeners' energy ratings, and the 39 other songs. The films themselves are copied
by tools/make_site_media.py.
"""
import html
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SITE = ROOT / "site"
FILMS = ROOT / "cache" / "films"
PROXIES = ROOT / "cache" / "library" / "95c5ec10e019" / "proxies"
RUNS = {"mountain_cuts": "20261213-140436", "country_cuts": "20261213-140332", "sad_cuts": "20261213-140340"}


def strip(name: str, width: int = 1400, height: int = 96) -> None:
    """One picture per shot, each as wide as the shot is long: the film at a glance."""
    edit = json.loads((FILMS / RUNS[name] / "edit.json").read_text())
    total = sum(s["frames"] for s in edit["segments"])
    tiles, used = [], 0
    for i, s in enumerate(edit["segments"]):
        wide = round(width * (used + s["frames"]) / total) - round(width * used / total)
        used += s["frames"]
        cap = cv2.VideoCapture(str(PROXIES / f"{s['clip']}.mp4"))
        cap.set(cv2.CAP_PROP_POS_MSEC, 1000 * (s["start"] + s["frames"] / edit["fps"] / 2))
        ok, frame = cap.read()
        cap.release()
        if not ok:
            frame = np.zeros((height, wide, 3), np.uint8)
        scale = max(wide / frame.shape[1], height / frame.shape[0])
        frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        y, x = (frame.shape[0] - height) // 2, (frame.shape[1] - wide) // 2
        tile = frame[y:y + height, x:x + wide].copy()
        tile[:, -2:] = (25, 25, 25)  # a gap in the page's surface colour between shots
        tiles.append(tile)
    cv2.imwrite(str(SITE / "media" / f"strip_{name}.jpg"), np.hstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 82])


def transition_frames(number: int = 2, moments=(40, 58, 72, 86, 104)) -> None:
    """The same change of shot as a slow dissolve (upper row) and as an AI blend (lower row), frame by frame."""
    cap = cv2.VideoCapture(str(SITE / "media" / f"transition_{number}.mp4"))
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    half = frames[0].shape[1] // 2
    gap = np.full((frames[0].shape[0], 6, 3), 25, np.uint8)
    rows = []
    for side in (slice(0, half), slice(half, None)):
        cells = []
        for m in moments:
            cells += [cv2.resize(frames[min(m, len(frames) - 1)][:, side], (384, 216), interpolation=cv2.INTER_AREA),
                      cv2.resize(gap, (6, 216))]
        rows.append(np.hstack(cells[:-1]))
    cv2.imwrite(str(SITE / "media" / "transition_frames.jpg"), np.vstack([rows[0], np.full((6, rows[0].shape[1], 3), 25, np.uint8), rows[1]]),
                [cv2.IMWRITE_JPEG_QUALITY, 84])


def energy(name: str, label: str) -> str:
    """The song's energy over the film, beat by beat, with every cut marked."""
    run = FILMS / RUNS[name]
    edit = json.loads((run / "edit.json").read_text())
    beats = json.loads(next(run.glob("beats_*.json")).read_text())
    length = edit["duration"]
    w, h, left, right, top, bottom = 720, 150, 34, 8, 12, 22
    x = lambda t: left + (w - left - right) * t / length
    y = lambda e: top + (h - top - bottom) * (1 - e)
    points = [(t, e) for t, e in zip(beats["beat_times"], beats["beat_arousal"]) if t <= length]
    line = " ".join(f"{x(t):.1f},{y(e):.1f}" for t, e in points)
    area = f"{x(points[0][0]):.1f},{y(0):.1f} {line} {x(points[-1][0]):.1f},{y(0):.1f}"
    cuts, at = [], 0
    for s in edit["segments"][:-1]:
        at += s["frames"]
        cuts.append(at / edit["fps"])
    parts = [f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="Energy of {html.escape(label)} over the film, with the cuts">']
    for level, text in ((0, "calm"), (0.5, ""), (1, "full")):
        parts.append(f'<line class="grid" x1="{left}" x2="{w - right}" y1="{y(level):.1f}" y2="{y(level):.1f}"/>')
        if text:
            parts.append(f'<text class="tick" x="{left - 6}" y="{y(level) + 3.5:.1f}" text-anchor="end">{text}</text>')
    for second in range(0, int(length) + 1, 10 if length < 90 else 30):
        parts.append(f'<text class="tick" x="{x(second):.1f}" y="{h - 6}" text-anchor="middle">{second} s</text>')
    for cut in cuts:
        parts.append(f'<line class="cut" x1="{x(cut):.1f}" x2="{x(cut):.1f}" y1="{top}" y2="{h - bottom}"><title>cut at {cut:.1f} s</title></line>')
    parts.append(f'<polygon class="wash" points="{area}"/>')
    parts.append(f'<polyline class="series" points="{line}"/>')
    parts.append("</svg>")
    return "\n".join(parts)


def bars() -> str:
    """How well each way of reading a song follows listeners' ratings of its energy (DEAM, held-out songs)."""
    rows = [("Tempo", 0.07), ("Our first formula: half tempo, half loudness", 0.09), ("Loudness", 0.34),
            ("Brightness of the sound (in the app)", 0.65)]
    w, row, left, right = 720, 34, 290, 60
    h = row * len(rows) + 26
    x = lambda v: left + (w - left - right) * v
    parts = [f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="Correlation with listeners\' energy ratings">']
    for tick in (0, 0.25, 0.5, 0.75, 1.0):
        parts.append(f'<line class="grid" x1="{x(tick):.1f}" x2="{x(tick):.1f}" y1="4" y2="{h - 20}"/>')
        parts.append(f'<text class="tick" x="{x(tick):.1f}" y="{h - 6}" text-anchor="middle">{tick:g}</text>')
    for i, (name, value) in enumerate(rows):
        mid = 6 + row * i + row / 2
        length = x(value) - x(0)
        parts.append(f'<text class="label" x="{left - 10}" y="{mid + 4:.1f}" text-anchor="end">{html.escape(name)}</text>')
        parts.append(f'<path class="bar" d="M{x(0):.1f},{mid - 9:.1f} h{max(length - 4, 0):.1f} a4,4 0 0 1 4,4 v10 a4,4 0 0 1 -4,4 '
                     f'h-{max(length - 4, 0):.1f} z"><title>{html.escape(name)}: r = {value:.2f}</title></path>')
        parts.append(f'<text class="value" x="{x(value) + 8:.1f}" y="{mid + 4:.1f}">{value:.2f}</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def scatter(rows, xkey, ykey, xlabel, ylabel, xlim, ylim, yfmt="{:.2f}") -> str:
    w, h, left, right, top, bottom = 350, 260, 52, 14, 12, 40
    x = lambda v: left + (w - left - right) * (v - xlim[0]) / (xlim[1] - xlim[0])
    y = lambda v: top + (h - top - bottom) * (1 - (v - ylim[0]) / (ylim[1] - ylim[0]))
    parts = [f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{html.escape(ylabel)} against {html.escape(xlabel)}, one dot per song">']
    for tick in np.linspace(xlim[0], xlim[1], 5):
        parts.append(f'<line class="grid" x1="{x(tick):.1f}" x2="{x(tick):.1f}" y1="{top}" y2="{h - bottom}"/>')
        parts.append(f'<text class="tick" x="{x(tick):.1f}" y="{h - bottom + 14}" text-anchor="middle">{tick:.2g}</text>')
    for tick in np.linspace(ylim[0], ylim[1], 5):
        parts.append(f'<line class="grid" x1="{left}" x2="{w - right}" y1="{y(tick):.1f}" y2="{y(tick):.1f}"/>')
        parts.append(f'<text class="tick" x="{left - 6}" y="{y(tick) + 3.5:.1f}" text-anchor="end">{yfmt.format(tick)}</text>')
    parts.append(f'<text class="axis" x="{(left + w - right) / 2:.0f}" y="{h - 6}" text-anchor="middle">{html.escape(xlabel)}</text>')
    parts.append(f'<text class="axis" transform="translate(12 {(top + h - bottom) / 2:.0f}) rotate(-90)" text-anchor="middle">{html.escape(ylabel)}</text>')
    for r in rows:
        parts.append(f'<circle class="dot" cx="{x(r[xkey]):.1f}" cy="{y(r[ykey]):.1f}" r="4.5">'
                     f'<title>song {r["song"]}: {xlabel} {r[xkey]:.2f}, {ylabel} {yfmt.format(r[ykey])}</title></circle>')
    parts.append("</svg>")
    return "\n".join(parts)


def songs():
    rows = [r for r in json.loads((SITE / "songs_39.json").read_text()) if r["style"] == "cuts" and not r.get("failed")]
    for r in rows:
        r["level"] = float(np.mean(r["energy"]))
    c = lambda a, b: float(np.corrcoef([r[a] for r in rows], [r[b] for r in rows])[0, 1])
    mood = scatter(rows, "mood", "light", "mood read from the song (0 sad, 1 happy)", "lightness of the chosen footage", (0, 1), (0.36, 0.52))
    move = scatter(rows, "level", "camera", "energy of the song (0 calm, 1 full)", "camera motion of the chosen footage", (0, 1), (0, 0.12), "{:.3f}")
    table = "".join(f"<tr><td>{r['song']}</td><td>{r['mood']:.2f}</td><td>{r['light']:.2f}</td><td>{r['level']:.2f}</td><td>{r['camera']:.3f}</td><td>{r['shots']}</td></tr>"
                    for r in sorted(rows, key=lambda r: r["mood"]))
    return mood, move, table, c("mood", "light"), c("level", "camera"), len(rows)


def film(name: str) -> dict:
    """What a film is made of, for the captions: its shots, their lengths, how much the camera moves."""
    edit = json.loads((FILMS / RUNS[name] / "edit.json").read_text())
    lengths = [s["frames"] / edit["fps"] for s in edit["segments"]]
    energy_ = [s["arousal"] for s in edit["segments"]]
    third = max(1, len(lengths) // 3)
    order = np.argsort(energy_)
    return {"shots": len(lengths), "short": min(lengths), "long": max(lengths),
            "camera": float(np.mean([s["camera"] for s in edit["segments"]])),
            "calm": float(np.mean([lengths[i] for i in order[:third]])), "full": float(np.mean([lengths[i] for i in order[-third:]])),
            "seconds": edit["duration"]}


def counts() -> dict:
    """Within each of the 39 songs: do the energetic parts get more camera motion, shorter shots, shorter dissolves?"""
    rows = [r for r in json.loads((SITE / "songs_39.json").read_text()) if not r.get("failed")]
    cuts, mixes = [r for r in rows if r["style"] == "cuts"], [r for r in rows if r["style"] == "dissolve"]
    up = lambda group, key: sum(1 for r in group if r.get(key) is not None and r[key] > 0)
    down = lambda group, key: sum(1 for r in group if r.get(key) is not None and r[key] < 0)
    whole = sum(1 for r in rows if r["planned"] - r["film"] <= 0.5 and r["days"] == 5 and r["ordered"])
    return {"N_EDITS": len(rows), "N_WHOLE": whole, "N_CAM_CUTS": up(cuts, "r_energy_cam"), "N_CAM_DIS": up(mixes, "r_energy_cam"),
            "N_LEN_CUTS": down(cuts, "r_energy_len"), "N_DIS_DIS": down(mixes, "r_energy_dissolve")}


def main():
    for name in RUNS:
        strip(name)
    transition_frames()
    mood, move, table, r_mood, r_move, count = songs()
    country, sad, mountain = film("country_cuts"), film("sad_cuts"), film("mountain_cuts")
    words = {
        "CAP_COUNTRY": f"{country['shots']} shots of {country['short']:.0f} to {country['long']:.0f} seconds, and a camera that moves "
                       f"{country['camera'] / sad['camera']:.1f} times as much as in the film beside it.",
        "CAP_SAD": f"{sad['shots']} shots of {sad['short']:.0f} to {sad['long']:.0f} seconds, and a calmer camera.",
        "CAP_MOUNTAIN": f"{mountain['shots']} shots in {mountain['seconds'] / 60:.1f} minutes. In the quiet third of the piece a shot lasts "
                        f"{mountain['calm']:.1f} seconds on average; in the loudest third, {mountain['full']:.1f}.",
    }
    words.update({key: str(value) for key, value in counts().items()})
    page = (SITE / "index.src.html").read_text()
    for key, value in {"FIG_ENERGY_MOUNTAIN": energy("mountain_cuts", "In the Hall of the Mountain King"),
                       "FIG_ENERGY_COUNTRY": energy("country_cuts", "Country Roads"), "FIG_ENERGY_SAD": energy("sad_cuts", "the sad song"),
                       "FIG_BARS": bars(), "FIG_MOOD": mood, "FIG_MOVE": move, "TABLE_SONGS": table,
                       "R_MOOD": f"{r_mood:+.2f}", "R_MOVE": f"{r_move:+.2f}", "N_SONGS": str(count), **words}.items():
        marker = "{{" + key + "}}"
        assert marker in page, f"{marker} is not in the page"
        page = page.replace(marker, value)
    assert "{{" not in page, page[page.index("{{"):][:60]
    (SITE / "index.html").write_text(page)
    print(f"site/index.html written, {len(page) // 1024} KB; r mood {r_mood:+.2f}, r motion {r_move:+.2f}, {count} songs")


if __name__ == "__main__":
    main()
