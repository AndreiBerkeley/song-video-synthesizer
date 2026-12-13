"""Slow dissolves between shots, in place of hard cuts.

A dissolve is centred on the cut, so the cut stays on its bar line: the outgoing shot runs on for half
the dissolve past the cut and the incoming shot starts half the dissolve before it, both from real
footage ("handles"). Nothing is added to the film; frames are replaced.

Three things make a slow dissolve read as one picture changing and not as two pictures on top of each
other. All three were worked out on this project's road-trip footage and are our own method:

  length   A dissolve lasts at most half the shorter of the two shots it joins (and LONGEST seconds), so
           every shot is still seen on its own for at least half its length. Shots are longer where
           the music is calm, and the dissolve itself is shorter the more energetic the song is at
           that cut (`plan`), so calm music gets slow dissolves and full music quick ones. Where the
           two shots do not line up well the dissolve is shorter too, down to a third (`kept_share`).
  layout   Every shot is slightly enlarged and its picture drifts, so that at each cut the big light
           and dark areas of the two shots (sky, skyline, canyon walls) sit in the same places.
  colour   Through the dissolve both shots move to the midpoint of their brightness, colour and contrast.

`plan` decides the lengths before the shots are chosen, because the choice has to leave room for the
handles; `render` makes the film.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import cv2
import numpy as np

from .media import clip_index, ffmpeg_path, probe_duration
from .render import _video_filter

SHARE = 0.5      # a dissolve lasts this share of the shorter of its two shots
LONGEST = 4.0    # seconds; no dissolve is longer
ZOOM = 1.12      # every shot is enlarged by this much, which is the room for moving its picture
GRID = (64, 36)  # cells across and down in the coarse picture used to line two shots up
WORTH_MOVING = 0.05  # a shift must raise the agreement of two layouts by this much to be used
MIX_START = 0.05     # the two shots mix only between this share of the dissolve and its mirror image
WELL, POORLY = 0.5, 0.2  # agreement of two shots' layouts (after lining up) at which a dissolve keeps its
SHORTEST = 1 / 3         # full length, and at which it is cut to this share of it


def plan(slots: list, fps: float, share: float = SHARE, longest: float = LONGEST, energy: float = 0.0) -> None:
    """Give every slot its handles: the frames of footage needed before its start and after its end.

    With `energy` above 0, how long a dissolve lasts follows the song at that cut: the energy of the shot
    coming in (0 calm to 1 energetic) shortens it, by `energy` of its length at full energy. So the film
    melts slowly from shot to shot where the song is calm and changes quickly where it is full. A dissolve
    that would last under a fifth of a second becomes a plain cut.
    """
    for before, after in zip(slots, slots[1:]):
        part = share * (1.0 - energy * float(np.clip(getattr(after, "arousal", 0.0), 0.0, 1.0)))
        half = int(min(part * min(before.frames, after.frames), longest * fps) // 2)
        before.handle_out = after.handle_in = half if 2 * half >= 0.2 * fps else 0


def kept_share(agreement: float) -> float:
    """How much of its planned length a dissolve keeps, given how well its two shots line up.

    Two pictures that do not line up are both plainly visible for as long as they are mixed, so the
    worse the match, the shorter the mix: full length from WELL up, SHORTEST of it from POORLY down.
    The shots still change around the same bar line; the outgoing one is simply shown alone for longer
    and the incoming one alone sooner.
    """
    return float(np.clip(SHORTEST + (1 - SHORTEST) * (agreement - POORLY) / (WELL - POORLY), SHORTEST, 1.0))


def smoothstep(x):
    return x * x * (3 - 2 * x)


def mix_share(progress):
    """How much of the incoming shot shows at each point of a dissolve."""
    return smoothstep(np.clip((progress - MIX_START) / (1 - 2 * MIX_START), 0, 1))


def lab_stats(picture: np.ndarray):
    lab = cv2.cvtColor(picture.astype(np.float32) / 255, cv2.COLOR_BGR2Lab).reshape(-1, 3)
    return lab.mean(0), lab.std(0)


def recolored(picture: np.ndarray, mean, spread) -> np.ndarray:
    """A frame with its overall colour and contrast set to the given Lab mean and spread."""
    own_mean, own_spread = lab_stats(picture)
    gain = np.clip(spread / np.maximum(own_spread, 1e-3), 0.7, 1.6)
    lab = (cv2.cvtColor(picture.astype(np.float32) / 255, cv2.COLOR_BGR2Lab) - own_mean) * gain + mean
    return (np.clip(cv2.cvtColor(lab.astype(np.float32), cv2.COLOR_Lab2BGR), 0, 1) * 255).astype(np.uint8)


def coarse_light(picture: np.ndarray) -> np.ndarray:
    """Lightness on a coarse grid: where the sky, the skyline and the big dark and light areas sit."""
    light = cv2.cvtColor(picture, cv2.COLOR_BGR2LAB)[..., 0].astype(np.float32)
    return cv2.resize(light, GRID, interpolation=cv2.INTER_AREA)


def agreement(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).mean() / (a.std() * b.std() + 1e-6))


def best_shift(last: np.ndarray, first: np.ndarray, reach: float):
    """How the incoming picture should move, relative to the outgoing one, for their layouts to line up.

    Tries every shift of up to `reach` of the frame, sideways and up or down, and keeps the one where
    the two coarse lightness grids agree most over the area they share. Returns the shift as shares of
    the frame width and height (positive for right and down) with the agreement before and after. A
    shift that gains little is not worth moving the picture for, so then it returns no shift.
    """
    a, b = coarse_light(last), coarse_light(first)
    rows, cols = a.shape
    still = agreement(a, b)
    best = (still, 0, 0)
    for dy in range(-int(reach * rows), int(reach * rows) + 1):
        for dx in range(-int(reach * cols), int(reach * cols) + 1):
            # The incoming picture moved by (dx, dy): its cell (y - dy, x - dx) lands on the outgoing cell (y, x).
            ya, yb = max(dy, 0), max(-dy, 0)
            xa, xb = max(dx, 0), max(-dx, 0)
            high, wide = rows - abs(dy), cols - abs(dx)
            score = agreement(a[ya:ya + high, xa:xa + wide], b[yb:yb + high, xb:xb + wide])
            if score > best[0]:
                best = (score, dx, dy)
    if best[0] - still < WORTH_MOVING:
        return np.zeros(2), still, still
    return np.array([best[1] / cols, best[2] / rows]), still, best[0]


def reframed(picture: np.ndarray, zoom: float, offset) -> np.ndarray:
    """The picture enlarged about its centre and moved by `offset`, given as shares of the frame."""
    height, width = picture.shape[:2]
    matrix = np.float32([[zoom, 0, (1 - zoom) * width / 2 + offset[0] * width],
                         [0, zoom, (1 - zoom) * height / 2 + offset[1] * height]])
    return cv2.warpAffine(picture, matrix, (width, height), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)


class Footage:
    """Reads stretches of clips as frames of the film's size."""

    def __init__(self, clips_dir: Path, fps: float, width: int, height: int, fit: str):
        self.clips, self.fps, self.size, self.fit = clip_index(clips_dir), fps, (width, height), fit

    def frames(self, clip: str, start: float, count: int):
        """`count` frames of a clip from `start` seconds, one at a time. A clip that ends early repeats its last frame."""
        width, height = self.size
        proc = subprocess.Popen(
            [ffmpeg_path(), "-v", "error", "-ss", f"{max(start, 0.0):.3f}", "-i", str(self.clips[clip]), "-map", "0:v:0",
             "-vf", _video_filter(self.fps, width, height, self.fit, count / self.fps).replace(",format=yuv420p", ""),
             "-frames:v", str(count), "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE)
        try:
            for _ in range(count):
                raw = proc.stdout.read(width * height * 3)
                if len(raw) < width * height * 3:
                    raise RuntimeError(f"{clip}: fewer frames than asked for")
                yield np.frombuffer(raw, np.uint8).reshape(height, width, 3)
        finally:
            proc.stdout.close()
            proc.wait()

    def frame(self, clip: str, at: float) -> np.ndarray:
        return next(self.frames(clip, at, 1)).copy()


def meeting_offsets(footage: Footage, segments: list[dict], fps: float, zoom: float):
    """How far each shot's picture is moved at its start and at its end so that layouts line up at every cut.

    Offsets are shares of the frame, positive for right and down. At a cut the outgoing shot moves half
    the way and the incoming shot the other half, as far as the zoom leaves room. Also returns the first
    and last frame of every shot, and what was found at every cut.
    """
    room = (zoom - 1) / 2
    ends = [(footage.frame(s["clip"], s["start"]), footage.frame(s["clip"], s["start"] + (s["frames"] - 1) / fps))
            for s in segments]
    offsets = [[np.zeros(2), np.zeros(2)] for _ in segments]
    found = []
    for n in range(1, len(segments)):
        shift, before, after = best_shift(ends[n - 1][1], ends[n][0], 2 * room / zoom)
        move = np.clip(zoom * shift / 2, -room, room)
        offsets[n - 1][1], offsets[n][0] = -move, move
        found.append({"shift": [round(float(v), 4) for v in shift], "agreement_before": round(before, 3),
                      "agreement_after": round(after, 3)})
    return offsets, ends, found


def eased(picture: np.ndarray, share: float, own, middle) -> np.ndarray:
    """A frame moved `share` of the way from its shot's look (`own`: Lab mean and spread) to the midpoint look."""
    if share < 0.01:
        return picture
    mean, spread = lab_stats(picture)
    return recolored(picture, mean + share * (middle[0] - own[0]),
                     spread * (1 + share * (middle[1] / np.maximum(own[1], 1e-3) - 1)))


def render(edl: dict, clips_dir: Path, song: Path, out_path: Path, width: int, height: int,
           crf: int = 23, preset: str = "veryfast", fit: str = "crop", song_start: float = 0.0,
           zoom: float = ZOOM, repaint=None) -> Path:
    """Render `edl` with a dissolve at every cut. Each segment's `handle_in` and `handle_out` say how long.

    `repaint`, if given, takes the mixed frames of one dissolve and returns as many frames to show in their
    place (see blend.Painter.rerendered): this is how the "AI blend" style is made.
    """
    fps = edl["fps"]
    segments = edl["segments"]
    footage = Footage(clips_dir, fps, width, height, fit)
    missing = sorted({s["clip"] for s in segments} - set(footage.clips))
    if missing:
        raise FileNotFoundError(f"clips missing in {clips_dir}: {', '.join(missing)}")
    print("  lining the shots up", flush=True)
    offsets, ends, found = meeting_offsets(footage, segments, fps, zoom)
    # The look of each shot where it meets its neighbour, for bringing the colours together.
    looks = [(lab_stats(reframed(first, zoom, offsets[n][0])), lab_stats(reframed(last, zoom, offsets[n][1])))
             for n, (first, last) in enumerate(ends)]

    total = sum(s["frames"] for s in segments)
    seconds = total / fps
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [ffmpeg_path(), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}",
           "-r", str(fps), "-i", "-", "-ss", f"{song_start:.3f}", "-i", str(song), "-map", "0:v:0", "-map", "1:a:0",
           "-c:v", "libx264", "-preset", str(preset), "-crf", str(crf), "-pix_fmt", "yuv420p",
           "-c:a", "aac", "-b:a", "192k", "-map_metadata", "-1"]
    if probe_duration(song) - song_start > seconds + 0.1:
        fade = min(0.5, seconds / 4)  # the film stops before the song does: fade out instead of cutting off
        cmd += ["-af", f"afade=t=out:st={seconds - fade:.3f}:d={fade:.3f}"]
    cmd += ["-t", f"{seconds:.4f}", "-movflags", "+faststart", str(out_path)]
    writer = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    written = 0
    tail: list[np.ndarray] = []  # the outgoing shot's frames through the coming dissolve
    mixing: list[np.ndarray] = []  # the mixed frames of the dissolve being made, while they wait to be repainted
    try:
        for n, segment in enumerate(segments):
            # The dissolve into this shot is as long as the last shot left room for; the film's last shot has none after it.
            lead = len(tail) // 2
            trail = int(segment.get("handle_out", 0)) if n + 1 < len(segments) else 0
            count = lead + segment["frames"] + trail
            opening, closing = offsets[n]
            if lead:
                middle = tuple((a + b) / 2 for a, b in zip(looks[n - 1][1], looks[n][0]))
                # The mix itself may be shorter than the room planned for it, if the two shots match poorly.
                mixed = max(1, int(round(lead * kept_share(found[n - 1]["agreement_after"]))))
                found[n - 1]["seconds"] = round(2 * mixed / fps, 2)
            next_tail = []
            frames = footage.frames(segment["clip"], segment["start"] - lead / fps, count)
            for j, picture in enumerate(frames):
                # The picture drifts from the offset that meets the last shot's layout to the one that meets the next.
                along = smoothstep(float(np.clip((j - lead) / max(segment["frames"] - 1, 1), 0, 1)))
                picture = reframed(picture, zoom, opening + (closing - opening) * along)
                if j < 2 * lead:
                    # Through the dissolve that opens this shot: mix with the outgoing shot, colours brought together.
                    progress = float(np.clip((j - (lead - mixed) + 0.5) / (2 * mixed), 0.0, 1.0))
                    if progress <= 0.0:
                        picture = tail[j]   # still the outgoing shot alone
                    elif progress < 1.0:
                        old = eased(tail[j], smoothstep(min(1.0, 2 * progress)), looks[n - 1][1], middle)
                        new = eased(picture, smoothstep(min(1.0, 2 * (1 - progress))), looks[n][0], middle)
                        share = float(mix_share(progress))
                        picture = cv2.addWeighted(old, 1 - share, new, share, 0)
                        if repaint is not None:
                            mixing.append(picture)
                            if len(mixing) == 2 * mixed:
                                for painted in repaint(mixing):
                                    writer.stdin.write(np.ascontiguousarray(painted).tobytes())
                                written += len(mixing)
                                mixing = []
                                print(f"  blended {n}/{len(segments) - 1} transitions", flush=True)
                            continue
                elif j >= count - 2 * trail:
                    next_tail.append(picture.copy())  # kept for the dissolve that closes this shot
                    continue
                writer.stdin.write(np.ascontiguousarray(picture).tobytes())
                written += 1
            tail = next_tail
            print(f"  rendered {n + 1}/{len(segments)} segments", flush=True)
    finally:
        writer.stdin.close()
        writer.wait()
    if written != total:
        raise RuntimeError(f"the film has {written} frames instead of {total}")
    edl["dissolves"] = found
    return out_path
