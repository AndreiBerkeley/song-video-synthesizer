"""What a clip shows.

Everything else the engine measures is about how a picture looks: how light, how sharp, how it moves.
This module adds what is in it. A recognition model (CLIP, Radford et al. 2021: a network trained on 400
million pictures with their captions) turns a frame into 512 numbers, and two frames that show the same
kind of thing get nearly the same numbers whatever their light or layout. The same model turns a few
words into 512 numbers of the same kind, so a frame can be compared with a description.

Content file format (`<content>/<clip id>.npz`):

    t        sample times in seconds from the start of the clip, one about every `EVERY` seconds
    content  (samples x 512) the model's description of each sampled frame, each of length 1
    version  bumped when the format changes

and `<content>/kinds.json`: for every clip, the kind of picture it fits best (see KINDS) and how clearly.

The model is optional. If it has not been downloaded, no content files are written and every rule that
uses them counts for nothing.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")  # the model is read from this computer; nothing is asked of the network

import cv2
import numpy as np

from .media import list_clips

MODEL = "openai/clip-vit-base-patch32"
VERSION = 1
EVERY = 1.0   # seconds between described frames
BATCH = 16
SURE = 0.9    # a clip is called a kind only if that kind gets this share. On the road trip the seven clips filmed
              # through a windscreen get 0.90 to 0.99 for "from the car" and no other clip gets more than 0.81;
              # of the eleven clips it called "from the car" less clearly, eight were plain mistakes.
ALIKE = 0.5   # two clips "look alike" from this likeness up (see `apart`). On the road trip the windscreen clips
              # are 0.42 or more alike among themselves (mean 0.68); 99 in 100 other clips are under 0.45 to them.
ASIDE = ("from the car", "close-up")  # kinds that are mostly filmed in passing; the app offers to leave them out

# The kinds of picture a clip is sorted into, each with the descriptions the model compares it with.
# Several wordings per kind, averaged, as in the CLIP paper's prompt ensembles. The kinds are meant to be
# general for travel footage; "other" is whatever fits none of them clearly.
KINDS = {
    "scenery": ["a photo of a landscape", "a photo of mountains", "a photo of a canyon", "a photo of a desert",
                "a photo of a forest", "a photo of a lake or a river", "a photo of the sea", "a scenic view"],
    "sky": ["a photo of the sky", "a photo of clouds", "a photo of a sunset sky", "a photo of the night sky"],
    "from the car": ["a photo taken from inside a car while driving", "a view through a car windshield",
                     "a photo of a car dashboard and the road ahead", "a photo of a road seen from the driver's seat",
                     "a photo taken through a car window with the car's hood in view"],
    "road": ["a photo of an empty road", "a photo of a highway through the desert", "a photo of a dirt road",
             "a photo of a road leading into the distance"],
    "people": ["a photo of a person", "a photo of people", "a photo of a group of friends", "a selfie",
               "a photo of a person from behind", "a photo of tourists"],
    "town": ["a photo of a city street", "a photo of buildings", "a photo of a town", "a photo of a parking lot",
             "a photo of a gas station", "a photo of shops"],
    "indoors": ["a photo of a room", "a photo taken indoors", "a photo of the inside of a restaurant",
                "a photo of the inside of a house"],
    "close-up": ["a close-up photo of an object", "a close-up photo of a hand", "a close-up photo of food",
                 "a blurry photo of something covering the lens", "a photo of the ground"],
    "animals": ["a photo of an animal", "a photo of a bird", "a photo of a dog"],
}


def model_is_here() -> bool:
    """Whether the recognition model has been downloaded. Never downloads anything."""
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return False
    return all(isinstance(try_to_load_from_cache(MODEL, name), str)
               for name in ("config.json", "preprocessor_config.json", "pytorch_model.bin"))


class Recogniser:
    """The model, loaded once. Runs on the processor: it is small, and that leaves the graphics memory alone."""

    def __init__(self):
        import torch
        from transformers import CLIPModel, CLIPProcessor

        self.torch = torch
        self.model = CLIPModel.from_pretrained(MODEL, local_files_only=True).eval()
        self.processor = CLIPProcessor.from_pretrained(MODEL, local_files_only=True)

    def _unit(self, out) -> np.ndarray:
        out = getattr(out, "pooler_output", out)  # newer versions wrap the result
        out = out / out.norm(dim=-1, keepdim=True)
        return out.cpu().numpy().astype(np.float32)

    def pictures(self, frames: list[np.ndarray]) -> np.ndarray:
        """Describe BGR frames: (frames x 512), each row of length 1."""
        rows = []
        for i in range(0, len(frames), BATCH):
            rgb = [cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in frames[i:i + BATCH]]
            inputs = self.processor(images=rgb, return_tensors="pt")
            with self.torch.no_grad():
                rows.append(self._unit(self.model.get_image_features(**inputs)))
        return np.concatenate(rows) if rows else np.zeros((0, 512), np.float32)

    def words(self, texts: list[str]) -> np.ndarray:
        inputs = self.processor(text=texts, return_tensors="pt", padding=True)
        with self.torch.no_grad():
            return self._unit(self.model.get_text_features(**inputs))

    def kinds(self) -> dict[str, np.ndarray]:
        """One description per kind: the mean of its wordings, of length 1."""
        out = {}
        for kind, texts in KINDS.items():
            mean = self.words(texts).mean(axis=0)
            out[kind] = mean / np.linalg.norm(mean)
        return out


def sample_frames(path: str | Path, every: float = EVERY, width: int = 320) -> tuple[np.ndarray, list[np.ndarray]]:
    """A small frame about every `every` seconds, starting half a step in. Returns (times, frames)."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not (1.0 <= fps <= 240.0):
        fps = 30.0
    step = max(1, int(round(fps * every)))
    first = step // 2
    times, frames, opening = [], [], None
    index = 0
    try:
        while cap.grab():
            # A clip too short to reach the first sampling point is described by its first frame.
            if index == 0 and first > 0:
                ok, opening = cap.retrieve()
                opening = opening if ok else None
            if index >= first and (index - first) % step == 0:
                ok, frame = cap.retrieve()
                if not ok:
                    break
                h, w = frame.shape[:2]
                frames.append(cv2.resize(frame, (width, max(2, round(h * width / w))), interpolation=cv2.INTER_AREA))
                times.append(index / fps)
            index += 1
    finally:
        cap.release()
    if not frames and first > 0 and opening is not None:
        h, w = opening.shape[:2]
        times, frames = [0.0], [cv2.resize(opening, (width, max(2, round(h * width / w))), interpolation=cv2.INTER_AREA)]
    if not frames:
        raise RuntimeError(f"no frames decoded from {path}")
    return np.asarray(times), frames


def _is_current(path: Path) -> bool:
    try:
        with np.load(path) as data:
            return "version" in data.files and int(data["version"]) >= VERSION
    except (OSError, ValueError):
        return False


def describe_folder(clips_dir: Path, content_dir: Path, force: bool = False) -> int:
    """Write a content file for every clip in a folder without an up-to-date one. Returns how many were written."""
    return describe_clips(list_clips(clips_dir), content_dir, force)


def describe_clips(clips: list[Path], content_dir: Path, force: bool = False) -> int:
    """Write a content file for each of these clips without an up-to-date one, and the kinds of them all.

    A clip's content file is named after the clip (`<name>.npz`), wherever the clip itself lies, so the
    originals can be described before any small copies of them exist.
    """
    clips = [Path(c) for c in clips]
    content_dir = Path(content_dir)
    content_dir.mkdir(parents=True, exist_ok=True)
    todo = [c for c in clips if force or not _is_current(content_dir / f"{c.stem}.npz")]
    names = sorted(c.stem for c in clips)
    if not todo and _kinds_cover(content_dir, names):
        return 0
    model = Recogniser()
    for i, clip in enumerate(todo, 1):
        started = time.time()
        try:
            times, frames = sample_frames(clip)
        except RuntimeError as error:  # one unreadable clip must not stop the film
            print(f"skipped {clip.name}: {error}", flush=True)
            continue
        tmp = content_dir / f".{clip.stem}.tmp.npz"
        np.savez_compressed(tmp, t=times, content=model.pictures(frames).astype(np.float16),
                            version=np.int64(VERSION))
        tmp.replace(content_dir / f"{clip.stem}.npz")
        print(f"described {i}/{len(todo)} {clip.name}: {len(frames)} frames, {time.time() - started:.1f}s",
              flush=True)
    kinds = model.kinds()
    found = {}
    for name, c in load_content(content_dir, only=names).items():
        kind, share = max(kind_shares(whole(c), kinds).items(), key=lambda item: item[1])
        found[name] = [kind, round(share, 3)]
    (content_dir / "kinds.json").write_text(json.dumps({"wordings": _wordings(), "clips": found}, indent=1))
    return len(todo)


def _wordings() -> str:
    """The kinds and their descriptions as one text, to notice when they have changed."""
    return json.dumps(KINDS, sort_keys=True)


def _kinds_cover(content_dir: Path, names: list[str]) -> bool:
    try:
        saved = json.loads((Path(content_dir) / "kinds.json").read_text())
    except (OSError, ValueError):
        return False
    described = [n for n in names if (Path(content_dir) / f"{n}.npz").exists()]
    return saved.get("wordings") == _wordings() and sorted(saved.get("clips", {})) == described


def load_kinds(content_dir: Path) -> dict[str, tuple[str, float]]:
    """{clip id: (kind, share)}: every described clip's best-fitting kind and how clearly it fits."""
    try:
        saved = json.loads((Path(content_dir) / "kinds.json").read_text())
    except (OSError, ValueError):
        return {}
    return {name: (kind, float(share)) for name, (kind, share) in saved.get("clips", {}).items()}


def look_alikes(content_dir: Path, name: str, among: list[str] | None = None) -> list[tuple[str, float]]:
    """Clips that look like `name`: (clip id, likeness), most alike first, from ALIKE up."""
    described = load_content(content_dir, only=among)
    if name not in described or len(described) < 3:
        return []
    names = sorted(described)
    vectors = apart(np.stack([whole(described[n]) for n in names]), typical(described))
    likeness = vectors @ vectors[names.index(name)]
    return sorted(((n, round(float(v), 3)) for n, v in zip(names, likeness) if n != name and v >= ALIKE),
                  key=lambda item: -item[1])


def load_content(content_dir: Path, only: list[str] | None = None) -> dict[str, dict]:
    """{clip id: {"t": times, "content": samples x 512}} for the clips that have a content file."""
    content_dir = Path(content_dir)
    if not content_dir.is_dir():
        return {}
    names = only if only is not None else sorted(p.stem for p in content_dir.glob("*.npz")
                                                 if not p.name.startswith("."))
    out = {}
    for name in names:
        path = content_dir / f"{name}.npz"
        if path.exists() and _is_current(path):
            with np.load(path) as data:
                out[name] = {"t": data["t"], "content": data["content"].astype(np.float32)}
    return out


def content_at(c: dict, start: float, length: float) -> np.ndarray:
    """The description of a stretch of a clip: the mean over its sampled frames, of length 1.

    A stretch shorter than the gap between samples takes the nearest sample.
    """
    t = c["t"]
    inside = (t >= start) & (t <= start + length)
    if not inside.any():
        inside = np.zeros(len(t), bool)
        inside[np.argmin(np.abs(t - (start + length / 2)))] = True
    mean = c["content"][inside].mean(axis=0)
    return mean / (np.linalg.norm(mean) or 1.0)


def typical(clips: dict[str, dict]) -> np.ndarray:
    """What the clips of a trip have in common: the mean of their descriptions.

    Footage from one trip is all rather alike to the model (the same season, camera and kind of country), so
    raw likenesses crowd together near 1. With what they share taken away, what is left tells the clips apart:
    on the road trip, the seven clips filmed through a windscreen then find each other first.
    """
    return np.mean([whole(c) for c in clips.values()], axis=0)


def apart(vectors: np.ndarray, typical: np.ndarray) -> np.ndarray:
    """Descriptions with what the trip has in common taken away, each of length 1."""
    left = np.atleast_2d(vectors) - typical
    return left / np.maximum(np.linalg.norm(left, axis=1, keepdims=True), 1e-9)


def shown(c: dict, at: float, typical: np.ndarray) -> np.ndarray:
    """What a clip shows at a moment: its described frame nearest in time, apart from the trip's typical one."""
    t = np.asarray(c["content_t"] if "content_t" in c else c["t"])
    return apart(c["content"][int(np.argmin(np.abs(t - at)))], typical)[0]


def whole(c: dict) -> np.ndarray:
    """One description for a whole clip."""
    mean = c["content"].mean(axis=0)
    return mean / (np.linalg.norm(mean) or 1.0)


SHARPNESS = 100.0  # the model's own scale for turning similarities into shares (its trained "temperature")


def kind_shares(vector: np.ndarray, kinds: dict[str, np.ndarray]) -> dict[str, float]:
    """How much a description belongs to each kind, as shares that add up to 1."""
    names = list(kinds)
    scores = SHARPNESS * np.array([float(vector @ kinds[k]) for k in names])
    shares = np.exp(scores - scores.max())
    shares /= shares.sum()
    return dict(zip(names, shares.tolist()))


if __name__ == "__main__":
    # python -m beatcut.content <content folder> <file listing the clips, as a JSON list of paths>
    # Used by the app to look at a folder's videos as soon as it is opened, before any film is made.
    import sys

    if model_is_here():
        describe_clips([Path(p) for p in json.loads(Path(sys.argv[2]).read_text())], Path(sys.argv[1]))
