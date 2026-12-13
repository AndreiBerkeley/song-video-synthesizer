"""Copy the films the project page shows into site/media, smaller and ready to stream, and cut the
side-by-side clip of one transition as a slow dissolve and as an AI blend.

The films come from the app's own cache (cache/films/<run>), so this only works on the computer they were
made on; site/media is not kept in git.
"""
import json
import subprocess
from pathlib import Path

from beatcut.media import ffmpeg_path

ROOT = Path(__file__).resolve().parent.parent
FILMS = ROOT / "cache" / "films"
MEDIA = ROOT / "site" / "media"
RUNS = {  # name on the page: the run it was made in
    "mountain_cuts": "20261213-140436", "country_cuts": "20261213-140332", "sad_cuts": "20261213-140340",
    "country_dissolve": "20261213-140348",
    "country_blend": "20261211-004307", "country_dissolve_1211": "20261211-003406",
}
SKIP_START = {"country_blend": 2, "country_dissolve_1211": 2}  # shots left off the start (people close to the camera)


def run(*args):
    subprocess.run([ffmpeg_path(), "-v", "error", "-y", *map(str, args)], check=True)


def main():
    MEDIA.mkdir(parents=True, exist_ok=True)
    for old in MEDIA.glob("*.mp4"):
        old.unlink()
    for name, made in RUNS.items():
        film = FILMS / made / "film.mp4"
        edit = json.loads((FILMS / made / "edit.json").read_text())
        # The two 12/11 films open on people close to the camera: they are shown from their third shot on.
        begin = sum(s["frames"] for s in edit["segments"][:SKIP_START.get(name, 0)]) / edit["fps"]
        begin += 1.5 if begin else 0.0  # past the dissolve out of the shot left off
        run("-ss", f"{begin:.2f}", "-i", film, "-c:v", "libx264", "-crf", "27", "-preset", "slow", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", MEDIA / f"{name}.mp4")
        still = begin + 0.62 * (sum(s["frames"] for s in edit["segments"]) / edit["fps"] - begin)  # a frame from later on
        run("-ss", f"{still:.2f}", "-i", film, "-frames:v", "1", "-q:v", "4", MEDIA / f"{name}.jpg")
        print(name, f"{(MEDIA / f'{name}.mp4').stat().st_size / 1e6:.1f} MB")
    # One transition both ways: the two 12/11 films are the same shots, once dissolved and once blended.
    edit = json.loads((FILMS / RUNS["country_blend"] / "edit.json").read_text())
    fps = edit["fps"]
    cuts, at = [], 0
    for segment in edit["segments"][:-1]:
        at += segment["frames"]
        cuts.append(at / fps)
    for number in (2, 5):
        middle = cuts[number]
        run("-ss", f"{middle - 2.5:.2f}", "-t", "5", "-i", FILMS / RUNS["country_dissolve_1211"] / "film.mp4",
            "-ss", f"{middle - 2.5:.2f}", "-t", "5", "-i", FILMS / RUNS["country_blend"] / "film.mp4",
            "-filter_complex", "[0:v]scale=640:360[a];[1:v]scale=640:360[b];[a][b]hstack=inputs=2[v]",
            "-map", "[v]", "-an", "-c:v", "libx264", "-crf", "24", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            MEDIA / f"transition_{number}.mp4")
        print("transition", number, f"at {middle:.1f}s")


if __name__ == "__main__":
    main()
