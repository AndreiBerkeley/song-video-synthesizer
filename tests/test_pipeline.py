"""End-to-end test on synthetic clips with known properties (needs ffmpeg, about a minute)."""
import json
import shutil

import cv2
import numpy as np
import pytest

from beatcut.analysis import load_scores
from beatcut.cli import main
from beatcut.testdata import BPM, RECORDED, make_demo

# ffmpeg comes from the PATH or from the imageio-ffmpeg package (see beatcut/media.py), so these always run.

CLICK_CONFIG = """\
paths: {originals: clips, proxies: clips, scores: scores, song: song.wav, out: out}
beats: {beats_per_cut: 4, max_duration: null}
render: {preview: {width: 640, height: 360}}
"""


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    """Demo data with all edits rendered.

    The click track (quiet first half, loud second half) tests the scored and
    random modes; the happy and the sad song test the story mode.
    """
    folder = tmp_path_factory.mktemp("demo")
    config = str(make_demo(folder))
    click = folder / "config_click.yaml"
    click.write_text(CLICK_CONFIG, encoding="utf-8")
    assert main(["--config", str(click), "run", "--mode", "scored"]) == 0
    assert main(["--config", str(click), "run", "--mode", "random"]) == 0
    for song in ("happy", "sad"):
        assert main(["--config", config, "run", "--song", str(folder / f"{song}.wav")]) == 0
    assert main(["--config", config, "edit", "--song", str(folder / "happy.wav"),
                 "--mood", "sad"]) == 0
    assert main(["--config", config, "edit", "--song", str(folder / "sad.wav"),
                 "--no-match-cuts"]) == 0
    return folder


def load(demo, name):
    return json.loads((demo / "out" / f"{name}.json").read_text())


def mean(scores, clip, key, when=None):
    values = scores[clip][key]
    return float(values[when(scores[clip]["t"])].mean() if when else values.mean())


def test_scores_match_what_the_clips_contain(demo):
    scores = load_scores(demo / "scores")
    assert len(scores) == 9

    # sharpness and exposure
    assert mean(scores, "04_static_blurry", "sharpness") < 0.3 * mean(scores, "03_static_sharp", "sharpness")
    assert mean(scores, "05_dark", "exposure") < 0.4 < mean(scores, "03_static_sharp", "exposure")
    assert (mean(scores, "08_sharp_then_blurry", "sharpness", lambda t: t > 5.3)
            < 0.3 * mean(scores, "08_sharp_then_blurry", "sharpness", lambda t: t < 4.7))

    # motion: the fast pan moves the image 8 px/frame at 30 fps on 640 px = 0.375 widths/s left
    assert mean(scores, "01_pan_right_fast", "flow_dx") == pytest.approx(-0.375, rel=0.1)
    assert mean(scores, "02_pan_left_slow", "flow_dx") == pytest.approx(0.094, rel=0.1)
    assert mean(scores, "03_static_sharp", "motion") < 0.005
    assert mean(scores, "07_calm_then_fast", "motion", lambda t: t < 4.7) < 0.005
    assert mean(scores, "07_calm_then_fast", "motion", lambda t: t > 5.3) > 0.4
    # the tilt at the end: 14 px/frame up on 640 px = 0.66 widths/s
    assert mean(scores, "09_pan_then_tilt_down", "flow_dy", lambda t: t > 8.7) < -0.4

    # color and recording time
    assert mean(scores, "01_pan_right_fast", "warmth") < 0 < mean(scores, "03_static_sharp", "warmth")
    assert mean(scores, "05_dark", "colorful") < 0.05 < mean(scores, "07_calm_then_fast", "colorful")
    assert all(np.isfinite(s["created"]) for s in scores.values())

    # textured demo clips have no sky, so no horizon; every sample has a sketch
    assert all(s["layout"].shape == (len(s["t"]), 32) for s in scores.values())
    assert np.isnan(scores["03_static_sharp"]["horizon"]).all()


def test_beats_match_the_click_track(demo):
    beats = load(demo, "beats_song")
    period = 60 / BPM
    times = np.array(beats["beat_times"])

    assert beats["tempo"] == pytest.approx(BPM, rel=0.05)
    assert len(times) >= 30  # 32 clicks in 16 s, also in the quiet half
    assert np.abs(times - np.round(times / period) * period).max() < 0.05


def test_scored_edit_beats_the_random_baseline(demo):
    scored = load(demo, "edl_scored_song")["segments"]
    random = load(demo, "edl_random_song")["segments"]

    used = {s["clip"] for s in scored}
    assert "05_dark" not in used and "04_static_blurry" not in used
    assert np.mean([s["score"] for s in scored]) > np.mean([s["score"] for s in random]) + 0.1
    # the loud second half of the song gets the footage with more motion
    loud = [s["motion"] for s in scored if s["strength"] > 0.8]
    quiet = [s["motion"] for s in scored if s["strength"] < 0.5]
    assert np.mean(loud) > np.mean(quiet) + 0.3


def test_song_mood_and_shot_length(demo):
    happy, sad = load(demo, "beats_happy"), load(demo, "beats_sad")
    assert happy["key"] == "C major" and sad["key"] == "A minor"
    # Mood is read from the brightness of the sound: the bright demo song is the happier one.
    assert happy["mood"] > sad["mood"] + 0.3 and sad["mood"] < 0.3
    happy_shot = np.median([s["frames"] for s in happy["slots"]]) / 30
    sad_shot = np.median([s["frames"] for s in sad["slots"]]) / 30
    assert 3.0 <= happy_shot < sad_shot <= 7.0


def test_story_keeps_the_recording_order(demo):
    rank = {name: i for i, name in enumerate(sorted(RECORDED, key=RECORDED.get))}
    for name in ("edl_story_happy", "edl_story_sad", "edl_story_happy_sad"):
        clips = [s["clip"] for s in load(demo, name)["segments"]]
        positions = [rank[c] for c in clips]
        assert positions == sorted(positions) and len(set(clips)) == len(clips), (name, clips)


def test_sad_song_gets_calmer_footage(demo):
    # The sad demo song also sounds duller than the happy one, which is what makes music calm
    # to listeners (beats.beat_energy); it is that low energy that asks for calm footage.
    happy = {s["clip"]: s for s in load(demo, "edl_story_happy")["segments"]}
    sad = {s["clip"]: s for s in load(demo, "edl_story_sad")["segments"]}

    # From every clip both films use, the sad one takes a stretch that moves
    # no more than the happy one's; from 07 it takes the calm half instead
    # of the fast one.
    for clip in set(happy) & set(sad):
        assert sad[clip]["motion"] <= happy[clip]["motion"] + 0.02, clip
    assert sad["07_calm_then_fast"]["start"] < happy["07_calm_then_fast"]["start"]
    assert happy["07_calm_then_fast"]["motion"] > sad["07_calm_then_fast"]["motion"] + 0.05
    assert "05_dark" not in sad  # unusable, and the sad film has the room to leave it out


def test_mood_can_be_chosen_by_hand(demo):
    chosen = load(demo, "edl_story_happy_sad")
    auto = load(demo, "edl_story_happy")
    assert chosen["mood"] == pytest.approx(0.1) and auto["mood"] > 0.3
    # The mood sets the range the film moves in: a sad film is calmer throughout, so its shots are longer
    # and there are fewer of them, and its footage is no lighter.
    assert len(chosen["segments"]) < len(auto["segments"])
    light = lambda edl: np.mean([s["lightness"] for s in edl["segments"]])
    assert light(chosen) <= light(auto)


def test_camera_tilt_at_the_end_is_cut_off(demo):
    for name in ("edl_story_happy", "edl_story_sad", "edl_story_happy_sad",
                 "edl_scored_song", "edl_random_song"):
        for s in load(demo, name)["segments"]:
            if s["clip"] == "09_pan_then_tilt_down":
                assert s["start"] + s["frames"] / 30 <= 8.5 + 1e-6  # the tilt starts at 8.5 s


@pytest.mark.parametrize("name", ["scored_song", "random_song", "story_happy", "story_sad"])
def test_rendered_video_cuts_exactly_where_the_edl_says(demo, name):
    edl = load(demo, f"edl_{name}")
    expected = np.cumsum([s["frames"] for s in edl["segments"]])[:-1]

    cap = cv2.VideoCapture(str(demo / "out" / f"edit_{name}.mp4"))
    assert (cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) == (640, 360)
    previous, change = None, []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
        if previous is not None:
            change.append(float(np.abs(gray - previous).mean()))
        previous = gray
    cap.release()
    change = np.array(change)  # change[i] = difference between frame i and i + 1

    assert len(change) + 1 == sum(s["frames"] for s in edl["segments"])
    # Every cut is a jump in the picture, and nothing else is. A fast pan changes
    # every frame a lot, so a jump is measured against the frames around it.
    spikes = []
    for i in range(len(change)):
        around = np.concatenate([change[max(0, i - 3):i], change[i + 1:i + 4]])
        if change[i] > 2.0 * np.median(around) + 1.0:
            spikes.append(i + 1)
    # Every cut of the edit is a jump in the film, at exactly its frame. (A shot can hold a jump of its
    # own: the demo clip that turns from calm to fast, or the stepping zoom. Those are not cuts and are
    # left out of the comparison; together with the frame count above, a cut that drifted would still show.)
    assert set(expected.tolist()) <= set(spikes)
    assert len(spikes) <= len(expected) + 2


def test_match_cuts_keep_the_motion_going(demo):
    def mean_break(name):
        costs = [s["cut_cost"] for s in load(demo, name)["segments"] if s["cut_cost"] is not None]
        return float(np.mean(costs))

    # The sad film picks 6 of 9 clips and leaves out the pan to the left, which would break
    # the run of pans to the right. With these nine clips the music alone already picks the
    # same six, so match cuts can only tie here; tests/test_selection.py and the real footage
    # (break 0.42 with match cuts, 0.70 without) show them lowering the break.
    assert mean_break("edl_story_sad") <= mean_break("edl_story_sad_nomatch")
    directions = [s["motion_in"] for s in load(demo, "edl_story_sad")["segments"]]
    assert "pan left" not in directions
