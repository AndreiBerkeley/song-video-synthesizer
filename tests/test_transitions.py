"""Slow dissolves: their length, the room they need, and the rendered film."""
import json

import cv2
import numpy as np
import pytest

from beatcut import transitions
from beatcut.beats import Slot
from beatcut.cli import main
from beatcut.testdata import make_demo

FPS = 30.0


def test_a_dissolve_lasts_half_the_shorter_shot_and_no_more_than_the_limit():
    slots = [Slot(0, 0.0, 120, 1.0), Slot(1, 4.0, 60, 1.0), Slot(2, 6.0, 600, 1.0), Slot(3, 26.0, 600, 1.0)]
    transitions.plan(slots, FPS, share=0.5, longest=4.0)
    assert [s.handle_in for s in slots] == [0, 15, 15, 60]   # half of 30, 30 and 120 frames
    assert [s.handle_out for s in slots] == [15, 15, 60, 0]
    # Every shot is seen on its own for at least half its length.
    assert all(s.handle_in + s.handle_out <= s.frames / 2 for s in slots)


def test_dissolves_are_slow_where_the_song_is_calm_and_quick_where_it_is_full():
    slots = [Slot(0, 0.0, 180, 0.1, arousal=0.1), Slot(1, 6.0, 180, 0.0, arousal=0.0),
             Slot(2, 12.0, 180, 0.5, arousal=0.5), Slot(3, 18.0, 180, 1.0, arousal=1.0), Slot(4, 24.0, 12, 1.0, arousal=1.0)]
    transitions.plan(slots, FPS, share=0.5, longest=4.0, energy=0.6)
    seconds = [2 * s.handle_in / FPS for s in slots[1:]]
    assert seconds[0] == pytest.approx(3.0, abs=0.1)    # into a calm shot: half of a six-second shot
    assert seconds[1] == pytest.approx(2.1, abs=0.1)    # into a shot at middling energy
    assert seconds[2] == pytest.approx(1.2, abs=0.1)    # into a shot at full energy
    assert seconds[3] == 0                              # too short to be a dissolve: a plain cut
    same = [Slot(i, 6.0 * i, 180, 0.5, arousal=e) for i, e in enumerate((0.0, 1.0, 0.0))]
    transitions.plan(same, FPS, share=0.5, longest=4.0)  # without the rule, energy plays no part
    assert same[1].handle_in == same[2].handle_in == 45


def test_neighbours_are_matched_closely_in_calm_parts_and_loosely_in_full_ones():
    from beatcut.selection import _cut_penalties

    rng = np.random.default_rng(5)
    clips, shots = 4, 4
    ends = {"motion_out": np.zeros((shots, clips, 2)), "motion_in": np.zeros((shots, clips, 2)),
            "layout_out": np.zeros((shots, clips, 32)), "layout_in": np.zeros((shots, clips, 32)),
            "horizon_out": np.full((shots, clips), np.nan), "horizon_in": np.full((shots, clips), np.nan),
            "grid_out": rng.random((shots, clips, 18, 32)).astype(np.float32),
            "grid_in": rng.random((shots, clips, 18, 32)).astype(np.float32)}
    # Energies 0, 0.2, 1.0 within one section, then a new section at low energy.
    slots = [Slot(0, 0.0, 90, 0.0, arousal=0.0, section=0), Slot(1, 3.0, 90, 0.2, arousal=0.2, section=0),
             Slot(2, 6.0, 90, 1.0, arousal=1.0, section=0), Slot(3, 9.0, 90, 0.1, arousal=0.1, section=1)]
    plain = _cut_penalties(ends, 0.0, 0.0, dissolve=1.0)
    follows = _cut_penalties(ends, 0.0, 0.0, dissolve=1.0, slots=slots, follow=0.5)
    assert np.allclose(follows(1), 0.9 * plain(1))   # a calm part: almost in full
    assert np.allclose(follows(2), 0.5 * plain(2))   # the fullest part: half
    assert np.allclose(follows(3), 0.5 * plain(3))   # the first shot of a new section: as loose as the fullest


def test_poorly_matched_shots_get_a_shorter_dissolve():
    assert transitions.kept_share(0.9) == 1.0 and transitions.kept_share(0.5) == 1.0
    assert transitions.kept_share(0.2) == pytest.approx(1 / 3) and transitions.kept_share(-0.4) == pytest.approx(1 / 3)
    assert 1 / 3 < transitions.kept_share(0.3) < transitions.kept_share(0.4) < 1.0


def test_pairs_that_can_be_lined_up_cost_little():
    from beatcut.matchcuts import dissolve_cost

    rng = np.random.default_rng(4)
    scene = cv2.GaussianBlur(rng.random((18, 60)).astype(np.float32), (0, 0), 3)
    view = lambda x: scene[:, x:x + 32]
    cost = dissolve_cost(np.stack([view(10)]), np.stack([view(10), view(12), view(26)]), reach=0.1)[0]
    assert cost[0] < 0.01             # the same view
    assert cost[1] < 0.05             # the same view a little to the side: the shift finds it
    assert cost[2] > cost[1] + 0.2    # a different part of the scene


def test_the_shift_that_lines_two_pictures_up_is_found():
    rng = np.random.default_rng(3)
    scene = cv2.GaussianBlur((rng.random((720, 1500)) * 255).astype(np.uint8), (0, 0), 40)
    scene = cv2.cvtColor(cv2.normalize(scene, None, 0, 255, cv2.NORM_MINMAX), cv2.COLOR_GRAY2BGR)
    first, second = scene[:, 100:1380], scene[:, 180:1460]  # the second picture shows the scene 80 px further right
    shift, before, after = transitions.best_shift(first, second, reach=0.1)
    assert shift[0] == pytest.approx(80 / 1280, abs=1 / 64) and shift[1] == 0
    assert after > before + 0.05
    same, before, after = transitions.best_shift(first, first, reach=0.1)
    assert not same.any() and before == after


@pytest.fixture(scope="module")
def film(tmp_path_factory):
    folder = tmp_path_factory.mktemp("dissolve")
    config = make_demo(folder)
    config.write_text(config.read_text() + "\nrender:\n  transition: dissolve\n  preview: {width: 640, height: 360}\n")
    # The happy song has shots short enough that a shot and its two dissolves fit in a 10 s demo clip.
    assert main(["--config", str(config), "run", "--song", str(folder / "happy.wav")]) == 0
    return folder


def test_shots_leave_room_for_their_dissolves(film):
    edl = json.loads((film / "out" / "edl_story_happy.json").read_text())
    segments = edl["segments"]
    assert len(segments) >= 4
    assert edl["transition"] == "dissolve" and len(edl["dissolves"]) == len(segments) - 1
    assert segments[0]["handle_in"] == 0 and segments[-1]["handle_out"] == 0
    for before, after in zip(segments, segments[1:]):
        assert before["handle_out"] == after["handle_in"] > 0
    for s in segments:  # the demo clips are 10 s long
        assert s["start"] - s["handle_in"] / FPS >= 0 and s["start"] + (s["frames"] + s["handle_out"]) / FPS <= 10.0


def test_the_film_keeps_its_length_and_has_no_hard_cut(film):
    edl = json.loads((film / "out" / "edl_story_happy.json").read_text())
    cap = cv2.VideoCapture(str(film / "out" / "edit_story_happy.mp4"))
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
    assert len(change) + 1 == sum(s["frames"] for s in edl["segments"])  # frames are replaced, not added
    cuts = np.cumsum([s["frames"] for s in edl["segments"]])[:-1]
    # At a hard cut the picture jumps by 20 grey levels or more in these clips; through a dissolve it never does.
    assert max(change[c - 1] for c in cuts) < 8.0


def test_a_repainter_gets_the_mixed_frames_of_every_dissolve_and_the_film_keeps_its_length(film):
    """The AI blend hands each dissolve to a painter; here a stand-in that inverts the picture."""
    import yaml

    from beatcut.config import load_config

    cfg = load_config(film / "config.yaml")
    edl = json.loads((film / "out" / "edl_story_happy.json").read_text())
    seen = []

    def repaint(frames):
        seen.append(len(frames))
        return [255 - f for f in frames]

    out = film / "out" / "repainted.mp4"
    transitions.render(edl, cfg["paths"]["proxies"], film / "happy.wav", out, 640, 360, repaint=repaint)
    assert len(seen) == len(edl["segments"]) - 1
    assert seen == [int(round(d["seconds"] * FPS)) for d in edl["dissolves"]]
    cap = cv2.VideoCapture(str(out))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == sum(s["frames"] for s in edl["segments"])
    # The middle of the first dissolve is the stand-in's inverted picture, so it differs from the dissolve film.
    cut = edl["segments"][0]["frames"]
    cap.set(cv2.CAP_PROP_POS_FRAMES, cut)
    painted = cap.read()[1].astype(np.float32)
    plain = cv2.VideoCapture(str(film / "out" / "edit_story_happy.mp4"))
    plain.set(cv2.CAP_PROP_POS_FRAMES, cut)
    assert np.abs(painted - plain.read()[1].astype(np.float32)).mean() > 30
