"""What clips show: the arithmetic around the recognition model, checked on made-up descriptions.

None of these tests needs the model itself: a description is just a list of numbers of length 1.
"""
from types import SimpleNamespace

import numpy as np
import pytest

from beatcut import content
from beatcut.selection import _cut_penalties


def unit(v):
    v = np.asarray(v, dtype=np.float32)
    return v / np.linalg.norm(v)


def described(*frames, every=1.0):
    return {"t": np.arange(len(frames)) * every + every / 2, "content": np.stack([unit(f) for f in frames])}


# Every clip shares a strong common part (the trip), as real footage does; what differs is small beside it.
TRIP = np.array([10.0, 0, 0, 0])
CAR, VIEW, RIVER = np.array([0, 1.0, 0, 0]), np.array([0, 0, 1.0, 0]), np.array([0, 0, 0, 1.0])


def save(folder, clips):
    folder.mkdir(parents=True, exist_ok=True)
    for name, c in clips.items():
        np.savez(folder / f"{name}.npz", t=c["t"], content=c["content"].astype(np.float16),
                 version=np.int64(content.VERSION))


def test_likeness_ignores_what_the_whole_trip_has_in_common():
    clips = {"car1": described(TRIP + CAR, TRIP + CAR), "car2": described(TRIP + 0.9 * CAR + 0.1 * VIEW),
             "view1": described(TRIP + VIEW), "view2": described(TRIP + VIEW + 0.1 * RIVER),
             "river": described(TRIP + RIVER)}
    raw = content.whole(clips["car1"]) @ content.whole(clips["view1"])
    assert raw > 0.95  # to the model, any two clips of one trip are nearly the same picture
    typical = content.typical(clips)
    car1, car2, view1 = (content.apart(content.whole(clips[n]), typical)[0] for n in ("car1", "car2", "view1"))
    assert car1 @ car2 > 0.9      # with the common part gone, the two windscreen clips are alike
    assert car1 @ view1 < 0.0     # and a windscreen clip and a view are not


def test_look_alikes_are_found_and_ordered(tmp_path):
    clips = {"car1": described(TRIP + CAR), "car2": described(TRIP + CAR + 0.1 * VIEW),
             "car3": described(TRIP + CAR + 0.4 * RIVER), "view1": described(TRIP + VIEW),
             "view2": described(TRIP + VIEW), "river": described(TRIP + RIVER)}
    save(tmp_path, clips)
    found = content.look_alikes(tmp_path, "car1")
    assert [name for name, _ in found] == ["car2", "car3"]
    assert all(likeness >= content.ALIKE for _, likeness in found)
    assert content.look_alikes(tmp_path, "car1", among=["car1", "view1", "view2", "river"]) == []
    assert content.look_alikes(tmp_path, "not there") == []


def test_what_a_clip_shows_is_read_at_the_right_moment():
    clip = described(TRIP + CAR, TRIP + CAR, TRIP + VIEW, TRIP + VIEW)  # frames at 0.5, 1.5, 2.5, 3.5 s
    scores = {"content_t": clip["t"], "content": clip["content"]}
    typical = unit(TRIP)
    assert content.shown(scores, 0.2, typical) @ content.apart(unit(TRIP + CAR), typical)[0] == pytest.approx(1.0, abs=1e-4)
    assert content.shown(scores, 3.9, typical) @ content.apart(unit(TRIP + VIEW), typical)[0] == pytest.approx(1.0, abs=1e-4)
    start = content.content_at(clip, 0.0, 2.0)   # the first two seconds: the car
    assert start @ unit(TRIP + CAR) > start @ unit(TRIP + VIEW)


def test_kind_shares_add_up_and_follow_the_nearest_description():
    kinds = {"from the car": unit(TRIP + CAR), "scenery": unit(TRIP + VIEW), "water": unit(TRIP + RIVER)}
    shares = content.kind_shares(unit(TRIP + CAR + 0.05 * VIEW), kinds)
    assert sum(shares.values()) == pytest.approx(1.0)
    assert max(shares, key=shares.get) == "from the car"
    between = content.kind_shares(unit(TRIP + CAR + VIEW), kinds)
    assert between["from the car"] == pytest.approx(between["scenery"], abs=1e-3)
    assert max(between.values()) < content.SURE  # a clip between two kinds is not called either


def test_kinds_file_is_read_back_and_missing_files_mean_nothing_is_known(tmp_path):
    assert content.load_kinds(tmp_path) == {}
    assert content.load_content(tmp_path / "nowhere") == {}
    (tmp_path / "kinds.json").write_text('{"wordings": "", "clips": {"a": ["from the car", 0.97], "b": ["scenery", 0.4]}}')
    assert content.load_kinds(tmp_path) == {"a": ("from the car", 0.97), "b": ("scenery", 0.4)}


def cut_ends(shown_in, shown_out):
    n = len(shown_in)
    blank = np.zeros((2, n, 32))
    return {"motion_in": np.zeros((2, n, 2)), "motion_out": np.zeros((2, n, 2)), "layout_in": blank, "layout_out": blank,
            "horizon_in": np.full((2, n), 0.4), "horizon_out": np.full((2, n), 0.4),
            "content_in": np.stack([shown_in, shown_in]), "content_out": np.stack([shown_out, shown_out])}


def test_a_shot_of_the_same_thing_is_the_cheaper_follow_up():
    typical = unit(TRIP)
    car, view = content.apart(unit(TRIP + CAR), typical)[0], content.apart(unit(TRIP + VIEW), typical)[0]
    vectors = np.stack([car, car, view])  # clips 0 and 1 show the road from the car, clip 2 a view
    ends = cut_ends(vectors, vectors)
    off = _cut_penalties(ends, 0.5, 0.4)(1)
    on = _cut_penalties(ends, 0.5, 0.4, shown=1.0)(1)
    assert off[0, 1] == pytest.approx(off[0, 2])       # without the rule the two follow-ups cost the same
    assert on[0, 1] == pytest.approx(off[0, 1], abs=1e-4)  # the same thing again: nothing added
    assert on[0, 2] > on[0, 1] + 0.9                   # something else: about the whole weight


def test_what_is_shown_is_matched_more_loosely_where_the_song_is_full():
    typical = unit(TRIP)
    car, view = content.apart(unit(TRIP + CAR), typical)[0], content.apart(unit(TRIP + VIEW), typical)[0]
    vectors = np.stack([car, view])
    ends = {key: np.concatenate([value, value[:1]]) for key, value in cut_ends(vectors, vectors).items()}  # three slots
    slots = [SimpleNamespace(arousal=a, section=0) for a in (0.2, 0.2, 0.8)]  # the third shot: the film's fullest part
    penalty = _cut_penalties(ends, 0.0, 0.0, slots=slots, follow=0.5, shown=1.0)
    calm, full = penalty(1)[0, 1], penalty(2)[0, 1]
    assert full == pytest.approx(0.5 * calm)
