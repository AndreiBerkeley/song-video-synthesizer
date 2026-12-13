"""Inputs the app was not built around: odd file names, very short clips, songs that open without a beat.

Each test is a case that went wrong before 2026-12-13, found by running 126 other songs, folders of other
shapes, and an independent review of the code.
"""
import cv2
import numpy as np
import pytest

from beatcut import content
from beatcut.beats import make_music_slots, split_bars, whole_grid
from beatcut.selection import clip_order, is_skipped, longest_shot, usable_range

FPS = 30


def test_a_video_left_out_stays_out_whatever_its_name():
    for name in ("PXL_20261121_123.LS", "Screen Recording 2026-11-21 at 10.30.15", "Zion [day 2]", "clip#1", "plain"):
        assert is_skipped(name, [name]), name
        assert is_skipped(name, [name + ".mp4"]) and is_skipped(name, [name.upper() + ".MOV"])
        assert not is_skipped(name, ["something else", name + "x"])
    assert is_skipped("DJI_0042", ["dji_00*"]) and not is_skipped("DJI_0142", ["dji_00*"])   # wildcards still work
    assert is_skipped("Zion [day 2]", ["zion [day ?]"]) and not is_skipped("a", ["[abc]"])   # brackets are just brackets


def shaky(seconds, bump_at):
    t = np.arange(int(seconds * 10)) / 10
    dy = np.zeros(len(t))
    dy[int(bump_at * 10)] = 0.6   # one jolt up or down
    return {"t": t, "duration": seconds, "flow_dy": dy, "flow_dx": np.zeros(len(t))}


def test_one_bump_in_the_middle_does_not_remove_a_short_clip():
    low, high = usable_range(shaky(5.0, 2.5), margin=0.3, window=3.5)
    assert high - low >= 2.0   # it used to be cut from both sides, leaving nothing
    low, high = usable_range(shaky(20.0, 10.0), margin=0.3, window=3.5)
    assert (low, high) == (0.3, 19.7)   # in a long clip a bump in the middle never mattered


def test_the_longest_shot_leaves_room_for_the_whole_dissolve():
    scores = {f"c{i}": {"t": np.arange(106) / 10, "duration": 10.6, "flow_dy": np.zeros(106), "flow_dx": np.zeros(106)}
              for i in range(16)}
    settings = {"edge_margin": 0.3, "trim": {}}
    plain, with_dissolves = longest_shot(scores, settings, 0.0), longest_shot(scores, settings, 0.5)
    assert plain == pytest.approx(10.0)
    # A shot of L seconds with dissolves needs L/4 of footage on each side, all of it inside the clip.
    assert with_dissolves * 1.5 <= 10.0 + 1e-9


def test_parts_of_clips_without_a_recording_time_keep_the_order_of_the_clips():
    scores = {}
    for name in ("clip", "clip 2", "clip 3"):   # a space sorts before "#", which used to put "clip" last
        for k, start in enumerate((0.0, 20.0), 1):
            scores[f"{name}#{k:02d}"] = {"part_of": name, "part_from": start, "created": float("nan")}
    assert clip_order(scores) == ["clip#01", "clip#02", "clip 2#01", "clip 2#02", "clip 3#01", "clip 3#02"]


def test_a_song_that_opens_without_a_beat_still_gets_bar_lines_there():
    late = np.arange(600, 2400, 20)                    # the tracker's first beat is 14 s in (43 frames a second)
    frames = whole_grid(late, 2500)
    assert frames[0] < 20 and frames[-1] >= 2500 - 20  # beats now run from the start to the end
    assert np.all(np.abs(np.diff(frames) - 20) <= 1)   # at the song's own pace
    assert set(late) <= set(frames)

    times = frames / 43.0
    beats = {"beat_times": times, "duration": 2500 / 43.0, "bar_phase": 0, "beats_per_bar": 4, "section_beats": [],
             "beat_arousal": np.full(len(times), 0.3), "loudness": np.ones(100), "loudness_rate": 2.0}
    lengths = [s.frames / FPS for s in make_music_slots(beats, FPS, (6.0, 2.5), (2.0, 8.0))]
    assert max(lengths) <= 8.0 + 1e-6                  # without the grid the opening was one shot of 14 s


def test_a_broken_energy_value_does_not_hang_the_planning():
    assert sum(split_bars(6, 2.0, float("nan"))) == 6
    times = 0.5 * np.arange(60)
    beats = {"beat_times": times, "duration": 30.0, "bar_phase": 0, "beats_per_bar": 4, "section_beats": [],
             "beat_arousal": np.full(len(times), np.nan), "loudness": np.ones(100), "loudness_rate": 4.0}
    slots = make_music_slots(beats, FPS)
    assert sum(s.frames for s in slots) == 30 * FPS


def test_a_short_calm_film_is_still_more_than_one_shot():
    times = 0.2 + (60 / 72) * np.arange(14)            # 72 beats a minute, about 11 s of song
    beats = {"beat_times": times, "duration": float(times[-1]) + 0.3, "bar_phase": 0, "beats_per_bar": 4,
             "section_beats": [], "beat_arousal": np.full(len(times), 0.1), "loudness": np.ones(100), "loudness_rate": 4.0}
    slots = make_music_slots(beats, FPS, (9.0, 3.75), (3.0, 12.0), 0.0, 10.0)   # as the app asks with dissolves
    assert len(slots) >= 2


def write_clip(path, frames):
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (160, 90))
    rng = np.random.default_rng(0)
    for _ in range(frames):
        out.write(rng.integers(0, 255, (90, 160, 3), dtype=np.uint8))
    out.release()


def test_a_clip_of_a_third_of_a_second_can_be_described(tmp_path):
    write_clip(tmp_path / "blink.mp4", 10)
    times, frames = content.sample_frames(tmp_path / "blink.mp4")
    assert len(frames) == 1 and times[0] == 0.0
    write_clip(tmp_path / "normal.mp4", 75)
    assert len(content.sample_frames(tmp_path / "normal.mp4")[1]) == 2   # at 0.5 and 1.5 s


def test_one_unreadable_file_does_not_stop_the_analysis(tmp_path, capsys):
    from beatcut.analysis import analyze_folder

    write_clip(tmp_path / "good.mp4", 45)
    (tmp_path / "broken.mp4").write_bytes(b"this is not a video")
    assert analyze_folder(tmp_path, tmp_path / "scores") == 1
    assert (tmp_path / "scores" / "good.npz").exists() and not (tmp_path / "scores" / "broken.npz").exists()
    assert "skipped broken.mp4" in capsys.readouterr().out


def test_a_song_id_is_only_ever_one_of_ours():
    from server import music

    for bad in ("../../web/index", "*", "", "abc", "0123456789abcdeg", "0123456789ABCDEF"):
        with pytest.raises(music.SongError):
            music.path_of(bad)


def test_picture_addresses_survive_any_file_name():
    from server import footage

    for name in ("Day #2", "Angel's Landing", 'say "hi"', "a b?c&d", "ü 100%"):
        url = footage.thumb_url("abc123", name, {"signature": "5|7"})
        path = url.split("?")[0]
        assert not set(path) & set("#'\" ?&") and "?v=" in url
    one = footage.thumb_url("abc123", "clip", {"signature": "5|7"})
    assert one != footage.thumb_url("abc123", "clip", {"signature": "5|8"})   # a changed file gets a new address


def test_wanted_shot_lengths_are_scaled_into_what_the_footage_allows():
    from beatcut.cli import squeezed

    assert squeezed((6.0, 2.5), (2.0, 8.0)) == [6.0, 2.5]                 # room enough: nothing changes
    calm, lively = squeezed((9.0, 3.75), (2.69, 5.38))                    # dissolves on short clips
    assert calm == pytest.approx(5.38) and lively == pytest.approx(3.75)  # the calmest music gets the longest shot
    assert squeezed((9.0, 3.75), (1.65, 3.3)) == [3.3, 3.3]               # no room at all: every shot the same


def test_a_section_boundary_moves_one_bar_when_that_mends_the_shots():
    # Bars of 2 s and shots allowed from 3 to 5 s: only two bars to a shot will do. The song's sections are
    # 7 and 9 bars long, so each would be left with a single bar; where a section starts is only known to
    # within a few seconds, and moving the boundary one bar leaves 8 and 8 (or 6 and 10).
    times = 0.5 * np.arange(65)                        # 16 bars; the film ends on the last bar line
    beats = {"beat_times": times, "duration": 40.0, "bar_phase": 0, "beats_per_bar": 4, "section_beats": [28],
             "beat_arousal": np.full(len(times), 0.5), "loudness": np.ones(100), "loudness_rate": 2.5}
    slots = make_music_slots(beats, FPS, (4.0, 4.0), (3.0, 5.0), 0.0, 32.2)
    assert [s.frames / FPS for s in slots] == [4.0] * 8
    assert len({s.section for s in slots}) == 2        # it is still two sections
    # A boundary that sits well stays where it is: sections of 8 and 8 bars are not touched.
    beats["section_beats"] = [32]
    even = make_music_slots(beats, FPS, (4.0, 4.0), (3.0, 5.0), 0.0, 32.2)
    assert [s.section for s in even] == [0] * 4 + [1] * 4


def test_a_fast_reading_is_counted_at_half_pace_on_the_beats_that_carry_the_bass():
    from beatcut.beats import FAST, slower_count

    frames = np.arange(10, 1000, 16)                  # a beat every 16 frames: about 161 a minute
    mel = np.ones((64, 1010)) * 0.01
    mel[:3, frames[1::2]] = 5.0                       # the bass falls on every other beat, starting with the second
    kept, tempo = slower_count(frames, 161.0, mel)
    assert tempo == pytest.approx(80.5) and list(kept) == list(frames[1::2])
    mel[:] = 0.01
    mel[:3, frames[0::2]] = 5.0                       # ... or with the first
    assert list(slower_count(frames, 161.0, mel)[0]) == list(frames[0::2])
    same, tempo = slower_count(frames, FAST - 1, mel)  # a moderate reading is left alone
    assert tempo == FAST - 1 and len(same) == len(frames)


def test_the_cutting_pace_swings_with_the_song_but_a_flat_song_keeps_one_length():
    times = 0.5 * np.arange(129)                      # 32 bars of 2 s
    calm_then_full = np.where(np.arange(len(times)) < 64, 0.3, 0.7)
    beats = {"beat_times": times, "duration": 64.5, "bar_phase": 0, "beats_per_bar": 4, "section_beats": [64],
             "beat_arousal": calm_then_full, "loudness": np.ones(100), "loudness_rate": 1.5}
    slots = make_music_slots(beats, FPS, (6.0, 2.5), (2.0, 8.0), 0.0, 64.2)
    first = [s.frames / FPS for s in slots if s.section == 0]
    second = [s.frames / FPS for s in slots if s.section == 1]
    assert np.mean(first) >= 1.9 * np.mean(second)    # the calm half gets shots twice as long as the full half
    beats["beat_arousal"] = np.full(len(times), 0.5)
    flat = [s.frames / FPS for s in make_music_slots(beats, FPS, (6.0, 2.5), (2.0, 8.0), 0.0, 64.2)]
    assert max(flat) == min(flat)
