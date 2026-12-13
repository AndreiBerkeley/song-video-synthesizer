"""The rules that read the song and the new clip measures (see docs/matching_rules.md)."""
import cv2
import numpy as np
import pytest

from beatcut import motion, quality
from beatcut.beats import bar_phase, film_energy, make_music_slots, section_starts, song_valence

FPS = 30.0


def fake_song(count=120, beat=0.5, phase=2, calm_until=58, sections=(58,)):
    """Beats every `beat` seconds; bars start at beat `phase`; calm, then energetic."""
    arousal = np.where(np.arange(count) < calm_until, 0.1, 0.9)
    return {"beat_times": np.arange(count) * beat, "duration": count * beat, "bar_phase": phase,
            "beats_per_bar": 4, "section_beats": list(sections), "beat_arousal": arousal,
            "valence": 0.8, "tempo": 60.0 / beat,
            "loudness": np.ones(10 * count), "loudness_rate": 10 / beat}


def test_bar_starts_are_where_the_low_spectrum_changes():
    rng = np.random.default_rng(0)
    chords = [rng.random(12) for _ in range(8)]
    # The harmony changes every four beats, first at beat 3.
    low = np.stack([chords[((b - 3) // 4) % 8] + 0.02 * rng.random(12) for b in range(64)], axis=1)
    assert bar_phase(low) == 3


def test_sections_are_found_and_moved_to_a_bar_line():
    rng = np.random.default_rng(1)
    verse, chorus = rng.normal(size=(20, 1)), rng.normal(size=(20, 1))
    features = np.hstack([verse + 0.2 * rng.normal(size=(20, 50)), chorus + 0.2 * rng.normal(size=(20, 46))])
    assert section_starts(features, phase=0) == [48]  # the change is at beat 50; bars start every 4 beats
    assert section_starts(features, phase=2) == [50]
    assert section_starts(features[:, :40], phase=0) == []  # too short to have sections


def test_cuts_fall_on_bar_lines_and_energetic_music_gets_shorter_shots():
    song = fake_song()
    slots = make_music_slots(song, FPS, shot_range=(6.0, 2.5), limits=(2.0, 8.0))
    bar_lines = {round(t, 3) for t in song["beat_times"][2::4]}
    starts = [round(s.start, 3) for s in slots]
    assert starts[0] == 0.0 and all(t in bar_lines for t in starts[1:])
    # A new section starts with a cut: at the boundary found, or one bar from it (it is only known to within
    # a few seconds, and may move a bar where that gives the shots around it an allowed length).
    assert {round(song["beat_times"][b], 3) for b in (54, 58, 62)} & set(starts)
    calm = [s.frames / FPS for s in slots if s.arousal < 0.5]
    lively = [s.frames / FPS for s in slots if s.arousal > 0.5]
    # The last shot of a section may be shorter: it takes the bars that are left over.
    assert np.median(calm) > np.median(lively)
    assert all(2.0 <= s.frames / FPS <= 8.0 for s in slots)
    assert {s.section for s in slots} == {0, 1}
    assert sum(s.frames for s in slots) == round(song["duration"] * FPS)  # runs to the end of the song


def test_film_ends_on_a_bar_line_within_the_asked_length():
    song = fake_song()
    slots = make_music_slots(song, FPS, song_start=3.0, max_duration=30.0)
    end = 3.0 + sum(s.frames for s in slots) / FPS
    assert 3.0 + 30.0 - 2.0 <= end <= 3.0 + 30.0 + 1e-6  # at most one bar (2 s) short
    assert round(end, 3) in {round(t, 3) for t in song["beat_times"][2::4]}
    assert slots[0].start == 0.0


def test_an_opening_before_the_first_bar_and_leftover_bars_do_not_make_a_shot_too_long():
    # Bars of 2 s starting at 1.5 s; a first section of four bars, then a long one. Calm music wants 5.6 s shots,
    # so a group is three bars: the fourth is left over and the 1.5 s opening has to go somewhere too.
    song = fake_song(count=80, beat=0.5, phase=3, calm_until=80, sections=(19,))
    slots = make_music_slots(song, FPS, shot_range=(6.0, 2.5), limits=(2.0, 8.0))
    lengths = [s.frames / FPS for s in slots]
    assert max(lengths) <= 8.0 * 1.15 and min(lengths) >= 2.0, lengths
    assert slots[0].start == 0.0 and round(slots[1].start, 3) in {round(t, 3) for t in song["beat_times"][3::4]}
    assert sum(s.frames for s in slots) == round(song["duration"] * FPS)


def test_pace_doubles_the_shots():
    song = fake_song()
    normal = make_music_slots(song, FPS, (6.0, 2.5), (2.0, 8.0))
    slow = make_music_slots(song, FPS, (12.0, 5.0), (4.0, 16.0))
    assert len(slow) < len(normal)


def test_the_parts_of_a_song_are_spread_around_the_tone_of_the_film():
    times = np.arange(100) * 0.5
    quiet_song = {"beat_times": times, "duration": 50.0,  # all of it calm against songs in general: 0.05 to 0.35
                  "beat_energy": np.where(times < 25, 0.05, 0.35)}
    sad = film_energy(quiet_song, tone=0.1)
    assert sad[:50].mean() == pytest.approx(0.0, abs=0.01) and sad[50:].mean() == pytest.approx(0.5, abs=0.01)
    happy = film_energy(quiet_song, tone=0.9)   # the same rise and fall, placed where the tone is
    assert happy[:50].mean() == pytest.approx(0.5, abs=0.01) and happy[50:].mean() == pytest.approx(1.0, abs=0.01)
    middle = film_energy(quiet_song, tone=0.5)
    assert middle.min() == pytest.approx(0.25, abs=0.01) and middle.max() == pytest.approx(0.75, abs=0.01)
    # Only the stretch the film uses counts: its first 20 s are all quiet, so they are not spread at all.
    part = film_energy(quiet_song, tone=0.5, max_duration=20.0)
    assert np.ptp(part[:40]) < 0.01
    # A song that hardly changes is not stretched into one that does.
    flat = {"beat_times": times, "duration": 50.0, "beat_energy": 0.4 + 0.02 * np.sin(times)}
    assert np.ptp(film_energy(flat, tone=0.5)) < 0.1


def test_valence_is_the_mode_unless_the_user_chooses():
    song = fake_song()
    assert song_valence(song) == 0.8 and song_valence(song, "auto") == 0.8
    assert song_valence(song, "sad") == 0.1 and song_valence(song, 0.4) == 0.4
    with pytest.raises(ValueError):
        song_valence(song, 3)


def test_a_pan_under_a_plain_sky_counts_in_full():
    rng = np.random.default_rng(2)
    ground = cv2.GaussianBlur((rng.random((90, 400)) * 255).astype(np.uint8), (0, 0), 1.5)
    def frame(shift):
        picture = np.full((180, 320), 200, np.uint8)  # the upper half is plain sky
        picture[90:] = ground[:, 40 + shift:360 + shift]
        return picture
    parts = motion.motion_parts(frame(0), frame(4), dt=0.1)  # the camera pans right by 4 pixels
    true = 4 / 320 / 0.1
    assert parts["cam_dx"] == pytest.approx(-true, rel=0.2)
    assert parts["camera"] == pytest.approx(true, rel=0.2)
    assert parts["motion"] < 0.75 * true  # the mean flow misses the sky
    assert parts["scene"] < 0.2 * true


def test_lightness_and_yellow():
    solid = lambda b, g, r: np.full((20, 20, 3), (b, g, r), np.uint8)
    assert quality.lab(solid(255, 255, 255))[0] == pytest.approx(1.0, abs=0.01)
    assert quality.lab(solid(0, 0, 0))[0] == pytest.approx(0.0, abs=0.01)
    assert quality.lab(solid(0, 220, 220))[1] > 0.5 > 0 > quality.lab(solid(220, 60, 0))[1]


def test_every_beat_gets_a_value_even_when_the_first_beat_is_the_first_frame():
    from beatcut.beats import per_beat

    values = np.arange(100, dtype=float)[None, :]
    late = per_beat(values, np.array([10, 40, 70]))
    assert late.shape == (1, 3) and late[0, 0] == pytest.approx(values[0, 10:40].mean())
    assert late[0, 2] == pytest.approx(values[0, 70:].mean())  # the last beat runs to the end of the song
    # A song whose first beat is its very first frame used to come back one value short, and the film then
    # ignored the song's energy altogether (6 of 126 songs tried on 2026-12-13).
    first = per_beat(values, np.array([0, 40, 70]))
    assert first.shape == (1, 3) and first[0, 0] == pytest.approx(values[0, 0:40].mean())
    assert per_beat(values, np.array([99])).shape == (1, 1) and per_beat(values, np.array([], dtype=int)).shape == (1, 0)


def test_bars_are_split_into_the_best_possible_shots():
    import itertools

    from beatcut import beats as B

    def cost(groups, bar, wanted, limits, lead, tail):
        total = 0.0
        for i, bars in enumerate(groups):
            length = bars * bar + (lead if i == 0 else 0.0) + (tail if i == len(groups) - 1 else 0.0)
            outside = max(0.0, np.log(limits[0] / length)) + max(0.0, np.log(length / limits[1]))
            total += length * (abs(np.log(length / wanted)) + B.OUTSIDE * outside + (0.0 if bars in B.BAR_GROUPS else B.UNEVEN))
        return total

    def every_split(count):
        for cuts in itertools.product([False, True], repeat=count - 1):
            edges = [0] + [i + 1 for i, cut in enumerate(cuts) if cut] + [count]
            yield [b - a for a, b in zip(edges, edges[1:])]

    rng = np.random.default_rng(3)
    for _ in range(120):
        count, bar, wanted = int(rng.integers(1, 9)), rng.uniform(0.8, 3.2), rng.uniform(2.5, 9.0)
        limits = (rng.uniform(1.5, 3.0), rng.uniform(5.0, 12.0))
        lead, tail = rng.choice([0.0, rng.uniform(0, 1.5)]), rng.choice([0.0, rng.uniform(0, 1.5)])
        found = B.split_bars(count, bar, wanted, limits, lead, tail)
        assert sum(found) == count
        assert cost(found, bar, wanted, limits, lead, tail) == pytest.approx(
            min(cost(groups, bar, wanted, limits, lead, tail) for groups in every_split(count)))
    assert B.split_bars(8, 2.0, 4.0) == [2, 2, 2, 2]
    assert B.split_bars(40, 0.5, 2.5) == [6] * 6 + [4]  # 5 bars would be 2.5 s exactly, but phrases do not come in fives


def test_a_film_that_runs_to_the_end_of_the_song_keeps_its_last_shot_within_the_limits():
    # 40 beats of 0.5 s (bars of 2 s) and then 1.4 s of song after the last beat: that tail belongs to the
    # last shot, which used to become 3 bars + 1.4 s = 7.4 s against a limit of 6.
    times = 0.2 + 0.5 * np.arange(41)
    beats = {"beat_times": times, "duration": float(times[-1] + 1.4), "bar_phase": 0, "beats_per_bar": 4,
             "section_beats": [], "beat_arousal": np.full(len(times), 0.3), "loudness": np.ones(100),
             "loudness_rate": 4.0}
    slots = make_music_slots(beats, 30, (6.0, 6.0), (3.0, 6.0))
    lengths = [s.frames / 30 for s in slots]
    assert sum(s.frames for s in slots) == round(beats["duration"] * 30)  # the film is the whole song
    assert max(lengths) <= 6.0 + 1e-6 and min(lengths) >= 3.0 - 1e-6
