"""What is read from the song: beats, bars, sections, valence and arousal, and the cut grid.

Emotion in music is described by two separate things (Russell 1980): valence, from sad to happy,
and arousal, from calm to energetic. They come from different cues: major or minor mode moves
valence, tempo and loudness move arousal (Husain et al. 2002; Schubert 2004). So they are kept
apart here. Valence is one number for the song. Arousal is a curve over the song, because a song
has calm and energetic passages, and the film should follow them. How arousal is read from the
sound was fitted to listeners' ratings (`beat_energy`); in that data the brightness of a song's
sound says how energetic it is, loudness says where it rises and falls, and tempo says little.

librosa finds the beats (Ellis 2007) and the key. `song_structure` adds which beats start a bar
(after Davies and Plumbley 2006), where the sections change (after Foote 2000) and the arousal of
every beat. `make_music_slots` turns all that into "slots", the gaps between two cuts that the
vision side fills with footage: cuts on bar lines, shorter shots where the song is energetic.
`make_slots` is the older grid with a cut every fixed number of beats.

docs/matching_rules.md lists every rule here with its source, and says which numbers are our own.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .media import run

SAMPLE_RATE = 22050
HOP = 512
LEAD = 0.1  # seconds, see make_slots

# Krumhansl-Kessler key profiles: how strongly each of the 12 pitch classes
# belongs to a major or minor key built on the first one.
MAJOR_PROFILE = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR_PROFILE = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
NOTES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
SLOW, FAST = 70.0, 140.0  # BPM counted as fully calm / fully lively (our scale; no source)
BEATS_PER_BAR = 4          # assumed: nothing here detects the time signature
LOW_BAND = 1400.0          # Hz; bar lines are judged on the spectrum below this (Davies and Plumbley 2006)
SECTION_REACH = 16         # beats compared on each side of a possible section boundary
MIN_SECTION = 16           # beats; a section is at least this long
MIN_RANGE_DB = 6.0         # a song quieter-to-louder by less than this is not stretched to "calm to energetic"
FLOOR_DB = 40.0            # loudness more than this far below the song's loudest beat counts as silence
BAR_GROUPS = (1, 2, 3, 4, 6, 8, 12, 16)  # a shot lasts this many bars; with only 1, 2, 4, 8 calm and
                                       # energetic sections would often round to the same length
NAMED_MOODS = {"sad": 0.1, "calm": 0.3, "neutral": 0.5, "happy": 0.8, "energetic": 1.0}


@dataclass
class Slot:
    """One gap between two cuts in the finished edit."""
    index: int
    start: float     # seconds from the start of the edit
    frames: int      # length in output frames
    strength: float  # 0..1, loudness of the song in this slot relative to the loudest slot
    arousal: float = 0.0  # 0 calm .. 1 energetic: how the song sounds during this slot
    section: int = 0      # which section of the song the slot lies in
    handle_in: int = 0    # frames of footage needed before the shot's start, for a dissolve into it
    handle_out: int = 0   # frames of footage needed after the shot's end, for a dissolve out of it


def load_audio(path: str | Path, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Decode any audio file ffmpeg understands (mp3, m4a, wav ...) to mono float32."""
    raw = run(["ffmpeg", "-v", "error", "-i", path, "-f", "f32le",
               "-ac", "1", "-ar", sr, "-"]).stdout
    return np.frombuffer(raw, dtype=np.float32)


def detect_beats(song: str | Path) -> dict:
    """Beat times of a song plus its loudness curve."""
    import librosa  # imported here because it is slow to load

    y = load_audio(song)
    if y.size == 0:
        raise RuntimeError(f"no audio decoded from {song}")
    envelope = librosa.onset.onset_strength(y=y, sr=SAMPLE_RATE, hop_length=HOP)
    # trim=False keeps the beat grid running through quiet passages. With the
    # default, librosa drops all beats of a soft intro or outro and the edit
    # would hold a single shot there.
    tempo, frames = librosa.beat.beat_track(
        onset_envelope=envelope, sr=SAMPLE_RATE, hop_length=HOP, trim=False
    )
    frames = whole_grid(np.asarray(frames, dtype=int), len(envelope))
    tempo = float(np.atleast_1d(tempo)[0])
    measures = frame_measures(y)
    frames, tempo = slower_count(frames, tempo, measures["mel"])
    key, valence = detect_key(librosa.feature.chroma_cqt(y=y, sr=SAMPLE_RATE, hop_length=HOP * 4))
    return {
        **song_structure(y, np.asarray(frames, dtype=int), tempo, measures),
        "tempo": tempo,
        "duration": y.size / SAMPLE_RATE,
        "beat_times": librosa.frames_to_time(frames, sr=SAMPLE_RATE, hop_length=HOP),
        "loudness": librosa.feature.rms(y=y, hop_length=HOP)[0],  # RMS per hop
        "loudness_rate": SAMPLE_RATE / HOP,
        "key": key,
        "valence": valence,
    }


def whole_grid(frames: np.ndarray, count: int) -> np.ndarray:
    """Carry the beats on, at the song's own pace, over a stretch without beats at its start or end.

    A song may open or close with a held chord, a drone or near silence, and the beat tracker then finds its
    first beat many seconds in. Without beats there are no bar lines, and the whole stretch would be one
    shot however long. Counting on in time gives it bar lines like the rest of the song.
    """
    if len(frames) < 4:
        return frames
    step = float(np.median(np.diff(frames)))
    if step < 1:
        return frames
    before = np.arange(frames[0] - step, -0.5, -step)[::-1]
    after = np.arange(frames[-1] + step, count - 0.5 * step, step)
    return np.concatenate([np.round(before), frames, np.round(after)]).astype(int)


FAST = 140.0   # beats a minute above which a reading is taken to be double the pace people would count
BASS = 150.0   # Hz; the beat people count is where the bass and the bass drum fall


def slower_count(frames: np.ndarray, tempo: float, mel: np.ndarray) -> tuple[np.ndarray, float]:
    """Count a fast reading at half its pace, keeping the half of the beats that carry the bass.

    A beat tracker can lock on twice the pace a listener would tap: "Take Me Home, Country Roads" is read at
    161 beats a minute and counted at about 82. Which is right cannot always be told from the sound, and for
    energy it does not matter (tempo plays no part in it). For cutting it does: four of the tracker's beats
    would then be half a bar, and a cut on such a "bar line" can fall in the middle of a real bar. Counting
    too slowly has no such cost, since every second real bar line is still a bar line. So above FAST beats
    a minute every other beat is dropped. The ones kept are those on which the low end (below BASS Hz) is
    stronger: in the song above the bass is 1.4 times as strong on them as on the beats between.
    The threshold is our choice; the reasoning is the one just given.
    """
    if tempo <= FAST or len(frames) < 8:
        return frames, tempo
    low = mel[: max(1, int(np.searchsorted(_mel_frequencies(mel.shape[0]), BASS)))].sum(axis=0)
    on_beat = np.array([low[max(f - 2, 0):f + 3].max() for f in np.clip(frames, 0, len(low) - 1)])
    first = 0 if np.median(on_beat[0::2]) >= np.median(on_beat[1::2]) else 1
    return frames[first::2], tempo / 2.0


def _mel_frequencies(count: int) -> np.ndarray:
    import librosa

    return librosa.mel_frequencies(n_mels=count, fmax=SAMPLE_RATE / 2)


def per_beat(values: np.ndarray, frames: np.ndarray) -> np.ndarray:
    """Mean of a per-frame measure (rows x frames) over every beat: from each beat to the next.

    Always one value per beat, the last beat running to the end of the song. (An earlier version lost the
    first beat of any song whose first beat falls on its very first frame; every later step then saw one
    energy value too few and fell back to a plain cut every bar.)
    """
    values = np.atleast_2d(np.asarray(values, dtype=float))
    count = values.shape[1]
    if len(frames) == 0 or count == 0:
        return np.zeros((values.shape[0], 0))
    starts = np.clip(np.asarray(frames, dtype=int), 0, count - 1)
    stops = np.maximum(np.concatenate([starts[1:], [count]]), starts + 1)  # a beat covers at least one frame
    total = np.concatenate([np.zeros((values.shape[0], 1)), np.cumsum(values, axis=1)], axis=1)
    return (total[:, stops] - total[:, starts]) / (stops - starts)


def bar_phase(low: np.ndarray, beats_per_bar: int = BEATS_PER_BAR) -> int:
    """Which of the first `beats_per_bar` beats starts a bar.

    `low` is the low-frequency spectrum of every beat (bands x beats). The harmony and the bass
    change mostly at the start of a bar, so the bar starts are the beats at which the spectrum
    differs most from the beat before (Davies and Plumbley 2006). On real songs this kind of
    method is right about half the time, and its usual mistake is beat 3, the second strongest
    beat of the bar.
    """
    if low.shape[1] <= beats_per_bar:
        return 0
    share = low / (low.sum(axis=0, keepdims=True) + 1e-12)
    spread = np.sum(share[:, 1:] * np.log((share[:, 1:] + 1e-9) / (share[:, :-1] + 1e-9)), axis=0)
    change = np.concatenate([[0.0], np.maximum(spread, 0.0)])  # change[b]: beat b against beat b - 1
    return int(np.argmax([change[k::beats_per_bar].mean() for k in range(beats_per_bar)]))


def section_starts(features: np.ndarray, phase: int, beats_per_bar: int = BEATS_PER_BAR) -> list[int]:
    """Beats at which a new section of the song starts (verse, chorus ...), each a bar start.

    `features` describes every beat (rows x beats). Every beat is compared with every other;
    at a section boundary the beats before resemble each other, the beats after resemble each
    other, and the two groups do not. A checkerboard kernel moved along the diagonal of that
    comparison measures exactly this as a "novelty" curve, and its peaks are the boundaries
    (Foote 2000). Such boundaries are reliable to within a few seconds, so each one is moved to
    the nearest bar line.
    """
    from scipy.signal import find_peaks

    count = features.shape[1]
    reach = SECTION_REACH
    if count < 4 * reach:
        return []
    unit = features - features.mean(axis=1, keepdims=True)
    unit = unit / (unit.std(axis=1, keepdims=True) + 1e-9)
    unit = unit / (np.linalg.norm(unit, axis=0, keepdims=True) + 1e-9)
    alike = unit.T @ unit
    taper = np.exp(-0.5 * (np.arange(-reach, reach) + 0.5) ** 2 / (0.5 * reach) ** 2)
    side = np.sign(np.arange(-reach, reach) + 0.5)
    kernel = np.outer(taper, taper) * np.outer(side, side)
    padded = np.pad(alike, reach, mode="edge")
    novelty = np.array([np.sum(kernel * padded[b:b + 2 * reach, b:b + 2 * reach]) for b in range(count)])
    peaks, _ = find_peaks(novelty, distance=MIN_SECTION, prominence=novelty.std())
    starts = set()
    for peak in peaks:
        bar = phase + beats_per_bar * int(round((peak - phase) / beats_per_bar))
        if MIN_SECTION <= bar <= count - MIN_SECTION:
            starts.add(bar)
    return sorted(starts)


def frame_measures(y: np.ndarray) -> dict:
    """What is measured of the sound about 43 times a second (every HOP samples).

    level     loudness in dB (RMS)
    flux      how much the spectrum grows from one moment to the next (onset strength): high where
              notes and drum hits start, so it follows how much is being played
    centroid  the centre of the spectrum, in octaves (log2 of Hz): higher for brighter sound
    mel       the mel spectrogram the others are read from

    These are the candidates for the song's energy; tools/fit_energy.py decides from listeners'
    ratings which of them count and how much.
    """
    import librosa

    mel = librosa.feature.melspectrogram(y=y, sr=SAMPLE_RATE, hop_length=HOP, n_mels=64)
    power = librosa.feature.rms(y=y, hop_length=HOP)[0] ** 2
    centroid = librosa.feature.spectral_centroid(y=y, sr=SAMPLE_RATE, hop_length=HOP)[0]
    return {"mel": mel, "level": 10.0 * np.log10(power + 1e-12),
            "flux": librosa.onset.onset_strength(S=librosa.power_to_db(mel), sr=SAMPLE_RATE, hop_length=HOP),
            "centroid": np.log2(np.maximum(centroid, 20.0))}


def energy_model() -> dict | None:
    """The fitted energy formula (see tools/fit_energy.py), or None if its file is missing."""
    path = Path(__file__).with_name("energy_model.json")
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def beat_energy(measures: dict, frames: np.ndarray, tempo: float) -> np.ndarray:
    """How energetic every beat sounds, on a scale where 0 is calm and 1 energetic among songs in general.

    A beat can fall outside 0 to 1: quieter than the calmest songs, or fuller than the liveliest.

    The formula was fitted to listeners' ratings of 1,802 pieces of music (DEAM), not chosen:

      the song's level     from the brightness of its sound (the centre of its spectrum). Between
                           songs this follows the ratings with r = 0.65; tempo as a beat tracker
                           measures it does not (r = 0.07), so tempo plays no part.
      its ups and downs    from how much louder and brighter a beat is than the song as a whole.
                           Within whole songs this follows the ratings over time with r = 0.64.

    The result is placed between the values the formula gives the calmest and the most energetic
    5% of those pieces. Beats in near silence take the song's quietest counted level, and their
    brightness is not read, since the spectrum of silence means nothing.

    Without the fitted file, the earlier hand-set rule is used: half the tempo on a scale from
    SLOW to FAST, half the loudness of the beat within the song's own range.
    """
    level = per_beat(measures["level"], frames)[0]
    if not len(level):
        return level
    floor = level.max() - FLOOR_DB
    model = energy_model()
    if model is None:
        level = np.maximum(level, floor)
        quiet, loud = np.percentile(level, [5, 95])
        loudness = np.clip(0.5 + (level - 0.5 * (quiet + loud)) / max(loud - quiet, MIN_RANGE_DB), 0.0, 1.0)
        return 0.5 * float(np.clip((tempo - SLOW) / (FAST - SLOW), 0.0, 1.0)) + 0.5 * loudness
    song_level = float(np.median(measures["level"]))
    song_centroid = float(np.median(measures["centroid"]))
    centroid = per_beat(measures["centroid"], frames)[0]
    brighter = np.where(level > floor, centroid - song_centroid, 0.0)
    raw = (model["offset"] + model["per_octave_song"] * (song_centroid - model["centroid"])
           + model["per_db"] * (np.maximum(level, floor) - song_level) + model["per_octave"] * brighter)
    calm, lively = model["scale"]
    return (raw - calm) / (lively - calm)


def mood_from_sound(measures: dict) -> float | None:
    """How happy the song sounds, from 0 (sad) to 1 (happy), read from the brightness of its sound.

    Fitted to listeners' ratings of 1,802 pieces (tools/fit_mood.py). On pieces it was not fitted on it
    follows the ratings with r = 0.42: a loose guide, no more. Reading mood from major or minor, as music
    theory suggests and as this function's predecessor did, followed them with r = 0.07 on the same
    pieces, because the key of a recording is itself hard to read. Returns None without the fitted file.

    Brightness also sets the song's energy (beat_energy), so in practice the app cannot tell a happy
    song from an energetic one, or a sad song from a calm one. The user can set the mood by hand.
    """
    path = Path(__file__).with_name("mood_model.json")
    if not path.exists():
        return None
    model = json.loads(path.read_text(encoding="utf-8"))
    raw = model["offset"] + model["per_octave"] * (float(np.median(measures["centroid"])) - model["centroid"])
    sad, happy = model["scale"]
    return float(np.clip((raw - sad) / (happy - sad), 0.0, 1.0))


def song_structure(y: np.ndarray, frames: np.ndarray, tempo: float, measures: dict | None = None) -> dict:
    """Bars, sections, the energy (arousal) of every beat and the mood of the song."""
    import librosa

    if measures is None:
        measures = frame_measures(y)
    mel = measures["mel"]
    low = per_beat(mel[librosa.mel_frequencies(n_mels=64, fmax=SAMPLE_RATE / 2) <= LOW_BAND], frames)
    phase = bar_phase(low)
    chroma = librosa.feature.chroma_stft(S=np.abs(librosa.stft(y, hop_length=HOP)) ** 2, sr=SAMPLE_RATE)
    timbre = librosa.feature.mfcc(S=librosa.power_to_db(mel), n_mfcc=13)
    sections = section_starts(np.vstack([per_beat(chroma, frames), per_beat(timbre, frames)]), phase)
    return {"bar_phase": phase, "beats_per_bar": BEATS_PER_BAR, "section_beats": sections,
            "mood": mood_from_sound(measures),
            "beat_energy": (energy := beat_energy(measures, frames, tempo)),  # against songs in general
            "beat_arousal": np.clip(energy, 0.0, 1.0),  # until film_energy spreads it within this song
            "energy_from": "listeners' ratings (DEAM)" if energy_model() else "tempo and loudness (hand-set)"}


def detect_key(chroma: np.ndarray) -> tuple[str, float]:
    """Most likely key of a chroma matrix (12 x frames) and how major it sounds.

    Correlates the average chroma with the 24 rotated key profiles. Valence
    is 0.5 when the best major and the best minor key fit equally well, and
    moves towards 1 (major) or 0 (minor) as one fits better. Relative keys
    (C major and A minor share all notes) are hard to tell apart, so treat
    the value as a hint, which `song_mood` lets the user override.
    """
    profile = np.asarray(chroma, dtype=float).mean(axis=1)
    if not np.isfinite(profile).all() or profile.std() == 0:
        return "unknown", 0.5
    fits = {}
    for root in range(12):
        for mode, template in (("major", MAJOR_PROFILE), ("minor", MINOR_PROFILE)):
            fits[(root, mode)] = float(np.corrcoef(profile, np.roll(template, root))[0, 1])
    best = max(fits, key=fits.get)
    major = max(v for (r, m), v in fits.items() if m == "major")
    minor = max(v for (r, m), v in fits.items() if m == "minor")
    valence = 1.0 / (1.0 + np.exp(-12.0 * (major - minor)))
    return f"{NOTES[best[0]]} {best[1]}", float(valence)


def song_mood(beats: dict, override=None) -> float:
    """One number from sad and slow (0) to happy and lively (1).

    By default it mixes how major the song sounds (60%) with its tempo (40%).
    `override` lets the user decide instead: a name from NAMED_MOODS ("sad",
    "happy" ...) or a number between 0 and 1.
    """
    if override not in (None, "", "auto"):
        if isinstance(override, str) and override.lower() in NAMED_MOODS:
            return NAMED_MOODS[override.lower()]
        try:
            value = float(override)
        except (TypeError, ValueError):
            raise ValueError(f"mood must be auto, a number from 0 to 1 or one of "
                             f"{', '.join(NAMED_MOODS)}; got '{override}'") from None
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"mood must be between 0 and 1, got {value}")
        return value
    lively = float(np.clip((beats["tempo"] - SLOW) / (FAST - SLOW), 0.0, 1.0))
    return float(0.6 * beats["valence"] + 0.4 * lively)


BAND = 0.5   # how much of the calm-to-energetic scale the parts of one song are spread over
FLAT = 0.25  # a song whose parts differ by less than this, against songs in general, is spread over less


def film_energy(beats: dict, tone: float, song_start: float = 0.0, max_duration: float | None = None,
                shift: float = 0.0, band: float | None = None) -> np.ndarray:
    """The energy of every beat as the film uses it: the song's own rise and fall, around the film's tone.

    Measured against songs in general, the parts of one song lie close together: a quiet song's verse
    and chorus are both "calm", and would get the same shots. But a film is made from one song, and
    what a viewer can notice is the difference between its parts. So within the stretch of the song the
    film uses, the quietest part counts as 0 and the fullest as 1 (5th and 95th percentile of its
    beats), and that is laid over a band BAND wide, centred on `tone`: the mood of the film, read from
    the song or chosen by the user. A sad, calm film then runs from 0 to 0.5 and a happy, lively one
    from 0.5 to 1, and in both the chorus is cut faster and moves more than the verse.

    Which parts of a song are more energetic is measured (beat_energy). How far apart to place them
    is our choice. A song that hardly changes (less than FLAT against songs in general) is spread over
    proportionally less, so that noise is not blown up into a structure the song does not have.
    """
    raw = np.asarray(beats["beat_energy"] if "beat_energy" in beats else beats["beat_arousal"], dtype=float)
    times = np.asarray(beats["beat_times"], dtype=float) + shift
    end = float(beats["duration"]) if max_duration is None else song_start + max_duration
    inside = (times >= song_start - 1e-6) & (times <= end + 1e-6)
    if len(raw) != len(times) or inside.sum() < 2:
        return np.clip(raw, 0.0, 1.0)
    quiet, full = np.percentile(raw[inside], [5, 95])
    own = np.clip((raw - quiet) / max(full - quiet, 1e-6), 0.0, 1.0)
    width = (BAND if band is None else float(band)) * min(1.0, (full - quiet) / FLAT)
    start = float(np.clip(tone - width / 2, 0.0, 1.0 - width))
    return start + width * own


def song_valence(beats: dict, override=None) -> float:
    """How happy the song sounds, from 0 (sad) to 1 (happy).

    By default it is read from the brightness of the song's sound (`mood_from_sound`), which follows
    listeners' ratings loosely. `override` lets the user decide: a name from NAMED_MOODS or a number
    between 0 and 1. Without the fitted file it falls back to how major the song sounds (`valence`
    from detect_key): major is heard as happy and minor as sad in experiments (Hevner 1935; Gagnon and
    Peretz 2003), but on real recordings our reading of the key did not follow the ratings at all.
    """
    if override in (None, "", "auto"):
        fitted = beats.get("mood")
        return float(beats["valence"] if fitted is None else fitted)
    return song_mood(beats, override)


def choose_beats_per_cut(beats: dict, mood: float, shot_range=(4.5, 2.5)) -> int:
    """How many beats a shot lasts, so that shots are about as long as the mood asks.

    `shot_range` gives the wanted shot length in seconds for the saddest and
    the happiest song; the result is a power of two so that cuts keep
    falling on bar lines.
    """
    times = np.asarray(beats["beat_times"], dtype=float)
    period = float(np.median(np.diff(times))) if len(times) > 1 else 60.0 / max(beats["tempo"], 1)
    target = shot_range[0] + (shot_range[1] - shot_range[0]) * mood
    options = (1, 2, 4, 8, 16)
    return min(options, key=lambda n: abs(np.log(n * period / target)))


def make_slots(
    beats: dict,
    fps: float,
    beats_per_cut: int = 4,
    beat_offset: int = 0,
    song_start: float = 0.0,
    max_duration: float | None = None,
    shift: float = 0.0,
    min_slot: float = 0.3,
) -> list[Slot]:
    """Place a cut on every `beats_per_cut`-th beat and return the slots between cuts.

    Cut times are snapped to the output frame grid as absolute positions, so
    rounding errors never add up: every cut stays within half a frame of its
    beat no matter how long the edit is. `shift` moves all beats by a fixed
    number of seconds (negative = cut earlier).
    """
    if beats_per_cut < 1:
        raise ValueError("beats.beats_per_cut must be at least 1")
    times = np.asarray(beats["beat_times"], dtype=float) + shift
    duration = float(beats["duration"])
    if song_start >= duration:
        raise ValueError(f"beats.song_start ({song_start}s) is past the end of the song")

    end = duration if max_duration is None else min(duration, song_start + max_duration)
    stops_early = end < duration

    cuts = [float(song_start)]
    for beat in times[times >= song_start][beat_offset::beats_per_cut]:
        if beat > end + min_slot:  # small tolerance: max_duration is approximate
            break
        if beat - cuts[-1] >= min_slot:
            cuts.append(float(beat))

    if not stops_early:
        # Run to the end of the song; a very short tail joins the last slot.
        if end - cuts[-1] >= min_slot or len(cuts) == 1:
            cuts.append(end)
        else:
            cuts[-1] = end
    elif len(cuts) == 1:
        cuts.append(end)  # no usable beat: one slot for the whole edit
    # Otherwise the edit simply ends on the last cut beat before `end`.

    # A first or last shot much shorter than the others (the song starts just
    # before a beat, or the edit ends just after one) flashes by; it joins its
    # neighbour instead.
    if len(cuts) >= 4 and cuts[1] - cuts[0] < 0.5 * (cuts[2] - cuts[1]):
        del cuts[1]
    if len(cuts) >= 4 and cuts[-1] - cuts[-2] < 0.5 * (cuts[-2] - cuts[-3]):
        del cuts[-2]

    loudness = np.asarray(beats["loudness"], dtype=float)
    rate = float(beats["loudness_rate"])
    frame_cuts = [int(round((c - song_start) * fps)) for c in cuts]

    slots: list[Slot] = []
    for i in range(len(cuts) - 1):
        n_frames = frame_cuts[i + 1] - frame_cuts[i]
        if n_frames <= 0:
            continue
        # Strength = RMS loudness of the song during the slot. The window is
        # moved slightly ahead of the cuts so that the hit a cut lands on
        # counts for the slot it opens, not for the one it closes.
        a = int(max(0.0, cuts[i] - LEAD) * rate)
        b = max(int((cuts[i + 1] - LEAD) * rate), a + 1)
        energy = float(np.sqrt(np.mean(loudness[a:b] ** 2))) if a < len(loudness) else 0.0
        slots.append(Slot(len(slots), frame_cuts[i] / fps, n_frames, energy))

    top = max((s.strength for s in slots), default=0.0)
    for slot in slots:
        slot.strength = slot.strength / top if top > 0 else 0.0
    return slots



OUTSIDE = 10.0  # how much worse a shot outside the length limits is than one that merely misses the wanted length
MOVED = 1.0     # what it costs to move a section boundary by one bar: as much as a 2.5 s shot 4% outside the limits
UNEVEN = 0.3    # a shot of 5, 7, 9 ... bars counts as this much further from the wanted length: phrases come in
                # twos, threes and fours (BAR_GROUPS), and a cut elsewhere falls in the middle of one


def split_bars(count: int, bar: float, wanted: float, limits=(2.0, 8.0), lead: float = 0.0,
               tail: float = 0.0) -> list[int]:
    """Split `count` bars in a row into shots; returns how many bars each shot gets (see split_cost)."""
    return split_cost(count, bar, wanted, limits, lead, tail)[0]


def split_cost(count: int, bar: float, wanted: float, limits=(2.0, 8.0), lead: float = 0.0,
               tail: float = 0.0) -> tuple[list[int], float]:
    """Split `count` bars in a row into shots; returns the bars of each shot and how far off the split is.

    Every shot should be as near `wanted` seconds as whole bars allow (judged by ratio: twice as long is as
    far off as half as long) and inside `limits`. `lead` and `tail` are seconds of film before the first and
    after the last of these bars that belong to the first and the last shot. All ways of splitting are
    compared (dynamic programming), so a stretch that cannot be split evenly gets the least bad split instead
    of a rule of thumb. How far off a shot is counts by its length: what matters is how far off the film is
    second by second, so one long shot is not preferred to two good ones merely for being a single miss.
    """
    def cost(bars: int, first: bool, final: bool) -> float:
        length = bars * bar + (lead if first else 0.0) + (tail if final else 0.0)
        outside = max(0.0, np.log(limits[0] / length)) + max(0.0, np.log(length / limits[1]))
        return length * (abs(np.log(length / wanted)) + OUTSIDE * outside + (0.0 if bars in BAR_GROUPS else UNEVEN))

    best = [0.0] + [np.inf] * count   # best[p]: the least cost of splitting the first p bars
    taken = [0] * (count + 1)
    for p in range(1, count + 1):
        for bars in range(1, min(p, max(BAR_GROUPS)) + 1):
            total = best[p - bars] + cost(bars, p == bars, p == count)
            if total < best[p] - 1e-12:
                best[p], taken[p] = total, bars
    groups, p = [], count
    while p > 0:
        if taken[p] < 1:  # a cost that is not a number (a broken sound file); cut every bar rather than hang
            return [1] * count, float("inf")
        groups.append(taken[p])
        p -= taken[p]
    return groups[::-1], float(best[count])


SWING = 3.0  # across the whole band a song's parts can fill, the cutting gets this many times as fast (see make_music_slots)


def make_music_slots(beats: dict, fps: float, shot_range=(6.0, 2.5), limits=(2.0, 8.0),
                     song_start: float = 0.0, max_duration: float | None = None,
                     shift: float = 0.0, min_slot: float = 0.3, band: float | None = None,
                     swing: float = SWING) -> list[Slot]:
    """Slots that follow the song: every cut on a bar line, shots shorter where it is energetic.

    Each section of the song gets its own shot length. `shot_range` is the wanted length in
    seconds for the calmest and for the most energetic music; the section's mean arousal picks a
    length between the two, which is then rounded to a whole number of bars from BAR_GROUPS and
    kept within `limits` where the bar length allows. Faster cutting raises viewers' arousal
    (Lang et al. 1999), which is why energetic music gets it; the lengths themselves are our
    choice, centred on the roughly 4 s a shot that recent films average (Cutting et al. 2011).

    A section always starts with a cut, and its bars are split into shots by `split_bars`. The film ends on
    the last bar line before `max_duration`, so it can be up to one bar shorter than asked.
    """
    times = np.asarray(beats["beat_times"], dtype=float) + shift
    arousal = np.nan_to_num(np.asarray(beats.get("beat_arousal", []), dtype=float), nan=0.5, posinf=1.0, neginf=0.0)
    duration = float(beats["duration"])
    if song_start >= duration:
        raise ValueError(f"beats.song_start ({song_start}s) is past the end of the song")
    end = duration if max_duration is None else min(duration, song_start + max_duration)
    per_bar = int(beats.get("beats_per_bar", BEATS_PER_BAR))
    lines = [i for i in range(int(beats.get("bar_phase", 0)), len(times), per_bar)
             if song_start - 1e-6 <= times[i] <= end + 1e-6]
    if len(lines) < 3 or len(arousal) != len(times):
        slots = make_slots(beats, fps, per_bar, 0, song_start, max_duration, shift, min_slot)
        for slot in slots:
            slot.arousal = slot.strength
        return slots

    bar = float(np.median(np.diff(times[lines])))
    bar_arousal = [float(arousal[a:b].mean()) for a, b in zip(lines, lines[1:])]
    last = len(lines) - 1  # bar lines are numbered 0 .. last; bar k runs from line k to line k + 1
    inner = sorted({lines.index(b) for b in beats.get("section_beats", []) if b in lines} - {0, last})
    edges = [0, *inner, last]

    # The film may open a little before the first bar line, and a film that runs to the end of the song goes
    # on a little after the last one. Too short to be shots of their own, these belong to the first and the
    # last shot and count towards their lengths.
    least = max(limits[0], min_slot)
    opening = float(times[lines[0]]) - song_start
    runs_out = end >= duration - 1e-6
    closing = duration - float(times[lines[last]]) if runs_out else 0.0
    lead = opening if opening < least else 0.0
    tail = closing if closing < least else 0.0
    # A section boundary so near the start or the end of the film that the part before or after it could not
    # be a shot is not a place to cut.
    while len(edges) > 2 and lead + (edges[1] - edges[0]) * bar < least:
        del edges[1]
    while len(edges) > 2 and tail + (edges[-1] - edges[-2]) * bar < least:
        del edges[-2]

    # How long a shot should be. The song as a whole sets the typical length: a calm song is cut slowly, an
    # energetic one fast (`shot_range`). Within the film, the song's own rise and fall then moves the length
    # around that: across the whole band its parts are spread over (`band`, see film_energy), the cutting gets
    # `swing` times as fast. Whole sections never lie at the two ends of the band, so in practice the calmest
    # section of a song gets shots about twice as long as its fullest: two bars to a shot where it is one.
    # A song that hardly changes fills little of the band and keeps nearly one length. Tried on 17 songs with
    # the road trip (2026-12-13): with no swing the calmest third of a film's shots were 1.09 times as long
    # as the fullest third, with 3 they are 1.26 times; widening the band instead made songs alike.
    middle = float(np.mean(bar_arousal))
    typical = shot_range[0] + (shot_range[1] - shot_range[0]) * middle
    reach = float(BAND if band is None else band) or BAND

    def planned(edges: list[int]) -> tuple[list[list[int]], float]:
        """The shots of every section for these section boundaries, and how far off they are in all."""
        shots, off = [], 0.0
        for first, stop in zip(edges, edges[1:]):
            level = float(np.mean(bar_arousal[first:stop]))
            wanted = float(np.clip(typical * swing ** (-(level - middle) / reach), *limits))
            groups, cost = split_cost(stop - first, bar, wanted, limits, lead if first == 0 else 0.0,
                                      tail if stop == last else 0.0)
            shots.append(groups)
            off += cost
        return shots, off

    # Where a section starts is known only to within a few seconds (S7), and a section with an odd number of
    # bars often cannot be split into shots of an allowed length. So each boundary may move by one bar,
    # if that is worth more than MOVED: enough to mend a shot that falls outside the limits, too little to
    # chase a slightly better length.
    shots, off = planned(edges)
    for k in range(1, len(edges) - 1):
        for shift in (-1, 1):
            trial = edges[:k] + [edges[k] + shift] + edges[k + 1:]
            if not trial[k - 1] < trial[k] < trial[k + 1]:
                continue
            other, cost = planned(trial)
            if cost + MOVED < off:
                edges, shots, off = trial, other, cost + MOVED
    cut_lines, section_of = [], {}
    for number, (first, groups) in enumerate(zip(edges, shots)):
        starts = [first + int(n) for n in np.cumsum([0, *groups[:-1]])]
        for line in starts:
            section_of[line] = number
        cut_lines += starts
    if len(cut_lines) == 1 and last >= 2 and lead == opening and tail == closing:
        # A short, calm film would be a single long shot. One shot is no film: cut it at its middle bar line.
        cut_lines.append(last // 2 if last // 2 * bar + lead >= least else (last + 1) // 2)
        section_of[cut_lines[-1]] = section_of[cut_lines[0]]

    cuts = [float(times[lines[k]]) for k in cut_lines]
    if lead > 0 or opening <= 1e-9:
        cuts[0] = float(song_start)  # the film opens a little before the first bar line
    else:
        cuts.insert(0, float(song_start))  # the opening is long enough to be a shot
        cut_lines.insert(0, cut_lines[0])
    if runs_out and tail == 0 and closing > 1e-9:
        cuts.append(float(times[lines[last]]))  # so is what follows the last bar line
        cut_lines.append(cut_lines[-1])
    cuts.append(duration if runs_out else float(times[lines[last]]))

    frame_cuts = [int(round((c - song_start) * fps)) for c in cuts]
    slots: list[Slot] = []
    for i in range(len(cuts) - 1):
        frames = frame_cuts[i + 1] - frame_cuts[i]
        if frames <= 0:
            continue
        inside = (times >= cuts[i] - 1e-6) & (times < cuts[i + 1] - 1e-6)
        heard = float(arousal[inside].mean()) if inside.any() else float(arousal.mean())
        slots.append(Slot(len(slots), frame_cuts[i] / fps, frames, heard, heard,
                          section_of.get(cut_lines[i], 0)))
    return slots
