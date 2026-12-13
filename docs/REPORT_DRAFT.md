# beatcut: a trip film cut to a song

*Draft of 2026-12-13 for the CS180 final report (due 12/15). Marked gaps: [TEAM], [FILMS], [AI BLEND].
Every number below comes from `docs/matching_rules.md`, which also lists the sources.*

## 1. What it does

You give the app a folder of videos from a trip, a song, and a length. It returns a film: your videos, in the
order you filmed them, cut to that song. You choose how one shot becomes the next:

| Style | What happens between shots | Time for a 60 s film on a laptop |
|---|---|---|
| Cuts | A hard cut on a bar line of the song | about 10 s |
| Slow dissolves | The two shots are lined up and melt into each other around the bar line | about 1 min |
| AI blends | The same dissolve, with its mixed frames repainted by a diffusion model into one picture | about 1 min per transition [AI BLEND: re-run on final code] |

It runs locally as a web page (FastAPI server, plain HTML/JS page) around an engine that analyses the song and
the clips, chooses the shots, and renders. [TEAM: who built which part; link to the repository.]

## 2. How the song decides the film

We set one rule for ourselves: every link between sound and picture is labelled **research** (a study shows
it), **research, numbers ours** (a study gives the direction; the scale is our choice), or **ours** (no study
found; measured or declared as a design choice). Rules with nothing behind them were dropped.

### 2.1 What is read from the song

| Read from the song | How | Basis |
|---|---|---|
| Beats | Dynamic-programming beat tracker | Ellis 2007 |
| Bar lines (where cuts may fall) | Largest change in the low-frequency spectrum between beats | Davies & Plumbley 2006 |
| Sections (verse, chorus) | Novelty along the song's self-similarity | Foote 2000 |
| Energy of every beat | Fitted to listeners' ratings of 1,802 pieces (DEAM) | Aljanaki et al. 2017; fit is ours |
| Mood of the song | Fitted on the same data | same |

Two things we expected did not survive the fit. **Tempo** follows listeners' energy ratings with r = 0.07
between songs, so it plays no part; the brightness of the sound does (r = 0.65 on held-out songs), and loudness
and brightness over time follow the ratings within a song (r = 0.64). **Major or minor**, as we detect it,
follows listeners' mood ratings with r = 0.07; brightness does with r = 0.42, so mood is read from brightness
and the user can override it.

The mood sets a band on the calm-to-energetic scale; the song's own rise and fall is rescaled to move the
film within that band. So a sad song's chorus is still cut faster than its verse.

### 2.2 What is measured in every clip (ten times a second)

Camera motion separated from motion in the scene (global motion fitted with RANSAC; Fischler & Bolles 1981),
lightness and the yellow-blue axis in CIELAB, colourfulness (Hasler & Süsstrunk 2003), sharpness and exposure
(quality filters only), the horizon, a coarse grid of light and dark, and, with an optional recognition
model, what the picture shows (CLIP; Radford et al. 2021).

### 2.3 What is matched with what

| The song's… | decides the footage's… | Basis |
|---|---|---|
| energy, per section | shot length (energetic → shorter), in whole bars | Lang et al. 1999; lengths ours |
| energy, per shot | camera motion and colourfulness (energetic → more) | Detenber et al. 1998; Valdez & Mehrabian 1994 |
| mood | lightness and yellow-blue (sadder → darker, bluer) | Valdez & Mehrabian 1994; Palmer et al. 2013 |
| energy at each cut | how long a dissolve lasts, and how closely neighbouring shots must match | ours (logic, measured) |
| bar lines | where every cut falls | ours; measured in the finished films, cuts lie a median 10–12 ms from a beat |

Footage measures are compared by rank within the trip, so only the direction of each rule is taken from the
studies. The film keeps filming order and gives every day of the trip its share. Neighbouring shots are also
chosen to be laid out alike and to show the same kind of thing. All of this is one optimisation, solved
exactly by dynamic programming over (shot, clip) pairs, the formulation of Liao et al. 2015 with the order
fixed.

### 2.4 Transitions

**Slow dissolve.** Each shot is enlarged by 12% and drifts so that, at every cut, the light and dark areas of
the two shots line up; clips are chosen so that this works; where two shots still do not line up, the mix is
shortened. None of this rests on published research; each rule has a measurement behind it.

**AI blend.** A dissolve's mixed frames show two pictures at once. Each is repainted by SD-Turbo
(image-to-image, SDEdit; Meng et al. 2022), reading the middle frame and the previously painted frame through
extended attention (Text2Video-Zero, Khachatryan et al. 2023; Rerender A Video, Yang et al. 2023), one frame
in four, the rest carried along optical flow. Repainting strength follows how doubled a frame is. The
building blocks are published; the combination is ours.

## 3. Does it work?

### 3.1 On our trip (182 clips over five days, two songs, 60 s)

| | Country Roads, cuts | Country Roads, dissolves | Sad song, cuts | Sad song, dissolves |
|---|---|---|---|---|
| Song energy over the film / mood | 0.54–0.93 / 0.74 | same | 0.13–0.43 / 0.13 | same |
| Shots | 17 of 2.9–4.4 s | 16 of 2.9–4.4 s | 11 of 3.8–5.8 s | 13 of 3.8–5.7 s |
| Shots from each day | 3, 4, 3, 4, 3 | 3, 3, 4, 3, 3 | 2, 2, 3, 2, 2 | 3, 2, 3, 2, 3 |
| Mean camera motion of chosen footage | 0.083 | 0.074 | 0.040 | 0.030 |
| Cuts whose layouts line up well / poorly | 12 / 1 of 16 | 12 / 1 of 15 | 7 / 1 of 10 | 10 / 0 of 12 |
| Dissolve length; energy against it | | 0.6–1.2 s; −0.75 | | 1.4–1.7 s; −0.87 |

The energetic song gets more and shorter shots and about twice the camera motion of the calm one.

[FILMS: links to the four films, and to one AI-blend film.]

### 3.2 On songs it had never seen

- **126 other songs** (DEAM, tempos 60–172): analysis and shot planning never crashed; every cut is on a bar
  line. This run found a bug our two songs had hidden: 6 songs silently ignored their own energy.
- **39 of them edited against the whole trip, both styles (78 edits):** all full length, all five days.

| Across the 39 songs | Cuts | Dissolves |
|---|---|---|
| Song mood against lightness of the chosen footage | +0.82 | +0.75 |
| Song energy against camera motion of the chosen footage | +0.89 | +0.83 |
| Within a song, energetic parts get more camera motion | 36 of 39 | 33 of 39 |
| Within a song, energetic parts get shorter shots | 28 of 39 | 16 of 39 |
| Within a song, energetic parts get shorter dissolves | | 33 of 39 |

### 3.3 On other sets of videos

We have one trip. We tested what we could make from it: each day as its own folder, folders of 2 to 5 clips,
clips re-encoded into other shapes (upright, 24 and 60 fps, 4:3, 4K), and the 182 clips split in half three
ways with each half given its own film (24 films: all full length, no video shared between a pair). With half
the clips, neighbouring shots match less well (layout agreement 0.45 against 0.60 for Country Roads with cuts).

### 3.4 AI blend against slow dissolve

On one film (9 transitions, measured 12/11): every transition was steadier frame to frame than the dissolve
(9 of 9) and no frame showed two pictures at once. The price: the middle of most transitions shows scenery
that is in neither shot, the picture is softer, and it needs about 6 GB of free memory. [AI BLEND: repeat on
the final code.]

## 4. What does not work, and what we do not know

- **Nobody outside the team has watched the films.** Every number above is the app measuring its own choices.
  They show it follows its rules, not that viewers feel the match.
- **Within one song the rules are weak.** With 10 to 17 shots the correlations are noisy.
- **With dissolves, shot length does not follow the song's energy** (16 of 39 songs). Hand-held clips are
  short, so shots can only be 2.7 to 5.4 s, which leaves one or two whole-bar lengths.
- **Tempo may be read at double speed** (Country Roads as 161 instead of about 82). The sound alone does not
  settle it. Cuts still fall on beats; some then fall on beat 3 instead of beat 1.
- **The mood reading is loose** (r = 0.42) and cannot tell a happy song from an energetic one.
- **One trip.** All footage results are from one camera, one season, one kind of country.
- **The recognition model is right when it is sure and mostly wrong when it is not** (all 7 clips filmed from
  the car found at 90% or more; 8 of 11 less certain calls wrong). So the app only offers to leave clips out.
- **The weights between the rules are ours.** They need an ablation and a viewer test.

## 5. What we tried and dropped

Tempo as energy; major/minor as mood; cutting slightly before the beat; widest views at the climax; openness
and visual complexity of a view; forcing a contrasting picture at each new section (a third of cuts then
joined unrelated pictures); two hand-made detectors for clips filmed from a car; a cloud video model for
transitions (replaced by the laptop version). [TEAM: the earlier city-walk direction, if it belongs here.]

## 6. Sources

See the source list in `docs/matching_rules.md` (checked against publisher records on 2026-12-10 and 12-13).
