# How the song decides the film: rules and their evidence

Status of this document: checked against the literature on 2026-12-10 and implemented the same day in
`beatcut/` (song: `beats.py`; clips: `analysis.py`, `motion.py`, `quality.py`; matching: `selection.py`).
The section "What is implemented" at the end says what is built, what is not, and what the first films show.
Every rule carries one of three labels.

- **Research**: a study shows this.
- **Research, numbers ours**: studies support the direction; the scale, weight or threshold is our choice.
- **Ours**: no study found. It must be tested, declared as a design choice, or dropped.

The bridge between music and pictures is emotion, described by two separate numbers (Russell 1980):
**valence** (sad to happy) and **arousal** (calm to energetic). People pair music with colours through the
emotion both carry (Palmer et al. 2013; Whiteford et al. 2018), and film music works through meaning and
through timing (Cohen 2013). So each rule either matches meaning (valence, arousal) or matches timing (beats, bars).

## Table 1. The song

| # | Element | What it tells us | How it is measured | Research or logic | Label |
|---|---|---|---|---|---|
| S1 | Beats | When each beat falls; the grid cuts may land on | Spectral-flux onset strength, then a dynamic-programming beat tracker (librosa) | Ellis 2007 | Research. Known to settle on half or double the tempo at times |
| S2 | Tempo | How fast the song is | Beats per minute from the same tracker | Tempo changes arousal in experiments that vary it: Husain et al. 2002; Schubert 2004. But tempo as a beat tracker reads it from a recording does not follow listeners' energy ratings: r = 0.07 over 1,802 pieces (our fit on DEAM) | **Not used for energy.** It sets nothing but the beat grid |
| S3 | Loudness over time | Where the song rises and falls | RMS level in dB of every beat, against the song's median level | Loudness is the strongest predictor of arousal over time: Schubert 2004; Coutinho & Cangelosi 2011. Confirmed on DEAM: within whole songs, r = 0.56 | Research, weight fitted: 0.020 per dB (on DEAM's −1 to 1 scale) |
| S3b | Brightness of the sound | How energetic the song is as a whole, and part of its rise and fall | Centre of the spectrum (spectral centroid), in octaves: median over the song, and every beat against that median | Sharpness is among the predictors in Coutinho & Cangelosi 2011. On DEAM the song's brightness follows its energy rating with r = 0.66; adding brightness over time lifts the fit within whole songs from 0.56 to 0.64. (Schubert 2004 found no consistent effect within single pieces; the strong effect is between songs.) | Research, weights fitted: 0.29 per octave for the song, 0.17 per octave over time |
| S4 | Mood (valence) | How happy or sad the song sounds: one number for the song | The brightness of its sound, on a line fitted to listeners' ratings (`tools/fit_mood.py`) | Fitted on DEAM's 1,802 pieces: r = 0.42 on pieces not used for the fit. The textbook cue, major or minor (Hevner 1935; Gagnon & Peretz 2003; read with the Krumhansl & Kessler 1982 profiles), followed the same ratings with r = 0.07, because the key of a recording is itself hard to read (Korzeniowski & Widmer 2017) | **Fitted, weak.** Brightness also sets energy (S3b), so the app cannot tell happy from energetic. The user's override stays |
| S5 | Arousal (energy) curve | One value per beat, 0 calm to 1 energetic | Song level from brightness (S3b), plus rise and fall from loudness (S3) and brightness over time; placed between the values the formula gives the calmest and the most energetic 5% of DEAM | Fitted to listeners' ratings in DEAM (Aljanaki et al. 2017: 1,802 pieces rated twice a second) by `tools/fit_energy.py`. On pieces it was not fitted on: r = 0.65 between songs, r = 0.64 over time within whole songs | **Fitted, not chosen.** The hand-set formula it replaces (half tempo, half loudness) scored 0.09 between songs |
| S5b | Energy as the film uses it | Where each part of the song sits between calm and energetic, for this film | Within the stretch of the song the film uses, the quietest part counts as 0 and the fullest as 1; that is laid over a band half the scale wide, centred on the film's mood (S4, or the user's choice). A sad film runs from 0 to 0.5, a happy one from 0.5 to 1 (`beats.film_energy`) | Which parts are more energetic is measured (S5). Spreading them is ours: against songs in general the parts of one song lie close together (the sad song's ran from 0.03 to 0.25) and all got the same shots, but a film is one song, and the difference between its parts is what a viewer can notice. A song that hardly changes is spread over less | **Ours** (the order of the parts is measured; the distance between them is chosen) |
| S6 | Bar lines (new) | Which beats start a bar; the preferred cut points | Largest change in the low-frequency spectrum between beats | Method: Davies & Plumbley 2006. Bar starts are heard as strongest: Palmer & Krumhansl 1990 | Research. Simple methods are right about half the time (F = .46 to .53 in Böck et al. 2016); the usual mistake is choosing beat 3 |
| S7 | Sections (new) | Where verse, chorus and bridge change | Self-similarity of the sound over time, and a novelty curve along it | Foote 2000 | Research. Boundaries are reliable only to within about 3 s (F about .5 to .7: McFee & Ellis 2014; Nieto et al. 2020) |
| S8 | Mood = 0.6 × major + 0.4 × tempo (now) | One number for the whole song | Weighted blend | None. Studies disagree on which cue is stronger (Gagnon & Peretz 2003: tempo; Eerola et al. 2013: mode), and Husain et al. 2002 show they act on different things | **Ours. Replace** with valence (S4) and arousal (S5) kept apart |
| S9 | Spectral brightness (dropped at first) | | | Dropped on Schubert 2004, then restored as S3b when the fit on DEAM showed it to be the strongest single measure | See S3b |
| S10 | Note-onset density (proposed earlier) | | | No source verified | **Dropped** |

## Table 2. The video (measured ten times a second in every clip)

| # | Element | What it tells us | How it is measured | Research or logic | Label |
|---|---|---|---|---|---|
| V1 | Motion amount and direction | How much the picture moves, and which way | Dense optical flow; mean speed, mean left-right, mean up-down | Flow: Farnebäck 2003. Moving pictures raise viewers' arousal: Detenber et al. 1998 | Research. The mean over the frame is our summary; it mixes camera and scene |
| V2 | Camera motion and scene motion (new) | Pan speed, apart from things moving in the view | Fit one global motion to the flow with RANSAC; what is left over is the scene | Fischler & Bolles 1981; Wang & Schmid 2013; Odobez & Bouthemy 1995 | Research |
| V3 | Lightness | How light or dark the picture is | Now: mean grey level. Proposed: mean CIELAB L* | Lighter colours are felt as more pleasant: Valdez & Mehrabian 1994 (pleasure = .69 × brightness + .22 × saturation) | Research, shown on plain colour patches and extended by us to footage |
| V4 | Colourfulness | How vivid the picture is | Hasler-Süsstrunk measure | Measure matches viewers' ratings (r = .95, 84 images): Hasler & Süsstrunk 2003. Saturation carries arousal: Valdez & Mehrabian 1994 (arousal = −.31 × brightness + .60 × saturation) | Research |
| V5 | Warmth = mean(red − blue) (now) | Warm or cool | Mean of red minus blue | None | **Ours. Replace** with the yellow-blue axis (mean CIELAB b*), which is the dimension Palmer et al. 2013 report. Ou et al. 2004 give a "colour heat" formula as an alternative |
| V6 | Sharpness | Blurred or not | Variance of the Laplacian | A focus measure (Pertuz et al. 2013), validated for focusing one scene, not for comparing scenes | Research in part. Used as a quality filter only, never matched to the music |
| V7 | Exposure | Too dark, too bright, clipped | Share of clipped pixels and distance from mid-grey | None | Ours. Quality filter only: a stretch scoring under 0.5 is never used (the trip's darkest clip scores 0.75) |
| V8 | Horizon height and tilt | Where the skyline sits and whether it is level | Our skyline detector | None | Ours. Used for match cuts and trimming only |
| V9 | Layout sketch (32 numbers) | Rough composition | Coarse grid of light and dark | Inspired by Oliva & Torralba 2001 and Torralba et al. 2008; not validated as a measure of composition | Ours. Used for match cuts and spotting the same view twice |
| V9c | What the picture shows (new, 12/13) | Whether two shots show the same kind of thing, whatever their light or layout; and, where it is clear, what kind | One frame a second through CLIP ViT-B/32, giving 512 numbers a frame. The trip's average is taken away before two frames are compared, because footage of one trip is all much alike to the model. A clip is given a kind (from the car, scenery, people and so on) by comparing it with a few written descriptions of each kind | The model and the comparison with written descriptions: Radford et al. 2021 (trained on 400 million captioned pictures; names the right one of 1,000 ImageNet classes for 63% of pictures without any training on them). Taking the average away and our list of kinds are ours. Checked on the road trip, see "What the model recognises" | Research (the model), numbers ours |
| V10 | Usable part of a clip | Leaves out the camera being raised, lowered or wobbling | Vertical motion and jerk near the ends of the clip | The idea of scoring unsuitable camera motion: Girgensohn et al. 2000; Foote et al. 2002; Mei et al. 2007 | Research, numbers ours |
| V11 | Recording time | The order of the trip | File metadata or file name | Not research: it is what the product promises | Product rule |
| V12 | Openness (proposed earlier) | | Share of sky | The dimension exists (Oliva & Torralba 2001) but has no validated measure, and nothing links it to music | **Dropped** |
| V13 | Visual complexity (proposed earlier) | | Edge density | The measure is validated (Rosenholtz et al. 2007), but "busy views can stay longer" is only an inference from Hochberg & Brooks 1978 | **Dropped for now** |

## Table 3. What is matched with what

| # | From the song | In the footage | Rule | Research or logic | Label |
|---|---|---|---|---|---|
| M1 | Valence (S4) | Lightness (V3), yellow-blue (V5) | A happier song gets lighter, yellower footage; a sadder one darker, bluer | People pair faster, major music with lighter, more saturated, yellower colours, and the link runs through emotion (r = .89 to .99): Palmer et al. 2013. Holds over 34 genres: Whiteford et al. 2018. Valdez & Mehrabian 1994 | Research, numbers ours. Shown with colour patches; extended to footage. How much lighter is our choice |
| M2 | Arousal (S5) | Colourfulness (V4) | A more energetic song gets more vivid footage | Saturation follows arousal: Whiteford et al. 2018; Valdez & Mehrabian 1994 | Research, numbers ours. Arousal is not matched to lightness: studies conflict (darker in Whiteford and in Valdez & Mehrabian, brighter in Wilms & Oberfeld 2018) |
| M3 | Arousal per bar (S3) | Camera motion (V2) | An energetic passage gets moving shots, a quiet one still shots | Motion raises viewers' arousal: Detenber et al. 1998. Matching music tempo and picture speed raises judged fit: Iwamiya et al. 2000. An earlier system does this: Liao et al. 2015 | Research, numbers ours. "Louder means faster" is not itself shown; the argument runs through arousal |
| M4 | Arousal per section (S5, S7) | Shot length | Energetic sections get shorter shots, within 2 to 8 s | Faster cutting raises arousal: Lang et al. 1999, 2000. In music videos shot length is often one beat or one bar: Prétet et al. 2021 (practice). Films since 2000 average about 4 s a shot: Cutting et al. 2011; Cutting 2016 | Research, numbers ours. No experiment relates music energy to preferred shot length; the limits are ours |
| M4b | Bars of a section (S6, S7) | Where its shots change | All ways of splitting the bars into shots are compared, and the one nearest the wanted length second by second is taken, with shots outside the length limits and shots of 5, 7, 9 … bars counted as worse. The seconds before the first and after the last bar line count towards the first and last shot | Engineering, exact (dynamic programming, checked against trying every split). It replaced a chain of special cases that let the last shot of a whole-song film run 30% over the limit in 18 of 126 songs | Ours (logic, measured) |
| M5 | Beats (S1) | Cuts | Every cut falls on a beat | Aligned accents are rated most effective: Lipscomb 2005 (simple stimuli). Cuts on accented beats are liked more: Lin et al. 2022. Framework: Cohen 2013. Against: in a 3-minute travel film the effect was small: Machulla et al. 2024 | Research, with a caution: the effect may be small for our kind of film, so our survey should test it |
| M6 | Bar lines (S6) | Cuts | Cuts prefer bar starts | Bar starts are the strongest beats: Palmer & Krumhansl 1990. With M5 | Research for the direction |
| M7 | (between shots) | End motion and layout of one shot, start of the next (V1, V8, V9) | Motion carries across the cut and the layout matches | A third of cuts go unnoticed when they coincide with motion: Smith & Henderson 2008; Smith 2012. Method for finding such pairs: Chen et al. 2023 | Research in part: shown for cuts within one scene, not between places |
| M8 | Sections (S7) | Change of place | The film moves to the next place where the song changes section | None. Seen in pop videos (Prétet et al. 2021); event-boundary work is only loosely related (Magliano & Zacks 2011) | **Ours, untested.** Optional until tested |
| M9 | Position in the song | Day of the trip (V11) | Every day of filming gets the same share of the film, in order; a clip from another day costs 0.75 per day it is away | Not research: it is what the product promises. Splitting the trip at long pauses instead left this five-day trip in two parts and a whole day out of the film | Product rule; the weight is ours |
| M10 | How the terms are weighed (quality 1.0, motion 0.7, look 0.7, and so on) | | | None | **Ours.** Needs an ablation and a viewer test |
| M10b | (between shots) | Layout of one shot's end and the next shot's start (V9b: lightness on a coarse grid) | For plain cuts too, the next shot should be laid out like the one before: skyline at the same height, light and dark in the same places (weight 1.0) | A cut between pictures built alike is the graphic match of editing practice; no study found for this footage. Measured on the road trip: cuts joining shots whose layouts have nothing in common fell from 18 of 24 to 2 of 24 | Ours (measured) |
| M10b2 | Energy within the film (S5b) | How closely neighbouring shots must match (M10b) | The match counts in full where the film's song is calmest and half as much where it is fullest, and at the first shot of a new section | In calm parts one picture should lead into the next; in full parts, and where a new part of the song begins, a clearer change of picture suits the song. Measured: energy against how well neighbours line up is −0.54, −0.42 and −0.34 in three of the four films (+0.23 in the fourth), with the overall match unchanged. Rewarding outright contrast at section changes was tried and dropped: a third of all cuts then joined unrelated pictures | Ours (logic, measured) |
| M10b3 | (between shots; follows the energy as M10b2 does) | What one shot shows at its end and the next at its start (V9c) | The next shot should show the same kind of thing as the one before (weight 1.0): a view after a view, the road after the road. In full parts of the song and at a new section it counts half | The same continuity argument as M10b, for content instead of layout; no study found for this footage. Measured on the road trip: how alike neighbouring shots are in what they show rose from 0.07 to 0.25 (four films) to 0.24 to 0.46, and cuts to something unrelated fell from 11 to 5 of 49. The cost: with plain cuts, layouts line up a little less often (cuts with nothing in common 2 to 7 of 26). At weight 2 they are 0.34 to 0.50 alike, but the shots fit the music less (mean fit 1.59, against 1.63 at weight 1 and 1.65 without); 1 is our choice between the two | Ours (logic, measured) |
| M10c | Shot length | How much usable footage the clips have | No shot is longer than a quarter of the clips can hold (with dissolves, counting the footage either side) | Ours. Half of this trip's clips have 5 s of usable footage or less; when shots needed 11 s, only 25 of 182 clips could be chosen, the long driving clips among them, and days dropped out | Ours (logic, measured) |
| M10d | Number of shots the film needs | Number of clips, and how long they are | With fewer clips than 1.5 times the shots, the clips with the most usable footage are cut into parts that each give a shot, in filming order, never the same footage twice; a second shot from a clip costs as much as the whole range of fit to the music, so it is a last resort. If the clips still run out, the song is planned again with shots up to 15% shorter, as often as that makes the film longer. A film that still ends early says so on the page | Not research: without it a folder of ten long videos gave a film of ten shots, and one day of the trip (21 clips) with dissolves stopped after 30 s of a 58 s song. Measured: that film now runs 50 s; a folder of 5 clips gives 18 s instead of 15 | Product rule (measured) |
| M11 | Choosing the whole sequence | | One clip per shot, in order, best total fit minus cut costs, solved exactly by dynamic programming | Same formulation as Liao et al. 2015, who need random search because their order is free | Research (prior system) |
| M12 | Cut a little before the beat (proposed earlier) | | | The only thresholds are for lip-sync (ITU-R BT.1359-1). Our cuts are within 17 ms of the beat, below the 45 ms at which a mismatch is noticed | **Dropped** |
| M13 | Widest views at the song's climax (proposed earlier) | | | None | **Dropped** |

## Table 4. Transitions between shots

Two styles are built: a cut on the bar line, and a slow dissolve centred on it (`beatcut/transitions.py`).
Nothing in this table rests on published research. Each rule is our own, with the reasoning or the
measurement behind it, and none has been tested with viewers.

| # | Rule | Why | Label |
|---|---|---|---|
| T1 | A dissolve is centred on the cut, and the film keeps its length: frames are replaced, not added | The cut stays on its bar line, so the music rules above still hold | Ours (logic) |
| T2 | A dissolve lasts at most half the shorter of the two shots it joins (and 4 s), and less the more energetic the song is where the next shot comes in: 60% less at full energy. Under a fifth of a second it becomes a plain cut | Every shot is still seen on its own for at least half its length. The film melts slowly from shot to shot where the song is calm and changes quickly where it is full: faster change goes with higher arousal (Lang et al. 1999). Measured: Country Roads dissolves run 0.5 to 1.3 s, the sad song's 1.1 to 2.5 s; energy against dissolve length −0.61 and −0.48 | Ours (the direction follows the pacing research; the numbers are ours). At 80% a lively song's dissolves shrank to 0.3 s |
| T3 | With dissolves, shots are 1.5 times as long, up to the limit in M10c | A shot that gives up a quarter of its length at each end needs to be longer to be seen. Check-in feedback on an earlier version was that transitions were too fast | Ours |
| T4 | Clips are chosen so that neighbouring shots will dissolve well. The measure is the dissolve's own: the two pictures' lightness grids are laid over each other, shifted as far as T5 allows, and compared (`matchcuts.dissolve_cost`, weight 2.0) | In a dissolve the two pictures lie on top of each other for seconds, so what matters is whether their skylines and big shapes can be made to meet. Measured on the road trip (15 cuts over both songs): cuts that line up well (agreement 0.5 or more) went from 7 to 11, cuts that line up poorly (under 0.3) from 2 to 0, against the rougher layout sketch used before | Ours (measured) |
| T5 | Each shot is enlarged by 12% and its picture drifts so that, at every cut, the light and dark areas of the two shots line up | Skylines and canyon walls then meet in the middle of the dissolve. With T4, the agreement of the two layouts at cuts is 0.52 on average for the sad song and 0.62 for Country Roads | Ours (measured). Costs 12% of the picture |
| T6 | Through a dissolve both shots move to the midpoint of their brightness, colour and contrast | Less of a brightness jump while both pictures are visible | Ours |
| T7 | A shot is chosen only where its clip has footage before and after it for the dissolve; the half of that footage nearer the shot has to be usable, the outer half only has to exist | Otherwise the dissolve would hold a still frame or show the camera being raised. The outer half is on screen only while the shot is almost faded out | Ours (logic) |
| T8 | Where two shots do not line up well, the mix is shorter: full length at agreement 0.5 or more, down to a third at 0.2 or less | Two pictures that do not line up are both plainly visible for as long as they are mixed. The change still happens around the same bar line | Ours (logic); the thresholds are our numbers |

What the dissolve films show: where two shots line up (most cuts, after T4) the dissolve reads as one view
changing into another, with skylines meeting. Where they do not, both pictures are still visible on top of
each other for a moment; T8 keeps that moment short. Removing it altogether is what the third style, the
generated blend, is for.

Tried and not kept: spotting driving (windshield) clips from the picture's motion. Dissolves favour long
clips and the long driving clips get picked. Two ways of spotting them were tested against the six such clips
known in the trip, and neither separated them: a bottom band of the picture that never changes (the dashboard
is not still enough when the camera is hand-held), and steady forward motion (walking shots on trails show
more of it than a highway past distant scenery). A recognition model does separate them (V9c and "What the
model recognises"); the app uses it to offer leaving them out, and never leaves a clip out by itself.

## Table 5. The AI blend

The third style is the slow dissolve of Table 4 with the mixed frames of every dissolve repainted by an image
diffusion model, so that two superimposed pictures become one (`beatcut/blend.py`). The building blocks are
published; putting them together for this purpose is ours, and nobody has tested the result with viewers.

| # | What is done | Where it comes from | Label |
|---|---|---|---|
| B1 | A mixed frame is repainted by adding noise to it part of the way and letting the model remove it | Image-to-image editing: SDEdit (Meng et al. 2022) | Research (method) |
| B2 | The model is SD-Turbo: two denoising steps, no guidance, small enough for a laptop | Latent diffusion (Rombach et al. 2022), distilled by adversarial diffusion distillation (Sauer et al. 2024); SD-Turbo is a distilled Stable Diffusion 2.1 | Research (method) |
| B3 | While a frame is painted, its attention also reads the features of two reference pictures: the middle frame of the dissolve, and the frame painted just before | Cross-frame attention: Text2Video-Zero reads the first frame (Khachatryan et al. 2023); Tune-A-Video reads the first and the previous frame (Wu et al. 2023); Rerender A Video reads an anchor and the previous key frame (Yang et al. 2023) | Research (method); which frames we read is our choice |
| B4 | The frame painted before is carried along the optical flow to where the new frame is | Rerender A Video warps earlier results along the flow (Yang et al. 2023). Flow by dense inverse search (Kroeger et al. 2016) | Research (method) |
| B5 | One frame in four is painted; the frames between are carried along the flow from the painted frames on either side | Rerender A Video paints key frames and fills the rest by propagation (it uses patch-based blending; we use flow) | Research (idea); our simpler filling |
| B6 | A frame is repainted in proportion to how doubled it is: strength 0.4 where the two shots are mixed half and half, falling to nothing at the ends | Ours. With one strength throughout, the footage near the ends of a dissolve had already turned into invented scenery | Ours (from looking at the result) |
| B7 | The painting is done at 640 x 360 and enlarged; each painted frame takes the colour and contrast of the frame it came from | Ours. Larger painting did not look better and needed 10.7 GB of memory instead of 6 | Ours (measured) |

Closest prior work, not used: diffusion morphing between two images (DiffMorpher, Zhang et al. 2024; IMPUS,
Yang et al. 2024) and video models that generate a transition between two given pictures (SEINE, Chen et al.
2024). They need training per pair or a large video model. We tried one such video model on a cloud GPU
earlier in the project; this style is the version that runs on a laptop.

What the blended film shows (Country Roads, 10 shots, 9 transitions, same shots as the dissolve film):

| | Slow dissolve | AI blend |
|---|---|---|
| Change between frames not explained by motion, inside transitions (footage outside them: 2.1) | median 2.7, worst 3.6 | median 2.4, worst 3.2 |
| Transitions steadier than in the other film | 0 of 9 | 9 of 9 |
| Two pictures visible on top of each other mid-transition | at the cuts that do not line up | none |
| Invented content mid-transition | none | at most cuts: a meadow path, a mountain range, an arch that are in neither shot |
| Time to render on a 16 GB laptop | about 75 s | about 1 minute a transition with memory free; 22 minutes for this film with other apps open |

What that says plainly. The blend does what it is for: every frame is one picture, and every transition is
steadier than the dissolve. The price is that the middle of a transition shows something the trip did not
contain, and that it is softer than footage. And it needs about 6 GB of memory: on a laptop whose memory is
taken by other apps it becomes unusably slow (one transition was measured at 28 minutes), so the app declines
to start a blend with less than 7 GB free.

## What has no research behind it

Removed: spectral brightness (S9), onset density (S10), openness (V12), visual complexity (V13), cutting
before the beat (M12), widest views at the climax (M13).

Replaced: the single mood number (S8) by separate valence and arousal; red minus blue (V5) by the yellow-blue
axis; mean grey (V3) by L*.

Still ours, and how each can be settled:

| Rule | How to settle it |
|---|---|
| BPM to arousal scale, and how tempo and loudness combine (S2, S5) | Settled: fitted on DEAM. Tempo dropped out |
| How light, vivid or moving the footage should be for a given valence or arousal (M1 to M3) | Rank within the trip and within the song, so only the direction is used; say so |
| Shot length limits of 2 to 8 s (M4) | Declare as a design choice, anchored on film statistics |
| Weights between the terms (M10) | Ablation: switch each term off and measure; then a viewer test |
| Place changes at section boundaries (M8) | Viewer test of with and without, or drop |
| Exposure filter, horizon detector, layout sketch, trimming thresholds (V7 to V10) | Declare as engineering; they filter footage and do not claim to follow the music |
| The list of kinds and their wordings, the 0.9 needed to call a clip a kind, the 0.5 for "looks alike" (V9c) | Checked by eye on one trip only. Label a sample of clips from a second trip by hand and count |
| Matching what neighbouring shots show (M10b3) | Viewer test of with and without |

## What is implemented

Built: beats, loudness and brightness per beat, major or minor, the fitted energy curve, bar lines, sections
(S1 to S7); camera motion apart from scene motion, lightness as L*, the yellow-blue axis (V2, V3, V5); the
matches M1 to M7 and M9 to M11. The single mood number is gone: the user's mood setting sets valence only.

### The energy formula was fitted, and tempo dropped out

`tools/fit_energy.py` measures each of DEAM's 1,802 pieces exactly as the app measures a song and compares
formulas against listeners' ratings, always on pieces the formula was not fitted on (five folds, split by song).

| Formula | Between songs | Over time within whole songs |
|---|---|---|
| Hand-set before: half tempo, half loudness within the song | 0.09 | 0.57 |
| Tempo alone | 0.07 | |
| Loudness of the file alone | 0.34 | |
| Brightness of the song alone | 0.66 | |
| Loudness against the song's level, over time | | 0.56 |
| Tempo + loudness + spectral flux + brightness, whole song and over time (7 measures) | 0.68 | 0.63 |
| **In the app: brightness of the song; loudness and brightness over time (3 measures)** | **0.65** | **0.64** |

The brightness result holds in each part of the dataset (0.61, 0.74 and 0.57 for its 2013 clips, 2014 clips
and 2015 whole songs). The rise-and-fall weights are fitted on the 58 whole songs only, because little
changes inside a 45-second clip. Averaging the sound over 1, 3 or 6 seconds before each rating gave 0.57,
0.64 and 0.68 within whole songs; 3 seconds is used.

Limits of this fit: DEAM is royalty-free Western pop, rock and electronic music; its listeners agree only
moderately with each other; and a correlation of 0.65 leaves more than half of the differences between
songs unexplained. It is a measured formula, not a precise one.

### Choices that are still ours

- A shot lasts 1, 2, 3, 4, 6, 8, 12 or 16 bars. With only 1, 2, 4 and 8, calm and energetic sections often
  rounded to the same length.
- Wanted shot length runs from 6 s in the calmest music to 2.5 s in the most energetic, kept within 2 to 8 s.
- Footage measures are turned into ranks within the trip before they are compared with the music. On a
  plain scale most footage is nearly still, and music at 70% and at 95% energy asked for the same few clips.
- Weights: quality 1.0, camera motion 0.7, lightness and yellow-blue 0.47, vividness 0.23, layout of neighbouring shots 1.0
  for cuts and 2.0 for dissolves, day of the trip 0.75.
- The parts of one song are spread over half the calm-to-energetic scale, centred on the film's mood.
- Footage with an exposure score under 0.5 is never used.
- No shot is longer than a quarter of the clips can hold.

Not built: place changes at section boundaries (M8); any test with viewers. Bars are assumed to have four beats.

### Mood was checked the same way, and major or minor dropped out

`tools/fit_mood.py` compares what can be read from the sound with how positive listeners rated each of DEAM's
1,802 pieces, on pieces the formula was not fitted on.

| Mood read from | Agreement with listeners |
|---|---|
| How major the piece sounds (what the app did before) | 0.07 |
| Tempo | −0.03 |
| Spectral flux | 0.09 |
| Brightness of the sound | 0.42 |
| All four | 0.44 |

Pieces our key detection read as major were rated +0.11 on average and those read as minor +0.08: no
difference. So mood is now read from brightness. For the two test songs it gives 0.74 for Country Roads and
0.13 for the "sad song"; major or minor had called both happy. It remains a loose guide.

### The mood sets the range, the song moves within it

Since 12 December the mood (read from the song or chosen by the user) fixes a range on the calm-to-energetic
scale, and the song's own rise and fall, rescaled from 0 to 1 within the film, moves inside it (S5b). The sad
song, whose parts all sat between 0.03 and 0.25 before, now runs from 0.13 to 0.46: its quiet first half gets
shots of 5.7 s and its fuller second half shots of 3.8 s, where before every shot was 5.7 s (energy against
shot length: −0.63, from +0.27). The table below was measured before this change.

### What the films show

182 clips of the road trip, 60 s of each song, as the app makes them with no clip left out by hand.

| | Country Roads, cuts | Country Roads, dissolves | Sad song, cuts | Sad song, dissolves |
|---|---|---|---|---|
| Energy of the song over the film | 0.35 to 0.86 | same | 0.03 to 0.25 | same |
| Mood read from the song | 0.74 | same | 0.13 | same |
| Shots | 16, of 2.9 to 4.7 s | 11, of 4.3 to 7.3 s | 10, of 4.3 to 7.6 s | 10, of 4.3 to 7.6 s |
| Shots from each of the five days | 3, 3, 4, 3, 3 | 2, 2, 3, 2, 2 | 2, 2, 2, 2, 2 | 2, 3, 1, 2, 2 |
| Layouts of neighbouring shots agree (0 to 1) | 0.59 | 0.57 | 0.55 | 0.55 |
| Cuts that line up well (0.5 or more) / poorly (under 0.3) | 10 / 0 of 15 | 8 / 0 of 10 | 6 / 1 of 9 | 6 / 0 of 9 |
| Motion break at cuts (0 carries on, 2 reverses) | 0.45 | 0.55 | 0.27 | 0.32 |
| Energy against shot length (should be negative) | −0.47 | +0.07 | +0.27 | +0.27 |
| Energy against camera motion (should be positive) | +0.50 | +0.33 | +0.29 | −0.16 |
| Mean camera motion of the chosen footage (trip median 0.058) | 0.071 | 0.073 | 0.019 | 0.030 |
| Driving clips in the film (of six in the trip) | 3 | 1 | 2 | 3 |

What these numbers say plainly. Between songs the rules show clearly: the energetic song gets shorter shots
and two to four times the camera motion of the calm one, and it is read as happier. Every day of the trip
now appears in every film, and neighbouring shots are laid out alike at almost every cut. Within a song the
rules are weak: with 10 to 16 shots these correlations are noisy, and in the sad song, whose energy hardly
moves, they mean nothing. Setting the mood to sad by hand darkens the footage (lightness 0.47 to 0.42 for
Country Roads). Until 12/13 nothing in the app could tell what a clip shows; the next part changes that.

### What the model recognises (12/13)

The recognition model (V9c) was run on all 182 clips of the road trip (54 seconds on the laptop) and its
answers were checked by looking at the clips.

| Check | Result |
|---|---|
| The six clips known to be filmed through the windscreen | All six called "from the car", with shares of 0.92 to 0.99 |
| Other clips called "from the car" with a share of 0.9 or more | One (0.90). Looking at it: it is filmed from the moving car, a seventh that had been missed by hand |
| Clips called "from the car" with a share under 0.9 | Eleven, with shares of 0.47 to 0.81. Three show a road or a car park from the roadside; eight are plain mistakes (a cave, flagpoles, viewpoints, open desert) |
| Looking for clips like a given windscreen clip (likeness, trip average removed) | For each of the seven, its six fellows are all among the ten most alike of 181 clips (for five of them, among the first seven). Without removing the average, one of the seven finds its fellows only in places 6 to 65 |
| Pooling each clip's answer with those of its nearest look-alikes | No better: 14 to 17 clips called "from the car", still 7 right |

So the model's first choice is mostly wrong when it is unsure and, on this trip, right every time when it is
sure. The app therefore names a kind only from a share of 0.9 up, uses the names only to offer leaving
clips out ("7 videos look filmed from the car"), and uses the likeness between clips, which needs no names,
for everything automatic: matching neighbouring shots (M10b3) and offering the look-alikes of a clip the
user has left out. All of this was checked on one trip.

Three films made through the app with this rule (60 s each): the sad song with cuts took none of the seven
car clips (before: two) and has 2 cuts to something unrelated of 10 (before: 4); Country Roads with dissolves
still took five, four of them as two pairs of neighbouring shots, because an energetic song asks for moving
footage and the rule only makes like follow like; with the seven left out through the page's offer it has no
cut to something unrelated in 12, and four views of the same snow-covered canyon follow one another.

### Other songs and other footage (12/13)

Everything above was built on two songs and one trip. On 12/13 the app was run on songs and folders it had
never seen, and the code was read through by an independent reviewer. What that found, and what was done.

**126 other songs** (from DEAM: 97 excerpts of 45 s used whole, and 29 whole songs with a 60 s film starting
at 0:30; tempos 60 to 172). Song analysis and shot planning only, as the app does them, for cuts and for
dissolves.

| Check | First run | After the fixes |
|---|---|---|
| Crashed | 0 | 0 |
| The film ignored the song's energy and cut every bar | 6 songs | 0 |
| A cut more than half a frame from a bar line | 5 songs | 0 |
| Shots not back to back, or film longer than asked | 0 | 0 |
| Cuts: a shot more than 10% outside the length limits | 9 songs | 1 |
| Dissolves: a shot more than 10% outside the limits (worst: a third of the lower limit, 1.4 times the upper) | 53 songs | 22 (worst: 0.72 of the lower limit, 1.26 of the upper) |
| Cuts: energetic parts get the shorter shots (whole songs) | 16 of 29 | 23 of 29 |
| Dissolves: the same | 17 of 29 | 16 of 29 |

The six songs all had their first beat on the very first frame of the sound; one beat's energy was then lost,
the lists no longer matched, and the planning fell back to a cut on every bar without saying so. With
dissolves, shots still fall outside the limits where the bars cannot be divided evenly: the limits (2.7 to
5.4 s on this footage) leave room for only one or two bar counts. A section boundary may therefore move by
one bar when that mends a shot (where a section starts is only known to within a few seconds, S7), which
brought the count from 32 songs to 22; the rest have an odd number of bars in the film as a whole. For the same reason shot
length follows the song's energy only about as often as chance with dissolves; there the energy shows in the
length of the dissolves instead (−0.75 and −0.87 in the two trip films below).

**39 of those songs, edited against the whole trip** (182 clips; song analysis and choice of shots, both
styles, 78 edits). None failed; all 78 are full length, take shots from all five days, use every clip once at most and run in
filming order.

| Across the 39 songs | Cuts | Dissolves |
|---|---|---|
| Mood of the song against lightness of the chosen footage (between songs) | +0.82 | +0.75 |
| Energy of the song against camera motion of the chosen footage (between songs) | +0.89 | +0.83 |
| Energy of the song against shots per second (between songs) | +0.80 | +0.15 |
| Within a song: energetic parts get more camera motion | 36 of 39 songs, median +0.39 | 33 of 39, +0.22 |
| Within a song: energetic parts get shorter shots | 28 of 39, median −0.34 | 16 of 39, +0.14 |
| Within a song: energetic parts get shorter dissolves | | 33 of 39, median −0.46 (dissolves of 0.4 to 2.3 s) |

So on one trip's footage and 39 songs the rules hold between songs (a sadder song gets darker footage, a more
energetic one more camera motion and, with cuts, faster cutting) and, more weakly, within most songs. The
exception is shot length with dissolves, for the reason given above. These are the app's own measurements of
what it chose; they show it does what the rules say, not that viewers feel the match.

**Other folders**, each made into a film through the app:

| Folder | Result |
|---|---|
| Each of the five days as a trip of its own (21 to 57 clips) | Full-length films, except one: 21 clips, the whole 58 s song, dissolves gave 30 s at first and 50 s after the fixes (26 shots of 2 s), with a note on the page |
| 2, 3 and 5 clips | Films of 6, 8 and 18 s: all the footage there is. The page says the videos ran out |
| 16 clips in other shapes: upright 1080×1920, 24 and 60 frames a second, 4:3, 480p, 2160p, a .MOV, one with sound, one without a recording time, one with a space in its name, one of 1.5 s | Films of 41 s (cuts) and 34 s (dissolves) from 83 s of usable footage; every clip was read, the 1.5 s one is never chosen |

There is still only one trip's worth of real footage: the folders above are parts and re-encodings of it.

**The videos split in half, each half given to a film of its own.** Three ways of halving the 182 clips
(at random, every other clip, first half of the trip against the second), both songs, both styles: 24 films.
All 24 are full length, use only their own half, take shots from every day their half has, and no video
appears in both takes of a pair. With half the clips to choose from the matching is looser, as it must be:

| Mean over the six halves (all 182 clips in brackets) | Country Roads, cuts | Country Roads, dissolves | Sad song, cuts | Sad song, dissolves |
|---|---|---|---|---|
| Layouts of neighbouring shots agree | 0.45 (0.60) | 0.60 (0.64) | 0.40 (0.51) | 0.60 (0.68) |
| Cuts whose layouts have nothing in common | 18 of 96 (1 of 16) | 4 of 90 (1 of 15) | 16 of 60 (1 of 10) | 4 of 76 (0 of 12) |

Plain cuts lose the most (they cannot shift a picture to make it meet the next), and halves differ a lot: one
half of the "every other" split matched at 0.60 and the other at 0.27 for the same song.

**Independent review of the code** (a second reader with no knowledge of the intended results): 13 findings,
all checked and fixed, each with a test. The ones a user could meet: a video left out on the page was still
used if its name held a dot or a bracket; one clip of under half a second, or one unreadable file, stopped
every film from that folder; a song opening with 14 s without a beat made the first shot 14 s long; in a
clip under 7 s, one jolt in the middle removed the whole clip; with dissolves the longest shot allowed did not
count the outer half of the footage a dissolve needs; and the page started playing the last film aloud every
time it was opened.

**The finished films, measured** (picture and sound decoded again from the film file): picture and sound are
the same length to within a frame; the beats found again in the film's own sound lie a median 10 to 12 ms
from the picture's cuts (worst 19 ms in Country Roads, 82 ms for one cut of the sad song); dissolve films
contain no hard jump at any of their 15 transitions.

**The trip's four films on the final code** (60 s, nothing left out by hand):

| | Country Roads, cuts | Country Roads, dissolves | Sad song, cuts | Sad song, dissolves |
|---|---|---|---|---|
| Energy of the song over the film | 0.54 to 0.93 | same | 0.13 to 0.43 | 0.06 to 0.43 |
| Shots | 17, of 2.9 to 4.4 s | 16, of 2.9 to 4.4 s | 11, of 3.8 to 5.8 s | 13, of 3.8 to 5.7 s |
| Shots from each of the five days | 3, 4, 3, 4, 3 | 3, 3, 4, 3, 3 | 2, 2, 3, 2, 2 | 3, 2, 3, 2, 3 |
| Layouts line up well (0.5 or more) / poorly (under 0.3) | 12 / 1 of 16 | 12 / 1 of 15 | 7 / 1 of 10 | 10 / 0 of 12 |
| What neighbouring shots show is alike (−1 to 1) / cuts to something unrelated | 0.38 / 0 | 0.29 / 0 | 0.32 / 2 | 0.29 / 2 |
| Energy against shot length (should be negative) | −0.06 | −0.17 | −0.42 | +0.45 |
| Energy against camera motion (should be positive) | +0.36 | +0.51 | +0.35 | +0.30 |
| Mean camera motion of the chosen footage | 0.083 | 0.074 | 0.040 | 0.030 |
| Dissolves; energy against their length (should be negative) | | 0.6 to 1.2 s; −0.75 | | 1.4 to 1.7 s; −0.87 |
| Clips filmed from the car (of seven) | 2 | 2 | 2 | 3 |

**Tempo read at double speed.** Country Roads is read as 161 beats a minute; it is usually counted at about
82. Looked at on 12/13: of 15 songs the tracker read above 140, in 10 the rhythm at half that tempo is nearly
as strong (0.9 or more of it), so the sound alone does not say which count is right, and we have no songs
with a known tempo to check against. Nothing was changed, because little hangs on it: tempo plays no part in
the energy (it dropped out of the fit), every cut still falls on a beat (10 to 12 ms, above), and a "bar" of
four detected beats is then half a real bar, so some cuts fall on the third beat of a bar instead of the
first. Settling it needs songs with annotated tempo and bar lines.

**Later on 12/13: three changes after the team read the first write-up, and what they did.**

1. *Tempo read at double speed is now corrected* (`beats.slower_count`). Above 140 beats a minute every other
   beat is dropped, keeping the half on which the low end (below 150 Hz) is stronger. Country Roads: read as
   161, now 81; the bass is 1.4 times as strong on the beats kept. The reasoning: counting too fast puts
   "bar lines" in the middle of real bars, counting too slowly only skips every second real bar line. The
   threshold is our choice; about one song in five of the DEAM sample is affected (19 of 91).
2. *The cutting pace swings more within a song* (`beats.SWING` = 3, in `make_music_slots`). The song as a whole
   sets the typical shot length; its own rise and fall moves the length around that, up to three times as
   fast across the whole band. On 17 songs the calmest third of a film's shots were 1.09 times as long as
   the fullest third before and 1.26 times after. Widening the band itself (0.5 to 0.75 or 1.0) was tried
   and not kept: within-song contrast in camera motion rose (1.57 to 1.71 to 2.59 times) but songs became
   alike (mood against camera motion between songs fell from 0.83 to 0.67 to 0.42). In the film on Grieg's
   "In the Hall of the Mountain King" (whole piece, 154 s, 35 shots) the quiet third has shots of 5.9 s on
   average and the loudest third of 2.8 s.
3. *Footage that is not ours.* Public walking-tour videos of nine cities (the first version's data), as 45
   clips of 15 s and as four takes of 90 s: four films, all full length. Lively against sad song: camera
   motion 0.13 and 0.11 against 0.05; energy against shot length −0.66 to −0.89 in all four, the two
   dissolve films included. With clips this long nothing squeezes the shot length, so dissolves follow the
   music in shot length too: the limit above is a matter of short clips, not of the method.

The 39 songs again on this code (78 edits, none failed, all full length with all five days): mood against
lightness +0.86 and energy against camera motion +0.88 between songs (cuts); within a song, more camera
motion in the energetic parts in 36 (cuts) and 34 (dissolves) of 39, shorter shots in 29 (cuts), shorter
dissolves in 35 (dissolves).

The films on the project page leave out 13 clips by hand: the seven filmed from the car (the app's own
offer), five with people close to the camera, and one with a finger across the lens.

Still true after all this: the rules show clearly between songs and weakly within one; nobody but us has
watched the films; the numbers in "Choices that are still ours" are still ours.

## Sources

Checked against publisher records on 2026-12-10. Those marked * were confirmed to exist but read only as an
abstract or through a later summary, so their findings should be re-read before being quoted.

- Chen, Wang, Zhang, Zhuang, Ma, Yu, Wang, Lin, Qiao & Liu 2024. SEINE: short-to-long video diffusion model for generative transition and prediction. ICLR. arXiv:2310.20700
- Khachatryan, Movsisyan, Tadevosyan, Henschel, Wang, Navasardyan & Shi 2023. Text2Video-Zero. ICCV, 15908–15918. doi:10.1109/ICCV51070.2023.01462
- Kroeger, Timofte, Dai & Van Gool 2016. Fast optical flow using dense inverse search. ECCV, 471–488. doi:10.1007/978-3-319-46493-0_29
- Meng, He, Song, Song, Wu, Zhu & Ermon 2022. SDEdit: guided image synthesis and editing with stochastic differential equations. ICLR. arXiv:2108.01073
- Radford, Kim, Hallacy, Ramesh, Goh, Agarwal, Sastry, Askell, Mishkin, Clark, Krueger & Sutskever 2021. Learning transferable visual models from natural language supervision. ICML, PMLR 139:8748–8763. arXiv:2103.00020 (checked 2026-12-13)
- Rombach, Blattmann, Lorenz, Esser & Ommer 2022. High-resolution image synthesis with latent diffusion models. CVPR, 10674–10685. doi:10.1109/CVPR52688.2022.01042
- Sauer, Lorenz, Blattmann & Rombach 2024. Adversarial diffusion distillation. ECCV, 87–103. doi:10.1007/978-3-031-73016-0_6. (SD-Turbo is released under the Stability AI Community License.)
- Wu, Ge, Wang, Lei, Gu, Shi, Hsu, Shan, Qie & Shou 2023. Tune-A-Video. ICCV, 7589–7599. doi:10.1109/ICCV51070.2023.00701
- Yang, Yu, Xu, Singh, Zhang, Campbell, Tu & Hartley 2024. IMPUS: image morphing with perceptually-uniform sampling using diffusion models. ICLR. arXiv:2311.06792
- Yang, Zhou, Liu & Loy 2023. Rerender A Video: zero-shot text-guided video-to-video translation. SIGGRAPH Asia. doi:10.1145/3610548.3618160
- Zhang, Zhou, Xu, Dai & Pan 2024. DiffMorpher: unleashing the capability of diffusion models for image morphing. CVPR, 7912–7921. doi:10.1109/CVPR52733.2024.00756
- Aljanaki, Yang & Soleymani 2017. Developing a benchmark for emotional analysis of music. PLoS ONE 12(3):e0173392. doi:10.1371/journal.pone.0173392
- Böck, Krebs & Widmer 2016. Joint beat and downbeat tracking with recurrent neural networks. ISMIR, 255–261.
- Chen, Ziai, Tucker & Xie 2023. Match cutting: finding cuts with smooth visual transitions. WACV, 2115–2125. arXiv:2210.05766
- Cohen 2013. Congruence-association model of music and multimedia. In Tan, Cohen, Lipscomb & Kendall (eds), The Psychology of Music in Multimedia, OUP, 17–47. doi:10.1093/acprof:oso/9780199608157.003.0002
- Coutinho & Cangelosi 2011. Musical emotions: predicting second-by-second subjective feelings of emotion. Emotion 11(4):921–937. doi:10.1037/a0024700
- Cutting, Brunick, DeLong, Iricinschi & Candan 2011. Quicker, faster, darker. i-Perception 2(6):569–576. doi:10.1068/i0441aap
- Cutting 2016. Cognitive Research: Principles and Implications. doi:10.1186/s41235-016-0029-0
- Dalla Bella, Peretz, Rousseau & Gosselin 2001. Cognition 80(3):B1–B10. doi:10.1016/S0010-0277(00)00136-0
- Davies & Plumbley 2006. A spectral difference approach to downbeat extraction in musical audio. EUSIPCO.
- Detenber, Simons & Bennett 1998. Roll 'em! J. Broadcasting & Electronic Media 42(1):113–127. doi:10.1080/08838159809364437
- Eerola, Friberg & Bresin 2013. Emotional expression in music: contribution, linearity, and additivity of primary musical cues. Frontiers in Psychology. doi:10.3389/fpsyg.2013.00487
- Ellis 2007. Beat tracking by dynamic programming. J. New Music Research 36(1):51–60. doi:10.1080/09298210701653344
- Farnebäck 2003. Two-frame motion estimation based on polynomial expansion. SCIA, LNCS 2749, 363–370. doi:10.1007/3-540-45103-X_50
- Fischler & Bolles 1981. Random sample consensus. CACM 24(6):381–395. doi:10.1145/358669.358692
- Foote 2000*. Automatic audio segmentation using a measure of audio novelty. ICME, 452–455. doi:10.1109/ICME.2000.869637
- Foote, Cooper & Girgensohn 2002. Creating music videos using automatic media analysis. ACM Multimedia, 553–560. doi:10.1145/641007.641119
- Gagnon & Peretz 2003. Mode and tempo relative contributions to "happy-sad" judgements. Cognition & Emotion 17(1):25–40. doi:10.1080/02699930302279
- Girgensohn et al. 2000. A semi-automatic approach to home video editing. UIST, 81–89. doi:10.1145/354401.354415
- Gomez & Danuser 2007. Emotion 7(2):377–387. doi:10.1037/1528-3542.7.2.377
- Hasler & Süsstrunk 2003. Measuring colourfulness in natural images. Proc. SPIE 5007. doi:10.1117/12.477378
- Hevner 1935*. Am. J. Psychology 47(1):103. doi:10.2307/1416710
- Hochberg & Brooks 1978*. Film cutting and visual momentum. In Senders, Fisher & Monty (eds), Eye Movements and the Higher Psychological Functions, Erlbaum.
- Husain, Thompson & Schellenberg 2002. Effects of musical tempo and mode on arousal, mood, and spatial abilities. Music Perception 20(2):151–171. doi:10.1525/mp.2002.20.2.151
- ITU-R BT.1359-1, 1998. Relative timing of sound and vision for broadcasting.
- Iwamiya, Sugano & Kouda 2000. IEEE SMC, 1222–1225. doi:10.1109/icsmc.2000.886019
- Korzeniowski & Widmer 2017. End-to-end musical key estimation using a convolutional neural network. EUSIPCO. doi:10.23919/EUSIPCO.2017.8081351
- Krumhansl & Kessler 1982. Psychological Review 89(4):334–368. doi:10.1037/0033-295X.89.4.334
- Lang, Bolls, Potter & Kawahara 1999. J. Broadcasting & Electronic Media 43(4):451–475. doi:10.1080/08838159909364504
- Lang, Zhou, Schwartz, Bolls & Potter 2000. J. Broadcasting & Electronic Media 44(1):94–109.
- Liao, Yu, Gong & Cheng 2015. audeosynth: music-driven video montage. ACM TOG 34(4):68. doi:10.1145/2766966
- Lin, Yeh & Shams 2022. Neuroscience Letters 779:136623. doi:10.1016/j.neulet.2022.136623
- Lipscomb 2005*. The perception of audio-visual composites: accent structure alignment of simple stimuli. Selected Reports in Ethnomusicology 12:37–67.
- Machulla, Mertens et al. 2024. doi:10.5964/jbdgm.185
- Magliano & Zacks 2011. Cognitive Science 35(8):1489–1517. doi:10.1111/j.1551-6709.2011.01202.x
- McFee & Ellis 2014. Analyzing song structure with spectral clustering. ISMIR.
- Mei et al. 2007. IEEE TCSVT 17(6):699–706. doi:10.1109/TCSVT.2007.896640
- Nieto et al. 2020. Audio-based music structure analysis. TISMIR 3(1):246–263. doi:10.5334/tismir.54 (its accuracy figures should be re-read before quoting)
- Odobez & Bouthemy 1995*. J. Visual Communication and Image Representation 6(4):348–365. doi:10.1006/jvci.1995.1029
- Oliva & Torralba 2001. Modeling the shape of the scene. IJCV 42(3):145–175. doi:10.1023/A:1011139631724
- Ou, Luo, Woodcock & Wright 2004. A study of colour emotion and colour preference. Color Research & Application 29(3):232–240, 29(5):381–389. doi:10.1002/col.20010, doi:10.1002/col.20047
- Palmer & Krumhansl 1990. Mental representations for musical meter. JEP:HPP 16(4):728–741. doi:10.1037/0096-1523.16.4.728
- Palmer, Schloss, Xu & Prado-León 2013. Music-color associations are mediated by emotion. PNAS 110(22):8836–8841. doi:10.1073/pnas.1212562110
- Pertuz, Puig & Garcia 2013. Pattern Recognition 46(5):1415–1432. doi:10.1016/j.patcog.2012.11.011
- Prétet, Richard & Peeters 2021. ISMIR. arXiv:2108.00970
- Rosenholtz, Li & Nakano 2007. Measuring visual clutter. J. Vision 7(2):17. doi:10.1167/7.2.17
- Russell 1980*. A circumplex model of affect. J. Personality and Social Psychology 39(6):1161–1178. doi:10.1037/h0077714
- Schubert 2004. Modeling perceived emotion with continuous musical features. Music Perception 21(4):561–585. doi:10.1525/mp.2004.21.4.561
- Smith & Henderson 2008. Edit blindness. J. Eye Movement Research 2(2):6. doi:10.16910/jemr.2.2.6
- Smith 2012. The attentional theory of cinematic continuity. Projections 6(1):1–27. doi:10.3167/proj.2012.060102
- Torralba, Fergus & Freeman 2008. 80 million tiny images. TPAMI 30(11):1958–1970. doi:10.1109/TPAMI.2008.128
- Valdez & Mehrabian 1994. Effects of color on emotions. JEP: General 123(4):394–409. doi:10.1037/0096-3445.123.4.394
- Wang & Schmid 2013. Action recognition with improved trajectories. ICCV, 3551–3558. doi:10.1109/ICCV.2013.441
- Whiteford, Schloss, Helwig & Palmer 2018. Color, music, and emotion: Bach to the blues. i-Perception 9(6). doi:10.1177/2041669518808535
- Wilms & Oberfeld 2018. Color and emotion. Psychological Research 82(5):896–914. doi:10.1007/s00426-017-0880-8

The two works named on the team's slide: EaMD is Liu, Lin, Huang, Ma, Song, Dong & Xu 2023, J. Computer Science
and Technology 38(3):540–553, doi:10.1007/s11390-023-3064-6. DIRECT is Li et al. 2026, arXiv:2604.04875, a
preprint that has not been peer reviewed.
