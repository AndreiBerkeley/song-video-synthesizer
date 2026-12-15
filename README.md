# beatcut app

Pick a folder of videos from a trip and a song. The app makes a film of the trip, cut to the song: the clips
stay in the order they were filmed, the song's mood decides which moments are used and how long each shot
lasts, and every cut lands on a beat.

## Run it

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt   # once
.venv/bin/python run.py
```

On Windows (PowerShell):

```powershell
py -3.12 -m venv .venv; .venv\Scripts\pip install -r requirements.txt   # once
.venv\Scripts\python run.py
```

Then open http://127.0.0.1:7860. Nothing else needs installing: ffmpeg comes with the `imageio-ffmpeg` package.
The "Choose folder…" button opens a folder picker on macOS; on Windows and Linux, type or paste the folder's path
into the box above it.

## What the user gives and can change

| | |
| --- | --- |
| Videos | A folder. The main area shows every video, by day, in the order filmed. Pointing at one plays it; clicking leaves it out or puts it back. Every day gets the same share of the film. |
| Song | Any audio file. Dragging across the waveform sets where the film starts and how long it is. |
| Transitions | Cuts, or slow dissolves: neighbouring shots are chosen and lined up so their skylines meet, and the dissolve is shorter where they do not (longer shots, picture enlarged by 12%; about a minute to render). Or AI blends: the dissolve with each transition repainted by an image model so two shots become one picture (see below). |
| Mood | Sad to happy. Read from how bright the song sounds (a loose guide), or chosen on a slider. Sets how light and how yellow or blue the footage is. |
| Pace | Auto follows the song's energy: longer shots in calm parts, shorter in energetic ones. Or twice or half as long. |

After a film is made, clicking a shot in the strip under it jumps there and offers to leave that video out;
"Remake the film" then makes it again without it. That is how a shot that does not belong is replaced.

## How the song decides the film

The song is read in parts, not as a whole: its beats and bar lines, its sections, and a curve of how energetic
it is from beat to beat. That curve comes from a formula fitted to listeners' ratings of 1,802 pieces of music
(`tools/fit_energy.py`; its numbers are in `beatcut/energy_model.json`). The mood reading is fitted the same way (`tools/fit_mood.py`, `beatcut/mood_model.json`). Cuts fall on bar lines. Energetic passages get shorter shots, more camera motion and
more vivid footage; the song's mood (read from how bright it sounds) sets how light and how yellow or blue the
footage is. A song the beat tracker reads above 140 beats a minute is counted at half that pace.
`docs/matching_rules.md` lists every rule with the research behind it, says which numbers are our own choice,
and reports what the first films measure.

## How it is put together

| Part | What it does |
| --- | --- |
| `web/` | The page: plain HTML, CSS and JavaScript, no build step. |
| `server/app.py` | The requests the page makes. One film is made at a time, in the background. |
| `server/footage.py` | Reads a folder: clips, recording times, thumbnails. |
| `server/music.py` | Keeps the chosen song and draws its waveform. |
| `server/film.py` | Makes a film: small copies of large clips, then the engine's `analyze`, `edit` and `render`. |
| `beatcut/` | The engine: song analysis, clip analysis, what clips show (`content.py`), choice of shots, rendering (`render.py` for cuts, `transitions.py` for dissolves, `blend.py` for AI blends). |
| `tools/fit_energy.py`, `tools/fit_mood.py` | Fit the energy and mood formulas to listeners' ratings. Need the DEAM dataset in `data/deam` (below). |
| `tools/get_models.py`, `tools/make_page_films.py` | Fetch the optional models; remake the page's films from `site/films.json` and compare them with ours (below). |
| `tools/checks/` | The scripts behind the results we report: many other songs, other folders, the videos split in half, the finished films measured (see below). |
| `tests/` | The tests (87): `.venv/bin/python -m pytest tests`. |
| `docs/matching_rules.md` | Every rule for matching music and footage, with its source, and every measurement. |
| `site/` | The project page. `tools/make_site.py` draws its figures from the films' own data; `tools/make_site_media.py` copies the films in. |
| `cache/` | Everything the app writes. Safe to delete; the user's folder is never changed. |

Each clip is analyzed once and remembered in `cache/library`, so a second film from the same folder starts
choosing shots straight away. Every film gets a folder in `cache/films` with its settings (`config.yaml`),
the chosen shots (`edit.json`), a log and the film.

## Recognising what clips show

Optional. With the recognition model on the computer, the app also looks at what each clip shows: neighbouring
shots are chosen to show the same kind of thing, the page offers to leave out clips it is sure were filmed from
the car, and leaving one clip out offers the ones that look like it. It needs the packages in
`requirements-blend.txt` (torch and transformers) and the model, fetched once (600 MB; OpenAI's CLIP ViT-B/32, MIT License):

```bash
.venv/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download('openai/clip-vit-base-patch32', allow_patterns=['*.json', '*.txt', 'pytorch_model.bin'])"
```

Each clip is then looked at once, in the background, as soon as its folder is opened (about a third of a second a clip). Without the model the app
works as before. It runs on the processor and needs about 1 GB of memory.

## AI blend

The third transition style needs more than the rest of the app:

```bash
.venv/bin/pip install -r requirements-blend.txt
```

The first blend downloads the SD-Turbo model (2.4 GB; Stability AI Community License). A blend takes about a
minute a transition and about 6 GB of memory. With less than 7 GB free the app declines to start one, because
a computer that has to swap takes tens of minutes a transition and is hard to use meanwhile. What the model
paints in the middle of a transition is invented; it is not footage of the trip.

## Refitting the energy formula

The app runs without this; `beatcut/energy_model.json` already holds the fitted numbers. To fit them again,
download `DEAM_audio.zip` (1.3 GB) and `DEAM_Annotations.zip` from https://cvml.unige.ch/databases/DEAM/ and
unpack them into `data/deam/audio` and `data/deam/annotations`. Then:

```bash
.venv/bin/python tools/fit_energy.py measure   # about a minute
.venv/bin/python tools/fit_energy.py fit
.venv/bin/python tools/fit_mood.py measure     # a few minutes
.venv/bin/python tools/fit_mood.py fit
```

DEAM's ratings are licensed CC BY-NC; the dataset is not part of this repository, only the numbers fitted on it.

## Getting the same films as ours

Anyone with the same videos and the same two songs gets the same films. Checked on 2026-12-13 from a fresh
clone with an empty cache: the three films came out shot for shot the same, and the picture identical frame
for frame, in under four minutes (most of it the app studying the 182 clips once).

```bash
git clone https://github.com/AndreiBerkeley/song-video-synthesizer.git && cd song-video-synthesizer
python3.12 -m venv .venv && .venv/bin/pip install -r requirements-exact.txt   # the exact versions we used
.venv/bin/python tools/get_models.py                                          # the recognition model, 600 MB, once
.venv/bin/python run.py                                                       # leave it running; open http://127.0.0.1:7860
```

In the page, choose the folder with the trip's videos and upload the two songs (the same files we used; the
videos and songs are not in this repository, the team shares them directly). Then, in a second terminal:

```bash
.venv/bin/python tools/make_page_films.py ~/Videos/the-trip
```

It makes the three films of the project page with the recipe in `site/films.json` (the 13 videos left out, the
song and the style of each film) and says for each whether it is the same film as ours, or how many shots
are. It also says if the folder does not hold the same files: a copy of a video made with other settings is
a different video to the app, and so are the camera's originals compared with the 720p copies we used.

What has to match: the videos (same files), the songs (same files), the package versions, and the recognition
model being there. We have checked this on one computer. On another kind of processor a close call between
two clips could in principle go the other way; the script reports it if so.

## The checks behind the results

They need the app's own analysis of a trip folder, so make one film from that folder first. `BEATCUT_TRIP` is
the folder of videos; results go to `cache/checks/`.

```bash
cd tools/checks
export BEATCUT_TRIP=~/Videos/my-trip
../../.venv/bin/python many_songs.py 18 2 && ../../.venv/bin/python songs_summary.py   # 126 DEAM songs: analysis and shot planning
../../.venv/bin/python many_edits.py 12 90 157 2002 2008                                # whole edits of the trip for other songs (DEAM ids)
../../.venv/bin/python halves.py sad=<song id> lively=<song id>                         # the videos split in half, each half its own film (app running)
../../.venv/bin/python folder_films.py <folder>:<song id>:cuts                          # a film from any other folder (app running)
../../.venv/bin/python watch_film.py <run>                                              # a finished film: picture cuts against beats in its own sound
```

## Where the code came from

- `beatcut/` started as the team's beatcut package (github.com/altenb-d/beatcut, `main` at 8fc38c9). Changed
  since: `media.py` and `render.py` no longer need ffmpeg and ffprobe installed on the computer; the song
  analysis, the clip measures and the matching follow `docs/matching_rules.md`. `tests/` holds its tests
  (`.venv/bin/python -m pytest tests`).
- `web/` started from the page of the team's earlier walk app (branch `walk-conducted-by-music`), with a new
  clip grid, mood and pace controls and a strip of the film's shots.
