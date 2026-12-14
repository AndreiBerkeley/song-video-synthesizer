"""The local web app: the page in web/ and the few requests it makes.

One film is made at a time, in the background; the page asks for progress while it waits.
"""
import json
import subprocess
import threading
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import film, footage, music
from .paths import FILMS, STATE, WEB

app = FastAPI()
job = {"state": "idle"}
lock = threading.Lock()


def remember(**changes):
    state = json.loads(STATE.read_text()) if STATE.exists() else {}
    state.update(changes)
    STATE.write_text(json.dumps(state))


# Footage

@app.get("/api/folder")
def folder(path: str):
    try:
        found = footage.scan(path, may_look=job.get("state") != "running")
    except footage.FolderError as error:
        raise HTTPException(404, str(error))
    remember(folder=found["path"])
    return found


@app.post("/api/browse")
def browse():
    """The macOS folder picker, so footage is read where it is instead of uploaded."""
    script = 'POSIX path of (choose folder with prompt "Choose the folder with your videos")'
    try:
        done = subprocess.run(["osascript", "-e", script], capture_output=True, text=True)
    except FileNotFoundError:  # not a Mac: the page asks for the path to be typed instead
        return {"path": None, "picker": False}
    return {"path": done.stdout.strip() if done.returncode == 0 and done.stdout.strip() else None, "picker": True}


@app.get("/api/thumb/{key}/{name}")
def thumb(key: str, name: str):
    if not key.isalnum() or "/" in name or name.startswith("."):
        raise HTTPException(404)
    picture = footage.thumbnail(key, name)
    if picture is None:
        raise HTTPException(404)
    return FileResponse(picture, headers={"Cache-Control": "max-age=86400"})


@app.get("/api/similar/{key}/{name}")
def similar(key: str, name: str):
    """The videos that look like this one, for leaving out several of a kind at once."""
    if not key.isalnum() or "/" in name or name.startswith("."):
        raise HTTPException(404)
    return {"clips": footage.similar(key, name)}


@app.get("/api/clip/{key}/{name}")
def clip(key: str, name: str):
    """The clip itself, for playing it on the page before deciding whether to use it."""
    if not key.isalnum() or "/" in name or name.startswith("."):
        raise HTTPException(404)
    path = footage.playable(key, name)
    if path is None:
        raise HTTPException(404)
    return FileResponse(path, media_type="video/quicktime" if path.suffix.lower() == ".mov" else "video/mp4")


# Music

@app.post("/api/song")
async def upload_song(file: UploadFile):
    try:
        found = music.save(await file.read(), file.filename)
    except music.SongError as error:
        raise HTTPException(400, str(error))
    remember(song=found["id"])
    return found


@app.get("/api/song/{song_id}/audio")
def song_audio(song_id: str):
    try:
        return FileResponse(music.path_of(song_id))
    except music.SongError as error:
        raise HTTPException(404, str(error))


@app.get("/api/last")
def last():
    """The folder and song used last, if they are still there."""
    state = json.loads(STATE.read_text()) if STATE.exists() else {}
    found = {"folder": None, "song": None}
    try:
        found["folder"] = (footage.scan(state["folder"], may_look=job.get("state") != "running")
                           if state.get("folder") else None)
    except footage.FolderError:
        pass
    try:
        found["song"] = music.info(state["song"]) if state.get("song") else None
    except music.SongError:
        pass
    return found


# Making a film

class Order(BaseModel):
    folder: str
    skip: list[str] = []
    song: str
    start: float = 0.0
    length: float = 60.0  # 0 means to the end of the song
    transitions: str = "cuts"
    mood: str | float = "auto"  # "auto" reads it from the song; a number runs from 0 (sad) to 1 (happy)
    pace: str = "auto"


@app.post("/api/generate")
def generate(order: Order):
    with lock:
        if job.get("state") == "running":
            raise HTTPException(409, "A film is already being made.")
        if order.transitions not in film.TRANSITIONS:
            raise HTTPException(400, "That transition style is not built yet.")
        if order.pace not in film.PACE:
            raise HTTPException(400, "Unknown pace.")
        if order.mood != "auto":
            try:
                order.mood = min(max(float(order.mood), 0.0), 1.0)
            except ValueError:
                raise HTTPException(400, "Mood must be auto or a number from 0 to 1.")
        try:
            footage.stop_looking()
            clips = footage.scan(order.folder, may_look=False)["clips"]
            song = music.path_of(order.song)
        except (footage.FolderError, music.SongError) as error:
            raise HTTPException(400, str(error))
        if len(clips) - len(set(order.skip) & {c["id"] for c in clips}) < 2:
            raise HTTPException(400, "A film needs at least two clips.")
        run_dir = film.new_run()
        film._stop.clear()
        job.clear()
        job.update(state="running", run=run_dir.name, started=time.time(), stage="footage", title="Getting ready", detail="")
        threading.Thread(target=film.make, args=(order, song, run_dir, job), daemon=True).start()
    return status()


@app.get("/api/job")
def status():
    view = {k: v for k, v in job.items() if k not in ("started", "finished")}
    if "started" in job:
        view["elapsed"] = round(job.get("finished", time.time()) - job["started"], 1)
    return view


@app.post("/api/stop")
def stop():
    if job.get("state") == "running":
        film.stop()
    return status()


@app.get("/")
def index():
    return FileResponse(WEB / "index.html", headers={"Cache-Control": "no-store"})


app.mount("/static", StaticFiles(directory=WEB), name="static")
app.mount("/films", StaticFiles(directory=FILMS), name="films")
