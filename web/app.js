// beatcut: three steps on the left (videos, song, style); on the right, the videos of the trip or the film made from them.

const $ = (selector) => document.querySelector(selector);
const state = {
  folder: null, out: new Set(), song: null, start: 0, length: 60,
  transitions: "cuts", moodFrom: "auto", mood: 0.5, pace: "auto",
  polling: null, takes: 0, ticker: null, shots: [], energy: null,
  show: "all",       // which videos the library shows: all, those in the film, or those left out
  used: new Map(),   // clip id -> the numbers of the shots it gives the film on screen
  picked: null,      // the shot of the film that was clicked
  filmOut: null,     // which videos were left out when the film on screen was made
};
const MIN_LENGTH = 8;
const DEFAULT_LENGTH = 60;
const HINTS = {
  transitions: { cuts: "Every shot changes on a bar line of the song.",
                 blend: "The slow dissolve, with each transition repainted by an image model so the two shots become one picture. Takes about a minute per transition and needs about 7 GB of free memory. The model invents what joins the shots.",
                 dissolve: "Shots melt into each other around each bar line, lined up so skylines meet: slowly where the song is calm, quickly where it is full. Shots are longer, and the picture is slightly enlarged." },
  pace: { slower: "Shots twice as long as the song suggests.",
          auto: "Shot length follows the song's energy: longer in calm parts, shorter in energetic ones.",
          faster: "Shots half as long as the song suggests." },
};

// Small things

async function api(path, options = {}) {
  const response = await fetch(path, options);
  const body = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(body.detail || response.statusText);
  return body;
}

// A short message at the bottom of the page; with `action`, it carries one button and stays longer.
let toastTimer;
let toastAction = null;
function toast(message, action = null, run = null) {
  const el = $("#toast");
  $("#toastText").textContent = message;
  $("#toastDo").hidden = !action;
  $("#toastDo").textContent = action || "";
  toastAction = run;
  el.classList.toggle("asks", Boolean(action));
  el.classList.add("on");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.remove("on"), action ? 9000 : 3600);
}
$("#toastDo").addEventListener("click", () => {
  $("#toast").classList.remove("on");
  if (toastAction) toastAction();
});

const clock = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
const plural = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;
const moodWord = (m) => (m < 0.2 ? "sad" : m < 0.4 ? "a little sad" : m < 0.6 ? "neutral" : m < 0.8 ? "a little happy" : "happy");
const energyWord = (e) => (e < 0.25 ? "calm" : e < 0.5 ? "fairly calm" : e < 0.75 ? "lively" : "energetic");
const dayLabel = (day) => new Date(`${day}T12:00:00`).toLocaleDateString(undefined, { weekday: "short", month: "short", day: "numeric" });
const escapeHtml = (text) => text.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

// Which of the two views the main area shows

function showView(view) {
  document.querySelectorAll(".tabs button").forEach((b) => b.classList.toggle("on", b.dataset.view === view));
  $("#videosView").classList.toggle("on", view === "videos");
  $("#filmView").classList.toggle("on", view === "film");
  if (view === "film") { drawEnergy(); } else { $("#video").pause(); }
}
document.querySelectorAll(".tabs button").forEach((b) => b.addEventListener("click", () => showView(b.dataset.view)));

// Videos

async function loadFolder(path) {
  if (!path) return;
  $("#folderPath").value = path;
  $("#footageNote").textContent = "Reading the folder…";
  $("#footageNote").className = "note";
  try {
    showFolder(await api(`/api/folder?path=${encodeURIComponent(path)}`));
    showView("videos");
  } catch (error) {
    $("#footageNote").textContent = error.message;
    $("#footageNote").className = "note warn";
  }
}

// The path box shows a shortened path that keeps the folder's own name, and the full path while it is edited.
function shortPath(path) {
  const home = state.home && path.startsWith(state.home) ? "~" + path.slice(state.home.length) : path;
  const sep = home.includes("\\") && !home.includes("/") ? "\\" : "/";  // Windows paths use backslashes
  const parts = home.split(sep);
  return parts.length > 4 ? [parts[0], "…", ...parts.slice(-3)].join(sep) : home;
}

const outKey = () => `beatcut.out.${state.folder.path}`;
const remember = () => localStorage.setItem(outKey(), JSON.stringify([...state.out]));

function showFolder(folder) {
  state.folder = folder;
  state.home = folder.home;
  $("#folderPath").value = shortPath(folder.path);
  // The videos left out are remembered per folder, on this computer.
  const known = new Set(folder.clips.map((c) => c.id));
  state.out = new Set(JSON.parse(localStorage.getItem(outKey()) || "[]").filter((id) => known.has(id)));
  state.used = new Map();
  $("#welcome").hidden = true;
  $("#library").hidden = false;
  $("#libraryTitle").textContent = folder.path.split(/[\\/]/).filter(Boolean).pop() || "Your videos";

  const days = new Map();
  folder.clips.forEach((clip) => {
    const day = clip.day || "";
    if (!days.has(day)) days.set(day, []);
    days.get(day).push(clip);
  });
  let html = "";
  days.forEach((clips, day) => {
    html += `<section class="day" data-day="${day}">
      <header class="day-head">
        <h2>${day ? dayLabel(day) : "No date"}</h2><span class="day-count"></span>
        <button class="link day-toggle" type="button"></button>
      </header>
      <div class="tiles">` + clips.map((clip) => `
        <button type="button" class="tile" data-id="${escapeHtml(clip.id)}" data-key="${folder.key}" aria-pressed="true">
          <img src="${clip.thumb}" alt="" loading="lazy">
          <span class="mark-in" aria-hidden="true"></span>
          <span class="badge"></span>
          ${(folder.aside || []).includes(clip.kind) ? `<span class="kind">${escapeHtml(clip.kind)}</span>` : ""}
          <span class="when">${clip.time || ""}</span>
          <span class="len">${Math.round(clip.seconds)} s</span>
          <span class="out-label">Left out</span>
        </button>`).join("") + `</div></section>`;
  });
  $("#grid").innerHTML = html;
  $("#grid").scrollTop = 0;
  showChoice();
  setPoster(folder.clips);
  if (folder.looking) watchLooking(folder.path);
}

// While the app is still looking at what the videos show, ask now and then, and add what it has found:
// the tags on the videos and the offer to leave some out. The videos stay where they are on the page.
let lookTimer;
function watchLooking(path) {
  clearTimeout(lookTimer);
  lookTimer = setTimeout(async () => {
    if (!state.folder || state.folder.path !== path) return;
    let fresh;
    try {
      fresh = await api(`/api/folder?path=${encodeURIComponent(path)}`);
    } catch (error) {
      return;
    }
    if (!state.folder || state.folder.path !== path) return;
    const kinds = new Map(fresh.clips.map((c) => [c.id, c.kind]));
    state.folder.clips.forEach((clip) => { clip.kind = kinds.get(clip.id) || null; });
    state.folder.aside = fresh.aside;
    state.folder.recognised = fresh.recognised;
    document.querySelectorAll("#grid .tile").forEach((tile) => {
      const kind = kinds.get(tile.dataset.id);
      const tag = tile.querySelector(".kind");
      if (tag) tag.remove();
      if ((fresh.aside || []).includes(kind)) {
        tile.querySelector(".badge").insertAdjacentHTML("afterend", `<span class="kind">${escapeHtml(kind)}</span>`);
      }
    });
    showSuggestions();
    if (fresh.looking) watchLooking(path);
  }, 3000);
}

// Everything on the page that depends on which videos are in or out.
function showChoice() {
  if (!state.folder) return;
  const clips = state.folder.clips;
  document.querySelectorAll("#grid .tile").forEach((tile) => {
    const out = state.out.has(tile.dataset.id);
    tile.classList.toggle("out", out);
    tile.setAttribute("aria-pressed", String(!out));
    const shots = state.used.get(tile.dataset.id);
    tile.querySelector(".badge").textContent = shots ? `shot ${shots.join(", ")}` : "";
    tile.title = `${out ? "Left out. Click to put it back" : "Click to leave it out"} · ${tile.dataset.id}`;
  });
  document.querySelectorAll("#grid .day").forEach((day) => {
    const tiles = [...day.querySelectorAll(".tile")];
    const left = tiles.filter((t) => state.out.has(t.dataset.id)).length;
    day.querySelector(".day-count").textContent = left ? `${tiles.length - left} of ${plural(tiles.length, "video")} in the film` : plural(tiles.length, "video");
    day.querySelector(".day-toggle").textContent = left === tiles.length ? "Use this day" : "Leave this day out";
    day.classList.toggle("empty", (state.show === "in" && left === tiles.length) || (state.show === "out" && left === 0));
  });
  $("#grid").dataset.show = state.show;
  showSuggestions();

  const used = clips.filter((c) => !state.out.has(c.id));
  const minutes = used.reduce((sum, c) => sum + c.seconds, 0) / 60;
  const fresh = used.filter((c) => !c.ready).length;
  const dayCount = new Set(clips.map((c) => c.day).filter(Boolean)).size;
  const order = state.folder.dated === clips.length ? "shown in the order they were filmed"
    : state.folder.dated ? "in the order filmed, undated ones by name" : "in name order (no recording times found)";
  $("#librarySub").textContent = `${plural(clips.length, "video")}${dayCount > 1 ? ` over ${dayCount} days` : ""}, ${order}`;
  $("#tabCount").textContent = clips.length ? `${used.length}` : "";
  $("#allIn").hidden = !state.out.size;
  const note = $("#footageNote");
  note.className = clips.length ? "note" : "note warn";
  note.innerHTML = !clips.length ? "No videos in this folder."
    : `<strong>${plural(used.length, "video")}</strong> in the film · ${minutes.toFixed(minutes < 10 ? 1 : 0)} min`
      + (state.out.size ? ` · ${state.out.size} left out` : "")
      + (fresh ? `<br>${fresh === used.length ? "They are" : `${fresh} are`} new to the app. The first film studies each once, which takes about as long as playing ${fresh === 1 ? "it" : "them"}.` : "");
  $("#review").hidden = !clips.length;
  showRemake();
  showFootNote();
}

function setOut(ids, out) {
  ids.forEach((id) => (out ? state.out.add(id) : state.out.delete(id)));
  remember();
  showChoice();
}

// Kinds of video that are mostly filmed in passing (through the windscreen, of the ground): where the app is
// sure a video is one, it offers to leave them all out. It never leaves one out by itself.
function showSuggestions() {
  const box = $("#suggest");
  const rows = (state.folder.aside || []).map((kind) => {
    const ids = state.folder.clips.filter((c) => c.kind === kind).map((c) => c.id);
    const still = ids.filter((id) => !state.out.has(id));
    if (!ids.length) return "";
    const what = kind === "from the car" ? "filmed from the car" : `${kind}s`;
    return `<p data-kind="${escapeHtml(kind)}">` + (still.length
      ? `<strong>${plural(still.length, "video")}</strong> ${still.length === 1 ? "looks" : "look"} ${what}.
         <button class="link" data-do="show" type="button">Show ${still.length === 1 ? "it" : "them"}</button>
         <button class="link" data-do="out" type="button">Leave ${still.length === 1 ? "it" : "them"} out</button>`
      : `${plural(ids.length, "video")} ${what} ${ids.length === 1 ? "is" : "are"} left out.
         <button class="link" data-do="in" type="button">Put ${ids.length === 1 ? "it" : "them"} back</button>`) + "</p>";
  }).join("");
  box.innerHTML = rows;
  box.hidden = !rows;
}
$("#suggest").addEventListener("click", (e) => {
  const act = e.target.dataset.do;
  if (!act) return;
  const kind = e.target.closest("p").dataset.kind;
  const ids = state.folder.clips.filter((c) => c.kind === kind).map((c) => c.id);
  if (act === "show") pointOut(ids.filter((id) => !state.out.has(id)));
  else setOut(ids, act === "out");
});

// Scroll to the first of these videos and mark them all for a moment.
function pointOut(ids) {
  const wanted = new Set(ids);
  const tiles = [...document.querySelectorAll("#grid .tile")].filter((t) => wanted.has(t.dataset.id));
  if (!tiles.length) return;
  tiles[0].scrollIntoView({ block: "center", behavior: "smooth" });
  tiles.forEach((t) => {
    t.classList.remove("pointed");
    void t.offsetWidth;  // lets the mark play again
    t.classList.add("pointed");
  });
}

// Leaving one video out: if others look like it, offer to leave those out too.
async function leaveOut(id) {
  setOut([id], true);
  if (!state.folder.recognised) return;
  const key = state.folder.key;
  let found;
  try {
    found = await api(`/api/similar/${key}/${encodeURIComponent(id)}`);
  } catch (error) {
    return;
  }
  if (!state.folder || state.folder.key !== key || !state.out.has(id)) return;
  const alike = found.clips.filter((other) => !state.out.has(other));
  if (!alike.length) return;
  toast(`Left out. ${plural(alike.length, "more video")} ${alike.length === 1 ? "looks" : "look"} like it.`, "Show", () => {
    showView("videos");
    pointOut(alike);
    toast(`${plural(alike.length, "video")} like the one you left out.`, alike.length === 1 ? "Leave it out too" : "Leave them out too",
      () => setOut(alike, true));
  });
}

$("#grid").addEventListener("click", (e) => {
  const toggle = e.target.closest(".day-toggle");
  if (toggle) {
    const ids = [...toggle.closest(".day").querySelectorAll(".tile")].map((t) => t.dataset.id);
    setOut(ids, !ids.every((id) => state.out.has(id)));
    return;
  }
  const tile = e.target.closest(".tile");
  if (!tile) return;
  if (state.out.has(tile.dataset.id)) setOut([tile.dataset.id], false);
  else leaveOut(tile.dataset.id);
});
$("#allIn").addEventListener("click", () => setOut([...state.out], false));
$("#review").addEventListener("click", () => showView("videos"));

// Pointing at a video plays it, without sound, in place of its picture.
let playing = null;
function stopTile() {
  if (!playing) return;
  playing.video.remove();
  playing.tile.classList.remove("playing");
  playing = null;
}
$("#grid").addEventListener("pointerover", (e) => {
  const tile = e.target.closest(".tile");
  if (!tile || (playing && playing.tile === tile)) return;
  stopTile();
  const video = document.createElement("video");
  video.muted = true;
  video.loop = true;
  video.playsInline = true;
  video.src = `/api/clip/${tile.dataset.key}/${encodeURIComponent(tile.dataset.id)}`;
  video.addEventListener("playing", () => tile.classList.add("playing"));
  tile.insertBefore(video, tile.firstChild.nextSibling);
  playing = { tile, video };
  video.play().catch(() => {});
});
$("#grid").addEventListener("pointerout", (e) => {
  if (playing && !playing.tile.contains(e.relatedTarget)) stopTile();
});

// Six pictures spread across the trip, behind the screen until the film plays.
function setPoster(clips) {
  const poster = $("#poster");
  if (!clips.length) { poster.innerHTML = ""; return; }
  const picks = Array.from({ length: 6 }, (_, i) => clips[Math.floor(((i + 0.5) / 6) * clips.length)].thumb);
  poster.style.setProperty("--cols", 3);
  poster.innerHTML = picks.map((src) => `<img src="${src}" alt="">`).join("");
  poster.querySelectorAll("img").forEach((img, i) => {
    img.onload = () => {
      setTimeout(() => img.classList.add("loaded"), i * 90);
      if (i === 0 && $("#screen").dataset.state !== "done") paintAmbient(img);
    };
  });
}

async function browse() {
  try {
    const { path, picker } = await api("/api/browse", { method: "POST" });
    if (path) loadFolder(path);
    else if (picker === false) {
      toast("On this computer, type or paste the folder's path in the box on the left.");
      $("#folderPath").focus();
    }
  } catch (error) {
    toast(error.message);
  }
}
$("#browse").addEventListener("click", browse);
$("#browseBig").addEventListener("click", browse);
$("#folderPath").addEventListener("keydown", (e) => { if (e.key === "Enter") e.target.blur(); });
$("#folderPath").addEventListener("focus", (e) => { if (state.folder) e.target.value = state.folder.path; e.target.select(); });
$("#folderPath").addEventListener("blur", (e) => {
  const typed = e.target.value.trim();
  if (state.folder && typed === state.folder.path) e.target.value = shortPath(typed);
  else if (typed) loadFolder(typed);
});

// What is still missing before a film can be made, said next to the button that makes it.
function showFootNote() {
  const missing = [];
  if (!state.folder || !state.folder.clips.length) missing.push("your videos");
  if (!state.song) missing.push("a song");
  $("#footNote").textContent = missing.length ? `Still needed: ${missing.join(" and ")}.` : "";
  $("#go").classList.toggle("waiting", missing.length > 0);
}

// Song

function showSong(song) {
  state.song = song;
  state.start = 0;
  state.length = Math.min(DEFAULT_LENGTH, song.duration);
  $("#song").dataset.empty = "false";
  $("#songPick").textContent = "Replace…";
  $("#songTitle").textContent = song.title;
  $("#songSub").textContent = clock(song.duration);
  $("#audio").src = `/api/song/${song.id}/audio`;
  stopPreview();
  drawWave();
  showFootNote();
}

async function uploadSong(file) {
  if (!file) return;
  $("#dropHint").textContent = `Reading ${file.name}…`;
  const form = new FormData();
  form.append("file", file);
  try {
    showSong(await api("/api/song", { method: "POST", body: form }));
  } catch (error) {
    toast(error.message);
  }
  $("#dropHint").textContent = "The lit part of the song becomes the film. Drag across the song to change it.";
}

$("#songFile").addEventListener("change", (e) => uploadSong(e.target.files[0]));
const songCard = $("#song");
["dragenter", "dragover"].forEach((type) => songCard.addEventListener(type, (e) => {
  e.preventDefault();
  songCard.classList.add("dragover");
}));
["dragleave", "drop"].forEach((type) => songCard.addEventListener(type, () => songCard.classList.remove("dragover")));
songCard.addEventListener("drop", (e) => { e.preventDefault(); uploadSong(e.dataTransfer.files[0]); });

function drawWave() {
  const canvas = $("#waveCanvas");
  const song = state.song;
  if (!song) return;
  const ratio = window.devicePixelRatio || 1;
  const w = canvas.clientWidth, h = canvas.clientHeight;
  canvas.width = w * ratio;
  canvas.height = h * ratio;
  const ctx = canvas.getContext("2d");
  ctx.scale(ratio, ratio);
  const step = 3, bars = Math.floor(w / step);
  const a = state.start / song.duration, b = (state.start + state.length) / song.duration;
  for (let i = 0; i < bars; i++) {
    const from = Math.floor((i / bars) * song.peaks.length), to = Math.max(from + 1, Math.floor(((i + 1) / bars) * song.peaks.length));
    const level = Math.max(...song.peaks.slice(from, to));
    const height = Math.max(1.5, level * (h - 6));
    const at = (i + 0.5) / bars;
    ctx.fillStyle = at >= a && at <= b ? "rgba(246, 236, 220, 0.92)" : "rgba(255, 255, 255, 0.16)";
    ctx.beginPath();
    ctx.roundRect(i * step, (h - height) / 2, 1.8, height, 1);
    ctx.fill();
  }
  const sel = $("#sel");
  sel.style.left = `${a * 100}%`;
  sel.style.width = `${(b - a) * 100}%`;
  $("#selRange").textContent = `${clock(state.start)} – ${clock(state.start + state.length)}`;
  $("#selLength").textContent = `a ${Math.round(state.length)} s film`;
}

// Choosing the part of the song: drag on empty waveform to draw, drag the selection to move it, drag an edge to resize.
(() => {
  const wave = $("#wave");
  let drag = null;
  const timeAt = (e) => {
    const box = wave.getBoundingClientRect();
    return Math.min(Math.max((e.clientX - box.left) / box.width, 0), 1) * state.song.duration;
  };
  wave.addEventListener("pointerdown", (e) => {
    if (!state.song) return;
    wave.setPointerCapture(e.pointerId);
    const t = timeAt(e);
    const edge = e.target.dataset.edge;
    if (edge) drag = { mode: edge };
    else if (t >= state.start && t <= state.start + state.length) drag = { mode: "move", offset: t - state.start };
    else drag = { mode: "draw", anchor: t, moved: false };
  });
  wave.addEventListener("pointermove", (e) => {
    if (!drag) return;
    const t = timeAt(e), d = state.song.duration, least = Math.min(MIN_LENGTH, d);
    if (drag.mode === "move") {
      state.start = Math.min(Math.max(t - drag.offset, 0), d - state.length);
    } else if (drag.mode === "l") {
      const end = state.start + state.length;
      state.start = Math.min(Math.max(t, 0), end - least);
      state.length = end - state.start;
    } else if (drag.mode === "r") {
      state.length = Math.min(Math.max(t - state.start, least), d - state.start);
    } else {
      drag.moved = true;
      const lo = Math.min(drag.anchor, t), hi = Math.max(drag.anchor, t);
      state.start = Math.max(0, Math.min(lo, d - least));
      state.length = Math.min(Math.max(hi - lo, least), d - state.start);
    }
    drawWave();
  });
  const end = () => {
    if (drag && drag.mode === "draw" && !drag.moved) {
      // A click moves the selection there, keeping its length.
      state.start = Math.min(Math.max(drag.anchor - state.length / 2, 0), state.song.duration - state.length);
      drawWave();
    }
    if (drag && !$("#audio").paused) startPreview();
    drag = null;
  };
  wave.addEventListener("pointerup", end);
  wave.addEventListener("pointercancel", end);
})();

$("#whole").addEventListener("click", () => {
  if (!state.song) return;
  state.start = 0;
  state.length = state.song.duration;
  drawWave();
});

// Listening to the selected part
const audio = $("#audio");
let previewFrame;
function startPreview() {
  audio.currentTime = state.start;
  audio.play();
  $("#play").classList.add("playing");
  $("#playhead").classList.add("on");
  cancelAnimationFrame(previewFrame);
  const follow = () => {
    if (audio.currentTime >= state.start + state.length) { stopPreview(); return; }
    $("#playhead").style.left = `${(audio.currentTime / state.song.duration) * 100}%`;
    previewFrame = requestAnimationFrame(follow);
  };
  follow();
}
function stopPreview() {
  audio.pause();
  cancelAnimationFrame(previewFrame);
  $("#play").classList.remove("playing");
  $("#playhead").classList.remove("on");
}
$("#play").addEventListener("click", () => (audio.paused ? startPreview() : stopPreview()));
audio.addEventListener("ended", stopPreview);

// Style

document.querySelectorAll(".seg").forEach((group) => {
  group.addEventListener("click", (e) => {
    const button = e.target.closest("button");
    if (!button || button.disabled) return;
    group.querySelectorAll("button").forEach((b) => b.classList.toggle("on", b === button));
    state[group.dataset.name] = button.dataset.value;
    showHints();
    if (group.dataset.name === "show") showChoice();
  });
});

function showHints() {
  $("#transitionsHint").textContent = HINTS.transitions[state.transitions];
  $("#paceHint").textContent = HINTS.pace[state.pace];
  const chosen = state.moodFrom === "chosen";
  $("#moodChoice").classList.toggle("on", chosen);
  $("#moodValue").textContent = chosen ? moodWord(state.mood) : "";
  $("#moodHint").textContent = chosen
    ? "Sad picks darker, bluer shots. Happy picks lighter, yellower ones."
    : "Read from how bright the song sounds. That is only a loose guide, so choose it yourself if the film looks wrong.";
}

(() => {
  const input = $("#mood");
  const update = () => {
    state.mood = parseFloat(input.value);
    input.style.setProperty("--p", `${state.mood * 100}%`);
    showHints();
  };
  input.addEventListener("input", update);
  update();
})();

// The stage

function setScreen(mode) {
  $("#screen").dataset.state = mode;
  $("#barStatus").className = `bar-status ${mode === "empty" ? "" : mode}`;
}

function showProgress(job) {
  if ($("#screen").dataset.state !== "running") showView("film");
  setScreen("running");
  $("#shotBar").classList.remove("on");
  $("#caption").classList.remove("on");
  $("#strip").classList.remove("on");
  $("#energy").classList.remove("on");
  const title = $("#stageTitle");
  if (job.title !== title.textContent) {
    title.classList.add("swap");
    setTimeout(() => { title.textContent = job.title; title.classList.remove("swap"); }, 250);
  }
  $("#stageDetail").textContent = job.detail || "";
  const order = ["footage", "music", "shots", "render"];
  const now = order.indexOf(job.stage);
  document.querySelectorAll("#steps li").forEach((li, i) => {
    li.className = i < now ? "done" : i === now ? "now" : "";
  });
  startTicker(job.elapsed || 0);
  const go = $("#go");
  go.classList.add("running");
  go.querySelector(".go-label").textContent = "Stop";
}

function startTicker(elapsed) {
  const base = Date.now() - elapsed * 1000;
  clearInterval(state.ticker);
  const tick = () => {
    const seconds = (Date.now() - base) / 1000;
    $("#elapsed").textContent = clock(seconds);
    $("#barStatus .bar-text").textContent = `${$("#stageTitle").textContent} · ${clock(seconds)}`;
  };
  tick();
  state.ticker = setInterval(tick, 500);
}

// The song's energy over the film: a curve from calm (bottom) to energetic (top), with a dotted line
// where the song changes section. The strip of shots below shares its time axis.
function drawEnergy() {
  const energy = state.energy;
  const canvas = $("#energyCanvas");
  if (!energy || !energy.points.length) return;
  const ratio = window.devicePixelRatio || 1;
  const w = canvas.clientWidth, h = canvas.clientHeight;
  canvas.width = w * ratio;
  canvas.height = h * ratio;
  const ctx = canvas.getContext("2d");
  ctx.scale(ratio, ratio);
  const x = (t) => (t / energy.seconds) * w;
  const y = (a) => h - 3 - a * (h - 14);
  ctx.setLineDash([2, 3]);
  ctx.strokeStyle = "rgba(255, 255, 255, 0.28)";
  energy.sections.forEach((t) => { ctx.beginPath(); ctx.moveTo(x(t), 10); ctx.lineTo(x(t), h); ctx.stroke(); });
  ctx.setLineDash([]);
  // Each point is one beat; the curve is drawn over a bar at a time so single loud beats do not spike it.
  const smooth = energy.points.map((p, i) => {
    const near = energy.points.slice(Math.max(0, i - 2), i + 3);
    return [p[0], near.reduce((sum, q) => sum + q[1], 0) / near.length];
  });
  ctx.beginPath();
  smooth.forEach(([t, a], i) => (i ? ctx.lineTo(x(t), y(a)) : ctx.moveTo(x(t), y(a))));
  ctx.strokeStyle = "rgba(233, 184, 114, 0.95)";
  ctx.lineWidth = 1.6;
  ctx.stroke();
  ctx.lineTo(x(smooth[smooth.length - 1][0]), h);
  ctx.lineTo(x(smooth[0][0]), h);
  ctx.closePath();
  ctx.fillStyle = "rgba(233, 184, 114, 0.10)";
  ctx.fill();
}

// The film's shots in order, each as wide as it is long. Clicking one jumps the film to it and offers to
// leave its video out, which is how a shot that does not belong is replaced.
function showStrip(shots) {
  state.shots = [];
  state.used = new Map();
  let at = 0;
  $("#strip").innerHTML = shots.map((shot, i) => {
    state.shots.push({ ...shot, from: at, to: at + shot.seconds });
    at += shot.seconds;
    state.used.set(shot.clip, [...(state.used.get(shot.clip) || []), i + 1]);
    return `<button type="button" data-shot="${i}" style="flex:${shot.seconds};background-image:url(&quot;${shot.thumb}&quot;)"
                    title="Shot ${i + 1} · ${shot.seconds.toFixed(1)} s · click to jump here"></button>`;
  }).join("");
  $("#strip").classList.add("on");
  state.picked = null;
  $("#shotBar").classList.remove("on");
}

function pickShot(index) {
  const shot = state.shots[index];
  if (!shot) return;
  state.picked = index;
  document.querySelectorAll("#strip button").forEach((b, i) => b.classList.toggle("picked", i === index));
  const out = state.out.has(shot.clip);
  $("#shotText").textContent = `Shot ${index + 1} of ${state.shots.length}${shot.day ? ` · ${shot.day}` : ""} · ${shot.seconds.toFixed(1)} s`
    + ` · song energy ${Math.round((shot.energy || 0) * 100)}%`;
  $("#shotDrop").textContent = out ? "Put this video back" : "Leave this video out";
  $("#shotBar").classList.add("on");
}

// A film made before videos were left out or put back no longer matches the choice: offer to make it again.
function showRemake() {
  const changed = state.filmOut !== null && (state.filmOut.size !== state.out.size || [...state.out].some((id) => !state.filmOut.has(id)));
  $("#remake").hidden = !changed;
  document.querySelectorAll("#strip button").forEach((b, i) => {
    b.classList.toggle("dropped", Boolean(state.shots[i]) && state.out.has(state.shots[i].clip));
  });
  if (state.picked !== null && $("#shotBar").classList.contains("on")) pickShot(state.picked);
}

$("#strip").addEventListener("click", (e) => {
  const index = Number(e.target.dataset.shot);
  const shot = state.shots[index];
  if (!shot) return;
  $("#video").currentTime = shot.from + 0.01;
  $("#video").play().catch(() => {});
  pickShot(index);
});
$("#shotDrop").addEventListener("click", () => {
  const shot = state.shots[state.picked];
  if (!shot) return;
  if (state.out.has(shot.clip)) setOut([shot.clip], false);
  else leaveOut(shot.clip);
});
$("#remake").addEventListener("click", () => generate());
$("#video").addEventListener("timeupdate", () => {
  const t = $("#video").currentTime;
  document.querySelectorAll("#strip button").forEach((button, i) => {
    button.classList.toggle("now", t >= state.shots[i].from && t < state.shots[i].to);
  });
});

function finish(job) {
  clearInterval(state.ticker);
  clearInterval(state.polling);
  state.polling = null;
  const go = $("#go");
  go.classList.remove("running");
  go.querySelector(".go-label").textContent = "Make the film";

  if (job.state === "done") {
    state.takes += 1;
    const video = $("#video");
    video.poster = job.poster || "";
    video.src = job.video;
    video.load();
    setScreen("done");
    const m = job.meta || {};
    $("#meta").innerHTML = `<span class="title">Take ${state.takes}</span>`
      + `<span><b>${m.seconds} s</b></span><span>${plural(m.shots, "shot")} of ${m.shot_min === m.shot_max ? m.shot_min : `${m.shot_min} to ${m.shot_max}`} s</span>`
      + `<span>${m.transitions}</span><span>energy: ${energyWord(m.energy)}</span>`
      + `<span>mood: ${moodWord(m.mood)}${m.mood_chosen ? " (your choice)" : " (from the song)"}</span>`
      + (m.sections > 1 ? `<span>${m.sections} song sections</span>` : "")
      + (m.places && m.places.length > 1 ? `<span>${m.places.map(escapeHtml).join(" → ")}</span>`
        : m.parts > 1 ? `<span>${m.parts} parts of the trip</span>` : "")
      + `<span>made in ${clock(job.elapsed)}</span>`
      // The videos ran out before the film was full: say so, and what would make it longer.
      + (m.planned && m.planned - m.seconds > 1.5
        ? `<span class="short">Your videos ran out after ${Math.round(m.seconds)} s of the ${Math.round(m.planned)} s you asked for, so the film ends there. `
          + `${m.transitions === "Cuts" ? "More videos" : "More videos, or plain cuts,"} would make it longer.</span>` : "");
    $("#download").href = job.video;
    $("#download").download = `beatcut-${job.run}.mp4`;
    $("#caption").classList.add("on");
    showStrip(job.shots || []);
    if (state.filmOut === null) state.filmOut = new Set(state.out);  // a film found on reopening the page
    state.energy = job.energy || null;
    $("#energy").classList.toggle("on", Boolean(state.energy));
    drawEnergy();
    $("#barStatus .bar-text").textContent = "Film ready";
    if (state.folder) state.folder.clips.forEach((clip) => { clip.ready = true; });
    showChoice();
    showView("film");
    // A film the user has just asked for plays when it is ready. One found on opening the page does not:
    // a page that starts playing a song by itself is a nuisance.
    if (state.asked) video.play().catch(() => {});
    state.asked = false;
  } else if (job.state === "error") {
    setScreen("error");
    showView("film");
    $("#errorTitle").textContent = job.title;
    $("#errorDetail").textContent = job.detail;
    $("#barStatus .bar-text").textContent = "Couldn't make this one";
  } else {
    const has = Boolean($("#video").getAttribute("src"));
    setScreen(has ? "done" : "empty");
    $("#barStatus .bar-text").textContent = "Stopped";
    if (has) { $("#caption").classList.add("on"); $("#strip").classList.add("on"); $("#energy").classList.add("on"); }
  }
}

function poll() {
  clearInterval(state.polling);
  state.polling = setInterval(async () => {
    try {
      const job = await api("/api/job");
      if (job.state === "running") showProgress(job);
      else finish(job);
    } catch { /* the server may be busy; try again on the next tick */ }
  }, 700);
}

async function generate() {
  if ($("#go").classList.contains("running")) {
    await api("/api/stop", { method: "POST" });
    return;
  }
  if (!state.folder || !state.folder.clips.length) { toast("Choose the folder with your videos first."); showView("videos"); return; }
  if (!state.song) { toast("Choose a song first."); return; }
  if (state.folder.clips.length - state.out.size < 2) { toast("A film needs at least two videos. Put some back."); showView("videos"); return; }
  stopPreview();
  $("#video").pause();
  const whole = state.start === 0 && state.length >= state.song.duration - 0.05;
  try {
    const job = await api("/api/generate", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        folder: state.folder.path, skip: [...state.out], song: state.song.id,
        start: Math.round(state.start * 100) / 100, length: whole ? 0 : Math.round(state.length * 100) / 100,
        transitions: state.transitions, mood: state.moodFrom === "auto" ? "auto" : state.mood, pace: state.pace,
      }),
    });
    state.filmOut = new Set(state.out);
    state.asked = true;
    $("#remake").hidden = true;
    $("#stageTitle").textContent = job.title;
    showProgress(job);
    poll();
  } catch (error) {
    toast(error.message);
  }
}
$("#go").addEventListener("click", generate);
document.addEventListener("keydown", (e) => {
  if ((e.metaKey || e.ctrlKey) && e.key === "Enter") { e.preventDefault(); generate(); }
});

// Ambient light: the stage glows with the colors of whatever is on screen.

const ambient = $("#ambient");
const glow = ambient.getContext("2d");
ambient.width = 48;
ambient.height = 27;
function paintAmbient(source) {
  try {
    glow.drawImage(source, 0, 0, ambient.width, ambient.height);
    ambient.classList.add("on");
  } catch { /* the frame is not ready yet */ }
}
(() => {
  const video = $("#video");
  let last = 0;
  const loop = (time) => {
    if (!video.paused && !video.ended && time - last > 120) {
      paintAmbient(video);
      last = time;
    }
    requestAnimationFrame(loop);
  };
  requestAnimationFrame(loop);
  video.addEventListener("loadeddata", () => paintAmbient(video));
})();

// Start: reopen with the folder and song used last.

window.addEventListener("resize", () => { drawWave(); drawEnergy(); });
showHints();
showFootNote();
(async () => {
  try {
    const last = await api("/api/last");
    if (last.folder) showFolder(last.folder);
    if (last.song) showSong(last.song);
  } catch (error) {
    toast(error.message);
  }
  const job = await api("/api/job").catch(() => ({}));
  if (job.state === "running") { showProgress(job); poll(); }
  else if (job.state === "done") finish(job);
})();

// The shortcut hint on the main button: Command on a Mac, Ctrl elsewhere.
if (!/Mac|iPhone|iPad/.test(navigator.platform)) {
  const key = document.querySelector("#go kbd");
  if (key) key.textContent = "Ctrl ↵";
}
