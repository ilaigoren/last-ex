/* Runs: every recorded drive (real car, simulator, video overlay) with its video, charts and notes.
 *
 * Frame i of overlay.mp4 / original.mp4 is row i of the run's CSV, so the playhead is a frame index:
 * frame = floor(video time * fps). Seeking puts the video in the middle of a frame, (frame + 0.5) / fps, so
 * rounding can never land on the neighbour. Phone videos follow the run video: phone time = run video time + offset_s.
 */
import { $, $$, api, ask, css, el, fmt, fmtDate, fmtTime, put, toast } from "./ui.js";
import { drive } from "./cockpit.js";

const S = {
  runs: [], live: null, kpis: [], ffmpeg: true,
  filterText: "", filterTags: new Set(), compare: [],
  runId: null, detail: null, tel: null, fps: 25, rows: 0,
  frame: 0, hoverFrame: null, windowS: 0,
  src: "overlay.mp4", speed: 1,
  bands: { lost_lane: true, stop: true, full_lock: true, manual: true },
  eventKinds: { lost_lane: true, stop: true, full_lock: true, manual: false },
  phone: null, phoneLocked: true, offsetTimer: null,
  dirtyNotes: false, loadToken: 0, kind: "car", active: false,
};

const EVENT_INFO = {
  lost_lane: { label: "Lost lane", color: "--critical" },
  stop: { label: "Stop", color: "--warning" },
  full_lock: { label: "Full lock", color: "--lock" },
  manual: { label: "Manual", color: "--manual" },
};

const runUrl = (id, rest = "") => `/api/runs/${encodeURIComponent(id)}${rest}`;

/* ------------------------------------------------------------------ run list */
async function loadRuns() {
  const [data, extra] = await Promise.all([api("/api/runs"), api("/api/replays")]);
  S.runs = [...data.runs.map((r) => ({ ...r, kind: "car" })), ...extra.replays.filter((r) => r.status === "finished" || (r.kind === "sim" && r.status === "interrupted"))];
  S.live = data.live; S.kpis = data.kpis; S.ffmpeg = data.ffmpeg;
  $("#ffmpeg-state").textContent = data.ffmpeg ? "" : "ffmpeg not found: only H.264 MP4 videos will play";
  $("#runs-dir-label").textContent = data.runs_dir;
  S.compare = S.compare.filter((id) => S.runs.some((r) => r.run_id === id));
  renderLiveBanner(data);
  renderTagFilter();
  renderRunList();
  updateCompareButton();
}

function renderLiveBanner(data) {
  const live = data.live;
  $("#live-banner").hidden = !live;
  if (!live) return;
  $("#live-dir").textContent = live.live.dir;
  $("#live-when").textContent = `recorded ${fmtDate(live.live.recorded_at)} · ${live.live.files.join(", ")}`
    + (S.runs.some((r) => r.kind === "car") ? "" : " · the archive is empty");
}

function searchable(r) {
  const f = r.flags || {}, g = r.git || {};
  return [r.run_id, r.original_name, (r.sim || {}).track, r.notes, (r.tags || []).join(" "), Object.values(f).join(" "), g.short, g.commit,
    (r.resolved || {}).theme_summary, r.status].join(" ").toLowerCase();
}

function renderTagFilter() {
  const tags = new Map();
  for (const r of S.runs) if (r.kind === S.kind) for (const t of r.tags || []) tags.set(t.toLowerCase(), t);
  const box = $("#tag-filter"); box.replaceChildren();
  for (const [key, t] of [...tags].sort()) {
    box.append(el("button", {
      class: "chip" + (S.filterTags.has(key) ? " on" : ""), text: "#" + t, "aria-pressed": String(S.filterTags.has(key)),
      onclick: () => { S.filterTags.has(key) ? S.filterTags.delete(key) : S.filterTags.add(key); renderTagFilter(); renderRunList(); },
    }));
  }
}

function filteredRuns() {
  const words = S.filterText.toLowerCase().split(/\s+/).filter(Boolean);
  return S.runs.filter((r) => {
    if (r.kind !== S.kind) return false;
    const hay = searchable(r);
    if (!words.every((w) => hay.includes(w))) return false;
    const tags = new Set((r.tags || []).map((t) => t.toLowerCase()));
    return [...S.filterTags].every((t) => tags.has(t));
  });
}

/** Run ids start with their date: 2026-12-28_20-40-25_... */
const startedFromId = (id) => id.replace(/^(\d{4}-\d\d-\d\d)_(\d\d)-(\d\d)-(\d\d).*$/, "$1T$2:$3:$4");

function runCard(r, isLive = false) {
  const f = r.flags || {}, s = r.summary || {}, g = r.git || {}, car = r.kind === "car" || isLive;
  const theme = f.track_theme || (r.resolved || {}).track_theme || r.theme;
  const title = isLive ? "Unarchived session" : r.kind === "video" ? r.original_name : fmtDate(r.started_at || r.ended_at || startedFromId(r.run_id));
  const about = car ? [theme, f.max_throttle && `up to ${f.max_throttle}`, g.short && `commit ${g.short}`]
    : r.kind === "sim" ? !r.sim ? ["the recording was cut off"] : [r.sim.track, `${r.sim.laps} laps`, r.sim.off_track_events ? `${r.sim.off_track_events}× off the track` : "stayed on the track"]
    : [theme, fmtDate(r.started_at, false)];
  const bad = ["error", "interrupted"].includes(r.status);
  return el("li", {},
    el("a", { class: "run-card" + (S.runId === r.run_id ? " active" : ""), "data-id": r.run_id, href: `#/runs/${encodeURIComponent(r.run_id)}` },
      el("i", { class: `dot ${theme || "none"}`, "aria-hidden": "true" }), el("b", { class: "when", text: title, title }),
      el("span", { class: "line", text: about.filter(Boolean).join(" · ") || "settings unknown" }),
      el("span", { class: "line" }, `lane ${fmt(s.lane_found_pct)} %`, bad ? el("em", { class: "badge bad", text: r.status }) : null,
        (r.phone_videos || []).length ? el("em", { class: "badge", text: "phone video" }) : null, ...(r.tags || []).map((t) => el("em", { class: "badge", text: t }))),
      r.notes ? el("span", { class: "line note-line", text: r.notes.split("\n")[0] }) : null),
    isLive ? null : el("label", { class: "cmp", title: "Compare with another run" }, el("input", { type: "checkbox", checked: S.compare.includes(r.run_id), "aria-label": `Compare ${title}`,
      onchange: (e) => toggleCompare(r.run_id, e.target.checked) })));
}

function renderRunList() {
  const list = $("#run-list"), runs = filteredRuns(), all = S.runs.filter((r) => r.kind === S.kind).length;
  list.replaceChildren(...(S.live && S.kind === "car" ? [runCard(S.live, true)] : []), ...runs.map((r) => runCard(r)));
  $$("#run-kinds button").forEach((b) => { b.setAttribute("aria-pressed", String(b.dataset.kind === S.kind)); $("small", b).textContent = S.runs.filter((r) => r.kind === b.dataset.kind).length; });
  $("#run-count").textContent = runs.length === all ? "" : `${runs.length} of ${all} match`;
  $("#run-none").hidden = all > 0; $("#run-none").textContent = { car: "No recorded drives yet.", sim: "No simulator recordings yet. Drive in the simulator with recording on.", video: "No overlays yet. Upload a video on the Video overlay page." }[S.kind];
}

function toggleCompare(id, on) {
  S.compare = S.compare.filter((x) => x !== id);
  if (on) { S.compare.push(id); if (S.compare.length > 2) S.compare.shift(); }
  renderRunList(); updateCompareButton();
}
function updateCompareButton() {
  const b = $("#btn-compare");
  b.textContent = S.compare.length === 2 ? "Compare the two" : "Tick two runs to compare";
  b.disabled = S.compare.length !== 2;
}

/* ------------------------------------------------------------------ compare */
function openCompare() {
  const [a, b] = S.compare.map((id) => S.runs.find((r) => r.run_id === id));
  if (!a || !b) return;
  const t = $("#compare-table"); t.replaceChildren();
  t.append(el("thead", {}, el("tr", {}, el("th", { text: "" }), el("th", { text: "A · " + a.run_id }),
    el("th", { text: "B · " + b.run_id }), el("th", { text: "Δ (B − A)" }))));
  const body = el("tbody");
  const section = (name) => body.append(el("tr", { class: "section" }, el("td", { colspan: "4", text: name })));
  const flagRow = (label, va, vb) => body.append(el("tr", {}, el("td", { text: label }), el("td", { text: fmt(va) }),
    el("td", { text: fmt(vb) }), el("td", { text: String(va) === String(vb) ? "same" : "differs" })));
  section("Setup");
  const fa = a.flags || {}, fb = b.flags || {};
  for (const [k, label] of [["track_theme", "Theme"], ["max_throttle", "Max throttle"], ["min_throttle", "Min throttle"],
    ["steer_center_byte", "Steer center"], ["steer_left_byte", "Steer left"], ["steer_right_byte", "Steer right"],
    ["steer_throttle_boost", "Throttle boost"], ["pid", "PID file"]]) flagRow(label, fa[k], fb[k]);
  flagRow("Commit", (a.git || {}).short, (b.git || {}).short);
  flagRow("Dirty tree", (a.git || {}).dirty, (b.git || {}).dirty);
  section("KPIs");
  const sa = a.summary || {}, sb = b.summary || {};
  for (const k of S.kpis) {
    const va = sa[k.key], vb = sb[k.key];
    let delta = "n/a", cls = "";
    if (typeof va === "number" && typeof vb === "number") {
      const d = vb - va;
      delta = (d > 0 ? "+" : "") + fmt(Math.round(d * 100) / 100, 2) + (k.unit ? " " + k.unit : "");
      if (k.better && Math.abs(d) > 1e-9) {
        const good = Math.sign(d) === k.better;
        cls = good ? "better" : "worse"; delta += good ? "  ▲ better" : "  ▼ worse";
      }
    }
    body.append(el("tr", {}, el("td", { text: k.label + (k.unit ? ` (${k.unit})` : "") }),
      el("td", { class: "num", text: fmt(va, 2) }), el("td", { class: "num", text: fmt(vb, 2) }),
      el("td", { class: "num delta " + cls, text: delta })));
  }
  t.append(body);
  $("#compare-dialog").showModal();
}

/* ------------------------------------------------------------------ selecting a run */
async function selectRun(id, startFrame = 0) {
  if (S.dirtyNotes && S.runId && S.runId !== id && !await ask("Your notes are not saved. Leave them?", "Discard notes", "Keep editing")) {
    history.replaceState(null, "", `#/runs/${encodeURIComponent(S.runId)}`); return;
  }
  const token = ++S.loadToken;
  S.runId = id; S.dirtyNotes = false;
  const listed = S.runs.find((r) => r.run_id === id);
  if (listed && listed.kind !== S.kind) { S.kind = listed.kind; renderTagFilter(); renderRunList(); }
  $$(".run-card").forEach((c) => c.classList.toggle("active", c.dataset.id === id));
  let detail, tel;
  try {
    [detail, tel] = await Promise.all([api(runUrl(id)), api(runUrl(id, "/telemetry"))]);
  } catch (e) { toast(`Could not load ${id}: ${e.message}`, true); return; }
  if (token !== S.loadToken) return;
  S.detail = detail; S.tel = tel;
  S.fps = tel.fps || detail.fps || 25; S.rows = tel.rows;
  S.frame = Math.max(0, Math.min(startFrame, Math.max(0, S.rows - 1)));
  $("#empty-state").hidden = true; $("#run-view").hidden = false;
  if (matchMedia("(max-width: 900px)").matches) $(".run-main").scrollIntoView();  // the list is above it, not beside it
  renderHeader(); renderKpis(); renderDetails(); renderNotes(); renderEventFilter(); renderEvents();
  buildCharts();
  const videos = detail.videos;
  if (!videos.includes(S.src)) S.src = videos[0] || "overlay.mp4";
  $$("#src-toggle button").forEach((b) => { b.disabled = !videos.includes(b.dataset.src); b.classList.toggle("on", b.dataset.src === S.src); });
  renderPhoneSelect();
  tick(true);
  // Videos load in the background: the charts, events and readout work without them.
  loadMainVideo(S.src, frameTime(S.frame), false).then(() => tick(true)).catch((e) => showMsg("#main-msg", e.message));
  loadPhone((detail.meta.phone_videos || [])[0] || null).catch((e) => showMsg("#phone-msg", e.message));
}

function renderHeader() {
  const m = S.detail.meta, ro = S.detail.read_only;
  const kind = m.sim ? "sim" : m.replay ? "video" : "car";
  $("#run-title").textContent = ro ? "Unarchived session" : kind === "video" ? m.replay.original_name || m.run_id : fmtDate(m.started_at || m.ended_at);
  $("#run-delete").hidden = kind === "car"; $("#phone-panel").hidden = kind !== "car"; $(".players").classList.toggle("single", kind !== "car");
  $("#run-sub").textContent = `${ro ? "outputs/live" : m.run_id} · ${fmt(m.duration_s)} s · ${S.rows} frames @ ${fmt(S.fps, 3)} fps · ${S.detail.dir}`;
  const chips = $("#run-chips"); chips.replaceChildren();
  const f = m.flags || {};
  const add = (k, v) => { if (v !== undefined && v !== null && v !== "") chips.append(el("span", { class: "chip" }, el("span", { class: "k", text: k }), String(v))); };
  add("status", m.status);
  if (m.sim) { add("track", m.sim.track); add("laps", `${m.sim.laps} (${m.sim.clean_laps} clean)`); add("lap times", (m.sim.lap_times_s || []).map((t) => t.toFixed(1)).join(", ")); }
  add("theme", (m.resolved || {}).theme_summary || f.track_theme || (m.resolved || {}).track_theme);
  add("max throttle", f.max_throttle); add("min throttle", f.min_throttle);
  add("steer L/C/R", f.steer_left_byte ? `${f.steer_left_byte} / ${f.steer_center_byte} / ${f.steer_right_byte}` : null);
  add("boost", f.steer_throttle_boost); add("pid", f.pid); add("vision", f.vision_config);
  const g = m.git || {};
  add("commit", g.short ? g.short + (g.dirty ? " (dirty)" : "") : "unknown");
  if (m.inferred) { add("center seen", m.inferred.steering_byte_center_seen); add("throttle max seen", m.inferred.throttle_byte_max_seen); }
  $("#readonly-banner").hidden = !ro;
  $("#phone-upload-label").classList.toggle("disabled", ro);
  $("#phone-file").disabled = ro;
}

function renderKpis() {
  const s = S.tel.summary || {};
  const box = $("#kpis"); box.replaceChildren();
  const tile = (label, value, unit, note) => box.append(el("div", { class: "kpi" },
    el("div", { class: "label", text: label }),
    el("div", { class: "value" }, fmt(value), value !== null && value !== undefined && unit ? el("span", { class: "unit", text: unit }) : null),
    note ? el("div", { class: "note", text: note }) : null));
  tile("Lane found (AUTO)", s.lane_found_pct, "%", `all frames ${fmt(s.lane_found_pct_all)}%`);
  tile("Lost-lane events", s.lost_lane_events, "", `${fmt(s.lost_lane_frames)} frames`);
  tile("Stop events", s.stop_events, "", "speed 0 after moving");
  tile("Full lock (AUTO)", s.full_lock_pct, "%", `${fmt(s.full_lock_events)} segments`);
  tile("Vision median", s.vision_ms_median, "ms", null);
  tile("Vision p95", s.vision_ms_p95, "ms", s.vision_ms_p95 > 12 ? "⚠ over the 12 ms budget" : "budget 12 ms");
  tile("AUTO time", s.auto_duration_s, "s", `${fmt(s.auto_frames)} of ${fmt(s.frames)} frames`);
}

function renderDetails() {
  const m = S.detail.meta, dl = $("#details"); dl.replaceChildren();
  const add = (k, v) => { if (v !== undefined && v !== null && v !== "") dl.append(el("dt", { text: k }), el("dd", { text: typeof v === "object" ? JSON.stringify(v) : String(v) })); };
  add("Folder", S.detail.dir);
  add("Command", m.command);
  add("Started", m.started_at); add("Ended", m.ended_at);
  const g = m.git || {};
  add("Commit", g.commit ? `${g.commit} (${g.branch})` : "unknown");
  if (g.dirty) add("Changed files", (g.changed_files || []).join(", "));
  const r = m.resolved || {};
  add("Theme", r.theme_summary || r.track_theme);
  add("PID file", r.pid_file);
  if (r.pid_file_contents) add("PID override", r.pid_file_contents);
  if (r.pid_config) add("Resolved PID", r.pid_config);
  add("Telemetry", S.tel.source);
  add("Files", S.detail.files.map((f) => `${f.name} (${(f.size / 1e6).toFixed(1)} MB)`).join(", "));
  if (m.inferred) add("Inferred", m.inferred.note);
  if (m.imported_from) add("Imported from", m.imported_from);
}

/* ------------------------------------------------------------------ notes & tags */
function renderNotes() {
  const m = S.detail.meta, ro = S.detail.read_only;
  $("#notes").value = m.notes || ""; $("#tags-input").value = (m.tags || []).join(", ");
  for (const id of ["#notes", "#tags-input", "#btn-save"]) $(id).disabled = ro;
  $("#notes-state").textContent = ro ? "import the session to edit" : "";
}
async function saveNotes() {
  if (!S.runId || S.detail.read_only) return;
  const tags = $("#tags-input").value.split(",").map((t) => t.trim()).filter(Boolean);
  try {
    const res = await api(runUrl(S.runId, "/meta"), { method: "POST", json: { notes: $("#notes").value, tags } });
    S.detail.meta.notes = res.notes; S.detail.meta.tags = res.tags;
    $("#tags-input").value = res.tags.join(", ");
    const r = S.runs.find((x) => x.run_id === S.runId); if (r) { r.notes = res.notes; r.tags = res.tags; }
    S.dirtyNotes = false; $("#notes-state").textContent = "saved to run_meta.json";
    renderTagFilter(); renderRunList();
  } catch (e) { toast("Save failed: " + e.message, true); }
}

/* ------------------------------------------------------------------ video helpers */
const mainV = () => $("#v-main");
const phoneV = () => $("#v-phone");
const frameTime = (f) => (f + 0.5) / S.fps;
const timeFrame = (t) => Math.max(0, Math.min(S.rows - 1, Math.floor(t * S.fps + 1e-6)));

function showMsg(which, text) { const m = $(which); m.hidden = !text; m.textContent = text || ""; }

/** Resolve a browser-playable URL for a run video, transcoding first if needed. */
async function playableUrl(file, msgSel, statusSel) {
  const id = S.runId, token = S.loadToken;
  let st = await api(runUrl(id, `/media/${encodeURIComponent(file)}`));
  if (st.state === "needs_transcode") st = await api(runUrl(id, `/media/${encodeURIComponent(file)}/prepare`), { method: "POST" });
  while (st.state === "transcoding") {
    showMsg(msgSel, `Making a browser-playable copy of ${file} (${st.probe.codec || "?"} → H.264): ${Math.round((st.progress || 0) * 100)} %`);
    await new Promise((r) => setTimeout(r, 700));
    if (token !== S.loadToken) return null;
    st = await api(runUrl(id, `/media/${encodeURIComponent(file)}`));
  }
  if (st.state !== "ready") { showMsg(msgSel, `${file} cannot be played: ${st.error || st.state}`); return null; }
  if (statusSel) $(statusSel).textContent = st.transcoded ? `${file} · browser copy (source ${st.probe.codec})` : `${file} · ${st.probe.width || "?"}×${st.probe.height || "?"}`;
  showMsg(msgSel, "");
  return runUrl(id, `/video/${encodeURIComponent(file)}`);
}

function waitMeta(v, timeoutMs = 20000) {
  return new Promise((resolve) => {
    if (v.readyState >= 1) return resolve();
    let timer = null;
    const done = () => { clearTimeout(timer); v.removeEventListener("loadedmetadata", done); v.removeEventListener("error", done); resolve(); };
    v.addEventListener("loadedmetadata", done); v.addEventListener("error", done);
    timer = setTimeout(done, timeoutMs);
  });
}

async function loadMainVideo(file, atTime, play) {
  const v = mainV(), runAtStart = S.runId; v.pause();
  if (!S.detail.videos.includes(file)) {
    v.removeAttribute("src"); v.load();
    showMsg("#main-msg", "This run has no recorded video. The charts still work: click them, or use the arrow keys.");
    $("#main-status").textContent = ""; return;
  }
  showMsg("#main-msg", "Loading…");
  const url = await playableUrl(file, "#main-msg", "#main-status");
  if (!url) return;
  if (S.runId !== runAtStart) return;
  v.src = url; v.playbackRate = S.speed;
  await waitMeta(v);
  if (v.readyState < 1 && !v.error) { showMsg("#main-msg", `${file} is taking long to load…`); return; }
  if (v.error) { showMsg("#main-msg", `The browser cannot decode ${file}.`); return; }
  v.currentTime = atTime; v.playbackRate = S.speed;
  if (play) v.play().catch(() => {});
}

function hasMainVideo() { const v = mainV(); return !!v.currentSrc && !v.error && v.readyState >= 1; }
function currentTime() { return hasMainVideo() ? mainV().currentTime : frameTime(S.frame); }

function seekFrame(f, keepPlaying = false) {
  f = Math.max(0, Math.min(S.rows - 1, Math.round(f)));
  S.frame = f;
  const v = mainV();
  if (hasMainVideo()) {
    if (!keepPlaying) v.pause();
    v.currentTime = frameTime(f);
  }
  tick(true);
}
function step(n) { seekFrame(S.frame + n); }

function togglePlay() {
  const v = mainV();
  if (!hasMainVideo()) return toast("No video to play in this run");
  if (v.paused) { if (S.frame >= S.rows - 1) v.currentTime = frameTime(0); v.play().catch(() => {}); } else v.pause();
}

/* ------------------------------------------------------------------ phone video */
function renderPhoneSelect() {
  const sel = $("#phone-select"); sel.replaceChildren();
  const phones = S.detail.meta.phone_videos || [];
  for (const p of phones) sel.append(el("option", { value: p.file, text: `${p.file} · ${p.label || p.original_name || ""}` }));
  if (!phones.length) sel.append(el("option", { value: "", text: "no phone videos" }));
  sel.disabled = !phones.length;
  $("#phone-remove").disabled = !phones.length || S.detail.read_only;
  $("#sync-controls").hidden = !phones.length;
}

async function loadPhone(entry) {
  const v = phoneV(); v.pause();
  S.phone = entry; S.phoneLocked = true; v.controls = false;
  $("#sync-free").hidden = false; $("#sync-here").hidden = true;
  if (!entry) { v.removeAttribute("src"); v.load(); showMsg("#phone-msg", S.detail.read_only
    ? "Import this session to attach phone videos." : "No phone video attached. Upload a top-down clip to view it beside the run."); return; }
  $("#phone-select").value = entry.file;
  setOffsetUi(entry.offset_s || 0);
  showMsg("#phone-msg", "Loading…");
  const url = await playableUrl(entry.file, "#phone-msg", null);
  if (!url || S.phone !== entry) return;
  v.src = url; await waitMeta(v);
  if (v.error) { showMsg("#phone-msg", `The browser cannot decode ${entry.file}.`); return; }
  syncPhone(true);
}

function setOffsetUi(off) {
  const r = $("#offset-range");
  if (off < +r.min || off > +r.max) { const c = Math.round(off); r.min = c - 30; r.max = c + 30; }
  r.value = off; $("#offset-num").value = off.toFixed(2);
}

function setOffset(off, save = true) {
  if (!S.phone || !Number.isFinite(off)) return;
  off = Math.round(off * 1000) / 1000;
  S.phone.offset_s = off; setOffsetUi(off); syncPhone(true);
  if (!save || S.detail.read_only) return;
  $("#offset-state").textContent = "saving…";
  clearTimeout(S.offsetTimer);
  const entry = S.phone, id = S.runId;
  S.offsetTimer = setTimeout(async () => {
    try {
      await api(runUrl(id, `/phone/${encodeURIComponent(entry.file)}`), { method: "POST", json: { offset_s: entry.offset_s } });
      if (S.phone === entry) $("#offset-state").textContent = "saved";
    } catch (e) { $("#offset-state").textContent = ""; toast("Could not save offset: " + e.message, true); }
  }, 400);
}

function syncPhone(force = false) {
  const p = phoneV(), m = mainV();
  if (!S.phone || !S.phoneLocked || !p.currentSrc || p.readyState < 1) return;
  const target = currentTime() + (S.phone.offset_s || 0);
  const outside = target < 0 || (p.duration && target > p.duration);
  if (outside) {
    if (!p.paused) p.pause();
    showMsg("#phone-msg", target < 0 ? `Phone clip starts ${fmt(-target, 2)} s later` : "Phone clip has ended");
    return;
  }
  if (!$("#phone-msg").hidden && $("#phone-msg").textContent.startsWith("Phone clip")) showMsg("#phone-msg", "");
  p.playbackRate = m.playbackRate || S.speed;
  const playing = hasMainVideo() && !m.paused;
  if (!playing) {
    if (!p.paused) p.pause();
    if (force || Math.abs(p.currentTime - target) > 0.5 / S.fps) p.currentTime = target;
  } else {
    if (p.paused) { p.currentTime = target; p.play().catch(() => {}); }
    else if (Math.abs(p.currentTime - target) > 0.15) p.currentTime = target;
  }
}

async function uploadPhone(file) {
  if (!file || !S.runId || S.detail.read_only) return;
  const box = $("#upload-progress"), id = S.runId;
  box.hidden = false; $("progress", box).value = 0; $("span", box).textContent = `Uploading ${file.name}`;
  try {
    const res = await put(runUrl(id, `/phone?name=${encodeURIComponent(file.name)}`), file, (p) => { $("progress", box).value = p; });
    if (S.runId === id) { S.detail.meta.phone_videos = [...(S.detail.meta.phone_videos || []), res]; renderPhoneSelect(); await loadPhone(res); }
    loadRuns();
  } catch (e) { toast(`Upload failed: ${e.message}`, true); }
  box.hidden = true;
}

async function removePhone() {
  if (!S.phone || S.detail.read_only) return;
  if (!await ask(`Delete ${S.phone.file} from this run?`, "Delete")) return;
  try {
    await api(runUrl(S.runId, `/phone/${encodeURIComponent(S.phone.file)}`), { method: "DELETE" });
    S.detail.meta.phone_videos = S.detail.meta.phone_videos.filter((p) => p.file !== S.phone.file);
    renderPhoneSelect(); await loadPhone(S.detail.meta.phone_videos[0] || null); loadRuns();
  } catch (e) { toast("Remove failed: " + e.message, true); }
}

/* ------------------------------------------------------------------ events */
function renderEventFilter() {
  const box = $("#event-filter"); box.replaceChildren();
  const counts = {};
  for (const e of S.tel.events) counts[e.kind] = (counts[e.kind] || 0) + 1;
  for (const [kind, info] of Object.entries(EVENT_INFO)) {
    box.append(el("button", {
      class: "chip" + (S.eventKinds[kind] ? " on" : " off"), "aria-pressed": String(S.eventKinds[kind]),
      onclick: () => { S.eventKinds[kind] = !S.eventKinds[kind]; renderEventFilter(); renderEvents(); },
    }, el("span", { class: "swatch", style: `background:${css(info.color)}` }), `${info.label} (${counts[kind] || 0})`));
  }
}
function visibleEvents() { return S.tel.events.filter((e) => S.eventKinds[e.kind]); }
function eventLabel(e) { return EVENT_INFO[e.kind].label + (e.direction ? (e.direction === "L" ? " left" : " right") : ""); }
function renderEvents() {
  const body = $("#events-table tbody"); body.replaceChildren();
  const evs = visibleEvents();
  if (!evs.length) body.append(el("tr", {}, el("td", { colspan: "4", class: "muted", text: "No events of the selected kinds." })));
  for (const e of evs) {
    body.append(el("tr", { "data-start": e.start, "data-end": e.end, onclick: () => seekFrame(e.start) },
      el("td", {}, el("span", { class: "swatch", style: `background:${css(EVENT_INFO[e.kind].color)};margin-right:6px` }), eventLabel(e)),
      el("td", { text: `${e.start}–${e.end}` }), el("td", { text: fmtTime(frameTime(e.start)) }),
      el("td", { text: `${(e.frames / S.fps).toFixed(2)} s` })));
  }
}
function jumpEvent(dir) {
  const evs = visibleEvents().filter((e) => e.kind !== "manual" || S.eventKinds.manual);
  const target = dir > 0 ? evs.find((e) => e.start > S.frame) : [...evs].reverse().find((e) => e.start < S.frame);
  if (target) seekFrame(target.start); else toast(dir > 0 ? "No later event" : "No earlier event");
}

/* ------------------------------------------------------------------ charts */
const CHARTS = [
  { key: "wheel", title: "Steering wheel", unit: "%", min: 0, max: 100, ref: 50, refLabel: "straight", series: [["wheel", "wheel", "--series-1"]], axisNote: "0 = full left · 100 = full right" },
  { key: "offset", title: "Lane offset", unit: "", min: -1, max: 1, ref: 0, series: [["offset", "near offset", "--series-1"], ["lookahead", "lookahead", "--series-2"]], axisNote: "+ = lane to the right" },
  { key: "curvature", title: "Turn signal (curvature)", unit: "", min: -1, max: 1, ref: 0, series: [["curvature", "curvature", "--series-1"]], axisNote: "− left · + right" },
  { key: "speed", title: "Speed", unit: "%", min: 0, max: 100, series: [["speed", "speed", "--series-1"]] },
  { key: "vision_ms", title: "Vision time", unit: "ms", min: 0, max: null, ref: 12, refLabel: "12 ms budget", series: [["vision_ms", "vision", "--series-1"]] },
];
const GUTTER = 44, PAD_R = 10, PLOT_H = 92, AXIS_H = 18;
let charts = [];

function viewport() {
  if (!S.windowS || S.rows < 2) return [0, Math.max(1, S.rows - 1)];
  const half = Math.min(S.rows, Math.round(S.windowS * S.fps)) / 2;
  let a = S.frame - half, b = S.frame + half;
  if (a < 0) { b -= a; a = 0; }
  if (b > S.rows - 1) { a -= b - (S.rows - 1); b = S.rows - 1; a = Math.max(0, a); }
  return [a, Math.max(a + 1, b)];
}

function buildCharts() {
  const box = $("#charts"); box.replaceChildren(); charts = [];
  const cols = S.tel.columns;
  const legend = $("#band-legend"); legend.replaceChildren();
  for (const [kind, info] of Object.entries(EVENT_INFO)) {
    if (!S.tel.events.some((e) => e.kind === kind)) continue;
    legend.append(el("button", {
      class: "chip" + (S.bands[kind] ? " on" : " off"), title: "Show / hide this shading", "aria-pressed": String(S.bands[kind]),
      onclick: (ev) => { S.bands[kind] = !S.bands[kind]; ev.currentTarget.classList.toggle("on", S.bands[kind]); ev.currentTarget.classList.toggle("off", !S.bands[kind]); drawAll(true); },
    }, el("span", { class: "swatch", style: `background:${css(info.color)};opacity:.7` }), info.label + " (shaded)"));
  }
  const specs = CHARTS.filter((c) => c.series.some(([k]) => cols[k] && cols[k].some((v) => v !== null)));
  if (!specs.length) { box.append(el("p", { class: "muted", text: "This run has no telemetry (no diagnostics.csv / log.csv)." })); return; }
  specs.forEach((spec, i) => {
    const last = i === specs.length - 1;
    const title = el("div", { class: "chart-title" }, el("span", { class: "name", text: spec.title + (spec.unit ? ` (${spec.unit})` : "") }));
    if (spec.series.length > 1) for (const [, label, color] of spec.series) title.append(el("span", { class: "row small" }, el("span", { class: "swatch line", style: `background:${css(color)}` }), label));
    if (spec.axisNote) title.append(el("span", { class: "small muted", text: spec.axisNote }));
    const base = el("canvas"), over = el("canvas", { class: "overlay", tabindex: "-1" });
    const wrap = el("div", { class: "chart" }, title, el("div", { style: "position:relative" }, base, over));
    box.append(wrap);
    let max = spec.max;
    if (max === null) {
      const vals = cols[spec.key].filter((v) => v !== null).sort((a, b) => a - b);
      const p99 = vals.length ? vals[Math.floor(vals.length * 0.99)] : 10;
      max = Math.max(15, Math.ceil(p99 * 1.25 / 5) * 5);
    }
    const chart = { spec: { ...spec, max }, base, over, last, h: PLOT_H + (last ? AXIS_H : 0) + 8 };
    charts.push(chart);
    over.addEventListener("pointermove", (e) => onHover(chart, e));
    over.addEventListener("pointerleave", () => { S.hoverFrame = null; $("#tooltip").hidden = true; drawAll(false); });
    over.addEventListener("click", (e) => seekFrame(frameAt(chart, e)));
  });
  resizeCharts();
}

function resizeCharts() {
  const dpr = window.devicePixelRatio || 1;
  for (const c of charts) {
    const w = c.base.parentElement.clientWidth || 600;
    for (const cv of [c.base, c.over]) {
      cv.width = Math.round(w * dpr); cv.height = Math.round(c.h * dpr);
      cv.style.width = w + "px"; cv.style.height = c.h + "px";
    }
    c.w = w;
  }
  drawAll(true);
}

function frameAt(chart, e) {
  const r = chart.over.getBoundingClientRect();
  const [a, b] = viewport();
  const x = Math.max(0, Math.min(1, (e.clientX - r.left - GUTTER) / (chart.w - GUTTER - PAD_R)));
  return Math.round(a + x * (b - a));
}

let lastView = null;
function drawAll(force) {
  const view = viewport();
  const viewChanged = !lastView || view[0] !== lastView[0] || view[1] !== lastView[1];
  for (const c of charts) {
    if (force || viewChanged) drawBase(c, view);
    drawOverlay(c, view);
  }
  lastView = view;
}

function drawBase(c, [a, b]) {
  const dpr = window.devicePixelRatio || 1, ctx = c.base.getContext("2d");
  const { spec } = c, W = c.w, top = 4, H = PLOT_H, pw = W - GUTTER - PAD_R;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, W, c.h);
  const xOf = (f) => GUTTER + (f - a) / (b - a) * pw;
  const yOf = (v) => top + (1 - (Math.max(spec.min, Math.min(spec.max, v)) - spec.min) / (spec.max - spec.min)) * H;
  // event bands (behind everything)
  const alpha = parseFloat(css("--band-alpha")) || 0.2;
  for (const kind of ["manual", "full_lock", "stop", "lost_lane"]) {
    if (!S.bands[kind]) continue;
    ctx.fillStyle = css(EVENT_INFO[kind].color); ctx.globalAlpha = kind === "manual" ? alpha * 0.8 : alpha;
    for (const e of S.tel.events) {
      if (e.kind !== kind || e.end < a || e.start > b) continue;
      const x0 = Math.max(GUTTER, xOf(e.start - 0.5)), x1 = Math.min(GUTTER + pw, xOf(e.end + 0.5));
      ctx.fillRect(x0, top, Math.max(1, x1 - x0), H);
    }
  }
  ctx.globalAlpha = 1;
  // grid + y ticks
  ctx.font = "11px system-ui, sans-serif"; ctx.textBaseline = "middle"; ctx.textAlign = "right";
  const ticks = [spec.min, (spec.min + spec.max) / 2, spec.max];
  for (const t of ticks) {
    const y = Math.round(yOf(t)) + 0.5;
    ctx.strokeStyle = css("--grid"); ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(GUTTER, y); ctx.lineTo(GUTTER + pw, y); ctx.stroke();
    ctx.fillStyle = css("--ink-2"); ctx.fillText(fmt(t, Math.abs(t) < 10 && t % 1 ? 1 : 0), GUTTER - 6, y);
  }
  if (spec.ref !== undefined && spec.ref >= spec.min && spec.ref <= spec.max) {
    const y = Math.round(yOf(spec.ref)) + 0.5;
    ctx.strokeStyle = css("--axis"); ctx.setLineDash([4, 4]); ctx.beginPath(); ctx.moveTo(GUTTER, y); ctx.lineTo(GUTTER + pw, y); ctx.stroke(); ctx.setLineDash([]);
    if (spec.refLabel) { ctx.textAlign = "left"; ctx.fillStyle = css("--ink-2"); ctx.fillText(spec.refLabel, GUTTER + 4, y - 7); }
  }
  // series (min/max per pixel column when frames outnumber pixels)
  const cols = S.tel.columns;
  for (const [key, , color] of spec.series) {
    const vals = cols[key]; if (!vals) continue;
    ctx.strokeStyle = css(color); ctx.lineWidth = 2; ctx.lineJoin = "round"; ctx.beginPath();
    const fpp = (b - a) / pw;
    let pen = false;
    if (fpp <= 2) {
      for (let f = Math.max(0, Math.floor(a)); f <= Math.min(S.rows - 1, Math.ceil(b)); f++) {
        const v = vals[f];
        if (v === null) { pen = false; continue; }
        pen ? ctx.lineTo(xOf(f), yOf(v)) : ctx.moveTo(xOf(f), yOf(v)); pen = true;
      }
    } else {
      for (let px = 0; px < pw; px++) {
        const f0 = Math.floor(a + px * fpp), f1 = Math.min(S.rows - 1, Math.floor(a + (px + 1) * fpp));
        let lo = Infinity, hi = -Infinity;
        for (let f = f0; f <= f1; f++) { const v = vals[f]; if (v !== null) { if (v < lo) lo = v; if (v > hi) hi = v; } }
        if (lo === Infinity) { pen = false; continue; }
        const x = GUTTER + px + 0.5;
        pen ? ctx.lineTo(x, yOf(lo)) : ctx.moveTo(x, yOf(lo)); ctx.lineTo(x, yOf(hi)); pen = true;
      }
    }
    ctx.stroke();
  }
  // baseline + x axis (bottom chart only)
  ctx.strokeStyle = css("--axis"); ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(GUTTER, top + H + 0.5); ctx.lineTo(GUTTER + pw, top + H + 0.5); ctx.stroke();
  if (c.last) {
    ctx.fillStyle = css("--ink-2"); ctx.textAlign = "center"; ctx.textBaseline = "top";
    const span = (b - a) / S.fps, steps = [0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300];
    const stepS = steps.find((s) => span / s <= Math.max(2, pw / 90)) || 600;
    for (let t = Math.ceil(a / S.fps / stepS) * stepS; t <= b / S.fps; t += stepS) {
      const x = xOf(t * S.fps); ctx.fillText(fmtTime(t).replace(/^00:/, "") + "", x, top + H + 4);
    }
  }
}

function drawOverlay(c, [a, b]) {
  const dpr = window.devicePixelRatio || 1, ctx = c.over.getContext("2d");
  const W = c.w, top = 4, H = PLOT_H, pw = W - GUTTER - PAD_R;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, W, c.h);
  const xOf = (f) => GUTTER + (f - a) / (b - a) * pw;
  if (S.hoverFrame !== null && S.hoverFrame >= a && S.hoverFrame <= b) {
    ctx.strokeStyle = css("--ink-2"); ctx.lineWidth = 1; ctx.setLineDash([2, 3]);
    const x = Math.round(xOf(S.hoverFrame)) + 0.5; ctx.beginPath(); ctx.moveTo(x, top); ctx.lineTo(x, top + H); ctx.stroke(); ctx.setLineDash([]);
  }
  if (S.frame >= a && S.frame <= b) {
    const x = Math.round(xOf(S.frame)) + 0.5;
    ctx.strokeStyle = css("--ink"); ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(x, top); ctx.lineTo(x, top + H); ctx.stroke();
    const spec = c.spec;
    for (const [key, , color] of spec.series) {
      const v = (S.tel.columns[key] || [])[S.frame]; if (v === null || v === undefined) continue;
      const y = top + (1 - (Math.max(spec.min, Math.min(spec.max, v)) - spec.min) / (spec.max - spec.min)) * H;
      ctx.fillStyle = css(color); ctx.strokeStyle = css("--surface"); ctx.lineWidth = 2;
      ctx.beginPath(); ctx.arc(x, y, 4, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
    }
  }
}

function eventsAt(f) { return S.tel.events.filter((e) => f >= e.start && f <= e.end); }

function onHover(chart, e) {
  const f = frameAt(chart, e); S.hoverFrame = f; drawAll(false);
  const tip = $("#tooltip"); tip.replaceChildren();
  tip.append(el("div", { class: "t-head", text: `frame ${f} · ${fmtTime(frameTime(f))} — click to seek` }));
  for (const [key, label, color] of chart.spec.series) {
    const v = (S.tel.columns[key] || [])[f];
    tip.append(el("div", { class: "t-row" }, el("span", { class: "swatch line", style: `background:${css(color)}` }),
      el("strong", { text: fmt(v, key === "vision_ms" ? 2 : 3) + (chart.spec.unit ? " " + chart.spec.unit : "") }), el("span", { text: label })));
  }
  const mode = S.tel.mode ? S.tel.mode[f] : null;
  if (mode) tip.append(el("div", { class: "t-row" }, el("span", { text: `mode ${mode}` })));
  for (const ev of eventsAt(f)) tip.append(el("div", { class: "t-row" }, el("span", { class: "swatch", style: `background:${css(EVENT_INFO[ev.kind].color)}` }), el("span", { text: eventLabel(ev) })));
  const card = $(".charts-card").getBoundingClientRect();
  tip.hidden = false;
  const x = e.clientX - card.left + 14, y = e.clientY - card.top + 12;
  tip.style.left = Math.min(x, card.width - tip.offsetWidth - 6) + "px"; tip.style.top = y + "px";
}

/* ------------------------------------------------------------------ playhead readout */
const READOUT = [["mode", "Mode"], ["found", "Lane found"], ["confidence", "Confidence"], ["offset", "Near offset"],
  ["lookahead", "Lookahead"], ["curvature", "Curvature"], ["wheel", "Wheel %"], ["speed", "Speed %"],
  ["steering_byte", "Steering byte"], ["throttle_byte", "Throttle byte"], ["vision_ms", "Vision ms"],
  ["pc_latency_ms", "PC latency ms"], ["frame_age_ms", "Frame age ms"], ["time", "CSV time s"]];
function renderReadout() {
  const t = $("#readout"); t.replaceChildren();
  const f = S.frame, cols = S.tel.columns;
  const row = (k, v) => t.append(el("tr", {}, el("td", { text: k }), el("td", { text: v })));
  row("Frame", `${f} / ${Math.max(0, S.rows - 1)}`);
  row("Video time", fmtTime(currentTime()));
  for (const [key, label] of READOUT) {
    let v;
    if (key === "mode") { if (!S.tel.mode) continue; v = S.tel.mode[f]; }
    else { if (!cols[key]) continue; v = cols[key][f]; }
    if (key === "found") v = v === null ? "n/a" : v >= 0.5 ? "yes" : "NO";
    else if (key.endsWith("_byte")) v = v === null || v === undefined ? "n/a" : "0x" + v.toString(16).padStart(2, "0");
    else if (typeof v === "number") v = fmt(v, key.endsWith("ms") ? 2 : 3);
    row(label, v ?? "n/a");
  }
  const evs = eventsAt(f).map(eventLabel);
  row("Events", evs.length ? evs.join(", ") : "none");
  if (S.phone) row("Phone time", fmtTime(currentTime() + (S.phone.offset_s || 0)));
}

/* ------------------------------------------------------------------ the frame loop */
let lastFrameShown = -1, lastPaused = null;
function tick(force = false) {
  if (!S.tel || !S.active) return;
  const v = mainV();
  if (hasMainVideo()) S.frame = timeFrame(v.currentTime);
  const paused = !hasMainVideo() || v.paused;
  if (force || S.frame !== lastFrameShown) {
    drawAll(false);
    $("#clock").textContent = `${fmtTime(currentTime())}  ·  frame ${S.frame} / ${Math.max(0, S.rows - 1)}`;
    renderReadout();
    $$("#events-table tbody tr").forEach((r) => r.classList.toggle("current", S.frame >= +r.dataset.start && S.frame <= +r.dataset.end));
    lastFrameShown = S.frame;
  }
  if (paused !== lastPaused) { $("#btn-play").textContent = paused ? "Play" : "Pause"; $("#btn-play").setAttribute("aria-label", paused ? "Play" : "Pause"); lastPaused = paused; }
  syncPhone(force);
}
function loop() { tick(false); requestAnimationFrame(loop); }

/* ------------------------------------------------------------------ wiring */
function wire() {
  $("#search").addEventListener("input", (e) => { S.filterText = e.target.value; renderRunList(); });
  $$("#run-kinds button").forEach((b) => b.addEventListener("click", () => { S.kind = b.dataset.kind; S.filterTags.clear(); renderTagFilter(); renderRunList(); }));
  $("#run-delete").addEventListener("click", deleteRun);
  $("#btn-compare").addEventListener("click", openCompare);
  $("#compare-close").addEventListener("click", () => $("#compare-dialog").close());
  const doImport = async () => {
    try {
      const res = await api("/api/import-live", { method: "POST", json: {} });
      toast(`Imported as ${res.run_id}`); await loadRuns(); location.hash = `#/runs/${encodeURIComponent(res.run_id)}`;
    } catch (e) { toast("Import failed: " + e.message, true); }
  };
  $("#btn-live-import").addEventListener("click", doImport);
  $("#btn-import-here").addEventListener("click", doImport);
  $("#btn-copy").addEventListener("click", copySummary);
  $("#btn-save").addEventListener("click", saveNotes);
  for (const id of ["#notes", "#tags-input"]) $(id).addEventListener("input", () => { S.dirtyNotes = true; $("#notes-state").textContent = "unsaved changes"; });
  $("#notes").addEventListener("keydown", (e) => { if ((e.ctrlKey || e.metaKey) && e.key === "s") { e.preventDefault(); saveNotes(); } });

  $$("#src-toggle button").forEach((b) => b.addEventListener("click", async () => {
    if (b.dataset.src === S.src || b.disabled) return;
    const v = mainV(), t = currentTime(), playing = hasMainVideo() && !v.paused;
    S.src = b.dataset.src;
    $$("#src-toggle button").forEach((x) => x.classList.toggle("on", x === b));
    await loadMainVideo(S.src, t, playing);
  }));
  $$("#speed-seg button").forEach((b) => b.addEventListener("click", () => {
    S.speed = +b.dataset.speed; mainV().playbackRate = S.speed; phoneV().playbackRate = S.speed;
    $$("#speed-seg button").forEach((x) => x.classList.toggle("on", x === b));
  }));
  $$("#window-seg button").forEach((b) => b.addEventListener("click", () => {
    S.windowS = +b.dataset.window; $$("#window-seg button").forEach((x) => x.classList.toggle("on", x === b)); drawAll(true);
  }));
  $("#btn-play").addEventListener("click", togglePlay);
  $("#btn-back").addEventListener("click", (e) => step(e.shiftKey ? -10 : -1));
  $("#btn-fwd").addEventListener("click", (e) => step(e.shiftKey ? 10 : 1));
  $("#btn-prev-ev").addEventListener("click", () => jumpEvent(-1));
  $("#btn-next-ev").addEventListener("click", () => jumpEvent(1));
  mainV().addEventListener("click", togglePlay);
  mainV().addEventListener("seeked", () => tick(true));
  mainV().addEventListener("ended", () => tick(true));

  $("#phone-select").addEventListener("change", (e) => loadPhone((S.detail.meta.phone_videos || []).find((p) => p.file === e.target.value) || null));
  $("#phone-file").addEventListener("change", (e) => { uploadPhone(e.target.files[0]); e.target.value = ""; });
  $("#phone-remove").addEventListener("click", removePhone);
  $("#offset-range").addEventListener("input", (e) => setOffset(+e.target.value));
  $("#offset-num").addEventListener("change", (e) => setOffset(+e.target.value));
  $$("[data-nudge]").forEach((b) => b.addEventListener("click", () => {
    if (!S.phone) return;
    const n = b.dataset.nudge, d = n === "frame" ? 1 / S.fps : n === "-frame" ? -1 / S.fps : +n;
    setOffset((S.phone.offset_s || 0) + d);
  }));
  $("#sync-free").addEventListener("click", () => {
    if (!S.phone) return;
    S.phoneLocked = false; mainV().pause(); phoneV().controls = true;
    $("#sync-free").hidden = true; $("#sync-here").hidden = false;
    toast("Scrub the phone video to the same moment as the run video, then press “Set offset here”");
  });
  $("#sync-here").addEventListener("click", () => {
    const p = phoneV(); p.pause(); p.controls = false;
    S.phoneLocked = true; $("#sync-free").hidden = false; $("#sync-here").hidden = true;
    setOffset(p.currentTime - currentTime());
  });

  document.addEventListener("keydown", (e) => {
    if (!S.tel || !S.active || drive.live || (e.target instanceof Element && e.target.closest("input, textarea, select, dialog, [contenteditable]"))) return;
    if (e.key === "ArrowLeft") { e.preventDefault(); step(e.shiftKey ? -10 : -1); }
    else if (e.key === "ArrowRight") { e.preventDefault(); step(e.shiftKey ? 10 : 1); }
    else if (e.key === " ") { e.preventDefault(); togglePlay(); }
    else if (e.key === "[") jumpEvent(-1);
    else if (e.key === "]") jumpEvent(1);
  });
  window.addEventListener("resize", () => { if (!S.active) return; clearTimeout(wire._r); wire._r = setTimeout(resizeCharts, 100); });
  window.addEventListener("beforeunload", (e) => { if (S.dirtyNotes) { e.preventDefault(); e.returnValue = ""; } });
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => { if (S.tel) { renderEventFilter(); renderEvents(); buildCharts(); } });
}

async function copySummary() {
  if (!S.runId) return;
  try {
    const md = await api(runUrl(S.runId, "/summary.md"));
    try { await navigator.clipboard.writeText(md); }
    catch (_) {
      const ta = el("textarea", { style: "position:fixed;opacity:0" }); ta.value = md; document.body.append(ta);
      ta.select(); document.execCommand("copy"); ta.remove();
    }
    toast("Analysis summary copied as Markdown");
  } catch (e) { toast("Copy failed: " + e.message, true); }
}

async function deleteRun() {
  const id = S.runId;
  if (!id || !await ask("Delete this recording, its videos and its measurements?", "Delete")) return;
  letGo(); S.runId = null; S.tel = null; $("#run-view").hidden = true; $("#empty-state").hidden = false;
  try { await api(`/api/replays/${encodeURIComponent(id)}`, { method: "DELETE" }); } catch (e) { toast(`Not deleted: ${e.message}`, true); }
  history.replaceState(null, "", "#/runs"); await loadRuns();
}
/** Close the video files: Windows cannot delete an open file. */
function letGo() { for (const v of [mainV(), phoneV()]) { v.pause(); v.removeAttribute("src"); v.load(); } }

export const runs = {
  init() {
    wire(); requestAnimationFrame(loop);
    window.addEventListener("hashchange", () => { if (!location.hash.startsWith("#/runs")) { S.active = false; mainV().pause(); phoneV().pause(); } });
  },
  async shown(id) {
    S.active = true;
    try { await loadRuns(); } catch (e) { toast(`Could not read the runs: ${e.message}`, true); return; }
    if (id && id !== S.runId) await selectRun(id);
    else if (S.tel) { resizeCharts(); tick(true); }
  },
};
