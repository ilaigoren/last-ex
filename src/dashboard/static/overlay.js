/* Video overlay: upload a clip and watch the lane line being drawn on it. */
import { $, $$, api, ask, el, fmt, fmtDate, put, toast } from "./ui.js";
import { LaneStrip, Screen, Trace } from "./instruments.js";
import { Link } from "./link.js";

const STATUS = { queued: "Waiting", running: "Drawing", error: "Failed", interrupted: "Interrupted", finished: "Done" };
let screen, strip, steer, pace, file = null, xhr = null, jobs = [], watching = null, link = null, timer = null, visible = false, lastFrame = 0;

function pick(f) {
  file = f || null;
  $("#ov-name").textContent = f ? f.name : "Choose a video, or drop it here";
  $("#ov-size").textContent = f ? `${(f.size / 1e6).toFixed(1)} MB` : "MP4, MOV, M4V, WebM, MKV or AVI, filmed from the car's height";
  $("#ov-start").disabled = !f || !!xhr; $("#ov-error").hidden = true;
}
async function upload() {
  if (!file || xhr) return;
  const box = $("#ov-progress"), q = new URLSearchParams({ name: file.name, theme: $("#ov-theme").value, camera: $("#ov-camera").value, pace: $("#ov-pace-start").value });
  box.hidden = false; $("progress", box).value = 0; $("#ov-start").disabled = true; $("#ov-error").hidden = true;
  try {
    const job = await put(`/api/replays?${q}`, file, (p) => { $("progress", box).value = p; $("span", box).textContent = `Uploading, ${Math.round(p * 100)} %`; }, (x) => { xhr = x; });
    pick(null); await load(); watch(job.run_id);
  } catch (e) { $("#ov-error").textContent = `The upload failed: ${e.message}`; $("#ov-error").hidden = false; }
  xhr = null; box.hidden = true; $("#ov-start").disabled = !file;
}

export async function load() {
  clearTimeout(timer);
  try { jobs = (await api("/api/replays")).replays.filter((r) => r.kind === "video"); } catch (_) { timer = setTimeout(load, 3000); return; }
  render();
  const busy = jobs.some((j) => j.status === "queued" || j.status === "running");
  const mine = jobs.find((j) => j.run_id === watching);
  if (mine && mine.status !== "queued" && mine.status !== "running") finished(mine);
  if (busy) timer = setTimeout(load, 800);
}
function render() {
  $("#ov-empty-list").hidden = jobs.length > 0;
  $("#ov-list").replaceChildren(...jobs.map((j) => {
    const busy = j.status === "queued" || j.status === "running", s = j.summary || {};
    const name = j.status === "finished" ? el("a", { href: `#/runs/${encodeURIComponent(j.run_id)}`, text: j.original_name })
      : busy ? el("button", { class: "link", text: j.original_name, onclick: () => watch(j.run_id) }) : el("span", { text: j.original_name });
    return el("li", { class: j.run_id === watching ? "current" : "" }, el("div", { class: "job-name" }, name),
      el("div", { class: "job-line" }, busy ? el("progress", { max: 1, value: j.progress }) : null,
        el("span", { class: j.status === "error" ? "bad" : "", text: j.on_hold ? "Waits while the car drives" : j.status === "finished" ? `Lane found in ${fmt(s.lane_found_pct)} % of ${fmt(s.frames)} frames` : j.error || STATUS[j.status] })),
      el("div", { class: "job-line" }, el("small", { text: fmtDate(j.started_at, false) }), el("button", { class: "link", text: busy ? "Cancel" : "Delete", "aria-label": `${busy ? "Cancel" : "Delete"} ${j.original_name}`, onclick: () => remove(j, busy) })));
  }));
}
async function remove(j, busy) {
  if (!busy && !await ask(`Delete the overlay of ${j.original_name}? Its video and measurements are deleted too.`, "Delete")) return;
  if (watching === j.run_id) unwatch();
  try { await api(`/api/replays/${encodeURIComponent(j.run_id)}`, { method: "DELETE" }); } catch (e) { toast(`Not deleted: ${e.message}`, true); }
  load();
}

function unwatch() { if (link) link.close(); link = null; watching = null; $("#ov-live").hidden = true; $("#ov-idle").hidden = false; }
function watch(id) {
  if (watching === id && link) return;
  if (link) link.close();
  watching = id; lastFrame = 0; steer.clear(); pace.clear(); screen.clear();
  $("#ov-live").hidden = false; $("#ov-idle").hidden = true; $("#ov-done").hidden = true; $("#ov-controls").hidden = false;
  const job = jobs.find((j) => j.run_id === id); $("#ov-title").textContent = job ? job.original_name : "";
  screen.say(el("b", { text: "Waiting for its turn" }));
  link = new Link(`/ws/replays/${encodeURIComponent(id)}`, { onMessage: update, onFrame: (p) => { screen.show(p); screen.say(); } });
  render();
}
function update(m) {
  const s = m.state;
  if (!s) { screen.say(el("b", { text: m.session ? "Opening the video" : "Waiting for its turn" })); return; }
  $$("#ov-paces button").forEach((b) => b.setAttribute("aria-pressed", String(+b.dataset.pace === s.pace)));
  const paused = s.paused.includes("page"); $("#ov-pause").textContent = paused ? "Continue" : "Pause"; $("#ov-pause").dataset.on = paused ? "1" : "";
  if (s.total) { $("#ov-bar").value = s.frame / s.total; $("#ov-count").textContent = `Frame ${s.frame} of ${s.total}` + (s.paused.includes("car") ? ", waiting while the car drives" : ""); }
  if (s.lane && s.frame !== lastFrame) { lastFrame = s.frame; strip.update(s.lane); steer.add(s.lane.wheel); pace.add(s.lane.speed); }
}
function finished(j) {
  if (!link) return;
  link.close(); link = null; render();
  const done = $("#ov-done"); done.hidden = false; $("#ov-controls").hidden = true; done.className = "notice" + (j.status === "finished" ? "" : " bad");
  const s = j.summary || {};
  done.replaceChildren(el("div", {}, el("b", { text: j.status === "finished" ? "The replay is ready" : "This video could not be processed" }),
    el("span", { text: j.status === "finished" ? `Lane found in ${fmt(s.lane_found_pct)} % of ${fmt(s.frames)} frames.` : j.error || j.status })),
  j.status === "finished" ? el("a", { class: "button primary", href: `#/runs/${encodeURIComponent(j.run_id)}`, text: "Open the replay" }) : "");
  if (screen.blank) screen.say(el("b", { text: j.status === "finished" ? "Done" : "No picture" }));
}

export const overlay = {
  init() {
    screen = new Screen(); strip = new LaneStrip();
    steer = new Trace("Steering it would use", { mid: 50 }); pace = new Trace("Speed it would use", { color: "--series-2" });
    $("#ov-screen").append(screen.node, strip.node, el("div", { class: "traces" }, steer.node, pace.node));
    $("#ov-file").addEventListener("change", (e) => { if (e.target.files[0]) pick(e.target.files[0]); e.target.value = ""; });
    $("#ov-start").addEventListener("click", upload);
    const zone = $("#page-overlay");
    for (const t of ["dragover", "dragleave", "drop"]) zone.addEventListener(t, (e) => { e.preventDefault(); $("#ov-drop").classList.toggle("over", t === "dragover"); if (t === "drop" && e.dataTransfer.files[0]) pick(e.dataTransfer.files[0]); });
    $$("#ov-paces button").forEach((b) => b.addEventListener("click", () => link && link.send({ t: "pace", pace: +b.dataset.pace })));
    $("#ov-pause").addEventListener("click", (e) => link && link.send({ t: "pause", on: !e.currentTarget.dataset.on }));
    $("#ov-new").addEventListener("click", () => { unwatch(); render(); });
    pick(null);
  },
  async shown() { visible = true; await load(); const running = jobs.find((j) => j.status === "running"); if (running && !watching) watch(running.run_id); },
};
