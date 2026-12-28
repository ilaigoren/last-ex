/* The simulator: pick a track, pick colours, drive. Colours change while it runs. */
import { $, api, el, fmt, toast } from "./ui.js";
import { CockpitView, drive, endSession, startSession } from "./cockpit.js";
import { TrackMap } from "./instruments.js";

const PARTS = [["road", "Road"], ["line", "Lines"], ["ground", "Ground"], ["patch", "Patches"], ["kerb", "Kerbs"], ["floor", "Floor"], ["wall", "Wall"]];
let setup, view, track, big, small, colors, paletteId, sees = false, thumbs = [], lastEnded = null, sendTimer = null;

const store = { get() { try { return JSON.parse(localStorage.getItem("sim-colours-2")) || {}; } catch (_) { return {}; } }, set() { try { localStorage.setItem("sim-colours-2", JSON.stringify({ id: paletteId, colors, sees })); } catch (_) { /* private window */ } } };

function paintMaps() { thumbs.forEach(([map, t]) => map.set(t, colors)); big.set(track, colors); small.set(drive.live && drive.is("sim") ? drive.session.about.outline : track, colors); }

function changed() {
  store.set(); renderColours(); paintMaps();
  clearTimeout(sendTimer);  // a colour picker fires on every mouse move
  sendTimer = setTimeout(() => { if (drive.live && drive.is("sim")) drive.send({ t: "colours", palette: colors, camera_sees: sees }); }, 60);
}
function renderColours() {
  $("#sim-palettes").replaceChildren(...setup.palettes.map((p) => el("button", { class: "palette", "aria-pressed": String(p.id === paletteId), onclick: () => { paletteId = p.id; colors = { ...p.colors }; changed(); } },
    el("i", { "aria-hidden": "true", style: `background:linear-gradient(90deg, ${p.colors.ground} 0 22%, ${p.colors.line} 22% 27%, ${p.colors.road} 27% 47%, ${p.colors.line} 47% 53%, ${p.colors.road} 53% 73%, ${p.colors.line} 73% 78%, ${p.colors.ground} 78%)` }), p.label)));
  for (const [part] of PARTS) { const i = $(`#colour-${part}`); if (i.value !== colors[part]) i.value = colors[part]; }
  $("#sim-sees").checked = sees;
}

function renderTracks() {
  thumbs = [];
  $("#sim-tracks").replaceChildren(...setup.tracks.map((t) => {
    const map = new TrackMap();
    const b = el("button", { class: "track-choice", "aria-pressed": String(t.id === track.id || t.track === track.track), onclick: () => { track = t; renderTracks(); paintMaps(); } }, map.node, el("span", { text: t.label }));
    thumbs.push([map, t]); requestAnimationFrame(() => map.set(t, colors));
    return b;
  }), el("button", { class: "track-choice shuffle", "aria-pressed": String(track.track.startsWith("random")), onclick: shuffle }, el("span", { class: "dice", text: "?" }), el("span", { text: "New random track" })));
}
async function shuffle() {
  try { track = await api(`/api/track?name=random:${Math.floor(Math.random() * 9999) + 1}`); renderTracks(); paintMaps(); } catch (e) { toast(e.message, true); }
}

async function start() {
  $("#sim-start").disabled = true;
  try {
    await startSession("sim", { track: track.track, noise: +$("#sim-noise").value, duration: +$("#sim-duration").value, record: $("#sim-record").checked, palette: colors, camera_sees: sees });
  } catch (e) { toast(e.message, true); }
  $("#sim-start").disabled = false;
}

function race(s) {
  const row = (k, v, bad) => [el("dt", { text: k }), el("dd", { class: bad ? "bad" : "", text: v })];
  $("#sim-race").replaceChildren(...[row("Laps", `${s.laps}` + (s.laps ? ` (${s.clean} clean)` : "")), row("This lap", `${Math.round(s.progress * 100)} %`),
    row("Best lap", s.best ? `${fmt(s.best, 2)} s` : "none yet"), row("Last laps", s.lap_times.slice(-3).map((t) => t.toFixed(1)).join(", ") || "none yet"),
    row("Off the track", `${s.off_events} times`, s.off), row("Speed", `${s.mps.toFixed(2)} m/s`), row("Race time", `${s.time.toFixed(0)} s`)].flat());
  $("#sim-pause").textContent = s.paused ? "Continue" : "Pause"; $("#sim-pause").dataset.on = s.paused ? "1" : "";
}

function update(m) {
  const on = drive.live && drive.is("sim"), wasOn = !$("#sim-cockpit").hidden;
  $("#sim-setup").hidden = on; $("#sim-cockpit").hidden = !on;
  $("#sim-busy").hidden = !(drive.live && !drive.is("sim"));
  if (on !== wasOn) { place(on); if (!on) big.move(null); }
  if (m.session && drive.is("sim") && m.session.phase === "ended" && lastEnded !== m.session.id) { lastEnded = m.session.id; ended(m.session); }
  if (!on) return;
  view.update(m);
  if (view.screen.blank) view.screen.say(el("b", { text: "Starting the simulator" })); else view.screen.say();
  if (m.state && m.state.sim) { small.move(m.state.sim); race(m.state.sim); }
  for (const id of ["#sim-pause", "#sim-restart"]) $(id).disabled = !drive.driver || m.session.phase !== "running" || !m.state;
}
/** The colour panel stays in reach before and during a drive. */
function place(on) { $(on ? "#sim-colours-live" : "#sim-colours-setup").append($("#sim-colours")); requestAnimationFrame(paintMaps); }

function ended(s) {
  const box = $("#sim-last"); box.hidden = false; box.className = "notice" + (s.error ? " bad" : "");
  box.replaceChildren(el("div", {}, el("b", { text: s.error ? "The simulator stopped" : "Drive finished" }), el("span", { text: s.error || (s.record ? `Recorded as ${s.record}.` : "Nothing was recorded.") })),
    s.record && !s.error ? el("a", { class: "button", href: `#/runs/${encodeURIComponent(s.record)}`, text: "Open the recording" }) : "");
}

export const sim = {
  init(all) {
    setup = all.sim; track = setup.tracks[0]; big = new TrackMap(); small = new TrackMap(); view = new CockpitView("sim");
    const saved = store.get(), known = setup.palettes.find((p) => p.id === saved.id);
    paletteId = known ? saved.id : saved.colors ? null : setup.palettes[0].id; sees = !!saved.sees;
    colors = { ...setup.palettes[0].colors, ...(saved.colors || {}) };
    $("#sim-big-map").append(big.node); $("#sim-small-map").append(small.node); $("#sim-view").append(view.node);
    $("#sim-parts").replaceChildren(...PARTS.map(([part, label]) => el("label", { class: "swatch-pick" }, el("input", { type: "color", id: `colour-${part}`, oninput: (e) => { colors = { ...colors, [part]: e.target.value }; paletteId = null; changed(); } }), label)));
    $("#sim-sees").addEventListener("change", (e) => { sees = e.target.checked; changed(); });
    $("#sim-start").addEventListener("click", start);
    $("#sim-restart").addEventListener("click", () => { small.trail = []; drive.send({ t: "restart" }); });
    $("#sim-pause").addEventListener("click", (e) => drive.send({ t: "pause", on: !e.currentTarget.dataset.on }));
    $("#sim-end-car").addEventListener("click", endSession);
    renderColours(); renderTracks(); drive.listeners.add(update);
    window.addEventListener("resize", paintMaps);
  },
  shown() { requestAnimationFrame(() => { paintMaps(); renderTracks(); }); },
};
