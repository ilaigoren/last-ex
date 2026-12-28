/* The real car: set the track colour and the speed, connect, drive. Everything else about the car is fixed (setups.py). */
import { $, $$, api, el, hex } from "./ui.js";
import { CAR_TOP, CockpitView, drive, endSession, speedRow, startSession } from "./cockpit.js";

let setup = null, view = null, theme = "pink", speed = {}, rows = {}, lastEnded = null, testLog = [], testId = null;

/** The lowest speed can never be above the top speed: the one that was not touched gives way. */
function setSpeed(which, value) {
  speed[which] = Math.max(0x80, Math.min(CAR_TOP, value));
  if (speed.min > speed.max) speed[which === "min" ? "max" : "min"] = speed[which];
  for (const k of ["min", "max"]) { rows[k].range.value = speed[k]; rows[k].value.textContent = hex(speed[k]); }
}

async function go(kind, extra = {}) {
  $("#car-error").hidden = true;
  try { await startSession(kind, { options: { theme, ...speed, record: $("#car-record").checked }, ...extra }); }
  catch (e) { $("#car-error").textContent = e.message; $("#car-error").hidden = false; }
}

function wifi(on) {
  $("#car-wifi").className = "wifi " + (on ? "on" : "off");
  $("#car-wifi").replaceChildren(el("b", { text: on ? "On the car's Wi-Fi" : "Not on the car's Wi-Fi" }),
    el("span", { text: on ? "Ready to connect to the car." : "Turn the car on, then join its Wi-Fi on the computer. This website keeps working without internet." }));
}

function health(s, about) {
  const ms = (v) => (v === null || v === undefined ? "n/a" : `${v.toFixed(0)} ms`);
  const row = (k, v, bad) => [el("dt", { text: k }), el("dd", { class: bad ? "bad" : "", text: v })];
  $("#car-health").replaceChildren(...[
    row("Camera", `${s.fps.toFixed(0)} pictures/s`, s.fps < 12), row("Picture waited", ms(s.frame_age_ms), s.frame_age_ms > 60),
    row("Picture in, command out", ms(s.pc_latency_ms), s.pc_latency_ms > 60), row("Finding the lane", ms(s.vision_ms), s.vision_ms > 25),
    row("Frames without lane", `${s.lost} of ${s.frames}`), row("Safety stops", String(s.watchdog_stops ?? 0), s.watchdog_stops > 0)].flat());
  $("#car-command").textContent = about.command || "";
}

function update(m) {
  const on = drive.live && !drive.is("sim"), test = on && m.session.kind === "test";
  $("#car-setup").hidden = on; $("#car-cockpit").hidden = !on || test; $("#car-testing").hidden = !test;
  $("#car-busy").hidden = !(drive.live && drive.is("sim"));
  if (m.session && !drive.is("sim")) {
    if (m.session.id !== testId) { testId = m.session.id; testLog = []; }
    testLog.push(...(m.log || []));
    if (test) $("#car-test-log").textContent = testLog.join("\n");
    if (m.session.phase === "ended" && lastEnded !== m.session.id) { lastEnded = m.session.id; ended(m.session); }
  }
  if (!on || test) return;
  view.update(m);
  const rehearsal = m.session.about.rehearsal;
  $("#car-rehearsal").hidden = !rehearsal;
  if (!m.state) view.screen.say(el("b", { text: rehearsal ? "Opening the recording" : "Connecting to the car's camera" }), el("span", { text: testLog[testLog.length - 1] || "This takes a few seconds." }));
  else if (view.screen.blank) view.screen.say(el("b", { text: "Waiting for the first picture" })); else view.screen.say();
  if (m.state) health(m.state, m.session.about);
}

function ended(s) {
  const box = $("#car-last"); box.hidden = false; box.className = "notice" + (s.error ? " bad" : "");
  const test = s.kind === "test", failed = s.error;
  box.replaceChildren(el("div", {}, el("b", { text: failed ? "The car did not run" : test ? "Self-test finished" : s.about.rehearsal ? "Rehearsal finished" : "Run finished, the car is stopped" }),
    el("span", { text: failed || (test ? "Every step and its exact bytes are listed below." : s.record ? `Recorded as ${s.record}.` : "Nothing was recorded.") })),
  s.record ? el("a", { class: "button", href: `#/runs/${encodeURIComponent(s.record)}`, text: "Open the recording" }) : "");
  if (test && testLog.length) box.append(el("pre", { text: testLog.join("\n") }));
}

export const car = {
  async init() {
    view = new CockpitView("car"); $("#car-view").append(view.node);
    $("#car-start").addEventListener("click", () => go("car"));
    $("#car-test").addEventListener("click", () => go("test"));
    $("#car-test-stop").addEventListener("click", () => { drive.send({ t: "estop" }); endSession(); });
    $("#car-rehearse").addEventListener("click", () => { const run = $("#car-rehearse-with").value; if (run) go("car", { rehearse: run }); });
    $("#car-end-sim").addEventListener("click", endSession);
    $$("#car-theme button").forEach((b) => b.addEventListener("click", () => {
      theme = b.dataset.theme; $$("#car-theme button").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
    }));
    drive.listeners.add(update);
    const s = await api("/api/setup"); setup = s.car; this.setup = s;
    wifi(setup.wifi); speed = { ...setup.speed };
    const row = (which, label, hint) => { rows[which] = speedRow(label, hint, (v) => setSpeed(which, v), (d) => setSpeed(which, speed[which] + d)); rows[which].range.max = CAR_TOP; return rows[which].node; };
    $("#car-speed").append(row("max", "Top speed", "on straights"), row("min", "Lowest speed", "in tight corners"));
    setSpeed("max", speed.max);
    $("#car-rehearse-with").replaceChildren(...setup.rehearsals.map((r) => el("option", { value: r.run_id, text: r.run_id.replace(/_/g, " ") })));
    $("#car-rehearse").disabled = !setup.rehearsals.length;
    setInterval(async () => { if (!drive.live && location.hash.startsWith("#/car") && !document.hidden) try { wifi((await api("/api/setup")).car.wifi); } catch (_) { /* the header says so */ } }, 6000);
    return s;
  },
};
