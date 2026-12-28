/* The cockpit, shared by the real car and the simulator: mode, stop, wheel, speed range, drive pad and keys.
 * All decisions are made in Python (src/ui/cockpit.py); this only shows its state and passes events on. */
import { $, $$, el, hex, toast } from "./ui.js";
import { LaneStrip, Screen, Trace, Wheel } from "./instruments.js";
import { Link, tabId } from "./link.js";

/* Physical keys (event.code), so W A S D also work with a Hebrew keyboard layout. */
const KEYS = { KeyW: "w", KeyS: "s", KeyA: "a", KeyD: "d", ArrowUp: "up", ArrowDown: "down", ArrowLeft: "left", ArrowRight: "right" };
const FASTER = ["Equal", "NumpadAdd", "BracketRight"], SLOWER = ["Minus", "NumpadSubtract", "BracketLeft"];

/** The one connection to the driving session; pages and the header listen to it. */
export const drive = {
  message: { type: "connecting" }, listeners: new Set(), painters: new Set(), link: null, down: false,
  get session() { return this.message.type === "session" ? this.message.session : null; },
  get live() { return !!this.session && this.session.phase !== "ended"; },
  get driver() { return !!this.message.driver; },
  is(kind) { return this.session && (this.session.kind === "sim") === (kind === "sim"); },
  connect(onDown = () => {}) {
    this.link = new Link(`/ws/drive?tab=${tabId}`, {
      onMessage: (m) => { this.down = false; this.message = m; this.tell(); },
      onFrame: (p) => { for (const f of this.painters) f(p); },
      onDown: () => { this.down = true; this.tell(); onDown(); },
    });
  },
  tell() { for (const f of this.listeners) f(this.message); },
  send(m) { return this.link.send(m); },
};

const ARROWS = { forward: "M12 5 L19 16 H5 Z", reverse: "M12 19 L5 8 H19 Z", left: "M5 12 L16 5 V19 Z", right: "M19 12 L8 19 V5 Z" };

/** A speed: slider, one-byte buttons and the byte itself. The car races at 0x92..0x98: a short, fine slider. */
export const CAR_TOP = 0xA0;
export function speedRow(label, hint, onSet, onStep) {
  const value = el("output"), range = el("input", { type: "range", min: 128, max: 255, step: 1, "aria-label": label });
  range.addEventListener("input", () => onSet(+range.value));
  range.addEventListener("change", () => range.blur());
  const step = (d, text, name) => el("button", { class: "step", text, "aria-label": `${label} ${name}`, onclick: () => onStep(d) });
  return { value, range, node: el("div", { class: "speed-row" }, el("div", { class: "speed-label" }, el("span", {}, label, el("small", { text: " " + hint })), value),
    el("div", { class: "speed-set" }, step(-1, "−", "slower"), range, step(1, "+", "faster"))) };
}

export class CockpitView {
  /** kind: "sim" | "car"; title(): what the stage says while there is no picture. */
  constructor(kind) {
    this.kind = kind; this.syncing = false; this.sessionId = null;
    this.screen = new Screen(); this.strip = new LaneStrip(); this.wheel = new Wheel();
    this.steer = new Trace("Steering", { mid: 50, show: (v) => (Math.abs(v - 50) < 0.5 ? "straight" : `${Math.abs(v - 50) * 2 | 0} % ${v < 50 ? "left" : "right"}`) });
    this.pace = new Trace("Speed", { min: 0, max: 100, color: "--series-2" });
    this.auto = el("button", { class: "mode auto", onclick: () => this.command({ t: "auto" }) }, el("b", { text: "Automatic" }), el("small", { text: "follows the lane" }));
    this.manual = el("button", { class: "mode manual", onclick: () => this.command({ t: "manual" }) }, el("b", { text: "Manual" }), el("small", { text: "you drive" }));
    this.stop = el("button", { class: "estop", onclick: () => this.command({ t: "estop" }) }, el("b", { text: "Stop" }), el("small", { text: "Space" }));
    this.badge = el("div", { class: "badge-mode", role: "status" });
    this.note = el("p", { class: "note", hidden: true });
    this.bytes = el("div", { class: "bytes" });
    this.speedText = el("div", { class: "speed-now" });
    const row = (which, label, hint) => speedRow(label, hint, (v) => this.command({ t: "throttle", [which]: v }), (d) => this.command({ t: "nudge", which, d }));
    this.rows = { max: row("max", "Top speed", "on straights"), min: row("min", "Lowest speed", "in tight corners") };
    const pad = el("div", { class: "pad", role: "group", "aria-label": "Hold to drive" },
      ...[["forward", "Forward, W"], ["left", "Left, A"], ["reverse", "Reverse, S"], ["right", "Right, D"]].map(([a, label]) => this.padButton(a, label)));
    this.take = el("div", { class: "take", hidden: true }, el("span", { text: "Another tab or device has the controls." }),
      el("button", { text: "Take the controls", onclick: () => drive.send({ t: "take" }) }));
    this.end = el("button", { class: "quiet", text: "End session", onclick: () => endSession() });
    this.controls = el("aside", { class: "controls" }, this.take, this.badge, this.note,
      el("div", { class: "modes", role: "group", "aria-label": "Driving mode" }, this.auto, this.manual), this.stop,
      el("div", { class: "helm" }, this.wheel.node, el("div", {}, this.speedText, this.bytes)),
      el("div", { class: "speeds" }, this.rows.max.node, this.rows.min.node), pad,
      el("p", { class: "keys muted", text: "W A S D or arrows drive, M switches mode, + and − change top speed, Space stops." }), this.end);
    this.main = el("div", { class: "cockpit-main" }, this.screen.node, this.strip.node, el("div", { class: "traces" }, this.steer.node, this.pace.node));
    this.node = el("div", { class: "cockpit" }, this.main, this.controls);
    drive.painters.add((p) => { if (drive.is(this.kind) && drive.live) this.screen.show(p); });
  }

  command(m) { if (!drive.send(m)) toast("Not connected to the driving program", true); }

  padButton(action, label) {
    const b = el("button", { class: `hold ${action}`, "aria-label": label, title: label });
    b.innerHTML = `<svg viewBox="0 0 24 24" aria-hidden="true"><path d="${ARROWS[action]}"/></svg>`;
    const release = () => { if (b.dataset.held) { delete b.dataset.held; this.command({ t: "button", a: action, down: false }); } };
    b.addEventListener("pointerdown", (e) => { if (e.button) return; b.setPointerCapture(e.pointerId); b.dataset.held = "1"; this.command({ t: "button", a: action, down: true }); });
    for (const t of ["pointerup", "pointercancel", "lostpointercapture"]) b.addEventListener(t, release);
    b.addEventListener("contextmenu", (e) => e.preventDefault());
    return b;
  }

  /** Show a state; true while this kind of session is on (starting, running or stopping). */
  update(m) {
    const session = m.session, s = m.state;
    if (!session || !drive.is(this.kind) || session.phase === "ended") return false;
    if (session.id !== this.sessionId) { this.sessionId = session.id; this.steer.clear(); this.pace.clear(); this.screen.clear(); this.tops = 0; $("main").scrollTop = 0; }
    const running = session.phase === "running" && !!s;
    this.take.hidden = drive.driver;
    for (const b of $$("button, input", this.controls)) if (b !== this.stop && !this.take.contains(b)) b.disabled = !running || !drive.driver;
    this.stop.disabled = !running; this.end.disabled = session.phase === "stopping" || !drive.driver;
    if (!s) { this.badge.textContent = "Starting"; this.badge.className = "badge-mode"; this.note.hidden = true; return true; }
    const names = { AUTO: "Automatic", MANUAL: "Manual", "E-STOP": "Stopped" };
    const moving = s.mode === "MANUAL" && s.speed === 0 && !s.held.length ? "Manual, standing still" : names[s.mode];
    this.badge.textContent = session.phase === "stopping" ? "Stopping, saving the recording" : s.reversing ? "Manual, reverse" : moving;
    this.badge.className = "badge-mode " + { AUTO: "auto", MANUAL: "manual", "E-STOP": "stopped" }[s.mode];
    this.note.hidden = !s.note; this.note.textContent = s.note ? s.note.replace("E-STOP: ", "Stopped because ") + "." : "";
    this.auto.setAttribute("aria-pressed", s.mode === "AUTO"); this.manual.setAttribute("aria-pressed", s.mode === "MANUAL");
    this.wheel.update(s.wheel);
    this.speedText.replaceChildren(el("b", { text: Math.abs(s.speed).toFixed(0) }), el("span", { text: s.reversing ? " % reverse" : " % speed" }));
    this.bytes.textContent = `steer ${hex(s.steering_byte)}  motor ${hex(s.throttle_byte)}`;
    if (s.min !== null) {
      this.tops = Math.max(this.tops || 0, s.max, this.kind === "car" ? CAR_TOP : 0xFF);
      for (const k of ["min", "max"]) {
        const row = this.rows[k]; row.value.textContent = hex(s[k]); row.range.max = this.tops;
        if (document.activeElement !== row.range) row.range.value = s[k];
      }
    }
    for (const b of $$(".hold", this.controls)) b.classList.toggle("on", s.held.includes(b.classList[1]));
    this.strip.update(s.lane);
    if (running) { this.steer.add(s.wheel); this.pace.add(Math.abs(s.speed)); }
    return true;
  }
}

export async function startSession(kind, body) {
  const { api } = await import("./ui.js");
  return api(`/api/drive/${kind}`, { method: "POST", json: { ...body, tab: tabId } });
}
export async function endSession() {
  const { api } = await import("./ui.js");
  try { await api("/api/drive/end", { method: "POST", json: {} }); } catch (e) { toast(e.message, true); }
}

/** Space and Esc stop from every page, unless text is being typed. The other keys only work where the picture is:
 * nobody should switch the car to Automatic without seeing it. */
export function wireKeys() {
  const typing = (e) => e.target instanceof Element && e.target.closest("textarea, input[type=text], input[type=number], input[type=search]");
  const active = () => drive.live && drive.session.phase === "running" && drive.message.state;
  window.addEventListener("keydown", (e) => {
    if (!active() || typing(e) || e.ctrlKey || e.altKey || e.metaKey) return;
    const m = e.code === "Space" || e.code === "Escape" ? { t: "estop" } : !onCockpit() ? null : e.code === "KeyM" ? { t: "toggle" }
      : FASTER.includes(e.code) ? { t: "nudge", which: "max", d: 1 } : SLOWER.includes(e.code) ? { t: "nudge", which: "max", d: -1 }
      : KEYS[e.code] ? { t: "key", k: KEYS[e.code], down: true } : null;
    if (!m) return;
    e.preventDefault(); e.stopImmediatePropagation();  // a focused button or slider must not act on it too
    if (!e.repeat || m.t === "nudge") drive.send(m);
  }, true);
  window.addEventListener("keyup", (e) => {
    if (!active()) return;
    if (e.code === "Space" && !typing(e)) { e.preventDefault(); e.stopImmediatePropagation(); }
    if (KEYS[e.code]) drive.send({ t: "key", k: KEYS[e.code], down: false });
  }, true);
  const letGo = () => { if (drive.live) drive.send({ t: "release" }); };  // no key release will reach this window
  window.addEventListener("blur", letGo);
  document.addEventListener("visibilitychange", () => { if (document.hidden) letGo(); });
}
const onCockpit = () => location.hash.startsWith(drive.is("sim") ? "#/sim" : "#/car") || (!location.hash && !drive.is("sim"));
