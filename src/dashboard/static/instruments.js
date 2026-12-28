/* What the driver reads: the picture, the lane strip, the steering wheel and the last seconds. */
import { canvas2d, css, el } from "./ui.js";

/** The live picture. */
export class Screen {
  constructor() {
    this.canvas = el("canvas", { class: "picture", width: 960, height: 540, "aria-label": "Live picture with the tracked lane" });
    this.message = el("div", { class: "stage-msg" });
    this.node = el("div", { class: "stage" }, this.canvas, this.message);
    this.blank = true;
  }
  show(picture) {
    if (this.canvas.width !== picture.width || this.canvas.height !== picture.height) {
      this.canvas.width = picture.width; this.canvas.height = picture.height;
    }
    this.canvas.getContext("2d").drawImage(picture, 0, 0);
    this.blank = false;
  }
  clear() { this.canvas.getContext("2d").clearRect(0, 0, this.canvas.width, this.canvas.height); this.blank = true; }
  say(...content) { this.message.replaceChildren(...content); this.message.hidden = !content.length; }
}

/** A piece of road seen from above: the car stands still, the yellow lane line moves (near point to far point). */
export class LaneStrip {
  constructor() {
    this.canvas = el("canvas", { class: "lane-strip" });
    this.text = el("span", { class: "lane-text", role: "status" });
    this.node = el("div", { class: "lane" }, this.canvas, this.text);
    this.near = 0; this.far = 0; this.travel = 0; this.lane = null;
  }
  update(lane) {
    this.lane = lane;
    const label = !lane || lane.offset === null ? "No picture yet" : lane.found ? "Lane tracked" : "Lane lost";
    if (this.text.textContent !== label) this.text.textContent = label;
    this.node.classList.toggle("lost", !!lane && lane.offset !== null && !lane.found);
    if (lane && lane.found) { this.near += (lane.offset - this.near) * 0.5; this.far += (lane.ahead - this.far) * 0.5; this.travel += Math.max(0, lane.speed) * 0.05; }
    this.draw();
  }
  draw() {
    const [g, w, h] = canvas2d(this.canvas, 64), mid = w / 2, half = Math.min(w * 0.3, 190);
    g.fillStyle = css("--asphalt"); g.fillRect(0, 0, w, h);
    const found = this.lane && this.lane.found;
    const x = (t, side) => {  // t: 0 at the car, 1 far ahead
      const c = this.near * (1 - t) ** 2 + 2 * t * (1 - t) * this.near + t ** 2 * this.far;
      return mid + c * w * 0.42 + side * half * (1 - 0.45 * t);
    };
    const line = (side, color, width, dash) => {
      g.beginPath(); for (let i = 0; i <= 16; i++) g.lineTo(x(i / 16, side), h - (i / 16) * h);
      g.strokeStyle = color; g.lineWidth = width; g.setLineDash(dash || []); g.lineDashOffset = this.travel; g.stroke(); g.setLineDash([]);
    };
    g.globalAlpha = found ? 1 : 0.25;
    line(-1, css("--paint"), 3); line(1, css("--paint"), 3); line(0, css("--track"), 5, [14, 9]);
    g.globalAlpha = 1;
    g.fillStyle = css("--paint"); g.beginPath(); g.moveTo(mid, h - 26); g.lineTo(mid + 9, h - 5); g.lineTo(mid, h - 10); g.lineTo(mid - 9, h - 5); g.closePath(); g.fill();
  }
}

const NS = "http://www.w3.org/2000/svg";
const svg = (tag, attrs, ...kids) => { const n = document.createElementNS(NS, tag); for (const k in attrs) n.setAttribute(k, attrs[k]); n.append(...kids); return n; };

export class Wheel {
  constructor() {
    this.turning = svg("g", { class: "wheel-turn" },
      svg("circle", { cx: 60, cy: 60, r: 48, class: "rim" }), svg("path", { d: "M14 56 H46 M74 56 H106 M60 74 V106", class: "spokes" }),
      svg("circle", { cx: 60, cy: 60, r: 15, class: "hub" }), svg("path", { d: "M60 6 V19", class: "top-mark" }));
    this.node = svg("svg", { viewBox: "0 0 120 120", class: "wheel", role: "img", "aria-label": "Steering wheel" }, this.turning);
  }
  update(percent) { this.turning.style.transform = `rotate(${((Math.max(0, Math.min(100, percent)) - 50) / 50) * 120}deg)`; }
}

/** The last seconds of one value. */
export class Trace {
  constructor(label, { min = 0, max = 100, mid = null, seconds = 15, color = "--series-1", show = (v) => v.toFixed(0) + " %" }) {
    Object.assign(this, { min, max, mid, seconds, color, show });
    this.points = []; this.value = el("strong", { text: "--" }); this.canvas = el("canvas");
    this.node = el("div", { class: "trace" }, el("div", { class: "trace-head" }, el("span", { text: label }), this.value), this.canvas);
  }
  clear() { this.points = []; this.value.textContent = "--"; this.draw(); }
  add(v, at = performance.now() / 1000) {
    this.points.push([at, v]);
    while (this.points.length && at - this.points[0][0] > this.seconds + 1) this.points.shift();
    this.value.textContent = this.show(v); this.draw();
  }
  draw() {
    const [g, w, h] = canvas2d(this.canvas, 54);
    const y = (v) => 3 + (1 - (Math.max(this.min, Math.min(this.max, v)) - this.min) / (this.max - this.min)) * (h - 6);
    g.strokeStyle = css("--grid"); g.lineWidth = 1;
    for (const v of [this.min, this.mid ?? this.min, this.max]) { g.beginPath(); g.moveTo(0, Math.round(y(v)) + 0.5); g.lineTo(w, Math.round(y(v)) + 0.5); g.stroke(); }
    if (this.points.length < 2) return;
    const end = this.points[this.points.length - 1][0];
    g.beginPath(); for (const [t, v] of this.points) g.lineTo(w - ((end - t) / this.seconds) * w, y(v));
    g.strokeStyle = css(this.color); g.lineWidth = 2; g.lineJoin = "round"; g.stroke();
  }
}

/** The track from above in the simulator's colours, with the car on it. */
export class TrackMap {
  constructor() { this.node = el("canvas", { class: "track-map", role: "img", "aria-label": "Track from above" }); this.trail = []; }
  set(outline, colors) { if (outline !== this.outline) this.trail = []; this.outline = outline; this.colors = colors; this.draw(); }
  move(car) {
    this.car = car;
    if (car) { this.trail.push([car.x, car.y]); if (this.trail.length > 160) this.trail.shift(); } else this.trail = [];
    this.draw();
  }
  draw() {
    if (!this.outline || !this.node.clientWidth) return;
    const [g, w, h] = canvas2d(this.node), c = this.colors, p = this.outline.points, road = this.outline.width;
    const xs = p.map((q) => q[0]), ys = p.map((q) => q[1]), pad = road * 1.4;
    const x0 = Math.min(...xs) - pad, x1 = Math.max(...xs) + pad, y0 = Math.min(...ys) - pad, y1 = Math.max(...ys) + pad;
    const k = Math.min(w / (x1 - x0), h / (y1 - y0)), ox = (w - k * (x1 - x0)) / 2, oy = (h - k * (y1 - y0)) / 2;
    const X = (x) => ox + (x - x0) * k, Y = (y) => h - oy - (y - y0) * k;
    const loop = () => { g.beginPath(); p.forEach((q) => g.lineTo(X(q[0]), Y(q[1]))); g.closePath(); };
    g.fillStyle = c.ground; g.fillRect(0, 0, w, h); g.lineJoin = "round";
    loop(); g.strokeStyle = c.line; g.lineWidth = road * k + 4; g.stroke();
    g.strokeStyle = c.road; g.lineWidth = road * k; g.stroke();
    g.strokeStyle = c.line; g.lineWidth = Math.max(1, road * k * 0.07); g.setLineDash([road * k * 0.35, road * k * 0.35]); g.stroke(); g.setLineDash([]);
    const a = p[0], b = p[1], n = Math.hypot(b[0] - a[0], b[1] - a[1]), nx = -(b[1] - a[1]) / n, ny = (b[0] - a[0]) / n;
    g.strokeStyle = c.line; g.lineWidth = 4; g.beginPath(); g.moveTo(X(a[0] + nx * road / 2), Y(a[1] + ny * road / 2)); g.lineTo(X(a[0] - nx * road / 2), Y(a[1] - ny * road / 2)); g.stroke();
    if (!this.car) return;
    g.beginPath(); for (const q of this.trail) g.lineTo(X(q[0]), Y(q[1]));
    g.strokeStyle = css("--track"); g.lineWidth = 2.5; g.stroke();
    g.save(); g.translate(X(this.car.x), Y(this.car.y)); g.rotate(-this.car.yaw);
    g.fillStyle = this.car.off ? css("--stop") : css("--track"); g.strokeStyle = "#10142a"; g.lineWidth = 2;
    g.beginPath(); g.moveTo(11, 0); g.lineTo(-8, 7); g.lineTo(-4, 0); g.lineTo(-8, -7); g.closePath(); g.fill(); g.stroke(); g.restore();
  }
}
