/* Small helpers shared by every page. No dependencies: the laptop is offline while it drives. */

export const $ = (sel, root = document) => root.querySelector(sel);
export const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));
export const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

export function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === undefined || v === null || v === false) continue;
    if (k === "class") node.className = v;
    else if (k === "text") node.textContent = v;
    else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else if (k === "style") node.style.cssText = v;
    else node.setAttribute(k, v === true ? "" : v);
  }
  for (const c of children.flat()) if (c !== null && c !== undefined) node.append(c);
  return node;
}

export function fmt(v, digits = 1) {
  if (v === null || v === undefined || Number.isNaN(v)) return "n/a";
  if (typeof v === "number") return Number.isInteger(v) ? String(v) : v.toFixed(digits);
  return String(v);
}
export const hex = (v) => (v === null || v === undefined ? "--" : "0x" + v.toString(16).toUpperCase().padStart(2, "0"));
export function fmtTime(s) {
  if (!Number.isFinite(s)) return "--:--.--";
  const sign = s < 0 ? "-" : ""; s = Math.abs(s);
  const m = Math.floor(s / 60);
  return `${sign}${String(m).padStart(2, "0")}:${(s - m * 60).toFixed(2).padStart(5, "0")}`;
}
export function fmtDate(iso, seconds = true) {
  if (!iso) return "unknown date";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  const p = (n) => String(n).padStart(2, "0");
  return `${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())} ${p(d.getHours())}:${p(d.getMinutes())}`
    + (seconds ? `:${p(d.getSeconds())}` : "");
}

export function toast(msg, isError = false) {
  const t = $("#toast");
  t.textContent = msg; t.className = "toast" + (isError ? " error" : ""); t.hidden = false;
  clearTimeout(toast._t); toast._t = setTimeout(() => { t.hidden = true; }, isError ? 7000 : 2800);
}

export async function api(path, opts = {}) {
  const o = { method: opts.method || "GET", headers: { ...(opts.headers || {}) } };
  if (o.method !== "GET") o.headers["X-Dashboard"] = "1";
  if (opts.json !== undefined) { o.body = JSON.stringify(opts.json); o.headers["Content-Type"] = "application/json"; }
  const r = await fetch(path, o);
  const ct = r.headers.get("content-type") || "";
  const data = ct.includes("json") ? await r.json() : await r.text();
  if (!r.ok) throw new Error((data && data.error) || `${r.status} ${r.statusText}`);
  return data;
}

/** A question in the page. Never window.confirm(): it freezes the page, and a page that stops answering stops the car. */
export function ask(question, yes, no = "Cancel") {
  return new Promise((resolve) => {
    const d = el("dialog", { class: "ask" }, el("p", { text: question }),
      el("div", { class: "row end" }, el("button", { text: no, onclick: () => d.close("no") }),
        el("button", { class: "primary", text: yes, onclick: () => d.close("yes") })));
    d.addEventListener("close", () => { resolve(d.returnValue === "yes"); d.remove(); });
    document.body.append(d); d.showModal();
  });
}

/** Upload with progress. Resolves with the JSON answer, rejects with the server's reason. */
export function put(path, file, onProgress, started = () => {}) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("PUT", path);
    xhr.setRequestHeader("X-Dashboard", "1"); xhr.setRequestHeader("Content-Type", "application/octet-stream");
    xhr.upload.onprogress = (e) => { if (e.lengthComputable) onProgress(e.loaded / e.total); };
    xhr.onload = () => {
      let res = {}; try { res = JSON.parse(xhr.responseText); } catch (_) { /* not JSON */ }
      if (xhr.status === 201) resolve(res); else reject(new Error(res.error || `the server answered ${xhr.status}`));
    };
    xhr.onerror = () => reject(new Error("the file was refused, or the website's program is no longer running"));
    xhr.onabort = () => reject(new Error("cancelled"));
    started(xhr); xhr.send(file);
  });
}

/** Size a canvas to its box in device pixels; returns its context scaled to CSS pixels. */
export function canvas2d(cv, height) {
  const dpr = window.devicePixelRatio || 1, w = cv.clientWidth || cv.parentElement.clientWidth || 300;
  const h = height || cv.clientHeight || 60;
  if (cv.width !== Math.round(w * dpr) || cv.height !== Math.round(h * dpr)) { cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); }
  const g = cv.getContext("2d");
  g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, w, h);
  return [g, w, h];
}
