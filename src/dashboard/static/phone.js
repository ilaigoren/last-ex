/* Using the website from a phone: the QR code on the computer, and the code form on the phone. */
import { $, api, el, toast } from "./ui.js";

const pair = (code) => api("/api/pair", { method: "POST", json: { code } });

/** Resolves once this device may use the website: at once on the computer, after the code on a phone. */
export async function letIn() {
  const link = location.hash.match(/^#\/pair\/(\d+)$/);  // from the QR code
  if (link) history.replaceState(null, "", "#/car");
  const access = await api("/api/access");
  if (access.let_in) return access;
  let problem = "";
  if (link) try { await pair(link[1]); return access; } catch (e) { problem = e.message; }
  await form(problem);
  return access;
}

function form(problem) {
  const page = $("#page-pair"), input = $("#pair-code"), error = $("#pair-error");
  const say = (text) => { error.textContent = text; error.hidden = !text; };
  page.hidden = false; $("#nav").hidden = true; say(problem);
  return new Promise((resolve) => $("#pair-form").addEventListener("submit", async (e) => {
    e.preventDefault(); say("");
    try { await pair(input.value); } catch (err) { say(err.message); input.select(); return; }
    page.hidden = true; $("#nav").hidden = false; resolve();
  }));
}

/** A restarted website has a new code: ask for it instead of trying to reconnect forever. */
export async function stillLetIn() {
  try { if (!(await api("/api/access")).let_in) location.reload(); } catch (_) { /* no answer: the header says so */ }
}

/** The computer's button with the QR code. */
export function phoneButton(access) {
  const dialog = $("#phone-dialog"), box = $("#phone-info");
  $("#phone-open").hidden = !access.this_computer;
  $("#phone-close").addEventListener("click", () => dialog.close());
  $("#phone-open").addEventListener("click", async () => {
    try { box.replaceChildren(...info(await api("/api/phone"))); } catch (e) { toast(e.message, true); return; }
    dialog.showModal();
  });
}

function info(phone) {
  if (!phone.on) return [el("p", { text: "Phones are switched off. Stop the website with Ctrl+C and start it again like this:" }),
    el("code", { class: "command", text: "python main.py dashboard --phone --open" })];
  if (!phone.links.length) return [el("p", { text: "This computer is not on a network. Join the car's Wi-Fi, then open this window again." })];
  const code = el("div", { class: "qr" }), url = el("b", { class: "phone-url" });
  const show = (link) => { code.innerHTML = link.qr; url.textContent = link.url; };
  const choice = el("select", { "aria-label": "Network", onchange: (e) => show(phone.links[+e.target.value]) },
    phone.links.map((l, i) => el("option", { value: i, text: l.url })));
  show(phone.links[0]);
  return [el("p", { text: "1. Connect the phone to the same Wi-Fi as this computer. For the real car, that is the car's Wi-Fi." }),
    el("p", { text: "2. Scan the code with the phone's camera." }), code,
    el("p", {}, "Without a camera: open ", url, " on the phone and enter ", el("b", { class: "phone-code", text: phone.code }), "."),
    phone.links.length > 1 ? el("label", { class: "field" }, el("span", { text: "The page does not open? Try this computer's other address" }), choice) : null].filter(Boolean);
}
