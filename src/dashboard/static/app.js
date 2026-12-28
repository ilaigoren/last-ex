/* Race control: the page switcher, the header and start-up. */
import { $, $$, el, toast } from "./ui.js";
import { drive, wireKeys } from "./cockpit.js";
import { car } from "./car.js";
import { sim } from "./sim.js";
import { overlay } from "./overlay.js";
import { runs } from "./runs.js";
import { letIn, phoneButton, stillLetIn } from "./phone.js";

const PAGES = { car: { title: "Real car" }, sim: { title: "Simulator", shown: () => sim.shown() }, overlay: { title: "Video overlay", shown: () => overlay.shown() }, runs: { title: "Runs", shown: (id) => runs.shown(id) } };

function route() {
  let hash = location.hash;
  if (hash === "#replay") hash = "#/overlay";                                         // python main.py video-overlay
  const old = hash.match(/^#run=(.+)$/); if (old) hash = `#/runs/${old[1]}`;          // links of the old website
  if (hash !== location.hash) history.replaceState(null, "", hash);
  const [, name = "car", id] = hash.match(/^#\/(\w+)(?:\/(.+))?$/) || [];
  const page = PAGES[name] ? name : "car";
  for (const p of Object.keys(PAGES)) $(`#page-${p}`).hidden = p !== page;
  $$("#nav a").forEach((a) => a.toggleAttribute("aria-current", a.dataset.page === page));
  document.title = `${PAGES[page].title} - Race control`;
  document.body.dataset.page = page;
  if (PAGES[page].shown) PAGES[page].shown(id ? decodeURIComponent(id) : null);
  $("main").scrollTop = 0;
  header();
}

function header() {
  const on = drive.live, simOn = drive.is("sim"), s = drive.message.state, home = simOn ? "sim" : "car";
  const bar = $("#live-bar"); bar.hidden = !on || document.body.dataset.page === home;
  if (!bar.hidden) {
    $("#live-text").textContent = `${simOn ? "Simulator" : "Real car"}: ${s ? { AUTO: "driving by itself", MANUAL: "manual", "E-STOP": "stopped" }[s.mode] : "starting"}`;
    $("#live-open").href = `#/${home}`;
  }
  $("#offline").hidden = !drive.down;
  const speed = on && s && !(s.sim && s.sim.paused) ? Math.abs(s.speed) : 0;  // the road under the header rolls when something drives
  const road = $("#road"); road.classList.toggle("rolling", speed > 0); if (speed > 0) road.style.setProperty("--roll", `${(60 / Math.max(15, speed)).toFixed(2)}s`);
}

(async function boot() {
  const lost = (e) => toast(`The website's program does not answer: ${e.message}`, true);
  try { phoneButton(await letIn()); } catch (e) { lost(e); return; }
  overlay.init(); runs.init();
  $("#live-stop").addEventListener("click", () => drive.send({ t: "estop" }));
  wireKeys();
  drive.listeners.add(header);
  try { sim.init(await car.init()); } catch (e) { lost(e); return; }
  drive.connect(stillLetIn);
  window.addEventListener("hashchange", route); route();
})();
