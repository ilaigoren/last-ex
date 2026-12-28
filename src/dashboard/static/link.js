/* The page's line to a running session: state and pictures in, controls out.
 *
 * Every state is answered with a heartbeat. That is the car's dead man's handle: when the answers stop (page
 * closed, crashed, laptop asleep) the driving process lets go of the keys, then stops the car. */

export const tabId = (() => {
  let id = sessionStorage.getItem("tab");
  if (!id) { id = Array.from(crypto.getRandomValues(new Uint8Array(8)), (b) => b.toString(16).padStart(2, "0")).join(""); sessionStorage.setItem("tab", id); }
  return id;
})();

export class Link {
  constructor(path, { onMessage, onFrame, onDown = () => {}, retry = true }) {
    Object.assign(this, { path, onMessage, onFrame, onDown, retry });
    this.closed = false; this.open();
  }
  open() {
    const ws = this.ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}${this.path}`);
    ws.binaryType = "blob";
    ws.onmessage = async (e) => {
      if (typeof e.data === "string") {
        const m = JSON.parse(e.data);
        this.send({ t: "hb" });
        this.onMessage(m);
        return;
      }
      try {
        const picture = await createImageBitmap(e.data);
        this.onFrame(picture); picture.close();
      } catch (_) { /* a damaged picture: show the next one */ }
      this.send({ t: "frame" });
    };
    ws.onclose = () => {
      if (this.closed) return;
      this.onDown();
      if (this.retry) setTimeout(() => { if (!this.closed) this.open(); }, 700);
    };
  }
  send(message) { if (this.ws.readyState === WebSocket.OPEN) { this.ws.send(JSON.stringify(message)); return true; } return false; }
  close() { this.closed = true; this.ws.close(); }
}
