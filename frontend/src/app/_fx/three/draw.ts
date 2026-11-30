// Small canvas helpers shared by the scenes that print their own textures.

export function canvas(w: number, h: number) {
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  return { c, x: c.getContext("2d")! };
}

export const SANS = "system-ui, -apple-system, Segoe UI, sans-serif";
export const MONO = "ui-monospace, Menlo, Consolas, monospace";

/** Draws wrapped text and returns the y position under the last line. */
export function wrap(x: CanvasRenderingContext2D, text: string, left: number, top: number, width: number, lead: number) {
  let line = "", y = top;
  for (const word of text.split(" ")) {
    const next = line ? `${line} ${word}` : word;
    if (line && x.measureText(next).width > width) {
      x.fillText(line, left, y);
      line = word;
      y += lead;
    } else line = next;
  }
  x.fillText(line, left, y);
  return y + lead;
}

export function box(x: CanvasRenderingContext2D, l: number, t: number, w: number, h: number, r: number, fill: string) {
  x.fillStyle = fill;
  x.beginPath();
  x.roundRect(l, t, w, h, r);
  x.fill();
}
