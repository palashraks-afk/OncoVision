// One lifecycle for every 3D scene: load three.js only when needed, size to the host element, run only while on
// screen and while the tab is visible, show a single still frame for reduced motion, and clean everything up.

import type * as THREE_NS from "three";

export type Three = typeof THREE_NS;

export type SceneApi = {
  frame: (time: number, dt: number) => void;
  resize?: (w: number, h: number) => void;
  dispose?: () => void;
};

export type Pointer = { x: number; y: number; inside: boolean; down: boolean };

export type Ctx = {
  THREE: Three;
  renderer: THREE_NS.WebGLRenderer;
  host: HTMLElement;
  pointer: Pointer; // normalised device coordinates, -1..1
  small: boolean;
  still: boolean;
};

export function mountScene(host: HTMLElement, setup: (ctx: Ctx) => SceneApi | Promise<SceneApi>, onFail?: () => void): () => void {
  let dead = false;
  let cleanup = () => {};

  (async () => {
    try {
      const THREE = await import("three");
      if (dead) return;
      const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, powerPreference: "high-performance" });
      const small = window.innerWidth < 700;
      renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, small ? 1.5 : 2));
      renderer.outputColorSpace = THREE.SRGBColorSpace;
      renderer.domElement.className = "gl";
      renderer.domElement.setAttribute("aria-hidden", "true");
      host.appendChild(renderer.domElement);

      const pointer: Pointer = { x: 9, y: 9, inside: false, down: false };
      const still = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
      const api = await setup({ THREE, renderer, host, pointer, small, still });

      const move = (e: PointerEvent) => {
        const r = host.getBoundingClientRect();
        pointer.x = ((e.clientX - r.left) / r.width) * 2 - 1;
        pointer.y = -((e.clientY - r.top) / r.height) * 2 + 1;
        pointer.inside = Math.abs(pointer.x) <= 1 && Math.abs(pointer.y) <= 1;
      };
      const down = (e: PointerEvent) => { move(e); pointer.down = true; };
      const up = () => (pointer.down = false);
      const leave = () => { pointer.inside = false; pointer.x = 9; pointer.y = 9; };
      window.addEventListener("pointermove", move, { passive: true });
      host.addEventListener("pointerdown", down, { passive: true });
      window.addEventListener("pointerup", up, { passive: true });
      host.addEventListener("pointerleave", leave);

      const size = () => {
        const w = Math.max(1, host.clientWidth), h = Math.max(1, host.clientHeight);
        renderer.setSize(w, h, false);
        api.resize?.(w, h);
        if (still) api.frame(0, 0);
      };
      const ro = new ResizeObserver(size);
      ro.observe(host);
      size();

      let raf = 0, visible = false, last = 0;
      const loop = (t: number) => {
        const dt = last ? Math.min(0.05, (t - last) / 1000) : 0.016;
        last = t;
        api.frame(t / 1000, dt);
        raf = visible && !document.hidden ? requestAnimationFrame(loop) : 0;
      };
      const start = () => {
        if (still) { api.frame(0, 0); return; }
        if (!raf && visible && !document.hidden) { last = 0; raf = requestAnimationFrame(loop); }
      };
      const io = new IntersectionObserver(([e]) => { visible = e.isIntersecting; start(); }, { rootMargin: "120px" });
      io.observe(host);
      document.addEventListener("visibilitychange", start);

      cleanup = () => {
        cancelAnimationFrame(raf);
        io.disconnect();
        ro.disconnect();
        document.removeEventListener("visibilitychange", start);
        window.removeEventListener("pointermove", move);
        window.removeEventListener("pointerup", up);
        host.removeEventListener("pointerdown", down);
        host.removeEventListener("pointerleave", leave);
        api.dispose?.();
        renderer.dispose();
        renderer.forceContextLoss();
        renderer.domElement.remove();
      };
      if (dead) cleanup();
    } catch {
      onFail?.(); // no WebGL: the text around the scene still says everything
    }
  })();

  return () => {
    dead = true;
    cleanup();
  };
}

/** Soft studio lighting for glossy surfaces, built in code so nothing is downloaded. */
export async function studio(THREE: Three, renderer: THREE_NS.WebGLRenderer) {
  const { RoomEnvironment } = await import("three/examples/jsm/environments/RoomEnvironment.js");
  const pm = new THREE.PMREMGenerator(renderer);
  const tex = pm.fromScene(new RoomEnvironment(), 0.04).texture;
  pm.dispose();
  return tex;
}

/** A red blood cell: a disc, thick at the rim and dimpled in the middle, spun from its cross-section. */
export function redCellGeometry(THREE: Three, segments = 48) {
  const pts: THREE_NS.Vector2[] = [];
  const N = 28;
  const half = (r: number) => 0.5 * Math.sqrt(Math.max(0, 1 - r * r)) * (0.2072 + 2.0026 * r * r - 1.1228 * r ** 4);
  for (let i = 0; i <= N; i++) { const r = i / N; pts.push(new THREE.Vector2(r, -half(r))); }
  for (let i = N; i >= 0; i--) { const r = i / N; pts.push(new THREE.Vector2(r, half(r))); }
  const g = new THREE.LatheGeometry(pts, segments);
  g.computeVertexNormals();
  return g;
}
