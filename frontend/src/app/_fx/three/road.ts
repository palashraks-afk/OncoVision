// Effect 2, the 3D page flythrough. One very long web page is laid out in space as a tilted road. Scrolling flies the
// camera along it, the world changes colour with each section, and cards lift off the page as you reach them.

import type * as T from "three";
import { MONO, SANS, box, canvas, wrap } from "./draw";
import type { Ctx, SceneApi } from "./stage";

export type RoadSection = { sky: string; page: string; ink: string; accent: string; kicker: string; title: string; stats: [string, string][] };

const W = 1024, H = 1360;

function pageCanvas(s: RoadSection, i: number) {
  const { c, x } = canvas(W, H);
  box(x, 8, 8, W - 16, H - 16, 36, s.page);
  // browser chrome
  x.fillStyle = s.ink; x.globalAlpha = 0.18;
  for (let d = 0; d < 3; d++) { x.beginPath(); x.arc(60 + d * 38, 62, 11, 0, Math.PI * 2); x.fill(); }
  box(x, 190, 44, 520, 36, 18, s.ink);
  x.globalAlpha = 1;
  x.fillStyle = s.accent; x.font = `700 34px ${MONO}`;
  x.fillText(s.kicker.toUpperCase(), 70, 190);
  x.fillStyle = s.ink; x.font = `800 104px ${SANS}`;
  const y = wrap(x, s.title, 70, 300, W - 140, 108);
  // picture band, different on each page
  box(x, 70, y - 30, W - 140, 340, 26, s.accent);
  x.fillStyle = s.page;
  const base = y + 270;
  if (i % 3 === 0) for (let b = 0; b < 16; b++) { const h = 40 + ((b * 71) % 220); x.globalAlpha = 0.35 + (b % 4) * 0.18; x.fillRect(120 + b * 50, base - h, 30, h); }
  if (i % 3 === 1) for (let r = 0; r < 28; r++) { x.globalAlpha = 0.25 + ((r * 13) % 7) / 10; x.beginPath(); x.arc(140 + (r % 10) * 84 + ((r * 31) % 30), y + 40 + Math.floor(r / 10) * 95, 26 + ((r * 17) % 18), 0, Math.PI * 2); x.fill(); }
  if (i % 3 === 2) { x.globalAlpha = 0.9; x.strokeStyle = s.page; x.lineWidth = 14; for (let l = 0; l < 3; l++) { x.globalAlpha = 0.9 - l * 0.3; x.beginPath(); for (let p = 0; p <= 40; p++) { const px = 110 + p * 20, py = y + 130 + l * 40 + Math.sin(p * 0.42 + l) * (80 - l * 18); if (p) x.lineTo(px, py); else x.moveTo(px, py); } x.stroke(); } }
  x.globalAlpha = 1;
  s.stats.forEach(([big, small], k) => {
    const l = 70 + k * 298, t = y + 360;
    x.globalAlpha = 0.09; box(x, l, t, 276, 250, 22, s.ink); x.globalAlpha = 1;
    x.fillStyle = s.ink; x.font = `800 ${big.length > 5 ? 60 : 78}px ${SANS}`;
    x.fillText(big, l + 24, t + 100);
    x.font = `500 28px ${SANS}`; x.globalAlpha = 0.75;
    wrap(x, small, l + 24, t + 154, 236, 36);
    x.globalAlpha = 1;
  });
  x.globalAlpha = 0.14;
  for (let r = 0; r < 3; r++) box(x, 70, H - 150 + r * 36, 700 - r * 120, 18, 9, s.ink);
  x.globalAlpha = 1;
  return c;
}

function chipCanvas(s: RoadSection, big: string, small: string) {
  const { c, x } = canvas(640, 360);
  box(x, 6, 6, 628, 348, 34, s.accent);
  x.fillStyle = s.page; x.font = `800 ${big.length > 5 ? 112 : 150}px ${SANS}`;
  x.fillText(big, 46, 180);
  x.font = `600 40px ${SANS}`;
  wrap(x, small, 48, 252, 550, 48);
  return c;
}

export function pageRoad(progressRef: { current: number }, sections: RoadSection[]) {
  return async ({ THREE, renderer, pointer, small, still }: Ctx): Promise<SceneApi> => {
    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(46, 1, 0.1, 300);
    const sky = new THREE.Color(sections[0].sky);
    scene.fog = new THREE.Fog(sky.getHex(), 24, 70);
    const keep: { dispose(): void }[] = [];
    const tex = (c: HTMLCanvasElement) => {
      const t = new THREE.CanvasTexture(c);
      t.colorSpace = THREE.SRGBColorSpace;
      t.anisotropy = renderer.capabilities.getMaxAnisotropy();
      keep.push(t);
      return t;
    };
    const pw = 10, ph = (pw * H) / W, step = ph + 1.1;
    const pageGeo = new THREE.PlaneGeometry(pw, ph);
    const chipGeo = new THREE.PlaneGeometry(4.2, 4.2 * (360 / 640));
    keep.push(pageGeo, chipGeo);
    const chips: { m: T.Mesh; at: number; side: number }[] = [];

    sections.forEach((s, i) => {
      const mat = new THREE.MeshBasicMaterial({ map: tex(pageCanvas(s, i)), transparent: true });
      keep.push(mat);
      const m = new THREE.Mesh(pageGeo, mat);
      m.rotation.x = -Math.PI / 2;
      m.position.z = -i * step;
      scene.add(m);
      // side lanes of the same page, further out, so the road reads as one huge canvas
      for (const side of [-1, 1]) {
        const ghostMat = new THREE.MeshBasicMaterial({ map: mat.map, transparent: true, opacity: 0.22 });
        keep.push(ghostMat);
        const ghost = new THREE.Mesh(pageGeo, ghostMat);
        ghost.rotation.x = -Math.PI / 2;
        ghost.position.set(side * (pw + 1.2), -1.6, -i * step - (side * step) / 2.6);
        scene.add(ghost);
      }
      s.stats.slice(0, 2).forEach(([big, sm], k) => {
        const cm = new THREE.MeshBasicMaterial({ map: tex(chipCanvas(s, big, sm)), transparent: true, side: THREE.DoubleSide });
        keep.push(cm);
        const chip = new THREE.Mesh(chipGeo, cm);
        scene.add(chip);
        chips.push({ m: chip, at: i + (k ? 0.28 : -0.1), side: k ? 1 : -1 });
      });
    });

    // faint speed lines and dust
    const lines = small ? 90 : 220;
    const lp = new Float32Array(lines * 6);
    const length = sections.length * step + 40;
    for (let i = 0; i < lines; i++) {
      const lx = (Math.random() - 0.5) * 70, ly = Math.random() * 22 - 5, lz = -Math.random() * length + 16, len = 0.6 + Math.random() * 3.4;
      lp.set([lx, ly, lz, lx, ly, lz - len], i * 6);
    }
    const lineGeo = new THREE.BufferGeometry();
    lineGeo.setAttribute("position", new THREE.BufferAttribute(lp, 3));
    const lineMat = new THREE.LineBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.22 });
    keep.push(lineGeo, lineMat);
    scene.add(new THREE.LineSegments(lineGeo, lineMat));

    let eased = 0;
    const a = new THREE.Color(), b = new THREE.Color();
    return {
      resize(w, h) {
        camera.aspect = w / h;
        camera.fov = camera.aspect < 0.9 ? 66 : 46;
        camera.updateProjectionMatrix();
      },
      frame(time, dt) {
        const target = progressRef.current * (sections.length - 1);
        eased = still || !dt ? target : eased + (target - eased) * Math.min(1, dt * 4.5);
        const i = Math.max(0, Math.min(sections.length - 1, Math.floor(eased)));
        const j = Math.min(sections.length - 1, i + 1);
        sky.copy(a.set(sections[i].sky)).lerp(b.set(sections[j].sky), eased - i);
        renderer.setClearColor(sky, 1);
        (scene.fog as T.Fog).color.copy(sky);

        // the camera rides above the road, banking gently from side to side
        const z = -eased * step;
        const bank = Math.sin(eased * 1.35);
        camera.position.set(bank * 3.4 + (pointer.inside ? pointer.x * 1.2 : 0), 10.5 - Math.abs(Math.sin(eased * Math.PI)) * 2.4 + (pointer.inside ? pointer.y * 0.8 : 0), z + 10.5);
        camera.up.set(bank * 0.16, 1, 0);
        camera.lookAt(bank * 0.6, 0, z - 1.4);

        for (const c of chips) {
          const near = Math.max(0, 1 - Math.abs(eased - c.at) / 0.9);
          const lift = near * near * (3 - 2 * near);
          c.m.position.set(c.side * (1.9 + lift * (small ? 0.2 : 2.3)), 0.15 + lift * 3.1 + Math.sin(time * 1.2 + c.at * 5) * 0.12, -c.at * step + (c.side > 0 ? 2.4 : -0.6));
          c.m.rotation.set(-Math.PI / 2 + lift * 1.05, 0, c.side * (1 - lift) * 0.12);
          c.m.rotation.y = -c.side * lift * 0.28;
          c.m.scale.setScalar(0.6 + lift * 0.32);
        }
        renderer.render(scene, camera);
      },
      dispose() { keep.forEach(k => k.dispose()); },
    };
  };
}
