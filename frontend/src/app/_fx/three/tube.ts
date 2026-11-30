// Effect 6, the 3D product flip. A glass blood tube with a printed label. Scrolling spins and tumbles it, and the
// label is swapped while it faces away. Red cells drift around it.

import { redCellGeometry, studio, type Ctx, type SceneApi, type Three } from "./stage";

export const TUBE_LABELS = [
  { code: "HGB", name: "Haemoglobin", value: "11.2", unit: "g/dL", bg: "#0b6e74", note: "On every complete blood count. Below 13 for men or 12 for women means anaemia." },
  { code: "FERRITIN", name: "Ferritin", value: "18", unit: "ng/mL", bg: "#b8262f", note: "Stored iron, often not ordered. Anaemia with ferritin under 45 is the guideline red flag." },
  { code: "MCV", name: "Red cell size", value: "86", unit: "fL", bg: "#12323b", note: "Normal-sized cells can still be short of iron. Checking only small ones misses about 3 in 4." },
];

function labelCanvas(l: (typeof TUBE_LABELS)[number]) {
  const c = document.createElement("canvas");
  c.width = 1536; c.height = 640;
  const x = c.getContext("2d")!;
  x.fillStyle = "#fbfdfd"; x.fillRect(0, 0, c.width, c.height);
  x.fillStyle = l.bg; x.fillRect(0, 0, c.width, 96);
  x.fillRect(0, c.height - 34, c.width, 34);
  const mid = c.width / 2;
  x.textAlign = "center";
  x.fillStyle = "#ffffff"; x.font = "700 52px ui-monospace, Menlo, Consolas, monospace";
  x.fillText("EXAMPLE", mid, 66);
  x.fillStyle = l.bg; x.font = "800 82px system-ui, sans-serif";
  x.fillText(l.code, mid, 226);
  x.fillStyle = "#08242a"; x.font = "800 176px ui-monospace, Menlo, Consolas, monospace";
  x.fillText(l.value, mid, 440);
  x.fillStyle = "#55707a"; x.font = "600 60px system-ui, sans-serif";
  x.fillText(l.unit, mid, 538);
  // barcode on the back of the label
  x.fillStyle = "#08242a";
  for (let i = 0, p = 70; p < 330; i++) { const w = 3 + ((i * 7) % 5) * 3; x.fillRect(p, 190, w, 300); p += w + 5 + (i % 3) * 3; }
  return c;
}

export function tubeFlip(progressRef: { current: number }, onLabel: (i: number) => void) {
  return async ({ THREE, renderer, pointer, small, still }: Ctx): Promise<SceneApi> => {
    const T: Three = THREE;
    const scene = new T.Scene();
    const camera = new T.PerspectiveCamera(28, 1, 0.1, 100);
    camera.position.set(0, 0, 13);
    scene.environment = await studio(T, renderer);
    renderer.toneMapping = T.ACESFilmicToneMapping;
    const key = new T.DirectionalLight(0xffffff, 1.6);
    key.position.set(-3, 5, 6);
    scene.add(key);

    const tube = new T.Group();
    const glass = new T.MeshPhysicalMaterial({ color: 0xffffff, roughness: 0.06, transmission: 1, thickness: 0.4, ior: 1.45, transparent: true, envMapIntensity: 1.2, side: T.DoubleSide, depthWrite: false });
    const body = new T.Mesh(new T.CylinderGeometry(1, 1, 5, 72, 1, true), glass);
    const base = new T.Mesh(new T.SphereGeometry(1, 72, 36, 0, Math.PI * 2, Math.PI / 2, Math.PI / 2), glass);
    base.position.y = -2.5;
    const bloodMat = new T.MeshPhysicalMaterial({ color: 0x8e0f18, roughness: 0.22, clearcoat: 1 });
    const blood = new T.Mesh(new T.CylinderGeometry(0.9, 0.9, 3.5, 72), bloodMat);
    blood.position.y = -0.85;
    const bloodBase = new T.Mesh(new T.SphereGeometry(0.9, 72, 36, 0, Math.PI * 2, Math.PI / 2, Math.PI / 2), bloodMat);
    bloodBase.position.y = -2.6;
    const capMat = new T.MeshPhysicalMaterial({ color: 0x0b6e74, roughness: 0.35, clearcoat: 0.8 });
    const cap = new T.Mesh(new T.CylinderGeometry(1.14, 1.14, 0.95, 72), capMat);
    cap.position.y = 2.85;
    const ridge = new T.Mesh(new T.TorusGeometry(1.14, 0.06, 16, 96), capMat);
    ridge.rotation.x = Math.PI / 2;
    ridge.position.y = 2.4;

    const textures = TUBE_LABELS.map(l => {
      const t = new T.CanvasTexture(labelCanvas(l));
      t.colorSpace = T.SRGBColorSpace;
      t.anisotropy = renderer.capabilities.getMaxAnisotropy();
      return t;
    });
    const labelMat = new T.MeshPhysicalMaterial({ map: textures[0], roughness: 0.55, clearcoat: 0.35 });
    // theta starts at the back so the middle of the printed canvas faces the camera
    const label = new T.Mesh(new T.CylinderGeometry(1.015, 1.015, 2.65, 96, 1, true, Math.PI, Math.PI * 2), labelMat);
    label.position.y = -0.35;
    tube.add(blood, bloodBase, label, body, base, cap, ridge);
    scene.add(tube);

    const cellGeo = redCellGeometry(T, 36);
    const cellMat = new T.MeshPhysicalMaterial({ color: 0xff5a5f, roughness: 0.35, clearcoat: 0.8 });
    const floaters = Array.from({ length: small ? 8 : 18 }, (_, i) => {
      const m = new T.Mesh(cellGeo, cellMat);
      const side = i % 2 ? 1 : -1;
      m.userData = { x: side * (3 + ((i * 37) % 46) / 10), y: ((i * 53) % 90) / 10 - 4.5, z: (side < 0 ? -6 : -3) + ((i * 29) % 40) / 10, s: 0.22 + ((i * 17) % 30) / 100 };
      m.scale.setScalar(m.userData.s);
      scene.add(m);
      return m;
    });

    let shown = 0, eased = 0;
    return {
      resize(w, h) {
        camera.aspect = w / h;
        // the whole tube, cap to tip, stays in frame with room to tumble
        camera.position.z = camera.aspect < 0.8 ? 21 : 18;
        camera.updateProjectionMatrix();
      },
      frame(time, dt) {
        const target = progressRef.current * (TUBE_LABELS.length - 1);
        eased = still || !dt ? target : eased + (target - eased) * Math.min(1, dt * 5);
        // one full turn between neighbouring labels; ease so it rests facing forward on each label
        const i = Math.floor(eased), f = eased - i;
        const turn = f < 0.5 ? 4 * f * f * f : 1 - Math.pow(-2 * f + 2, 3) / 2;
        const spin = (i + turn) * Math.PI * 2;
        const mid = Math.sin(turn * Math.PI);
        tube.rotation.y = spin + Math.sin(time * 0.7) * 0.22 + (pointer.inside ? pointer.x * 0.25 : 0);
        tube.rotation.z = -0.16 + mid * 0.9 + Math.sin(time * 0.5) * 0.04;
        tube.rotation.x = 0.1 + mid * 0.35 - (pointer.inside ? pointer.y * 0.18 : 0);
        tube.position.y = Math.sin(time * 1.1) * 0.12 + mid * 0.35;
        tube.scale.setScalar(1 - mid * 0.08);
        const next = Math.min(TUBE_LABELS.length - 1, i + (turn > 0.5 ? 1 : 0));
        if (next !== shown) {
          shown = next;
          labelMat.map = textures[next];
          labelMat.needsUpdate = true;
          onLabel(next);
        }
        floaters.forEach((m, k) => {
          const u = m.userData;
          m.position.set(u.x + Math.sin(time * 0.4 + k) * 0.3, ((u.y + eased * (1.4 + (k % 3) * 0.5) + time * 0.12 + 4.5) % 9) - 4.5, u.z);
          m.rotation.set(time * 0.3 + k, time * 0.2 + k * 2 + eased * 2, k);
        });
        renderer.render(scene, camera);
      },
      dispose() {
        textures.forEach(t => t.dispose());
        [body.geometry, base.geometry, blood.geometry, bloodBase.geometry, cap.geometry, ridge.geometry, label.geometry, cellGeo].forEach(g => g.dispose());
        [glass, bloodMat, capMat, labelMat, cellMat].forEach(m => m.dispose());
        scene.environment?.dispose();
      },
    };
  };
}
