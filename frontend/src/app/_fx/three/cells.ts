// Effect 3, object momentum. A crowd of glossy 3D red cells and white cells with weight: they pull toward the middle,
// collide with each other, get knocked aside by the pointer, and a click changes the whole colour set.

import type * as T from "three";
import { redCellGeometry, studio, type Ctx, type SceneApi } from "./stage";

export const SWATCHES = [
  ["#c4121f", "#e4f1ee", "#0f8f86"],
  ["#ff8a3d", "#fff4e6", "#1c3f66"],
  ["#17a398", "#fdf0f0", "#ff5a5f"],
  ["#f2c14e", "#eaf6f4", "#b8262f"],
];

type Body = { p: T.Vector3; v: T.Vector3; r: number; q: T.Quaternion; spin: T.Vector3; kind: 0 | 1 | 2 };

export function cellPit(paletteRef: { current: number }) {
  return async ({ THREE, renderer, pointer, small, host }: Ctx): Promise<SceneApi> => {
    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(30, 1, 0.1, 100);
    camera.position.set(0, 0, 19.5);
    scene.environment = await studio(THREE, renderer);
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    const key = new THREE.DirectionalLight(0xffffff, 2.2);
    key.position.set(-4, 6, 8);
    const rim = new THREE.PointLight(0xff6a6f, 40, 30);
    rim.position.set(6, -3, 3);
    scene.add(key, rim);

    const n = small ? 34 : 62;
    const bodies: Body[] = Array.from({ length: n }, (_, i) => {
      const kind = (i % 9 === 0 ? 1 : i % 7 === 3 ? 2 : 0) as 0 | 1 | 2;
      return {
        p: new THREE.Vector3((Math.random() - 0.5) * 14, (Math.random() - 0.5) * 9, (Math.random() - 0.5) * 5),
        v: new THREE.Vector3(),
        r: kind === 0 ? 0.72 + Math.random() * 0.28 : kind === 1 ? 0.62 : 0.34,
        q: new THREE.Quaternion().random(),
        spin: new THREE.Vector3().randomDirection().multiplyScalar(0.35),
        kind,
      };
    });

    const redGeo = redCellGeometry(THREE, small ? 32 : 56);
    // a sphere keeps its shared vertices, so the bumps shade smoothly
    const whiteGeo = new THREE.SphereGeometry(1, 72, 54);
    const wp = whiteGeo.attributes.position;
    const vv = new THREE.Vector3();
    for (let i = 0; i < wp.count; i++) {
      vv.fromBufferAttribute(wp, i);
      vv.multiplyScalar(1 + 0.055 * (Math.sin(vv.x * 11) * Math.sin(vv.y * 11) * Math.sin(vv.z * 11)));
      wp.setXYZ(i, vv.x, vv.y, vv.z);
    }
    whiteGeo.computeVertexNormals();
    const dotGeo = new THREE.SphereGeometry(1, 28, 20);
    const geos = [redGeo, whiteGeo, dotGeo];
    const mats = [0, 1, 2].map(
      i => new THREE.MeshPhysicalMaterial({ color: SWATCHES[0][i], roughness: i === 1 ? 0.55 : 0.28, clearcoat: 1, clearcoatRoughness: 0.18, envMapIntensity: 0.6 }),
    );
    const meshes = [0, 1, 2].map(kind => {
      const mine = bodies.filter(b => b.kind === kind);
      const m = new THREE.InstancedMesh(geos[kind], mats[kind], mine.length);
      m.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
      scene.add(m);
      return { m, mine };
    });

    const mouse = new THREE.Vector3(99, 99, 0), prev = new THREE.Vector3(99, 99, 0), mv = new THREE.Vector3();
    const dummy = new THREE.Object3D(), d = new THREE.Vector3(), q = new THREE.Quaternion(), axis = new THREE.Vector3();
    let halfW = 8, halfH = 4.5;
    const colors = [new THREE.Color(), new THREE.Color(), new THREE.Color()];
    const click = () => (paletteRef.current = (paletteRef.current + 1) % SWATCHES.length);
    host.addEventListener("click", click);

    return {
      resize(w, h) {
        camera.aspect = w / h;
        camera.updateProjectionMatrix();
        halfH = Math.tan((camera.fov * Math.PI) / 360) * camera.position.z;
        halfW = halfH * camera.aspect;
      },
      frame(time, dt) {
        const step = dt || 0.016;
        SWATCHES[paletteRef.current].forEach((c, i) => mats[i].color.lerp(colors[i].set(c), 0.08));
        prev.copy(mouse);
        if (pointer.inside) mouse.set(pointer.x * halfW, pointer.y * halfH, 0.5);
        else mouse.set(99, 99, 0);
        mv.subVectors(mouse, prev);
        if (mv.length() > 3) mv.set(0, 0, 0);

        for (const b of bodies) {
          b.v.x += -b.p.x * 0.55 * step;
          b.v.y += -(b.p.y + 1) * 1.15 * step; // the pile rests a little low, clear of the heading
          b.v.z += -b.p.z * 1.6 * step;
          d.subVectors(b.p, mouse);
          d.z *= 0.25;
          const dist = d.length(), reach = b.r + 1.5;
          if (dist < reach) {
            d.normalize();
            b.v.addScaledVector(d, (reach - dist) * 26 * step).addScaledVector(mv, 2.6);
            b.spin.addScaledVector(d, 0.25);
          }
        }
        for (let i = 0; i < bodies.length; i++) {
          const a = bodies[i];
          for (let j = i + 1; j < bodies.length; j++) {
            const b = bodies[j];
            d.subVectors(b.p, a.p);
            const len = d.length() || 0.001, over = (a.r + b.r) * 0.86 - len;
            if (over <= 0) continue;
            d.divideScalar(len);
            a.p.addScaledVector(d, -over * 0.5);
            b.p.addScaledVector(d, over * 0.5);
            const rel = (b.v.x - a.v.x) * d.x + (b.v.y - a.v.y) * d.y + (b.v.z - a.v.z) * d.z;
            if (rel < 0) {
              a.v.addScaledVector(d, rel * 0.62);
              b.v.addScaledVector(d, -rel * 0.62);
            }
          }
        }
        for (const b of bodies) {
          b.v.multiplyScalar(Math.pow(0.32, step));
          b.p.addScaledVector(b.v, step * 2.2);
          axis.copy(b.spin);
          const s = axis.length();
          if (s > 0.001) b.q.premultiply(q.setFromAxisAngle(axis.normalize(), s * step));
          b.spin.multiplyScalar(Math.pow(0.55, step)).addScaledVector(axis, 0.12 * step);
        }
        for (const { m, mine } of meshes) {
          mine.forEach((b, i) => {
            dummy.position.copy(b.p);
            dummy.quaternion.copy(b.q);
            dummy.scale.setScalar(b.r);
            dummy.updateMatrix();
            m.setMatrixAt(i, dummy.matrix);
          });
          m.instanceMatrix.needsUpdate = true;
        }
        camera.position.x = Math.sin(time * 0.2) * 0.6;
        camera.lookAt(0, 0, 0);
        renderer.render(scene, camera);
      },
      dispose() {
        host.removeEventListener("click", click);
        geos.forEach(g => g.dispose());
        mats.forEach(m => m.dispose());
        scene.environment?.dispose();
      },
    };
  };
}
