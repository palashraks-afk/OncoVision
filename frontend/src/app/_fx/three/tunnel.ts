// Effect 7, the hyperspace tunnel. A round tube lined with report tiles. Scrolling flies down it toward the light at
// the far end, and the tiles stretch into streaks with speed.

import type { Ctx, SceneApi } from "./stage";

export function warpTunnel(progressRef: { current: number }, tiles: [string, string][]) {
  return async ({ THREE, renderer, pointer, small, still }: Ctx): Promise<SceneApi> => {
    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(78, 1, 0.1, 200);

    const styles = [
      ["#fbfdfd", "#08242a"], ["#ff5a5f", "#2a0507"], ["#0b6e74", "#eaf6f4"], ["#08242a", "#8fd8cc"],
      ["#8fd8cc", "#08242a"], ["#f2c14e", "#3a2a02"], ["#e6efef", "#0b6e74"], ["#b8262f", "#fff0f0"],
    ];
    const textures = Array.from({ length: 24 }, (_, i) => {
      const c = document.createElement("canvas");
      c.width = 384; c.height = 512;
      const x = c.getContext("2d")!;
      const [bg, ink] = styles[i % styles.length];
      const [big, small_] = tiles[i % tiles.length];
      x.fillStyle = bg; x.fillRect(0, 0, 384, 512);
      x.fillStyle = ink;
      x.globalAlpha = 0.25;
      if (i % 3 === 0) for (let r = 0; r < 9; r++) x.fillRect(30, 60 + r * 28, 200 + ((r * 67) % 120), 9);
      if (i % 3 === 1) { x.beginPath(); x.arc(270, 150, 96, 0, Math.PI * 2); x.fill(); }
      if (i % 3 === 2) for (let r = 0; r < 14; r++) { const h = 30 + ((r * 53) % 150); x.fillRect(30 + r * 23, 270 - h, 14, h); }
      x.globalAlpha = 1;
      let fs = 112;
      do { x.font = `800 ${fs}px system-ui, sans-serif`; fs -= 6; } while (x.measureText(big).width > 330 && fs > 40);
      x.fillText(big, 28, 376);
      x.font = "600 30px system-ui, sans-serif";
      const words = small_.split(" ");
      let line = "", y = 420;
      for (const w of words) {
        if (x.measureText(line + w).width > 328) { x.fillText(line, 30, y); line = ""; y += 36; }
        line += w + " ";
      }
      x.fillText(line, 30, y);
      const t = new THREE.CanvasTexture(c);
      t.colorSpace = THREE.SRGBColorSpace;
      t.anisotropy = 8;
      return t;
    });

    const around = small ? 10 : 14, deep = 26, radius = 7, gap = 6.2, length = deep * gap;
    const planeGeo = new THREE.PlaneGeometry(((Math.PI * 2 * radius) / around) * 0.9, gap * 0.9);
    const mats = textures.map(map => new THREE.MeshBasicMaterial({ map, side: THREE.DoubleSide, transparent: true }));
    const tilesArr: { m: InstanceType<typeof THREE.Mesh>; z: number }[] = [];
    const world = new THREE.Group();
    for (let d = 0; d < deep; d++) {
      for (let a = 0; a < around; a++) {
        const m = new THREE.Mesh(planeGeo, mats[(a * 5 + d * 7) % mats.length]);
        const ang = ((a + (d % 2) * 0.5) / around) * Math.PI * 2;
        m.position.set(Math.cos(ang) * radius, Math.sin(ang) * radius, -d * gap);
        // lie flat along the wall, long side down the tunnel, facing the centre line
        const radial = new THREE.Vector3(-Math.cos(ang), -Math.sin(ang), 0);
        const along = new THREE.Vector3(0, 0, -1);
        const side = new THREE.Vector3().crossVectors(along, radial);
        m.quaternion.setFromRotationMatrix(new THREE.Matrix4().makeBasis(side, along, radial));
        world.add(m);
        tilesArr.push({ m, z: -d * gap });
      }
    }
    scene.add(world);
    scene.fog = new THREE.Fog(0xf4fbfa, 28, 118);
    renderer.setClearColor(0xf4fbfa, 1);

    let eased = 0, speed = 0;
    return {
      resize(w, h) {
        camera.aspect = w / h;
        camera.updateProjectionMatrix();
      },
      frame(time, dt) {
        const target = progressRef.current * length * 1.6;
        const before = eased;
        eased = still || !dt ? target : eased + (target - eased) * Math.min(1, dt * 4);
        const v = dt ? Math.abs(eased - before) / dt : 0;
        speed += (Math.min(1, v / 110) - speed) * 0.12;
        const drift = still ? 0 : time * 1.4;
        for (const t of tilesArr) {
          const z = ((((t.z + eased + drift) % length) + length) % length) - length + 6;
          t.m.position.z = z;
          t.m.scale.y = 1 + speed * 2.2;
        }
        world.rotation.z = time * 0.035 + eased * 0.006;
        camera.fov = 78 + speed * 26;
        camera.updateProjectionMatrix();
        camera.position.x = pointer.inside ? pointer.x * 1.1 : 0;
        camera.position.y = pointer.inside ? pointer.y * 1.1 : 0;
        camera.lookAt(0, 0, -30);
        renderer.render(scene, camera);
      },
      dispose() {
        planeGeo.dispose();
        mats.forEach(m => m.dispose());
        textures.forEach(t => t.dispose());
      },
    };
  };
}
