// Effect 1, the liquid cursor reveal. Two pictures of the same blood report. The top one looks routine. The pointer
// stirs a fluid mask (a fading trail bent by moving noise) that opens onto the second picture, where the two numbers
// that matter are flagged.

import type { Ctx, SceneApi } from "./stage";

const W = 1200, H = 900;
const ROWS: [string, string, string, string, boolean][] = [
  ["White blood cells", "6.4", "10^3/uL", "4.0 - 11.0", false],
  ["Haemoglobin", "11.2", "g/dL", "13.0 - 17.0", true],
  ["Mean cell volume", "86", "fL", "80 - 100", false],
  ["Platelets", "262", "10^3/uL", "150 - 400", false],
  ["Ferritin", "18", "ng/mL", "30 - 400", true],
  ["Glucose", "94", "mg/dL", "70 - 99", false],
];

function sheet(hidden: boolean) {
  const c = document.createElement("canvas");
  c.width = W; c.height = H;
  const x = c.getContext("2d")!;
  x.fillStyle = hidden ? "#08242a" : "#fbfdfd";
  x.fillRect(0, 0, W, H);
  const ink = hidden ? "#eaf6f4" : "#08242a", soft = hidden ? "#7fa7a8" : "#7b8d90", line = hidden ? "rgba(143,216,204,0.18)" : "#dfe9e9";
  x.fillStyle = ink; x.font = "800 52px system-ui, sans-serif";
  x.fillText(hidden ? "WHAT THE SHEET DOESN'T SAY" : "ROUTINE BLOOD PANEL", 70, 105);
  x.fillStyle = soft; x.font = "500 26px ui-monospace, Menlo, Consolas, monospace";
  x.fillText("Example report, not a real person", 70, 150);
  ROWS.forEach(([name, value, unit, range, flag], i) => {
    const y = 250 + i * 90;
    x.fillStyle = line; x.fillRect(70, y - 58, W - 140, 2);
    const hot = hidden && flag;
    if (hot) { x.fillStyle = "#ff5a5f"; x.beginPath(); x.roundRect(52, y - 50, W - 104, 76, 14); x.fill(); }
    x.fillStyle = hot ? "#2a0507" : hidden ? soft : ink;
    x.font = `${hot ? 800 : 500} 34px system-ui, sans-serif`;
    x.fillText(name, 78, y);
    x.font = "700 40px ui-monospace, Menlo, Consolas, monospace";
    x.fillText(value, 560, y);
    x.font = "400 26px ui-monospace, Menlo, Consolas, monospace";
    x.fillStyle = hot ? "#2a0507" : soft;
    x.fillText(unit, 700, y);
    x.fillText(range, 880, y);
    if (hot) { x.font = "800 38px ui-monospace, Menlo, Consolas, monospace"; x.fillText("LOW", 1055, y + 2); }
  });
  x.fillStyle = hidden ? "#8fd8cc" : soft;
  x.font = "600 29px system-ui, sans-serif";
  if (hidden) {
    x.fillText("Anaemia + ferritin under 45 = iron-deficiency anaemia.", 70, 818);
    x.fillText("A US guideline says: find out where the iron is going.", 70, 860);
  } else x.fillText("Most values are within range.", 70, 840);
  return c;
}

export function liquidReveal(allRef: { current: boolean }) {
  return ({ THREE, renderer, pointer, still }: Ctx): SceneApi => {
    const scene = new THREE.Scene();
    const camera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
    const tex = (c: HTMLCanvasElement) => { const t = new THREE.CanvasTexture(c); t.anisotropy = 8; return t; };
    const top = tex(sheet(false)), under = tex(sheet(true));
    const trail = document.createElement("canvas");
    trail.width = 384; trail.height = 288;
    const tx = trail.getContext("2d")!;
    tx.fillStyle = "#000"; tx.fillRect(0, 0, 384, 288);
    const trailTex = new THREE.CanvasTexture(trail);
    const mat = new THREE.ShaderMaterial({
      uniforms: { uTop: { value: top }, uUnder: { value: under }, uTrail: { value: trailTex }, uTime: { value: 0 }, uAll: { value: 0 } },
      vertexShader: "varying vec2 vUv; void main(){ vUv=uv; gl_Position=vec4(position.xy,0.0,1.0); }",
      fragmentShader: `
        uniform sampler2D uTop, uUnder, uTrail; uniform float uTime, uAll; varying vec2 vUv;
        float h(vec2 p){ return fract(sin(dot(p,vec2(127.1,311.7)))*43758.5453); }
        float n(vec2 p){ vec2 i=floor(p), f=fract(p); f=f*f*(3.-2.*f);
          return mix(mix(h(i),h(i+vec2(1,0)),f.x), mix(h(i+vec2(0,1)),h(i+vec2(1,1)),f.x), f.y); }
        float fbm(vec2 p){ return .55*n(p)+.3*n(p*2.1)+.15*n(p*4.3); }
        void main(){
          vec2 warp = vec2(fbm(vUv*4.0 + uTime*0.35), fbm(vUv*4.0 - uTime*0.28 + 7.0)) - 0.5;
          vec2 warp2 = vec2(fbm(vUv*9.0 + warp*3.0 + uTime*0.2), fbm(vUv*9.0 - warp*3.0 - uTime*0.2)) - 0.5;
          float m = texture2D(uTrail, vUv + warp*0.16 + warp2*0.05).r;
          m = max(m, uAll);
          float open = smoothstep(0.30, 0.36, m);
          float edge = smoothstep(0.20, 0.31, m) * (1.0 - smoothstep(0.34, 0.46, m)) * (1.0 - uAll);
          vec2 bend = warp2 * edge * 0.035;
          vec4 a = texture2D(uTop, vUv + bend), b = texture2D(uUnder, vUv - bend);
          vec3 col = mix(a.rgb, b.rgb, open);
          col = mix(col, vec3(1.0,0.35,0.37), edge*0.75);
          col += vec3(0.56,0.85,0.8) * pow(edge, 3.0) * 0.5;
          gl_FragColor = vec4(col, 1.0);
        }`,
    });
    const quad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), mat);
    scene.add(quad);

    let lx = -9, ly = -9, idle = 0;
    return {
      frame(time, dt) {
        tx.globalCompositeOperation = "source-over";
        tx.fillStyle = `rgba(0,0,0,${Math.min(0.2, (dt || 0.016) * 1.9)})`;
        tx.fillRect(0, 0, 384, 288);
        let px = pointer.x, py = pointer.y, on = pointer.inside;
        idle = on ? 0 : idle + (dt || 0);
        if (!on && idle > 2.5 && !still) { px = Math.sin(time * 0.8) * 0.62; py = Math.sin(time * 1.7) * 0.42; on = true; } // invite on touch screens
        if (on) {
          const cx = ((px + 1) / 2) * 384, cy = ((1 - py) / 2) * 288;
          const from = lx < 0 ? [cx, cy] : [lx, ly];
          const dist = Math.hypot(cx - from[0], cy - from[1]);
          const steps = Math.min(24, Math.ceil(dist / 6) + 1);
          tx.globalCompositeOperation = "lighter";
          for (let s = 1; s <= steps; s++) {
            const x = from[0] + ((cx - from[0]) * s) / steps, y = from[1] + ((cy - from[1]) * s) / steps;
            const r = 34 + Math.min(34, dist * 1.1);
            const g = tx.createRadialGradient(x, y, 0, x, y, r);
            g.addColorStop(0, "rgba(255,255,255,0.34)");
            g.addColorStop(1, "rgba(255,255,255,0)");
            tx.fillStyle = g;
            tx.beginPath(); tx.arc(x, y, r, 0, Math.PI * 2); tx.fill();
          }
          lx = cx; ly = cy;
        } else lx = -9;
        trailTex.needsUpdate = true;
        mat.uniforms.uTime.value = time;
        const want = allRef.current || still ? 1 : 0;
        mat.uniforms.uAll.value = still ? want : mat.uniforms.uAll.value + (want - mat.uniforms.uAll.value) * 0.12;
        renderer.render(scene, camera);
      },
      dispose() { top.dispose(); under.dispose(); trailTex.dispose(); mat.dispose(); quad.geometry.dispose(); },
    };
  };
}
