// Effect 5, the genie warp. Large editorial cards pour through a funnel: as each one enters or leaves the screen its
// whole surface, text included, is pulled into a curved neck, like a window minimising on a Mac. Scroll speed adds a bow.

import { MONO, SANS, box, canvas, wrap } from "./draw";
import type { Ctx, SceneApi } from "./stage";

export type GenieCard = { kicker: string; big: string; title: string; body: string; bg: string; ink: string; accent: string; art: "cells" | "bars" | "line" | "cut" };

// wide cards on a desk, tall ones with larger type on a phone
const WIDE = { w: 1400, h: 880 }, TALL = { w: 900, h: 1320 };

function cardCanvas(card: GenieCard, tall: boolean) {
  const { w: W, h: H } = tall ? TALL : WIDE;
  const { c, x } = canvas(W, H);
  box(x, 0, 0, W, H, 44, card.bg);
  x.fillStyle = card.accent; x.strokeStyle = card.accent;
  x.save();
  if (tall) { x.translate(900 - 1360 * 0.56, 1300 - 640 * 0.56); x.scale(0.56, 0.56); } // the picture sits in the foot
  if (card.art === "cells")
    for (let i = 0; i < 46; i++) {
      const px = 900 + ((i * 167) % 440), py = 90 + ((i * 113) % 520), r = 24 + ((i * 29) % 40);
      x.globalAlpha = 0.28 + ((i * 7) % 6) / 9;
      x.beginPath(); x.ellipse(px, py, r, r * (0.55 + ((i * 5) % 5) / 11), i, 0, Math.PI * 2); x.fill();
      x.globalAlpha = 0.5; x.fillStyle = card.bg;
      x.beginPath(); x.ellipse(px, py, r * 0.42, r * 0.24, i, 0, Math.PI * 2); x.fill();
      x.fillStyle = card.accent;
    }
  if (card.art === "bars")
    for (let i = 0; i < 12; i++) { const h = 90 + i * 34; x.globalAlpha = i % 4 === 3 ? 1 : 0.3; box(x, 840 + i * 42, 620 - h, 28, h, 10, card.accent); }
  if (card.art === "line") {
    x.lineWidth = 12; x.lineCap = "round";
    for (let l = 0; l < 4; l++) { x.globalAlpha = 1 - l * 0.22; x.beginPath(); for (let p = 0; p <= 60; p++) { const px = 820 + p * 8.6, py = 200 + l * 105 + Math.sin(p * 0.2 + l * 1.7) * 68; if (p) x.lineTo(px, py); else x.moveTo(px, py); } x.stroke(); }
  }
  if (card.art === "cut") {
    x.lineWidth = 8; x.globalAlpha = 0.9;
    x.beginPath(); x.moveTo(860, 600); x.lineTo(1330, 120); x.stroke();
    for (let i = 0; i < 90; i++) { const px = 860 + ((i * 97) % 470), py = 120 + ((i * 61) % 480); x.globalAlpha = py < 600 - (px - 860) * 1.02 ? 1 : 0.2; x.beginPath(); x.arc(px, py, 11, 0, Math.PI * 2); x.fill(); }
  }
  x.restore();
  x.globalAlpha = 1;
  if (tall) {
    x.fillStyle = card.accent; x.font = `700 44px ${MONO}`;
    x.fillText(card.kicker.toUpperCase(), 64, 106);
    x.fillStyle = card.ink; x.font = `800 ${card.big.length > 4 ? 170 : 230}px ${SANS}`;
    x.fillText(card.big, 56, 340);
    x.font = `800 72px ${SANS}`;
    const after = wrap(x, card.title, 64, 460, 780, 82);
    x.font = `500 48px ${SANS}`; x.globalAlpha = 0.9;
    wrap(x, card.body, 64, after + 30, 780, 66);
    x.globalAlpha = 1;
    return c;
  }
  x.fillStyle = card.accent; x.font = `700 38px ${MONO}`;
  x.fillText(card.kicker.toUpperCase(), 80, 112);
  x.fillStyle = card.ink; x.font = `800 ${card.big.length > 6 ? 150 : 210}px ${SANS}`;
  x.fillText(card.big, 72, 340);
  x.font = `800 62px ${SANS}`;
  const y = wrap(x, card.title, 80, 480, 760, 70);
  x.font = `500 38px ${SANS}`; x.globalAlpha = 0.85;
  wrap(x, card.body, 80, Math.max(y + 34, 660), 1180, 54);
  x.globalAlpha = 1;
  return c;
}

export function genieStack(progressRef: { current: number }, cards: GenieCard[]) {
  return ({ THREE, renderer, small, still }: Ctx): SceneApi => {
    const { w: W, h: H } = small ? TALL : WIDE;
    const scene = new THREE.Scene();
    // screen-space: x and y run -1..1 and the shader does all the bending
    const camera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
    const geo = new THREE.PlaneGeometry(1, 1, 60, 90);
    const items = cards.map(card => {
      const map = new THREE.CanvasTexture(cardCanvas(card, small));
      map.anisotropy = renderer.capabilities.getMaxAnisotropy();
      const mat = new THREE.ShaderMaterial({
        transparent: true,
        side: THREE.DoubleSide,
        uniforms: { uMap: { value: map }, uY: { value: 0 }, uSize: { value: new THREE.Vector2(1, 1) }, uBend: { value: 0 }, uNeck: { value: 0 }, uStart: { value: small ? -0.5 : -0.12 } },
        vertexShader: `
          uniform float uY, uBend, uNeck, uStart; uniform vec2 uSize; varying vec2 vUv; varying float vShade;
          void main(){
            vUv = uv;
            float y = uY + position.y * uSize.y;
            float x = position.x * uSize.x;
            // below the fold the card drains into a neck; above it, a gentler one
            float low = smoothstep(uStart, uStart - 1.13, y);
            float high = smoothstep(0.62, 1.45, y);
            float pinch = max(low, high * 0.8);
            float wide = 1.0 - 0.9 * pinch;
            x = x * wide + uNeck * (low * low - high * high * 0.6);
            y += sin(position.x * 3.14159) * uBend * 0.16 * (1.0 - abs(position.x));
            x += sin((y + 1.0) * 3.4) * uBend * 0.07;
            y -= low * low * 0.1;
            vShade = 1.0 - pinch * 0.3 - abs(uBend) * 0.06 * sin(position.x * 9.0 + 1.0);
            gl_Position = vec4(x, y, 0.0, 1.0);
          }`,
        fragmentShader: `
          uniform sampler2D uMap; varying vec2 vUv; varying float vShade;
          void main(){ vec4 c = texture2D(uMap, vUv); if(c.a < 0.02) discard; gl_FragColor = vec4(c.rgb * vShade, c.a); }`,
      });
      const mesh = new THREE.Mesh(geo, mat);
      mesh.frustumCulled = false;
      scene.add(mesh);
      return { mesh, mat, map };
    });

    let cw = 1.3, ch = 1, aspect = 1.6, eased = 0, bend = 0;
    return {
      resize(w, h) {
        aspect = w / h;
        cw = Math.min(1.86, (Math.min(w * 0.93, 900) / w) * 2);
        ch = (cw * aspect * H) / W;
        const tallest = small ? 1.7 : 1.35;
        if (ch > tallest) { ch = tallest; cw = (ch * W) / (H * aspect); }
        items.forEach(it => it.mat.uniforms.uSize.value.set(cw, ch));
      },
      frame(time, dt) {
        const target = progressRef.current * (cards.length - 1);
        const before = eased;
        eased = still || !dt ? target : eased + (target - eased) * Math.min(1, dt * 5);
        const v = dt ? (eased - before) / dt : 0;
        bend += (Math.max(-1, Math.min(1, v * 0.7)) - bend) * 0.12;
        items.forEach((it, i) => {
          const y = (i - eased) * -(ch + 0.12);
          it.mesh.visible = Math.abs(y) < 2.6;
          it.mat.uniforms.uY.value = y + 0.04;
          it.mat.uniforms.uBend.value = still ? 0 : bend;
          it.mat.uniforms.uNeck.value = (i % 2 ? 1 : -1) * 0.34 + Math.sin(time * 0.8 + i) * 0.015;
        });
        renderer.render(scene, camera);
      },
      dispose() {
        geo.dispose();
        items.forEach(it => { it.map.dispose(); it.mat.dispose(); });
      },
    };
  };
}
