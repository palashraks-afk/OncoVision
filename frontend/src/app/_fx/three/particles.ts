// Effect 4, particle disintegration. The Oncovision mark rebuilt in 3D from tens of thousands of lit points.
// The pointer blows the points off the surface along a fluid-looking swirl; they drift back. All motion runs on the GPU.

import type * as T from "three";
import type { Ctx, SceneApi } from "./stage";

const TRAIL = 14;

export async function particleSculpture({ THREE, renderer, pointer, small, still }: Ctx): Promise<SceneApi> {
  const { MeshSurfaceSampler } = await import("three/examples/jsm/math/MeshSurfaceSampler.js");
  const total = small ? 38000 : 110000;
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(32, 1, 0.1, 100);
  camera.position.set(0, 0, 8.4);

  // the mark: an open ring, a drop, and the flag dot
  const ring = new THREE.TorusGeometry(1.55, 0.26, 40, 180, Math.PI * 1.72);
  ring.rotateZ(Math.PI * 0.36);
  const dropPts: T.Vector2[] = [];
  for (let i = 0; i <= 60; i++) {
    const t = i / 60; // 0 bottom, 1 tip
    const y = -0.78 + t * 1.62;
    // round belly below, then a shoulder that draws in to a soft point
    const r = t < 0.4 ? 0.66 * Math.sqrt(Math.max(0, 1 - Math.pow((t - 0.4) / 0.4, 2))) : 0.66 * Math.pow(Math.max(0, 1 - Math.pow((t - 0.4) / 0.6, 1.55)), 1.2);
    dropPts.push(new THREE.Vector2(Math.max(0.001, r), y));
  }
  const drop = new THREE.LatheGeometry(dropPts, 72);
  drop.computeVertexNormals();
  const flag = new THREE.SphereGeometry(0.34, 48, 32);
  flag.translate(1.17, 1.24, 0);

  const parts: [T.BufferGeometry, number, number][] = [[ring, 0.6, 0], [drop, 0.31, 1], [flag, 0.09, 1]];
  const pos = new Float32Array(total * 3), nor = new Float32Array(total * 3), tint = new Float32Array(total), seed = new Float32Array(total);
  let k = 0;
  const p = new THREE.Vector3(), n = new THREE.Vector3();
  for (const [geo, share, red] of parts) {
    const mesh = new THREE.Mesh(geo);
    const sampler = new MeshSurfaceSampler(mesh).build();
    const count = Math.min(total - k, Math.round(total * share));
    for (let i = 0; i < count; i++, k++) {
      sampler.sample(p, n);
      const jitter = Math.random() < 0.06 ? Math.random() * 0.14 : Math.random() * 0.012;
      pos.set([p.x + n.x * jitter, p.y + n.y * jitter, p.z + n.z * jitter], k * 3);
      nor.set([n.x, n.y, n.z], k * 3);
      tint[k] = red;
      seed[k] = Math.random();
    }
    geo.dispose();
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  geo.setAttribute("normal", new THREE.BufferAttribute(nor, 3));
  geo.setAttribute("tint", new THREE.BufferAttribute(tint, 1));
  geo.setAttribute("seed", new THREE.BufferAttribute(seed, 1));

  const trail = Array.from({ length: TRAIL }, () => new THREE.Vector3(99, 99, 0)); // x, y, strength
  const mat = new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: true,
    uniforms: { uTime: { value: 0 }, uTrail: { value: trail }, uSize: { value: 1 } },
    vertexShader: `
      attribute float tint; attribute float seed;
      uniform float uTime; uniform vec3 uTrail[${TRAIL}]; uniform float uSize;
      varying vec3 vCol; varying float vA;
      vec3 swirl(vec3 p){ return vec3(
        sin(p.y*2.3+uTime*.9)+sin(p.z*3.7-uTime*.6),
        sin(p.z*2.1+uTime*.7)+sin(p.x*3.3+uTime*.8),
        sin(p.x*2.7-uTime*.8)+sin(p.y*3.1+uTime*.5)); }
      void main(){
        vec3 p = position;
        vec4 world = modelMatrix * vec4(p,1.0);
        float blow = 0.0; vec2 away = vec2(0.0);
        for(int i=0;i<${TRAIL};i++){
          vec2 d = world.xy - uTrail[i].xy;
          float f = uTrail[i].z * smoothstep(0.95, 0.0, length(d));
          blow += f; away += normalize(d + 0.0001) * f;
        }
        blow = clamp(blow, 0.0, 1.35);
        vec3 s = swirl(position*1.4 + seed*6.0);
        p += normal * blow * (0.25 + seed*0.9) + s * blow * 0.34 + vec3(away*0.35, blow*seed*0.5);
        p += normal * sin(uTime*1.3 + seed*40.0) * 0.006;
        vec3 wn = normalize(mat3(modelMatrix) * normal);
        float key = max(dot(wn, normalize(vec3(-0.5,0.75,0.65))),0.0);
        float rim = pow(1.0 - abs(wn.z), 2.2);
        vec3 pale = mix(vec3(0.16,0.34,0.38), vec3(0.93,0.99,0.98), key) + vec3(0.30,0.80,0.72)*rim*0.55;
        vec3 red = mix(vec3(0.42,0.04,0.08), vec3(1.0,0.40,0.42), key) + vec3(1.0,0.55,0.5)*rim*0.5;
        vCol = mix(pale, red, tint) + blow*0.18;
        vA = 1.0 - clamp(blow*0.35, 0.0, 0.6)*seed;
        vec4 mv = modelViewMatrix * vec4(p,1.0);
        gl_Position = projectionMatrix * mv;
        gl_PointSize = uSize * (0.7 + seed*0.75) * (8.4 / -mv.z);
      }`,
    fragmentShader: `
      varying vec3 vCol; varying float vA;
      void main(){ vec2 c = gl_PointCoord - 0.5; float d = dot(c,c); if(d>0.25) discard;
        gl_FragColor = vec4(vCol, vA * smoothstep(0.25, 0.12, d)); }`,
  });
  const cloud = new THREE.Points(geo, mat);
  scene.add(cloud);

  let head = 0;
  const target = new THREE.Vector2(99, 99), smooth = new THREE.Vector2(99, 99);

  return {
    resize(w, h) {
      camera.aspect = w / h;
      camera.position.z = Math.max(8.4, 7.4 / camera.aspect);
      camera.updateProjectionMatrix();
      mat.uniforms.uSize.value = renderer.getPixelRatio() * (small ? 1.7 : 1.55) * Math.min(1.35, Math.max(0.75, h / 640));
    },
    frame(time, dt) {
      mat.uniforms.uTime.value = time;
      const halfH = Math.tan((camera.fov * Math.PI) / 360) * camera.position.z;
      // with no pointer, a slow wisp circles the mark so the effect is visible on touch screens too
      if (pointer.inside) target.set(pointer.x * halfH * camera.aspect, pointer.y * halfH);
      else if (small && !still) target.set(Math.cos(time * 0.7) * 1.5, Math.sin(time * 0.7) * 1.5);
      else target.set(99, 99);
      const jump = smooth.distanceTo(target) > 20;
      if (jump) smooth.copy(target); else smooth.lerp(target, 0.35);
      head = (head + 1) % TRAIL;
      trail[head].set(smooth.x, smooth.y, target.x > 90 ? 0 : 0.95);
      for (const v of trail) v.z *= Math.pow(0.07, dt);
      cloud.rotation.y = Math.sin(time * 0.35) * 0.55 + (pointer.inside ? pointer.x * 0.18 : 0);
      cloud.rotation.x = Math.sin(time * 0.23) * 0.08 - (pointer.inside ? pointer.y * 0.12 : 0);
      renderer.render(scene, camera);
    },
    dispose() { geo.dispose(); mat.dispose(); },
  };
}
