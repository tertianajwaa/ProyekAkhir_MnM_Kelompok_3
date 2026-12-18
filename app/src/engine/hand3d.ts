import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { CalStepId, Features, RawFrame, View3DMode } from '../types/signa';
import { clamp, toQuat } from './recognition';

const RAD = Math.PI / 180;

interface FingerDef {
  pangkal: THREE.Vector3;
  arah: THREE.Vector3;
  panjang: number[];
  r: number[];
  tekukKe: THREE.Vector3;
  sudut: number[];
  titik: THREE.Vector3[];
  sumbu: THREE.Vector3;
  punggung: THREE.Vector3;
}

export interface Hand3DStateInput {
  features: Features | null;
  frame: RawFrame | null;
  mpuAvailable: boolean;
  qMap?: [number, number, number, number] | null;
  qRef: [number, number, number, number] | null;
  onInitQRef: (q: [number, number, number, number]) => void;
  mode: View3DMode;
  showAxes: boolean;
  showTrackingNodes: boolean;
  calStep: CalStepId | null;
  previewPose: number[] | null;
  recognitionPulseAt: number;
  isLive: boolean;
}

function buildFingerDefs(): FingerDef[] {
  const V = (x: number, y: number, z: number) => new THREE.Vector3(x, y, z);
  const raw = [
    {
      pangkal: V(-0.82, -1.5, -0.08),
      arah: V(-0.7, 0.71, -0.06),
      panjang: [1.15, 0.92, 0.7],
      r: [0.56, 0.4, 0.33, 0.25],
      tekukKe: V(0.8, 0.05, -0.6),
      sudut: [26, 45, 62],
    },
    {
      pangkal: V(-1.1, 0.32, 0),
      arah: V(-0.11, 1, 0),
      panjang: [1.25, 0.82, 0.66],
      r: [0.37, 0.32, 0.285, 0.235],
      tekukKe: V(0, 0, -1),
      sudut: [78, 98, 66],
    },
    {
      pangkal: V(-0.34, 0.5, 0),
      arah: V(-0.02, 1, 0),
      panjang: [1.4, 0.92, 0.7],
      r: [0.38, 0.325, 0.29, 0.24],
      tekukKe: V(0, 0, -1),
      sudut: [80, 100, 68],
    },
    {
      pangkal: V(0.43, 0.38, 0),
      arah: V(0.07, 1, 0),
      panjang: [1.3, 0.86, 0.68],
      r: [0.36, 0.31, 0.275, 0.23],
      tekukKe: V(0, 0, -1),
      sudut: [80, 100, 68],
    },
    {
      pangkal: V(1.12, 0.08, 0),
      arah: V(0.19, 1, 0),
      panjang: [1.0, 0.66, 0.58],
      r: [0.32, 0.275, 0.245, 0.205],
      tekukKe: V(0, 0, -1),
      sudut: [82, 96, 66],
    },
  ];

  return raw.map((d) => {
    d.arah.normalize();
    const titik = [d.pangkal.clone()];
    d.panjang.forEach((L) => titik.push(titik[titik.length - 1].clone().addScaledVector(d.arah, L)));
    const sumbu = new THREE.Vector3().crossVectors(d.arah, d.tekukKe).normalize();
    const punggung = d.tekukKe
      .clone()
      .addScaledVector(d.arah, -d.tekukKe.dot(d.arah))
      .normalize()
      .negate();
    return { ...d, titik, sumbu, punggung };
  });
}

function buildSdfHand(defJari: FingerDef[]) {
  const kapsul = (a: number[], b: number[], ra: number, rb: number, pipih = 1) => [
    a[0],
    a[1],
    a[2] * pipih,
    b[0] - a[0],
    b[1] - a[1],
    (b[2] - a[2]) * pipih,
    ra,
    rb - ra,
    pipih,
  ];
  const jarak = (c: number[], x: number, y: number, z: number) => {
    const px = x - c[0];
    const py = y - c[1];
    const pz = z * c[8] - c[2];
    let t = (px * c[3] + py * c[4] + pz * c[5]) / (c[3] * c[3] + c[4] * c[4] + c[5] * c[5]);
    t = t < 0 ? 0 : t > 1 ? 1 : t;
    const dx = px - c[3] * t;
    const dy = py - c[4] * t;
    const dz = pz - c[5] * t;
    return Math.sqrt(dx * dx + dy * dy + dz * dz) - (c[6] + c[7] * t);
  };
  const gabung = (a: number, b: number, k: number) => {
    const h = Math.max(k - Math.abs(a - b), 0) / k;
    return Math.min(a, b) - h * h * k * 0.25;
  };

  const telapak = [
    kapsul([-0.55, -2.0, 0], [-1.08, 0.18, 0.03], 0.6, 0.39, 1.55),
    kapsul([-0.22, -2.05, 0], [-0.34, 0.34, 0.05], 0.62, 0.4, 1.55),
    kapsul([0.18, -2.05, 0], [0.42, 0.23, 0.04], 0.62, 0.38, 1.55),
    kapsul([0.52, -2.0, 0], [1.08, -0.08, 0.02], 0.62, 0.35, 1.55),
    kapsul([-0.55, -1.9, -0.22], [-1.38, -0.88, -0.18], 0.6, 0.44, 1.3),
    kapsul([0.68, -1.95, -0.14], [1.05, -0.65, -0.08], 0.46, 0.36, 1.4),
    kapsul([-1.38, -0.8, -0.06], [-1.05, -0.12, 0], 0.24, 0.22, 1.5),
    kapsul([0, -2.45, 0], [0, -1.65, 0], 0.88, 0.95, 1.65),
    kapsul([0, -2.7, 0], [0, -2.25, 0], 0.86, 0.84, 1.58),
  ];

  const ruas = defJari.map((d) =>
    d.panjang
      .map((_, j) => {
        const a = d.titik[j];
        const b = d.titik[j + 1];
        const m = a.clone().lerp(b, 0.5);
        const rm = (d.r[j] + d.r[j + 1]) * 0.5 * 0.94;
        return [
          kapsul([a.x, a.y, a.z], [m.x, m.y, m.z], d.r[j], rm, 1.08),
          kapsul([m.x, m.y, m.z], [b.x, b.y, b.z], rm, d.r[j + 1], 1.08),
        ];
      })
      .flat()
  );

  function sdf(x: number, y: number, z: number): number {
    let p = 10;
    for (let i = 0; i < telapak.length; i++) p = gabung(p, jarak(telapak[i], x, y, z), 0.34);
    let res = p;
    for (let f = 0; f < ruas.length; f++) {
      let d = 10;
      for (let i = 0; i < ruas[f].length; i++) d = gabung(d, jarak(ruas[f][i], x, y, z), 0.07);
      const s = gabung(p, d, f === 0 ? 0.36 : 0.22);
      if (s < res) res = s;
    }
    return res;
  }

  return { sdf, ruas, jarak };
}

function surfaceNets(
  sdf: (x: number, y: number, z: number) => number,
  min: number[],
  max: number[],
  cell: number
) {
  const n = [0, 1, 2].map((a) => Math.ceil((max[a] - min[a]) / cell) + 1);
  const [nx, ny, nz] = n;
  const val = new Float32Array(nx * ny * nz);
  const idx = (i: number, j: number, k: number) => i + nx * (j + ny * k);

  for (let k = 0; k < nz; k++)
    for (let j = 0; j < ny; j++)
      for (let i = 0; i < nx; i++)
        val[idx(i, j, k)] = sdf(min[0] + i * cell, min[1] + j * cell, min[2] + k * cell);

  const verts = new Int32Array(nx * ny * nz).fill(-1);
  const pos: number[] = [];
  const corners = [
    [0, 0, 0],
    [1, 0, 0],
    [0, 1, 0],
    [1, 1, 0],
    [0, 0, 1],
    [1, 0, 1],
    [0, 1, 1],
    [1, 1, 1],
  ];
  const edges = [
    [0, 1],
    [2, 3],
    [4, 5],
    [6, 7],
    [0, 2],
    [1, 3],
    [4, 6],
    [5, 7],
    [0, 4],
    [1, 5],
    [2, 6],
    [3, 7],
  ];
  const v = new Array<number>(8);

  for (let k = 0; k < nz - 1; k++)
    for (let j = 0; j < ny - 1; j++)
      for (let i = 0; i < nx - 1; i++) {
        let inside = 0;
        for (let c = 0; c < 8; c++) {
          v[c] = val[idx(i + corners[c][0], j + corners[c][1], k + corners[c][2])];
          if (v[c] < 0) inside++;
        }
        if (inside === 0 || inside === 8) continue;
        let x = 0,
          y = 0,
          z = 0,
          m = 0;
        for (const [a, b] of edges) {
          if (v[a] < 0 === v[b] < 0) continue;
          const t = v[a] / (v[a] - v[b]);
          x += corners[a][0] + (corners[b][0] - corners[a][0]) * t;
          y += corners[a][1] + (corners[b][1] - corners[a][1]) * t;
          z += corners[a][2] + (corners[b][2] - corners[a][2]) * t;
          m++;
        }
        verts[idx(i, j, k)] = pos.length / 3;
        pos.push(min[0] + (i + x / m) * cell, min[1] + (j + y / m) * cell, min[2] + (k + z / m) * cell);
      }

  const indices: number[] = [];
  const quad = (a: number, b: number, c: number, d: number, flip: boolean) => {
    if (a < 0 || b < 0 || c < 0 || d < 0) return;
    if (flip) indices.push(a, c, b, a, d, c);
    else indices.push(a, b, c, a, c, d);
  };

  for (let k = 1; k < nz - 1; k++)
    for (let j = 1; j < ny - 1; j++)
      for (let i = 1; i < nx - 1; i++) {
        const a = val[idx(i, j, k)] < 0;
        if (a !== (val[idx(i + 1, j, k)] < 0))
          quad(verts[idx(i, j - 1, k - 1)], verts[idx(i, j, k - 1)], verts[idx(i, j, k)], verts[idx(i, j - 1, k)], !a);
        if (a !== (val[idx(i, j + 1, k)] < 0))
          quad(verts[idx(i - 1, j, k - 1)], verts[idx(i - 1, j, k)], verts[idx(i, j, k)], verts[idx(i, j, k - 1)], !a);
        if (a !== (val[idx(i, j, k + 1)] < 0))
          quad(verts[idx(i - 1, j - 1, k)], verts[idx(i, j - 1, k)], verts[idx(i, j, k)], verts[idx(i - 1, j, k)], !a);
      }

  return { pos, indices };
}

let cachedGeometry: { geo: THREE.BufferGeometry; defs: FingerDef[] } | null = null;

function getSharedHandGeometry(): { geo: THREE.BufferGeometry; defs: FingerDef[] } {
  if (cachedGeometry) return cachedGeometry;
  const defs = buildFingerDefs();
  const shape = buildSdfHand(defs);
  const { sdf } = shape;
  const { pos, indices } = surfaceNets(sdf, [-3.5, -3.65, -1.15], [2.15, 4.15, 1.15], 0.072);

  const count = pos.length / 3;
  const normal = new Float32Array(count * 3);
  const color = new Float32Array(count * 3);
  const skinIndex = new Uint16Array(count * 4);
  const skinWeight = new Float32Array(count * 4);

  const porcelainBase = new THREE.Color(0xe6eef6);
  const palmShade = new THREE.Color(0xb8cade);
  const pearlHighlight = new THREE.Color(0xf8fbfe);
  const c = new THREE.Color();
  const smooth = (a: number, b: number, x: number) => {
    const t = clamp((x - a) / (b - a), 0, 1);
    return t * t * (3 - 2 * t);
  };
  const h = 0.02;

  for (let i = 0; i < count; i++) {
    const x = pos[i * 3];
    const y = pos[i * 3 + 1];
    const z = pos[i * 3 + 2];

    const gx = sdf(x + h, y, z) - sdf(x - h, y, z);
    const gy = sdf(x, y + h, z) - sdf(x, y - h, z);
    const gz = sdf(x, y, z + h) - sdf(x, y, z - h);
    const gLen = Math.hypot(gx, gy, gz) || 1;
    normal[i * 3] = gx / gLen;
    normal[i * 3 + 1] = gy / gLen;
    normal[i * 3 + 2] = gz / gLen;

    const dj = defs.map((_, f) => Math.min(...shape.ruas[f].map((k) => shape.jarak(k, x, y, z))));
    const dMin = Math.min(...dj);
    const accum: Record<number, number> = {};
    let total = 0;

    defs.forEach((d, f) => {
      const w = Math.exp(-(dj[f] - dMin) / 0.09);
      if (w < 0.02) return;
      const rx = x - d.pangkal.x;
      const ry = y - d.pangkal.y;
      const rz = z - d.pangkal.z;
      const s = rx * d.arah.x + ry * d.arah.y + rz * d.arah.z;
      const L0 = d.panjang[0];
      const L1 = d.panjang[1];
      const t0 = smooth(-0.38, 0.34, s);
      const t1 = smooth(L0 - 0.22, L0 + 0.22, s);
      const t2 = smooth(L0 + L1 - 0.18, L0 + L1 + 0.18, s);
      const parts: Array<[number, number]> = [
        [0, 1 - t0],
        [1 + f * 3, t0 * (1 - t1)],
        [2 + f * 3, t0 * t1 * (1 - t2)],
        [3 + f * 3, t0 * t1 * t2],
      ];
      parts.forEach(([boneIdx, val]) => {
        if (val > 0) accum[boneIdx] = (accum[boneIdx] || 0) + val * w;
      });
    });

    const top4 = Object.entries(accum)
      .sort((a, b) => b[1] - a[1])
      .slice(0, 4);
    top4.forEach((e) => {
      total += e[1];
    });
    top4.forEach(([boneIdx, val], k) => {
      skinIndex[i * 4 + k] = Number(boneIdx);
      skinWeight[i * 4 + k] = val / (total || 1);
    });

    c.copy(porcelainBase);
    c.lerp(palmShade, smooth(0.18, -0.42, z) * 0.72);
    let hl = 0;
    defs.forEach((d) => {
      for (let j = 0; j < 4; j++) {
        const pt = d.titik[j];
        const dist = Math.hypot(x - pt.x, y - pt.y, z - pt.z);
        const strength = j === 3 ? 0.55 : z > 0.06 ? 0.42 : 0.12;
        hl = Math.max(hl, strength * (1 - smooth(0.1, 0.52, dist)));
      }
    });
    c.lerp(pearlHighlight, hl);
    // Whisper-fine ceramic weave texture
    const weave = Math.sin(x * 38) * Math.sin(y * 38) * 0.018;
    c.multiplyScalar(1 + weave);
    c.convertSRGBToLinear();
    color[i * 3] = c.r;
    color[i * 3 + 1] = c.g;
    color[i * 3 + 2] = c.b;
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  geo.setAttribute('normal', new THREE.BufferAttribute(normal, 3));
  geo.setAttribute('color', new THREE.BufferAttribute(color, 3));
  geo.setAttribute('skinIndex', new THREE.BufferAttribute(skinIndex, 4));
  geo.setAttribute('skinWeight', new THREE.BufferAttribute(skinWeight, 4));
  geo.setIndex(indices);

  cachedGeometry = { geo, defs };
  return cachedGeometry;
}

function createWhiteStudioEnvironment(renderer: THREE.WebGLRenderer): THREE.Texture {
  const pmrem = new THREE.PMREMGenerator(renderer);
  pmrem.compileEquirectangularShader();
  const envScene = new THREE.Scene();

  envScene.add(
    new THREE.Mesh(
      new THREE.SphereGeometry(28, 24, 16),
      new THREE.MeshBasicMaterial({ color: 0xe6eef6, side: THREE.BackSide })
    )
  );

  const softbox = (w: number, h: number, hex: number, x: number, y: number, z: number) => {
    const m = new THREE.Mesh(
      new THREE.PlaneGeometry(w, h),
      new THREE.MeshBasicMaterial({ color: hex, side: THREE.DoubleSide })
    );
    m.position.set(x, y, z);
    m.lookAt(0, 0, 0);
    envScene.add(m);
  };
  softbox(20, 14, 0xffffff, 0, 15, 7);       // luminous gallery ceiling
  softbox(14, 14, 0xf2f7fc, -15, 6, 10);     // left cool key
  softbox(10, 16, 0x5fb4ea, 15, 3, -9);      // sapphire sculptural rim
  softbox(16, 10, 0xbcd0e2, 0, -13, 3);      // cool studio contrast floor
  softbox(9, 12, 0x16385a, -12, -4, -10);    // deep architectural dark card for metallic reflections

  const tex = pmrem.fromScene(envScene, 0.045).texture;
  pmrem.dispose();
  return tex;
}

function createShadowTexture(alpha = 0.14): THREE.CanvasTexture {
  const canvas = document.createElement('canvas');
  canvas.width = 256;
  canvas.height = 256;
  const ctx = canvas.getContext('2d')!;
  const grad = ctx.createRadialGradient(128, 128, 14, 128, 128, 122);
  grad.addColorStop(0, `rgba(11, 36, 66, ${alpha})`);
  grad.addColorStop(0.5, `rgba(10, 116, 194, ${alpha * 0.25})`);
  grad.addColorStop(1, 'rgba(11, 36, 66, 0)');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, 256, 256);
  return new THREE.CanvasTexture(canvas);
}

function createTechnicalAxes(): THREE.Group {
  const g = new THREE.Group();
  const makeAxis = (dir: THREE.Vector3, len: number, colorHex: number) => {
    const sub = new THREE.Group();
    const mat = new THREE.LineBasicMaterial({ color: colorHex, transparent: true, opacity: 0.72 });
    const pts = [new THREE.Vector3(0, 0, 0), dir.clone().multiplyScalar(len)];
    sub.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), mat));

    const negMat = new THREE.LineBasicMaterial({ color: colorHex, transparent: true, opacity: 0.2 });
    const negPts = [new THREE.Vector3(0, 0, 0), dir.clone().multiplyScalar(-len * 0.45)];
    sub.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(negPts), negMat));

    const cone = new THREE.Mesh(
      new THREE.ConeGeometry(0.06, 0.2, 12),
      new THREE.MeshBasicMaterial({ color: colorHex })
    );
    cone.position.copy(dir).multiplyScalar(len);
    cone.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir);
    sub.add(cone);

    return sub;
  };

  g.add(makeAxis(new THREE.Vector3(1, 0, 0), 3.3, 0x0a74c2));
  g.add(makeAxis(new THREE.Vector3(0, 1, 0), 4.6, 0x0b1a2b));
  g.add(makeAxis(new THREE.Vector3(0, 0, 1), 2.8, 0x566b80));

  g.position.set(0, -2.55, 0);
  return g;
}

interface RigAssembly {
  group: THREE.Group;
  fingerRigs: Array<{ sendi: THREE.Bone[]; def: FingerDef }>;
  tipNodes: THREE.Mesh[];
  tipNodeMaterials: THREE.MeshBasicMaterial[];
  wireMesh: THREE.SkinnedMesh | null;
  trajAnchorBone: THREE.Bone;
}

function buildHandRig(
  geo: THREE.BufferGeometry,
  defs: FingerDef[],
  material: THREE.Material,
  withHardwareTrim: boolean,
  wireMaterial?: THREE.Material
): RigAssembly {
  const group = new THREE.Group();
  const mainMesh = new THREE.SkinnedMesh(geo, material);
  mainMesh.frustumCulled = false;

  const rootBone = new THREE.Bone();
  const bones: THREE.Bone[] = [rootBone];
  const tipNodes: THREE.Mesh[] = [];
  const tipNodeMaterials: THREE.MeshBasicMaterial[] = [];

  const ringMat = withHardwareTrim
    ? new THREE.MeshStandardMaterial({
        color: new THREE.Color(0x0a74c2).convertSRGBToLinear(),
        roughness: 0.22,
        metalness: 0.65,
      })
    : null;

  const fingerRigs = defs.map((d) => {
    let parent = rootBone;
    const sendi = d.panjang.map((_, j) => {
      const b = new THREE.Bone();
      b.position.copy(d.titik[j]);
      if (j > 0) b.position.sub(d.titik[j - 1]);
      parent.add(b);
      bones.push(b);
      parent = b;
      return b;
    });

    if (withHardwareTrim && ringMat) {
      const side = new THREE.Vector3().crossVectors(d.arah, d.punggung).normalize();
      const rC = (d.r[1] + d.r[2]) * 0.5;
      const band = new THREE.Mesh(new THREE.TorusGeometry(rC * 1.022, 0.015, 12, 42), ringMat);
      band.quaternion.setFromRotationMatrix(
        new THREE.Matrix4().makeBasis(side, d.punggung.clone().negate(), d.arah)
      );
      band.scale.set(1, 0.94, 1);
      band.position.copy(d.arah).multiplyScalar(d.panjang[1] * 0.5);
      sendi[1].add(band);

      const tipMat = new THREE.MeshBasicMaterial({
        color: 0x0a74c2,
        transparent: true,
        opacity: 0.92,
      });
      const tipNode = new THREE.Mesh(new THREE.SphereGeometry(0.088, 16, 12), tipMat);
      tipNode.position.copy(d.arah).multiplyScalar(d.panjang[2] + d.r[3] * 0.52);
      sendi[2].add(tipNode);
      tipNodes.push(tipNode);
      tipNodeMaterials.push(tipMat);
    }

    return { sendi, def: d };
  });

  if (withHardwareTrim) {
    // Machined brushed titanium-silver wrist cuff + optical sapphire accent band
    const cuffGroup = new THREE.Group();
    const titaniumMat = new THREE.MeshStandardMaterial({
      color: new THREE.Color(0xcfd9e4).convertSRGBToLinear(),
      metalness: 0.72,
      roughness: 0.24,
      envMapIntensity: 1.15,
    });
    const collarRimMat = new THREE.MeshStandardMaterial({
      color: new THREE.Color(0x0b1a2b).convertSRGBToLinear(),
      metalness: 0.55,
      roughness: 0.3,
    });
    const sapphireBandMat = new THREE.MeshStandardMaterial({
      color: new THREE.Color(0x0a74c2).convertSRGBToLinear(),
      emissive: new THREE.Color(0x0a74c2).convertSRGBToLinear(),
      emissiveIntensity: 0.45,
      metalness: 0.3,
      roughness: 0.18,
    });

    const cuffBody = new THREE.Mesh(new THREE.CylinderGeometry(1.01, 1.04, 0.88, 48), titaniumMat);
    cuffBody.scale.set(1, 1, 0.64);
    cuffBody.position.set(0, -2.95, 0);
    cuffGroup.add(cuffBody);

    const upperSeam = new THREE.Mesh(new THREE.CylinderGeometry(1.028, 1.028, 0.042, 48), collarRimMat);
    upperSeam.scale.set(1, 1, 0.65);
    upperSeam.position.set(0, -2.51, 0);
    cuffGroup.add(upperSeam);

    const sapphireBand = new THREE.Mesh(
      new THREE.CylinderGeometry(1.044, 1.044, 0.036, 48),
      sapphireBandMat
    );
    sapphireBand.scale.set(1, 1, 0.65);
    sapphireBand.position.set(0, -3.08, 0);
    cuffGroup.add(sapphireBand);

    // Flushed brushed-titanium dorsal indicator pill with subtle sapphire core
    const spine = new THREE.Group();
    const shaft = new THREE.Mesh(new THREE.CylinderGeometry(0.078, 0.078, 1.02, 20), titaniumMat);
    const capT = new THREE.Mesh(new THREE.SphereGeometry(0.078, 18, 12), titaniumMat);
    capT.position.y = 0.51;
    const capB = new THREE.Mesh(new THREE.SphereGeometry(0.078, 18, 12), titaniumMat);
    capB.position.y = -0.51;
    const coreLine = new THREE.Mesh(
      new THREE.CylinderGeometry(0.022, 0.022, 0.72, 12),
      sapphireBandMat
    );
    coreLine.position.z = 0.068;
    spine.add(shaft, capT, capB, coreLine);
    spine.scale.set(1, 1, 0.48);
    spine.position.set(0.02, -1.12, 0.6);
    spine.rotation.set(-0.04, 0, -0.05);
    cuffGroup.add(spine);

    rootBone.add(cuffGroup);
  }

  const skeleton = new THREE.Skeleton(bones);
  mainMesh.add(rootBone);
  mainMesh.updateMatrixWorld(true);
  mainMesh.bind(skeleton);
  group.add(mainMesh);

  let wireMesh: THREE.SkinnedMesh | null = null;
  if (wireMaterial) {
    wireMesh = new THREE.SkinnedMesh(geo, wireMaterial);
    wireMesh.frustumCulled = false;
    wireMesh.visible = false;
    wireMesh.bind(skeleton);
    group.add(wireMesh);
  }

  return {
    group,
    fingerRigs,
    tipNodes,
    tipNodeMaterials,
    wireMesh,
    trajAnchorBone: fingerRigs[1].sendi[2],
  };
}

export class Hand3DController {
  private container: HTMLElement;
  private scene: THREE.Scene;
  private camera: THREE.PerspectiveCamera;
  private renderer: THREE.WebGLRenderer;
  private controls: OrbitControls;
  private defaultCamPos: THREE.Vector3;
  private defaultTarget: THREE.Vector3;

  private physicalSlot: THREE.Group;
  private twinSlot: THREE.Group;
  private physicalRig: RigAssembly;
  private twinRig: RigAssembly;
  private twinMat: THREE.MeshStandardMaterial;
  private axesGroup: THREE.Group;

  private trajLine: THREE.Line;
  private trajPoints: THREE.Vector3[] = [];
  private readonly MAX_TRAJ = 42;

  private pulseRing: THREE.Mesh;
  private pulseMat: THREE.MeshBasicMaterial;
  private lastPulseTime = 0;

  private tekuk = [0, 0, 0, 0, 0];
  private roll = 0;
  private pitch = 0;
  private resizeObs: ResizeObserver;
  private rafId = 0;
  private getState: () => Hand3DStateInput;
  private disposed = false;

  constructor(
    container: HTMLElement,
    getState: () => Hand3DStateInput,
    options?: { cameraZ?: number; targetY?: number }
  ) {
    this.container = container;
    this.getState = getState;

    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(30, 1, 0.1, 100);
    const camZ = options?.cameraZ ?? 16.4;
    const tgtY = options?.targetY ?? -0.15;
    this.defaultCamPos = new THREE.Vector3(2.6, 1.15, camZ);
    this.defaultTarget = new THREE.Vector3(0, tgtY, 0);
    this.camera.position.copy(this.defaultCamPos);

    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.02;
    container.appendChild(this.renderer.domElement);

    this.scene.environment = createWhiteStudioEnvironment(this.renderer);

    // High-key gallery daylight sculpture lighting
    this.scene.add(new THREE.HemisphereLight(0xffffff, 0xc3d5e6, 0.95));
    const addLight = (hex: number, intensity: number, x: number, y: number, z: number) => {
      const l = new THREE.DirectionalLight(hex, intensity);
      l.position.set(x, y, z);
      this.scene.add(l);
    };
    addLight(0xffffff, 1.15, -6, 9, 10);    // crisp key from upper-left
    addLight(0x38bdf8, 0.95, 9, 3, -7);     // sapphire rim carving white silhouette
    addLight(0xbdd5ea, 0.58, 7, -2, 6);     // cool fill right
    addLight(0xd8e5f1, 0.3, 0, -7, 4);      // bounce

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.target.copy(this.defaultTarget);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.enablePan = false;
    this.controls.minDistance = 10;
    this.controls.maxDistance = 25;
    this.controls.update();

    const { geo, defs } = getSharedHandGeometry();

    const porcelainMat = new THREE.MeshStandardMaterial({
      vertexColors: true,
      roughness: 0.42,
      metalness: 0.06,
      envMapIntensity: 0.72,
    });

    this.twinMat = new THREE.MeshStandardMaterial({
      color: new THREE.Color(0x0a74c2).convertSRGBToLinear(),
      emissive: new THREE.Color(0x0a74c2).convertSRGBToLinear(),
      emissiveIntensity: 0.18,
      transparent: true,
      opacity: 0.34,
      roughness: 0.2,
      metalness: 0.15,
      envMapIntensity: 1.0,
      depthWrite: false,
    });

    const wireMat = new THREE.MeshBasicMaterial({
      color: new THREE.Color(0x0a74c2).convertSRGBToLinear(),
      wireframe: true,
      transparent: true,
      opacity: 0.12,
    });

    this.physicalRig = buildHandRig(geo, defs, porcelainMat, true);
    this.twinRig = buildHandRig(geo, defs, this.twinMat, false, wireMat);

    this.physicalSlot = new THREE.Group();
    this.physicalSlot.add(this.physicalRig.group);
    this.physicalSlot.position.set(0.85, 0, 0.45);
    this.physicalSlot.rotation.y = -0.15;

    this.twinSlot = new THREE.Group();
    this.twinSlot.add(this.twinRig.group);
    this.twinSlot.position.set(-1.05, 0.28, -0.78);
    this.twinSlot.rotation.y = 0.1;

    this.scene.add(this.twinSlot);
    this.scene.add(this.physicalSlot);

    this.axesGroup = createTechnicalAxes();
    this.axesGroup.visible = false;
    this.scene.add(this.axesGroup);

    // Whisper-soft studio ground shadow directly on #FFFFFF
    const shadowPlane = new THREE.Mesh(
      new THREE.PlaneGeometry(7.6, 7.6),
      new THREE.MeshBasicMaterial({
        map: createShadowTexture(0.14),
        transparent: true,
        depthWrite: false,
      })
    );
    shadowPlane.rotation.x = -Math.PI / 2;
    shadowPlane.position.set(0, -4.1, 0);
    this.scene.add(shadowPlane);

    // Real-time 3D motion trajectory ribbon
    const trajGeo = new THREE.BufferGeometry();
    const trajMat = new THREE.LineBasicMaterial({
      color: 0x0a74c2,
      transparent: true,
      opacity: 0.72,
    });
    this.trajLine = new THREE.Line(trajGeo, trajMat);
    this.trajLine.frustumCulled = false;
    this.scene.add(this.trajLine);

    // Purposeful gesture recognition pulse ring
    this.pulseMat = new THREE.MeshBasicMaterial({
      color: 0x0a74c2,
      transparent: true,
      opacity: 0,
      side: THREE.DoubleSide,
    });
    this.pulseRing = new THREE.Mesh(new THREE.RingGeometry(1.15, 1.24, 64), this.pulseMat);
    this.pulseRing.rotation.x = -Math.PI / 2;
    this.pulseRing.position.set(0, -3.35, 0);
    this.scene.add(this.pulseRing);

    this.resizeObs = new ResizeObserver(() => this.handleResize());
    this.resizeObs.observe(container);
    this.handleResize();

    this.animate();
  }

  public resetCamera(): void {
    this.camera.position.copy(this.defaultCamPos);
    this.controls.target.copy(this.defaultTarget);
    this.controls.update();
  }

  private handleResize(): void {
    const w = this.container.clientWidth;
    const h = this.container.clientHeight;
    if (!w || !h) return;
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
  }

  private animate = (): void => {
    if (this.disposed) return;
    this.rafId = requestAnimationFrame(this.animate);

    const s = this.getState();
    const isDual = s.mode === 'dual' && !s.calStep;
    const isPhysical = s.mode === 'physical' || !!s.calStep;
    const isTwin = s.mode === 'twin' && !s.calStep;

    this.physicalSlot.visible = isDual || isPhysical;
    this.twinSlot.visible = isDual || isTwin;
    if (this.twinRig.wireMesh) this.twinRig.wireMesh.visible = isTwin;
    this.twinMat.opacity = isTwin ? 0.42 : 0.34;

    // Smoothly transition slot positions
    const fx = isDual ? 0.85 : 0;
    const fz = isDual ? 0.45 : 0;
    const fry = isDual ? -0.15 : 0;
    const tx = isDual ? -1.05 : 0;
    const ty = isDual ? 0.28 : 0.08;
    const tz = isDual ? -0.78 : 0;
    const tryY = isDual ? 0.1 : 0;

    this.physicalSlot.position.x += (fx - this.physicalSlot.position.x) * 0.14;
    this.physicalSlot.position.z += (fz - this.physicalSlot.position.z) * 0.14;
    this.physicalSlot.rotation.y += (fry - this.physicalSlot.rotation.y) * 0.14;

    this.twinSlot.position.x += (tx - this.twinSlot.position.x) * 0.14;
    this.twinSlot.position.y += (ty - this.twinSlot.position.y) * 0.14;
    this.twinSlot.position.z += (tz - this.twinSlot.position.z) * 0.14;
    this.twinSlot.rotation.y += (tryY - this.twinSlot.rotation.y) * 0.14;

    // Show XYZ axes when explicitly toggled OR during orientation calibration steps
    this.axesGroup.visible = s.showAxes || s.calStep === 'gyro' || s.calStep === 'arah';

    // Show 5 fingertip tracking nodes when live or during finger calibration
    const nodesVisible = s.isLive || s.calStep === 'buka' || s.calStep === 'kepal';
    this.physicalRig.tipNodes.forEach((node, i) => {
      node.visible = nodesVisible;
      if (nodesVisible) {
        const bend = this.tekuk[i];
        const scale = s.calStep === 'buka' || s.calStep === 'kepal' ? 1.2 : 0.82 + bend * 0.42;
        node.scale.setScalar(scale);
        this.physicalRig.tipNodeMaterials[i].color.setHex(bend > 0.55 ? 0x0a74c2 : 0x0b1a2b);
      }
    });

    const targetFingers = s.features
      ? s.features.jari.map((v) => v / 100)
      : s.previewPose
        ? s.previewPose.map((v) => v / 100)
        : [0, 0, 0, 0, 0];

    const tRoll = s.features && s.mpuAvailable ? clamp(s.features.roll, -170, 170) : 0;
    const tPitch = s.features && s.mpuAvailable ? clamp(s.features.pitch, -85, 85) : 0;

    for (let i = 0; i < 5; i++) {
      this.tekuk[i] += (targetFingers[i] - this.tekuk[i]) * 0.24;
    }
    this.roll += (tRoll - this.roll) * 0.2;
    this.pitch += (tPitch - this.pitch) * 0.2;

    const rigs = [this.physicalRig, this.twinRig];
    rigs.forEach((rig) => {
      rig.fingerRigs.forEach((f, i) => {
        f.sendi.forEach((bone, k) => {
          bone.quaternion.setFromAxisAngle(f.def.sumbu, this.tekuk[i] * f.def.sudut[k] * RAD);
        });
      });
    });

    if (s.frame && s.frame.q && s.mpuAvailable && s.qMap) {
      if (!s.qRef) s.onInitQRef([...s.frame.q] as [number, number, number, number]);
      const qRefActive = s.qRef || s.frame.q;
      const m = toQuat(s.qMap);
      const targetQ = m
        .clone()
        .multiply(toQuat(qRefActive).conjugate().multiply(toQuat(s.frame.q)))
        .multiply(m.clone().conjugate());
      rigs.forEach((rig) => rig.group.quaternion.slerp(targetQ, 0.35));
    } else {
      rigs.forEach((rig) => rig.group.rotation.set(this.pitch * RAD, this.roll * RAD, 0, 'XYZ'));
    }

    // Real-time movement trajectory trace ONLY during live movement
    if (s.isLive && s.frame && s.frame.g > 8) {
      this.physicalSlot.updateMatrixWorld(true);
      const worldTip = new THREE.Vector3(0, 0.7, 0);
      this.physicalRig.trajAnchorBone.localToWorld(worldTip);
      const last = this.trajPoints[this.trajPoints.length - 1];
      if (!last || last.distanceTo(worldTip) > 0.04) {
        this.trajPoints.push(worldTip);
        if (this.trajPoints.length > this.MAX_TRAJ) this.trajPoints.shift();
        this.trajLine.geometry.setFromPoints(this.trajPoints);
      }
      this.trajLine.visible = this.trajPoints.length > 2;
    } else if (this.trajPoints.length > 0) {
      this.trajPoints.shift();
      if (this.trajPoints.length > 1) {
        this.trajLine.geometry.setFromPoints(this.trajPoints);
      } else {
        this.trajLine.visible = false;
      }
    }

    // Recognition confirmation ripple
    if (s.recognitionPulseAt > this.lastPulseTime) {
      this.lastPulseTime = s.recognitionPulseAt;
    }
    const elapsed = (performance.now() - this.lastPulseTime) / 700;
    if (this.lastPulseTime > 0 && elapsed >= 0 && elapsed < 1) {
      const eased = 1 - Math.pow(1 - elapsed, 3);
      this.pulseRing.scale.setScalar(1 + eased * 1.65);
      this.pulseMat.opacity = (1 - elapsed) * 0.55;
      this.pulseRing.visible = true;
    } else {
      this.pulseRing.visible = false;
    }

    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  };

  public dispose(): void {
    this.disposed = true;
    cancelAnimationFrame(this.rafId);
    this.resizeObs.disconnect();
    this.controls.dispose();
    this.renderer.dispose();
    if (this.renderer.domElement.parentNode === this.container) {
      this.container.removeChild(this.renderer.domElement);
    }
  }
}
