import { useMemo, useState } from 'react';
import { Canvas } from '@react-three/fiber';
import { OrbitControls } from '@react-three/drei';
import * as THREE from 'three';
import { BANDS_HZ, type Directivity } from '../api';
import { bandLabel, fmtNum } from '../lib/format';

const F_MIN = BANDS_HZ[0];
const N_OCT = BANDS_HZ.length - 1;
/** Azimuth steps around the axis (the engine's model is axisymmetric: a surface of revolution). */
const N_PHI = 48;
const RANGES = [20, 30, 40] as const;

/** Level (dB) at each polar angle for a frequency between the octave centres (linear in log f). */
export function levelsAt(db: number[][], freq: number): number[] {
  const x = Math.min(N_OCT, Math.max(0, Math.log2(freq / F_MIN)));
  const b = Math.min(N_OCT - 1, Math.floor(x));
  const w = x - b;
  const lo = db[b] ?? [];
  const hi = db[b + 1] ?? lo;
  return lo.map((v, i) => v * (1 - w) + (hi[i] ?? v) * w);
}

const STOPS: [number, number, number][] = [
  [0.19, 0.25, 0.65],
  [0.13, 0.56, 0.75],
  [0.3, 0.73, 0.4],
  [0.95, 0.8, 0.2],
  [0.85, 0.27, 0.2],
];

function ramp(t: number): [number, number, number] {
  const x = Math.min(1, Math.max(0, t)) * (STOPS.length - 1);
  const i = Math.min(STOPS.length - 2, Math.floor(x));
  const w = x - i;
  return [0, 1, 2].map((k) => STOPS[i][k] * (1 - w) + STOPS[i + 1][k] * w) as [number, number, number];
}

/** Surface of revolution about +X (the source's front axis): radius = level above the floor, relative to the maximum. */
function balloonGeometry(theta: number[], db: number[], range: number): THREE.BufferGeometry {
  const peak = Math.max(...db);
  const nT = theta.length;
  const pos: number[] = [];
  const col: number[] = [];
  for (let i = 0; i < nT; i++) {
    const t = (theta[i] * Math.PI) / 180;
    const rel = Math.max(-range, db[i] - peak);
    const r = Math.max(0.02, (rel + range) / range);
    const c = ramp((rel + range) / range);
    for (let j = 0; j <= N_PHI; j++) {
      const p = (2 * Math.PI * j) / N_PHI;
      pos.push(r * Math.cos(t), r * Math.sin(t) * Math.cos(p), r * Math.sin(t) * Math.sin(p));
      col.push(...c);
    }
  }
  const idx: number[] = [];
  for (let i = 0; i < nT - 1; i++)
    for (let j = 0; j < N_PHI; j++) {
      const a = i * (N_PHI + 1) + j;
      const b = a + N_PHI + 1;
      idx.push(a, b, a + 1, a + 1, b, b + 1);
    }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  g.setAttribute('color', new THREE.Float32BufferAttribute(col, 3));
  g.setIndex(idx);
  g.computeVertexNormals();
  return g;
}

function Balloon({ theta, db, range }: { theta: number[]; db: number[]; range: number }) {
  const geom = useMemo(() => balloonGeometry(theta, db, range), [theta, db, range]);
  const wire = useMemo(() => new THREE.WireframeGeometry(geom), [geom]);
  return (
    <group>
      <mesh geometry={geom}>
        <meshStandardMaterial vertexColors side={THREE.DoubleSide} roughness={0.6} metalness={0} />
      </mesh>
      <lineSegments geometry={wire}>
        <lineBasicMaterial color="#000000" transparent opacity={0.12} />
      </lineSegments>
      <arrowHelper args={[new THREE.Vector3(1, 0, 0), new THREE.Vector3(0, 0, 0), 1.35, 0xd94a3d, 0.12, 0.07]} />
    </group>
  );
}

/** 3D directivity balloon with a frequency slider (the polar subsample, interpolated between octaves). */
export function DirectivityBalloon({ d, height = 320 }: { d: Directivity; height?: number }) {
  // slider in sixths of an octave from 125 Hz
  const [step, setStep] = useState(18);
  const [range, setRange] = useState<number>(30);
  const freq = F_MIN * 2 ** (step / 6);
  const db = useMemo(() => (d.polar ? levelsAt(d.polar.db, freq) : []), [d, freq]);
  if (!d.polar) return <div className="small muted">No polar data from the server.</div>;
  const peak = Math.max(...db);
  const onAxis = db[0] - peak;
  const back = db[db.length - 1] - peak;
  return (
    <div className="dir-balloon">
      <div style={{ height }} className="dir-balloon-view" aria-label={`3D directivity balloon at ${Math.round(freq)} Hz`}>
        <Canvas camera={{ position: [1.9, -2.3, 1.5], up: [0, 0, 1], fov: 40 }} dpr={[1, 2]}>
          <ambientLight intensity={0.55} />
          <directionalLight position={[3, -2, 4]} intensity={1.1} />
          <directionalLight position={[-3, 2, -2]} intensity={0.35} />
          <Balloon theta={d.polar.theta_deg} db={db} range={range} />
          <OrbitControls enablePan={false} minDistance={1.2} maxDistance={8} />
        </Canvas>
      </div>
      <div className="row gap wrap">
        <label className="inline-field grow" title="Frequency: the octave values are interpolated in log frequency">
          <span>Frequency</span>
          <input type="range" min={0} max={6 * N_OCT} step={1} value={step} onChange={(e) => setStep(Number(e.target.value))} aria-label="Frequency" />
          <b className="num">{freq >= 1000 ? `${fmtNum(freq / 1000, freq >= 10000 ? 0 : 1)} kHz` : `${Math.round(freq)} Hz`}</b>
        </label>
        <label className="inline-field" title="Range shown: levels further below the maximum sit at the centre">
          <span>Range</span>
          <select value={range} onChange={(e) => setRange(Number(e.target.value))} aria-label="Range of the balloon (dB)">
            {RANGES.map((r) => (
              <option key={r} value={r}>
                {r} dB
              </option>
            ))}
          </select>
        </label>
      </div>
      <div className="small muted">
        The red arrow is the front axis. Radius and colour: level relative to the maximum at this frequency, {range} dB range. On the axis {fmtNum(onAxis, 1)} dB, behind {fmtNum(back, 1)} dB. Octave
        values ({BANDS_HZ.map(bandLabel).join(', ')} Hz) are interpolated in between. The engine&apos;s model is symmetric about the axis, so the balloon is a surface of revolution.
      </div>
    </div>
  );
}
