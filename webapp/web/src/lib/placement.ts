// Placement helpers for sources and receivers: offsets from several surfaces, free directions, list order.

export type V3 = [number, number, number];

/** A clicked surface: a point on it, its unit normal turned to the side where the point goes, and the wanted distance. */
export interface OffsetPlane {
  point: V3;
  normal: V3;
  distance: number;
  label?: string;
}

/** Two normals closer than this angle cannot fix two independent offsets. */
export const MIN_PLANE_ANGLE_DEG = 10;

function dot(a: V3, b: V3): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

function cross(a: V3, b: V3): V3 {
  return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}

function unit(v: V3): V3 | null {
  const n = Math.hypot(v[0], v[1], v[2]);
  return n > 1e-12 ? [v[0] / n, v[1] / n, v[2] / n] : null;
}

/** Solve the small symmetric system G y = r (Gaussian elimination with partial pivoting). */
function solve(G: number[][], r: number[]): number[] | null {
  const n = r.length;
  const a = G.map((row, i) => [...row, r[i]]);
  for (let c = 0; c < n; c++) {
    let p = c;
    for (let i = c + 1; i < n; i++) if (Math.abs(a[i][c]) > Math.abs(a[p][c])) p = i;
    if (Math.abs(a[p][c]) < 1e-12) return null;
    [a[c], a[p]] = [a[p], a[c]];
    for (let i = 0; i < n; i++) {
      if (i === c) continue;
      const f = a[i][c] / a[c][c];
      for (let k = c; k <= n; k++) a[i][k] -= f * a[c][k];
    }
  }
  return a.map((row, i) => row[n] / row[i]);
}

/**
 * The point at `distance` from each plane, on the side its normal points to, and the closest
 * to `ref` among those points. One plane: `ref` moved onto the offset plane. Two planes (a
 * wall and the floor, two walls): the closest point of the line where both offsets hold.
 * Three planes (a corner): the single point. The planes need independent normals.
 */
export function offsetFromPlanes(planes: OffsetPlane[], ref: V3): { position: V3 } | { error: string } {
  if (planes.length === 0) return { error: 'Pick at least one surface.' };
  if (planes.length > 3) return { error: 'At most three surfaces: a point has three coordinates.' };
  const N: V3[] = [];
  for (const p of planes) {
    const n = unit(p.normal);
    if (!n) return { error: 'A surface has no normal.' };
    N.push(n);
  }
  // Gram determinant: sin² of the angle for two normals, the squared volume for three
  const k = N.length;
  const G = N.map((a) => N.map((b) => dot(a, b)));
  const det = k === 1 ? 1 : k === 2 ? 1 - G[0][1] ** 2 : dot(N[0], cross(N[1], N[2])) ** 2;
  const minSin = Math.sin((MIN_PLANE_ANGLE_DEG * Math.PI) / 180);
  if (det < minSin * minSin)
    return {
      error:
        k === 2
          ? `These two surfaces are parallel (or within ${MIN_PLANE_ANGLE_DEG}°): their offsets cannot both hold. Pick surfaces at an angle.`
          : 'These three surfaces do not make a corner (their normals are nearly in one plane). Pick three surfaces at an angle to each other.',
    };
  // n_i . x = n_i . p_i + d_i, with x = ref + sum_j y_j n_j (smallest move from ref)
  const r = planes.map((p, i) => dot(N[i], p.point) + p.distance - dot(N[i], ref));
  const y = solve(G, r);
  if (!y) return { error: 'The surfaces do not fix a point.' };
  const x: V3 = [...ref];
  for (let i = 0; i < k; i++) for (let c = 0; c < 3; c++) x[c] += y[i] * N[i][c];
  return { position: x };
}

/** Unit vector for an azimuth (counter-clockwise from +X) and an elevation (from the XY plane), degrees. */
export function unitFromAzEl(azDeg: number, elDeg: number): V3 {
  const az = (azDeg * Math.PI) / 180;
  const el = (elDeg * Math.PI) / 180;
  return [Math.cos(el) * Math.cos(az), Math.cos(el) * Math.sin(az), Math.sin(el)];
}

/** `p` moved `distance` metres along `dir` (normalised); null for a zero direction. */
export function moveAlong(p: V3, dir: V3, distance: number): V3 | null {
  const u = unit(dir);
  return u ? [p[0] + u[0] * distance, p[1] + u[1] * distance, p[2] + u[2] * distance] : null;
}

/**
 * The list with the `moved` items (kept in their order) placed just before or after `target`.
 * Unknown ids are ignored; a target inside the moved set leaves the list unchanged.
 */
export function reorderById<T extends { id: string }>(items: T[], moved: string[], target: string, after: boolean): T[] {
  const set = new Set(moved);
  if (set.has(target) || !items.some((x) => x.id === target)) return items;
  const block = items.filter((x) => set.has(x.id));
  if (!block.length) return items;
  const rest = items.filter((x) => !set.has(x.id));
  const at = rest.findIndex((x) => x.id === target) + (after ? 1 : 0);
  return [...rest.slice(0, at), ...block, ...rest.slice(at)];
}
