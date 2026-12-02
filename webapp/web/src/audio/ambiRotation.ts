export const MAX_AMBI_ORDER = 5;
const DEG = Math.PI / 180;

export type Mat3 = [number, number, number, number, number, number, number, number, number];

/** Channels of an ambisonic signal of this order: (order + 1)^2. */
export function channelsOf(order: number): number {
  return (order + 1) ** 2;
}

/** Order of a full (order + 1)^2-channel ambisonic signal. */
export function orderOf(nCh: number): number {
  const order = Math.round(Math.sqrt(nCh)) - 1;
  if (order < 1 || order > MAX_AMBI_ORDER || channelsOf(order) !== nCh) throw new Error(`${nCh} channels is not an ambisonic order from 1 to ${MAX_AMBI_ORDER}`);
  return order;
}

/** Degree l of each ACN channel. */
export function degreesOf(nCh: number): number[] {
  return Array.from({ length: nCh }, (_, c) => Math.floor(Math.sqrt(c)));
}

/** Browsers cap an AudioBuffer and a ChannelSplitterNode at 32 channels (order 5 has 36). */
export const MAX_BROWSER_CHANNELS = 32;

/**
 * [first channel, count] of consecutive whole degrees, each group within `maxCh` channels:
 * one group up to order 4, degrees 0-4 and degree 5 at order 5.
 */
export function channelGroups(nCh: number, maxCh = MAX_BROWSER_CHANNELS): [number, number][] {
  const order = orderOf(nCh);
  const out: [number, number][] = [];
  let first = 0;
  let l = 0;
  while (l <= order) {
    let end = first;
    while (l <= order && channelsOf(l) - first <= maxCh) end = channelsOf(l++);
    if (end === first) throw new Error(`degree ${l} alone has more than ${maxCh} channels`);
    out.push([first, end - first]);
    first = end;
  }
  return out;
}

function factorial(n: number): number {
  let f = 1;
  for (let k = 2; k <= n; k++) f *= k;
  return f;
}

/** Per order: SN3D norms of the (l, |m|) pairs and the double factorials (2m - 1)!!. */
const highConsts = new Map<number, { nrm: Float64Array; dfact: Float64Array }>();

function constsOf(order: number) {
  let c = highConsts.get(order);
  if (!c) {
    const nrm = new Float64Array((order + 1) * (order + 1));
    const dfact = new Float64Array(order + 1);
    for (let l = 0; l <= order; l++)
      for (let a = 0; a <= l; a++) nrm[l * (order + 1) + a] = Math.sqrt(((a === 0 ? 1 : 2) * factorial(l - a)) / factorial(l + a));
    for (let m = 0; m <= order; m++) {
      let d = 1;
      for (let k = 2 * m - 1; k > 0; k -= 2) d *= k;
      dfact[m] = d;
    }
    c = { nrm, dfact };
    highConsts.set(order, c);
  }
  return c;
}

/**
 * Degrees 3..order (ACN, SN3D, no Condon-Shortley phase) into out from index 9: N_lm Q_lm(z)
 * Re/Im (x + i y)^|m|, with Q the associated Legendre function divided by (1 - z^2)^(|m|/2), so
 * no pole. Runs for every direction of every head update: no allocation but its tables.
 */
function shHigh(out: number[], x: number, y: number, z: number, order: number): void {
  const { nrm, dfact } = constsOf(order);
  const w = order + 1;
  const re = new Float64Array(w);
  const im = new Float64Array(w);
  re[0] = 1;
  for (let m = 1; m <= order; m++) {
    re[m] = re[m - 1] * x - im[m - 1] * y;
    im[m] = re[m - 1] * y + im[m - 1] * x;
  }
  const q = new Float64Array(w * w);                  // q[l * w + m]
  for (let m = 0; m <= order; m++) {
    q[m * w + m] = dfact[m];
    if (m + 1 <= order) q[(m + 1) * w + m] = z * (2 * m + 1) * q[m * w + m];
    for (let l = m + 2; l <= order; l++) q[l * w + m] = ((2 * l - 1) * z * q[(l - 1) * w + m] - (l + m - 1) * q[(l - 2) * w + m]) / (l - m);
  }
  let k = 9;
  for (let l = 3; l <= order; l++)
    for (let m = -l; m <= l; m++) {
      const a = Math.abs(m);
      out[k++] = nrm[l * w + a] * q[l * w + a] * (m < 0 ? im[a] : re[a]);
    }
}

/** Real spherical harmonics, ACN order, SN3D, for a unit direction (engine: ir_synthesis.sh_sn3d). */
export function shSn3d(x: number, y: number, z: number, order = 2): number[] {
  const s3 = Math.sqrt(3);
  const out = new Array<number>(channelsOf(order)).fill(0);
  out[0] = 1;
  if (order >= 1) [out[1], out[2], out[3]] = [y, z, x];
  if (order >= 2) [out[4], out[5], out[6], out[7], out[8]] = [s3 * x * y, s3 * y * z, 0.5 * (3 * z * z - 1), s3 * x * z, 0.5 * s3 * (x * x - y * y)];
  if (order > 2) shHigh(out, x, y, z, order);
  return out;
}

/** Near-uniform unit directions (engine: ambidecode.virtual_layout). */
export function fibonacciSphere(n: number): [number, number, number][] {
  const out: [number, number, number][] = [];
  const golden = Math.PI * (1 + Math.sqrt(5));
  for (let i = 0; i < n; i++) {
    const k = i + 0.5;
    const z = 1 - (2 * k) / n;
    const phi = golden * k;
    const r = Math.sqrt(Math.max(0, 1 - z * z));
    out.push([r * Math.cos(phi), r * Math.sin(phi), z]);
  }
  return out;
}

/** Row-major 3x3 product a @ b. */
function mul3(a: Mat3, b: Mat3): Mat3 {
  const o = new Array(9).fill(0) as Mat3;
  for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) for (let k = 0; k < 3; k++) o[3 * i + j] += a[3 * i + k] * b[3 * k + j];
  return o;
}

export function rotZ(deg: number): Mat3 {
  const c = Math.cos(deg * DEG);
  const s = Math.sin(deg * DEG);
  return [c, -s, 0, s, c, 0, 0, 0, 1];
}

export function rotY(deg: number): Mat3 {
  const c = Math.cos(deg * DEG);
  const s = Math.sin(deg * DEG);
  return [c, 0, s, 0, 1, 0, -s, 0, c];
}

/**
 * The field rotation that renders a listener whose head looks along azimuth `yawDeg`
 * (CCW from +X) and elevation `pitchDeg` (+ up): the inverse of the head orientation
 * Rz(yaw) Ry(-pitch), i.e. Ry(pitch) Rz(-yaw). A source straight ahead of the head
 * ends up at +x (the decoder's front).
 */
export function headToField(yawDeg: number, pitchDeg: number): Mat3 {
  return mul3(rotY(pitchDeg), rotZ(-yawDeg));
}

/** Gauss-Jordan inverse of an n x n row-major matrix. */
function invert(a: number[], n: number): number[] {
  const m = a.slice();
  const inv = new Array(n * n).fill(0);
  for (let i = 0; i < n; i++) inv[i * n + i] = 1;
  for (let c = 0; c < n; c++) {
    let p = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(m[r * n + c]) > Math.abs(m[p * n + c])) p = r;
    if (Math.abs(m[p * n + c]) < 1e-14) throw new Error('singular matrix');
    if (p !== c) {
      for (let k = 0; k < n; k++) {
        [m[c * n + k], m[p * n + k]] = [m[p * n + k], m[c * n + k]];
        [inv[c * n + k], inv[p * n + k]] = [inv[p * n + k], inv[c * n + k]];
      }
    }
    const d = m[c * n + c];
    for (let k = 0; k < n; k++) {
      m[c * n + k] /= d;
      inv[c * n + k] /= d;
    }
    for (let r = 0; r < n; r++) {
      if (r === c) continue;
      const f = m[r * n + c];
      if (f === 0) continue;
      for (let k = 0; k < n; k++) {
        m[r * n + k] -= f * m[c * n + k];
        inv[r * n + k] -= f * inv[c * n + k];
      }
    }
  }
  return inv;
}

const layouts = new Map<number, { dirs: [number, number, number][]; pinv: number[] }>();

/** pinv(Y) = (Y^T Y)^-1 Y^T, (n_ch x n_dirs), on as many directions as the engine's rotation uses. */
function layout(order: number) {
  const hit = layouts.get(order);
  if (hit) return hit;
  const nCh = channelsOf(order);
  const nDirs = Math.max(64, 3 * nCh);
  const dirs = fibonacciSphere(nDirs);
  const Y = dirs.map((d) => shSn3d(d[0], d[1], d[2], order));
  const yty = new Array(nCh * nCh).fill(0);
  for (const row of Y) for (let i = 0; i < nCh; i++) for (let j = 0; j < nCh; j++) yty[i * nCh + j] += row[i] * row[j];
  const inv = invert(yty, nCh);
  const pinv = new Array(nCh * nDirs).fill(0);
  for (let i = 0; i < nCh; i++)
    for (let s = 0; s < nDirs; s++) {
      let v = 0;
      for (let k = 0; k < nCh; k++) v += inv[i * nCh + k] * Y[s][k];
      pinv[i * nDirs + s] = v;
    }
  const out = { dirs, pinv };
  layouts.set(order, out);
  return out;
}

/**
 * (n_ch x n_ch) row-major matrix M with ambi' = M ambi: the field turned by the 3x3 rotation R
 * (a plane wave from d then comes from R d). Same construction as the engine.
 */
export function shRotation(R: Mat3, order = 2): Float64Array {
  const { dirs, pinv } = layout(order);
  const nCh = channelsOf(order);
  const nDirs = dirs.length;
  // X = pinv(Y) Yr solves Y X = Yr; M = X^T.
  const Yr = dirs.map((d) =>
    shSn3d(R[0] * d[0] + R[1] * d[1] + R[2] * d[2], R[3] * d[0] + R[4] * d[1] + R[5] * d[2], R[6] * d[0] + R[7] * d[1] + R[8] * d[2], order),
  );
  const M = new Float64Array(nCh * nCh);
  // a rotation never mixes degrees: only the diagonal blocks (286 of the 1296 entries at order 5)
  for (let l = 0; l <= order; l++)
    for (let i = l * l; i < channelsOf(l); i++)
      for (let j = l * l; j < channelsOf(l); j++) {
        let v = 0;
        for (let s = 0; s < nDirs; s++) v += pinv[i * nDirs + s] * Yr[s][j];
        // X[i][j] -> M[j][i]
        M[j * nCh + i] = Math.abs(v) < 1e-12 ? 0 : v;
      }
  return M;
}

/** Field matrix for a head orientation (yaw, pitch in degrees). */
export function headRotationMatrix(yawDeg: number, pitchDeg = 0, order = 2): Float64Array {
  return shRotation(headToField(yawDeg, pitchDeg), order);
}

/**
 * Closed form for a field rotation about +z by `alphaDeg` (yaw only): in each degree, the pair
 * (l, -m), (l, m) turns by m alpha (order 2: (Y, X) and (T, S) by alpha, (V, U) by 2 alpha), the
 * m = 0 channels stay. Used to cross-check shRotation.
 */
export function yawRotationClosedForm(alphaDeg: number, order = 2): Float64Array {
  const nCh = channelsOf(order);
  const M = new Float64Array(nCh * nCh);
  for (let l = 0; l <= order; l++) {
    const mid = l * l + l;
    M[mid * nCh + mid] = 1;
    for (let m = 1; m <= l; m++) {
      const c = Math.cos(m * alphaDeg * DEG);
      const s = Math.sin(m * alphaDeg * DEG);
      const sn = mid - m;
      const cs = mid + m;
      // sin-type' = c sin-type + s cos-type ; cos-type' = c cos-type - s sin-type
      M[sn * nCh + sn] = c;
      M[sn * nCh + cs] = s;
      M[cs * nCh + cs] = c;
      M[cs * nCh + sn] = -s;
    }
  }
  return M;
}
