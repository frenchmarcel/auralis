import type { PhysicalSpec, SpecLayer } from '../api';

const MODEL_NAMES: Record<string, string> = {
  miki: 'Miki',
  delany_bazley: 'Delany-Bazley',
  jca: 'JCA',
  air: 'air',
  panel: 'limp panel',
  screen: 'resistive screen',
};

const n = (v: number, digits = 0) => Number(v.toFixed(digits)).toLocaleString('en-US');

/** One line for a layer of a stack (engine units: metres). */
export function describeLayer(l: SpecLayer): string {
  switch (l.model) {
    case 'air':
      return `air ${n(l.d * 1000, 1)} mm`;
    case 'miki':
    case 'delany_bazley':
      return `${MODEL_NAMES[l.model]} ${n(l.d * 1000, 1)} mm, σ ${n(l.sigma)} Pa·s/m²`;
    case 'jca':
      return `JCA ${n(l.d * 1000, 1)} mm, σ ${n(l.sigma)}, φ ${l.phi}, α∞ ${l.alpha_inf}, Λ ${n(l.lam_v * 1e6)} µm, Λ′ ${n(l.lam_t * 1e6)} µm`;
    case 'panel':
      return `limp panel ${n(l.m, 2)} kg/m²${l.r ? `, r ${n(l.r)} Pa·s/m` : ''}${l.k ? `, k ${n(l.k)} N/m³` : ''}`;
    case 'screen':
      return `screen ${n(l.r)} Pa·s/m`;
  }
}

/** A short description of an engine spec, for the library and the material list. */
export function describeSpec(s: PhysicalSpec): string {
  if ('layers' in s) return `stack on a rigid wall: ${s.layers.map(describeLayer).join(' | ')}`;
  if ('panel' in s) {
    const p = s.panel;
    return `resonant panel ${n(p.m, 2)} kg/m² over ${n(p.cavity_mm)} mm of air${p.fill_mm ? ` (${n(p.fill_mm)} mm fill, σ ${n(p.fill_sigma ?? 0)})` : ''}, Q ${p.q ?? 2}`;
  }
  const jca = s.model === 'jca' ? `, φ ${s.phi}, α∞ ${s.alpha_inf}, Λ ${s.lam_v_um} µm, Λ′ ${s.lam_t_um} µm` : '';
  return `${MODEL_NAMES[s.model]} ${n(s.thickness_mm, 1)} mm, σ ${n(s.sigma)} Pa·s/m²${jca}${s.air_gap_mm ? `, air gap ${n(s.air_gap_mm)} mm` : ''}`;
}

/** Nominal third-octave centres (Hz), 20 Hz - 20 kHz. */
export const THIRDS_HZ = [20, 25, 31.5, 40, 50, 63, 80, 100, 125, 160, 200, 250, 315, 400, 500, 630, 800, 1000, 1250, 1600, 2000, 2500, 3150, 4000, 5000, 6300, 8000, 10000, 12500, 16000, 20000];

/**
 * Octave values (125 Hz - 8 kHz) of a third-octave table: the mean of each octave's three
 * thirds, rounded to 3 decimals, as the server does. null where a third is missing.
 */
export function octavesFromThirds(f: number[], alpha: number[], centers: number[]): (number | null)[] {
  return centers.map((c) => {
    const vals: number[] = [];
    for (const k of [-1, 0, 1]) {
      const t = c * 2 ** (k / 3);
      let j = 0;
      for (let i = 1; i < f.length; i++) if (Math.abs(f[i] - t) < Math.abs(f[j] - t)) j = i;
      if (!f.length || Math.abs(f[j] / t - 1) > 0.06) return null;
      vals.push(alpha[j]);
    }
    return Math.round((1000 * vals.reduce((a, b) => a + b, 0)) / 3) / 1000;
  });
}
