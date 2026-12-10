// Mean of the parameters over the receivers shown in the comparisons.
import { BANDS_HZ, type BandValues, type MetricKey, type PairMetrics, type ScalarKey } from '../../api';
import { BAND63_KEYS, type CardValues } from '../../lib/metrics';
import type { ResolvedCard } from './cards';
import { drawable } from './charts';

const BAND_KEYS: MetricKey[] = ['T20', 'T30', 'EDT', 'C50', 'C80', 'D50', 'Ts_ms', 'SPL_db', 'G_db', 'MTI', 'STI_signal_db', 'JLF', 'LJ_db'];
const SCALAR_KEYS: ScalarKey[] = ['STI', 'SPL_dbz', 'SPL_dba', 'SPL_dbc'];

const finite = (v: number | null | undefined): v is number => v !== null && v !== undefined && Number.isFinite(v);

/** Arithmetic mean of the finite values and how many there were. */
function mean(values: (number | null | undefined)[]): { v: number | null; used: number } {
  const ok = values.filter(finite);
  return { v: ok.length ? ok.reduce((a, x) => a + x, 0) / ok.length : null, used: ok.length };
}

export interface ReceiverMean extends CardValues {
  label: string;
  /** Pairs without a value, per single number. */
  missingScalars: Partial<Record<ScalarKey, number>>;
}

/**
 * The mean over receivers: one value per distinct pair (simulation, source or sum, receiver,
 * result type) of the comparisons shown, so a receiver shown twice counts once and a
 * comparison that averages several receivers brings each of them. Arithmetic mean of each
 * parameter per band, levels in dB included, over the pairs that have a value there.
 * `missing` holds, per band, how many pairs had none. Null with fewer than two pairs.
 */
export function receiverMean(cards: ResolvedCard[]): ReceiverMean | null {
  const seen = new Map<string, PairMetrics>();
  for (const c of drawable(cards))
    for (const p of c.pairs) {
      const k = `${c.card.simId}|${p.source_id}|${p.receiver_id}|${c.part}`;
      if (!seen.has(k)) seen.set(k, p.metrics ?? {});
    }
  const ms = Array.from(seen.values());
  const n = ms.length;
  if (n < 2) return null;
  // "receivers" when they all hear one source of one simulation, else "pairs"
  const oneSource = new Set(Array.from(seen.keys()).map((k) => k.split('|').filter((_, i) => i !== 2).join('|'))).size === 1;
  const label = `Mean of ${n} ${oneSource ? 'receivers' : 'pairs'}`;
  const out: ReceiverMean = { bands: {}, missing: {}, scalars: {}, n, band63: null, missing63: {}, label, missingScalars: {} };
  for (const k of BAND_KEYS) {
    if (!ms.some((m) => m[k])) continue;
    const per = BANDS_HZ.map((_, i) => mean(ms.map((m) => m[k]?.[i])));
    out.bands[k] = per.map((x) => x.v) as BandValues;
    out.missing[k] = per.map((x) => n - x.used);
  }
  for (const k of SCALAR_KEYS) {
    const r = mean(ms.map((m) => m[k]));
    out.scalars[k] = r.v;
    out.missingScalars[k] = n - r.used;
  }
  if (ms.some((m) => m.band63)) {
    out.band63 = {};
    for (const k of BAND63_KEYS) {
      const r = mean(ms.map((m) => m.band63?.[k]));
      out.band63[k] = r.v;
      out.missing63[k] = n - r.used;
    }
  }
  return out;
}
