// Parametric studies: the client side of /api/simulations/{id}/studies and /api/studies/{id}.
import { ApiError, type PairMetrics, type SimulationStatus } from '../api';

export type StudyKind = 'material' | 'thickness' | 'flow_resistivity' | 'scattering' | 'source_position' | 'receiver_position' | 'transition';
export type StudyAxis = 'x' | 'y' | 'z';

/** A varied parameter as sent: values are material ids, numbers, or [x, y, z] positions. */
export interface StudyParameterBody {
  kind: StudyKind;
  target?: string | null;
  axis?: StudyAxis | null;
  values: (string | number | number[])[];
}

/** A varied parameter as stored (checked and labelled by the server). */
export interface StudyParameter extends StudyParameterBody {
  label: string;
  value_labels: string[];
  /** Numeric axis for charts: the values, the index for materials, the distance along the path for positions. */
  axis_values: number[];
  axis_label: string;
}

export interface StudyVariant {
  index: number[];
  labels: Record<string, string>;
  simulation_id: string;
  status: SimulationStatus | 'deleted';
  has_results: boolean;
  stale: boolean;
  name: string | null;
}

export interface Study {
  id: string;
  name: string;
  base_simulation_id: string;
  geometry_id: string;
  created: string;
  parameters: StudyParameter[];
  variants: StudyVariant[];
  counts: Record<string, number>;
}

export interface StudyTableSource {
  source_id: string;
  name: string;
  mean: PairMetrics;
  receivers: { receiver_id: string; name: string; metrics: PairMetrics }[];
}

export interface StudyTable {
  study: Pick<Study, 'id' | 'name' | 'base_simulation_id' | 'parameters' | 'counts'>;
  bands_hz: number[];
  variants: (StudyVariant & { sources: StudyTableSource[] })[];
}

export const KIND_LABELS: Record<StudyKind, string> = {
  material: 'Material of a layer',
  thickness: 'Thickness of a porous layer (mm)',
  flow_resistivity: 'Flow resistivity of a porous layer (Pa s/m²)',
  scattering: 'Scattering of a layer',
  source_position: 'Position of a source',
  receiver_position: 'Position of a receiver',
  transition: 'Transition frequency (Hz)',
};

export const MAX_VARIANTS = 64;

async function call<T>(method: string, path: string, body?: unknown): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`/api${path}`, {
      method,
      headers: body !== undefined ? { 'Content-Type': 'application/json' } : undefined,
      body: body !== undefined ? JSON.stringify(body) : undefined,
    });
  } catch (e) {
    throw new ApiError(0, `Server unreachable (${(e as Error).message})`);
  }
  if (!res.ok) {
    let message = `${res.status} ${res.statusText}`;
    try {
      const d = ((await res.json()) as { detail?: unknown }).detail;
      if (typeof d === 'string') message = d;
      else if (d != null) message = JSON.stringify(d);
    } catch {
      /* keep the status line */
    }
    throw new ApiError(res.status, message);
  }
  return (await res.json()) as T;
}

const enc = encodeURIComponent;

export const studyApi = {
  create: (simId: string, body: { name?: string; run?: boolean; parameters: StudyParameterBody[] }) =>
    call<Study>('POST', `/simulations/${enc(simId)}/studies`, body),
  list: (simId: string) => call<Study[]>('GET', `/simulations/${enc(simId)}/studies`),
  get: (studyId: string) => call<Study>('GET', `/studies/${enc(studyId)}`),
  table: (studyId: string) => call<StudyTable>('GET', `/studies/${enc(studyId)}/table`),
  run: (studyId: string, onlyMissing = true) => call<{ jobs: string[]; study: Study }>('POST', `/studies/${enc(studyId)}/run`, { only_missing: onlyMissing }),
  remove: (studyId: string, simulations: boolean) => call<{ ok: boolean }>('DELETE', `/studies/${enc(studyId)}?simulations=${simulations ? 'true' : 'false'}`),
};

/**
 * Numbers from text: "25, 50, 100" or a range "25..100/4" (4 values, both ends included).
 * Returns an error message instead when the text does not parse.
 */
export function parseNumbers(text: string): number[] | string {
  const t = text.trim();
  const m = /^\s*([-+0-9.eE]+)\s*\.\.\s*([-+0-9.eE]+)\s*\/\s*(\d+)\s*$/.exec(t);
  if (m) {
    const a = Number(m[1]);
    const b = Number(m[2]);
    const n = Number(m[3]);
    if (!Number.isFinite(a) || !Number.isFinite(b) || n < 2) return 'a range is START..STOP/N with N ≥ 2';
    return Array.from({ length: n }, (_, i) => Number((a + ((b - a) * i) / (n - 1)).toPrecision(10)));
  }
  const parts = t.split(/[,;\s]+/).filter(Boolean);
  if (!parts.length) return 'give at least one value';
  const out = parts.map(Number);
  if (out.some((x) => !Number.isFinite(x))) return 'numbers separated by commas, or START..STOP/N';
  return out;
}
