// "Parametric study" dialog: vary one or two parameters of a simulation, queue the variants.
import { useEffect, useMemo, useState } from 'react';
import { errorMessage, type Material, type Simulation } from '../../api';
import { useApp } from '../../AppContext';
import { Modal, Spinner } from '../../components/ui';
import { fmtDate, plural } from '../../lib/format';
import { href, navigate } from '../../lib/router';
import { KIND_LABELS, MAX_VARIANTS, parseNumbers, studyApi, type Study, type StudyAxis, type StudyKind, type StudyParameterBody } from '../../lib/studyApi';

const KINDS: StudyKind[] = ['material', 'thickness', 'flow_resistivity', 'scattering', 'source_position', 'receiver_position', 'transition'];
const LAYER_KINDS: StudyKind[] = ['material', 'thickness', 'flow_resistivity', 'scattering'];
type PosMode = StudyAxis | 'line';

interface ParamState {
  kind: StudyKind;
  target: string;
  /** Material ids (material kind). */
  materials: string[];
  /** Number list or range (numeric kinds and one coordinate). */
  text: string;
  posMode: PosMode;
  /** Line end and count (posMode 'line': from the point's current position). */
  lineEnd: [string, string, string];
  lineN: string;
}

function fresh(kind: StudyKind, sim: Simulation): ParamState {
  const layer = Object.keys(sim.layers)[0] ?? '';
  const point = kind === 'source_position' ? sim.sources[0] : sim.receivers[0];
  const text = { thickness: '25, 50, 100, 200', flow_resistivity: '5000, 10000, 20000, 40000', scattering: '0.05, 0.2, 0.5, 0.8', transition: '250, 355, 500, 710' } as Partial<Record<StudyKind, string>>;
  const p = point?.position ?? [0, 0, 0];
  return {
    kind,
    target: LAYER_KINDS.includes(kind) ? layer : kind === 'transition' ? '' : (point?.id ?? ''),
    materials: [],
    text: text[kind] ?? (point ? `${(p[0] - 1).toFixed(2)}..${(p[0] + 1).toFixed(2)}/5` : ''),
    posMode: 'x',
    lineEnd: [String(p[0] + 1), String(p[1]), String(p[2])],
    lineN: '5',
  };
}

/** The request of one parameter, or an error message. */
function build(p: ParamState, sim: Simulation): StudyParameterBody | string {
  if (p.kind === 'material') {
    if (!p.target) return 'choose a layer';
    if (p.materials.length < 1) return 'tick at least one material';
    return { kind: 'material', target: p.target, values: p.materials };
  }
  if (p.kind === 'source_position' || p.kind === 'receiver_position') {
    const pt = (p.kind === 'source_position' ? sim.sources : sim.receivers).find((x) => x.id === p.target);
    if (!pt) return `choose a ${p.kind === 'source_position' ? 'source' : 'receiver'}`;
    if (p.posMode === 'line') {
      const end = p.lineEnd.map(Number);
      const n = Number(p.lineN);
      if (end.some((x) => !Number.isFinite(x))) return 'the line end needs three numbers';
      if (!Number.isInteger(n) || n < 2) return 'a line needs at least 2 positions';
      const a = pt.position;
      const values = Array.from({ length: n }, (_, i) => a.map((c, k) => Number((c + ((end[k] - c) * i) / (n - 1)).toFixed(4))));
      return { kind: p.kind, target: p.target, axis: null, values };
    }
    const v = parseNumbers(p.text);
    if (typeof v === 'string') return v;
    return { kind: p.kind, target: p.target, axis: p.posMode, values: v };
  }
  const v = parseNumbers(p.text);
  if (typeof v === 'string') return v;
  return { kind: p.kind, target: p.kind === 'transition' ? null : p.target, values: v };
}

function count(b: StudyParameterBody | string): number {
  return typeof b === 'string' ? 0 : b.values.length;
}

export function StudyDialog({ sim, flush, onClose }: { sim: Simulation; flush: () => Promise<boolean>; onClose: () => void }) {
  const app = useApp();
  const materials = app.materials?.materials ?? [];
  const [params, setParams] = useState<ParamState[]>([fresh('material', sim)]);
  const [name, setName] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [existing, setExisting] = useState<Study[] | null>(null);

  useEffect(() => {
    let live = true;
    studyApi
      .list(sim.id)
      .then((s) => live && setExisting(s))
      .catch(() => live && setExisting([]));
    return () => {
      live = false;
    };
  }, [sim.id]);

  const bodies = params.map((p) => build(p, sim));
  const n = bodies.reduce((a, b) => a * count(b), 1);
  const firstError = bodies.find((b) => typeof b === 'string') as string | undefined;
  const advancedWave = sim.settings.mode === 'advanced' && sim.settings.solvers !== 'geometrical';
  // a variant simulation carries the id of its study (not part of the Simulation type)
  const parentStudy = (sim as Simulation & { study?: { id: string } }).study?.id ?? null;

  const set = (i: number, patch: Partial<ParamState>) => setParams((ps) => ps.map((p, k) => (k === i ? { ...p, ...patch } : p)));

  const create = async (run: boolean) => {
    if (firstError || !n) return;
    setBusy(true);
    setError(null);
    try {
      if (!(await flush())) throw new Error('the simulation could not be saved first');
      const study = await studyApi.create(sim.id, {
        name: name.trim() || undefined,
        run,
        parameters: bodies as StudyParameterBody[],
      });
      void app.refreshTree();
      app.toast('success', `${plural(study.variants.length, 'variant')} created${run ? ' and queued' : ''}`);
      navigate(href.study(study.id));
    } catch (e) {
      setError(errorMessage(e));
      setBusy(false);
    }
  };

  return (
    <Modal title="Parametric study" onClose={onClose} width={680}>
      <div className="modal-body">
        <p className="small muted" style={{ marginTop: 0 }}>
          Vary one parameter, or two for a grid of every combination. Each variant becomes a copy of this simulation with the value set, and runs in the queue
          one after the other. The study page then plots a parameter against the varied value.
        </p>
        {existing && existing.length > 0 && (
          <div className="notice notice-info">
            Studies of this simulation:{' '}
            {existing.map((s, i) => (
              <span key={s.id}>
                {i > 0 && ', '}
                <a href={href.study(s.id)} title={`Created ${fmtDate(s.created)}`}>
                  {s.name}
                </a>{' '}
                ({plural(s.variants.length, 'variant')})
              </span>
            ))}
          </div>
        )}
        {parentStudy && (
          <div className="notice notice-info">
            This simulation is a variant of a study: <a href={href.study(parentStudy)}>open the study</a>. A new study here varies this variant.
          </div>
        )}
        <label className="field">
          <span>Study name</span>
          <input value={name} placeholder={`Study of ${sim.name}`} onChange={(e) => setName(e.target.value)} />
        </label>
        {params.map((p, i) => (
          <ParamEditor
            key={i}
            index={i}
            p={p}
            sim={sim}
            materials={materials}
            advancedWave={advancedWave}
            error={typeof bodies[i] === 'string' ? (bodies[i] as string) : null}
            onChange={(patch) => set(i, patch)}
            onKind={(kind) => set(i, fresh(kind, sim))}
            onRemove={i > 0 ? () => setParams((ps) => ps.slice(0, 1)) : undefined}
          />
        ))}
        {params.length === 1 && (
          <button className="btn btn-sm" onClick={() => setParams((ps) => [...ps, fresh(ps[0].kind === 'scattering' ? 'material' : 'scattering', sim)])}>
            + Second parameter (grid)
          </button>
        )}
        <div className="small" style={{ marginTop: 10 }}>
          {n > 0 ? (
            <>
              <b>{plural(n, 'variant')}</b>: {plural(n, 'simulation')} added to this geometry{n > MAX_VARIANTS ? ` (at most ${MAX_VARIANTS})` : ''}.
            </>
          ) : (
            <span className="text-warn">{firstError}</span>
          )}
        </div>
        {error && <div className="notice notice-err">{error}</div>}
      </div>
      <div className="modal-footer">
        <button className="btn" onClick={onClose} disabled={busy}>
          Cancel
        </button>
        <button className="btn" onClick={() => void create(false)} disabled={busy || !n || n > MAX_VARIANTS} title="Create the variant simulations without running them">
          Create only
        </button>
        <button className="btn btn-primary" onClick={() => void create(true)} disabled={busy || !n || n > MAX_VARIANTS}>
          {busy ? <Spinner size={12} /> : null} Create and run
        </button>
      </div>
    </Modal>
  );
}

function ParamEditor({
  index,
  p,
  sim,
  materials,
  advancedWave,
  error,
  onChange,
  onKind,
  onRemove,
}: {
  index: number;
  p: ParamState;
  sim: Simulation;
  materials: Material[];
  advancedWave: boolean;
  error: string | null;
  onChange: (patch: Partial<ParamState>) => void;
  onKind: (k: StudyKind) => void;
  onRemove?: () => void;
}) {
  const [query, setQuery] = useState('');
  const layers = Object.keys(sim.layers);
  const isLayer = LAYER_KINDS.includes(p.kind);
  const isPos = p.kind === 'source_position' || p.kind === 'receiver_position';
  const points = p.kind === 'source_position' ? sim.sources : sim.receivers;
  const current = isLayer ? materials.find((m) => m.id === sim.layers[p.target]?.material_id) : undefined;
  const porousNeeded = (p.kind === 'thickness' || p.kind === 'flow_resistivity') && current?.physical?.type !== 'porous';
  const shown = useMemo(() => {
    const q = query.trim().toLowerCase();
    const list = q ? materials.filter((m) => `${m.name} ${m.category} ${m.library}`.toLowerCase().includes(q)) : materials;
    const picked = materials.filter((m) => p.materials.includes(m.id));
    return [...picked, ...list.filter((m) => !p.materials.includes(m.id)).slice(0, 60)];
  }, [materials, query, p.materials]);
  const toggle = (id: string) => onChange({ materials: p.materials.includes(id) ? p.materials.filter((x) => x !== id) : [...p.materials, id] });

  return (
    <fieldset className="pad" style={{ border: '1px solid var(--border, #3a4148)', borderRadius: 6, margin: '10px 0' }}>
      <legend className="small">
        Parameter {index + 1}
        {onRemove && (
          <button className="link small" style={{ marginLeft: 8 }} onClick={onRemove}>
            remove
          </button>
        )}
      </legend>
      <div className="form-grid compact">
        <label>Vary</label>
        <select value={p.kind} onChange={(e) => onKind(e.target.value as StudyKind)} aria-label="Varied parameter">
          {KINDS.map((k) => (
            <option key={k} value={k} disabled={k === 'transition' && !advancedWave} title={k === 'transition' && !advancedWave ? 'Advanced mode with the wave solver only' : undefined}>
              {KIND_LABELS[k]}
            </option>
          ))}
        </select>
        {isLayer && (
          <>
            <label>Layer</label>
            <select value={p.target} onChange={(e) => onChange({ target: e.target.value })} aria-label="Layer">
              {layers.map((l) => (
                <option key={l} value={l}>
                  {l}
                </option>
              ))}
            </select>
          </>
        )}
        {isPos && (
          <>
            <label>{p.kind === 'source_position' ? 'Source' : 'Receiver'}</label>
            <select value={p.target} onChange={(e) => onChange({ target: e.target.value })} aria-label="Point">
              {points.map((x) => (
                <option key={x.id} value={x.id} disabled={!!x.path}>
                  {x.name}
                  {x.path ? ' (moving: not available)' : ''}
                </option>
              ))}
            </select>
            <label>Along</label>
            <select value={p.posMode} onChange={(e) => onChange({ posMode: e.target.value as PosMode })} aria-label="Coordinate">
              <option value="x">x coordinate (m)</option>
              <option value="y">y coordinate (m)</option>
              <option value="z">z coordinate (m)</option>
              <option value="line">a line from its position</option>
            </select>
          </>
        )}
        {p.kind === 'material' ? (
          <>
            <label>Materials</label>
            <div>
              <input type="search" placeholder="Search materials…" value={query} onChange={(e) => setQuery(e.target.value)} style={{ width: '100%' }} />
              <div style={{ maxHeight: 160, overflowY: 'auto', marginTop: 4 }}>
                {shown.map((m) => (
                  <label key={m.id} className="check small" style={{ display: 'block' }}>
                    <input type="checkbox" checked={p.materials.includes(m.id)} onChange={() => toggle(m.id)} /> {m.name}{' '}
                    <span className="muted">
                      ({m.library}, α {m.absorption.slice(2, 4).map((a) => a.toFixed(2)).join('/')} at 500/1k)
                    </span>
                  </label>
                ))}
              </div>
            </div>
          </>
        ) : isPos && p.posMode === 'line' ? (
          <>
            <label>Line end (m)</label>
            <div className="row gap">
              {(['x', 'y', 'z'] as const).map((a, k) => (
                <label key={a} className="inline-field">
                  {a}{' '}
                  <input
                    style={{ width: 70 }}
                    value={p.lineEnd[k]}
                    onChange={(e) => {
                      const next = [...p.lineEnd] as [string, string, string];
                      next[k] = e.target.value;
                      onChange({ lineEnd: next });
                    }}
                  />
                </label>
              ))}
              <label className="inline-field">
                positions <input style={{ width: 50 }} value={p.lineN} onChange={(e) => onChange({ lineN: e.target.value })} />
              </label>
            </div>
          </>
        ) : (
          <>
            <label>Values</label>
            <input value={p.text} onChange={(e) => onChange({ text: e.target.value })} placeholder="25, 50, 100   or   25..200/5" title="Numbers separated by commas, or START..STOP/N (N values, both ends included)" />
          </>
        )}
      </div>
      {porousNeeded && (
        <div className="small text-warn">
          The material of this layer has no porous model. Give it a porous absorber first (Materials: New material, Porous), then vary its thickness or flow resistivity.
        </div>
      )}
      {p.kind === 'transition' && !advancedWave && <div className="small text-warn">The transition frequency needs the Advanced mode with the wave solver.</div>}
      {error && <div className="small muted">{error}</div>}
    </fieldset>
  );
}
