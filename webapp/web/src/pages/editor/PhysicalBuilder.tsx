import { useEffect, useMemo, useState, type ReactNode } from 'react';
import type { Data, Layout } from 'plotly.js';
import { BANDS_HZ, errorMessage, materialsApi, type PhysicalPreview, type PhysicalSpec, type SpecLayer } from '../../api';
import { Plot } from '../../components/Plot';
import { ErrorBox, NumField, Segmented, Spinner } from '../../components/ui';
import { ABS_MAX, COLORS } from '../../lib/colors';
import { bandLabel, fmtNum } from '../../lib/format';
import { describeLayer } from '../../lib/physicalSpec';

type Kind = 'porous' | 'panel' | 'stack';
type PorousModel = 'jca' | 'miki' | 'delany_bazley';
type RowModel = SpecLayer['model'];

interface Porous {
  model: PorousModel;
  sigma: number;
  thickness_mm: number;
  air_gap_mm: number;
  phi: number;
  alpha_inf: number;
  lam_v_um: number;
  lam_t_um: number;
}

interface Panel {
  m: number;
  cavity_mm: number;
  q: number;
  k: number;
  fill_mm: number;
  fill_sigma: number;
}

/** One stack row in the units people type: mm, µm. */
interface Row {
  model: RowModel;
  d_mm: number;
  sigma: number;
  phi: number;
  alpha_inf: number;
  lam_v_um: number;
  lam_t_um: number;
  m: number;
  r: number;
  k: number;
}

const DEFAULT_POROUS: Porous = { model: 'jca', sigma: 20000, thickness_mm: 50, air_gap_mm: 0, phi: 0.97, alpha_inf: 1.05, lam_v_um: 100, lam_t_um: 200 };
const DEFAULT_PANEL: Panel = { m: 10, cavity_mm: 100, q: 2, k: 0, fill_mm: 50, fill_sigma: 10000 };
const ROW: Row = { model: 'air', d_mm: 50, sigma: 10000, phi: 0.97, alpha_inf: 1.05, lam_v_um: 100, lam_t_um: 200, m: 10, r: 0, k: 0 };
const DEFAULT_STACK: Row[] = [
  { ...ROW, model: 'panel', m: 8 },
  { ...ROW, model: 'miki', d_mm: 50 },
  { ...ROW, model: 'air', d_mm: 100 },
];

const MODEL_LABELS: Record<RowModel, string> = {
  air: 'Air gap',
  miki: 'Porous (Miki)',
  delany_bazley: 'Porous (Delany-Bazley)',
  jca: 'Porous (JCA)',
  panel: 'Limp panel (mass)',
  screen: 'Resistive screen (fleece)',
};
const POROUS_LABELS: Record<PorousModel, string> = { jca: 'Johnson-Champoux-Allard (JCA)', miki: 'Miki', delany_bazley: 'Delany-Bazley' };

function rowLayer(r: Row): SpecLayer {
  const d = r.d_mm / 1000;
  switch (r.model) {
    case 'air':
      return { model: 'air', d };
    case 'miki':
    case 'delany_bazley':
      return { model: r.model, d, sigma: r.sigma };
    case 'jca':
      return { model: 'jca', d, sigma: r.sigma, phi: r.phi, alpha_inf: r.alpha_inf, lam_v: r.lam_v_um * 1e-6, lam_t: r.lam_t_um * 1e-6 };
    case 'panel':
      return { model: 'panel', m: r.m, ...(r.r > 0 ? { r: r.r } : {}), ...(r.k > 0 ? { k: r.k } : {}) };
    case 'screen':
      return { model: 'screen', r: r.r };
  }
}

/** The engine spec of the current inputs. */
function specOf(kind: Kind, p: Porous, pa: Panel, rows: Row[]): PhysicalSpec {
  if (kind === 'porous') {
    const base = { model: p.model, sigma: p.sigma, thickness_mm: p.thickness_mm, air_gap_mm: p.air_gap_mm };
    return p.model === 'jca' ? { ...base, phi: p.phi, alpha_inf: p.alpha_inf, lam_v_um: p.lam_v_um, lam_t_um: p.lam_t_um } : base;
  }
  if (kind === 'panel')
    return {
      panel: { m: pa.m, cavity_mm: pa.cavity_mm, q: pa.q, ...(pa.k > 0 ? { k: pa.k } : {}), ...(pa.fill_mm > 0 ? { fill_mm: pa.fill_mm, fill_sigma: pa.fill_sigma } : {}) },
    };
  return { layers: rows.map(rowLayer) };
}

function Field({ label, unit, title, children }: { label: string; unit?: string; title?: string; children: ReactNode }) {
  return (
    <>
      <label title={title}>{label}</label>
      <div className="row gap">
        {children}
        {unit && <span className="muted small">{unit}</span>}
      </div>
    </>
  );
}

/**
 * The engine's physical models (auralis.engine.poromat): a porous layer (JCA, Miki or
 * Delany-Bazley) on an air gap, a resonant panel over a cavity, or a free stack of layers. The
 * random-incidence α is computed live by the server; the spec it reports upward is what the
 * material stores and what the simulation receives, unchanged.
 */
export function PhysicalBuilder({ onSpec }: { onSpec: (spec: PhysicalSpec | null) => void }) {
  const [kind, setKind] = useState<Kind>('porous');
  const [porous, setPorous] = useState<Porous>(DEFAULT_POROUS);
  const [panel, setPanel] = useState<Panel>(DEFAULT_PANEL);
  const [rows, setRows] = useState<Row[]>(DEFAULT_STACK);
  const [preview, setPreview] = useState<PhysicalPreview | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const spec = useMemo(() => specOf(kind, porous, panel, rows), [kind, porous, panel, rows]);
  const key = JSON.stringify(spec);

  useEffect(() => {
    let cancelled = false;
    setBusy(true);
    const t = window.setTimeout(async () => {
      try {
        const r = await materialsApi.physicalPreview(spec);
        if (!cancelled) {
          setPreview(r);
          setError(null);
          onSpec(r.spec);
        }
      } catch (e) {
        if (!cancelled) {
          setError(errorMessage(e));
          setPreview(null);
          onSpec(null);
        }
      } finally {
        if (!cancelled) setBusy(false);
      }
    }, 300);
    return () => {
      cancelled = true;
      window.clearTimeout(t);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key]);

  const setP = (patch: Partial<Porous>) => setPorous((p) => ({ ...p, ...patch }));
  const setPa = (patch: Partial<Panel>) => setPanel((p) => ({ ...p, ...patch }));
  const setRow = (i: number, patch: Partial<Row>) => setRows((rs) => rs.map((r, j) => (j === i ? { ...r, ...patch } : r)));
  const moveRow = (i: number, by: number) =>
    setRows((rs) => {
      const j = i + by;
      if (j < 0 || j >= rs.length) return rs;
      const out = [...rs];
      [out[i], out[j]] = [out[j], out[i]];
      return out;
    });

  return (
    <div className="new-mat-grid">
      <div>
        <div className="row gap">
          <Segmented<Kind>
            value={kind}
            onChange={setKind}
            options={[
              { value: 'porous', label: 'Porous layer', title: 'One porous layer on an optional air gap, rigid backing: JCA, Miki or Delany-Bazley' },
              { value: 'panel', label: 'Resonant panel', title: 'A limp panel (plasterboard, glazing, wood) over an air cavity, optional fill: a mass-spring absorber' },
              { value: 'stack', label: 'Layered stack', title: 'Any layers front to back on a rigid wall: panels, screens, porous layers, air gaps' },
            ]}
          />
        </div>
        {kind === 'porous' && (
          <div className="form-grid">
            <label>Model</label>
            <select value={porous.model} onChange={(e) => setP({ model: e.target.value as PorousModel })}>
              {(Object.keys(POROUS_LABELS) as PorousModel[]).map((m) => (
                <option key={m} value={m}>
                  {POROUS_LABELS[m]}
                </option>
              ))}
            </select>
            <Field label="Flow resistivity σ" unit="Pa·s/m²">
              <NumField value={porous.sigma} min={200} max={5e6} step={1000} digits={0} onChange={(v) => setP({ sigma: v ?? 20000 })} width={110} />
            </Field>
            {porous.model === 'jca' && (
              <>
                <Field label="Porosity φ" title="Share of the volume that is air (0.9-0.99 for wools and foams)">
                  <NumField value={porous.phi} min={0.05} max={0.999} step={0.01} digits={3} onChange={(v) => setP({ phi: v ?? 0.97 })} width={110} />
                </Field>
                <Field label="Tortuosity α∞" title="1 for straight pores, 1.0-1.1 for wools, up to 2-3 for some foams">
                  <NumField value={porous.alpha_inf} min={1} max={4} step={0.05} digits={2} onChange={(v) => setP({ alpha_inf: v ?? 1.05 })} width={110} />
                </Field>
                <Field label="Viscous length Λ" unit="µm" title="Characteristic viscous length (typically 20-300 µm)">
                  <NumField value={porous.lam_v_um} min={5} max={2000} step={10} digits={0} onChange={(v) => setP({ lam_v_um: v ?? 100 })} width={110} />
                </Field>
                <Field label="Thermal length Λ′" unit="µm" title="Characteristic thermal length, usually about twice Λ">
                  <NumField value={porous.lam_t_um} min={5} max={4000} step={10} digits={0} onChange={(v) => setP({ lam_t_um: v ?? 200 })} width={110} />
                </Field>
              </>
            )}
            <Field label="Thickness" unit="mm">
              <NumField value={porous.thickness_mm} min={0.1} max={2000} step={5} digits={1} onChange={(v) => setP({ thickness_mm: v ?? 50 })} width={110} />
            </Field>
            <Field label="Air gap behind" unit="mm">
              <NumField value={porous.air_gap_mm} min={0} max={5000} step={10} digits={0} onChange={(v) => setP({ air_gap_mm: v ?? 0 })} width={110} />
            </Field>
          </div>
        )}
        {kind === 'panel' && (
          <div className="form-grid">
            <Field label="Surface mass" unit="kg/m²" title="Mass per area of the panel: 12.5 mm plasterboard is about 10 kg/m², 6 mm glass 15 kg/m²">
              <NumField value={panel.m} min={0.05} max={500} step={0.5} digits={2} onChange={(v) => setPa({ m: v ?? 10 })} width={110} />
            </Field>
            <Field label="Cavity depth" unit="mm">
              <NumField value={panel.cavity_mm} min={1} max={2000} step={10} digits={0} onChange={(v) => setPa({ cavity_mm: v ?? 100 })} width={110} />
            </Field>
            <Field label="Quality factor Q" title="Sharpness of the resonance: losses of the panel and its mounting (2 by default)">
              <NumField value={panel.q} min={0.2} max={50} step={0.5} digits={1} onChange={(v) => setPa({ q: v ?? 2 })} width={110} />
            </Field>
            <Field label="Mounting stiffness" unit="N/m³" title="Stiffness of the frame and sealant, when known; 0 = the air spring alone">
              <NumField value={panel.k} min={0} max={1e9} step={1e5} digits={0} onChange={(v) => setPa({ k: v ?? 0 })} width={110} />
            </Field>
            <Field label="Cavity fill" unit="mm" title="Porous fill in the cavity, behind the panel; 0 = empty cavity">
              <NumField value={panel.fill_mm} min={0} max={panel.cavity_mm} step={10} digits={0} onChange={(v) => setPa({ fill_mm: v ?? 0 })} width={110} />
            </Field>
            {panel.fill_mm > 0 && (
              <Field label="Fill flow resistivity σ" unit="Pa·s/m²">
                <NumField value={panel.fill_sigma} min={1000} max={1e6} step={1000} digits={0} onChange={(v) => setPa({ fill_sigma: v ?? 10000 })} width={110} />
              </Field>
            )}
          </div>
        )}
        {kind === 'stack' && (
          <div className="spec-stack">
            <div className="muted small">Front (room side) first, rigid wall behind the last layer.</div>
            {rows.map((r, i) => (
              <div key={i} className="spec-row">
                <div className="row gap">
                  <span className="muted small">{i + 1}.</span>
                  <select value={r.model} onChange={(e) => setRow(i, { model: e.target.value as RowModel })} aria-label={`Layer ${i + 1} model`}>
                    {(Object.keys(MODEL_LABELS) as RowModel[]).map((m) => (
                      <option key={m} value={m}>
                        {MODEL_LABELS[m]}
                      </option>
                    ))}
                  </select>
                  <div className="grow" />
                  <button type="button" className="icon-btn" disabled={i === 0} onClick={() => moveRow(i, -1)} aria-label="Move up" title="Move towards the room">
                    ↑
                  </button>
                  <button type="button" className="icon-btn" disabled={i === rows.length - 1} onClick={() => moveRow(i, 1)} aria-label="Move down" title="Move towards the wall">
                    ↓
                  </button>
                  <button type="button" className="icon-btn" disabled={rows.length === 1} onClick={() => setRows((rs) => rs.filter((_x, j) => j !== i))} aria-label="Remove layer">
                    ×
                  </button>
                </div>
                <div className="form-grid">
                  {['air', 'miki', 'delany_bazley', 'jca'].includes(r.model) && (
                    <Field label="Thickness" unit="mm">
                      <NumField value={r.d_mm} min={0.1} max={r.model === 'air' ? 5000 : 2000} step={5} digits={1} onChange={(v) => setRow(i, { d_mm: v ?? 50 })} width={100} />
                    </Field>
                  )}
                  {['miki', 'delany_bazley', 'jca'].includes(r.model) && (
                    <Field label="σ" unit="Pa·s/m²">
                      <NumField value={r.sigma} min={200} max={5e6} step={1000} digits={0} onChange={(v) => setRow(i, { sigma: v ?? 10000 })} width={100} />
                    </Field>
                  )}
                  {r.model === 'jca' && (
                    <>
                      <Field label="φ">
                        <NumField value={r.phi} min={0.05} max={0.999} step={0.01} digits={3} onChange={(v) => setRow(i, { phi: v ?? 0.97 })} width={100} />
                      </Field>
                      <Field label="α∞">
                        <NumField value={r.alpha_inf} min={1} max={4} step={0.05} digits={2} onChange={(v) => setRow(i, { alpha_inf: v ?? 1.05 })} width={100} />
                      </Field>
                      <Field label="Λ" unit="µm">
                        <NumField value={r.lam_v_um} min={5} max={2000} step={10} digits={0} onChange={(v) => setRow(i, { lam_v_um: v ?? 100 })} width={100} />
                      </Field>
                      <Field label="Λ′" unit="µm">
                        <NumField value={r.lam_t_um} min={5} max={4000} step={10} digits={0} onChange={(v) => setRow(i, { lam_t_um: v ?? 200 })} width={100} />
                      </Field>
                    </>
                  )}
                  {r.model === 'panel' && (
                    <>
                      <Field label="Surface mass" unit="kg/m²">
                        <NumField value={r.m} min={0.05} max={500} step={0.5} digits={2} onChange={(v) => setRow(i, { m: v ?? 10 })} width={100} />
                      </Field>
                      <Field label="Damping r" unit="Pa·s/m" title="Resistance of the panel; 0 = lossless">
                        <NumField value={r.r} min={0} max={1e5} step={10} digits={0} onChange={(v) => setRow(i, { r: v ?? 0 })} width={100} />
                      </Field>
                    </>
                  )}
                  {r.model === 'screen' && (
                    <Field label="Flow resistance" unit="Pa·s/m">
                      <NumField value={r.r} min={0} max={1e5} step={50} digits={0} onChange={(v) => setRow(i, { r: v ?? 0 })} width={100} />
                    </Field>
                  )}
                </div>
              </div>
            ))}
            <button type="button" className="btn btn-xs" disabled={rows.length >= 12} onClick={() => setRows((rs) => [...rs, { ...ROW }])}>
              Add a layer
            </button>
          </div>
        )}
        {preview && preview.layers.length > 0 && (
          <div className="muted small" title="The stack the engine computes">
            Engine stack: {preview.layers.map((l) => describeLayer(l as unknown as SpecLayer)).join(' | ')} | rigid
          </div>
        )}
        <p className="muted small">
          Parameters come from datasheets or measurements of the material, never from a room. The model is stored as entered and sent unchanged to the engine: the wave band takes its phase and α,
          the rays its random-incidence α.
        </p>
      </div>
      <div>
        {error ? (
          <ErrorBox message={error} />
        ) : preview ? (
          <>
            <SpecCurve preview={preview} />
            {preview.f0_hz !== null && <div className="small">Resonance f₀ ≈ {fmtNum(preview.f0_hz, 0)} Hz</div>}
            {preview.absorption.some((v) => v > ABS_MAX) && <div className="warn-box small">Above 0.95 in some bands: stored values are clipped to 0.95.</div>}
            <table className="table compact">
              <tbody>
                <tr>
                  {BANDS_HZ.map((f) => (
                    <th key={f} className="num">
                      {bandLabel(f)}
                    </th>
                  ))}
                </tr>
                <tr>
                  {preview.absorption.map((v, i) => (
                    <td key={i} className="num">
                      {fmtNum(v, 2)}
                    </td>
                  ))}
                </tr>
              </tbody>
            </table>
          </>
        ) : (
          <div className="loading-row">
            <Spinner /> Computing…
          </div>
        )}
        {busy && preview && <div className="muted small">Updating…</div>}
      </div>
    </div>
  );
}

/** The continuous random-incidence α (line) and its octave means (markers), log frequency axis. */
function SpecCurve({ preview }: { preview: PhysicalPreview }) {
  const data = useMemo<Data[]>(
    () => [
      {
        type: 'scatter',
        mode: 'lines',
        x: preview.curve.f,
        y: preview.curve.alpha,
        name: 'α (random incidence)',
        line: { color: COLORS.accent, width: 2 },
        hovertemplate: '%{x:.0f} Hz: %{y:.3f}<extra></extra>',
      },
      {
        type: 'scatter',
        mode: 'markers',
        x: [...BANDS_HZ],
        y: preview.absorption,
        name: 'octave values',
        marker: { color: '#d8dde2', size: 8 },
        hovertemplate: '%{x} Hz octave: %{y:.3f}<extra></extra>',
      },
    ],
    [preview],
  );
  const layout = useMemo<Partial<Layout>>(
    () => ({
      height: 210,
      margin: { l: 36, r: 8, t: 6, b: 30 },
      showlegend: false,
      xaxis: { type: 'log', range: [Math.log10(45), Math.log10(11000)], tickvals: [63, 125, 250, 500, 1000, 2000, 4000, 8000], ticktext: ['63', '125', '250', '500', '1k', '2k', '4k', '8k'] },
      yaxis: { range: [0, 1.05], dtick: 0.2 },
      shapes: [{ type: 'line', xref: 'paper', x0: 0, x1: 1, y0: ABS_MAX, y1: ABS_MAX, line: { color: 'rgba(240,168,58,0.5)', width: 1, dash: 'dot' } }],
    }),
    [],
  );
  return <Plot data={data} layout={layout} config={{ displayModeBar: false }} style={{ height: 210 }} />;
}
