import { useEffect, useMemo, useState } from 'react';
import { api, BANDS_HZ, errorMessage, type GroundBody, type GroundBosses, type GroundPreset } from '../../api';
import { ErrorBox, NumField, Spinner } from '../../components/ui';
import { bandLabel, fmtNum } from '../../lib/format';
import { AlphaChart } from './MaterialLibrary';

export const DEFAULT_GROUND: GroundBody = { ground_class: 'C', alpha_e: null, roughness: 'N' };

/** Nord2000 impedance classes: effective flow resistivity (kPa·s/m²) and ground. */
const CLASSES: [string, number, string][] = [
  ['A', 12.5, 'Very soft (snow, moss)'],
  ['B', 31.5, 'Soft forest floor'],
  ['C', 80, 'Loose ground (turf, grass, loose soil)'],
  ['D', 200, 'Normal ground (forest floor, pasture)'],
  ['E', 500, 'Compacted field, gravel, park'],
  ['F', 2000, 'Compacted dense ground (gravel road)'],
  ['G', 20000, 'Hard surface (asphalt, concrete, water)'],
];

/** Nord2000 roughness classes: standard deviation of the height variations (m). */
const ROUGHNESS: [string, string][] = [
  ['N', 'Nil (flat, under ±0.25 m)'],
  ['S', 'Small (0.25 m, ±0.5 m)'],
  ['M', 'Medium (0.5 m, ±1 m)'],
  ['L', 'Large (1 m, ±2 m)'],
];

/** Starting values when bosses are switched on: the semi-cylinder example of Predicting Outdoor Sound, Fig. 3.9. */
const DEFAULT_BOSSES: GroundBosses = { shape: 'semicylinder', radius: 0.01, spacing: 0.04, arrangement: 'random', porosity: 0.4 };

/**
 * Outdoor ground: a published preset, a Nord2000 class or a flow resistivity, an optional porosity
 * rate (two-parameter model), a roughness class and optional small bosses, with the
 * random-incidence α it gives. The preview is reported upward so the dialog can enable "Create".
 */
export function GroundBuilder({ value, onChange, onPreview }: { value: GroundBody; onChange: (v: GroundBody) => void; onPreview: (alpha: number[] | null) => void }) {
  const [preview, setPreview] = useState<number[] | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [presets, setPresets] = useState<GroundPreset[]>([]);
  const [presetError, setPresetError] = useState<string | null>(null);
  const set = (patch: Partial<GroundBody>) => onChange({ ...value, ...patch });
  /** A manual edit of the ground parameters leaves the preset. */
  const edit = (patch: Partial<GroundBody>) => onChange({ ...value, preset: undefined, ...patch });
  const setBosses = (patch: Partial<GroundBosses>) => set({ bosses: { ...(value.bosses ?? DEFAULT_BOSSES), ...patch } });
  const custom = !value.ground_class;
  const preset = presets.find((p) => p.key === value.preset) ?? null;
  const groups = useMemo(() => Array.from(new Set(presets.map((p) => p.group))), [presets]);

  useEffect(() => {
    api.groundPresets().then(
      (r) => setPresets(r.presets),
      (e) => setPresetError(`Published presets unavailable: ${errorMessage(e)}`),
    );
  }, []);

  const pickPreset = (key: string) => {
    const p = presets.find((q) => q.key === key);
    if (!p) set({ preset: undefined });
    else set({ preset: p.key, ground_class: undefined, sigma: p.sigma, alpha_e: p.alpha_e });
  };

  useEffect(() => {
    let cancelled = false;
    setBusy(true);
    const t = window.setTimeout(async () => {
      try {
        const r = await api.groundPreview(value);
        if (!cancelled) {
          setPreview(r.absorption);
          setError(null);
          onPreview(r.absorption);
        }
      } catch (e) {
        if (!cancelled) {
          setError(errorMessage(e));
          setPreview(null);
          onPreview(null);
        }
      } finally {
        if (!cancelled) setBusy(false);
      }
    }, 250);
    return () => {
      cancelled = true;
      window.clearTimeout(t);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [value]);

  return (
    <div className="new-mat-grid">
      <div>
        <div className="section-title">Ground (semi-infinite, locally reacting)</div>
        <div className="form-grid">
          <label title="Parameters fitted to measurements and published, with their source">Published preset</label>
          <select value={value.preset ?? ''} onChange={(e) => pickPreset(e.target.value)}>
            <option value="">None</option>
            {groups.map((g) => (
              <optgroup key={g} label={g}>
                {presets
                  .filter((p) => p.group === g)
                  .map((p) => (
                    <option key={p.key} value={p.key}>
                      {p.label}
                    </option>
                  ))}
              </optgroup>
            ))}
          </select>
          <label>Ground class</label>
          <select value={value.ground_class ?? ''} onChange={(e) => edit(e.target.value ? { ground_class: e.target.value, sigma: undefined } : { ground_class: undefined, sigma: value.sigma ?? 200000 })}>
            {CLASSES.map(([k, s, d]) => (
              <option key={k} value={k}>
                {k}: {d}, {fmtNum(s, s < 100 ? 1 : 0)} kPa·s/m²
              </option>
            ))}
            <option value="">Custom flow resistivity</option>
          </select>
          {custom && (
            <>
              <label>Flow resistivity</label>
              <div className="row gap">
                <NumField value={(value.sigma ?? 200000) / 1000} min={1} max={200000} step={10} digits={2} onChange={(v) => edit({ sigma: (v ?? 200) * 1000 })} width={110} ariaLabel="Effective flow resistivity (kPa·s/m²)" />
                <span className="muted small">kPa·s/m²</span>
              </div>
            </>
          )}
          <label title="Two-parameter model: the effective rate at which the porosity falls with depth (negative if it grows). Empty: Delany-Bazley (one parameter, the Nord2000 classes).">Porosity rate (optional)</label>
          <div className="row gap">
            <NumField value={value.alpha_e ?? null} allowNull min={-1000} max={1000} step={1} digits={1} onChange={(v) => edit({ alpha_e: v })} width={110} ariaLabel="Rate of porosity change with depth (1/m)" />
            <span className="muted small">1/m</span>
          </div>
          <label>Roughness</label>
          <select value={value.roughness ?? 'N'} onChange={(e) => set({ roughness: e.target.value })}>
            {ROUGHNESS.map(([k, d]) => (
              <option key={k} value={k}>
                {k}: {d}
              </option>
            ))}
          </select>
          <label title="Small hemispheres or semi-cylinders on the surface, smaller than the wavelength: they change the ground's admittance (Twersky, Tolstoy)">Small bosses</label>
          <select value={value.bosses?.shape ?? ''} onChange={(e) => (e.target.value ? setBosses({ shape: e.target.value as GroundBosses['shape'] }) : set({ bosses: null }))}>
            <option value="">None</option>
            <option value="hemisphere">Hemispheres</option>
            <option value="semicylinder">Semi-cylinders, across the path</option>
          </select>
          {value.bosses && (
            <>
              <label>Boss radius</label>
              <div className="row gap">
                <NumField value={value.bosses.radius * 100} min={0.1} max={50} step={0.5} digits={2} onChange={(v) => setBosses({ radius: (v ?? 1) / 100 })} width={110} ariaLabel="Boss radius (cm)" />
                <span className="muted small">cm</span>
              </div>
              <label>Mean spacing</label>
              <div className="row gap">
                <NumField value={value.bosses.spacing * 100} min={0.2} max={200} step={0.5} digits={2} onChange={(v) => setBosses({ spacing: (v ?? 4) / 100 })} width={110} ariaLabel="Mean centre-to-centre spacing (cm)" />
                <span className="muted small">cm, centre to centre</span>
              </div>
              <label>Arrangement</label>
              <select value={value.bosses.arrangement} onChange={(e) => setBosses({ arrangement: e.target.value as GroundBosses['arrangement'] })}>
                <option value="random">Random</option>
                <option value="periodic">Periodic</option>
              </select>
              <label title="Air-filled porosity of the ground the bosses are made of. 0 for a hard ground.">Ground porosity</label>
              <NumField value={value.bosses.porosity} min={0} max={0.95} step={0.05} digits={2} onChange={(v) => setBosses({ porosity: v ?? 0 })} width={110} ariaLabel="Air-filled porosity of the ground" />
            </>
          )}
        </div>
        {presetError && <p className="muted small">{presetError}</p>}
        {preset && (
          <p className="muted small">
            {preset.label}: {fmtNum(preset.sigma / 1000, 2)} kPa·s/m²{preset.alpha_e != null ? `, ${fmtNum(preset.alpha_e, 1)} 1/m` : ''}
            {preset.fit_error_db != null ? `, fitting error ${fmtNum(preset.fit_error_db, 1)} dB` : ''}. Source: {preset.source}.
          </p>
        )}
        {value.bosses && (
          <p className="muted small">
            The boss model holds while k × spacing stays under 1, here below {fmtNum(343 / (2 * Math.PI * value.bosses.spacing), 0)} Hz. Above, its effect fades out over one octave.
          </p>
        )}
        <p className="muted small">
          {value.alpha_e == null ? 'Delany-Bazley with the effective flow resistivity' : 'Two-parameter variable porosity model'}. In an open scene the image sources use this model with the spherical-wave coefficient of a point source. A rough ground sends part of each reflection to the diffuse field (Nord2000). α is the random-incidence result, for the rays.
        </p>
      </div>
      <div>
        {error ? (
          <ErrorBox message={error} />
        ) : preview ? (
          <>
            <AlphaChart values={preview} height={190} />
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
                  {preview.map((v, i) => (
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
