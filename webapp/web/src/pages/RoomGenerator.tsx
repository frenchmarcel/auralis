import { useEffect, useMemo, useRef, useState } from 'react';
import { api, errorMessage, type RoomgenBody, type RoomgenLayers, type RoomgenPreview, type RoomgenShapes } from '../api';
import { ErrorBox, Segmented, Spinner } from '../components/ui';
import { layerColor } from '../lib/colors';
import { fmtNum } from '../lib/format';
import { boundsOf } from '../lib/geom';
import { LayerMeshes, SceneCanvas, type FrameRequest } from '../three/Scene';

const LAYER_OPTIONS: { value: RoomgenLayers; label: string; title: string }[] = [
  { value: 'surfaces', label: 'Floor, ceiling, walls', title: 'Three layers: floor, ceiling and all the walls together' },
  { value: 'each_wall', label: 'Each wall', title: 'Floor, ceiling and one layer per wall' },
  { value: 'single', label: 'One layer', title: 'Every surface on one layer, "room"' },
];

/** "x, y" per line (or "x y"; ";" also separates points) -> pairs, or an error message. */
function parsePoints(text: string): [number, number][] | string {
  const pts: [number, number][] = [];
  for (const raw of text.split(/[\n;]/)) {
    const line = raw.trim();
    if (!line) continue;
    const parts = line.split(/[\s,]+/).filter(Boolean);
    const nums = parts.map(Number);
    if (nums.length !== 2 || nums.some((x) => !Number.isFinite(x))) return `“${line}” is not an x, y pair`;
    pts.push([nums[0], nums[1]]);
  }
  return pts.length >= 3 ? pts : 'give at least 3 points';
}

function parseNumbers(text: string): number[] | null {
  const nums = text
    .split(/[\s,;]+/)
    .filter(Boolean)
    .map(Number);
  return nums.length && nums.every((x) => Number.isFinite(x)) ? nums : null;
}

/** Form of the room generator with its 3D preview. Reports a valid request (or null) and a
 *  name for the new geometry. */
export function RoomGeneratorForm({ onChange }: { onChange: (body: RoomgenBody | null, label: string) => void }) {
  const [doc, setDoc] = useState<RoomgenShapes | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [shapeId, setShapeId] = useState('box');
  const [values, setValues] = useState<Record<string, Record<string, string>>>({});
  const [points, setPoints] = useState('');
  const [layers, setLayers] = useState<RoomgenLayers>('surfaces');
  const [preview, setPreview] = useState<RoomgenPreview | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [frame, setFrame] = useState<FrameRequest | null>(null);
  const frameKey = useRef(0);
  const lastBox = useRef('');

  useEffect(() => {
    api
      .roomgenShapes()
      .then((d) => {
        setDoc(d);
        const init: Record<string, Record<string, string>> = {};
        for (const s of d.shapes) init[s.id] = Object.fromEntries(s.params.map((p) => [p.key, String(p.default)]));
        setValues(init);
        const poly = d.shapes.find((s) => s.id === 'polygon');
        if (poly?.points_default) setPoints(poly.points_default.map(([x, y]) => `${x}, ${y}`).join('\n'));
      })
      .catch((e) => setLoadError(errorMessage(e)));
  }, []);

  const shape = doc?.shapes.find((s) => s.id === shapeId) ?? null;

  // the request, or the reason it cannot be made
  const built = useMemo((): { body: RoomgenBody } | { problem: string } | null => {
    if (!shape) return null;
    const params: RoomgenBody['params'] = {};
    for (const p of shape.params) {
      const text = values[shape.id]?.[p.key] ?? '';
      if (p.key === 'tilt_deg') {
        const nums = parseNumbers(text);
        if (!nums || (nums.length !== 1 && nums.length !== 4)) return { problem: `${p.label}: one angle, or four (x0, x1, y0, y1)` };
        params[p.key] = nums.length === 1 ? nums[0] : nums;
      } else {
        const v = Number(text);
        if (text.trim() === '' || !Number.isFinite(v)) return { problem: `${p.label}: a number is needed` };
        params[p.key] = v;
      }
    }
    if (shape.id === 'polygon') {
      const pts = parsePoints(points);
      if (typeof pts === 'string') return { problem: `Plan: ${pts}` };
      params.points = pts;
    }
    return { body: { shape: shape.id, params, layers } };
  }, [shape, values, points, layers]);

  const bodyKey = built && 'body' in built ? JSON.stringify(built.body) : '';

  useEffect(() => {
    if (!built || !('body' in built)) {
      onChange(null, shape?.label ?? '');
      if (built && 'problem' in built) setError(built.problem);
      return;
    }
    const body = built.body;
    let live = true;
    setBusy(true);
    const t = window.setTimeout(() => {
      api
        .roomgenPreview(body)
        .then((p) => {
          if (!live) return;
          setPreview(p);
          setError(null);
          onChange(body, shape?.label ?? 'Generated room');
          const key = JSON.stringify(p.bbox);
          if (key !== lastBox.current) {
            lastBox.current = key;
            const b = boundsOf(p.bbox.min, p.bbox.max);
            setFrame({ center: b.center, radius: b.radius, key: ++frameKey.current });
          }
        })
        .catch((e) => {
          if (!live) return;
          setError(errorMessage(e));
          onChange(null, shape?.label ?? '');
        })
        .finally(() => live && setBusy(false));
    }, 250);
    return () => {
      live = false;
      window.clearTimeout(t);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [bodyKey]);

  const bounds = useMemo(() => (preview ? boundsOf(preview.bbox.min, preview.bbox.max) : boundsOf([0, 0, 0], [7, 5, 3])), [preview]);

  if (loadError) return <ErrorBox message={`Could not load the room shapes: ${loadError}`} />;
  if (!doc || !shape) {
    return (
      <div className="loading-row">
        <Spinner /> Loading room shapes…
      </div>
    );
  }

  return (
    <div style={{ display: 'flex', gap: 16, minHeight: 360 }}>
      <div style={{ width: 330, flex: 'none' }}>
        <div className="form-grid">
          <label>Shape</label>
          <select value={shapeId} onChange={(e) => setShapeId(e.target.value)}>
            {doc.shapes.map((s) => (
              <option key={s.id} value={s.id}>
                {s.label}
              </option>
            ))}
          </select>
          {shape.params.map((p) => (
            <ParamRow
              key={`${shape.id}-${p.key}`}
              label={p.label}
              unit={p.key === 'tilt_deg' ? '°' : 'm'}
              value={values[shape.id]?.[p.key] ?? ''}
              onChange={(v) => setValues((old) => ({ ...old, [shape.id]: { ...old[shape.id], [p.key]: v } }))}
            />
          ))}
          {shape.id === 'polygon' && (
            <>
              <label>Plan (x, y in m)</label>
              <textarea rows={6} value={points} onChange={(e) => setPoints(e.target.value)} spellCheck={false} style={{ fontFamily: 'monospace' }} />
            </>
          )}
          <label>Layers</label>
          <Segmented<RoomgenLayers> value={layers} onChange={setLayers} options={LAYER_OPTIONS} />
        </div>
        <p className="muted small">{shape.doc}</p>
        {shape.id === 'inclined' && <p className="muted small">Tilt: one angle for the four walls, or four angles (x0, x1, y0, y1). Positive leans out.</p>}
        {shape.id === 'polygon' && <p className="muted small">One point per line, in either direction. Wall k runs from point k to point k + 1.</p>}
        {error && <ErrorBox message={error} />}
        {preview && !error && (
          <dl className="kv">
            <dt>Volume</dt>
            <dd>{preview.volume_m3 !== null ? `${fmtNum(preview.volume_m3, 1)} m³` : '– (not closed)'}</dd>
            <dt>Surface</dt>
            <dd>{fmtNum(preview.surface_m2, 1)} m²</dd>
            <dt>Triangles</dt>
            <dd>{preview.n_triangles}</dd>
            <dt>Layers</dt>
            <dd>
              {preview.layer_areas.map((l, i) => (
                <div key={l.name} className="small">
                  <span className="swatch" style={{ background: layerColor(i) }} /> {l.name} · {fmtNum(l.area_m2, 1)} m²
                </div>
              ))}
            </dd>
          </dl>
        )}
        {preview?.notes.slice(1).map((n) => (
          <div key={n} className="warn-box small">
            {n}
          </div>
        ))}
      </div>
      <div style={{ flex: 1, position: 'relative', minWidth: 0, minHeight: 360 }}>
        <SceneCanvas bounds={bounds} frame={frame}>
          {preview && <LayerMeshes mesh={preview} shading="ghosted" pickable={false} styleOf={(_name, i) => ({ color: layerColor(i) })} />}
        </SceneCanvas>
        {busy && (
          <div style={{ position: 'absolute', top: 8, right: 8 }}>
            <Spinner />
          </div>
        )}
      </div>
    </div>
  );
}

function ParamRow({ label, unit, value, onChange }: { label: string; unit: string; value: string; onChange: (v: string) => void }) {
  return (
    <>
      <label>{label}</label>
      <div className="row gap">
        <input value={value} onChange={(e) => onChange(e.target.value)} inputMode="decimal" style={{ width: 110 }} />
        <span className="muted small">{unit}</span>
      </div>
    </>
  );
}
