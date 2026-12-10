import { useRef, useState } from 'react';
import type React from 'react';
import { ABS_MAX, COLORS } from '../../lib/colors';
import { bandLabel, fmtNum } from '../../lib/format';

const W = 560;
const PAD = { l: 34, r: 10, t: 8, b: 24 };
const OCTAVES = [31.5, 63, 125, 250, 500, 1000, 2000, 4000, 8000, 16000];

/**
 * α against frequency (log axis) with one draggable point per band: drag a point, or focus it
 * and use the arrow keys (Shift: by 0.05). Values snap to 0.005. A `ghost` curve (e.g. the
 * octave means of a third-octave table) is drawn behind, not editable.
 */
export function AlphaCurveEditor({
  freqs,
  values,
  onChange,
  height = 200,
  disabled,
  ghost,
  ghostLabel,
}: {
  freqs: number[];
  values: (number | null)[];
  onChange: (index: number, value: number) => void;
  height?: number;
  disabled?: boolean;
  ghost?: { freqs: number[]; values: (number | null)[] } | null;
  ghostLabel?: string;
}) {
  const svg = useRef<SVGSVGElement>(null);
  const [drag, setDrag] = useState<number | null>(null);
  const H = height;
  const all = [...freqs, ...(ghost?.freqs ?? [])];
  const x0 = Math.log2(Math.min(...all)) - 0.35;
  const x1 = Math.log2(Math.max(...all)) + 0.35;
  const xOf = (f: number) => PAD.l + ((Math.log2(f) - x0) / (x1 - x0)) * (W - PAD.l - PAD.r);
  const yOf = (v: number) => PAD.t + (1 - Math.min(1, Math.max(0, v))) * (H - PAD.t - PAD.b);
  const valueAt = (clientY: number) => {
    const r = svg.current!.getBoundingClientRect();
    const y = ((clientY - r.top) * H) / r.height;
    const v = 1 - (y - PAD.t) / (H - PAD.t - PAD.b);
    return Math.round(Math.min(1, Math.max(0, v)) * 200) / 200;
  };
  const line = (fs: number[], vs: (number | null)[]) =>
    fs
      .map((f, i) => (vs[i] === null || vs[i] === undefined ? null : `${xOf(f).toFixed(1)},${yOf(vs[i] as number).toFixed(1)}`))
      .filter(Boolean)
      .join(' ');
  const ticks = OCTAVES.filter((f) => Math.log2(f) >= x0 && Math.log2(f) <= x1);
  const onKey = (i: number) => (e: React.KeyboardEvent) => {
    const step = e.shiftKey ? 0.05 : 0.01;
    const v = values[i] ?? 0;
    if (e.key === 'ArrowUp') onChange(i, Math.round(Math.min(1, v + step) * 1000) / 1000);
    else if (e.key === 'ArrowDown') onChange(i, Math.round(Math.max(0, v - step) * 1000) / 1000);
    else return;
    e.preventDefault();
  };
  return (
    <svg
      ref={svg}
      className="alpha-editor"
      viewBox={`0 0 ${W} ${H}`}
      width="100%"
      style={{ touchAction: 'none', userSelect: 'none', maxHeight: H }}
      onPointerMove={(e) => drag !== null && onChange(drag, valueAt(e.clientY))}
      onPointerUp={() => setDrag(null)}
      onPointerCancel={() => setDrag(null)}
      role="group"
      aria-label="Absorption curve: drag the points to edit"
    >
      {[0, 0.2, 0.4, 0.6, 0.8, 1].map((v) => (
        <g key={v}>
          <line x1={PAD.l} x2={W - PAD.r} y1={yOf(v)} y2={yOf(v)} stroke="rgba(255,255,255,0.08)" />
          <text x={PAD.l - 6} y={yOf(v) + 4} textAnchor="end" fontSize={10} fill="#8b949c">
            {v.toFixed(1)}
          </text>
        </g>
      ))}
      <line x1={PAD.l} x2={W - PAD.r} y1={yOf(ABS_MAX)} y2={yOf(ABS_MAX)} stroke="rgba(240,168,58,0.5)" strokeDasharray="3 3">
        <title>0.95: stored values are clipped here (random-incidence maximum)</title>
      </line>
      {ticks.map((f) => (
        <text key={f} x={xOf(f)} y={H - 6} textAnchor="middle" fontSize={10} fill="#8b949c">
          {bandLabel(f)}
        </text>
      ))}
      {ghost && <polyline points={line(ghost.freqs, ghost.values)} fill="none" stroke="#d8dde2" strokeWidth={1.5} strokeDasharray="4 3" opacity={0.8} />}
      {ghost &&
        ghost.freqs.map((f, i) =>
          ghost.values[i] === null ? null : <circle key={`g${f}`} cx={xOf(f)} cy={yOf(ghost.values[i] as number)} r={3} fill="#d8dde2" opacity={0.8} />,
        )}
      <polyline points={line(freqs, values)} fill="none" stroke={COLORS.accent} strokeWidth={2} />
      {freqs.map((f, i) => {
        const v = values[i];
        if (v === null || v === undefined) return null;
        return (
          <circle
            key={f}
            cx={xOf(f)}
            cy={yOf(v)}
            r={drag === i ? 7 : 5.5}
            fill={v > ABS_MAX ? COLORS.warning : COLORS.accent}
            stroke="#0f1215"
            strokeWidth={1.5}
            tabIndex={disabled ? -1 : 0}
            style={{ cursor: disabled ? 'default' : 'ns-resize' }}
            onPointerDown={(e) => {
              if (disabled) return;
              e.preventDefault();
              svg.current?.setPointerCapture(e.pointerId);
              setDrag(i);
            }}
            onKeyDown={disabled ? undefined : onKey(i)}
            aria-label={`α at ${f} Hz: ${fmtNum(v, 3)}`}
          >
            <title>{`${f} Hz: ${fmtNum(v, 3)}`}</title>
          </circle>
        );
      })}
      {ghost && ghostLabel && (
        <text x={W - PAD.r} y={PAD.t + 10} textAnchor="end" fontSize={10} fill="#d8dde2">
          {ghostLabel}
        </text>
      )}
    </svg>
  );
}
