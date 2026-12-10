// A parametric study: its variants in the queue, and a chosen parameter against the varied value.
import { useCallback, useEffect, useMemo, useState } from 'react';
import type { Data } from 'plotly.js';
import { BANDS_HZ, errorMessage, type BandValues, type PairMetrics } from '../api';
import { useApp } from '../AppContext';
import { Plot } from '../components/Plot';
import { TopBar } from '../components/TopBar';
import { EmptyState, ErrorBox, Menu, Spinner, StatusBadge } from '../components/ui';
import { seriesColor } from '../lib/colors';
import { bandLabel, fmtNum, plural } from '../lib/format';
import { PARAMS, type ParamKey } from '../lib/metrics';
import { href, navigate } from '../lib/router';
import { loadDoc, replaceSlices } from '../lib/savedViews';
import { studyApi, type Study, type StudyTable } from '../lib/studyApi';
import { newCardKey, type CompCard } from './results/cards';

const ACTIVE = new Set(['queued', 'running']);
// MTI is a per-band part of the STI: the study table carries the parameters of the results only
const CHART_PARAMS = PARAMS.filter((p) => p.key !== 'MTI');

function valueOf(m: PairMetrics | undefined, key: ParamKey, band: number): number | null {
  const v = (m as Record<string, unknown> | undefined)?.[key];
  if (Array.isArray(v)) return typeof v[band] === 'number' ? (v[band] as number) : null;
  return typeof v === 'number' ? v : null;
}

export function StudyPage({ studyId }: { studyId: string }) {
  const app = useApp();
  const [study, setStudy] = useState<Study | null>(null);
  const [table, setTable] = useState<StudyTable | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [param, setParam] = useState<ParamKey>('T30');
  const [sourceId, setSourceId] = useState<string>('');
  const [receiverId, setReceiverId] = useState<string>('mean');
  const [band, setBand] = useState(3);
  const [swap, setSwap] = useState(false);
  const [hidden, setHidden] = useState<Set<number>>(new Set());

  const load = useCallback(async () => {
    try {
      const [s, t] = await Promise.all([studyApi.get(studyId), studyApi.table(studyId)]);
      setStudy(s);
      setTable(t);
      setError(null);
      return s;
    } catch (e) {
      setError(errorMessage(e));
      return null;
    }
  }, [studyId]);

  useEffect(() => {
    void load();
  }, [load]);

  const running = !!study?.variants.some((v) => ACTIVE.has(v.status));
  useEffect(() => {
    if (!running) return;
    const t = window.setInterval(() => void load(), 3000);
    return () => window.clearInterval(t);
  }, [running, load]);

  const sources = useMemo(() => {
    const m = new Map<string, string>();
    for (const v of table?.variants ?? []) for (const s of v.sources) if (!m.has(s.source_id)) m.set(s.source_id, s.name);
    return [...m.entries()];
  }, [table]);
  const src = sourceId && sources.some(([id]) => id === sourceId) ? sourceId : (sources[0]?.[0] ?? '');
  const receivers = useMemo(() => {
    const m = new Map<string, string>();
    for (const v of table?.variants ?? []) for (const s of v.sources) if (s.source_id === src) for (const r of s.receivers) if (!m.has(r.receiver_id)) m.set(r.receiver_id, r.name);
    return [...m.entries()];
  }, [table, src]);

  const info = CHART_PARAMS.find((p) => p.key === param) ?? CHART_PARAMS[1];
  const params = study?.parameters ?? [];
  const xi = params.length === 2 && swap ? 1 : 0;
  const li = params.length === 2 ? 1 - xi : -1;

  /** The metrics of a variant for the chosen source and receiver (or the mean). */
  const metricsOf = useCallback(
    (k: number): PairMetrics | undefined => {
      const s = table?.variants[k]?.sources.find((x) => x.source_id === src);
      if (!s) return undefined;
      return receiverId === 'mean' ? s.mean : s.receivers.find((r) => r.receiver_id === receiverId)?.metrics;
    },
    [table, src, receiverId],
  );

  const traces = useMemo<Data[]>(() => {
    if (!study || !table) return [];
    const px = params[xi];
    const x = (k: number) => px.axis_values[table.variants[k].index[xi]];
    const out: Data[] = [];
    if (li < 0) {
      const bands = info.scalar ? [0] : BANDS_HZ.map((_, i) => i);
      for (const b of bands) {
        if (!info.scalar && hidden.has(b)) continue;
        const ks = table.variants.map((_, k) => k);
        out.push({
          type: 'scatter',
          mode: 'lines+markers',
          name: info.scalar ? info.label : `${bandLabel(BANDS_HZ[b])} Hz`,
          x: ks.map(x),
          y: ks.map((k) => valueOf(metricsOf(k), param, b)),
          line: { color: seriesColor(b), width: 2 },
          connectgaps: false,
        });
      }
    } else {
      const pl = params[li];
      pl.values.forEach((_, j) => {
        const ks = table.variants.map((v, k) => (v.index[li] === j ? k : -1)).filter((k) => k >= 0);
        out.push({
          type: 'scatter',
          mode: 'lines+markers',
          name: pl.value_labels[j],
          x: ks.map(x),
          y: ks.map((k) => valueOf(metricsOf(k), param, info.scalar ? 0 : band)),
          line: { color: seriesColor(j), width: 2 },
        });
      });
    }
    return out;
  }, [study, table, params, xi, li, info, param, band, hidden, metricsOf]);

  const runMissing = async (only: boolean) => {
    setBusy(true);
    try {
      const r = await studyApi.run(studyId, only);
      setStudy(r.study);
      app.toast('info', r.jobs.length ? `${plural(r.jobs.length, 'variant')} queued` : 'Every variant has up-to-date results');
    } catch (e) {
      app.toast('error', errorMessage(e));
    } finally {
      setBusy(false);
    }
  };

  const compare = async () => {
    if (!study || !table) return;
    const done = table.variants.filter((v) => v.has_results);
    if (!done.length) return;
    const host = done[0].simulation_id;
    const cards: CompCard[] = done.slice(0, 12).map((v, i) => {
      const s = v.sources.find((x) => x.source_id === src) ?? v.sources[0];
      const rcvs = receiverId === 'mean' ? (s?.receivers.map((r) => r.receiver_id) ?? []) : [receiverId];
      return { key: newCardKey(), simId: v.simulation_id, sourceId: s?.source_id ?? null, receiverIds: rcvs, color: i, label: Object.values(v.labels).join(', ') };
    });
    await loadDoc(host, 'results');
    replaceSlices(host, 'results', { main: { cards, activeKey: cards[0].key, param, view: 'report' } });
    if (done.length > 12) app.toast('info', 'The first 12 variants with results are compared.');
    navigate(href.results(host));
  };

  const remove = async (simulations: boolean) => {
    if (!study) return;
    const ok = await app.confirm({
      title: simulations ? 'Delete the study and its simulations' : 'Delete the study',
      message: simulations
        ? `The study and its ${plural(study.variants.length, 'variant simulation')} (with their results) are deleted.`
        : 'The study page is deleted; its variant simulations stay in the project.',
      confirmLabel: 'Delete',
      danger: true,
    });
    if (!ok) return;
    try {
      await studyApi.remove(studyId, simulations);
      void app.refreshTree();
      navigate(href.editor(study.base_simulation_id));
    } catch (e) {
      app.toast('error', errorMessage(e));
    }
  };

  if (error && !study)
    return (
      <div className="app-shell">
        <TopBar />
        <div className="pad">
          <ErrorBox message={error} onRetry={() => void load()} />
        </div>
      </div>
    );
  if (!study || !table)
    return (
      <div className="app-shell">
        <TopBar />
        <div className="loading-row pad">
          <Spinner /> Loading the study…
        </div>
      </div>
    );

  const nDone = study.variants.filter((v) => v.has_results && !v.stale).length;
  const px = params[xi];
  const material = px.kind === 'material';
  const unit = info.unit ? ` (${info.unit})` : '';

  return (
    <div className="app-shell">
      <TopBar simId={study.base_simulation_id} />
      <div className="pad" style={{ overflowY: 'auto', flex: 1 }}>
        <div className="row gap" style={{ alignItems: 'baseline', flexWrap: 'wrap' }}>
          <h1 style={{ margin: 0 }}>{study.name}</h1>
          <span className="muted small">
            {params.map((p) => `${p.label}: ${p.value_labels.join(', ')}`).join(' × ')}
          </span>
        </div>
        <div className="row gap" style={{ margin: '10px 0', flexWrap: 'wrap' }}>
          <a className="btn btn-sm" href={href.editor(study.base_simulation_id)}>
            Base simulation
          </a>
          <button className="btn btn-sm" disabled={busy} onClick={() => void runMissing(true)} title="Queue the variants that have no up-to-date results">
            Run missing
          </button>
          <button className="btn btn-sm" disabled={busy || !nDone} onClick={() => void compare()} title="Open Results with one comparison card per variant (curves, report, and the variants in the grid-map comparison)">
            Compare in Results
          </button>
          <Menu
            items={[
              { label: 'Run every variant again', onClick: () => void runMissing(false) },
              { label: 'Delete the study (keep its simulations)', onClick: () => void remove(false), danger: true },
              { label: 'Delete the study and its simulations', onClick: () => void remove(true), danger: true, disabled: running },
            ]}
          />
          <span className="small muted">
            {nDone} of {plural(study.variants.length, 'variant')} with results
            {running && (
              <>
                {' '}
                · <Spinner size={10} /> running
              </>
            )}
          </span>
        </div>

        {nDone === 0 ? (
          <EmptyState title="No results yet">The chart appears when the first variant has run. Variants run one at a time in the queue.</EmptyState>
        ) : (
          <>
            <div className="row gap" style={{ flexWrap: 'wrap', alignItems: 'center' }}>
              <label className="inline-field">
                Parameter{' '}
                <select value={param} onChange={(e) => setParam(e.target.value as ParamKey)} title={info.title}>
                  {CHART_PARAMS.map((p) => (
                    <option key={p.key} value={p.key}>
                      {p.label}
                    </option>
                  ))}
                </select>
              </label>
              {sources.length > 1 && (
                <label className="inline-field">
                  Source{' '}
                  <select value={src} onChange={(e) => setSourceId(e.target.value)}>
                    {sources.map(([id, n]) => (
                      <option key={id} value={id}>
                        {n}
                      </option>
                    ))}
                  </select>
                </label>
              )}
              <label className="inline-field" title="The mean over receivers: arithmetic for times, ratios and STI, energetic for levels">
                Receiver{' '}
                <select value={receiverId} onChange={(e) => setReceiverId(e.target.value)}>
                  <option value="mean">Mean of all</option>
                  {receivers.map(([id, n]) => (
                    <option key={id} value={id}>
                      {n}
                    </option>
                  ))}
                </select>
              </label>
              {li >= 0 && !info.scalar && (
                <label className="inline-field">
                  Band{' '}
                  <select value={band} onChange={(e) => setBand(Number(e.target.value))}>
                    {BANDS_HZ.map((f, i) => (
                      <option key={f} value={i}>
                        {bandLabel(f)} Hz
                      </option>
                    ))}
                  </select>
                </label>
              )}
              {li >= 0 && (
                <button className="btn btn-xs" onClick={() => setSwap((s) => !s)} title="Swap the parameter on the x axis and the one of the lines">
                  Swap axes
                </button>
              )}
              {li < 0 && !info.scalar && (
                <span className="small">
                  {BANDS_HZ.map((f, i) => (
                    <label key={f} className="check" style={{ marginRight: 6 }}>
                      <input
                        type="checkbox"
                        checked={!hidden.has(i)}
                        onChange={() =>
                          setHidden((h) => {
                            const n = new Set(h);
                            if (n.has(i)) n.delete(i);
                            else n.add(i);
                            return n;
                          })
                        }
                      />{' '}
                      {bandLabel(f)}
                    </label>
                  ))}
                </span>
              )}
            </div>
            <Plot
              data={traces}
              tools
              filename={`${study.name}_${info.label}`}
              xLabel={px.axis_label}
              yLabel={`${info.label}${unit}`}
              layout={{
                height: 380,
                margin: { l: 60, r: 20, t: 20, b: 60 },
                xaxis: {
                  title: { text: px.axis_label },
                  ...(material ? { tickvals: px.axis_values, ticktext: px.value_labels } : {}),
                },
                yaxis: { title: { text: `${info.axis}${unit}` } },
                legend: { title: { text: li >= 0 ? params[li].label : 'Octave' } },
                showlegend: true,
              }}
            />
            <ValuesTable table={table} study={study} metricsOf={metricsOf} param={param} digits={info.digits} scalar={!!info.scalar} />
          </>
        )}

        <h3>Variants</h3>
        <table className="table compact">
          <thead>
            <tr>
              <th>#</th>
              {params.map((p) => (
                <th key={p.label}>{p.label}</th>
              ))}
              <th>Status</th>
              <th />
            </tr>
          </thead>
          <tbody>
            {study.variants.map((v, k) => (
              <tr key={v.simulation_id}>
                <td className="num">{k + 1}</td>
                {params.map((p, i) => (
                  <td key={p.label}>{p.value_labels[v.index[i]]}</td>
                ))}
                <td>{v.status === 'deleted' ? <span className="muted">deleted</span> : <StatusBadge status={v.status} stale={v.stale} />}</td>
                <td>
                  {v.status !== 'deleted' && (
                    <>
                      <a href={href.editor(v.simulation_id)}>Edit</a>
                      {v.has_results && (
                        <>
                          {' · '}
                          <a href={href.results(v.simulation_id)}>Results</a>
                        </>
                      )}
                    </>
                  )}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

function ValuesTable({
  table,
  study,
  metricsOf,
  param,
  digits,
  scalar,
}: {
  table: StudyTable;
  study: Study;
  metricsOf: (k: number) => PairMetrics | undefined;
  param: ParamKey;
  digits: number;
  scalar: boolean;
}) {
  return (
    <table className="table compact" style={{ marginTop: 8 }}>
      <thead>
        <tr>
          {study.parameters.map((p) => (
            <th key={p.label}>{p.label}</th>
          ))}
          {scalar ? <th className="num">{param}</th> : BANDS_HZ.map((f) => <th key={f} className="num">{bandLabel(f)}</th>)}
        </tr>
      </thead>
      <tbody>
        {table.variants.map((v, k) => {
          const m = metricsOf(k);
          const vals: (number | null)[] = scalar ? [valueOf(m, param, 0)] : ((m?.[param as keyof PairMetrics] as BandValues | undefined) ?? BANDS_HZ.map(() => null)).map((x) => (typeof x === 'number' ? x : null));
          return (
            <tr key={v.simulation_id}>
              {study.parameters.map((p, i) => (
                <td key={p.label}>{p.value_labels[v.index[i]]}</td>
              ))}
              {vals.map((x, i) => (
                <td key={i} className="num">
                  {m ? fmtNum(x, digits) : '…'}
                </td>
              ))}
            </tr>
          );
        })}
      </tbody>
    </table>
  );
}
