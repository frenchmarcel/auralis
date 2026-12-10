// Read-only view of a source's per-octave EQ where its results are shown (Results, Auralizer).
import { EqCurve, eqActive, eqSummary } from '../pages/editor/SourceEq';

/** The EQ curve of one source and its gains in the tooltip; "flat" without EQ. */
export function SourceEqReadout({ eq, width = 54 }: { eq: readonly number[] | null | undefined; width?: number }) {
  if (!eqActive(eq))
    return (
      <span className="source-eq-readout muted small" title="No EQ on this source: its results are unfiltered">
        EQ flat
      </span>
    );
  return (
    <span className="source-eq-readout small" title={`EQ applied to this source's results: ${eqSummary(eq)}. Edit it in the editor (Points tab); a change makes the results stale.`}>
      EQ <EqCurve gains={eq} width={width} height={16} compact />
    </span>
  );
}

/**
 * The EQ each source had for a run (`runEq`, from the results) or, for runs that did not
 * record it, the simulation's current one, with a note when the two differ.
 */
export function SourceEqList({
  sources,
  runEq,
  currentEq,
}: {
  sources: { id: string; name: string }[];
  runEq: Record<string, number[] | null> | undefined;
  currentEq: (id: string) => readonly number[] | null | undefined;
}) {
  if (!sources.length) return null;
  const same = (a: readonly number[] | null | undefined, b: readonly number[] | null | undefined) =>
    eqActive(a) === eqActive(b) && (!eqActive(a) || a!.every((g, i) => Math.abs(g - (b![i] ?? 0)) < 1e-9));
  return (
    <div className="source-eq-list">
      {sources.map((s) => {
        const eq = runEq ? runEq[s.id] : currentEq(s.id);
        const changed = !!runEq && !same(runEq[s.id], currentEq(s.id));
        return (
          <div key={s.id} className="row gap">
            <span className="ellipsis grow" title={s.name}>
              {s.name}
            </span>
            <SourceEqReadout eq={eq} />
            {changed && (
              <span className="small text-warn" title={`The simulation's EQ of this source is now: ${eqActive(currentEq(s.id)) ? eqSummary(currentEq(s.id)) : 'flat'}. Re-run to apply it.`}>
                changed since
              </span>
            )}
          </div>
        );
      })}
      {!runEq && <div className="small muted">EQ of the simulation now (this run did not record its own).</div>}
    </div>
  );
}
