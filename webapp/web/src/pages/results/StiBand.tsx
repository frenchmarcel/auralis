// IEC 60268-16 qualification band of an STI: a coloured chip and the scale of the 12 bands.
import { fmtNum } from '../../lib/format';
import { STI_QUAL_BANDS, stiBand, stiBandRange } from '../../lib/stiBands';

/** The band letter of an STI on its colour; "–" when there is no STI. */
export function StiBandChip({ sti }: { sti: number | null | undefined }) {
  const b = stiBand(sti);
  if (!b) return <span className="muted">–</span>;
  return (
    <span className="sti-band-chip" style={{ background: b.color }} title={`STI ${fmtNum(sti, 3)}: band ${b.label} (${stiBandRange(b)}), IEC 60268-16. Typical uses: ${b.uses}.`}>
      {b.label}
    </span>
  );
}

/** The 12 bands, worst to best, the ones reached by `values` outlined. */
export function StiBandScale({ values }: { values: (number | null | undefined)[] }) {
  const hit = new Set(values.map((v) => stiBand(v)?.label).filter(Boolean));
  return (
    <div className="sti-band-scale" role="img" aria-label="STI qualification bands of IEC 60268-16, U to A+">
      {[...STI_QUAL_BANDS].reverse().map((b) => (
        <span key={b.label} className={`sti-band-cell ${hit.has(b.label) ? 'hit' : ''}`} style={{ background: b.color }} title={`Band ${b.label}: STI ${stiBandRange(b)}. Typical uses: ${b.uses}.`}>
          {b.label}
        </span>
      ))}
    </div>
  );
}
