/** STI qualification bands of IEC 60268-16 (editions 4 and 5), as the engine assigns them. */

export interface StiBand {
  label: string;
  /** Lowest STI of the band (inclusive); null for U. */
  min: number | null;
  /** Nominal STI (the band's centre); null for A+ and U. */
  nominal: number | null;
  color: string;
  /** Typical uses the standard's examples give for the band. */
  uses: string;
}

/** From best to worst: A+ from 0.76, then 0.04 wide down to J (0.36-0.40), U below 0.36. */
export const STI_QUAL_BANDS: StiBand[] = [
  { label: 'A+', min: 0.76, nominal: null, color: '#2bb3a3', uses: 'recording studios' },
  { label: 'A', min: 0.72, nominal: 0.74, color: '#3fb98a', uses: 'theatres, speech auditoria, parliaments, courts' },
  { label: 'B', min: 0.68, nominal: 0.7, color: '#55bd72', uses: 'theatres, speech auditoria, parliaments, courts' },
  { label: 'C', min: 0.64, nominal: 0.66, color: '#6cbf5a', uses: 'teleconference, theatres' },
  { label: 'D', min: 0.6, nominal: 0.62, color: '#8fc24f', uses: 'classrooms, concert halls' },
  { label: 'E', min: 0.56, nominal: 0.58, color: '#b3c245', uses: 'concert halls, modern churches' },
  { label: 'F', min: 0.52, nominal: 0.54, color: '#d9b23a', uses: 'PA in shopping malls, public offices, cathedrals' },
  { label: 'G', min: 0.48, nominal: 0.5, color: '#e09d3a', uses: 'PA in shopping malls, public offices' },
  { label: 'H', min: 0.44, nominal: 0.46, color: '#e8833a', uses: 'PA in difficult acoustic spaces' },
  { label: 'I', min: 0.4, nominal: 0.42, color: '#e86a40', uses: 'PA in very difficult spaces' },
  { label: 'J', min: 0.36, nominal: 0.38, color: '#e65546', uses: 'not suitable for PA systems' },
  { label: 'U', min: null, nominal: null, color: '#e5484d', uses: 'not suitable for PA systems' },
];

/**
 * Band of an STI value as reported, rounded half up to two decimals (0.5995 is 0.60, band D),
 * as the engine does; a value on a limit belongs to the band above. Null when undefined.
 */
export function stiBand(sti: number | null | undefined): StiBand | null {
  if (sti === null || sti === undefined || !Number.isFinite(sti)) return null;
  const v = Math.floor(sti * 100 + 0.5 + 1e-9) / 100;
  return STI_QUAL_BANDS.find((b) => b.min === null || v >= b.min - 1e-9) ?? null;
}

/** "0.48–0.52", "≥ 0.76" or "< 0.36". */
export function stiBandRange(b: StiBand): string {
  if (b.min === null) return '< 0.36';
  const i = STI_QUAL_BANDS.indexOf(b);
  if (i === 0) return `≥ ${b.min.toFixed(2)}`;
  return `${b.min.toFixed(2)}–${STI_QUAL_BANDS[i - 1].min!.toFixed(2)}`;
}
