import { useState } from 'react';
import { api, errorMessage, type MotionRender, type RenderStrip } from '../../api';
import { Spinner } from '../../components/ui';
import { fmtNum } from '../../lib/format';

interface Gain {
  source_id: string;
  gain_db: number;
  muted: boolean;
}

const sameGains = (a: Gain[], b: Gain[]) =>
  a.length === b.length && a.every((x, i) => x.source_id === b[i].source_id && x.muted === b[i].muted && Math.abs(x.gain_db - b[i].gain_db) < 0.01);

/**
 * Under a finished animated render: remix it with the mixer's gains, mutes and master gain
 * from its kept per-source tracks (seconds, no new render). A new sound, or a source that
 * was not rendered, still needs a new render.
 */
export function RemixBox({
  simId,
  render,
  strips,
  masterDb,
  srcName,
  onRemixed,
  onListen,
}: {
  simId: string;
  render: MotionRender;
  /** The mixer's strips that have a sound (muted ones included). */
  strips: RenderStrip[];
  masterDb: number;
  srcName: (id: string) => string;
  onRemixed: (r: MotionRender) => void;
  onListen?: (el: HTMLAudioElement | null, label: string) => void;
}) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const t = render.tracks;
  if (!t?.remixable || !t.tracks) return null;
  const rendered = t.tracks;
  const bySrc = new Map(strips.map((s) => [s.source_id, s]));
  const blockers: string[] = [];
  for (const s of strips) {
    if (s.muted) continue;
    const rt = rendered.find((x) => x.source_id === s.source_id);
    if (!rt) blockers.push(`${srcName(s.source_id)} is not in this render`);
    else if (rt.sound_id && rt.sound_id !== s.sound_id) blockers.push(`${srcName(s.source_id)} has another sound`);
  }
  // A rendered source whose strip lost its sound is heard as muted.
  const want: Gain[] = rendered.map((x) => {
    const s = bySrc.get(x.source_id);
    return { source_id: x.source_id, gain_db: s?.gain_db ?? x.gain_db, muted: s ? s.muted : true };
  });
  const heard: Gain[] = t.remix?.gains ?? rendered.map((x) => ({ source_id: x.source_id, gain_db: x.gain_db, muted: false }));
  const heardMaster = t.remix?.master_db ?? t.master_db ?? 0;
  const changed = !sameGains(want, heard) || Math.abs(masterDb - heardMaster) >= 0.01;
  const allMuted = want.every((g) => g.muted);
  const title = `${render.label || render.id} (remix)`;

  const run = async () => {
    setBusy(true);
    setError(null);
    try {
      const r = await api.remixMotion(simId, render.id, {
        strips: want.map((g) => ({ source_id: g.source_id, sound_id: rendered.find((x) => x.source_id === g.source_id)?.sound_id ?? '', gain_db: g.gain_db, muted: g.muted })),
        master_db: masterDb,
      });
      onRemixed(r);
    } catch (e) {
      setError(errorMessage(e));
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="remix-box">
      <div className="row gap">
        <button
          className="btn btn-xs"
          disabled={busy || !changed || allMuted || blockers.length > 0}
          onClick={() => void run()}
          title={
            blockers.length
              ? `Needs a new render: ${blockers.join('; ')}`
              : allMuted
                ? 'Every rendered source is muted'
                : changed
                  ? 'Mix the kept per-source tracks again with the gains, mutes and master gain of the mixer (no new render)'
                  : 'The mixer has the gains of what you hear already'
          }
        >
          {busy ? <Spinner size={10} /> : null} Remix with the mixer’s gains
        </button>
        {!changed && !blockers.length && <span className="small muted">up to date</span>}
      </div>
      {blockers.length > 0 && <div className="small muted">A new sound or source needs a new render ({blockers.join('; ')}).</div>}
      {error && <div className="small text-err">Remix failed: {error}</div>}
      {render.remix_url && t.remix && (
        <>
          <div className="small muted">
            Remix ·{' '}
            {t.remix.gains
              .map((g) => `${srcName(g.source_id)} ${g.muted ? 'muted' : `${g.gain_db > 0 ? '+' : ''}${fmtNum(g.gain_db, 1)} dB`}`)
              .join(' · ')}{' '}
            · master {fmtNum(t.remix.master_db, 1)} dB
          </div>
          <audio
            controls
            preload="metadata"
            src={render.remix_url}
            onPlay={(e) => onListen?.(e.currentTarget, title)}
            onPause={() => onListen?.(null, title)}
            onEnded={() => onListen?.(null, title)}
          />
          <a className="small" href={render.remix_url} download={`${render.id}_remix.wav`}>
            Download remix
          </a>
        </>
      )}
    </div>
  );
}
