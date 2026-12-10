import { useMemo, useState, type DragEvent } from 'react';
import type { Sound } from '../../api';

/** Drag-and-drop type of a sound id (a source strip or marker accepts it). */
export const SOUND_MIME = 'application/x-auralis-sound';

export const SOUND_GROUPS: [string, (s: Sound) => boolean][] = [
  ['Test signals', (s) => s.kind === 'generated'],
  ['My sounds', (s) => s.kind === 'uploaded'],
  ['Anechoic music (Odeon, local licence)', (s) => s.kind === 'odeon_local' && s.group === 'concerts'],
  ['Anechoic speech, crowd & noise (Odeon, local licence)', (s) => s.kind === 'odeon_local' && s.group !== 'concerts'],
  ['Other', (s) => !['generated', 'uploaded', 'odeon_local'].includes(s.kind)],
];

/** True while the drag carries a sound of the list. */
export function dragHasSound(e: DragEvent): boolean {
  return Array.from(e.dataTransfer.types).includes(SOUND_MIME);
}

/** The sound id a drop carries, or null. */
export function droppedSound(e: DragEvent): string | null {
  return e.dataTransfer.getData(SOUND_MIME) || null;
}

/**
 * The sound library of the auralizer: drag a sound onto a source strip or a source
 * marker of the map, or give it to every source at once.
 */
export function SoundList({
  sounds,
  nSources,
  onAll,
  onDragState,
}: {
  sounds: Sound[];
  nSources: number;
  /** Give this sound to every source. */
  onAll: (soundId: string) => void;
  /** A drag of a sound starts (its id) or ends (null). */
  onDragState: (soundId: string | null) => void;
}) {
  const [filter, setFilter] = useState('');
  const groups = useMemo(() => {
    const q = filter.trim().toLowerCase();
    const keep = (s: Sound) => !q || s.name.toLowerCase().includes(q) || (s.credit ?? '').toLowerCase().includes(q);
    return SOUND_GROUPS.map(([label, inGroup]) => [label, sounds.filter((s) => inGroup(s) && keep(s))] as const).filter(([, list]) => list.length > 0);
  }, [sounds, filter]);
  return (
    <div className="sound-list">
      <div className="section-title" title="Drag a sound onto a source (a strip, or a source marker of the map)">
        Sounds
      </div>
      <input type="search" className="sound-filter" placeholder="Filter…" value={filter} onChange={(e) => setFilter(e.target.value)} aria-label="Filter the sounds" />
      <div className="sound-items" role="list">
        {groups.map(([label, list]) => (
          <div key={label} className="sound-group">
            <div className="small muted sound-group-title">{label}</div>
            {list.map((s) => (
              <div
                key={s.id}
                role="listitem"
                className="sound-item"
                draggable
                onDragStart={(e) => {
                  e.dataTransfer.setData(SOUND_MIME, s.id);
                  e.dataTransfer.setData('text/plain', s.name);
                  e.dataTransfer.effectAllowed = 'copy';
                  onDragState(s.id);
                }}
                onDragEnd={() => onDragState(null)}
                title={`${s.name}${s.credit ? `\n${s.credit}` : ''}\nDrag onto a source, or “All” for every source`}
              >
                <span className="sound-grip" aria-hidden="true">
                  ⋮⋮
                </span>
                <span className="ellipsis grow">{s.name}</span>
                {s.duration_s ? <span className="small muted mono">{s.duration_s.toFixed(1)} s</span> : null}
                <button
                  type="button"
                  className="btn btn-xs sound-all"
                  disabled={nSources === 0}
                  onClick={() => onAll(s.id)}
                  title={`Give “${s.name}” to all ${nSources} source${nSources === 1 ? '' : 's'}`}
                >
                  All
                </button>
              </div>
            ))}
          </div>
        ))}
        {groups.length === 0 && <div className="small muted">{sounds.length ? 'No sound matches.' : 'No sounds.'}</div>}
      </div>
    </div>
  );
}
