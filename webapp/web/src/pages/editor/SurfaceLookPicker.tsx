import { useEffect, useRef, useState, type CSSProperties } from 'react';
import type { TextureLibrary } from '../../api';
import { SURFACE_KINDS, SURFACE_LABELS, SURFACES, type SurfaceKind } from '../../lib/surfaces';
import { usePopover } from './ScatteringCell';
import { loadLibrary } from './ViewLook';

/** Swatch of a look: its texture tinted like the 3D view does, or its plain colour. */
export function lookSwatchStyle(kind: SurfaceKind, library: TextureLibrary | null): CSSProperties {
  const spec = SURFACES[kind];
  const info = spec.texture ? library?.textures[spec.texture] : undefined;
  const plain = spec.color ?? spec.tone ?? '#d9d6d0';
  if (!info) return { background: plain };
  return {
    backgroundColor: spec.color ?? '#ffffff',
    backgroundImage: `url(${info.maps.diff})`,
    backgroundSize: '160%',
    backgroundBlendMode: spec.color ? 'multiply' : 'normal',
  };
}

/** The server's texture index, once per page (null while loading or when nothing is downloaded). */
export function useTextureLibrary(): TextureLibrary | null {
  const [lib, setLib] = useState<TextureLibrary | null>(null);
  useEffect(() => {
    let alive = true;
    void loadLibrary().then((l) => alive && setLib(l));
    return () => {
      alive = false;
    };
  }, []);
  return lib;
}

/**
 * Popover of the Materials tab: the look of the selected layers in the realistic view,
 * chosen by hand, or back to the automatic one (guessed from the material's name).
 */
export function SurfaceLookPopover({
  anchor,
  names,
  current,
  onApply,
  onClose,
}: {
  anchor: HTMLElement | null;
  names: string[];
  /** Look of each selected layer, and whether it was chosen by hand. */
  current: { kind: SurfaceKind; manual: boolean }[];
  onApply: (kind: SurfaceKind | null) => void;
  onClose: () => void;
}) {
  const ref = useRef<HTMLDivElement>(null);
  const library = useTextureLibrary();
  const pos = usePopover(ref, anchor, onClose, library ? 1 : 0);
  const kinds = new Set(current.map((c) => c.kind));
  const one = kinds.size === 1 ? [...kinds][0] : null;
  const anyManual = current.some((c) => c.manual);
  const target = `${names.length} layer${names.length === 1 ? '' : 's'}`;
  const apply = (k: SurfaceKind | null) => {
    onApply(k);
    onClose();
  };
  return (
    <div ref={ref} className="scat-pop look-pop" style={{ left: pos.left, top: pos.top }} role="dialog" aria-label={`Look of ${target}`} onClick={(e) => e.stopPropagation()}>
      <div className="row gap">
        <b className="ellipsis grow">Look in the realistic view · {target}</b>
        <button type="button" className="icon-btn" aria-label="Close" onClick={onClose}>
          ×
        </button>
      </div>
      <div className="small muted">Display only: the solvers use the material, never the look. By default the look is guessed from the material's name.</div>
      <div className="look-grid" role="listbox" aria-label="Looks">
        {SURFACE_KINDS.map((k) => (
          <button
            key={k}
            type="button"
            role="option"
            aria-selected={one === k}
            className={`look-tile ${one === k ? 'on' : ''}`}
            title={SURFACE_LABELS[k]}
            onClick={() => apply(k)}
          >
            <span className="look-swatch" style={lookSwatchStyle(k, library)} />
            <span className="ellipsis">{SURFACE_LABELS[k]}</span>
          </button>
        ))}
      </div>
      <div className="row gap">
        <button type="button" className="btn btn-xs" disabled={!anyManual} onClick={() => apply(null)} title="Guess the look from the material again">
          Automatic
        </button>
        <span className="small muted grow">
          {anyManual ? `${current.filter((c) => c.manual).length} chosen by hand` : 'All automatic'}
          {library && !library.available ? ' · textures not downloaded: plain colours' : ''}
        </span>
      </div>
    </div>
  );
}
