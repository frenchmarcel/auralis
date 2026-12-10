import { useEffect, useLayoutEffect, useRef, useState, type ReactNode } from 'react';
import { createPortal } from 'react-dom';
import type { MenuItem } from './ui';

/** A right-click menu entry: a plain item, a section title, a separator, or a row of colour swatches. */
export type ContextEntry = MenuItem | { title: string } | { separator: true } | { colors: string[]; current?: string | null; onPick: (c: string | null) => void; label: string };

export interface ContextMenuState {
  x: number;
  y: number;
  entries: ContextEntry[];
}

/** Menu at the pointer (client coordinates), closed by a click elsewhere, Esc, scroll or resize. */
export function ContextMenu({ menu, onClose }: { menu: ContextMenuState | null; onClose: () => void }) {
  const ref = useRef<HTMLDivElement>(null);
  const [pos, setPos] = useState<{ left: number; top: number } | null>(null);
  useLayoutEffect(() => {
    if (!menu || !ref.current) return setPos(null);
    // keep the menu inside the window
    const r = ref.current.getBoundingClientRect();
    setPos({ left: Math.max(4, Math.min(menu.x, window.innerWidth - r.width - 4)), top: Math.max(4, Math.min(menu.y, window.innerHeight - r.height - 4)) });
  }, [menu]);
  useEffect(() => {
    if (!menu) return;
    const onDown = (e: MouseEvent) => {
      if (ref.current && !ref.current.contains(e.target as Node)) onClose();
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.stopImmediatePropagation();
        e.preventDefault();
        onClose();
      }
    };
    const close = () => onClose();
    window.addEventListener('mousedown', onDown, true);
    window.addEventListener('keydown', onKey, true);
    window.addEventListener('resize', close);
    window.addEventListener('wheel', close, true);
    return () => {
      window.removeEventListener('mousedown', onDown, true);
      window.removeEventListener('keydown', onKey, true);
      window.removeEventListener('resize', close);
      window.removeEventListener('wheel', close, true);
    };
  }, [menu, onClose]);
  if (!menu) return null;
  const body: ReactNode[] = menu.entries.map((it, i) => {
    if ('separator' in it) return <div key={i} className="context-sep" role="separator" />;
    if ('colors' in it)
      return (
        <div key={i} className="context-colors" role="group" aria-label={it.label}>
          <span className="small muted">{it.label}</span>
          <div className="row gap wrap">
            {it.colors.map((c) => (
              <button
                key={c}
                type="button"
                className={`group-color ${c === it.current ? 'on' : ''}`}
                style={{ background: c }}
                title={c}
                aria-label={`Colour ${c}`}
                onClick={() => {
                  onClose();
                  it.onPick(c);
                }}
              />
            ))}
            <input
              type="color"
              value={it.current ?? '#888888'}
              aria-label="Custom colour"
              title="Custom colour"
              onChange={(e) => {
                it.onPick(e.target.value);
              }}
            />
            {it.current && (
              <button
                type="button"
                className="menu-item small"
                onClick={() => {
                  onClose();
                  it.onPick(null);
                }}
              >
                Default
              </button>
            )}
          </div>
        </div>
      );
    if ('title' in it && !('onClick' in it)) return <div key={i} className="context-title small muted ellipsis">{it.title}</div>;
    const m = it as MenuItem;
    return (
      <button
        key={i}
        role="menuitem"
        className={`menu-item ${m.danger ? 'danger' : ''}`}
        disabled={m.disabled}
        title={m.title}
        onClick={(e) => {
          e.stopPropagation();
          onClose();
          m.onClick();
        }}
      >
        {m.label}
      </button>
    );
  });
  return createPortal(
    <div
      ref={ref}
      className="menu-list context-menu"
      role="menu"
      style={{ position: 'fixed', left: pos?.left ?? menu.x, top: pos?.top ?? menu.y, right: 'auto', visibility: pos ? 'visible' : 'hidden' }}
      onContextMenu={(e) => e.preventDefault()}
    >
      {body}
    </div>,
    document.body,
  );
}

/**
 * Right-click in the 3D view without breaking the right-drag pan: the target under the pointer
 * is kept at the contextmenu event, and the menu opens only when the button was released
 * within a few pixels of where it was pressed.
 */
export function useRightClick<T>(open: (target: T, x: number, y: number) => void) {
  const down = useRef<{ x: number; y: number } | null>(null);
  const pending = useRef<{ target: T; x: number; y: number } | null>(null);
  const lastUp = useRef<{ moved: boolean; t: number } | null>(null);
  const openRef = useRef(open);
  openRef.current = open;
  useEffect(() => {
    const onDown = (e: PointerEvent) => {
      if (e.button === 2) {
        down.current = { x: e.clientX, y: e.clientY };
        pending.current = null;
      }
    };
    const onUp = (e: PointerEvent) => {
      if (e.button !== 2) return;
      const d = down.current;
      const p = pending.current;
      down.current = null;
      pending.current = null;
      const still = !!d && Math.hypot(e.clientX - d.x, e.clientY - d.y) < 5;
      lastUp.current = { moved: !still, t: Date.now() };
      if (still && p) openRef.current(p.target, e.clientX, e.clientY);
    };
    window.addEventListener('pointerdown', onDown, true);
    window.addEventListener('pointerup', onUp, true);
    return () => {
      window.removeEventListener('pointerdown', onDown, true);
      window.removeEventListener('pointerup', onUp, true);
    };
  }, []);
  /** Call from the contextmenu event of the object under the pointer. */
  return (target: T, e: MouseEvent) => {
    e.preventDefault();
    if (down.current) {
      pending.current = { target, x: e.clientX, y: e.clientY };
      return;
    }
    // the contextmenu event comes after the release on some systems: open at once, unless
    // that release ended a pan
    const u = lastUp.current;
    if (u && u.moved && Date.now() - u.t < 500) return;
    openRef.current(target, e.clientX, e.clientY);
  };
}
