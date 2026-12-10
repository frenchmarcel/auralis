// Screenshot mode of a 3D view outside the editor: the view fills the window, a frame shows the exported region, a PNG is saved at the chosen size.
import { useCallback, useEffect, useRef, useState, type MutableRefObject } from 'react';
import { errorMessage } from '../api';
import { useApp } from '../AppContext';
import { downloadBlob, safeFilename } from '../lib/export';
import { CAPTURE_MAX, CAPTURE_MIN, captureFrame, type CaptureFn, type CaptureOptions } from '../three/Capture';
import { NumField, Segmented, Spinner, Toggle } from './ui';

export { CaptureBridge } from '../three/Capture';

const DEFAULTS: CaptureOptions = {
  width: 1920,
  height: 1080,
  background: 'theme',
  customColor: '#ffffff',
  showSources: true,
  showReceivers: true,
  showLabels: true,
  showGrid: false,
  showGizmos: false,
};

const PRESETS: { label: string; w: number; h: number }[] = [
  { label: 'Full HD 1920 × 1080', w: 1920, h: 1080 },
  { label: '4K 3840 × 2160', w: 3840, h: 2160 },
  { label: 'HD 1280 × 720', w: 1280, h: 720 },
  { label: 'Square 2048 × 2048', w: 2048, h: 2048 },
  { label: 'A4 landscape 3508 × 2480', w: 3508, h: 2480 },
];

/** Options shared by every screenshot of the session (the last size and background are kept). */
let lastOptions: CaptureOptions = DEFAULTS;

export interface Screenshot {
  open: boolean;
  setOpen: (v: boolean) => void;
  options: CaptureOptions;
  set: (patch: Partial<CaptureOptions>) => void;
  /** Filled by <CaptureBridge api={…}> inside the canvas. */
  api: MutableRefObject<CaptureFn | null>;
  busy: boolean;
  save: () => Promise<void>;
}

/** State of a page's screenshot mode; `name` prefixes the file name. */
export function useScreenshot(name: string): Screenshot {
  const app = useApp();
  const [open, setOpen] = useState(false);
  const [options, setOptions] = useState<CaptureOptions>(lastOptions);
  const [busy, setBusy] = useState(false);
  const api = useRef<CaptureFn | null>(null);
  const set = useCallback((patch: Partial<CaptureOptions>) => {
    setOptions((o) => {
      lastOptions = { ...o, ...patch };
      return lastOptions;
    });
  }, []);
  const save = async () => {
    const fn = api.current;
    if (!fn) {
      app.toast('error', 'Screenshot: the 3D view is not ready yet');
      return;
    }
    setBusy(true);
    try {
      const blob = await fn(options);
      downloadBlob(blob, `${safeFilename(name)}_${options.width}x${options.height}.png`);
    } catch (e) {
      app.toast('error', `Screenshot failed: ${errorMessage(e)}`);
    } finally {
      setBusy(false);
    }
  };
  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape' && !document.querySelector('.modal-overlay')) {
        e.preventDefault();
        e.stopImmediatePropagation();
        setOpen(false);
      }
    };
    window.addEventListener('keydown', onKey, true);
    document.body.classList.add('screenshot-mode');
    return () => {
      window.removeEventListener('keydown', onKey, true);
      document.body.classList.remove('screenshot-mode');
    };
  }, [open]);
  return { open, setOpen, options, set, api, busy, save };
}

/** Button that enters the screenshot mode. */
export function ScreenshotButton({ shot, disabled }: { shot: Screenshot; disabled?: boolean }) {
  return (
    <button type="button" className="btn btn-xs screenshot-btn" disabled={disabled} onClick={() => shot.setOpen(true)} title="Screenshot mode: hide the page around this 3D view and save it as a PNG at the size you choose">
      Screenshot
    </button>
  );
}

/** The exported region over the view (inside the stage, over the canvas). */
export function ScreenshotFrame({ shot }: { shot: Screenshot }) {
  const ref = useRef<HTMLDivElement>(null);
  const [size, setSize] = useState<{ w: number; h: number } | null>(null);
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const ro = new ResizeObserver(() => setSize({ w: el.clientWidth, h: el.clientHeight }));
    ro.observe(el);
    setSize({ w: el.clientWidth, h: el.clientHeight });
    return () => ro.disconnect();
  }, []);
  const c = shot.options;
  const f = size ? captureFrame(size.w, size.h, c.width, c.height) : null;
  return (
    <div className="capture-frame-layer" ref={ref}>
      {f && size && (
        <>
          <div className="capture-dim" style={{ left: 0, top: 0, width: size.w, height: f.y }} />
          <div className="capture-dim" style={{ left: 0, top: f.y + f.h, width: size.w, height: Math.max(0, size.h - f.y - f.h) }} />
          <div className="capture-dim" style={{ left: 0, top: f.y, width: f.x, height: f.h }} />
          <div className="capture-dim" style={{ left: f.x + f.w, top: f.y, width: Math.max(0, size.w - f.x - f.w), height: f.h }} />
          <div className="capture-frame" style={{ left: f.x, top: f.y, width: f.w, height: f.h }}>
            <span className="capture-size">
              {c.width} × {c.height} px
            </span>
          </div>
        </>
      )}
    </div>
  );
}

/** Floating panel of the screenshot mode: size, background, what to show, Save. */
export function ScreenshotPanel({ shot, markers = true }: { shot: Screenshot; markers?: boolean }) {
  const c = shot.options;
  const [lock, setLock] = useState(true);
  const clamp = (v: number) => Math.round(Math.min(CAPTURE_MAX, Math.max(CAPTURE_MIN, v)));
  const setW = (w: number) => {
    if (!lock) return shot.set({ width: clamp(w) });
    const r = c.height / c.width;
    const w2 = clamp(Math.min(w, CAPTURE_MAX / Math.max(r, 1e-6)));
    shot.set({ width: w2, height: clamp(w2 * r) });
  };
  const setH = (h: number) => {
    if (!lock) return shot.set({ height: clamp(h) });
    const r = c.width / c.height;
    const h2 = clamp(Math.min(h, CAPTURE_MAX / Math.max(r, 1e-6)));
    shot.set({ height: h2, width: clamp(h2 * r) });
  };
  return (
    <div className="screenshot-panel" role="dialog" aria-label="Screenshot mode">
      <div className="row gap">
        <b>Screenshot</b>
        <div className="grow" />
        <button type="button" className="btn btn-xs" onClick={() => shot.setOpen(false)} title="Leave the screenshot mode (Esc)">
          Close
        </button>
      </div>
      <div className="small muted">Orbit, pan and zoom: the frame shows what is saved. The axes gizmo is never in the image.</div>
      <div className="row gap">
        <NumField value={c.width} min={CAPTURE_MIN} max={CAPTURE_MAX} step={10} digits={0} onChange={(v) => v !== null && setW(v)} width={64} ariaLabel="Width (px)" />
        <span className="muted">×</span>
        <NumField value={c.height} min={CAPTURE_MIN} max={CAPTURE_MAX} step={10} digits={0} onChange={(v) => v !== null && setH(v)} width={64} ariaLabel="Height (px)" />
        <span className="muted small">px</span>
        <Toggle checked={lock} onChange={setLock} label="Lock ratio" />
      </div>
      <select
        value=""
        aria-label="Size presets"
        onChange={(e) => {
          const p = PRESETS[Number(e.target.value)];
          if (p) shot.set({ width: p.w, height: p.h });
        }}
      >
        <option value="">Size presets…</option>
        {PRESETS.map((p, i) => (
          <option key={p.label} value={i}>
            {p.label}
          </option>
        ))}
      </select>
      <div className="row gap wrap">
        <Segmented<CaptureOptions['background']>
          value={c.background}
          onChange={(v) => shot.set({ background: v })}
          options={[
            { value: 'theme', label: 'Dark' },
            { value: 'white', label: 'White' },
            { value: 'transparent', label: 'Transparent', title: 'PNG with an alpha channel' },
            { value: 'custom', label: 'Colour' },
          ]}
        />
        {c.background === 'custom' && <input type="color" value={c.customColor} onChange={(e) => shot.set({ customColor: e.target.value })} aria-label="Background colour" />}
      </div>
      {markers && (
        <div className="row gap wrap">
          <Toggle checked={c.showSources} onChange={(v) => shot.set({ showSources: v })} label="Sources" />
          <Toggle checked={c.showReceivers} onChange={(v) => shot.set({ showReceivers: v })} label="Receivers" />
          <Toggle checked={c.showLabels} onChange={(v) => shot.set({ showLabels: v })} label="Labels" />
        </div>
      )}
      <button type="button" className="btn btn-primary btn-block" disabled={shot.busy} onClick={() => void shot.save()}>
        {shot.busy ? <Spinner /> : null} Save PNG
      </button>
    </div>
  );
}
