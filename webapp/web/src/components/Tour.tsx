// Guided tour of a first project: steps anchored to [data-tour] elements, across pages.
import { useCallback, useEffect, useLayoutEffect, useRef, useState } from 'react';
import { api, type Project } from '../api';
import { useApp } from '../AppContext';
import { href, navigate, useRoute } from '../lib/router';

const STORAGE_KEY = 'auralis.tour';
const START_EVENT = 'auralis:start-tour';
/** How long a step waits for its anchor (pages load their data first). */
const ANCHOR_WAIT_MS = 4000;
/** How long the first visit waits for the server to build the examples. */
const EXAMPLES_WAIT_MS = 60000;

type Page = 'home' | 'editor' | 'results' | 'auralizer';

interface Step {
  page: Page;
  /** data-tour value; "{sim}" and "{project}" stand for the tour's simulation and project. */
  anchor?: string;
  title: string;
  body: string;
  /** Needs a simulation (skipped when the store has none). */
  needsSim?: boolean;
}

const STEPS: Step[] = [
  {
    page: 'home',
    title: 'Welcome to Auralis',
    body: 'This short tour shows how a project works, from the model to listening. Leave it at any time with Esc or Skip.',
  },
  {
    page: 'home',
    anchor: 'project-{project}',
    title: 'Projects and examples',
    body: 'A project holds spaces, a space holds geometries, and a geometry holds simulations. The Examples project has ready-made rooms. Examples with a long run wait for you with an estimate and a Run button.',
  },
  {
    page: 'home',
    anchor: 'sim-row-{sim}',
    needsSim: true,
    title: 'Open an example',
    body: 'Click a simulation name to open it in the editor. Results and Listen open its results and the auralizer.',
  },
  {
    page: 'editor',
    anchor: 'editor-view',
    needsSim: true,
    title: 'The model',
    body: 'The 3D view shows the room, its objects, the sources (green) and the receivers (blue). Drag to turn, right-drag to pan, scroll to zoom. Click a surface to select its layer.',
  },
  {
    page: 'editor',
    anchor: 'tab-materials',
    needsSim: true,
    title: 'Materials',
    body: 'Each layer of the model gets a material from the library: its absorption and scattering per octave band. A run needs a material on every layer.',
  },
  {
    page: 'editor',
    anchor: 'tab-sources',
    needsSim: true,
    title: 'Sources and receivers',
    body: 'Add sources and receivers, move them in the 3D view or type their positions. Import positions from a text or CSV file with “Import…”. Points too close to a surface are shown in red.',
  },
  {
    page: 'editor',
    anchor: 'tab-settings',
    needsSim: true,
    title: 'Settings',
    body: 'The calculation mode, the length of the impulse responses, the air and the listener head. Survey is the fastest mode. Default and Advanced add the wave solver for the low frequencies.',
  },
  {
    page: 'editor',
    anchor: 'editor-run',
    needsSim: true,
    title: 'Run',
    body: 'Run checks the setup, shows an estimate of the run time, then computes in the background. Without a GPU, the wave solver is much slower.',
  },
  {
    page: 'results',
    anchor: 'results-main',
    needsSim: true,
    title: 'Results',
    body: 'Room parameters per octave band (T30, EDT, C50, D50, STI…) for each source and receiver, and the impulse responses. Pick pairs to compare them.',
  },
  {
    page: 'auralizer',
    anchor: 'auralizer-mixer',
    needsSim: true,
    title: 'Auralizer',
    body: 'Listen with headphones: pick a sound for each source and press Play. Head tracking lets you turn your head with the mouse or the arrow keys.',
  },
  {
    page: 'home',
    anchor: 'help-button',
    title: 'That is all',
    body: 'Start this tour again with the ? button at the top right. The full documentation is linked from the same menu.',
  },
];

/** Starts the tour from anywhere (the help menu). */
export function startTour(): void {
  window.dispatchEvent(new Event(START_EVENT));
}

function tourTarget(tree: Project[] | null): { sim: string | null; project: string | null } {
  const projects = tree ?? [];
  const sims = projects.flatMap((p) =>
    (p.spaces ?? []).flatMap((s) => (s.geometries ?? []).flatMap((g) => (g.simulations ?? []).map((m) => ({ p, g, m })))),
  );
  const examples = sims.filter((x) => x.p.name === 'Examples');
  const pool = examples.length ? examples : sims;
  // a simulation with results shows every page; the meeting room is the light example
  const pick =
    pool.find((x) => x.m.last_run && x.g.name.startsWith('Meeting room')) ??
    pool.find((x) => x.m.last_run) ??
    pool.find((x) => x.g.name.startsWith('Meeting room')) ??
    pool[0];
  return { sim: pick?.m.id ?? null, project: pick?.p.id ?? projects[0]?.id ?? null };
}

function pageHref(page: Page, sim: string | null): string | null {
  if (page === 'home') return href.home();
  if (!sim) return null;
  return href[page](sim);
}

interface Rect {
  top: number;
  left: number;
  width: number;
  height: number;
}

export function Tour() {
  const { tree, refreshTree } = useApp();
  const route = useRoute();
  const [index, setIndex] = useState<number | null>(null);
  const [target, setTarget] = useState<{ sim: string | null; project: string | null }>({ sim: null, project: null });
  const [rect, setRect] = useState<Rect | null>(null);
  const [searching, setSearching] = useState(false);
  const cardRef = useRef<HTMLDivElement>(null);
  const nextRef = useRef<HTMLButtonElement>(null);

  const steps = target.sim ? STEPS : STEPS.filter((s) => !s.needsSim);
  const step = index === null ? null : steps[Math.min(index, steps.length - 1)];

  const begin = useCallback(async () => {
    const t = tourTarget((await refreshTree()) ?? tree);
    setTarget(t);
    setIndex(0);
  }, [refreshTree, tree]);

  const beginRef = useRef(begin);
  beginRef.current = begin;

  const finish = useCallback((how: 'done' | 'skipped') => {
    try {
      localStorage.setItem(STORAGE_KEY, how);
    } catch {
      // private mode: the tour simply starts again next time
    }
    setIndex(null);
    setRect(null);
  }, []);

  // first visit: start on the home page once the projects are known
  const autoChecked = useRef(false);
  useEffect(() => {
    if (autoChecked.current || tree === null || route.name !== 'home') return;
    autoChecked.current = true;
    let seen: string | null = null;
    try {
      seen = localStorage.getItem(STORAGE_KEY);
    } catch {
      seen = null;
    }
    if (seen) return;
    // on the very first launch the server is still building the examples: wait for them
    // (the tour lives as long as the app, so this check runs once and is never cancelled)
    const t0 = Date.now();
    const tryStart = async () => {
      const info = await api.getExamples().catch(() => null);
      if (info && !info.version && Date.now() - t0 < EXAMPLES_WAIT_MS) window.setTimeout(() => void tryStart(), 2000);
      else void beginRef.current();
    };
    void tryStart();
  }, [tree, route.name]);

  useEffect(() => {
    const onStart = () => void begin();
    window.addEventListener(START_EVENT, onStart);
    return () => window.removeEventListener(START_EVENT, onStart);
  }, [begin]);

  // go to the step's page
  useEffect(() => {
    if (!step) return;
    const want = pageHref(step.page, target.sim);
    if (want && window.location.hash !== want) navigate(want);
  }, [step, target.sim]);

  // find the anchor (it may appear after the page loads), then follow it on scroll and resize
  useEffect(() => {
    if (!step) return;
    setRect(null);
    if (!step.anchor) {
      setSearching(false);
      return;
    }
    const sel = `[data-tour="${step.anchor.replace('{sim}', target.sim ?? '').replace('{project}', target.project ?? '')}"]`;
    const t0 = Date.now();
    let found: Element | null = null;
    let scrolled = false;
    setSearching(true);
    const measure = () => {
      found = found && found.isConnected ? found : document.querySelector(sel);
      if (!found) {
        // not there (yet, or no longer): the card shows in the middle of the screen
        setRect(null);
        if (Date.now() - t0 > ANCHOR_WAIT_MS) setSearching(false);
        return;
      }
      if (!scrolled) {
        found.scrollIntoView({ block: 'nearest', inline: 'nearest' });
        scrolled = true;
      }
      const r = found.getBoundingClientRect();
      setSearching(false);
      setRect((old) =>
        old && old.top === r.top && old.left === r.left && old.width === r.width && old.height === r.height
          ? old
          : { top: r.top, left: r.left, width: r.width, height: r.height },
      );
    };
    measure();
    const timer = window.setInterval(measure, 250);
    window.addEventListener('resize', measure);
    window.addEventListener('scroll', measure, true);
    return () => {
      window.clearInterval(timer);
      window.removeEventListener('resize', measure);
      window.removeEventListener('scroll', measure, true);
    };
  }, [step, target.sim, target.project]);

  useEffect(() => {
    if (step) nextRef.current?.focus();
  }, [step]);

  const last = index !== null && index >= steps.length - 1;
  const next = useCallback(() => {
    if (index === null) return;
    if (index >= steps.length - 1) finish('done');
    else setIndex(index + 1);
  }, [index, steps.length, finish]);
  const back = useCallback(() => {
    if (index) setIndex(index - 1);
  }, [index]);

  // keyboard: captured before the pages' own shortcuts, which must not act behind the tour
  useEffect(() => {
    if (index === null) return;
    const onKey = (e: KeyboardEvent) => {
      const card = cardRef.current;
      const inCard = !!card && e.target instanceof Node && card.contains(e.target);
      const onButton = inCard && e.target instanceof HTMLButtonElement;
      if (e.key === 'Escape') finish('skipped');
      else if (e.key === 'ArrowRight' || (e.key === 'Enter' && !onButton)) next();
      else if (e.key === 'ArrowLeft') back();
      else if (e.key === 'Tab' && card) {
        // keep the focus in the card (the page behind is inert while the tour is open)
        const items = Array.from(card.querySelectorAll<HTMLButtonElement>('button:not(:disabled)'));
        const first = items[0];
        const lastItem = items[items.length - 1];
        if (!inCard || (e.shiftKey && e.target === first) || (!e.shiftKey && e.target === lastItem)) {
          (e.shiftKey ? lastItem : first)?.focus();
          e.preventDefault();
        }
        e.stopImmediatePropagation();
        return;
      } else {
        // native behaviour (Space on a button, browser shortcuts), never the pages' shortcuts
        e.stopImmediatePropagation();
        return;
      }
      e.preventDefault();
      e.stopImmediatePropagation();
    };
    window.addEventListener('keydown', onKey, true);
    return () => window.removeEventListener('keydown', onKey, true);
  }, [index, next, back, finish]);

  const [pos, setPos] = useState<{ top: number; left: number } | null>(null);
  useLayoutEffect(() => {
    const card = cardRef.current;
    if (!card || !rect) {
      setPos(null);
      return;
    }
    const w = card.offsetWidth;
    const h = card.offsetHeight;
    const vw = window.innerWidth;
    const vh = window.innerHeight;
    const gap = 14;
    let top: number;
    let left = rect.left + rect.width / 2 - w / 2;
    if (rect.top + rect.height + gap + h < vh) top = rect.top + rect.height + gap;
    else if (rect.top - gap - h > 0) top = rect.top - gap - h;
    else if (rect.left + rect.width + gap + w < vw) {
      top = rect.top + rect.height / 2 - h / 2;
      left = rect.left + rect.width + gap;
    } else if (rect.left - gap - w > 0) {
      top = rect.top + rect.height / 2 - h / 2;
      left = rect.left - gap - w;
    } else top = vh - h - gap;
    setPos({ top: Math.max(gap, Math.min(top, vh - h - gap)), left: Math.max(gap, Math.min(left, vw - w - gap)) });
  }, [rect, step]);

  if (!step || index === null) return null;
  const n = Math.min(index, steps.length - 1);
  const missing = !!step.anchor && !rect && !searching;
  const pad = 6;
  return (
    <div className="tour-layer">
      <div className={`tour-backdrop ${rect ? '' : 'dim'}`} onMouseDown={(e) => e.preventDefault()} />
      {rect && (
        <div
          className="tour-highlight"
          style={{ top: rect.top - pad, left: rect.left - pad, width: rect.width + 2 * pad, height: rect.height + 2 * pad }}
          aria-hidden="true"
        />
      )}
      <div
        ref={cardRef}
        className={`tour-card ${pos ? '' : 'centered'}`}
        style={pos ? { top: pos.top, left: pos.left } : undefined}
        role="dialog"
        aria-modal="true"
        aria-labelledby="tour-title"
        aria-describedby="tour-body"
      >
        <div className="tour-count muted small">
          Step {n + 1} of {steps.length}
        </div>
        <h2 id="tour-title">{step.title}</h2>
        <p id="tour-body">{step.body}</p>
        {missing && <p className="muted small">This part is not on the screen now. It shows once the page has loaded or the simulation has results.</p>}
        <div className="tour-actions">
          <button className="btn btn-ghost btn-sm" onClick={() => finish('skipped')}>
            Skip tour
          </button>
          <div className="grow" />
          <button className="btn btn-sm" onClick={back} disabled={n === 0}>
            Back
          </button>
          <button ref={nextRef} className="btn btn-primary btn-sm" onClick={next}>
            {last ? 'Finish' : 'Next'}
          </button>
        </div>
        <div className="tour-keys muted small">Esc closes · ← → move</div>
      </div>
    </div>
  );
}
