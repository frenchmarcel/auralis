import { useCallback, useEffect, useRef, useState } from 'react';
import { api, ApiError, errorMessage, type AmbisonicDecoder, type RenderBody, type RenderResult } from '../../api';
import { AmbiHeadPlayer, measureLoad } from '../../audio/ambiPlayer';
import { channelGroups, channelsOf, orderOf } from '../../audio/ambiRotation';
import { decodeWavGroups, parseWavHeader } from '../../audio/wav';
import { Spinner, Toggle } from '../../components/ui';
import { fmtDuration, fmtNum, ordinal } from '../../lib/format';
import type { HeadStore } from './headStore';
import { MixTaskProgress, useMixTask } from './MixTask';

const DECODER_RATES = [44100, 48000];
/** Above this size the ambisonic mix weighs on the browser's memory (decoded once more). */
const BIG_WAV_BYTES = 300e6;
/** Offline render time / audio time above which real-time playback may stutter. */
const HEAVY_LOAD = 0.7;
/** Load of each decoder (fs, head, order), measured once per page. */
const loads = new Map<string, Promise<number>>();

export interface TrackedRender {
  result: RenderResult;
  /** Mix key at render time (simulation, receiver, master, strips): stale when it changes. */
  key: string;
  letter: string;
  simName: string;
  receiverId: string;
  bytes: number;
  wavFs: number;
  playFs: number;
  /** Ambisonic order of the mix, from its channel count. */
  mixOrder: number;
  /** Order played: the mix's, or lower (its first (order + 1)^2 channels) to spare the CPU. */
  order: number;
  /** How the browser rotates the field: an AudioWorklet, or GainNodes where it has none. */
  rotation: 'worklet' | 'gains';
  /** Offline render time / audio time of the player in this browser (null while measured). */
  load: number | null;
}

type Phase = 'idle' | 'rendering' | 'loading' | 'ready';

async function fetchArrayBuffer(url: string): Promise<ArrayBuffer> {
  const res = await fetch(url);
  if (!res.ok) throw new ApiError(res.status, `${res.status} ${res.statusText}`);
  return await res.arrayBuffer();
}

/**
 * Head-tracked listening: server-side ambisonic mix (background task, format ambisonic),
 * decoded in the browser with the rotation applied before the binaural decoder.
 */
export function useHeadTracked(head: HeadStore, active: boolean) {
  const playerRef = useRef<AmbiHeadPlayer | null>(null);
  const decoders = useRef(new Map<string, Promise<AmbisonicDecoder>>());
  const token = useRef(0);
  /** The loaded mix file and the head of its simulation, to play it again at another order. */
  const loaded = useRef<{ data: ArrayBuffer; headId: string } | null>(null);
  const [phase, setPhase] = useState<Phase>('idle');
  const [error, setError] = useState<string | null>(null);
  const [cancelled, setCancelled] = useState(false);
  /** Set when the simulation's head is not installed here and the model head decodes instead. */
  const [headNote, setHeadNote] = useState<string | null>(null);
  const [render, setRender] = useState<TrackedRender | null>(null);
  const mix = useMixTask();
  const runMix = mix.run;
  const [playing, setPlaying] = useState(false);
  const [gainDb, setGainDb] = useState(-6);
  const [loop, setLoop] = useState(true);
  // read by the loading steps, which outlive the render that started them
  const levels = useRef({ gainDb, loop });
  levels.current = { gainDb, loop };

  // Orientation -> rotation gains, at most once per animation frame (the gains ramp in between).
  useEffect(() => {
    let raf = 0;
    const push = () => {
      raf = 0;
      const h = head.get();
      playerRef.current?.setOrientation(h.yaw, h.pitch);
    };
    const unsub = head.subscribe(() => {
      if (!raf) raf = requestAnimationFrame(push);
    });
    return () => {
      unsub();
      if (raf) cancelAnimationFrame(raf);
    };
  }, [head]);

  useEffect(() => playerRef.current?.setGain(gainDb), [gainDb]);
  useEffect(() => playerRef.current?.setLoop(loop), [loop]);
  useEffect(() => {
    if (!active) playerRef.current?.stop();
  }, [active]);
  useEffect(
    () => () => {
      token.current++;
      void playerRef.current?.close();
      playerRef.current = null;
    },
    [],
  );
  useEffect(() => {
    if (!import.meta.env.DEV) return;
    (window as unknown as { __auralisAmbi?: unknown }).__auralisAmbi = { player: () => playerRef.current, head };
  }, [head]);

  // the ambisonic mix does not depend on the head: the decoder carries it
  const decoderFor = (fs: number, headId: string, order: number) => {
    const key = `${fs}:${headId}:${order}`;
    let p = decoders.current.get(key);
    if (!p) {
      p = api.getAmbisonicDecoder(fs, headId, order);
      decoders.current.set(key, p);
      p.catch(() => decoders.current.delete(key));
    }
    return p;
  };

  /** Player at `order` on the first (order + 1)^2 channels of the mix; null if superseded. */
  const loadPlayer = async (data: ArrayBuffer, order: number, headId: string, my: number) => {
    const bufs = decodeWavGroups(data, channelGroups(channelsOf(order)));
    const playFs = DECODER_RATES.includes(bufs[0].sampleRate) ? bufs[0].sampleRate : 48000;
    let player = playerRef.current;
    if (!player || player.sampleRate !== playFs || player.order !== order) {
      player?.stop();
      await player?.close();
      playerRef.current = null;
      player = await AmbiHeadPlayer.create(playFs, order);
      player.onPlayingChange = setPlaying;
      playerRef.current = player;
    }
    if (!DECODER_RATES.includes(player.sampleRate)) {
      throw new Error(`the browser opened its audio output at ${player.sampleRate} Hz; the binaural decoder exists at 44.1 and 48 kHz only`);
    }
    const dec = await decoderFor(player.sampleRate, headId, order);
    if (my !== token.current) return null;
    player.setDecoder(dec);
    player.setBuffers(bufs);
    player.setGain(levels.current.gainDb);
    player.setLoop(levels.current.loop);
    const h = head.get();
    player.setOrientation(h.yaw, h.pitch, true);
    return { player, dec };
  };

  /** Measure (once per decoder and page) the player's load, into the render once known. */
  const watchLoad = (dec: AmbisonicDecoder, headId: string, my: number) => {
    const lkey = `${dec.fs}:${headId}:${dec.order}`;
    if (!loads.has(lkey)) loads.set(lkey, measureLoad(dec));
    loads.get(lkey)!.then(
      (load) => my === token.current && setRender((x) => (x && x.order === dec.order ? { ...x, load } : x)),
      () => loads.delete(lkey),
    );
  };

  const renderMix = useCallback(
    async (simId: string, body: RenderBody, meta: { key: string; letter: string; simName: string }) => {
      const my = ++token.current;
      setError(null);
      setCancelled(false);
      setPhase('rendering');
      try {
        const out = await runMix(simId, { ...body, format: 'ambisonic' });
        if (my !== token.current || out.status === 'superseded') return;
        if (out.status === 'cancelled') {
          setCancelled(true);
          setPhase(playerRef.current?.duration ? 'ready' : 'idle');
          return;
        }
        if (out.status === 'failed') throw new Error(out.error);
        const r = out.result;
        if (r.format && r.format !== 'ambisonic') throw new Error(`the server returned a ${r.format} mix instead of an ambisonic one`);
        setPhase('loading');
        const data = await fetchArrayBuffer(r.url);
        if (my !== token.current) return;
        // the order comes with the file: (order + 1)^2 channels, in groups the browser can hold
        const info = parseWavHeader(data);
        const order = orderOf(info.channels);
        let headId = (await api.getSimulation(simId)).settings?.head ?? 'model';
        const headInfo = headId === 'model' ? null : (await api.getHeads()).find((h) => h.id === headId);
        if (my !== token.current) return;
        if (headInfo && !headInfo.available) {
          // the mix does not depend on the head: decode it with the model rather than fail
          setHeadNote(`${headInfo.name} is not installed on this machine: decoded with the spherical model head.`);
          headId = 'model';
        } else setHeadNote(null);
        const got = await loadPlayer(data, order, headId, my);
        if (!got) return;
        loaded.current = { data, headId };
        setRender({ result: r, ...meta, receiverId: body.receiver_id, bytes: data.byteLength, wavFs: info.sampleRate, playFs: got.player.sampleRate, mixOrder: order, order, rotation: got.player.rotation, load: null });
        setPhase('ready');
        watchLoad(got.dec, headId, my);
      } catch (e) {
        if (my !== token.current) return;
        setError(errorMessage(e));
        setPhase(playerRef.current?.duration ? 'ready' : 'idle');
      }
    },
    // gain/loop are pushed by their own effects afterwards
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [head, runMix],
  );

  /** Play the loaded mix at a lower order (its first channels): fewer convolvers, less CPU. */
  const playAtOrder = useCallback(
    async (order: number) => {
      const src = loaded.current;
      if (!src) return;
      const my = ++token.current;
      const wasPlaying = playerRef.current?.isPlaying() ?? false;
      setError(null);
      setPhase('loading');
      try {
        const got = await loadPlayer(src.data, order, src.headId, my);
        if (!got) return;
        setRender((x) => (x ? { ...x, order, rotation: got.player.rotation, load: null } : x));
        setPhase('ready');
        watchLoad(got.dec, src.headId, my);
        if (wasPlaying) await got.player.play();
      } catch (e) {
        if (my !== token.current) return;
        setError(errorMessage(e));
        setPhase(playerRef.current?.duration ? 'ready' : 'idle');
      }
    },
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [head],
  );

  const play = useCallback(async () => {
    setError(null);
    try {
      await playerRef.current?.play();
    } catch (e) {
      setError(errorMessage(e));
    }
  }, []);
  const stop = useCallback(() => playerRef.current?.stop(), []);

  return { phase, error, cancelled, headNote, render, playing, play, stop, renderMix, playAtOrder, mix, gainDb, setGainDb, loop, setLoop, player: playerRef };
}

export type HeadTracked = ReturnType<typeof useHeadTracked>;

/** Transport of the head-tracked mode: render, play, level, accuracy and credits. */
export function HeadTrackingPanel({
  ht,
  canRender,
  whyNot,
  currentKey,
  onRender,
  receiverName,
  nTracks,
  showLetter,
  resultsOrder,
}: {
  ht: HeadTracked;
  canRender: boolean;
  whyNot: string | null;
  currentKey: string;
  onRender: () => void;
  receiverName: (id: string) => string;
  nTracks: number;
  showLetter: boolean;
  /** Ambisonic order of the current results (the next mix's order). */
  resultsOrder: number;
}) {
  const r = ht.render;
  const stale = !!r && r.key !== currentKey;
  const order = r?.order ?? resultsOrder;
  const nCh = channelsOf(order);
  const busy = ht.phase === 'rendering' || ht.phase === 'loading';
  const [peak, setPeak] = useState<[number, number] | null>(null);
  useEffect(() => {
    if (!ht.playing) {
      setPeak(null);
      return;
    }
    const id = window.setInterval(() => {
      const p = ht.player.current?.peaks();
      if (p) setPeak((old) => [Math.max(p[0], (old?.[0] ?? 0) * 0.85), Math.max(p[1], (old?.[1] ?? 0) * 0.85)]);
    }, 120);
    return () => window.clearInterval(id);
  }, [ht.playing, ht.player]);
  const clip = !!peak && Math.max(peak[0], peak[1]) >= 0.999;

  return (
    <div className="ht-panel">
      <button
        className={`btn btn-play ${ht.playing ? 'on' : ''}`}
        onClick={() => (ht.playing ? ht.stop() : void ht.play())}
        disabled={!r || busy}
        title={r ? 'Play / stop the head-tracked mix (Space)' : 'Render the ambisonic mix first'}
      >
        {ht.playing ? '■ Stop' : '▶ Play'}
      </button>
      <div className="row gap wrap">
        <button className={`btn btn-sm ${!r || stale ? 'btn-primary' : ''}`} disabled={!canRender || busy} onClick={onRender} title={whyNot ?? `Mix every non-muted strip at this receiver in ${ordinal(resultsOrder)}-order ambisonics (${channelsOf(resultsOrder)} channels), on the server`}>
          {busy ? (
            <>
              <Spinner size={11} /> {ht.phase === 'rendering' ? 'Mixing…' : 'Loading…'}
            </>
          ) : r ? (
            'Render again'
          ) : (
            'Render for head tracking'
          )}
        </button>
        <Toggle checked={ht.loop} onChange={ht.setLoop} label="Loop" />
      </div>
      {whyNot && !busy && <div className="small muted">{whyNot}</div>}
      {ht.phase === 'rendering' && <MixTaskProgress mix={ht.mix} what={`${nTracks} track${nTracks === 1 ? '' : 's'}, ${channelsOf(resultsOrder)} channels`} />}
      {ht.error && <div className="small text-err">{ht.error}</div>}
      {ht.headNote && <div className="small text-warn">{ht.headNote}</div>}
      {ht.cancelled && !busy && <div className="small text-warn">Mix cancelled.</div>}
      {r && (
        <div className="small muted">
          {showLetter ? `${r.letter}: ${r.simName} · ` : ''}
          {r.result.n_sources} source{r.result.n_sources === 1 ? '' : 's'} at {receiverName(r.receiverId)} · {fmtDuration(r.result.duration_s)} · order {r.mixOrder}, {channelsOf(r.mixOrder)} ch, {r.wavFs} Hz · {fmtNum(r.bytes / 1e6, 0)} MB
        </div>
      )}
      {r && r.mixOrder > 1 && (
        <label className="row gap small" title="Play the mix at a lower order (its first channels): fewer convolvers, a lighter load on the audio thread">
          <span className="muted">Play at order</span>
          <select value={r.order} disabled={busy} onChange={(e) => void ht.playAtOrder(Number(e.target.value))} aria-label="Listening order">
            {Array.from({ length: r.mixOrder }, (_, k) => k + 1).map((o) => (
              <option key={o} value={o}>
                {o} ({channelsOf(o)} ch)
              </option>
            ))}
          </select>
        </label>
      )}
      {r && r.load !== null && (
        <div className={`small ${r.load > HEAVY_LOAD ? 'text-warn' : 'muted'}`}>
          Audio load in this browser: {fmtNum(100 * r.load, 0)} % of real time ({nCh} convolvers)
          {r.load > HEAVY_LOAD ? ': playback may stutter. Listen at a lower order, or close other tabs.' : '.'}
        </div>
      )}
      {r && r.rotation === 'gains' && (
        <div className="small text-warn">This page cannot load an AudioWorklet (open the app at its local address): the field turns with one gain node per matrix entry, which loads the audio thread far more at high orders.</div>
      )}
      {r && r.wavFs !== r.playFs && <div className="small text-warn">The mix is at {r.wavFs} Hz: the browser resamples it to {r.playFs} Hz (the decoder's rate).</div>}
      {r && r.bytes > BIG_WAV_BYTES && <div className="small text-warn">Large mix ({fmtNum(r.bytes / 1e6, 0)} MB): the browser holds it twice in memory while loading.</div>}
      {stale && <div className="small text-warn">The mix, receiver or simulation changed since this render: render again to hear it.</div>}
      {r && (
        <div className="small ht-credits">
          {r.result.credits.length > 0 && (
            <ul className="motion-credits muted">
              {r.result.credits.map((c, i) => (
                <li key={i}>{c}</li>
              ))}
            </ul>
          )}
          <div className="row gap">
            <a href={r.result.credits_url} target="_blank" rel="noreferrer">
              Credits
            </a>
            <a href={r.result.url} download>
              Download {channelsOf(r.mixOrder)}-ch WAV
            </a>
          </div>
        </div>
      )}
      <label className="gain-slider">
        <span className="small muted">Level</span>
        <input type="range" min={-30} max={12} step={0.5} value={ht.gainDb} onChange={(e) => ht.setGainDb(Number(e.target.value))} onDoubleClick={() => ht.setGainDb(-6)} title="Playback level (double-click: −6 dB)" />
        <span className="small mono gain-value">
          {ht.gainDb > 0 ? '+' : ''}
          {ht.gainDb.toFixed(1)} dB
        </span>
      </label>
      {peak && (
        <div className={`small mono ${clip ? 'text-err' : 'muted'}`}>
          peak L {fmtNum(20 * Math.log10(Math.max(peak[0], 1e-6)), 1)} · R {fmtNum(20 * Math.log10(Math.max(peak[1], 1e-6)), 1)} dBFS{clip ? ' · clipping: lower the level' : ''}
        </div>
      )}
      <div className="notice notice-info small ht-note">
        <div>
          <b>{ordinal(order)}-order ambisonics</b>: the direct sound&apos;s interaural cues (ILD/ITD) are less exact than in <b>Fixed head</b>, which plays the exact binaural IR. Higher orders follow the head up to higher frequencies (the order is a simulation setting).
        </div>
        <details>
          <summary>Measured</summary>
          The field is rotated by the inverse of the head, then decoded to binaural in the browser ({nCh} convolvers). Against the direct binaural synthesis (CR2, 2nd order): early and late levels within ±1 dB per octave; direct sound ILD up to +4 dB too large around 1–2 kHz for lateral sources, ITD below 1 kHz about halved. Spherical head model at 45°, level difference between the ears in the 0.8–1.6 kHz octave: 0.55 dB off at order 2, 0.42 at order 3, 0.33 at order 4, 0.26 at order 5. Above about 1.6 kHz every order drifts from the head.
        </details>
      </div>
    </div>
  );
}
