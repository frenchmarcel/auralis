import type { AmbisonicDecoder } from '../api';
import { channelGroups, channelsOf, degreesOf, headRotationMatrix } from './ambiRotation';
import { ROTATION_WORKLET, ROTATION_WORKLET_SOURCE } from './ambiWorklet';
import { dbToGain } from './engine';

/** Time constant of the rotation gains (s): smooth enough to avoid zipper noise while turning. */
const ROTATION_TAU_S = 0.02;

/** The entries a rotation can make non-zero: it never mixes degrees (order 2: 1 + 3x3 + 5x5 = 35). */
export function rotationEntries(order: number): [number, number][] {
  const nCh = channelsOf(order);
  const deg = degreesOf(nCh);
  const out: [number, number][] = [];
  for (let i = 0; i < nCh; i++) for (let j = 0; j < nCh; j++) if (deg[i] === deg[j]) out.push([i, j]);
  return out;
}

let workletUrl: string | null = null;

/**
 * Head-tracked binaural playback of an ambisonic signal of order 1-5 (ACN/SN3D, world axes):
 * source -> rotation (field turned by the inverse of the head) -> one convolver per channel
 * (decoder FIRs, one stereo pair per channel) -> sum -> master -> output.
 * Browsers cap buffers, splitters and node ports at 32 channels: the signal comes as groups of
 * whole degrees (two at order 5), one buffer and source node each, started together.
 * The rotation is an AudioWorklet. Where the context has none (a page that is not a secure
 * context), it falls back to GainNodes with a warning: they load the audio thread far more at
 * high orders.
 */
export class AmbiHeadPlayer {
  readonly ctx: BaseAudioContext;
  readonly order: number;
  readonly nCh: number;
  readonly groups: [number, number][];
  readonly entries: [number, number][];
  /** 'worklet', or 'gains' when the context cannot load an AudioWorklet. */
  readonly rotation: 'worklet' | 'gains';
  private inputs: AudioNode[];
  private worklet: AudioWorkletNode | null = null;
  private splitters: ChannelSplitterNode[];
  private gains = new Map<string, GainNode>();
  private convs: ConvolverNode[] = [];
  private sum: GainNode;
  private master: GainNode;
  private meters: AnalyserNode[];
  private meterBuf: Float32Array<ArrayBuffer>;
  private buffers: AudioBuffer[] = [];
  private nodes: AudioBufferSourceNode[] = [];
  private matrix: Float64Array;
  private gainDb = 0;
  private loop = true;
  private playing = false;
  private startedAt = 0;
  onPlayingChange?: (playing: boolean) => void;

  /**
   * An AudioContext at `sampleRate` (or the given context, e.g. an OfflineAudioContext), the
   * rotation worklet loaded in it, the head looking along (yaw, pitch).
   */
  static async create(sampleRate: number, order = 2, context?: BaseAudioContext, yawDeg = 0, pitchDeg = 0): Promise<AmbiHeadPlayer> {
    let ctx: BaseAudioContext;
    if (context) ctx = context;
    else {
      try {
        ctx = new AudioContext({ sampleRate, latencyHint: 'interactive' });
      } catch {
        ctx = new AudioContext({ latencyHint: 'interactive' });
      }
    }
    let worklet = false;
    try {
      if (!ctx.audioWorklet) throw new Error('no AudioWorklet in this context');
      workletUrl ??= URL.createObjectURL(new Blob([ROTATION_WORKLET_SOURCE], { type: 'text/javascript' }));
      await ctx.audioWorklet.addModule(workletUrl);
      worklet = true;
    } catch (e) {
      console.warn(`[Auralis] head tracking: the field is rotated by ${rotationEntries(order).length} GainNodes instead of an AudioWorklet (${String(e)}); heavier on the audio thread at high orders.`);
    }
    return new AmbiHeadPlayer(ctx, order, worklet, yawDeg, pitchDeg);
  }

  private constructor(ctx: BaseAudioContext, order: number, worklet: boolean, yawDeg: number, pitchDeg: number) {
    this.ctx = ctx;
    this.order = order;
    this.nCh = channelsOf(order);
    this.groups = channelGroups(this.nCh);
    this.entries = rotationEntries(order);
    this.rotation = worklet ? 'worklet' : 'gains';
    this.matrix = headRotationMatrix(yawDeg, pitchDeg, order);
    this.splitters = this.groups.map(([, count]) => ctx.createChannelSplitter(count));
    this.sum = new GainNode(ctx, { channelCount: 2, channelCountMode: 'explicit', channelInterpretation: 'speakers' });
    this.master = new GainNode(ctx, { gain: 0 });
    this.sum.connect(this.master);
    this.master.connect(ctx.destination);
    const split2 = ctx.createChannelSplitter(2);
    this.master.connect(split2);
    this.meters = [0, 1].map((e) => {
      const a = new AnalyserNode(ctx, { fftSize: 2048 });
      split2.connect(a, e);
      return a;
    });
    this.meterBuf = new Float32Array(2048);
    if (worklet) {
      const node = new AudioWorkletNode(ctx, ROTATION_WORKLET, {
        numberOfInputs: this.groups.length,
        numberOfOutputs: this.groups.length,
        outputChannelCount: this.groups.map(([, count]) => count),
        channelCountMode: 'max',
        channelInterpretation: 'discrete',
        processorOptions: { groups: this.groups, entries: this.entries, values: this.entryValues(), tau: ROTATION_TAU_S },
      });
      this.groups.forEach((_g, k) => node.connect(this.splitters[k], k));
      this.worklet = node;
      this.inputs = this.groups.map(() => node);
    } else {
      // sources -> splitters -> one GainNode per entry -> convolvers (connected in setDecoder)
      this.inputs = this.splitters;
      for (const [i, j] of this.entries) {
        const g = new GainNode(ctx, { gain: this.matrix[i * this.nCh + j] });
        const [s, out] = this.splitterOf(j);
        s.connect(g, out);
        this.gains.set(`${i},${j}`, g);
      }
    }
  }

  /** The splitter carrying channel c, and its output index there. */
  private splitterOf(c: number): [ChannelSplitterNode, number] {
    const k = this.groups.findIndex(([first, count]) => c >= first && c < first + count);
    return [this.splitters[k], c - this.groups[k][0]];
  }

  private entryValues(): number[] {
    return this.entries.map(([i, j]) => this.matrix[i * this.nCh + j]);
  }

  get sampleRate(): number {
    return this.ctx.sampleRate;
  }

  /** One convolver per ambisonic channel; its stereo IR is the channel's pair of decoder FIRs. */
  setDecoder(dec: AmbisonicDecoder): void {
    if (dec.fs !== this.ctx.sampleRate) throw new Error(`decoder at ${dec.fs} Hz for an audio context at ${this.ctx.sampleRate} Hz`);
    if (dec.filters.length !== this.nCh) throw new Error(`decoder has ${dec.filters.length} channels, expected ${this.nCh} (order ${this.order})`);
    for (const c of this.convs) c.disconnect();
    this.convs = dec.filters.map((pair) => {
      const ir = new AudioBuffer({ numberOfChannels: 2, length: dec.n_taps, sampleRate: this.ctx.sampleRate });
      ir.copyToChannel(Float32Array.from(pair[0]), 0);
      ir.copyToChannel(Float32Array.from(pair[1]), 1);
      const conv = new ConvolverNode(this.ctx, { buffer: ir, disableNormalization: true });
      conv.connect(this.sum);
      return conv;
    });
    if (this.worklet) {
      for (let c = 0; c < this.nCh; c++) {
        const [s, out] = this.splitterOf(c);
        s.connect(this.convs[c], out);
      }
      return;
    }
    for (const [i, j] of this.entries) {
      const g = this.gains.get(`${i},${j}`)!;
      g.disconnect();
      g.connect(this.convs[i]);
    }
  }

  /** The mix as its channel groups (decodeWavGroups with this.groups). */
  setBuffers(bufs: AudioBuffer[]): void {
    if (bufs.length !== this.groups.length || bufs.some((b, k) => b.numberOfChannels !== this.groups[k][1]))
      throw new Error(
        `the mix has ${bufs.map((b) => b.numberOfChannels).join(' + ')} channels, expected ${this.groups.map((g) => g[1]).join(' + ')} (order ${this.order})`,
      );
    if (bufs.some((b) => b.length !== bufs[0].length)) throw new Error('the channel groups of the mix differ in length');
    const wasPlaying = this.playing;
    this.stopNodes(this.ctx.currentTime);
    this.buffers = bufs;
    if (wasPlaying) this.startNodes(this.ctx.currentTime + 0.02, 0);
  }

  get duration(): number {
    return this.buffers[0]?.duration ?? 0;
  }

  /** Head looking along azimuth yaw (CCW from +X) and elevation pitch (+ up), degrees. */
  setOrientation(yawDeg: number, pitchDeg: number, immediate = false): void {
    this.matrix = headRotationMatrix(yawDeg, pitchDeg, this.order);
    const jump = immediate || !this.playing;
    if (this.worklet) {
      this.worklet.port.postMessage({ values: this.entryValues(), immediate: jump });
      return;
    }
    const now = this.ctx.currentTime;
    for (const [i, j] of this.entries) {
      const p = this.gains.get(`${i},${j}`)!.gain;
      const v = this.matrix[i * this.nCh + j];
      p.cancelScheduledValues(now);
      if (jump) p.setValueAtTime(v, now);
      else p.setTargetAtTime(v, now, ROTATION_TAU_S);
    }
  }

  /** The n_ch x n_ch matrix last requested (row-major). */
  targetMatrix(): Float64Array {
    return this.matrix;
  }

  setGain(db: number): void {
    this.gainDb = db;
    if (this.playing) this.master.gain.setTargetAtTime(dbToGain(db), this.ctx.currentTime, 0.015);
  }

  setLoop(loop: boolean): void {
    this.loop = loop;
    for (const n of this.nodes) n.loop = loop;
  }

  isPlaying(): boolean {
    return this.playing;
  }

  /** Playback position (s) within the mix. */
  position(): number {
    if (!this.playing || !this.buffers.length) return 0;
    const t = Math.max(0, this.ctx.currentTime - this.startedAt);
    return this.loop ? t % this.duration : Math.min(t, this.duration);
  }

  /** Peak of the output over the last ~43 ms, per ear (linear). */
  peaks(): [number, number] {
    return this.meters.map((a) => {
      a.getFloatTimeDomainData(this.meterBuf);
      let m = 0;
      for (let k = 0; k < this.meterBuf.length; k++) m = Math.max(m, Math.abs(this.meterBuf[k]));
      return m;
    }) as [number, number];
  }

  async play(): Promise<void> {
    if (!this.buffers.length) throw new Error('no ambisonic mix loaded');
    if (!this.convs.length) throw new Error('no binaural decoder loaded');
    if (this.ctx instanceof AudioContext) await this.ctx.resume();
    const now = this.ctx.currentTime;
    this.stopNodes(now);
    const t0 = now + 0.05;
    this.startNodes(t0, 0);
    this.master.gain.cancelScheduledValues(now);
    this.master.gain.setValueAtTime(0, now);
    this.master.gain.linearRampToValueAtTime(dbToGain(this.gainDb), t0 + 0.02);
    this.setPlaying(true);
  }

  stop(): void {
    const now = this.ctx.currentTime;
    this.master.gain.cancelScheduledValues(now);
    this.master.gain.setValueAtTime(this.master.gain.value, now);
    this.master.gain.linearRampToValueAtTime(0, now + 0.03);
    this.stopNodes(now + 0.04);
    this.setPlaying(false);
  }

  async close(): Promise<void> {
    this.stopNodes(0);
    this.setPlaying(false);
    try {
      if (this.ctx instanceof AudioContext) await this.ctx.close();
    } catch {
      /* already closed */
    }
  }

  /** One source node per channel group, all started at the same sample. */
  private startNodes(when: number, offset: number): void {
    if (!this.buffers.length) return;
    const nodes = this.buffers.map((buffer, k) => {
      const node = new AudioBufferSourceNode(this.ctx, { buffer, loop: this.loop });
      if (this.worklet) node.connect(this.worklet, 0, k);
      else node.connect(this.inputs[k]);
      return node;
    });
    nodes[0].onended = () => {
      if (this.nodes === nodes) {
        this.nodes = [];
        this.setPlaying(false);
      }
    };
    for (const n of nodes) n.start(when, offset);
    this.nodes = nodes;
    this.startedAt = when - offset;
  }

  private stopNodes(when: number): void {
    const nodes = this.nodes;
    if (!nodes.length) return;
    this.nodes = [];
    for (const n of nodes) {
      try {
        n.stop(when);
      } catch {
        /* not started */
      }
    }
  }

  private setPlaying(p: boolean): void {
    if (p === this.playing) return;
    this.playing = p;
    this.onPlayingChange?.(p);
  }
}

/**
 * Share of real time this browser takes to render the player at the decoder's order: an offline
 * render of `seconds` of noise through the same graph. Above about 0.7, the real-time audio
 * thread may not keep up and playback stutters.
 */
export async function measureLoad(dec: AmbisonicDecoder, seconds = 1): Promise<number> {
  const n = Math.round(seconds * dec.fs);
  const ctx = new OfflineAudioContext(2, n, dec.fs);
  const player = await AmbiHeadPlayer.create(dec.fs, dec.order, ctx, 30, 10);
  player.setDecoder(dec);
  player.setBuffers(
    player.groups.map(([, count]) => {
      const b = new AudioBuffer({ numberOfChannels: count, length: n, sampleRate: dec.fs });
      for (let c = 0; c < count; c++) {
        const d = b.getChannelData(c);
        for (let k = 0; k < n; k++) d[k] = (Math.random() - 0.5) * 0.01;
      }
      return b;
    }),
  );
  await player.play();
  const t0 = performance.now();
  await ctx.startRendering();
  return (performance.now() - t0) / 1000 / seconds;
}
