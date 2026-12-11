/** Name the rotation processor registers under. */
export const ROTATION_WORKLET = 'auralis-ambi-rotation';

/**
 * The rotation as one AudioWorklet: out_i = sum_j g_ij in_j over the entries of the diagonal
 * blocks, each gain gliding to its target as setTargetAtTime does (one pole, time constant tau).
 * One input and one output per channel group. From order 4 up, hundreds of automated GainNodes
 * cost more than the convolvers. This costs a few multiply-adds per sample and entry.
 */
export const ROTATION_WORKLET_SOURCE = `
class AmbiRotation extends AudioWorkletProcessor {
  constructor(options) {
    super();
    const o = options.processorOptions;
    this.groups = o.groups;
    this.ei = Int32Array.from(o.entries.map((e) => e[0]));
    this.ej = Int32Array.from(o.entries.map((e) => e[1]));
    this.g = Float64Array.from(o.values);
    this.t = Float64Array.from(o.values);
    this.a = Math.exp(-1 / (o.tau * sampleRate));
    this.settled = true;
    this.where = [];
    o.groups.forEach(([first, count], k) => { for (let c = 0; c < count; c++) this.where[first + c] = [k, c]; });
    this.port.onmessage = (e) => {
      this.t.set(e.data.values);
      if (e.data.immediate) this.g.set(e.data.values);
      this.settled = !!e.data.immediate;
    };
  }
  process(inputs, outputs) {
    const n = outputs[0][0].length;
    const ins = this.where.map(([k, c]) => (inputs[k] && inputs[k][c]) || null);
    const outs = this.where.map(([k, c]) => outputs[k][c]);
    const { ei, ej, g, t, a } = this;
    if (this.settled) {
      for (let e = 0; e < ei.length; e++) {
        const x = ins[ej[e]], y = outs[ei[e]], v = g[e];
        if (!x || v === 0) continue;
        for (let s = 0; s < n; s++) y[s] += v * x[s];
      }
      return true;
    }
    let left = 0;
    for (let e = 0; e < ei.length; e++) {
      const x = ins[ej[e]], y = outs[ei[e]], target = t[e];
      let v = g[e];
      if (x) for (let s = 0; s < n; s++) { v = target + (v - target) * a; y[s] += v * x[s]; }
      else for (let s = 0; s < n; s++) v = target + (v - target) * a;
      g[e] = v;
      left = Math.max(left, Math.abs(v - target));
    }
    if (left < 1e-7) { g.set(t); this.settled = true; }
    return true;
  }
}
registerProcessor('${ROTATION_WORKLET}', AmbiRotation);
`;
