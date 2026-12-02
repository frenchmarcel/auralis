export interface WavInfo {
  sampleRate: number;
  channels: number;
  frames: number;
  /** 1 = integer PCM, 3 = IEEE float. */
  format: number;
  bits: number;
  dataOffset: number;
}

/** Header of a RIFF/WAVE file (PCM 16/24/32 bit, float 32/64, plain or WAVE_FORMAT_EXTENSIBLE). */
export function parseWavHeader(buf: ArrayBuffer): WavInfo {
  const v = new DataView(buf);
  const tag = (o: number) => String.fromCharCode(v.getUint8(o), v.getUint8(o + 1), v.getUint8(o + 2), v.getUint8(o + 3));
  if (buf.byteLength < 12 || tag(0) !== 'RIFF' || tag(8) !== 'WAVE') throw new Error('not a WAV file');
  let o = 12;
  let fmt: Omit<WavInfo, 'frames' | 'dataOffset'> | null = null;
  while (o + 8 <= buf.byteLength) {
    const id = tag(o);
    const size = v.getUint32(o + 4, true);
    const body = o + 8;
    if (id === 'fmt ') {
      let format = v.getUint16(body, true);
      const channels = v.getUint16(body + 2, true);
      const sampleRate = v.getUint32(body + 4, true);
      const bits = v.getUint16(body + 14, true);
      if (format === 0xfffe && size >= 26) format = v.getUint16(body + 24, true);
      fmt = { format, channels, sampleRate, bits };
    } else if (id === 'data') {
      if (!fmt) throw new Error('WAV: data chunk before fmt chunk');
      const bytes = Math.min(size, buf.byteLength - body);
      const frames = Math.floor(bytes / (fmt.channels * (fmt.bits / 8)));
      return { ...fmt, frames, dataOffset: body };
    }
    o = body + size + (size % 2);
  }
  throw new Error('WAV: no data chunk');
}

/** Reader of one sample at a byte offset of the data chunk. */
function sampleReader(v: DataView, format: number, bits: number): (o: number) => number {
  if (format === 3 && bits === 32) return (o) => v.getFloat32(o, true);
  if (format === 3 && bits === 64) return (o) => v.getFloat64(o, true);
  if (format === 1 && bits === 16) return (o) => v.getInt16(o, true) / 32768;
  if (format === 1 && bits === 24) return (o) => (v.getUint8(o) | (v.getUint8(o + 1) << 8) | (v.getInt8(o + 2) << 16)) / 8388608;
  if (format === 1 && bits === 32) return (o) => v.getInt32(o, true) / 2147483648;
  throw new Error(`WAV: unsupported sample format ${format}/${bits} bit`);
}

/**
 * Decode a WAV into AudioBuffers at the file's own rate, one per [first channel, count] group,
 * without the browser's decoder (which resamples to the context rate, may refuse 9 channels
 * and cannot hold more than 32). Default: one buffer with every channel.
 */
export function decodeWavGroups(buf: ArrayBuffer, groups?: [number, number][]): AudioBuffer[] {
  const info = parseWavHeader(buf);
  const { channels: nc, frames, format, bits, dataOffset } = info;
  if (!nc || !frames) throw new Error('WAV: empty');
  const parts = groups ?? [[0, nc]];
  if (parts.some(([first, count]) => first < 0 || count < 1 || first + count > nc)) throw new Error(`WAV: ${nc} channels, not the expected ${parts.map((g) => g[1]).join(' + ')}`);
  const v = new DataView(buf);
  const read = sampleReader(v, format, bits);
  const bps = bits / 8;
  const stride = nc * bps;
  return parts.map(([first, count]) => {
    const out = new AudioBuffer({ numberOfChannels: count, length: frames, sampleRate: info.sampleRate });
    for (let k = 0; k < count; k++) {
      const ch = out.getChannelData(k);
      let o = dataOffset + (first + k) * bps;
      for (let n = 0; n < frames; n++, o += stride) ch[n] = read(o);
    }
    return out;
  });
}
