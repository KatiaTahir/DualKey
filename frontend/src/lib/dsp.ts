// Live voice features computed in the browser: FFT -> mel spectrogram -> MFCC (DCT) -> a live voiceprint sketch.
// 25 ms Hann window, 10 ms hop, 512-point FFT, 64 mel bands (to match the server's spectrogram), 20 MFCCs.
// Measured cost (Node 24, this laptop): 0.07 ms per 10 ms frame, 0.13 ms per voiceprint, so it runs on the main thread (no worker needed).

export const N_FFT = 512, N_MELS = 64, N_MFCC = 20, VP_DIMS = 192;

export class Features {
  readonly win: number; readonly hop: number;
  private hann: Float32Array; private re = new Float32Array(N_FFT); private im = new Float32Array(N_FFT);
  private bank: { lo: number; mid: number; hi: number }[] = [];
  private dct: Float32Array; private buf: Float32Array; private fill = 0;
  private sum = new Float64Array(N_MFCC); private sq = new Float64Array(N_MFCC); private n = 0;
  private proj: Float32Array;
  peak = 1e-6;

  constructor(public sr: number) {
    this.win = Math.round(sr * .025); this.hop = Math.round(sr * .01);
    this.hann = Float32Array.from({ length: this.win }, (_, i) => .5 - .5 * Math.cos((2 * Math.PI * i) / (this.win - 1)));
    this.buf = new Float32Array(this.win + this.hop * 64);
    const mel = (f: number) => 2595 * Math.log10(1 + f / 700), hz = (m: number) => 700 * (10 ** (m / 2595) - 1);
    const top = mel(Math.min(8000, sr / 2)), pts = Array.from({ length: N_MELS + 2 }, (_, i) => Math.floor(((N_FFT + 1) * hz((top * i) / (N_MELS + 1))) / sr));
    for (let m = 0; m < N_MELS; m++) this.bank.push({ lo: pts[m], mid: Math.max(pts[m + 1], pts[m] + 1), hi: Math.max(pts[m + 2], pts[m + 1] + 2) });
    this.dct = new Float32Array(N_MFCC * N_MELS);
    for (let k = 0; k < N_MFCC; k++) for (let m = 0; m < N_MELS; m++) this.dct[k * N_MELS + m] = Math.cos((Math.PI * k * (m + .5)) / N_MELS) * Math.sqrt((k ? 2 : 1) / N_MELS);
    // fixed pseudo-random projection for the live voiceprint sketch (seeded, so it is stable)
    let s = 1234567; const rnd = () => ((s = (s * 1103515245 + 12345) & 0x7fffffff) / 0x7fffffff) * 2 - 1;
    this.proj = Float32Array.from({ length: VP_DIMS * N_MFCC * 2 }, rnd);
  }

  reset() { this.fill = 0; this.sum.fill(0); this.sq.fill(0); this.n = 0; this.peak = 1e-6; }

  /** Push raw samples; calls onFrame(melDb 0..1[64], mfcc[20]) for every 10 ms frame. */
  push(x: Float32Array, onFrame: (mel: Float32Array, mfcc: Float32Array) => void) {
    let off = 0;
    while (off < x.length) {
      const take = Math.min(x.length - off, this.buf.length - this.fill);
      this.buf.set(x.subarray(off, off + take), this.fill); this.fill += take; off += take;
      let start = 0;
      while (this.fill - start >= this.win) { const r = this.frame(this.buf.subarray(start, start + this.win)); onFrame(r[0], r[1]); start += this.hop; }
      if (start) { this.buf.copyWithin(0, start, this.fill); this.fill -= start; }
    }
  }

  private frame(x: Float32Array): [Float32Array, Float32Array] {
    const re = this.re, im = this.im; re.fill(0); im.fill(0);
    for (let i = 0; i < this.win; i++) re[i] = x[i] * this.hann[i];
    fft(re, im);
    const mel = new Float32Array(N_MELS), logm = new Float32Array(N_MELS);
    for (let m = 0; m < N_MELS; m++) {
      const { lo, mid, hi } = this.bank[m]; let e = 0;
      for (let k = lo; k < hi && k <= N_FFT / 2; k++) { const w = k < mid ? (k - lo) / (mid - lo) : (hi - k) / (hi - mid); e += w * (re[k] * re[k] + im[k] * im[k]); }
      logm[m] = Math.log(e + 1e-10);
      if (e > this.peak) this.peak = e; else this.peak *= .99995;
      const db = 10 * Math.log10((e + 1e-12) / this.peak); // dB relative to the running peak, like the server (ref=max)
      mel[m] = Math.max(0, Math.min(1, (db + 70) / 70)); // 70 dB display range for contrast
    }
    const c = new Float32Array(N_MFCC);
    for (let k = 0; k < N_MFCC; k++) { let v = 0; for (let m = 0; m < N_MELS; m++) v += this.dct[k * N_MELS + m] * logm[m]; c[k] = v; }
    // accumulate voiced frames only, for the live voiceprint sketch
    if (mel.reduce((a, b) => a + b, 0) / N_MELS > .45) { for (let k = 0; k < N_MFCC; k++) { this.sum[k] += c[k]; this.sq[k] += c[k] * c[k]; } this.n++; }
    return [mel, c];
  }

  get voicedFrames() { return this.n; }

  /** 192-value live sketch from MFCC mean+std through a fixed projection (an illustration, not the real ECAPA embedding). */
  voiceprint(): Float32Array {
    const out = new Float32Array(VP_DIMS); if (!this.n) return out;
    const f = new Float32Array(N_MFCC * 2);
    for (let k = 0; k < N_MFCC; k++) { const m = this.sum[k] / this.n; f[k] = m / 20; f[N_MFCC + k] = Math.sqrt(Math.max(0, this.sq[k] / this.n - m * m)) / 10; }
    let mx = 1e-6;
    for (let d = 0; d < VP_DIMS; d++) { let v = 0; for (let j = 0; j < f.length; j++) v += this.proj[d * f.length + j] * f[j]; out[d] = v; mx = Math.max(mx, Math.abs(v)); }
    for (let d = 0; d < VP_DIMS; d++) out[d] /= mx;
    return out;
  }
}

/** In-place iterative radix-2 FFT. */
export function fft(re: Float32Array, im: Float32Array) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1; for (; j & bit; bit >>= 1) j ^= bit; j ^= bit;
    if (i < j) { [re[i], re[j]] = [re[j], re[i]]; [im[i], im[j]] = [im[j], im[i]]; }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const a = (-2 * Math.PI) / len, wr = Math.cos(a), wi = Math.sin(a);
    for (let i = 0; i < n; i += len) {
      let cr = 1, ci = 0;
      for (let j = 0; j < len / 2; j++) {
        const ur = re[i + j], ui = im[i + j], k = i + j + len / 2;
        const vr = re[k] * cr - im[k] * ci, vi = re[k] * ci + im[k] * cr;
        re[i + j] = ur + vr; im[i + j] = ui + vi; re[k] = ur - vr; im[k] = ui - vi;
        const t = cr * wr - ci * wi; ci = cr * wi + ci * wr; cr = t;
      }
    }
  }
}

/** 16-bit PCM mono WAV at 16 kHz (resampled linearly if the context ran at another rate). */
export function encodeWav(x: Float32Array, sr: number, target = 16000): Blob {
  let s = x;
  if (sr !== target) {
    const n = Math.floor((x.length * target) / sr); s = new Float32Array(n);
    for (let i = 0; i < n; i++) { const p = (i * sr) / target, i0 = Math.floor(p), f = p - i0; s[i] = x[i0] * (1 - f) + (x[i0 + 1] ?? x[i0]) * f; }
  }
  const b = new ArrayBuffer(44 + s.length * 2), v = new DataView(b), w = (o: number, t: string) => { for (let i = 0; i < t.length; i++) v.setUint8(o + i, t.charCodeAt(i)); };
  w(0, "RIFF"); v.setUint32(4, 36 + s.length * 2, true); w(8, "WAVEfmt "); v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
  v.setUint32(24, target, true); v.setUint32(28, target * 2, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true); w(36, "data"); v.setUint32(40, s.length * 2, true);
  for (let i = 0; i < s.length; i++) v.setInt16(44 + i * 2, Math.max(-1, Math.min(1, s[i])) * 0x7fff, true);
  return new Blob([b], { type: "audio/wav" });
}
