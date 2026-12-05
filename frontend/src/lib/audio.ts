// Microphone capture through an AudioWorklet (raw samples, no playback). One instance lives for the whole voice step.
import { openMic } from "./camera";

const WORKLET = `class C extends AudioWorkletProcessor{process(i){const c=i[0]&&i[0][0];if(c)this.port.postMessage(c.slice(0));return true}}registerProcessor('dk-cap',C)`;

export class Mic {
  ctx!: AudioContext; sr = 16000; stream!: MediaStream; private node?: AudioWorkletNode;
  recording = false; private chunks: Float32Array[] = []; private total = 0;
  onSamples: (x: Float32Array) => void = () => {};
  level = 0;

  async open() {
    this.stream = await openMic();
    try { this.ctx = new AudioContext({ sampleRate: 16000 }); } catch { this.ctx = new AudioContext(); }
    await this.ctx.resume(); this.sr = this.ctx.sampleRate;
    const src = this.ctx.createMediaStreamSource(this.stream);
    await this.ctx.audioWorklet.addModule(URL.createObjectURL(new Blob([WORKLET], { type: "text/javascript" })));
    this.node = new AudioWorkletNode(this.ctx, "dk-cap");
    const zero = this.ctx.createGain(); zero.gain.value = 0; // must be connected to run, must not play back
    src.connect(this.node); this.node.connect(zero); zero.connect(this.ctx.destination);
    this.node.port.onmessage = e => {
      const b = e.data as Float32Array; let s = 0; for (let i = 0; i < b.length; i++) s += b[i] * b[i];
      this.level = Math.max(Math.sqrt(s / b.length), this.level * .9);
      if (this.recording) { this.chunks.push(b); this.total += b.length; }
      this.onSamples(b);
    };
  }
  start() { this.chunks = []; this.total = 0; this.recording = true; }
  get seconds() { return this.total / this.sr; }
  stop(): Float32Array {
    this.recording = false; const out = new Float32Array(this.total); let o = 0;
    for (const c of this.chunks) { out.set(c, o); o += c.length; }
    this.chunks = []; return out;
  }
  close() { try { this.node?.disconnect(); this.ctx?.close(); } catch { /* closed */ } this.stream?.getTracks().forEach(t => t.stop()); }
}
