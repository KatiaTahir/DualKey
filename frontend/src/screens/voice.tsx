// Step 2: voice. Live pipeline: raw waveform -> scrolling spectrogram -> MFCC bars -> voiceprint,
// computed in the browser, then morphed into the server's real values once it answers.
import { Fragment } from "preact";
import { useEffect, useRef, useState } from "preact/hooks";
import { api, ApiError, decodeSpec, type Challenge, type Decision, type FaceResult, type Mode, type VoiceResult } from "../lib/api";
import { Mic } from "../lib/audio";
import { Features, encodeWav, N_MELS, N_MFCC, VP_DIMS } from "../lib/dsp";
import { caption, T, reduced } from "../lib/demo";
import { Steps } from "./common";

const WORD = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"];
type Phase = "init" | "count" | "rec" | "send" | "shown";
interface Props { ch: Challenge; mode: Mode; face: FaceResult; onDecision: (d: Decision) => void; onError: (e: unknown) => void; onCancel: () => void }

// violet -> cyan -> white heat map
const LUT = (() => {
  const stops = [[5, 7, 15], [40, 20, 90], [155, 107, 255], [56, 214, 232], [234, 250, 255]], out = new Uint8ClampedArray(256 * 3);
  for (let i = 0; i < 256; i++) { const t = (i / 255) * (stops.length - 1), k = Math.min(stops.length - 2, Math.floor(t)), f = t - k;
    for (let c = 0; c < 3; c++) out[i * 3 + c] = stops[k][c] + (stops[k + 1][c] - stops[k][c]) * f; }
  return out;
})();

export function VoiceStep({ ch, mode, face, onDecision, onError, onCancel }: Props) {
  const [pi, setPi] = useState(0);
  const [phase, setPhase] = useState<Phase>("init");
  const [count, setCount] = useState(3);
  const [hint, setHint] = useState<[string, string]>(["Starting the microphone…", ""]);
  const [lit, setLit] = useState(0);
  const [res, setRes] = useState<VoiceResult | null>(null);
  const [done, setDone] = useState(0);
  const [left, setLeft] = useState<number | null>(null);
  const cvs = useRef<(HTMLCanvasElement | null)[]>([]).current;
  const lvl = useRef<HTMLElement>(null), vpNums = useRef<HTMLElement>(null), recT = useRef<HTMLElement>(null);
  const total = ch.phrases.length;

  useEffect(() => {
    let alive = true, raf = 0;
    const mic = new Mic();
    let fx: Features, server: VoiceResult | null = null, morphT0 = 0, idx = 0, retries = 0;
    let noiseL: number[] = [], speech = 0, silence = 0, ph: Phase = "init", fr = 0, thr = .012;
    const setP = (p: Phase) => { ph = p; setPhase(p); };
    // live buffers
    const env = new Float32Array(400 * 2); // min/max history of the last 4 s (one bucket per 10 ms)
    let envHead = 0;
    const wave = new Float32Array(1024); let wHead = 0;
    const mf = new Float32Array(N_MFCC); let vp: Float32Array = new Float32Array(VP_DIMS); const vpShown = new Float32Array(VP_DIMS);
    const spec = document.createElement("canvas"); spec.width = 400; spec.height = N_MELS; const sg = spec.getContext("2d")!;
    sg.fillStyle = "#05070F"; sg.fillRect(0, 0, 400, N_MELS);
    const col = sg.createImageData(1, N_MELS);
    let srvSpec: HTMLCanvasElement | null = null;
    let bucketMin = 1, bucketMax = -1, bucketN = 0;

    const onFrame = (mel: Float32Array, c: Float32Array) => {
      for (let m = 0; m < N_MELS; m++) { const v = Math.round(mel[m] * 255), o = (N_MELS - 1 - m) * 4; col.data[o] = LUT[v * 3]; col.data[o + 1] = LUT[v * 3 + 1]; col.data[o + 2] = LUT[v * 3 + 2]; col.data[o + 3] = 255; }
      sg.drawImage(spec, -1, 0); sg.putImageData(col, 399, 0);
      for (let k = 0; k < N_MFCC; k++) mf[k] = mf[k] * .6 + c[k] * .4;
    };

    (async () => {
      try { await mic.open(); } catch (e) { if (alive) onError(e); return; }
      if (!alive) { mic.close(); return; }
      fx = new Features(mic.sr);
      mic.onSamples = x => {
        if (!alive) return;
        for (let i = 0; i < x.length; i++) { wave[wHead] = x[i]; wHead = (wHead + 1) % wave.length; const v = x[i]; if (v < bucketMin) bucketMin = v; if (v > bucketMax) bucketMax = v;
          if (++bucketN >= mic.sr / 100) { env[envHead * 2] = bucketMin; env[envHead * 2 + 1] = bucketMax; envHead = (envHead + 1) % 400; bucketMin = 1; bucketMax = -1; bucketN = 0; } }
        if (ph !== "send" && ph !== "shown") fx.push(x, onFrame);
        let s = 0; for (let i = 0; i < x.length; i++) s += x[i] * x[i]; const rms = Math.sqrt(s / x.length), dt = x.length / mic.sr;
        if (ph === "count") noiseL.push(rms);
        if (ph === "rec") {
          if (rms > thr) { speech += dt; silence = 0; } else silence += dt;
          const sec = mic.seconds;
          if ((speech > 1.3 && silence > .8 && sec > 1.8) || sec > 9.5) finish();
        }
      };
      caption("VOICE", "Read the digits aloud. They're random for every attempt, so a recording of you saying something else won't work.");
      countdown();
    })();

    function countdown() {
      server = null; setRes(null); setLit(0); fx?.reset(); vp = new Float32Array(VP_DIMS); speech = 0; silence = 0; noiseL = [];
      setP("count"); setHint(["Get ready to read the digits", "Recording starts in a moment"]);
      let n = 2; setCount(n);
      const tick = () => { if (!alive) return; n--; if (n > 0) { setCount(n); setTimeout(tick, T(500)); } else {
        // noise floor = 20th percentile of the countdown's chunk levels (robust if the user already talks)
        const q = noiseL.sort((a, b) => a - b)[Math.floor(noiseL.length * .2)] ?? 0; thr = Math.min(.03, Math.max(.006, q * 3));
        mic.start(); setP("rec"); setHint(["Speak now", "Read all six digits in your normal voice"]); } };
      setTimeout(tick, T(500));
    }

    async function finish() {
      if (ph !== "rec") return;
      const x = mic.stop(); setP("send");
      if (speech < .5) { setHint(["We couldn't hear you", "Speak a little louder, or check the microphone"]); setTimeout(() => alive && countdown(), T(1600)); return; }
      setHint(["Analysing your voice…", "Speech check · synthetic-voice check · voiceprint match"]);
      caption("SERVER", "The server turns the recording into a 192-number voiceprint (ECAPA-TDNN) and checks that you said the right digits.");
      try {
        const r = await api.voice(ch.token, encodeWav(x, mic.sr), idx);
        if (!alive) return;
        server = r; morphT0 = performance.now(); setRes(r); setP("shown");
        srvSpec = buildSpec(r);
        const pc = r.voice.phrase_check;
        if (r.decision) { setDone(d => d + 1); setHint([r.decision.granted ? "Voice analysed" : "Voice analysed", r.decision.reason]); setTimeout(() => alive && onDecision(r.decision!), T(1700)); return; }
        if (r.enroll?.retry_same_index || r.retry_same_index || (!r.decision && !r.enroll) || ((!pc.passed || !r.voice.synthetic.passed) && retries < 2)) { retries++; setHint([`Didn't catch the digits (heard "${r.voice.heard || "…"}")`, "Try this phrase again, a little slower"]); setTimeout(() => alive && countdown(), T(1600)); return; }
        if (r.enroll) {
          setDone(r.enroll.phrases_done);
          idx = r.enroll.phrases_done; retries = 0;
          if (idx < total) { setHint([`Phrase ${idx} of ${total} saved`, "Next phrase coming up"]); setTimeout(() => { if (!alive) return; setPi(idx); countdown(); }, T(1000)); }
        }
      } catch (e) { if (alive) onError(e instanceof ApiError ? e : e); }
    }
    const stopBtn = () => finish();
    (window as any).__dkStop = stopBtn;

    // expiry countdown (voice phase gets its own 90 s window, API.md)
    const exp = face.voice_expires_at ?? (ch.expires_at || 0);
    const expId = setInterval(() => { if (exp) setLeft(Math.max(0, Math.round(exp - Date.now() / 1000))); }, 500);

    const fit = (c: HTMLCanvasElement) => { const d = Math.min(devicePixelRatio || 1, 2), w = c.clientWidth, h = c.clientHeight;
      if (c.width !== Math.round(w * d) || c.height !== Math.round(h * d)) { c.width = Math.round(w * d); c.height = Math.round(h * d); }
      const g = c.getContext("2d")!; g.setTransform(d, 0, 0, d, 0, 0); return { g, w, h }; };

    const loop = (now: number) => {
      if (!alive) return; raf = requestAnimationFrame(loop); fr++;
      const k = server ? Math.min(1, (now - morphT0) / T(1100)) : 0, e = reduced() ? 1 : 1 - (1 - k) ** 3;
      if (lvl.current) lvl.current.style.transform = `scaleX(${Math.min(1, mic.level * 6)})`;
      if (recT.current) recT.current.textContent = ph === "rec" ? `${mic.seconds.toFixed(1)} s` : "";
      if (ph === "rec") setLit(Math.min(6, Math.floor(speech / .4)));
      // 1. waveform
      if (cvs[0]) {
        const { g, w, h } = fit(cvs[0]); g.clearRect(0, 0, w, h); const mid = h / 2;
        g.strokeStyle = "rgba(140,154,192,.18)"; g.beginPath(); g.moveTo(0, mid); g.lineTo(w, mid); g.stroke();
        g.fillStyle = "rgba(56,214,232,.85)";
        for (let i = 0; i < 400; i++) {
          const j = (envHead + i) % 400; let lo = env[j * 2], hi = env[j * 2 + 1];
          if (server) { const sw = server.voice.waveform, si = Math.floor(i * sw.points / 400); lo = lo + (sw.min[si] - lo) * e; hi = hi + (sw.max[si] - hi) * e; }
          const x = (i / 400) * w, y0 = mid - Math.min(1, hi * 1.6) * mid * .95, y1 = mid - Math.max(-1, lo * 1.6) * mid * .95;
          g.fillRect(x, y0, Math.max(1, w / 400 - .3), Math.max(1, y1 - y0));
        }
        if (!server) { g.strokeStyle = "rgba(234,240,255,.8)"; g.lineWidth = 1.2; g.beginPath();
          for (let i = 0; i < 1024; i += 4) { const v = wave[(wHead + i) % 1024], x = (i / 1024) * w, y = mid - v * mid * 1.8; i ? g.lineTo(x, y) : g.moveTo(x, y); } g.stroke(); }
      }
      // 2. spectrogram (live, cross-faded into the server's mel spectrogram)
      if (cvs[1]) {
        const { g, w, h } = fit(cvs[1]); g.imageSmoothingEnabled = true;
        g.globalAlpha = 1 - e * (srvSpec ? 1 : 0); g.drawImage(spec, 0, 0, w, h);
        if (srvSpec) { g.globalAlpha = e; g.drawImage(srvSpec, 0, 0, w, h); }
        g.globalAlpha = 1; g.fillStyle = "rgba(234,240,255,.55)"; g.font = "10px 'JetBrains Mono', monospace";
        g.fillText("8 kHz", 6, 12); g.fillText("0", 6, h - 6);
      }
      // 3. MFCC bars
      if (cvs[2]) {
        const { g, w, h } = fit(cvs[2]); g.clearRect(0, 0, w, h); const mid = h / 2, bw = w / N_MFCC;
        let srv: number[] | null = null;
        if (server) { const m = server.voice.mfcc.means; const mx = Math.max(...m.slice(1).map(Math.abs), 1e-6); srv = m.map((v, i) => Math.max(-1, Math.min(1, i ? v / mx : v / (Math.abs(v) + mx * 2)))); }
        for (let i = 0; i < N_MFCC; i++) {
          let v = Math.max(-1, Math.min(1, i ? mf[i] / 18 : (mf[0] + 40) / 120));
          if (srv) v = v + (srv[i] - v) * e;
          const bh = v * mid * .9, x = i * bw + bw * .18;
          const gr = g.createLinearGradient(0, mid - Math.abs(bh), 0, mid + Math.abs(bh)); gr.addColorStop(0, "#38D6E8"); gr.addColorStop(1, "#9B6BFF");
          g.fillStyle = gr; g.fillRect(x, bh > 0 ? mid - bh : mid, bw * .64, Math.max(1.5, Math.abs(bh)));
        }
        g.strokeStyle = "rgba(140,154,192,.3)"; g.beginPath(); g.moveTo(0, mid); g.lineTo(w, mid); g.stroke();
      }
      // 4. voiceprint: 192 dots on four rings, live sketch -> server ECAPA embedding
      if (cvs[3]) {
        const { g, w, h } = fit(cvs[3]); g.clearRect(0, 0, w, h);
        if (fx && ph === "rec" && fr % 6 === 0) vp = fx.voiceprint();
        const target = server ? Float32Array.from(server.voice.embedding_preview.values, v => v / 127) : vp;
        for (let i = 0; i < VP_DIMS; i++) vpShown[i] += (target[i] - vpShown[i]) * (server ? .08 : .12);
        const cx = w / 2, cy = h / 2, R = Math.min(w, h) * .44, rings = [24, 40, 56, 72];
        let n = 0;
        rings.forEach((cnt, ri) => {
          const r0 = R * (.34 + ri * .21);
          for (let j = 0; j < cnt; j++, n++) {
            const v = vpShown[n], a = (j / cnt) * Math.PI * 2 + ri * .3 + (reduced() ? 0 : now / 9000 * (ri % 2 ? -1 : 1)), rr = r0 + v * R * .07;
            g.fillStyle = v >= 0 ? `rgba(56,214,232,${.25 + Math.abs(v) * .75})` : `rgba(176,140,255,${.25 + Math.abs(v) * .75})`;
            const s = 1.4 + Math.abs(v) * 3.2; g.beginPath(); g.arc(cx + Math.cos(a) * rr, cy + Math.sin(a) * rr, s, 0, 7); g.fill();
          }
        });
        const glow = g.createRadialGradient(cx, cy, 0, cx, cy, R * .3); glow.addColorStop(0, server ? "rgba(61,220,151,.5)" : "rgba(155,107,255,.35)"); glow.addColorStop(1, "transparent");
        g.fillStyle = glow; g.beginPath(); g.arc(cx, cy, R * .3, 0, 7); g.fill();
        if (vpNums.current && fr % 6 === 0) vpNums.current.textContent = Array.from(vpShown.slice(0, 6), v => (v >= 0 ? "+" : "−") + Math.abs(v).toFixed(2)).join(" ") + " …";
      }
    };
    raf = requestAnimationFrame(loop);
    return () => { alive = false; cancelAnimationFrame(raf); clearInterval(expId); mic.close(); delete (window as any).__dkStop; };
  }, []);

  const digits = ch.phrases[pi].split(/\s+/);
  const pc = res?.voice.phrase_check;
  return (
    <div class="voice">
      <Steps at={1} mode={mode} />
      <div class="phrase swap" key={pi}>
        <small>{total > 1 ? `Phrase ${pi + 1} of ${total} · read these digits aloud` : "Read these digits aloud"}</small>
        <div class="words" aria-label={digits.map(d => WORD[+d] ?? d).join(" ")}>
          {digits.map((d, i) => <Fragment key={i}><b class={(phase === "rec" && i < lit) || phase === "shown" ? "lit" : ""}>{d}</b>{i < digits.length - 1 && <i>·</i>}</Fragment>)}
        </div>
      </div>
      {total > 1 && <div class="takes">{ch.phrases.map((_, i) => <i key={i} class={i < done ? "done" : i === pi ? "on" : ""} />)}<span>{done}/{total} saved</span></div>}

      <div class="pipeline" aria-label="Your voice, sound waves, frequencies, your unique voiceprint">
        <Panel title="Your voice" sub="raw waveform" foot="The microphone's signal: air pressure over time." cref={c => (cvs[0] = c)} />
        <Arrow />
        <Panel title="Sound waves" sub={res ? `server · ${res.voice.spectrogram.frames} frames` : "spectrogram · 64 bands"} foot="Split into pitches over time: bright = loud, high = treble." cref={c => (cvs[1] = c)} />
        <Arrow />
        <Panel title="Frequencies" sub={res ? "server MFCC means" : "20 MFCC bars"} foot="Summarised into 20 numbers that describe the shape of your voice." cref={c => (cvs[2] = c)} />
        <Arrow />
        <Panel title="Your unique voiceprint" sub={res ? "server · ECAPA 192-d" : "live sketch · 192-d"} foot={<span class="mono" ref={vpNums as any}>…</span>} cref={c => (cvs[3] = c)} />
      </div>

      <div class="vbar">
        {phase === "count" && <span class="recdot" style={{ color: "var(--warn)" }} key={count}>STARTS IN {count}</span>}
        {phase === "rec" && <span class="recdot">REC <span ref={recT as any} /></span>}
        <div class="lvl" aria-hidden="true"><i ref={lvl as any} /></div>
        <div class={"vhint " + (pc && !pc.passed ? "warn" : res?.decision?.granted || pc?.passed ? "ok" : "")}>
          <b>{hint[0]}</b>{hint[1] && <> · <span style={{ color: "var(--dim)" }}>{hint[1]}</span></>}
        </div>
        {res && (
          <div class="facts mono">
            <span class={pc!.passed ? "ok" : "no"}>heard {res.voice.heard || "–"} {pc!.passed ? "✓" : "✗"}</span>
            <span class={res.voice.synthetic.passed ? "ok" : "no"} title={res.voice.synthetic.label ?? "Synthetic-voice screen (AASIST)"}>synthetic-voice screen{res.voice.synthetic.strength ? ` (${res.voice.synthetic.strength})` : ""} {res.voice.synthetic.passed ? "✓" : "✗"} {sci(res.voice.synthetic.real_prob)} {res.voice.synthetic.passed ? "≥" : "<"} {sci(res.voice.synthetic.threshold)}</span>
            <span>{res.voice.duration_s.toFixed(1)} s</span>
          </div>
        )}
        {phase === "rec" && <button class="btn small" onClick={() => (window as any).__dkStop?.()}>Done speaking</button>}
        {left !== null && <span class="mono" style={{ color: left < 20 ? "var(--warn)" : "var(--dim)", fontSize: 13 }}>challenge {left} s</span>}
        <button class="btn small" onClick={onCancel}>Esc</button>
      </div>
    </div>
  );
}

const sci = (v: number) => (v !== 0 && Math.abs(v) < .01 ? v.toExponential(1) : v.toFixed(2));

function Panel({ title, sub, foot, cref }: { title: string; sub: string; foot: any; cref: (c: HTMLCanvasElement | null) => void }) {
  return (
    <section class="glass vp">
      <header><b>{title}</b><span>{sub}</span></header>
      <canvas ref={cref} />
      <footer>{foot}</footer>
    </section>
  );
}
const Arrow = () => <div class="arrow" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"><g class="flow"><path d="M4 12h14M12 6l6 6-6 6" /></g></svg></div>;

function buildSpec(r: VoiceResult): HTMLCanvasElement {
  const s = r.voice.spectrogram, data = decodeSpec(s.data), c = document.createElement("canvas");
  c.width = Math.max(1, s.frames); c.height = s.n_mels;
  const g = c.getContext("2d")!, img = g.createImageData(c.width, c.height);
  for (let f = 0; f < s.frames; f++) for (let m = 0; m < s.n_mels; m++) {
    const v = data[f * s.n_mels + m] ?? 0, o = ((s.n_mels - 1 - m) * c.width + f) * 4;
    img.data[o] = LUT[v * 3]; img.data[o + 1] = LUT[v * 3 + 1]; img.data[o + 2] = LUT[v * 3 + 2]; img.data[o + 3] = 255;
  }
  g.putImageData(img, 0, 0);
  return c;
}
