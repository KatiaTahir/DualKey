// "How DualKey Works": a scroll-driven explainer a non-technical judge understands in 30 seconds.
import { useEffect, useRef } from "preact/hooks";
import type { Config } from "../lib/api";
import { caption } from "../lib/demo";

const C = "#38D6E8", V = "#B08CFF", G = "#3DDC97", D = "#8C9AC0";
const rnd = (i: number) => { const x = Math.sin(i * 12.9898) * 43758.5453; return x - Math.floor(x); };

const Face = ({ s = C }: { s?: string }) => (
  <g fill="none" stroke={s} stroke-width="2"><ellipse cx="160" cy="100" rx="46" ry="60" /><path d="M140 88h10M170 88h10M160 92v22l-7 4M146 132q14 9 28 0" /></g>
);

const ILLO: Record<string, any> = {
  camera: (<svg viewBox="0 0 320 200"><rect x="22" y="76" width="60" height="44" rx="8" fill="none" stroke={C} stroke-width="2.4" /><circle cx="52" cy="98" r="12" fill="none" stroke={C} stroke-width="2.4" />
    <path d="M82 84L200 40M82 112L200 160" stroke={C} stroke-opacity=".3" /><g transform="translate(70 0)"><Face s={V} /></g>
    <g class="a-scan"><rect x="180" y="4" width="100" height="2" fill={C} /></g></svg>),
  landmarks: (<svg viewBox="0 0 320 200"><Face s="rgba(176,140,255,.35)" />
    {Array.from({ length: 46 }, (_, i) => { const a = rnd(i) * 6.28, r = Math.sqrt(rnd(i + 99)); return <circle class="a-pop" style={{ animationDelay: `${(i % 12) * .12}s` }} cx={160 + Math.cos(a) * 42 * r} cy={100 + Math.sin(a) * 56 * r} r="2.2" fill={C} />; })}
    <text x="240" y="40" fill={D} font-family="JetBrains Mono" font-size="12">478 points</text><text x="240" y="58" fill={D} font-family="JetBrains Mono" font-size="12">30× / second</text></svg>),
  liveness: (<svg viewBox="0 0 320 200"><g class="a-turn"><Face s={G} /></g>
    <path d="M70 100h-36M44 90l-10 10 10 10M250 100h36M276 90l10 10-10 10" fill="none" stroke={C} stroke-width="3" stroke-linecap="round" />
    <text x="160" y="190" text-anchor="middle" fill={D} font-family="JetBrains Mono" font-size="12">LEFT · BLINK · UP · RIGHT (random)</text></svg>),
  facevec: (<svg viewBox="0 0 320 200">{Array.from({ length: 64 }, (_, i) => <rect x={64 + (i % 16) * 12} y={52 + Math.floor(i / 16) * 24} width="10" height="20" rx="2" fill={rnd(i) > .5 ? C : V} opacity={.25 + rnd(i + 7) * .75} />)}
    <text x="160" y="170" text-anchor="middle" fill={D} font-family="JetBrains Mono" font-size="12">face → 512 numbers</text></svg>),
  mic: (<svg viewBox="0 0 320 200"><rect x="146" y="50" width="28" height="60" rx="14" fill="none" stroke={V} stroke-width="2.6" /><path d="M132 96c0 16 12 28 28 28s28-12 28-28M160 124v24M146 148h28" fill="none" stroke={V} stroke-width="2.6" />
    {[46, 66, 86].map((r, i) => <circle class="a-pulse" style={{ animationDelay: `${i * .3}s` }} cx="160" cy="84" r={r} fill="none" stroke={C} stroke-opacity={.5 - i * .12} />)}</svg>),
  waveform: (<svg viewBox="0 0 320 200"><g class="a-scroll"><path d={"M0 100" + Array.from({ length: 52 }, (_, i) => ` L${i * 10} ${100 + Math.sin(i * .9) * (10 + rnd(i) * 50) * (i % 13 < 8 ? 1 : .15)}`).join("")} fill="none" stroke={C} stroke-width="2" /></g>
    <line x1="0" y1="100" x2="320" y2="100" stroke={D} stroke-opacity=".3" /></svg>),
  spectrogram: (<svg viewBox="0 0 320 200"><g class="a-scroll">{Array.from({ length: 52 }, (_, x) => Array.from({ length: 12 }, (_, y) => { const v = rnd(x * 13 + y) * (x % 13 < 8 ? 1 : .2) * (1 - y / 14); return <rect x={x * 10} y={30 + y * 12} width="9" height="11" fill={v > .6 ? "#EAFAFF" : v > .35 ? C : V} opacity={.15 + v * .85} />; }))}</g>
    <text x="8" y="22" fill={D} font-family="JetBrains Mono" font-size="11">high pitch ↑   time →</text></svg>),
  voicevec: (<svg viewBox="0 0 320 200"><g class="a-spin">{Array.from({ length: 96 }, (_, i) => { const ring = i % 3, a = (i / 96) * 6.28, r = 36 + ring * 22 + rnd(i) * 8; return <circle cx={160 + Math.cos(a) * r} cy={100 + Math.sin(a) * r} r={1.4 + rnd(i + 3) * 2.4} fill={rnd(i + 5) > .5 ? C : V} />; })}</g>
    <circle cx="160" cy="100" r="18" fill={V} opacity=".25" /></svg>),
  decision: (<svg viewBox="0 0 320 200"><text x="20" y="62" fill={C} font-family="Space Grotesk" font-size="15">Face ✓</text><text x="20" y="104" fill={V} font-family="Space Grotesk" font-size="15">Voice ✓</text><text x="20" y="146" fill={G} font-family="Space Grotesk" font-size="15">Live ✓</text>
    {[57, 99, 141].map((y, i) => <><path d={`M84 ${y}C130 ${y} 130 100 164 100`} fill="none" stroke={[C, V, G][i]} stroke-opacity=".5" stroke-width="2" /><circle class="a-flow" style={{ animationDelay: `${i * .25}s` }} cx="124" cy={(y + 100) / 2} r="4" fill={[C, V, G][i]} /></>)}
    <rect x="164" y="76" width="50" height="48" rx="10" fill="none" stroke="#EAF0FF" stroke-width="2" /><text x="189" y="106" text-anchor="middle" fill="#EAF0FF" font-family="JetBrains Mono" font-size="15">AND</text>
    <path d="M214 100h20" stroke="#EAF0FF" stroke-width="2" /><g class="a-pulse"><rect x="238" y="80" width="70" height="40" rx="10" fill="rgba(61,220,151,.15)" stroke={G} stroke-width="2" /><text x="273" y="105" text-anchor="middle" fill={G} font-family="Space Grotesk" font-weight="700" font-size="14">GRANTED</text></g></svg>),
};

const STEPS: [string, string, string, string, string][] = [
  ["face", "camera", "The camera looks at you", "Your webcam video stays in your browser while you're tracked. Only a few still photos go to the server, which deletes them right after measuring.", "JPEG frames · ≤640 px · deleted after processing"],
  ["face", "landmarks", "It maps 478 points on your face", "A face-tracking model finds your eyes, nose, lips and jaw 30 times a second and draws the glowing mesh you see.", "MediaPipe FaceLandmarker · runs locally in the browser"],
  ["face", "liveness", "It asks you to move, in a random order", "Turn left, look up, blink… The order changes every time, so a photo or a pre-recorded video can't keep up. The server also checks texture, screen moiré, glare and 3-D depth.", "4 of 6 actions · server re-checks pose + blink · MiniFASNet anti-spoof"],
  ["face", "facevec", "Your face becomes a list of numbers", "A neural network turns your face into a numeric 'fingerprint'. Similar faces give similar numbers. No photo is stored, only these numbers, encrypted.", "FACE_MODEL · AES-256-GCM template"],
  ["voice", "mic", "Then you read six random digits", "The digits are new every attempt, so an old recording of your voice says the wrong numbers.", "speech recognition checks the digits · synthetic-voice screen (advisory strength)"],
  ["voice", "waveform", "Your voice becomes sound waves", "The microphone measures tiny changes in air pressure: that's the wiggly line.", "16 kHz mono WAV"],
  ["voice", "spectrogram", "Sound waves become frequencies", "The wave is split into low and high pitches over time. Every voice paints its own pattern.", "FFT → 64 mel bands → MFCC"],
  ["voice", "voicevec", "Frequencies become your voiceprint", "Another network summarises your voice into 192 numbers: your unique voiceprint.", "VOICE_MODEL · 192-d"],
  ["decision", "decision", "Both keys must match, live", "DualKey compares both fingerprints with the ones saved at enrollment. Access needs face AND voice AND liveness. One factor alone never opens it.", "decision = liveness ∧ face ≥ T_f ∧ voice ≥ T_v ∧ best match"],
];

export function How({ cfg }: { cfg: Config | null }) {
  const rail = useRef<HTMLElement>(null), track = useRef<HTMLDivElement>(null);
  useEffect(() => {
    scrollTo(0, 0);
    caption("HOW", "Scroll down: each step lights up as you reach it.");
    const io = new IntersectionObserver(es => es.forEach(e => { if (e.isIntersecting) { e.target.classList.add("in"); io.unobserve(e.target); } }), { threshold: .25 });
    track.current!.querySelectorAll(".hstep").forEach(n => io.observe(n));
    let raf = 0;
    const onScroll = () => { cancelAnimationFrame(raf); raf = requestAnimationFrame(() => {
      const r = track.current!.getBoundingClientRect(), p = Math.max(0, Math.min(1, (innerHeight * .6 - r.top) / r.height));
      if (rail.current) rail.current.style.transform = `scaleY(${p})`;
    }); };
    addEventListener("scroll", onScroll, { passive: true }); onScroll();
    return () => { io.disconnect(); removeEventListener("scroll", onScroll); cancelAnimationFrame(raf); };
  }, []);
  let lane = "";
  return (
    <main class="how">
      <section class="intro">
        <p class="eyebrow vin" style={{ justifyContent: "center" }}>How DualKey works</p>
        <h1 class="vin2">Two keys you can't lose: <span>your face and your voice.</span></h1>
        <p class="vin3">And a live test that proves you're really in front of the camera, right now.</p>
      </section>
      <div class="tldr vin3">
        <div class="glass"><em>01 · FACE</em><b>It sees you</b><span>Your face is turned into numbers and compared with the ones saved when you enrolled.</span></div>
        <div class="glass"><em>02 · LIVE</em><b>It checks you're real</b><span>Random head moves and a blink defeat photos, screens and replayed videos.</span></div>
        <div class="glass"><em>03 · VOICE</em><b>It hears you</b><span>You read random digits; your voiceprint must match, and the digits must be right.</span></div>
      </div>
      <div class="track" ref={track}>
        <div class="rail"><i ref={rail as any} /></div>
        {STEPS.map(([ln, ill, h, p, tech], i) => {
          const head = ln !== lane ? (lane = ln) : null;
          return (
            <>
              {head && <div class={"lane " + (ln === "voice" ? "v" : ln === "decision" ? "d" : "")}>{ln === "face" ? "Key 1 · Face" : ln === "voice" ? "Key 2 · Voice" : "The decision"}</div>}
              <article class="hstep" data-n={i + 1} key={ill}>
                <div><h2>{h}</h2><p>{p}</p><div class="tech">{tech.replace("FACE_MODEL", cfg?.decision.face_model ?? "face embedding (512 numbers)").replace("VOICE_MODEL", cfg?.decision.voice_model ?? "ECAPA-TDNN")}</div></div>
                <div class="glass illo">{ILLO[ill]}</div>
              </article>
            </>
          );
        })}
      </div>
      <section class="final">
        <h2>Ready? You are the key.</h2>
        {cfg?.eval?.available && cfg.eval.test_far > 0 && (
          <p class="mono" style={{ color: "var(--dim)", marginBottom: 22 }}>Measured on {cfg.eval.n_test_identities} unseen identities: false accepts {(cfg.eval.test_far * 100).toFixed(2)}%, false rejects {(cfg.eval.test_frr * 100).toFixed(2)}%</p>
        )}
        <a class="btn primary" href="#/" style={{ textDecoration: "none" }}>Open the scanner →</a>
      </section>
    </main>
  );
}
