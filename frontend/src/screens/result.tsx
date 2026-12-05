// ACCESS GRANTED / ACCESS DENIED (or ENROLLED / SPOOF DETECTED) with three animated gauges.
import { useEffect, useState } from "preact/hooks";
import type { Decision, Factor, Mode } from "../lib/api";
import { caption, T, reduced } from "../lib/demo";
import { Steps } from "./common";

function useCount(to: number | null, delay: number) {
  const [v, set] = useState(0);
  useEffect(() => {
    if (to == null) return;
    if (reduced()) { set(to); return; }
    let raf = 0; const t0 = performance.now() + delay, dur = T(1200);
    const f = (now: number) => { const k = Math.max(0, Math.min(1, (now - t0) / dur)); set(Math.round(to * (1 - (1 - k) ** 3))); if (k < 1) raf = requestAnimationFrame(f); };
    raf = requestAnimationFrame(f); return () => cancelAnimationFrame(raf);
  }, [to]);
  return v;
}

function Gauge({ label, f, delay, saved }: { label: string; f: Factor; delay: number; saved?: string }) {
  if (saved && f.score == null) return <SavedGauge label={label} what={saved} delay={delay} />;
  const pct = f.score == null ? null : f.percent ?? Math.round(Math.max(0, Math.min(1, f.score)) * 100);
  const n = useCount(pct, delay);
  const [go, setGo] = useState(false);
  useEffect(() => { const id = setTimeout(() => setGo(true), 60 + delay); return () => clearTimeout(id); }, []);
  const p = go && pct != null ? pct / 100 : 0, c = pct == null ? "var(--dim)" : f.passed ? "var(--ok)" : "var(--bad)";
  return (
    <div class="glass gauge">
      <div class="dial">
        <div class="fill" style={{ transform: `rotate(${-135 + 180 * p}deg)`, transitionDelay: `${delay}ms`, "--c": c } as any} />
        {pct != null && <div class="tick" style={{ transform: `rotate(${-90 + 180 * f.threshold}deg)` }} title={`Threshold ${Math.round(f.threshold * 100)}%`} />}
      </div>
      <div class="val" style={{ color: c }}>{pct == null ? "—" : `${n}%`}</div>
      <div class="lbl">{label}</div>
      <div class="sub">{pct == null ? "not reached" : `needs ≥ ${Math.round(f.threshold * 100)}% · ${f.passed ? "pass" : "fail"}`}</div>
    </div>
  );
}

function SavedGauge({ label, what, delay }: { label: string; what: string; delay: number }) {
  const [go, setGo] = useState(false);
  useEffect(() => { const id = setTimeout(() => setGo(true), 60 + delay); return () => clearTimeout(id); }, []);
  return (
    <div class="glass gauge">
      <div class="dial">
        <div class="fill" style={{ transform: `rotate(${go ? 45 : -135}deg)`, transitionDelay: `${delay}ms`, "--c": "var(--cyan)" } as any} />
        <div class="mark" style={{ color: "var(--cyan)", opacity: go ? 1 : 0, transitionDelay: `${delay + 500}ms` }}>✓</div>
      </div>
      <div class="val" style={{ color: "var(--cyan)" }}>SAVED</div>
      <div class="lbl">{label}</div>
      <div class="sub">{what}</div>
    </div>
  );
}

function LiveGauge({ ok, delay }: { ok: boolean; delay: number }) {
  const [go, setGo] = useState(false);
  useEffect(() => { const id = setTimeout(() => setGo(true), 60 + delay); return () => clearTimeout(id); }, []);
  const c = ok ? "var(--ok)" : "var(--bad)";
  return (
    <div class="glass gauge">
      <div class="dial">
        <div class="fill" style={{ transform: `rotate(${go ? 45 : -135}deg)`, transitionDelay: `${delay}ms`, "--c": c } as any} />
        <div class="mark" style={{ color: c, opacity: go ? 1 : 0, transitionDelay: `${delay + 500}ms` }}>{ok ? "✓" : "✗"}</div>
      </div>
      <div class="val" style={{ color: c }}>{ok ? "LIVE" : "FAIL"}</div>
      <div class="lbl">Liveness</div>
      <div class="sub">{ok ? "real person, present now" : "challenge or anti-spoof failed"}</div>
    </div>
  );
}

export function Result({ d, mode, onHome, onAgain }: { d: Decision; mode: Mode; onHome: () => void; onAgain: () => void }) {
  const good = d.granted;
  const step = 260 * (document.documentElement.classList.contains("demo") ? 1.6 : 1);
  useEffect(() => { caption(good ? "RESULT" : "DENIED", good ? "Every factor passed: face AND voice AND liveness. One factor alone can never open DualKey." : `Access refused: ${d.reason}`); }, []);
  const title = d.verdict || (good ? "ACCESS GRANTED" : "ACCESS DENIED");
  return (
    <div class={"result " + (good ? "good" : "bad")} role="alert">
      <Steps at={2} mode={mode} states={[d.liveness.passed ? "done" : "fail", !d.liveness.passed ? "skip" : d.voice.score == null ? (good ? "done" : "skip") : d.voice.passed ? "done" : "fail", good ? "done" : "fail"]} />
      <div class="burst" />
      <div class="inner">
        <div class="who vin">{mode === "enroll" ? "Enrollment" : "Identity claim"} · {d.username}</div>
        <h1 class="vin">{good ? title : <span class="glitch" data-t={title}>{title}</span>}</h1>
        <p class="reason vin2">{d.reason}</p>
        <div class="gauges vin3">
          <Gauge label={mode === "enroll" && good ? "Face template" : "Face match"} f={d.face} delay={step * 1} saved={mode === "enroll" && good ? "averaged over your frames · encrypted" : undefined} />
          <Gauge label={mode === "enroll" && good ? "Voice template" : "Voice match"} f={d.voice} delay={step * 2} saved={mode === "enroll" && good ? "averaged over 3 phrases · encrypted" : undefined} />
          <LiveGauge ok={d.liveness.passed} delay={step * 3} />
        </div>
        <p class="mono vin3" style={{ color: "var(--dim)", fontSize: 13, marginTop: 18 }}>
          {d.best_match?.margin != null ? `best-match margin ${d.best_match.margin.toFixed(2)} (needs ≥ ${d.best_match.required_margin.toFixed(2)}) · ` : ""}
          {d.elapsed_ms != null ? `decided in ${(d.elapsed_ms / 1000).toFixed(2)} s on the server · ` : ""}code {d.reason_code}
        </p>
        <div class="row vin3">
          {!(mode === "login" && good) && <button class="btn" onClick={onHome}>Back to start</button>}
          {mode === "login" && good ? <button class="btn primary" onClick={onHome}>Lock DualKey</button>
            : <button class="btn primary" onClick={onAgain}>{mode === "enroll" && good ? "Log in now" : "Try again"}</button>}
        </div>
      </div>
    </div>
  );
}
