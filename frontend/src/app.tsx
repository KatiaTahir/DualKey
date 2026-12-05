import { useEffect, useRef, useState } from "preact/hooks";
import { api, ApiError, type Challenge, type Decision, type FaceResult, type Health, type Config, type Mode, type Stats } from "./lib/api";
import { openCamera, cameraGranted, cameraLive, DeviceError } from "./lib/camera";
import { setBackgroundActive } from "./lib/bg";
import { stageEls } from "./lib/stage";
import { caption, clearCaptions, setDemo, useCaptions, useDemo } from "./lib/demo";
import { ErrorView, type ErrKind } from "./ui/errors";
import { IcoArrow, IcoFace, IcoKey, Logo } from "./ui/icons";

type FlowMod = typeof import("./screens/flow");
type HowMod = typeof import("./screens/how");
let flowP: Promise<FlowMod> | null = null;
const loadFlow = () => (flowP ??= import("./screens/flow"));

type Screen =
  | { k: "home" }
  | { k: "name"; mode: Mode }
  | { k: "face"; mode: Mode; ch: Challenge }
  | { k: "liveness"; mode: Mode; ch: Challenge; face: FaceResult }
  | { k: "voice"; mode: Mode; ch: Challenge; face: FaceResult }
  | { k: "result"; mode: Mode; d: Decision }
  | { k: "error"; kind: ErrKind; message?: string; retryAfter?: number; retry?: () => void };


export function errKind(e: unknown): { kind: ErrKind; message?: string; retryAfter?: number } {
  if ((e as Error)?.name === "tracker") return { kind: "tracker" };
  if (e instanceof DeviceError) return { kind: e.kind as ErrKind };
  if (e instanceof ApiError) {
    const map: Record<string, ErrKind> = { unreachable: "unreachable", locked_out: "locked_out", rate_limited: "rate_limited", challenge_expired: "expired",
      warming_up: "warming_up", engine_unavailable: "warming_up", baseline: "baseline", no_face: "baseline",
      duplicate_face: "account", not_same_person: "account", username_taken: "account", unknown_user: "account" };
    return { kind: map[e.code] ?? "generic", message: e.message, retryAfter: e.retryAfter };
  }
  return { kind: "generic", message: (e as Error)?.message };
}

const useHash = () => {
  const [h, set] = useState(location.hash);
  useEffect(() => { const f = () => set(location.hash); addEventListener("hashchange", f); return () => removeEventListener("hashchange", f); }, []);
  return h;
};

export function App() {
  const hash = useHash();
  const how = hash === "#/how";
  const [scr, setScr] = useState<Screen>({ k: "home" });
  const [cam, setCam] = useState<"off" | "starting" | "on">("off");
  const [flow, setFlow] = useState<FlowMod | null>(null);
  const [How, setHow] = useState<HowMod | null>(null);
  const [health, setHealth] = useState<Health | "down" | null>(null);
  const [cfg, setCfg] = useState<Config | null>(null);
  const [stats, setStats] = useState<Stats | null>(null);
  const videoRef = useRef<HTMLVideoElement>(null), hudRef = useRef<HTMLCanvasElement>(null);
  const demo = useDemo();

  const live = scr.k !== "home" && scr.k !== "result" && scr.k !== "error";
  const cameraVisible = !how && cam === "on" && scr.k !== "voice" && scr.k !== "result";
  useEffect(() => { setBackgroundActive(!cameraVisible); }, [cameraVisible]);
  useEffect(() => { stageEls.video = videoRef.current; stageEls.hud = hudRef.current; document.body.dataset.screen = how ? "how" : scr.k; });

  const attach = async () => {
    setCam("starting");
    const s = await openCamera();
    const v = videoRef.current!;
    if (v.srcObject !== s) { v.srcObject = s; await v.play().catch(() => {}); }
    setCam("on");
  };

  // landing: if permission was granted before, the camera starts right away; otherwise the animated placeholder shows
  useEffect(() => {
    cameraGranted().then(g => { if (g) attach().catch(() => setCam("off")); });
    const ping = () => api.health().then(setHealth).catch(() => setHealth("down"));
    ping(); api.config().then(setCfg).catch(() => {});
    const id = setInterval(ping, 15000);
    // after sleep / switching back to the tab: recheck the server now and revive a camera feed that died meanwhile
    const wake = () => {
      if (document.visibilityState !== "visible") return;
      ping();
      if (!cameraLive()) attach().catch(() => setCam("off"));
    };
    document.addEventListener("visibilitychange", wake);
    addEventListener("focus", wake);
    return () => { clearInterval(id); document.removeEventListener("visibilitychange", wake); removeEventListener("focus", wake); };
  }, []);
  // live scoreboard on the landing page: refreshed every 5 s while the landing is visible (and right after each attempt)
  const onHome = scr.k === "home" && !how;
  useEffect(() => {
    if (!onHome) return;
    const pull = () => api.stats().then(setStats).catch(() => {});
    pull();
    const id = setInterval(pull, 5000);
    return () => clearInterval(id);
  }, [onHome]);
  useEffect(() => { if (how && !How) import("./screens/how").then(setHow); }, [how]);
  useEffect(() => {
    const k = (e: KeyboardEvent) => { if (e.key === "Escape" && scr.k !== "home") home(); };
    addEventListener("keydown", k); return () => removeEventListener("keydown", k);
  });

  const fail = (e: unknown, retry?: () => void) => { const x = errKind(e); setScr({ k: "error", ...x, retry }); };
  const home = () => { clearCaptions(); setScr({ k: "home" }); };

  const begin = async (mode: Mode) => {
    loadFlow().then(setFlow).catch(() => {});
    try { if (cam !== "on") await attach(); }
    catch (e) { setCam("off"); fail(e, () => begin(mode)); return; }
    caption("STEP 0", mode === "enroll" ? "Enrollment teaches DualKey your face and your voice. Nothing but numeric templates is stored, encrypted." : "Log in proves it's you: face, voice and liveness must ALL pass.");
    setScr({ k: "name", mode });
  };

  // Name problems are shown inside the name panel; "taken" offers a re-enroll that must prove it's the same person.
  const onName = async (mode: Mode, username: string, replace = false): Promise<NameIssue | null> => {
    try {
      const [ch, f] = await Promise.all([api.challenge(mode, username, replace), loadFlow()]);
      setFlow(f);
      if (ch.replaces_existing) caption("RE-ENROLL", `Re-enrolling "${ch.username}": your face and voice must match the old enrollment before it is replaced.`);
      setScr({ k: "face", mode, ch });
      return null;
    } catch (e) {
      if (e instanceof ApiError && e.code === "username_taken") return { msg: e.message, canReplace: true };
      if (e instanceof ApiError && (e.code === "unknown_user" || e.code === "bad_request")) return { msg: e.message, suggestEnroll: e.code === "unknown_user" };
      fail(e, () => setScr({ k: "name", mode }));
      return null;
    }
  };

  const toDecision = (mode: Mode, d: Decision) => setScr({ k: "result", mode, d });

  return (
    <>
      <header class="top">
        <a class="logo" href="#/" onClick={() => { if (how) return; home(); }} aria-label="DualKey home"><Logo /><span>Dual<b>Key</b></span></a>
        <nav class="nav">
          <a href={how ? "#/" : "#/how"} class={how ? "on" : ""}>{how ? "Back to the scanner" : "How it works"}</a>
          <button class="toggle" aria-pressed={demo} onClick={() => { setDemo(!demo); if (!demo) caption("DEMO", "Demo Mode on: animations run 1.6× slower and these chips explain each step."); }} title="Slower animations with live captions">
            <i /><span>Demo<span class="hide-s"> Mode</span></span>
          </button>
        </nav>
      </header>

      {how ? (How ? <How.How cfg={cfg} /> : <div class="center"><div class="orbit"><i /><i /><i /></div></div>) : (
        <>
          <div class={"stage " + (live ? "live" : "idle")} style={{ visibility: scr.k === "voice" || scr.k === "result" ? "hidden" : "visible" }}>
            <video ref={videoRef} class={cam === "on" ? "on" : ""} playsInline muted autoPlay aria-label="Live camera" />
            <div class="shade" />
            <div class="gridlay" />
            {cam !== "on" && <Placeholder starting={cam === "starting"} />}
            <canvas ref={hudRef} class="hud" />
            <div class="corners"><i /><i /><i /><i /></div>
            <div class="scanline" />
          </div>

          {scr.k === "home" && <Landing cam={cam} health={health} cfg={cfg} stats={stats} onEnroll={() => begin("enroll")} onLogin={() => begin("login")} onCamera={() => attach().catch(e => fail(e, () => attach()))} />}
          {scr.k === "name" && <NamePanel key={scr.mode} mode={scr.mode} onBack={home} onSubmit={(u, replace) => onName(scr.mode, u, replace)}
            onEnrollInstead={() => setScr({ k: "name", mode: "enroll" })} />}
          {scr.k === "face" && flow && <flow.FaceStep key={scr.ch.challenge_id} ch={scr.ch} mode={scr.mode}
            onLiveness={face => setScr({ k: "liveness", mode: scr.mode, ch: scr.ch, face })}
            onDecision={d => toDecision(scr.mode, d)} onError={e => fail(e, () => setScr({ k: "name", mode: scr.mode }))} onCancel={home} />}
          {scr.k === "liveness" && flow && <flow.LivenessVerdict face={scr.face}
            onNext={() => setScr({ k: "voice", mode: scr.mode, ch: scr.ch, face: scr.face })}
            onDeny={() => scr.face.decision ? toDecision(scr.mode, scr.face.decision) : home()} />}
          {scr.k === "voice" && flow && <flow.VoiceStep ch={scr.ch} mode={scr.mode} face={scr.face}
            onDecision={d => toDecision(scr.mode, d)} onError={e => fail(e, () => setScr({ k: "name", mode: scr.mode }))} onCancel={home} />}
          {scr.k === "result" && flow && <flow.Result d={scr.d} mode={scr.mode} onHome={home} onAgain={() => begin(scr.mode === "enroll" && scr.d.granted ? "login" : scr.mode)} />}
          {scr.k === "error" && <ErrorView kind={scr.kind} message={scr.message} retryAfter={scr.retryAfter} onHome={home} onRetry={scr.retry} />}
        </>
      )}
      {demo && <Chips />}
    </>
  );
}

function Placeholder({ starting }: { starting: boolean }) {
  return (
    <div class="placeholder" aria-hidden="true">
      <svg viewBox="0 0 400 400">
        <defs><linearGradient id="pg" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#38D6E8" /><stop offset="1" stop-color="#9B6BFF" /></linearGradient></defs>
        <g class="ph-ring"><circle cx="200" cy="200" r="180" fill="none" stroke="url(#pg)" stroke-width="1.5" stroke-dasharray="2 10" /></g>
        <g class="ph-ring r2"><path d="M200 40a160 160 0 0 1 160 160" fill="none" stroke="#38D6E8" stroke-width="2" opacity=".7" /><path d="M200 360a160 160 0 0 1-160-160" fill="none" stroke="#9B6BFF" stroke-width="2" opacity=".7" /></g>
        <g class="ph-face" fill="none" stroke="url(#pg)" stroke-width="1.6" opacity=".85">
          <ellipse cx="200" cy="196" rx="78" ry="100" />
          <path d="M150 170q20-12 36 0M214 170q16-12 36 0M200 180v44l-12 8M176 256q24 16 48 0" />
          <path d="M122 196h156M200 96v200M138 130l124 132M262 130L138 262" opacity=".25" />
        </g>
        <text x="200" y="352" text-anchor="middle" fill="#8C9AC0" font-family="JetBrains Mono, monospace" font-size="13" letter-spacing="3">{starting ? "STARTING CAMERA…" : "CAMERA STANDBY"}</text>
      </svg>
      {!starting && <p class="ph-msg">Camera is off. It turns on when you click <b>Log in</b> or <b>Enroll</b>.</p>}
    </div>
  );
}

function Landing({ cam, health, cfg, stats, onEnroll, onLogin, onCamera }: { cam: string; health: Health | "down" | null; cfg: Config | null; stats: Stats | null; onEnroll: () => void; onLogin: () => void; onCamera: () => void }) {
  const up = health && health !== "down";
  const ready = up && (health as Health).ready;
  const [t, setT] = useState(0);
  useEffect(() => { const id = setInterval(() => setT(x => x + 1), 1000); return () => clearInterval(id); }, []);
  const clock = new Date().toLocaleTimeString([], { hour12: false });
  return (
    <>
      <section class="hero">
        <p class="eyebrow vin">Biometric access · two factors · live</p>
        <h1 class="vin2">Two keys.<span>One you.</span></h1>
        <p class="vin2">DualKey opens only when your <b>face</b> and your <b>voice</b> both match, and a random live challenge proves you're really here.</p>
        <div class="cta vin3">
          <button class="btn primary" onClick={onLogin}><IcoKey />Log in</button>
          <button class="btn" onClick={onEnroll}><IcoFace />Enroll</button>
          {cam === "off" && <button class="btn small" onClick={onCamera} style={{ alignSelf: "center" }}>Turn on camera</button>}
        </div>
      </section>
      <aside class="glass sidecard" aria-label="System status">
        {stats && (
          <div class="score" aria-label="Live scoreboard: sign-in attempts on this computer">
            <h2>Try to fool it · live</h2>
            <div class="tiles">
              <div><b>{stats.attempts}</b><span>log-ins tried</span></div>
              <div class="ok"><b>{stats.granted}</b><span>granted</span></div>
              <div class="no"><b>{stats.denied}</b><span>denied</span></div>
              <div class="sp"><b>{stats.spoof_detected}</b><span>spoofs caught</span></div>
            </div>
          </div>
        )}
        <h2>System</h2>
        <div class="kv">Server<b style={{ color: up ? (ready ? "var(--ok)" : "var(--warn)") : health === "down" ? "var(--bad)" : "var(--dim)" }}>{up ? (ready ? "ONLINE" : "WARMING") : health === "down" ? "OFFLINE" : "…"}</b></div>
        <div class="kv">Enrolled users<b>{up ? (health as Health).enrolled_users : "–"}</b></div>
        <div class="kv">Liveness<b>4 of 6 random</b></div>
        <div class="kv">Decision<b>Face ∧ Voice ∧ Live</b></div>
        <div class="kv">Face threshold<b>{cfg ? cfg.decision.face_threshold.toFixed(3) : "–"}</b></div>
        <div class="kv">Voice threshold<b>{cfg ? cfg.decision.voice_threshold.toFixed(3) : "–"}</b></div>
        {cfg && <p class="note" title="Models reported by the server (/api/config)">Face: {cfg.decision.face_model}<br />Voice: {cfg.decision.voice_model}</p>}
        <a href="#/how" class="btn small" style={{ marginTop: 14, width: "100%", textDecoration: "none" }}>How DualKey works <IcoArrow /></a>
      </aside>
      <div class="ticker mono" aria-live="off">
        <span><i class={"dot " + (cam === "on" ? "ok live" : "warn")} />CAM {cam === "on" ? "LIVE" : "STANDBY"}</span>
        <span class="hide-s"><i class="dot" />FACE ENGINE · LOADS ON DEMAND</span>
        <span class="hide-s"><i class="dot" />VOICE ENGINE · LOADS ON DEMAND</span>
        <span><i class={"dot " + (ready ? "ok" : up ? "warn" : health === "down" ? "bad" : "")} />SERVER {ready ? "READY" : up ? "WARMING UP" : health === "down" ? "UNREACHABLE" : "…"}</span>
        <span style={{ marginLeft: "auto" }} data-t={t}>{clock}</span>
      </div>
    </>
  );
}

const NAME_RE = /^[A-Za-z0-9_.-]{2,32}$/;
type NameIssue = { msg: string; canReplace?: boolean; suggestEnroll?: boolean };
function NamePanel({ mode, onBack, onSubmit, onEnrollInstead }: { mode: Mode; onBack: () => void; onSubmit: (u: string, replace?: boolean) => Promise<NameIssue | null>; onEnrollInstead: () => void }) {
  const [v, setV] = useState(""), [issue, setIssue] = useState<NameIssue | null>(null), [busy, setBusy] = useState(false);
  const err = issue?.msg ?? null;
  const ref = useRef<HTMLInputElement>(null);
  useEffect(() => { ref.current?.focus(); }, []);
  const submit = async (replace: boolean) => {
    const u = v.trim();
    if (!NAME_RE.test(u)) { setIssue({ msg: "2–32 characters: letters, digits, _ . -" }); return; }
    setBusy(true); setIssue(null);
    const r = await onSubmit(u, replace);
    setBusy(false); if (r) setIssue(r);
  };
  const go = (e: Event) => { e.preventDefault(); submit(false); };
  return (
    <div class="center">
      <form class="glass panel swap" onSubmit={go}>
        <p class="eyebrow">{mode === "enroll" ? "New identity" : "Claim identity"}</p>
        <h2>{mode === "enroll" ? "Choose a username" : "Who are you?"}</h2>
        <p>{mode === "enroll" ? "Next: a short face challenge, then you read three number codes aloud." : "Next: a random face challenge, then you read one number code aloud."}</p>
        <label class="field">
          <span class="sr">Username</span>
          <input ref={ref} value={v} onInput={e => { setV((e.target as HTMLInputElement).value); setIssue(null); }} placeholder="username" autocomplete="username" spellcheck={false} maxLength={32} aria-invalid={!!err} />
          <small class={err ? "err" : ""} role={err ? "alert" : undefined}>{err ?? "Letters, digits, _ . -  ·  not case-sensitive"}</small>
        </label>
        {issue?.canReplace && <button type="button" class="btn small" style={{ width: "100%", margin: "4px 0 14px" }} disabled={busy} onClick={() => submit(true)}>Re-enroll as “{v.trim()}”: it's me</button>}
        {issue?.suggestEnroll && <button type="button" class="btn small" style={{ width: "100%", margin: "4px 0 14px" }} onClick={onEnrollInstead}>Enroll a new user instead</button>}
        <div class="row">
          <button type="button" class="btn" onClick={onBack}>Back</button>
          <button class="btn primary" disabled={busy}>{busy ? "Requesting challenge…" : "Start face scan"} <IcoArrow /></button>
        </div>
      </form>
    </div>
  );
}

function Chips() {
  const caps = useCaptions();
  return <div class="chips" aria-live="polite">{caps.map(c => <div class="chip" key={c.id}><b>{c.tag}</b><span>{c.text}</span></div>)}</div>;
}
