// Step 1: face lock + randomized liveness challenge, drawn live over the camera feed.
import { useEffect, useRef, useState } from "preact/hooks";
import { api, ApiError, type Action, type Challenge, type Decision, type FaceResult, type Mode } from "../lib/api";
import { grabFrame } from "../lib/camera";
import { loadTracker, type Metrics, type Tracker } from "../lib/tracker";
import { caption, T, reduced } from "../lib/demo";
import { stageEls } from "../lib/stage";
import { ActionIcon } from "../ui/icons";
import { LiveWarning } from "../ui/errors";
import { Steps } from "./common";

const PROMPT: Record<Action, [string, string, string]> = {
  turn_left: ["Turn your head left", "Slowly, until the ring fills", "A photo can't turn its head. The server checks the 3-D shift of your nose against your eyes."],
  turn_right: ["Turn your head right", "Slowly, until the ring fills", "Turning reveals depth: a flat picture keeps the same geometry, a real head doesn't."],
  look_up: ["Look up", "Tilt your chin up until the ring fills", "Looking up changes the head pitch the server measures from the frames."],
  look_down: ["Look down", "Tilt your chin down until the ring fills", "The order of actions is random every time, so a pre-recorded video can't follow it."],
  close_eyes: ["Close your eyes", "Keep them closed until you hear the beep", "Eye aspect ratio (EAR) drops when the eyelids close. Printed photos can't blink."],
  open_eyes: ["Open your eyes", "Look at the camera again", "EAR recovers when the eyes open: a live blink, verified on the server."],
};
const ISSUE: Record<string, string> = { too_dark: "Too dark: face a light", too_bright: "Too bright: move away from direct light", too_far: "Move a little closer",
  too_close: "Move back a little", not_frontal: "Look straight at the camera", eyes_closed: "Keep your eyes open", blurry: "Hold still: the image is blurry" };

// test-only: ?autopilot fills each action ring over time so headless screenshot runs (fake camera) can finish.
// It never changes a decision: the server re-checks every frame.
const AUTO = /[?&]autopilot(?:[=&]|$)/.test(location.search);

type Phase = "loading" | "lock" | "locking" | "locked" | "action" | "sending" | "verified" | "checking";

interface Props { ch: Challenge; mode: Mode; onLiveness: (f: FaceResult) => void; onDecision: (d: Decision) => void; onError: (e: unknown) => void; onCancel: () => void }

let beepCtx: AudioContext | null = null;
function beep() {
  try {
    beepCtx ??= new AudioContext();
    const o = beepCtx.createOscillator(), g = beepCtx.createGain(); o.frequency.value = 880; g.gain.value = .12;
    o.connect(g); g.connect(beepCtx.destination); o.start(); g.gain.exponentialRampToValueAtTime(.001, beepCtx.currentTime + .35); o.stop(beepCtx.currentTime + .36);
  } catch { /* no audio */ }
}

export function FaceStep({ ch, mode, onLiveness, onDecision, onError, onCancel }: Props) {
  const [phase, setPhase] = useState<Phase>("loading");
  const [idx, setIdx] = useState(0);
  const [prog, setProg] = useState(0);
  const [note, setNote] = useState<[string, string] | null>(null);
  const [warn, setWarn] = useState<null | "no_face" | "multi_face" | "bad_light">(null);
  const st = useRef({ phase: "loading" as Phase, idx: 0, base: { yaw: 0, pitch: 0, ear: .28 }, m: null as Metrics | null, holdFrom: 0, okSince: 0,
    noFace: 0, multi: 0, dark: 0, baseTries: 0, meshIn: 0, box: null as number[] | null, progQ: 0, actStart: 0 }).current;
  const rd = useRef<Record<string, HTMLElement | null>>({}).current;
  const go = (p: Phase) => { st.phase = p; setPhase(p); };

  useEffect(() => {
    caption("FACE", "The browser tracks 478 face points live, 30 times a second. These are hints only: the server re-checks everything from the photos.");
    let alive = true, raf = 0, tr: Tracker | null = null, lastDet = 0, ts = 0, detMs = 0, lastCount = 0, extra = 0, counting = false, frames = 0, fpsT = performance.now(), fps = 0;
    const video = stageEls.video!, cv = stageEls.hud!, g = cv.getContext("2d")!;
    const xs = new Float32Array(478), ys = new Float32Array(478), tgt = [0, 0, 0, 0];
    loadTracker().then(t => { if (!alive) return; tr = t; go("lock"); }).catch(e => alive && onError(Object.assign(e, { name: "tracker" })));

    const loop = (now: number) => {
      if (!alive) return;
      raf = requestAnimationFrame(loop);
      if (tr && video.readyState >= 2 && !counting && now - lastCount > 1200) {
        // about once a second, in place of one tracking step: count every face in view (the tracker follows only one)
        lastCount = now; counting = true;
        tr.countFaces(video).then(n => { extra = n; }).catch(() => {}).finally(() => { counting = false; lastCount = performance.now(); });
      } else if (tr && video.readyState >= 2 && now - lastDet >= 32) {
        lastDet = now; ts = Math.max(ts + 1, Math.round(now));
        const t0 = performance.now();
        try { st.m = tr.detect(video, ts); } catch { st.m = null; }
        detMs = detMs * .9 + (performance.now() - t0) * .1;
        frames++; if (now - fpsT > 1000) { fps = frames * 1000 / (now - fpsT); frames = 0; fpsT = now; }
        if (extra > 1 && st.m) st.m.faces = Math.max(st.m.faces, extra);
        logic(now);
        readouts(fps);
      }
      draw(now);
    };
    raf = requestAnimationFrame(loop);

    function logic(now: number) {
      const m = st.m!;
      // live warnings (non-blocking): no face, several faces, bad lighting
      st.noFace = m.faces === 0 ? st.noFace || now : 0;
      st.multi = m.faces > 1 ? st.multi || now : 0;
      st.dark = (m.faces === 1 && (m.bright < .16 || m.bright > .92)) || (m.faces === 0 && m.bright < .1) ? st.dark || now : 0;
      const w = st.multi && now - st.multi > 400 ? "multi_face" : st.dark && now - st.dark > 1200 ? "bad_light" : st.noFace && now - st.noFace > 1500 ? "no_face" : null;
      setWarn(w);
      if (st.phase === "lock") {
        const ok = m.faces === 1 && !w && (AUTO || Math.abs(m.yaw) < 14) && Math.abs(m.pitch) < 16 && m.blink < .5;
        st.okSince = ok ? st.okSince || now : 0;
        if (ok && now - st.okSince > T(700)) baseline();
      } else if (st.phase === "action") {
        const p = w ? 0 : AUTO ? (now - st.actStart) / T(1600) : progress(ch.actions[st.idx], m);
        const q = Math.round(Math.min(1, p) * 50) / 50; if (q !== st.progQ) { st.progQ = q; setProg(q); }
        if (p >= 1) { st.holdFrom ||= now; if (now - st.holdFrom > 180) step(); } else st.holdFrom = 0;
      }
    }

    function progress(a: Action, m: Metrics) {
      if (m.faces !== 1) return 0;
      const t = ch.targets, b = st.base, dy = m.yaw - b.yaw, dp = m.pitch - b.pitch;
      const yawNeed = t.turn_yaw_deg + 4, pitchNeed = t.look_pitch_deg + 3; // small margin over the server target
      switch (a) {
        case "turn_left": return dy / yawNeed;
        case "turn_right": return -dy / yawNeed;
        case "look_up": return dp / pitchNeed;
        case "look_down": return -dp / pitchNeed;
        case "close_eyes": return Math.max(m.blink / .6, (b.ear - m.ear) / (b.ear * .45));
        case "open_eyes": return m.blink < .4 ? m.ear / (b.ear * .85) : 0;
      }
    }

    async function burst(n: number, gap: number) {
      const out: Blob[] = [], ms: Metrics[] = [];
      for (let i = 0; i < n; i++) { if (i) await new Promise(r => setTimeout(r, gap)); out.push(await grabFrame(video, ch.capture.max_side)); if (st.m) ms.push(st.m); }
      const avg = (k: "yaw" | "pitch" | "ear") => ms.length ? ms.reduce((s, m) => s + m[k], 0) / ms.length : 0;
      return { blobs: out, hint: { yaw: +avg("yaw").toFixed(2), pitch: +avg("pitch").toFixed(2), ear: +avg("ear").toFixed(3) } };
    }

    async function baseline() {
      go("locking"); setNote(["Hold still", "Locking on to your face"]);
      try {
        const { blobs, hint } = await burst(ch.capture.baseline_frames, ch.capture.frame_interval_ms);
        const r = await api.baseline(ch.token, blobs, hint);
        if (!alive) return;
        if (!r.ok) {
          const tl = r.tries_left;
          if (++st.baseTries >= 3 || tl === 0) { onError(new ApiError(400, "baseline", (ISSUE[r.quality?.issues?.[0] ?? ""] ? ISSUE[r.quality!.issues[0]] + ". " : "") + (r.message || ""))); return; }
          setNote([ISSUE[r.quality?.issues?.[0] ?? ""] ?? r.message ?? "Try again", `Server: ${r.message}`]); st.okSince = 0; go("lock"); return;
        }
        st.base = { yaw: hint.yaw, pitch: hint.pitch, ear: Math.max(.15, hint.ear) };
        go("locked"); setNote(null);
        caption("LOCK", `Face locked. Server measured yaw ${r.pose?.yaw.toFixed(1)}°, pitch ${r.pose?.pitch.toFixed(1)}°, EAR ${r.ear?.mean.toFixed(2)} as your reference.`);
        setTimeout(() => { if (alive) startAction(0); }, T(1100));
      } catch (e) {
        if (!alive) return;
        if (e instanceof ApiError && e.code === "no_face") {
          const dg = e.diagnostics, dark = dg && typeof dg.mean_brightness === "number" && dg.mean_brightness < .15;
          const tip = dark ? `Too dark for the server (brightness ${Math.round(dg!.mean_brightness * 100)}%). Face a lamp or window.` : e.message;
          if (++st.baseTries < 3 && dg?.tries_left !== 0) { setNote([dark ? "More light, please" : "The server couldn't see your face clearly", tip]); st.okSince = 0; go("lock"); return; }
          onError(new ApiError(422, "baseline", tip)); return;
        }
        onError(e);
      }
    }

    function startAction(i: number) {
      st.idx = i; setIdx(i); st.holdFrom = 0; st.actStart = performance.now(); st.progQ = 0; setProg(0); go("action");
      caption(`ACTION ${i + 1}/4`, PROMPT[ch.actions[i]][2]);
    }

    async function step() {
      const i = st.idx, a = ch.actions[i];
      go("sending");
      try {
        const { blobs, hint } = await burst(ch.capture.frames_per_step, ch.capture.frame_interval_ms);
        if (a === "close_eyes") beep();
        const r = await api.step(ch.token, i, blobs, hint);
        if (!alive) return;
        if (r.passed) {
          go("verified"); setNote(null);
          setTimeout(() => { if (!alive) return; i + 1 < ch.actions.length ? startAction(i + 1) : face(); }, T(650));
        } else if (r.attempt_over) {
          onDecision(r.decision ?? { granted: false, verdict: "ENROLLMENT FAILED", reason_code: "challenge_failed", reason: r.message || `The "${a.replace("_", " ")}" action was not seen by the server`,
            username: ch.username, face: { score: null, threshold: 0, percent: null, passed: false }, voice: { score: null, threshold: 0, percent: null, passed: false }, liveness: { passed: false } });
        } else {
          setNote(["Not quite. Once more", r.message]); startAction(i);
        }
      } catch (e) { if (alive) onError(e); }
    }

    async function face() {
      go("checking"); caption("SERVER", "Now the server runs the anti-spoof checks on every frame: print/screen texture, moiré, glare, micro-movement, 3-D geometry.");
      try { const r = await api.face(ch.token); if (alive) onLiveness(r); }
      catch (e) { if (alive) onError(e); }
    }

    function readouts(fps: number) {
      const m = st.m, set = (k: string, v: string) => { const el = rd[k]; if (el && el.textContent !== v) el.textContent = v; };
      const bar = (k: string, v: number) => { const el = rd[k]; if (el) el.style.transform = `scaleX(${Math.max(0, Math.min(1, v))})`; };
      const on = m && m.faces > 0;
      const dy = on ? m!.yaw - st.base.yaw : 0, dp = on ? m!.pitch - st.base.pitch : 0;
      set("yaw", on ? `${m!.yaw >= 0 ? "+" : ""}${m!.yaw.toFixed(1)}°` : "–"); bar("yawB", Math.abs(dy) / (ch.targets.turn_yaw_deg + 4));
      set("pitch", on ? `${m!.pitch >= 0 ? "+" : ""}${m!.pitch.toFixed(1)}°` : "–"); bar("pitchB", Math.abs(dp) / (ch.targets.look_pitch_deg + 3));
      set("ear", on ? m!.ear.toFixed(3) : "–"); bar("earB", on ? m!.ear / .4 : 0);
      set("fps", `${fps.toFixed(0)} fps`); set("ms", `${detMs.toFixed(0)} ms ${tr!.delegate}`); set("pts", on ? String(m!.lm!.length) : "0");
      set("tex", on ? m!.sharp.toFixed(2) : "–"); bar("texB", on ? m!.sharp : 0);
      set("moi", on ? m!.moire.toFixed(2) : "–"); bar("moiB", on ? m!.moire : 0);
      set("gla", on ? m!.glare.toFixed(2) : "–"); bar("glaB", on ? m!.glare : 0);
      set("mot", on ? m!.motion.toFixed(2) : "–"); bar("motB", on ? m!.motion : 0);
    }

    function draw(now: number) {
      const d = Math.min(devicePixelRatio || 1, 2), W = cv.clientWidth, H = cv.clientHeight;
      if (cv.width !== Math.round(W * d) || cv.height !== Math.round(H * d)) { cv.width = Math.round(W * d); cv.height = Math.round(H * d); }
      g.setTransform(d, 0, 0, d, 0, 0); g.clearRect(0, 0, W, H);
      const m = st.m; if (!m || !m.lm || !tr || m.faces < 1) { st.meshIn = Math.max(0, st.meshIn - .08); return; }
      st.meshIn = Math.min(1, st.meshIn + .04 / (document.documentElement.classList.contains("demo") ? 1.6 : 1));
      const vw = video.videoWidth || 1, vh = video.videoHeight || 1, s = Math.max(W / vw, H / vh), ox = (W - vw * s) / 2, oy = (H - vh * s) / 2;
      const X = (x: number) => W - (ox + x * vw * s), Y = (y: number) => oy + y * vh * s;
      // preallocated screen-space buffers: no per-frame allocations in the 60 fps draw loop
      const lm = m.lm, n = lm.length; let bx0 = 1e9, bx1 = -1e9, by0 = 1e9, by1 = -1e9;
      for (let i = 0; i < n; i++) { const x = X(lm[i].x), y = Y(lm[i].y); xs[i] = x; ys[i] = y; if (x < bx0) bx0 = x; if (x > bx1) bx1 = x; if (y < by0) by0 = y; if (y > by1) by1 = y; }
      const locked = st.phase !== "lock" && st.phase !== "locking", good = st.phase === "verified" || st.phase === "locked";
      const col = good ? "61,220,151" : "56,214,232", a = st.meshIn;
      // mesh "draws in": the tessellation fades in, then the contours
      g.lineWidth = .55; g.strokeStyle = `rgba(${col},${.28 * a})`; g.beginPath();
      for (const e of tr.edges) { g.moveTo(xs[e.start], ys[e.start]); g.lineTo(xs[e.end], ys[e.end]); } g.stroke();
      g.lineWidth = 1.4; g.strokeStyle = `rgba(176,140,255,${.85 * a})`; g.beginPath();
      for (const e of tr.contours) { g.moveTo(xs[e.start], ys[e.start]); g.lineTo(xs[e.end], ys[e.end]); } g.stroke();
      // face box (in screen space), brackets snap towards it
      const pad = 18; tgt[0] = bx0 - pad; tgt[1] = by0 - pad; tgt[2] = bx1 + pad; tgt[3] = by1 + pad;
      if (!st.box) st.box = [0, 0, W, H];
      const k = locked ? .35 : .18; for (let i = 0; i < 4; i++) st.box[i] += (tgt[i] - st.box[i]) * k;
      const [x0, y0, x1, y1] = st.box, L = Math.min(x1 - x0, y1 - y0) * .2;
      // scan band sweeping the face
      if (!reduced()) {
        const band = y0 + ((now / T(1800)) % 1) * (y1 - y0);
        g.fillStyle = "#fff";
        for (let i = 0; i < n; i += 2) if (Math.abs(ys[i] - band) < 10) { g.globalAlpha = (1 - Math.abs(ys[i] - band) / 10) * a; g.fillRect(xs[i] - 1, ys[i] - 1, 2, 2); }
        g.globalAlpha = 1;
        const gr = g.createLinearGradient(x0, 0, x1, 0); gr.addColorStop(0, `rgba(${col},0)`); gr.addColorStop(.5, `rgba(${col},.9)`); gr.addColorStop(1, `rgba(${col},0)`);
        g.strokeStyle = gr; g.lineWidth = 2; g.beginPath(); g.moveTo(x0, band); g.lineTo(x1, band); g.stroke();
      }
      g.strokeStyle = `rgb(${col})`; g.lineWidth = 3; g.shadowColor = `rgb(${col})`; g.shadowBlur = 10; g.beginPath();
      g.moveTo(x0, y0 + L); g.lineTo(x0, y0); g.lineTo(x0 + L, y0); g.moveTo(x1 - L, y0); g.lineTo(x1, y0); g.lineTo(x1, y0 + L);
      g.moveTo(x1, y1 - L); g.lineTo(x1, y1); g.lineTo(x1 - L, y1); g.moveTo(x0 + L, y1); g.lineTo(x0, y1); g.lineTo(x0, y1 - L); g.stroke(); g.shadowBlur = 0;
      g.font = "600 12px 'JetBrains Mono', monospace"; g.fillStyle = `rgb(${col})`;
      g.fillText(locked ? `● FACE LOCKED · ${ch.username.toUpperCase()}` : "◌ ACQUIRING…", x0, y0 - 10);
      g.fillStyle = "rgba(234,240,255,.7)";
      g.fillText(`YAW ${m.yaw.toFixed(0).padStart(3)}°  PITCH ${m.pitch.toFixed(0).padStart(3)}°  EAR ${m.ear.toFixed(2)}`, x0, y1 + 20);
    }

    return () => { alive = false; cancelAnimationFrame(raf); g.clearRect(0, 0, cv.width, cv.height); };
  }, []);

  const a = ch.actions[idx];
  const r = (k: string) => (el: HTMLElement | null) => { rd[k] = el; };
  const WARN_SHORT = { no_face: "Bring your face into view to continue", multi_face: "Only one person in view to continue", bad_light: "Fix the lighting to continue" };
  const prompt = warn && (phase === "lock" || phase === "action") ? ["Paused", WARN_SHORT[warn], "warn"]
    : phase === "loading" ? ["Loading face engine", "478-point tracker · runs locally in your browser", "warn"]
    : phase === "lock" ? (note ? [note[0], note[1], "warn"] : ["Look straight at the camera", "Hold still for the face lock", ""])
    : phase === "locking" ? ["Hold still", "Capturing your reference frames", ""]
    : phase === "locked" ? ["Face locked", `Challenge: ${ch.actions.length} random actions`, "ok"]
    : phase === "verified" ? ["Verified ✓", "The server confirmed this action", "ok"]
    : phase === "checking" ? ["Running anti-spoof checks", "Texture · moiré · glare · micro-movement · 3-D geometry", ""]
    : phase === "sending" ? [PROMPT[a][0], "Hold it… capturing", "ok"]
    : [PROMPT[a][0], note ? note[0] + " · " + PROMPT[a][1] : PROMPT[a][1], note ? "warn" : ""];
  const showAction = phase === "action" || phase === "sending" || phase === "verified";

  return (
    <>
      <Steps at={0} mode={mode} />
      {(phase === "loading" || phase === "lock") && <div class="facechip" key={phase}>{phase === "loading" ? "Initialising tracker" : "Acquiring face"}</div>}
      <aside class="glass readouts" aria-label="Live head pose">
        <h4>Live tracking</h4>
        <div class="rd"><span>Yaw (turn)</span><b ref={r("yaw")}>–</b><div class="meter"><i ref={r("yawB")} /></div></div>
        <div class="rd"><span>Pitch (tilt)</span><b ref={r("pitch")}>–</b><div class="meter"><i ref={r("pitchB")} /></div></div>
        <div class="rd"><span>EAR (eyes)</span><b ref={r("ear")}>–</b><div class="meter"><i ref={r("earB")} /></div></div>
        <div class="rd"><span>Points</span><b ref={r("pts")}>–</b></div>
        <div class="rd"><span>Tracking</span><b ref={r("fps")}>–</b></div>
        <div class="rd"><span>Model</span><b ref={r("ms")} style={{ fontSize: 14 }}>–</b></div>
      </aside>
      <aside class="glass passive" aria-label="Passive checks">
        <h4>Passive checks</h4>
        <div class="rd"><span>Texture detail</span><b ref={r("tex")}>–</b><div class="meter c"><i ref={r("texB")} /></div></div>
        <div class="rd"><span>Moiré (screen)</span><b ref={r("moi")}>–</b><div class="meter c"><i ref={r("moiB")} /></div></div>
        <div class="rd"><span>Glare</span><b ref={r("gla")}>–</b><div class="meter c"><i ref={r("glaB")} /></div></div>
        <div class="rd"><span>Micro-movement</span><b ref={r("mot")}>–</b><div class="meter c"><i ref={r("motB")} /></div></div>
        <div class="note">Live browser estimates. The server re-measures every frame and decides.</div>
      </aside>
      <div class={"glass prompt " + prompt[2]} role="status" aria-live="polite">
        {showAction ? <ActionIcon action={a} progress={phase === "action" ? prog : 1} ok={phase !== "action"} />
          : <ActionIcon action={phase === "locked" ? "lock" : "scan"} progress={phase === "locked" ? 1 : phase === "locking" ? .6 : 0} ok={phase === "locked"} />}
        <div class="swap" key={prompt[0] + idx}>
          <h2>{prompt[0]}</h2>
          <p>{prompt[1]}</p>
        </div>
        <span class="count">{showAction ? `${idx + 1} / ${ch.actions.length}` : ""}</span>
        <button class="btn small" onClick={onCancel} aria-label="Cancel">Esc</button>
      </div>
      {warn && phase !== "loading" && <LiveWarning kind={warn} />}
    </>
  );
}
