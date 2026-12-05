// Friendly, animated error states. Every message says what happened and what to do next.
import { useEffect, useState } from "preact/hooks";

export type ErrKind =
  | "no_camera" | "blocked_camera" | "busy_camera" | "unknown_camera" | "no_mic" | "blocked_mic" | "busy_mic" | "unknown_mic" | "insecure"
  | "unreachable" | "warming_up" | "locked_out" | "rate_limited" | "expired" | "tracker" | "generic"
  | "bad_light" | "no_face" | "multi_face" | "baseline" | "account";

const COPY: Record<ErrKind, [string, string, Glyph]> = {
  no_camera: ["No camera found", "DualKey needs a webcam to see your face. Plug one in, then try again.", "cam"],
  blocked_camera: ["Camera access is blocked", "Click the camera icon on the left of the address bar, choose Allow, then try again.", "cam"],
  busy_camera: ["The camera is busy", "Another app (Zoom, Teams, the Camera app) is using it. Close that app, then try again.", "cam"],
  unknown_camera: ["The camera did not start", "Unplug and reconnect the camera, then try again.", "cam"],
  no_mic: ["No microphone found", "DualKey needs a microphone to hear your voice. Connect one, then try again.", "mic"],
  blocked_mic: ["Microphone access is blocked", "Click the icon on the left of the address bar, allow the microphone, then try again.", "mic"],
  busy_mic: ["The microphone is busy", "Another app is using it. Close that app, then try again.", "mic"],
  unknown_mic: ["The microphone did not start", "Reconnect the microphone, then try again.", "mic"],
  insecure: ["Open DualKey on this computer", "Browsers only allow the camera on a secure page. Open http://localhost:8600 on this computer.", "lock"],
  unreachable: ["Can't reach the DualKey server", "The server isn't answering. Start it with run_dualkey.bat, then try again.", "server"],
  warming_up: ["Engines are warming up", "The AI models are still loading. This takes a few seconds; try again shortly.", "server"],
  locked_out: ["Too many failed attempts", "This account is locked for a moment to stop guessing attacks. You can try again when the timer ends.", "lock"],
  rate_limited: ["Slow down a little", "Too many requests in a minute from this computer. Wait for the timer, then try again.", "lock"],
  expired: ["The challenge expired", "Each challenge is valid for 90 seconds only, so a recording can't be reused later. Start again for a fresh one.", "clock"],
  tracker: ["The face engine didn't load", "The local face-tracking files failed to start. Reload the page and try again.", "face"],
  baseline: ["We couldn't get a clear look at you", "", "face"],
  account: ["This enrollment can't be used", "", "face"],
  generic: ["Something went wrong", "Please try again.", "face"],
  bad_light: ["Bad lighting", "Your face is too dark or too bright. Face a window or a lamp and avoid strong light from behind.", "sun"],
  no_face: ["No face detected", "Look straight at the camera and bring your face into the frame.", "face"],
  multi_face: ["More than one face", "Only one person can be in view. Ask others to step out of the frame.", "people"],
};

type Glyph = "cam" | "mic" | "server" | "lock" | "clock" | "face" | "sun" | "people";

export function ErrIcon({ g, tone = "#FF4D6D" }: { g: Glyph; tone?: string }) {
  const s = { fill: "none", stroke: "#EAF0FF", "stroke-width": 3, "stroke-linecap": "round", "stroke-linejoin": "round" } as const;
  const body: Record<Glyph, any> = {
    cam: <g {...s}><rect x="32" y="44" width="42" height="32" rx="6" /><path d="M74 54l14-8v28l-14-8" /><path d="M30 86L90 34" stroke={tone} /></g>,
    mic: <g {...s}><rect x="50" y="30" width="20" height="38" rx="10" /><path d="M40 60c0 11 9 20 20 20s20-9 20-20M60 80v10M50 90h20" /><path d="M34 88L86 34" stroke={tone} /></g>,
    server: <g {...s}><rect x="34" y="34" width="52" height="20" rx="4" /><rect x="34" y="62" width="52" height="20" rx="4" /><path d="M44 44h2M44 72h2" /><path d="M70 44h8M70 72h8" stroke={tone} /></g>,
    lock: <g {...s}><rect x="38" y="56" width="44" height="32" rx="6" /><path d="M46 56v-8a14 14 0 0 1 28 0v8" /><path d="M60 68v8" stroke={tone} /></g>,
    clock: <g {...s}><circle cx="60" cy="60" r="26" /><path d="M60 46v14l10 6" stroke={tone} /></g>,
    face: <g {...s}><path d="M36 48v-8a6 6 0 0 1 6-6h8M70 34h8a6 6 0 0 1 6 6v8M84 72v8a6 6 0 0 1-6 6h-8M50 86h-8a6 6 0 0 1-6-6v-8" /><path d="M52 56v2M68 56v2" /><path d="M52 72c5-4 11-4 16 0" stroke={tone} /></g>,
    sun: <g {...s}><circle cx="60" cy="60" r="12" /><path d="M60 34v6M60 80v6M34 60h6M80 60h6M42 42l4 4M74 74l4 4M42 78l4-4M74 46l4-4" stroke={tone} /></g>,
    people: <g {...s}><circle cx="48" cy="50" r="9" /><path d="M32 82c0-10 7-16 16-16s16 6 16 16" /><circle cx="74" cy="50" r="9" stroke={tone} /><path d="M66 68c3-2 5-2 8-2 9 0 16 6 16 16" stroke={tone} /></g>,
  };
  return (
    <svg class="ico" viewBox="0 0 120 120" aria-hidden="true">
      <circle class="pulse" cx="60" cy="60" r="44" fill="none" stroke={tone} stroke-width="2" />
      <circle cx="60" cy="60" r="44" fill="rgba(10,15,31,.7)" stroke={tone} stroke-opacity=".4" stroke-width="2" />
      <g class="shake">{body[g]}</g>
    </svg>
  );
}

export function ErrorView({ kind, message, retryAfter, onRetry, onHome }: { kind: ErrKind; message?: string; retryAfter?: number; onRetry?: () => void; onHome: () => void }) {
  const [title, text, g] = COPY[kind] ?? COPY.generic;
  const [left, setLeft] = useState(retryAfter ?? 0);
  useEffect(() => {
    if (!retryAfter) return;
    const end = Date.now() + retryAfter * 1000;
    const id = setInterval(() => { const l = Math.max(0, Math.ceil((end - Date.now()) / 1000)); setLeft(l); if (!l) clearInterval(id); }, 250);
    return () => clearInterval(id);
  }, [retryAfter]);
  const mm = `${Math.floor(left / 60)}:${String(left % 60).padStart(2, "0")}`;
  return (
    <div class="center">
      <div class="glass err swap" role="alert">
        <ErrIcon g={g} tone={kind === "warming_up" || kind === "expired" || kind === "baseline" ? "#FFC86B" : "#FF4D6D"} />
        <h2>{title}</h2>
        {retryAfter ? <div class="countdown mono" aria-live="polite">{mm}</div> : null}
        <p>{(kind === "generic" || kind === "baseline" || kind === "account") && message ? message : text}</p>
        <div class="row">
          <button class="btn" onClick={onHome}>Back to start</button>
          {onRetry && <button class="btn primary" onClick={onRetry} disabled={left > 0}>{left > 0 ? `Wait ${mm}` : "Try again"}</button>}
        </div>
      </div>
    </div>
  );
}

/** Non-blocking warning shown over the live camera while a condition lasts (bad light, no face, several faces). */
export function LiveWarning({ kind }: { kind: "bad_light" | "no_face" | "multi_face" }) {
  const [title, text, g] = COPY[kind];
  return (
    <div class="center" style={{ pointerEvents: "none", zIndex: 25 }}>
      <div class="glass err swap" style={{ width: "min(440px,90vw)", padding: "24px 26px" }} role="status">
        <ErrIcon g={g} tone="#FFC86B" />
        <h2 style={{ color: "var(--warn)" }}>{title}</h2>
        <p style={{ margin: 0 }}>{text}</p>
      </div>
    </div>
  );
}
