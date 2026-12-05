// Typed client for API.md v1. Never call an endpoint that is not in API.md.
export type Action = "turn_left" | "turn_right" | "look_up" | "look_down" | "close_eyes" | "open_eyes";
export type Mode = "login" | "enroll";

export interface Targets { turn_yaw_deg: number; look_pitch_deg: number; ear_closed: number; ear_open: number }
export interface Capture { baseline_frames: number; frames_per_step: number; frame_interval_ms: number; max_side: number }
export interface Challenge {
  token: string; challenge_id: string; mode: Mode; username: string; actions: Action[]; phrases: string[];
  expires_at: number; ttl_s: number; capture: Capture; targets: Targets; replaces_existing?: boolean;
}
export interface Stats { attempts: number; granted: number; denied: number; spoof_detected: number; enrollments: number }
export interface Health { status: string; ready: boolean; models: Record<string, boolean>; enrolled_users: number; uptime_s?: number; version?: string }
export interface Config {
  decision: { face_threshold: number; voice_threshold: number; margin: number; far_target: number; face_model: string; voice_model: string; rule: string };
  liveness: { turn_yaw_deg: number; look_pitch_deg: number; ear_closed: number; ear_open: number; challenge_ttl_s: number };
  pad?: { voice_real_min?: number; voice_real_label?: string; voice_real_strength?: string; same_person_min?: number };
  capture: { jpeg_quality: number; audio_sample_rate: number; max_audio_s: number; enroll_phrases: number; max_side: number };
  eval?: { available: boolean; test_far: number; test_frr: number; n_test_identities: number };
}
export interface Baseline {
  ok: boolean; face?: { box: number[]; confidence: number; count: number }; pose?: { yaw: number; pitch: number; roll: number };
  ear?: { left: number; right: number; mean: number }; quality?: { brightness: number; sharpness: number; face_size: number; issues: string[] }; message: string; tries_left?: number;
}
export interface Factor { score: number | null; threshold: number; percent: number | null; passed: boolean }
export interface Decision {
  granted: boolean; verdict: string; reason_code: string; reason: string; username: string;
  face: Factor; voice: Factor; liveness: { passed: boolean }; best_match?: { passed: boolean; margin: number | null; required_margin: number }; elapsed_ms?: number;
}
export interface StepResult {
  index: number; action: Action; passed: boolean; measured: Record<string, number>; required: Record<string, number>;
  geometry?: { nose_shift: number; consistent: boolean }; same_person?: { similarity: number; passed: boolean };
  retries_left: number; message: string; attempt_over?: boolean; decision?: Decision; enrolled?: boolean;
}
export interface Check { key: string; label: string; passed: boolean; score: number; threshold: number; detail: string; reason?: string }
export interface FaceResult {
  liveness: { passed: boolean; verdict: string; reason: string; checks: Check[] };
  face: { frames_used: number; embedding_preview: { dims: number; values: number[] } };
  next: "voice" | "denied"; attempt_over?: boolean; decision?: Decision; voice_expires_at?: number; voice_ttl_s?: number;
}
export interface VoiceResult {
  phrase_index: number;
  retry_same_index?: boolean;
  voice: {
    duration_s: number; expected: string; heard: string; phrase_check: { passed: boolean; edit_distance: number; max_errors?: number };
    synthetic: { real_prob: number; threshold: number; passed: boolean; strength?: string; label?: string };
    waveform: { points: number; min: number[]; max: number[] };
    spectrogram: { n_mels: number; frames: number; hop_ms: number; data: string };
    mfcc: { n: number; means: number[]; frames: number[][] };
    embedding_preview: { dims: number; values: number[] };
  };
  enroll: { phrases_done: number; phrases_needed: number; enrolled: boolean; retry_same_index?: boolean } | null;
  decision: Decision | null;
}

export class ApiError extends Error {
  constructor(public status: number, public code: string, message: string, public retryAfter?: number, public diagnostics?: Record<string, any>) { super(message); }
}

async function call<T>(path: string, init: RequestInit = {}, token?: string): Promise<T> {
  const headers = new Headers(init.headers);
  if (token) headers.set("X-Challenge", token);
  if (init.body && typeof init.body === "string") headers.set("Content-Type", "application/json");
  let r: Response;
  try { r = await fetch(path, { ...init, headers }); }
  catch { throw new ApiError(0, "unreachable", "The DualKey server is not answering."); }
  let j: any = null;
  try { j = await r.json(); } catch { /* non-JSON */ }
  if (!r.ok) {
    const e = j?.error ?? {};
    const ra = e.retry_after ?? (Number(r.headers.get("Retry-After")) || undefined);
    if (!j && r.status >= 500) throw new ApiError(0, "unreachable", "The DualKey server is not answering.");
    throw new ApiError(r.status, e.code ?? "http_" + r.status, e.message ?? `Server error ${r.status}`, ra, e.diagnostics);
  }
  return j as T;
}

const frames = (blobs: Blob[], hints?: object) => {
  const f = new FormData();
  blobs.forEach((b, i) => f.append("frames", b, `f${i}.jpg`));
  if (hints) f.append("hints", JSON.stringify(hints));
  return f;
};

export const api = {
  health: () => call<Health>("/api/health"),
  config: () => call<Config>("/api/config"),
  stats: () => call<Stats>("/api/stats"),
  challenge: (mode: Mode, username: string, replace = false) => call<Challenge>("/api/challenge", { method: "POST", body: JSON.stringify({ mode, username, replace }) }),
  baseline: (t: string, b: Blob[], hints?: object) => call<Baseline>("/api/attempt/baseline", { method: "POST", body: frames(b, hints) }, t),
  step: (t: string, i: number, b: Blob[], hints?: object) => call<StepResult>(`/api/attempt/step/${i}`, { method: "POST", body: frames(b, hints) }, t),
  face: (t: string) => call<FaceResult>("/api/attempt/face", { method: "POST" }, t),
  voice: (t: string, wav: Blob, phraseIndex: number) => {
    const f = new FormData(); f.append("audio", wav, `p${phraseIndex}.wav`); f.append("phrase_index", String(phraseIndex));
    return call<VoiceResult>("/api/attempt/voice", { method: "POST", body: f }, t);
  },
};

export const decodeSpec = (s: string) => Uint8Array.from(atob(s), c => c.charCodeAt(0));
