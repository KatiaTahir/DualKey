// Mock DualKey backend that follows API.md v1 exactly, for UI work and screenshots while the real engine is not running.
// It serves ../dist and /api on http://127.0.0.1:${PORT||8610}. Voice visuals are computed from the real uploaded WAV.
// Scenario by username: "spoof*" -> SPOOF DETECTED, "denied*" -> voice mismatch, "locked*" -> 429 locked_out,
// "taken*" -> 409 username_taken (enroll), "warm*" -> 503 warming_up, "fail*" -> step fails twice; anything else passes.
import http from "node:http";
import fs from "node:fs";
import path from "node:path";
import crypto from "node:crypto";
import zlib from "node:zlib";
import { fileURLToPath } from "node:url";

const PORT = +(process.env.PORT || 8610);
const DIST = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../dist");
const SLOW = +(process.env.MOCK_DELAY || 350);
const attempts = new Map(); // token -> state
const stats = { attempts: 0, granted: 0, denied: 0, spoof_detected: 0, enrollments: 0 };
const ACTIONS = ["turn_left", "turn_right", "look_up", "look_down", "close_eyes", "open_eyes"];
const CFG = {
  version: "1.0.0-mock",
  decision: { rule: "liveness AND face>=T_f AND voice>=T_v AND claimed user is best match by margin", face_threshold: 0.23, voice_threshold: 0.225, duplicate_face_threshold: 0.30, margin: 0.05, far_target: 0.001,
    face_model: "ArcFace (InsightFace w600k_r50, non-commercial licence)", voice_model: "ECAPA-TDNN (VoxCeleb)" },
  liveness: { turn_yaw_deg: 15, look_pitch_deg: 10, ear_closed: 0.17, ear_open: 0.23, challenge_ttl_s: 90, actions: ACTIONS },
  pad: { texture_min: 0.5, moire_max: 0.45, glare_max: 0.06, micro_motion_min: 0.3, same_person_min: 0.35, voice_real_min: 0.0006, voice_real_label: "Synthetic-voice screen (advisory strength: caught 50% of 20 TTS clips in our test)", voice_real_strength: "advisory", phrase_max_errors: 1 },
  capture: { baseline_frames: 3, frames_per_step: 3, frame_interval_ms: 120, max_side: 640, jpeg_quality: 0.85, audio_sample_rate: 16000, max_audio_s: 15, enroll_phrases: 3 },
  rate_limit: { ip_per_minute: 30, user_failures: 5, user_window_s: 600 },
  eval: { available: false, test_far: 0, test_frr: 0, n_test_identities: 35, source: "eval/report.json" },
  demo: { show_scores: true, show_reasons: true },
};

const send = (res, code, obj, headers = {}) => { res.writeHead(code, { "Content-Type": "application/json", ...headers }); res.end(JSON.stringify(obj)); };
const err = (res, code, c, message, retry) => send(res, code, { error: { code: c, message, ...(retry ? { retry_after: retry } : {}) } }, retry ? { "Retry-After": String(retry) } : {});
const body = req => new Promise(r => { const b = []; req.on("data", d => b.push(d)); req.on("end", () => r(Buffer.concat(b))); });
const wait = ms => new Promise(r => setTimeout(r, ms));
const shuffle = a => { for (let i = a.length - 1; i > 0; i--) { const j = crypto.randomInt(i + 1); [a[i], a[j]] = [a[j], a[i]]; } return a; };

function multipart(buf, ct) {
  const m = /boundary=(?:"([^"]+)"|([^;]+))/.exec(ct || ""); if (!m) return [];
  const b = Buffer.from("--" + (m[1] || m[2])), parts = []; let i = buf.indexOf(b);
  while (i >= 0) { const n = buf.indexOf(b, i + b.length); if (n < 0) break; const p = buf.subarray(i + b.length + 2, n - 2), h = p.indexOf("\r\n\r\n");
    const head = p.subarray(0, h).toString(), name = /name="([^"]+)"/.exec(head)?.[1]; parts.push({ name, data: p.subarray(h + 4) }); i = n; }
  return parts;
}

function pickActions() {
  // 4 of 6; close_eyes always directly followed by open_eyes
  const blocks = shuffle([["turn_left"], ["turn_right"], ["look_up"], ["look_down"], ["close_eyes", "open_eyes"]]);
  const out = []; for (const b of blocks) if (out.length + b.length <= 4) out.push(...b);
  return out.slice(0, 4);
}
const digits = () => Array.from({ length: 6 }, () => crypto.randomInt(10)).join(" ");
const decision = (st, o) => ({ granted: false, verdict: "ACCESS DENIED", reason_code: "no_match", reason: "", username: st.username,
  face: { score: null, threshold: 0.23, percent: null, passed: false }, voice: { score: null, threshold: 0.225, percent: null, passed: false },
  liveness: { passed: false }, best_match: { passed: false, margin: null, required_margin: 0.05 }, elapsed_ms: 1200 + crypto.randomInt(700), ...o });
const factor = (s, t) => ({ score: s, threshold: t, percent: Math.round(100 * Math.max(0, Math.min(1, s))), passed: s >= t });

// ---- tiny DSP for the voice visuals (from the real uploaded WAV)
function readWav(buf) {
  let o = 12, sr = 16000, bits = 16, data = null;
  while (o + 8 <= buf.length) { const id = buf.toString("ascii", o, o + 4), sz = buf.readUInt32LE(o + 4);
    if (id === "fmt ") { sr = buf.readUInt32LE(o + 12); bits = buf.readUInt16LE(o + 22); } if (id === "data") { data = buf.subarray(o + 8, o + 8 + sz); break; } o += 8 + sz + (sz & 1); }
  if (!data) return { sr, x: new Float32Array(0) };
  const n = bits === 16 ? data.length / 2 : data.length / 4, x = new Float32Array(n);
  for (let i = 0; i < n; i++) x[i] = bits === 16 ? data.readInt16LE(i * 2) / 32768 : data.readFloatLE(i * 4);
  return { sr, x };
}
function fft(re, im) { const n = re.length; for (let i = 1, j = 0; i < n; i++) { let b = n >> 1; for (; j & b; b >>= 1) j ^= b; j ^= b; if (i < j) { [re[i], re[j]] = [re[j], re[i]]; [im[i], im[j]] = [im[j], im[i]]; } }
  for (let l = 2; l <= n; l <<= 1) { const a = -2 * Math.PI / l; for (let i = 0; i < n; i += l) for (let j = 0; j < l / 2; j++) { const c = Math.cos(a * j), s = Math.sin(a * j), k = i + j + l / 2;
    const vr = re[k] * c - im[k] * s, vi = re[k] * s + im[k] * c; re[k] = re[i + j] - vr; im[k] = im[i + j] - vi; re[i + j] += vr; im[i + j] += vi; } } }
function voiceVisuals(x, sr) {
  const pts = 400, min = [], max = [], bs = Math.max(1, Math.floor(x.length / pts));
  for (let p = 0; p < pts; p++) { let lo = 0, hi = 0; for (let i = p * bs; i < Math.min(x.length, (p + 1) * bs); i++) { lo = Math.min(lo, x[i]); hi = Math.max(hi, x[i]); } min.push(+lo.toFixed(4)); max.push(+hi.toFixed(4)); }
  const N = 1024, hop = Math.round(sr * .032), nm = 64, mel = f => 2595 * Math.log10(1 + f / 700), hz = m => 700 * (10 ** (m / 2595) - 1);
  const top = mel(Math.min(8000, sr / 2)), edges = Array.from({ length: nm + 2 }, (_, i) => Math.floor((N + 1) * hz(top * i / (nm + 1)) / sr));
  const frames = Math.max(1, Math.floor((x.length - N) / hop)), S = [], win = Float32Array.from({ length: N }, (_, i) => .5 - .5 * Math.cos(2 * Math.PI * i / (N - 1)));
  let peak = 1e-10;
  for (let f = 0; f < frames; f++) { const re = new Float32Array(N), im = new Float32Array(N); for (let i = 0; i < N; i++) re[i] = (x[f * hop + i] || 0) * win[i]; fft(re, im);
    const row = []; for (let m = 0; m < nm; m++) { const lo = edges[m], mid = Math.max(edges[m + 1], lo + 1), hi = Math.max(edges[m + 2], mid + 1); let e = 0;
      for (let k = lo; k < hi && k <= N / 2; k++) e += (k < mid ? (k - lo) / (mid - lo) : (hi - k) / (hi - mid)) * (re[k] ** 2 + im[k] ** 2); row.push(e); peak = Math.max(peak, e); } S.push(row); }
  const bytes = Buffer.alloc(frames * nm), logs = S.map(r => r.map(e => Math.log(e + 1e-10)));
  S.forEach((r, f) => r.forEach((e, m) => { const db = Math.max(-80, 10 * Math.log10((e + 1e-12) / peak)); bytes[f * nm + m] = Math.round((db + 80) / 80 * 255); }));
  const mf = logs.map(l => Array.from({ length: 20 }, (_, k) => +(l.reduce((s, v, m) => s + v * Math.cos(Math.PI * k * (m + .5) / nm), 0) * Math.sqrt((k ? 2 : 1) / nm) * 10).toFixed(2)));
  const means = Array.from({ length: 20 }, (_, k) => +(mf.reduce((s, r) => s + r[k], 0) / mf.length).toFixed(2));
  const step = Math.max(1, Math.ceil(mf.length / 100));
  return { waveform: { points: pts, min, max }, spectrogram: { n_mels: nm, frames, hop_ms: 32, fmax: 8000, encoding: "base64-uint8, row-major [frames][n_mels], 0=-80 dB, 255=0 dB", data: bytes.toString("base64") },
    mfcc: { n: 20, means, frames: mf.filter((_, i) => i % step === 0), frame_count: Math.min(100, Math.ceil(mf.length / step)) } };
}
const emb = (seed, n) => { let s = [...seed].reduce((a, c) => a * 31 + c.charCodeAt(0), 7) >>> 0; const v = Array.from({ length: n }, () => { s = (s * 1103515245 + 12345) >>> 0; return (s / 2 ** 32) * 2 - 1; });
  const mx = Math.max(...v.map(Math.abs)); return v.map(a => Math.round(127 * a / mx)); };

const checks = spoof => [
  ["challenge", "Random challenge (4 actions)", true, 1, 1, "4/4 actions verified on the server"],
  ["blink", "Blink (EAR)", true, 0.09, 0.17, "Lowest EAR 0.09 during close_eyes"],
  ["texture", "Print/screen texture (MiniFASNet)", !spoof, spoof ? 0.21 : 0.93, 0.5, spoof ? "Lowest real-face score 0.21" : "Lowest real-face score 0.93"],
  ["moire", "Screen moiré (FFT)", !spoof, spoof ? 0.71 : 0.12, 0.45, spoof ? "Periodic screen pattern found" : "No periodic pattern"],
  ["glare", "Specular glare", true, 0.01, 0.06, "No screen reflection"],
  ["micro_motion", "Natural micro-movement", true, 0.8, 0.3, "Natural motion between frames"],
  ["flat_surface", "3-D geometry across poses", !spoof, spoof ? 0.03 : 0.21, 0.08, spoof ? "Nose did not shift: flat surface" : "Nose shifted as expected"],
  ["same_person", "Same person in every frame", true, 0.86, 0.35, "All frames match the baseline"],
  ["single_face", "Exactly one face", true, 1, 1, "One face in every frame"],
].map(([key, label, passed, score, threshold, detail]) => ({ key, label, passed, score, threshold, detail }));

async function api(req, res, url) {
  const p = url.pathname, tok = req.headers["x-challenge"], st = tok && attempts.get(tok);
  if (req.method === "GET" && p === "/api/health") return send(res, 200, { status: "ok", ready: true, models: { face: true, landmarks: true, voice: true, face_pad: true, voice_pad: true, asr: true }, enrolled_users: 2, uptime_s: process.uptime(), version: "1.0.0-mock" });
  if (req.method === "GET" && p === "/api/config") return send(res, 200, CFG);
  if (req.method === "GET" && p === "/api/stats") return send(res, 200, stats);
  if (req.method !== "POST") return err(res, 404, "not_found", "Unknown endpoint");
  await wait(SLOW);
  if (p === "/api/challenge") {
    const j = JSON.parse((await body(req)).toString() || "{}"), u = String(j.username || "").toLowerCase();
    if (!/^[a-z0-9_.-]{2,32}$/.test(u) || !["login", "enroll"].includes(j.mode)) return err(res, 400, "bad_request", "Username must be 2–32 letters, digits, _ . -");
    if (u.startsWith("locked")) return err(res, 429, "locked_out", "Too many failed attempts for this account. Try again later.", 75);
    if (u.startsWith("warm")) return err(res, 503, "warming_up", "Models are still loading.");
    if (j.mode === "enroll" && u.startsWith("taken") && !j.replace) return err(res, 409, "username_taken", `"${u}" is already enrolled. If that is you, you can re-enroll: your face and voice must match the old enrollment, which is then replaced.`);
    if (j.mode === "login" && u.startsWith("nobody")) return err(res, 404, "unknown_user", `No one is enrolled as "${u}". Check the spelling, or choose Enroll.`);
    const token = crypto.randomBytes(24).toString("base64url"), now = Date.now() / 1000;
    const s = { token, challenge_id: crypto.randomBytes(8).toString("hex"), mode: j.mode, username: u, actions: pickActions(), phrases: Array.from({ length: j.mode === "enroll" ? 3 : 1 }, digits),
      expires_at: now + 90, ttl_s: 90, replaces_existing: j.mode === "enroll" && u.startsWith("taken"), capture: { baseline_frames: 3, frames_per_step: 3, frame_interval_ms: 120, max_side: 640 }, targets: { turn_yaw_deg: 15, look_pitch_deg: 10, ear_closed: 0.17, ear_open: 0.23 } };
    attempts.set(token, { ...s, next: 0, base: false, done: 0, fails: {} }); stats.attempts++;
    return send(res, 200, s);
  }
  if (!st) return err(res, 401, "invalid_challenge", "This challenge is not valid. Start again.");
  if (Date.now() / 1000 > st.expires_at) return err(res, 401, "challenge_expired", "The challenge expired. Start again.");
  if (p === "/api/attempt/baseline") {
    const parts = multipart(await body(req), req.headers["content-type"]);
    if (parts.filter(x => x.name === "frames").length !== 3) return err(res, 400, "bad_request", "Send 3 frames");
    st.base = true;
    return send(res, 200, { ok: true, face: { box: [0.31, 0.22, 0.36, 0.48], confidence: 0.999, count: 1 }, pose: { yaw: 1.8, pitch: -2.4, roll: 0.6 }, ear: { left: 0.29, right: 0.30, mean: 0.295 },
      quality: { brightness: 0.52, sharpness: 0.71, face_size: 0.36, issues: [] }, message: "Face locked" });
  }
  const sm = /^\/api\/attempt\/step\/(\d)$/.exec(p);
  if (sm) {
    const i = +sm[1]; await body(req);
    if (!st.base || i !== st.next) return err(res, 409, "out_of_order", "Steps must be sent in order.");
    const a = st.actions[i], f = (st.fails[i] = (st.fails[i] || 0) + 1);
    const passed = !(st.username.startsWith("fail") && f <= 2);
    const required = { turn_left: { delta_yaw_min: 15 }, turn_right: { delta_yaw_max: -15 }, look_up: { delta_pitch_min: 10 }, look_down: { delta_pitch_max: -10 }, close_eyes: { ear_below: 0.17 }, open_eyes: { ear_above: 0.23 } }[a];
    const r = { index: i, action: a, passed, measured: { yaw: a === "turn_left" ? 21.4 : a === "turn_right" ? -19.8 : 1.2, pitch: a === "look_up" ? 14.1 : a === "look_down" ? -13.0 : -1.5, roll: 0.4, ear: a === "close_eyes" ? 0.09 : 0.29, delta_yaw: 0.2, delta_pitch: 0.9 },
      required, geometry: { nose_shift: 0.06, expected_shift: a.startsWith("turn") || a.startsWith("look"), consistent: true }, same_person: { similarity: 0.91, passed: true }, retries_left: passed ? 1 : 2 - f, message: passed ? "Action verified" : "Action not detected" };
    if (passed) st.next++;
    if (!passed && f >= 2) { attempts.delete(tok); stats.denied++; return send(res, 200, { ...r, attempt_over: true, ...(st.mode === "login" ? { decision: decision(st, { reason_code: "challenge_failed", reason: `The "${a.replace("_", " ")}" action was not performed` }) } : { enrolled: false }) }); }
    return send(res, 200, r);
  }
  if (p === "/api/attempt/face") {
    if (st.next < 4) return err(res, 409, "out_of_order", "Finish the 4 actions first.");
    const spoof = st.username.startsWith("spoof"), c = checks(spoof).filter(x => x.key !== "blink" || st.actions.includes("close_eyes"));
    const out = { liveness: { passed: !spoof, verdict: spoof ? "SPOOF DETECTED" : "LIVENESS CONFIRMED", reason: spoof ? "Screen moiré pattern detected" : `All ${c.length} liveness checks passed`, checks: c },
      face: { frames_used: 15, embedding_preview: { dims: 64, values: emb(st.username + "f", 64) } }, next: spoof ? "denied" : "voice" };
    if (spoof) { attempts.delete(tok); stats.spoof_detected++; return send(res, 200, { ...out, attempt_over: true, decision: decision(st, { verdict: "SPOOF DETECTED", reason_code: "spoof_face", reason: "Screen moiré pattern detected: this looks like a photo or video on a screen" }) }); }
    st.face = true; st.expires_at = Date.now() / 1000 + 90;
    return send(res, 200, { ...out, voice_expires_at: st.expires_at, voice_ttl_s: 90 });
  }
  if (p === "/api/attempt/voice") {
    if (!st.face) return err(res, 409, "out_of_order", "Finish the face step first.");
    const parts = multipart(await body(req), req.headers["content-type"]), audio = parts.find(x => x.name === "audio"), idx = +(parts.find(x => x.name === "phrase_index")?.data.toString() ?? -1);
    if (!audio) return err(res, 400, "bad_request", "Missing audio");
    if (idx !== st.done) return err(res, 409, "out_of_order", "Wrong phrase index.");
    const { sr, x } = readWav(audio.data), dur = x.length / sr;
    if (dur < 1.5) return err(res, 400, "bad_request", "The recording is too short (min 1.5 s).");
    const expected = st.phrases[idx].replace(/ /g, "");
    const voice = { duration_s: +dur.toFixed(2), expected, heard: expected, phrase_check: { passed: true, edit_distance: 0, max_errors: 1 }, synthetic: { real_prob: 0.031, threshold: 0.0006, passed: true, strength: "advisory", label: CFG.pad.voice_real_label },
      ...voiceVisuals(x, sr), embedding_preview: { dims: 192, values: emb(st.username + "v" + idx, 192), scale: "int8 = round(127 * v / max|v|)" } };
    if (st.mode === "enroll") {
      st.done++; const enrolled = st.done >= 3;
      if (enrolled) { attempts.delete(tok); stats.enrollments++; }
      return send(res, 200, { phrase_index: idx, voice, enroll: { phrases_done: st.done, phrases_needed: 3, enrolled },
        decision: enrolled ? decision(st, { granted: true, verdict: "ENROLLED", reason_code: "enrolled", reason: `Face and voice templates saved for ${st.username} (encrypted)`, liveness: { passed: true }, best_match: undefined }) : null });
    }
    attempts.delete(tok);
    const denied = st.username.startsWith("denied");
    const d = denied ? decision(st, { reason_code: "voice_mismatch", reason: "The face matched, but the voice did not match this user", face: factor(0.61, 0.23), voice: factor(0.11, 0.225), liveness: { passed: true }, best_match: { passed: false, margin: 0.02, required_margin: 0.05 } })
      : decision(st, { granted: true, verdict: "ACCESS GRANTED", reason_code: "ok", reason: `Face, voice and liveness all matched ${st.username}`, face: factor(0.58, 0.23), voice: factor(0.52, 0.225), liveness: { passed: true }, best_match: { passed: true, margin: 0.31, required_margin: 0.05 } });
    denied ? stats.denied++ : stats.granted++;
    return send(res, 200, { phrase_index: idx, voice, enroll: null, decision: d });
  }
  return err(res, 404, "not_found", "Unknown endpoint");
}

const TYPES = { ".html": "text/html", ".js": "text/javascript", ".mjs": "text/javascript", ".css": "text/css", ".svg": "image/svg+xml", ".woff2": "font/woff2", ".wasm": "application/wasm", ".task": "application/octet-stream", ".png": "image/png" };
http.createServer(async (req, res) => {
  const url = new URL(req.url, "http://x");
  try {
    if (url.pathname.startsWith("/api/")) return await api(req, res, url);
    let f = path.join(DIST, decodeURIComponent(url.pathname)); if (!f.startsWith(DIST)) return err(res, 403, "forbidden", "no");
    if (!fs.existsSync(f) || fs.statSync(f).isDirectory()) f = path.join(DIST, "index.html");
    const ext = path.extname(f), immutable = url.pathname.startsWith("/assets/") || url.pathname.startsWith("/fonts/") || url.pathname.startsWith("/vision/");
    const gz = /gzip/.test(req.headers["accept-encoding"] || "") && /\.(html|js|mjs|css|svg)$/.test(f);
    res.writeHead(200, { "Content-Type": TYPES[ext] || "application/octet-stream", "Cache-Control": immutable ? "public, max-age=31536000, immutable" : "no-cache", ...(gz ? { "Content-Encoding": "gzip" } : {}) });
    gz ? fs.createReadStream(f).pipe(zlib.createGzip()).pipe(res) : fs.createReadStream(f).pipe(res);
  } catch (e) { console.error(e); err(res, 500, "internal", String(e)); }
}).listen(PORT, "127.0.0.1", () => console.log(`DualKey mock on http://127.0.0.1:${PORT}`));
