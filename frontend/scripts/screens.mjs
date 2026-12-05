// Screenshot every screen and state into ../docs/screens with Playwright + Chrome.
// One command (see README.md):  npm run shots                      (mock backend + fake camera, fully automatic)
// Flags:
//   --base URL       backend to test (default http://127.0.0.1:8610 = mock/server.mjs; real backend = http://127.0.0.1:8600)
//   --media DIR      fake camera/mic files from scripts/make_fake_media.py (face.mjpeg, two.mjpeg, dark.mjpeg, voice.wav).
//                    Default: $DK_MEDIA. Without it Chrome's built-in test pattern is used (no face).
//   --real-camera    staged demo: a visible Chrome window using this laptop's real webcam + microphone (no fake media)
//   --no-autopilot   the person on camera performs every action for real (default: the ring fills by itself;
//                    the server re-checks every frame either way)
//   --only a,b       only shots whose name contains one of these (e.g. --only 11,how,demo)
//   --mode login|enroll   flow for the "real" shot (30-real-backend-*)
import { chromium } from "playwright";
import fs from "node:fs";
import path from "node:path";
import { spawn } from "node:child_process";

const arg = (k, d) => { const i = process.argv.indexOf(k); return i > 0 ? process.argv[i + 1] : d; };
const has = k => process.argv.includes(k);
const BASE = arg("--base", "http://127.0.0.1:8610");
const REAL_CAM = has("--real-camera");
const MEDIA = REAL_CAM ? null : arg("--media", process.env.DK_MEDIA);
const ONLY = arg("--only", "");
const MODE = arg("--mode", "login");
const AUTO = has("--no-autopilot") ? "" : "?autopilot";
const SLOW = REAL_CAM || !AUTO ? 4 : 1; // humans are slower than autopilot
const OUT = path.resolve(path.dirname(new URL(import.meta.url).pathname.replace(/^\/([A-Z]:)/, "$1")), "../../docs/screens");
fs.mkdirSync(OUT, { recursive: true });
const VIEW = { width: 1600, height: 900 };
const log = (...a) => console.log(new Date().toISOString().slice(11, 19), ...a);

async function browser(video = "face", extra = []) {
  const args = ["--autoplay-policy=no-user-gesture-required", ...extra];
  if (!REAL_CAM) args.push("--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream", "--enable-unsafe-swiftshader");
  if (MEDIA && video) args.push(`--use-file-for-fake-video-capture=${path.join(MEDIA, video + ".mjpeg")}`, `--use-file-for-fake-audio-capture=${path.join(MEDIA, "voice.wav")}`);
  return chromium.launch({ args, headless: !REAL_CAM });
}
async function page(b, { init, url = BASE + "/" + AUTO, viewport = VIEW } = {}) {
  const ctx = await b.newContext({ viewport, deviceScaleFactor: 1 });
  await ctx.grantPermissions(["camera", "microphone"], { origin: BASE });
  const p = await ctx.newPage();
  p.on("console", m => { if (m.type() === "error") log("console:", m.text().slice(0, 200)); });
  p.on("pageerror", e => log("pageerror:", e.message));
  if (init) await p.addInitScript(init);
  await p.goto(url);
  return p;
}
const shot = async (p, name) => { await p.screenshot({ path: path.join(OUT, name + ".png") }); log("saved", name); };
const want = n => !ONLY || ONLY.split(",").some(o => n.includes(o));

async function startFlow(p, mode, user) {
  await p.getByRole("button", { name: mode === "enroll" ? "Enroll" : "Log in" }).click();
  await p.locator("input[autocomplete=username]").fill(user);
  await p.getByRole("button", { name: /Start face scan/ }).click();
}

async function fullFlow(b, mode, user, shots) {
  const p = await page(b);
  await p.waitForTimeout(1200);
  await startFlow(p, mode, user);
  await p.waitForSelector("text=Face locked", { timeout: 60000 * SLOW });
  if (shots.lock) { await p.waitForTimeout(250); await shot(p, shots.lock); }
  if (shots.action) { await p.waitForSelector(".prompt .count:has-text('2 / 4')", { timeout: 30000 * SLOW }); await p.waitForTimeout(900); await shot(p, shots.action); }
  const v = await p.waitForSelector(".verdict", { timeout: 60000 * SLOW });
  await p.waitForTimeout(1500);
  if (shots.verdict) await shot(p, shots.verdict);
  if (await p.$(".verdict.bad")) { await p.getByRole("button", { name: "See the result" }).click(); await p.waitForTimeout(2600); if (shots.result) await shot(p, shots.result); await p.context().close(); return; }
  await p.getByRole("button", { name: /Continue to voice/ }).click();
  await p.waitForSelector(".recdot:has-text('REC')", { timeout: 20000 * SLOW });
  await p.waitForTimeout(3500);
  if (shots.rec) await shot(p, shots.rec);
  await p.waitForSelector(".facts", { timeout: 40000 * SLOW });
  await p.waitForTimeout(1600);
  if (shots.server) await shot(p, shots.server);
  await p.waitForSelector(".result", { timeout: 120000 * SLOW });
  await p.waitForTimeout(2800);
  if (shots.result) await shot(p, shots.result);
  await p.context().close();
}

(async () => {
  // start the mock backend automatically when it is the target and not already running; stop it at the end
  let mock = null;
  const up = async () => { try { return (await fetch(BASE + "/api/health")).ok; } catch { return false; } };
  if (!(await up()) && /:8610/.test(BASE)) {
    const script = path.resolve(path.dirname(OUT), "../frontend/mock/server.mjs");
    mock = spawn(process.execPath, [script], { stdio: ["ignore", "ignore", "inherit"], env: { ...process.env, PORT: "8610" } });
    mock.on("exit", c => console.error("mock exited", c));
    for (let i = 0; i < 40 && !(await up()); i++) await new Promise(r => setTimeout(r, 250));
    console.error("started mock backend on", BASE, "up:", await up());
  }
  process.on("exit", () => mock?.kill());
  let b = await browser();
  if (want("01")) {
    // no permission yet: placeholder
    const ctx = await b.newContext({ viewport: VIEW }); const p = await ctx.newPage(); await p.goto(BASE + "/"); await p.waitForTimeout(3200);
    await shot(p, "01-landing-camera-standby"); await ctx.close();
  }
  if (want("02") || want("03") || want("04")) {
    const p = await page(b); await p.waitForTimeout(2200); await shot(p, "02-landing-live-camera");
    await p.getByRole("button", { name: "Enroll" }).click(); await p.waitForTimeout(900); await shot(p, "03-name-panel");
    await p.locator("input[autocomplete=username]").fill("takenuser"); await p.getByRole("button", { name: /Start face scan/ }).click(); await p.waitForTimeout(1200);
    await shot(p, "04-name-username-taken"); await p.context().close();
  }
  if (want("05") || want("enroll")) await fullFlow(b, "enroll", "alice", { lock: "05-face-locked", action: "06-liveness-challenge", verdict: "07-liveness-confirmed", rec: "08-voice-live-pipeline", server: "09-voice-server-values", result: "10-enrolled" });
  if (want("11") || want("login")) await fullFlow(b, "login", "alice", { result: "11-access-granted" });
  if (want("12") || want("denied")) await fullFlow(b, "login", "denied_bob", { result: "12-access-denied" });
  if (want("13") || want("spoof")) await fullFlow(b, "login", "spoof_eve", { verdict: "13-spoof-detected", result: "14-spoof-result" });
  if (want("15")) { const p = await page(b); await p.waitForTimeout(800); await startFlow(p, "login", "locked_mallory"); await p.waitForTimeout(1600); await shot(p, "15-error-locked-out"); await p.context().close(); }
  if (want("16")) {
    const p = await page(b, { init: () => { navigator.mediaDevices.getUserMedia = () => Promise.reject(new DOMException("x", "NotFoundError")); } , url: BASE + "/" });
    await p.waitForTimeout(800); await p.getByRole("button", { name: "Log in" }).click(); await p.waitForTimeout(1400); await shot(p, "16-error-no-camera"); await p.context().close();
  }
  if (want("17")) {
    const p = await page(b, { init: () => { navigator.mediaDevices.getUserMedia = () => Promise.reject(new DOMException("x", "NotAllowedError")); }, url: BASE + "/" });
    await p.waitForTimeout(800); await p.getByRole("button", { name: "Enroll" }).click(); await p.waitForTimeout(1400); await shot(p, "17-error-camera-blocked"); await p.context().close();
  }
  if (want("18")) {
    const p = await page(b, { init: () => { const o = navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices); navigator.mediaDevices.getUserMedia = c => c && c.audio ? Promise.reject(new DOMException("x", "NotFoundError")) : o(c); } });
    await p.waitForTimeout(800); await startFlow(p, "login", "alice");
    await p.waitForSelector(".verdict", { timeout: 60000 * SLOW }); await p.getByRole("button", { name: /Continue to voice/ }).click(); await p.waitForTimeout(1500);
    await shot(p, "18-error-no-microphone"); await p.context().close();
  }
  if (want("19")) {
    const ctx = await b.newContext({ viewport: VIEW }); await ctx.grantPermissions(["camera", "microphone"], { origin: BASE });
    const p = await ctx.newPage(); await p.route("**/api/**", r => r.abort()); await p.goto(BASE + "/"); await p.waitForTimeout(1800);
    await shot(p, "19-landing-server-offline");
    await startFlow(p, "login", "alice"); await p.waitForTimeout(1500); await shot(p, "20-error-server-unreachable"); await ctx.close();
  }
  if (want("21") || want("how")) {
    const p = await page(b, { url: BASE + "/#/how" }); await p.waitForTimeout(3200); await shot(p, "21-how-it-works-top");
    for (let y = 0; y < 2600; y += 300) { await p.mouse.wheel(0, 300); await p.waitForTimeout(150); }
    await p.waitForTimeout(900); await shot(p, "22-how-it-works-scrolled");
    await p.mouse.wheel(0, 6000); await p.waitForTimeout(1200); await shot(p, "23-how-it-works-decision"); await p.context().close();
  }
  if (want("24") || want("demo")) {
    const p = await page(b, { init: () => { try { localStorage.setItem("dualkey.demo", "1"); } catch {} } });
    await p.waitForTimeout(800); await startFlow(p, "login", "alice"); await p.waitForSelector(".prompt .count:has-text('1 / 4')", { timeout: 60000 * SLOW }); await p.waitForTimeout(1200);
    await shot(p, "24-demo-mode-captions"); await p.context().close();
  }
  if (want("25") || want("mobile")) {
    const p = await page(b, { viewport: { width: 390, height: 844 } }); await p.waitForTimeout(2000); await shot(p, "25-mobile-landing"); await p.context().close();
    const q = await page(b, { viewport: { width: 1366, height: 768 } }); await q.waitForTimeout(2000); await shot(q, "26-landing-1366x768"); await q.context().close();
  }
  if (want("real")) {
    // end-to-end against the real backend: a fake camera cannot really turn its head, so the server should refuse
    const p = await page(b); const posts = []; p.on("response", r => { if (r.request().method() === "POST") posts.push(`${r.status()} ${new URL(r.url()).pathname}`); });
    await p.waitForTimeout(1000); await startFlow(p, MODE, "e2e_" + Date.now().toString(36));
    await p.waitForSelector(".result, .err h2, .verdict", { timeout: 120000 * SLOW }); await p.waitForTimeout(2800);
    await shot(p, "30-real-backend-" + (MODE)); log("POSTs:", posts.join(" | "));
    log("screen text:", (await p.locator(".result h1, .err h2, .verdict h1").first().innerText().catch(() => "?")), "/", await p.locator(".reason, .err p, .verdict p").first().innerText().catch(() => "?"));
    await p.context().close();
  }
  await b.close();
  if (MEDIA && !REAL_CAM && (want("27") || want("warn"))) {
    for (const [vid, name] of [["two", "27-warning-more-than-one-face"], ["dark", "28-warning-bad-lighting"], [null, "29-warning-no-face"]]) {
      b = await browser(vid); const p = await page(b); await p.waitForTimeout(800); await startFlow(p, "login", "alice");
      await p.waitForSelector(".err h2", { timeout: 60000 * SLOW }).catch(() => log("no warning appeared for", name)); await p.waitForTimeout(900); await shot(p, name); await b.close();
    }
  }
  mock?.kill();
})().catch(e => { console.error(e); process.exit(1); });
