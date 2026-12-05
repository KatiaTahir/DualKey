// Measure animation fps (requestAnimationFrame rate) and face-tracking fps (detections/s) during the face step.
// Usage: node scripts/fps.mjs [--base URL] [--headed] [--real-camera] [--media DIR] [--seconds N]
//   --headed --real-camera  = a visible Chrome window with this laptop's real webcam and GPU (the real-world number)
import { chromium } from "playwright";
import path from "node:path";

const arg = (k, d) => { const i = process.argv.indexOf(k); return i > 0 ? process.argv[i + 1] : d; };
const has = k => process.argv.includes(k);
const BASE = arg("--base", "http://127.0.0.1:8600"), MEDIA = arg("--media"), SEC = +arg("--seconds", "6");
const real = has("--real-camera"), headed = has("--headed");
const args = ["--ignore-gpu-blocklist", "--enable-gpu-rasterization"];
if (!real) args.push("--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream", ...(MEDIA ? [`--use-file-for-fake-video-capture=${path.join(MEDIA, "face.mjpeg")}`] : []));
const b = await chromium.launch({ headless: !headed, args });
const ctx = await b.newContext({ viewport: { width: 1536, height: 864 } });
await ctx.grantPermissions(["camera", "microphone"], { origin: BASE });
const p = await ctx.newPage();
const apiLog = [];
p.on("response", async r => { if (r.url().includes("/api/attempt") || r.url().includes("/api/challenge")) { let b = ""; if (r.status() >= 400) b = await r.text().catch(() => ""); apiLog.push(`${r.status()} ${new URL(r.url()).pathname} ${b.slice(0, 400)}`); } });
await p.goto(BASE + "/");
await p.waitForTimeout(1500);
const gpu = await p.evaluate(() => { const g = document.createElement("canvas").getContext("webgl2"); const e = g?.getExtension("WEBGL_debug_renderer_info"); return e ? g.getParameter(e.UNMASKED_RENDERER_WEBGL) : "none"; });
const raf = ms => p.evaluate(ms => new Promise(r => { let n = 0, worst = 0, last = performance.now(); const t0 = last;
  const f = (t) => { n++; worst = Math.max(worst, t - last); last = t; t - t0 < ms ? requestAnimationFrame(f) : r({ fps: (n / (t - t0)) * 1000, worstMs: worst }); }; requestAnimationFrame(f); }), ms);
const land = await raf(3000);
await p.getByRole("button", { name: "Log in" }).click();
await p.locator("input[autocomplete=username]").fill("fps_probe_" + Date.now().toString(36));
await p.getByRole("button", { name: /Start face scan/ }).click();
await p.waitForFunction(() => { const t = [...document.querySelectorAll(".rd b")].find(b => b.textContent?.endsWith("fps")); return t && parseFloat(t.textContent) > 0; }, null, { timeout: 90000 });
await p.waitForTimeout(2000);
const samples = [];
const rafP = raf(SEC * 1000);
for (let i = 0; i < SEC; i++) { await p.waitForTimeout(1000); samples.push(await p.evaluate(() => parseFloat([...document.querySelectorAll(".rd b")].find(b => b.textContent?.endsWith("fps"))?.textContent || "0"))); }
const face = await rafP;
const model = await p.evaluate(() => [...document.querySelectorAll(".rd")].find(r => r.textContent?.startsWith("Model"))?.querySelector("b")?.textContent);
const pts = await p.evaluate(() => [...document.querySelectorAll(".rd")].find(r => r.textContent?.startsWith("Points"))?.querySelector("b")?.textContent);
console.log(JSON.stringify({ mode: `${headed ? "headed" : "headless"} / ${real ? "real camera" : "fake camera"}`, gpu, landingRafFps: +land.fps.toFixed(1),
  faceStepRafFps: +face.fps.toFixed(1), worstFrameMs: +face.worstMs.toFixed(1), trackingFpsSamples: samples, trackedPoints: pts, modelTimePerFrame: model }, null, 1));
console.log("final screen:", await p.evaluate(() => document.querySelector(".err h2, .result h1, .verdict h1, .prompt h2")?.textContent), "|", await p.evaluate(() => document.querySelector(".err p, .prompt p")?.textContent));
console.log("API:", apiLog.join(" || "));
await b.close();
