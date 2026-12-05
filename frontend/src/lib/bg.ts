// The one background canvas: a slowly drifting perspective grid plus a sparse particle field.
// Paused while the tab is hidden, while a camera feed covers it, and drawn once for reduced motion.
import { reduced } from "./demo";

let cv: HTMLCanvasElement, g: CanvasRenderingContext2D, raf = 0, active = true, W = 0, H = 0, dpr = 1;
interface P { x: number; y: number; z: number; v: number }
let ps: P[] = [];

function size() {
  dpr = Math.min(devicePixelRatio || 1, 1.5);
  W = innerWidth; H = innerHeight;
  cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr);
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  const n = Math.round(Math.min(90, (W * H) / 22000));
  ps = Array.from({ length: n }, () => ({ x: Math.random() * W, y: Math.random() * H, z: .3 + Math.random() * .7, v: .1 + Math.random() * .25 }));
}

function draw(t: number) {
  g.clearRect(0, 0, W, H);
  const hz = H * .58, cx = W / 2, s = (t / 1000) * .06 % 1;
  // perspective floor grid
  g.lineWidth = 1;
  for (let i = 0; i < 14; i++) {
    const k = (i + s) / 14, y = hz + (H - hz) * k * k;
    g.strokeStyle = `rgba(56,214,232,${.03 + k * .1})`;
    g.beginPath(); g.moveTo(0, y); g.lineTo(W, y); g.stroke();
  }
  for (let i = -16; i <= 16; i++) {
    g.strokeStyle = `rgba(155,107,255,${.1 - Math.abs(i) * .004})`;
    g.beginPath(); g.moveTo(cx + i * 18, hz); g.lineTo(cx + i * W * .14, H); g.stroke();
  }
  // horizon glow
  const hg = g.createLinearGradient(0, hz - 60, 0, hz + 40);
  hg.addColorStop(0, "rgba(56,214,232,0)"); hg.addColorStop(.6, "rgba(56,214,232,.07)"); hg.addColorStop(1, "rgba(56,214,232,0)");
  g.fillStyle = hg; g.fillRect(0, hz - 60, W, 100);
  // particles
  for (const p of ps) {
    p.y -= p.v * p.z; p.x += Math.sin((t / 4000) + p.z * 9) * .08;
    if (p.y < -4) { p.y = H + 4; p.x = Math.random() * W; }
    g.fillStyle = p.z > .75 ? `rgba(176,140,255,${p.z * .55})` : `rgba(56,214,232,${p.z * .45})`;
    g.fillRect(p.x, p.y, 1.6 * p.z + .4, 1.6 * p.z + .4);
  }
}

function loop(t: number) { draw(t); raf = requestAnimationFrame(loop); }
function sync() {
  cancelAnimationFrame(raf); raf = 0;
  if (!cv) return;
  if (reduced()) { draw(0); return; }
  if (active && !document.hidden) raf = requestAnimationFrame(loop);
}

export function startBackground() {
  cv = document.getElementById("bg") as HTMLCanvasElement;
  if (!cv) return;
  g = cv.getContext("2d", { alpha: true })!;
  size(); draw(0); cv.classList.add("on");
  addEventListener("resize", () => { size(); if (!raf) draw(0); });
  document.addEventListener("visibilitychange", sync);
  sync();
}
/** Pause the background while an opaque camera feed covers it. */
export function setBackgroundActive(v: boolean) { if (active !== v) { active = v; sync(); } }
