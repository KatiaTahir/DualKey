// Demo Mode: slows every animation 1.6x (CSS var --k on <html>) and shows caption chips.
import { useEffect, useState } from "preact/hooks";

const KEY = "dualkey.demo";
let on = false;
try { on = localStorage.getItem(KEY) === "1"; } catch { /* storage blocked */ }
const subs = new Set<(v: boolean) => void>();
const apply = () => document.documentElement.classList.toggle("demo", on);
apply();

/** Multiply a JS duration (ms) by the Demo Mode factor. */
export const T = (ms: number) => (on ? ms * 1.6 : ms);
export const reduced = () => typeof matchMedia === "function" && matchMedia("(prefers-reduced-motion: reduce)").matches;

export function setDemo(v: boolean) {
  on = v; apply();
  try { localStorage.setItem(KEY, v ? "1" : "0"); } catch { /* storage blocked */ }
  subs.forEach(f => f(v));
}
export function useDemo(): boolean {
  const [v, set] = useState(on);
  useEffect(() => { subs.add(set); return () => { subs.delete(set); }; }, []);
  return v;
}

// caption chips: any screen can push an explanation; the Chips component shows the latest few in Demo Mode
export interface Caption { id: number; tag: string; text: string }
let cid = 0, caps: Caption[] = [];
const capSubs = new Set<(c: Caption[]) => void>();
export function caption(tag: string, text: string) {
  if (caps.length && caps[caps.length - 1].text === text) return;
  caps = [...caps, { id: ++cid, tag, text }].slice(-2);
  capSubs.forEach(f => f(caps));
}
export function clearCaptions() { caps = []; capSubs.forEach(f => f(caps)); }
export function useCaptions() {
  const [c, set] = useState(caps);
  useEffect(() => { capSubs.add(set); return () => { capSubs.delete(set); }; }, []);
  return c;
}
