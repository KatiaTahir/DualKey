import type { Mode } from "../lib/api";

type S = "done" | "fail" | "skip" | "on" | "todo";
/** Step header. `states` overrides the default (before `at` = done, `at` = current, after = todo). */
export function Steps({ at, mode, states }: { at: number; mode: Mode; states?: S[] }) {
  const names = ["Face + liveness", "Voice", mode === "enroll" ? "Enrolled" : "Result"];
  return (
    <div class="steps" aria-label={`Step ${at + 1} of 3`}>
      {names.map((n, i) => {
        const s = states?.[i] ?? (i < at ? "done" : i === at ? "on" : "todo");
        return <span key={n} class={s}><em>{s === "done" ? "✓" : s === "fail" ? "✗" : s === "skip" ? "–" : i + 1}</em>{n}</span>;
      })}
    </div>
  );
}
