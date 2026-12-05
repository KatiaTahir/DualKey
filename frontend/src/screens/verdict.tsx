// LIVENESS CONFIRMED (green sweep) or SPOOF DETECTED (red glitch + reason), with the server's real check values.
import { useEffect } from "preact/hooks";
import type { FaceResult } from "../lib/api";
import { caption, T } from "../lib/demo";

const fmt = (v: number) => (Math.abs(v) >= 10 ? v.toFixed(0) : v !== 0 && Math.abs(v) < .01 ? v.toExponential(1) : v.toFixed(2));

export function LivenessVerdict({ face, onNext, onDeny }: { face: FaceResult; onNext: () => void; onDeny: () => void }) {
  const ok = face.liveness.passed;
  useEffect(() => {
    caption(ok ? "LIVE" : "SPOOF", ok ? "All liveness checks passed on the server: this is a real, present person. Next, the voice." : `The server blocked this attempt: ${face.liveness.reason}.`);
    if (!ok) return;
    const id = setTimeout(onNext, T(3600));
    return () => clearTimeout(id);
  }, []);
  return (
    <div class={"verdict " + (ok ? "good" : "bad")} role="alert">
      {ok ? <div class="sweep" /> : <><div class="redflash" /><div class="bars" /></>}
      <div>
        <div class="tag vin">{ok ? "Step 1 complete · server verified" : "Attack blocked · server verified"}</div>
        <h1 class="vin">{ok ? "LIVENESS CONFIRMED" : <span class="glitch" data-t="SPOOF DETECTED">SPOOF DETECTED</span>}</h1>
        <p class="vin2">{face.liveness.reason}</p>
        <div class="checks vin3">
          {face.liveness.checks.map(c => (
            <div key={c.key} class={"ck " + (c.passed ? "ok" : "no")} title={c.reason || c.detail}>
              <i>{c.passed ? "✓" : "✗"}</i><span>{c.label}</span><b class="mono">{fmt(c.score)}<small> / {fmt(c.threshold)}</small></b>
            </div>
          ))}
        </div>
        <div class="row vin3">
          {ok ? <button class="btn primary" onClick={onNext}>Continue to voice →</button> : <button class="btn primary" onClick={onDeny}>See the result</button>}
        </div>
      </div>
    </div>
  );
}
