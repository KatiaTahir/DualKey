// Inline SVG icons (no icon font, no network).
export const Logo = () => (
  <svg viewBox="0 0 32 32" aria-hidden="true">
    <defs><linearGradient id="lg" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#38D6E8" /><stop offset="1" stop-color="#B08CFF" /></linearGradient></defs>
    <path d="M4 10V5a1 1 0 0 1 1-1h5M22 4h5a1 1 0 0 1 1 1v5M28 22v5a1 1 0 0 1-1 1h-5M10 28H5a1 1 0 0 1-1-1v-5" fill="none" stroke="url(#lg)" stroke-width="2" stroke-linecap="round" />
    <circle cx="13" cy="16" r="5" fill="none" stroke="url(#lg)" stroke-width="2" />
    <path d="M18 16h8m-3 0v3m-3-3v2" stroke="url(#lg)" stroke-width="2" stroke-linecap="round" />
  </svg>
);
export const IcoFace = () => (
  <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" aria-hidden="true">
    <path d="M3 8V5a2 2 0 0 1 2-2h3M16 3h3a2 2 0 0 1 2 2v3M21 16v3a2 2 0 0 1-2 2h-3M8 21H5a2 2 0 0 1-2-2v-3" /><path d="M9 10v1M15 10v1M9.5 15.5c1.5 1.2 3.5 1.2 5 0" />
  </svg>
);
export const IcoKey = () => (
  <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" aria-hidden="true">
    <circle cx="8" cy="12" r="4" /><path d="M12 12h9M18 12v3M15 12v2" />
  </svg>
);
export const IcoArrow = () => (
  <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M5 12h14M13 6l6 6-6 6" /></svg>
);

/** Animated challenge prompt icon: rotating rings, a live progress arc and an action glyph. */
export function ActionIcon({ action, progress, ok }: { action: string; progress: number; ok?: boolean }) {
  const C = 2 * Math.PI * 44, col = ok ? "#3DDC97" : "#38D6E8";
  const dir: Record<string, [number, number, number]> = { turn_left: [-1, 0, 180], turn_right: [1, 0, 0], look_up: [0, -1, -90], look_down: [0, 1, 90] };
  const d = dir[action];
  return (
    <svg class="picon" viewBox="0 0 100 100" aria-hidden="true">
      <circle cx="50" cy="50" r="44" fill="none" stroke="#1A2340" stroke-width="5" />
      <circle cx="50" cy="50" r="44" fill="none" stroke={col} stroke-width="5" stroke-linecap="round" stroke-dasharray={C}
        stroke-dashoffset={C * (1 - Math.max(0, Math.min(1, progress)))} transform="rotate(-90 50 50)" style={{ filter: `drop-shadow(0 0 4px ${col})` }} />
      <g class="spin"><circle cx="50" cy="50" r="36" fill="none" stroke="#9B6BFF" stroke-width="1.2" stroke-dasharray="3 7" opacity=".8" /></g>
      <g class="spin2"><path d="M50 20a30 30 0 0 1 30 30" fill="none" stroke="#B08CFF" stroke-width="1.6" opacity=".7" /><path d="M50 80a30 30 0 0 1-30-30" fill="none" stroke="#38D6E8" stroke-width="1.6" opacity=".6" /></g>
      {d ? (
        <g class="nudge" style={{ "--nx": `${d[0] * 6}px`, "--ny": `${d[1] * 6}px` } as any}>
          <g transform={`rotate(${d[2]} 50 50)`}><path d="M36 50h26M52 40l10 10-10 10" fill="none" stroke="#EAF0FF" stroke-width="4.5" stroke-linecap="round" stroke-linejoin="round" /></g>
        </g>
      ) : action === "close_eyes" ? (
        <g class="nudge" style={{ "--ny": "2px" } as any}><path d="M32 48c10 10 26 10 36 0" fill="none" stroke="#EAF0FF" stroke-width="4" stroke-linecap="round" /><path d="M38 56l-3 5M50 59v6M62 56l3 5" stroke="#EAF0FF" stroke-width="3" stroke-linecap="round" /></g>
      ) : action === "open_eyes" ? (
        <g><path d="M30 50c10-13 30-13 40 0-10 13-30 13-40 0z" fill="none" stroke="#EAF0FF" stroke-width="4" stroke-linejoin="round" /><circle class="nudge" cx="50" cy="50" r="6" fill="#38D6E8" /></g>
      ) : (
        <g><circle cx="50" cy="50" r="10" fill="none" stroke="#EAF0FF" stroke-width="3" /><circle cx="50" cy="50" r="3" fill="#38D6E8" /></g>
      )}
    </svg>
  );
}
