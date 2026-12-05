# DualKey frontend

Vite + TypeScript + Preact. The backend (`http://127.0.0.1:8600`) serves the built `dist/`.

## Run

```bash
cd frontend
npm install
npm run build          # type-check + production build -> dist/  (the backend serves it on :8600)
npm run dev            # dev server on http://localhost:5173, proxies /api -> http://127.0.0.1:8600
npm run mock           # API.md-compatible mock backend + dist on http://127.0.0.1:8610 (no Python needed)
```

The mock picks a scenario from the username: `spoof…` gives SPOOF DETECTED, `denied…` gives a voice mismatch,
`locked…` gives a 429 lockout, `taken…` gives "username taken" (enroll), `warm…` gives 503 warming up, `fail…` fails a step twice.
Any other name passes.

## Screenshots (docs/screens/)

One command, fully automatic (it builds, starts the mock if needed, uses Chrome's fake camera and mic, and stops everything at the end):

```bash
npm run shots -- --media <dir-with-fake-media>
```

* `--media DIR`: fake camera/mic files (`face.mjpeg`, `two.mjpeg`, `dark.mjpeg`, `voice.wav`). Make them from any frontal
  talking-head clip with `npm run media -- <clip.mp4> <dir> [normal|two|dark]` (one run per variant; needs `av` + `Pillow`).
  Without `--media`, Chrome's built-in test pattern is used (there's no face, so only the landing/error/How shots are useful).
* `--only 11,how,demo` takes only some shots. Names: 01 landing standby, 02 landing live, 03 name, 04 username taken,
  05 face locked, 06 challenge, 07 liveness confirmed, 08 voice live, 09 voice server values, 10 enrolled,
  11 access granted, 12 access denied, 13/14 spoof, 15 locked out, 16 no camera, 17 camera blocked, 18 no microphone,
  19/20 server offline, 21–23 How it works, 24 Demo Mode, 25/26 mobile and 1366×768, 27–29 live warnings
  (more than one face, bad lighting, no face), `real` = end-to-end on the real backend (30-real-backend-*).
* `--base http://127.0.0.1:8600` tests the real backend instead of the mock. Use throwaway usernames, because failed
  logins count towards the lockout.

**Staged demo (final PDF shots with a real person):**

```bash
npm run shots:staged -- --only 01,02,03,05,06,07,08,09,10,11,24
```

This opens a visible Chrome window that uses this laptop's real webcam and microphone. The person on camera performs every
action and reads the digits (`--no-autopilot` is included). Timeouts are 4× longer. Drop `--no-autopilot` to let the
progress rings fill by themselves. The server still re-checks every frame, so the autopilot can never change a decision.

`?autopilot` in the URL is a test-only flag: it fills each action ring over time so headless runs with a fake camera can finish.

## Measure

```bash
npm run lighthouse -- http://127.0.0.1:8600/ mobile      # or desktop; HTML report goes to ../docs/
npm run fps -- --headed --real-camera                     # real webcam + GPU: rAF fps and face-tracking fps
```

## Structure

```
index.html            shell (preloads 2 fonts, #bg canvas, #app)
src/main.tsx          mounts the app; starts the background canvas after load
src/app.tsx           router (#/ and #/how), screen state machine, landing, name panel, Demo Mode chips   [initial bundle]
src/styles.css        design tokens (:root), glass, HUD, every animation (transform/opacity only), reduced-motion
src/lib/api.ts        typed client for API.md v1
src/lib/bg.ts         the single background canvas (grid + particles; pauses when hidden or covered)
src/lib/camera.ts     getUserMedia + friendly error classes, unmirrored JPEG frame grab
src/lib/tracker.ts    lazy MediaPipe FaceLandmarker (GPU, CPU fallback), yaw/pitch/EAR, passive estimates
src/lib/dsp.ts        own FFT -> 64 mel -> 20 MFCC (DCT) -> live voiceprint sketch; WAV encoder
src/lib/audio.ts      AudioWorklet mic capture
src/lib/demo.ts       Demo Mode (x1.6 durations, localStorage with try/catch) + caption chips
src/screens/flow.tsx  lazy chunk: face.tsx, verdict.tsx, voice.tsx, result.tsx
src/screens/how.tsx   lazy chunk: the "How DualKey works" scroll explainer
src/ui/               icons, error states
public/vision/        MediaPipe files (offline); public/fonts/ self-hosted woff2
mock/server.mjs       API.md mock backend
scripts/              screens.mjs, lighthouse.mjs, fps.mjs, make_fake_media.py
```
