// MediaPipe FaceLandmarker, loaded lazily from local files in /vision (offline). Only imported after Enroll / Log in.
// Pose convention matches API.md: yaw > 0 = user turned to THEIR left, pitch > 0 = looking up (unmirrored frame).

export interface Pt { x: number; y: number; z: number }
export interface Metrics {
  faces: number; lm: Pt[] | null;
  yaw: number; pitch: number; roll: number; ear: number; blink: number;
  box: [number, number, number, number] | null; // normalised x,y,w,h in the unmirrored frame
  bright: number; sharp: number; glare: number; moire: number; motion: number;
}
export interface Tracker { delegate: "GPU" | "CPU"; detect(v: HTMLVideoElement, ts: number): Metrics; countFaces(v: HTMLVideoElement): Promise<number>; edges: { start: number; end: number }[]; contours: { start: number; end: number }[] }

let loading: Promise<Tracker> | null = null;

export function loadTracker(): Promise<Tracker> {
  if (!loading) loading = build().catch(e => { loading = null; throw e; });
  return loading;
}

async function build(): Promise<Tracker> {
  const base = new URL("/vision/", location.href).href;
  const mod = await import(/* @vite-ignore */ base + "vision_bundle.mjs");
  const fileset = { wasmLoaderPath: base + "vision_wasm_internal.js", wasmBinaryPath: base + "vision_wasm_internal.wasm" };
  // The 30 fps tracker follows ONE face: with numFaces > 1 MediaPipe re-runs the face detector on every frame looking for
  // the next face, which costs ~10 ms per frame on this laptop. Extra faces are counted by countFaces() about once a second.
  const make = (delegate: "GPU" | "CPU") => mod.FaceLandmarker.createFromOptions(fileset, {
    baseOptions: { modelAssetPath: base + "face_landmarker.task", delegate }, runningMode: "VIDEO", numFaces: 1,
    minFaceDetectionConfidence: .5, minTrackingConfidence: .5, outputFaceBlendshapes: true, outputFacialTransformationMatrixes: true,
  });
  let counter: any = null, counting: Promise<any> | null = null;
  const cc = document.createElement("canvas"); cc.width = 320; cc.height = 180;
  const countFaces = async (video: HTMLVideoElement) => {
    counting ??= mod.FaceLandmarker.createFromOptions(fileset, { baseOptions: { modelAssetPath: base + "face_landmarker.task", delegate: "CPU" },
      runningMode: "IMAGE", numFaces: 3, minFaceDetectionConfidence: .5 }).then((c: any) => (counter = c));
    if (!counter) { await counting; }
    cc.height = Math.round(320 * (video.videoHeight || 9) / (video.videoWidth || 16));
    cc.getContext("2d")!.drawImage(video, 0, 0, cc.width, cc.height);
    return (counter.detect(cc).faceLandmarks || []).length as number;
  };
  // CPU delegate only: the GPU delegate loads without error on some browsers/GPUs (e.g. Opera GX) but never finds a face.
  const delegate: "GPU" | "CPU" = "CPU";
  const lm: any = await make("CPU");

  const small = document.createElement("canvas"); small.width = small.height = 64;
  const sg = small.getContext("2d", { willReadFrequently: true })!;
  let prev: number[] | null = null, motion = 0, sign = 1, agree = 0;
  const gray = new Float32Array(4096), KEY = [1, 33, 263, 61, 291, 152, 10], key = new Array<number>(14);

  const detect = (video: HTMLVideoElement, ts: number): Metrics => {
    const out = lm.detectForVideo(video, ts);
    const faces: Pt[][] = out.faceLandmarks || [];
    const empty: Metrics = { faces: faces.length, lm: null, yaw: 0, pitch: 0, roll: 0, ear: 0, blink: 0, box: null, bright: 0, sharp: 0, glare: 0, moire: 0, motion };
    if (!faces.length) {
      // no face: still measure the whole frame's brightness, so "too dark to see you" is reported as bad lighting
      prev = null; sg.drawImage(video, 0, 0, 64, 64); const d = sg.getImageData(0, 0, 64, 64).data; let t = 0;
      for (let i = 0; i < d.length; i += 4) t += .299 * d[i] + .587 * d[i + 1] + .114 * d[i + 2];
      empty.bright = t / 4096 / 255; return empty;
    }
    const p = faces[0], W = video.videoWidth, H = video.videoHeight;
    const X = (i: number) => p[i].x * W, Y = (i: number) => p[i].y * H, Z = (i: number) => p[i].z * W;
    const d = (a: number, b: number) => Math.hypot(X(a) - X(b), Y(a) - Y(b));

    // landmark-depth estimate (unambiguous sign): MediaPipe z is smaller = closer to the camera
    const lmYaw = Math.atan2(Z(454) - Z(234), X(454) - X(234)) * 57.3;
    const lmPitch = Math.atan2(Z(10) - Z(152), Y(152) - Y(10)) * 57.3;
    let yaw = lmYaw, pitch = lmPitch, roll = Math.atan2(Y(263) - Y(33), X(263) - X(33)) * 57.3;
    const M = out.facialTransformationMatrixes?.[0]?.data as number[] | undefined;
    if (M && M.length >= 16) {
      const R = (i: number, j: number) => M[j * 4 + i];
      const my = Math.atan2(-R(2, 0), Math.hypot(R(0, 0), R(1, 0))) * 57.3;
      const mp = -Math.atan2(R(2, 1), R(2, 2)) * 57.3;
      // the 4x4 may be row- or column-major; a transpose negates the angles, so learn the sign from the depth estimate
      if (Math.abs(lmYaw) > 6 && Math.abs(my) > 6) agree = Math.max(-30, Math.min(30, agree + (Math.sign(my) === Math.sign(lmYaw) ? 1 : -1)));
      if (agree < -5) sign = -1; else if (agree > 5) sign = 1;
      yaw = sign * my; pitch = sign * mp;
    }
    // EAR, 6-point (same landmarks as the server)
    const ear6 = (a: number[]) => (d(a[1], a[5]) + d(a[2], a[4])) / (2 * Math.max(d(a[0], a[3]), 1e-3));
    const ear = (ear6([33, 160, 158, 133, 153, 144]) + ear6([362, 385, 387, 263, 373, 380])) / 2;
    const bs = out.faceBlendshapes?.[0]?.categories as { categoryName: string; score: number }[] | undefined;
    let blink = 0; if (bs) for (const c of bs) if (c.categoryName === "eyeBlinkLeft" || c.categoryName === "eyeBlinkRight") blink = Math.max(blink, c.score);

    let x0 = 1, y0 = 1, x1 = 0, y1 = 0;
    for (const q of p) { if (q.x < x0) x0 = q.x; if (q.x > x1) x1 = q.x; if (q.y < y0) y0 = q.y; if (q.y > y1) y1 = q.y; }
    x0 = Math.max(0, x0); y0 = Math.max(0, y0); x1 = Math.min(1, x1); y1 = Math.min(1, y1);

    // passive estimates on a 64x64 face crop (live hints only; the server re-checks everything)
    sg.drawImage(video, x0 * W, y0 * H, Math.max(1, (x1 - x0) * W), Math.max(1, (y1 - y0) * H), 0, 0, 64, 64);
    const im = sg.getImageData(0, 0, 64, 64).data;
    let sum = 0, hot = 0;
    for (let i = 0; i < 4096; i++) { const v = .299 * im[i * 4] + .587 * im[i * 4 + 1] + .114 * im[i * 4 + 2]; gray[i] = v; sum += v; if (v > 245) hot++; }
    let l1 = 0, l2 = 0, gsum = 0, n = 0;
    for (let y = 1; y < 63; y++) for (let x = 1; x < 63; x++) {
      const i = y * 64 + x, lap = gray[i - 1] + gray[i + 1] + gray[i - 64] + gray[i + 64] - 4 * gray[i];
      l1 += Math.abs(lap); l2 += lap * lap; gsum += Math.abs(gray[i + 1] - gray[i - 1]) + Math.abs(gray[i + 64] - gray[i - 64]); n++;
    }
    const sharp = Math.min(1, Math.sqrt(l2 / n) / 30);
    const moire = Math.min(1, Math.max(0, (l1 / Math.max(gsum, 1)) * 2.2 - .5)); // high-frequency share of edge energy

    for (let i = 0; i < 7; i++) { key[i * 2] = p[KEY[i]].x; key[i * 2 + 1] = p[KEY[i]].y; }
    if (prev) { let m = 0; for (let i = 0; i < 14; i++) m += Math.abs(key[i] - prev[i]); motion = motion * .85 + Math.min(1, m * 60) * .15; }
    prev ??= new Array<number>(14); for (let i = 0; i < 14; i++) prev[i] = key[i];

    return { faces: faces.length, lm: p, yaw, pitch, roll, ear, blink, box: [x0, y0, x1 - x0, y1 - y0],
      bright: sum / 4096 / 255, sharp, glare: Math.min(1, hot / 4096 * 8), moire, motion };
  };
  return { delegate, detect, countFaces, edges: mod.FaceLandmarker.FACE_LANDMARKS_TESSELATION, contours: mod.FaceLandmarker.FACE_LANDMARKS_CONTOURS };
}
