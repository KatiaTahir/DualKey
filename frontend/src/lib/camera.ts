// Camera + microphone access with friendly, classified errors.
export type DeviceErr = "no_camera" | "no_mic" | "blocked_camera" | "blocked_mic" | "busy_camera" | "busy_mic" | "insecure" | "unknown_camera" | "unknown_mic";

export class DeviceError extends Error { constructor(public kind: DeviceErr, msg: string) { super(msg); } }

function classify(err: unknown, what: "camera" | "mic"): DeviceError {
  const n = (err as DOMException)?.name;
  if (!window.isSecureContext || !navigator.mediaDevices) return new DeviceError("insecure", "Open DualKey at http://localhost:8600 on this computer.");
  if (n === "NotAllowedError" || n === "SecurityError") return new DeviceError(what === "camera" ? "blocked_camera" : "blocked_mic", n);
  if (n === "NotFoundError" || n === "OverconstrainedError") return new DeviceError(what === "camera" ? "no_camera" : "no_mic", n);
  if (n === "NotReadableError" || n === "AbortError") return new DeviceError(what === "camera" ? "busy_camera" : "busy_mic", n);
  return new DeviceError(what === "camera" ? "unknown_camera" : "unknown_mic", n || "unknown");
}

let camStream: MediaStream | null = null;
export async function openCamera(): Promise<MediaStream> {
  if (camStream && camStream.getVideoTracks().some(t => t.readyState === "live")) return camStream;
  try {
    camStream = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: "user" }, audio: false });
    return camStream;
  } catch (e) { throw classify(e, "camera"); }
}
/** False when the camera was open but its track died (e.g. the laptop slept, or another app took the camera). */
export const cameraLive = () => !camStream || camStream.getVideoTracks().some(t => t.readyState === "live");

export async function openMic(): Promise<MediaStream> {
  try {
    return await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: false, noiseSuppression: false, autoGainControl: true } });
  } catch (e) { throw classify(e, "mic"); }
}

/** True when the browser already has camera permission (so the landing can start the feed without a prompt). */
export async function cameraGranted(): Promise<boolean> {
  try { const s = await navigator.permissions.query({ name: "camera" as PermissionName }); return s.state === "granted"; }
  catch { return false; }
}

/** Grab one unmirrored JPEG from the video, longest side <= maxSide (API.md §5). */
export function grabFrame(video: HTMLVideoElement, maxSide: number, quality = .85): Promise<Blob> {
  const vw = video.videoWidth, vh = video.videoHeight, s = Math.min(1, maxSide / Math.max(vw, vh));
  const c = document.createElement("canvas"); c.width = Math.round(vw * s); c.height = Math.round(vh * s);
  c.getContext("2d")!.drawImage(video, 0, 0, c.width, c.height);
  return new Promise((res, rej) => c.toBlob(b => (b ? res(b) : rej(new Error("toBlob failed"))), "image/jpeg", quality));
}
