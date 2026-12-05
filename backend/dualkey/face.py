"""Face measurement on the server.

* MediaPipe FaceLandmarker (Python, same .task file the browser uses): 478 landmarks, head-pose matrix, blendshapes.
  Gives yaw / pitch / roll, the eye aspect ratio and the 2-D nose geometry used by the flat-surface test.
* MTCNN (facenet-pytorch): face box + aligned 160x160 crop, as in the evaluation.
* Face embedding, 512-d L2-normalised. Deployed model = whichever eval/report.json says ("deployed.face_model"):
  - "arcface": InsightFace w600k_r50 (ONNX), MTCNN 5-point similarity alignment to 112x112. Chosen because
    eval/arcface_compare.py measured a lower TEST FRR at the same FAR. NON-COMMERCIAL research licence.
  - "facenet": InceptionResnetV1 (VGGFace2) on the MTCNN 160x160 crop (the baseline).

Sign conventions (unmirrored camera frame): yaw > 0 = the user turned to THEIR left (nose moves to image right);
pitch > 0 = looking up. Verified on VoxCeleb2 frames and their mirror images.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass

import cv2
import numpy as np
import torch
from PIL import Image

from . import config

LEFT_EYE = (33, 160, 158, 133, 153, 144)
RIGHT_EYE = (362, 385, 387, 263, 373, 380)
NOSE_TIP = 1
ARCFACE_TEMPLATE = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655],
                             [70.7299, 92.2041]], np.float32)
MOUTH = (61, 291)


def l2norm(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32)
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)


def eye_aspect_ratio(p: np.ndarray, idx) -> float:
    p1, p2, p3, p4, p5, p6 = (p[i] for i in idx)
    return float((np.linalg.norm(p2 - p6) + np.linalg.norm(p3 - p5)) / (2 * np.linalg.norm(p1 - p4) + 1e-6))


def euler_from_matrix(m: np.ndarray) -> tuple[float, float, float]:
    r = np.asarray(m)[:3, :3]
    sy = np.hypot(r[0, 0], r[1, 0])
    yaw = np.degrees(np.arctan2(-r[2, 0], sy))
    pitch_down = np.degrees(np.arctan2(r[2, 1], r[2, 2]))
    roll = np.degrees(np.arctan2(r[1, 0], r[0, 0]))
    return float(yaw), float(-pitch_down), float(roll)


def nose_coords(p: np.ndarray) -> tuple[float, float]:
    """Nose tip in the affine frame spanned by the eye axis and the eye-to-mouth axis.
    Affine-invariant: a flat photo keeps (a, b) constant under any tilt, a real 3-D head does not."""
    el, er = p[[33, 133]].mean(0), p[[362, 263]].mean(0)
    em = (el + er) / 2
    mouth = p[list(MOUTH)].mean(0)
    basis = np.stack([er - el, mouth - em], 1)
    a, b = np.linalg.solve(basis, p[NOSE_TIP] - em)
    return float(a), float(b)


@dataclass
class Observation:
    ok: bool
    count: int = 0
    reason: str = ""
    box: tuple | None = None          # pixel (x, y, w, h) from MTCNN
    det_prob: float = 0.0
    yaw: float = 0.0
    pitch: float = 0.0
    roll: float = 0.0
    ear_left: float = 0.0
    ear_right: float = 0.0
    blink: float = 0.0               # max of the eyeBlink blendshapes
    nose_ab: tuple = (0.0, 0.0)
    landmarks: np.ndarray | None = None   # (478, 2) pixels
    crop: object = None                    # aligned face for the embedding model (kept in memory only)
    mp_faces: int = 0                      # diagnostics: faces seen by MediaPipe / by MTCNN
    mtcnn_faces: int = 0
    box_source: str = "mtcnn"

    @property
    def ear(self) -> float:
        return (self.ear_left + self.ear_right) / 2

    def summary(self, shape) -> dict:
        h, w = shape[:2]
        x, y, bw, bh = self.box
        x0, y0 = max(x, 0.0), max(y, 0.0)
        x1, y1 = min(x + bw, w), min(y + bh, h)
        return {"box": [round(x0 / w, 4), round(y0 / h, 4), round((x1 - x0) / w, 4), round((y1 - y0) / h, 4)],
                "confidence": round(self.det_prob, 4), "count": self.count}


def landmark_box(p: np.ndarray, w: int, h: int) -> np.ndarray:
    x0, y0 = p.min(0)
    x1, y1 = p.max(0)
    return np.array([max(x0, 0), max(y0, 0), min(x1, w - 1), min(y1, h - 1)], np.float32)


def five_points(p: np.ndarray) -> np.ndarray:
    """MTCNN-order 5 points (image-left eye, image-right eye, nose, image-left mouth, image-right mouth)."""
    eyes = sorted([p[[33, 133]].mean(0), p[[362, 263]].mean(0)], key=lambda q: q[0])
    mouth = sorted([p[61], p[291]], key=lambda q: q[0])
    return np.array([eyes[0], eyes[1], p[NOSE_TIP], mouth[0], mouth[1]], np.float32)


def arcface_align(rgb: np.ndarray, five_points: np.ndarray) -> np.ndarray:
    m, _ = cv2.estimateAffinePartial2D(np.asarray(five_points, np.float32), ARCFACE_TEMPLATE, method=cv2.LMEDS)
    return cv2.warpAffine(rgb, m, (112, 112), borderValue=0.0)


class FaceEngine:
    def __init__(self, device: str = "cpu", model: str | None = None):
        from facenet_pytorch import MTCNN, InceptionResnetV1
        from mediapipe.tasks import python as mpt
        from mediapipe.tasks.python import vision

        self._mp_image = __import__("mediapipe").Image
        self._mp_format = __import__("mediapipe").ImageFormat.SRGB
        opts = vision.FaceLandmarkerOptions(
            base_options=mpt.BaseOptions(model_asset_path=str(config.MODELS / "landmarks" / "face_landmarker.task")),
            running_mode=vision.RunningMode.IMAGE, num_faces=2, min_face_detection_confidence=0.5,
            output_facial_transformation_matrixes=True, output_face_blendshapes=True)
        self.landmarker = vision.FaceLandmarker.create_from_options(opts)
        self._mp_lock = threading.Lock()
        self.mtcnn = MTCNN(image_size=160, margin=14, post_process=True, select_largest=True, keep_all=True,
                           device=device)
        self._torch_lock = threading.Lock()
        self.model = model or config.load_thresholds().face_model
        if self.model == "arcface":
            import onnxruntime as ort
            from .pad import verify_hashes
            folder = config.MODELS / "arcface"
            verify_hashes(folder)
            so = ort.SessionOptions()
            so.log_severity_level = 3
            self.arc = ort.InferenceSession(str(folder / "w600k_r50.onnx"), so, providers=["CPUExecutionProvider"])
            self._arc_input = self.arc.get_inputs()[0].name
        elif self.model == "facenet":
            self.net = InceptionResnetV1(pretrained=None, classify=False).eval()
            state = torch.load(config.MODELS / "20180402-114759-vggface2.pt", map_location="cpu", weights_only=True)
            state = {k: v for k, v in state.items() if not k.startswith("logits.")}
            self.net.load_state_dict(state, strict=True)
        else:
            raise ValueError(f"Unknown face model {self.model!r}")

    # ------------------------------------------------------------ observation
    def observe(self, rgb: np.ndarray) -> Observation:
        rgb = np.ascontiguousarray(rgb)
        h, w = rgb.shape[:2]
        pil = Image.fromarray(rgb)
        with self._torch_lock:
            boxes, probs, points = self.mtcnn.detect(pil, landmarks=True)
        keep = [] if boxes is None else [i for i, p in enumerate(probs) if p is not None and p >= config.FACE_CONF_MIN]
        if len(keep) > 1:
            return Observation(ok=False, count=len(keep), reason="multiple_faces", mp_faces=0, mtcnn_faces=len(keep))
        # MediaPipe gives pose, eyes and geometry. Its detector misses small faces in a full 640x360 frame, so when
        # MTCNN found the face, MediaPipe runs on an upscaled square crop around it (landmarks mapped back);
        # otherwise on the full frame, counting faces itself.
        p, res, n_mp = None, None, 0
        if keep:
            p, res = self._landmarks_in_crop(rgb, boxes[keep[0]])
            n_mp = 1 if p is not None else 0
        if p is None:
            with self._mp_lock:
                res = self.landmarker.detect(self._mp_image(image_format=self._mp_format, data=rgb))
            n_mp = len(res.face_landmarks or [])
            if n_mp:
                p = np.array([[q.x * w, q.y * h] for q in res.face_landmarks[0]], dtype=np.float32)
        count = max(n_mp, len(keep))
        diag = {"mp_faces": n_mp, "mtcnn_faces": len(keep)}
        if p is None:
            return Observation(ok=False, count=count, reason="no_face", **diag)
        if count > 1:
            return Observation(ok=False, count=count, reason="multiple_faces", **diag)
        if keep:
            b, five, prob, src = boxes[keep[0]], points[keep[0]], float(probs[keep[0]]), "mtcnn"
        else:
            b, five, prob, src = landmark_box(p, w, h), five_points(p), 0.0, "mediapipe"
        yaw, pitch, roll = euler_from_matrix(np.array(res.facial_transformation_matrixes[0]))
        blink = 0.0
        if res.face_blendshapes:
            blink = max((c.score for c in res.face_blendshapes[0] if c.category_name in ("eyeBlinkLeft", "eyeBlinkRight")),
                        default=0.0)
        crop = self._crop(rgb, pil, b, five)
        return Observation(ok=True, count=1, box=(float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])),
                           det_prob=prob, box_source=src, **diag, yaw=yaw, pitch=pitch, roll=roll,
                           ear_left=eye_aspect_ratio(p, LEFT_EYE), ear_right=eye_aspect_ratio(p, RIGHT_EYE),
                           blink=float(blink), nose_ab=nose_coords(p), landmarks=p, crop=crop)

    def _landmarks_in_crop(self, rgb, box, out=384, scale=2.2):
        h, w = rgb.shape[:2]
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        side = scale * max(box[2] - box[0], box[3] - box[1])
        x0, y0 = cx - side / 2, cy - side / 2
        k = out / side
        m = np.float32([[k, 0, -x0 * k], [0, k, -y0 * k]])
        crop = np.ascontiguousarray(cv2.warpAffine(rgb, m, (out, out), flags=cv2.INTER_LINEAR,
                                                   borderMode=cv2.BORDER_REPLICATE))
        with self._mp_lock:
            res = self.landmarker.detect(self._mp_image(image_format=self._mp_format, data=crop))
        if not res.face_landmarks:
            return None, None
        p = np.array([[q.x * out / k + x0, q.y * out / k + y0] for q in res.face_landmarks[0]], dtype=np.float32)
        return p, res

    def _crop(self, rgb, pil, box, five_points):
        if self.model == "arcface":
            return arcface_align(rgb, five_points)
        with self._torch_lock:
            return self.mtcnn.extract(pil, box[None, :], None)[0]

    @torch.no_grad()
    def embed_crops(self, crops: list) -> np.ndarray:
        """(n, 512) L2-normalised embeddings."""
        if self.model == "arcface":
            blob = ((np.stack(crops).astype(np.float32) - 127.5) / 127.5).transpose(0, 3, 1, 2)
            with self._torch_lock:
                out = np.concatenate([self.arc.run(None, {self._arc_input: blob[i:i + 1]})[0]
                                      for i in range(len(blob))])
            return l2norm(out)
        with self._torch_lock:
            return l2norm(self.net(torch.stack(crops)).numpy())

    def embed_image(self, rgb: np.ndarray) -> np.ndarray | None:
        """One embedding for a whole image (used by the evaluation tools)."""
        pil = Image.fromarray(np.ascontiguousarray(rgb))
        with self._torch_lock:
            boxes, probs, points = self.mtcnn.detect(pil, landmarks=True)
        if boxes is None:
            return None
        i = int(np.argmax([(bb[2] - bb[0]) * (bb[3] - bb[1]) for bb in boxes]))
        return self.embed_crops([self._crop(np.ascontiguousarray(rgb), pil, boxes[i], points[i])])[0]


def quality(rgb: np.ndarray, obs: Observation) -> dict:
    h, w = rgb.shape[:2]
    x, y, bw, bh = (int(round(v)) for v in obs.box)
    face = cv2.cvtColor(rgb[max(y, 0):y + bh, max(x, 0):x + bw], cv2.COLOR_RGB2GRAY)
    brightness = float(face.mean() / 255) if face.size else 0.0
    lap = float(cv2.Laplacian(face, cv2.CV_64F).var()) if face.size else 0.0
    sharpness = float(min(1.0, lap / 300.0))
    size = float(bw / w)
    issues = []
    if brightness < 0.18:
        issues.append("too_dark")
    if brightness > 0.92:
        issues.append("too_bright")
    if size < 0.12:
        issues.append("too_far")
    if sharpness < 0.02:
        issues.append("blurry")
    if abs(obs.yaw) > config.FRONTAL_MAX_DEG or abs(obs.pitch) > config.FRONTAL_MAX_DEG:
        issues.append("not_frontal")
    return {"brightness": round(brightness, 3), "sharpness": round(sharpness, 3), "face_size": round(size, 3),
            "issues": issues}
