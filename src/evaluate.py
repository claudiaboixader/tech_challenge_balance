from __future__ import annotations

import os

os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")

from abc import ABC, abstractmethod
from pathlib import Path
import time

from PIL import Image, ImageDraw
import cv2
import numpy as np
import onnxruntime as ort

from src.utils import IMAGENET_MEAN, IMAGENET_STD, get_file_size_mb, letterbox_image

try:
    cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
except Exception:
    pass

BoxScore = tuple[float, float, float, float, float]  # (x, y, w, h, score) in [0, 1]


def _downscale_bgr(bgr: np.ndarray, max_side: int | None) -> tuple[np.ndarray, int, int]:
    """Optionally downscale BGR image so max(h, w) <= max_side (trades detail for speed)."""
    orig_h, orig_w = bgr.shape[:2]
    if max_side is None or max_side <= 0:
        return bgr, orig_w, orig_h

    longest = max(orig_w, orig_h)
    if longest <= max_side:
        return bgr, orig_w, orig_h

    scale = max_side / float(longest)
    new_w = max(1, int(round(orig_w * scale)))
    new_h = max(1, int(round(orig_h * scale)))
    # INTER_NEAREST is fastest if you want maximum speed reduction at lower visual quality;
    # INTER_AREA is cleaner when downscaling.
    resized = cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
    return resized, new_w, new_h


class BaseFaceDetector(ABC):
    def __init__(self, name: str, model_path: Path) -> None:
        self.name = name
        self.model_path = model_path
        self.size_mb = get_file_size_mb(model_path)
        self.last_detect_ms: float = 0.0

    @abstractmethod
    def predict_norm(self, img_path: Path) -> list[BoxScore]:
        """Return normalized [x, y, w, h, score] boxes in [0, 1] for original image size."""

    def predict_norm_with_time(self, img_path: Path) -> tuple[list[BoxScore], float]:
        """Return (boxes, detection_ms) measuring only the detector inference call."""
        boxes = self.predict_norm(img_path)
        return boxes, self.last_detect_ms


class CustomGridDetector(BaseFaceDetector):
    def __init__(
        self,
        model_path: Path,
        image_size: int = 224,
        conf_threshold: float = 0.4,
        nms_iou_threshold: float = 0.4,
        max_side: int =480,
        name: str = "Custom MobileNetV3",
    ) -> None:
        super().__init__(name=name, model_path=model_path)
        self.image_size = image_size
        self.conf_threshold = conf_threshold
        self.nms_iou_threshold = nms_iou_threshold
        self.max_side = max_side

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(model_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name

    def predict_norm(self, img_path: Path) -> list[BoxScore]:
        with Image.open(img_path) as raw_img:
            img = raw_img.convert("RGB")
        orig_w, orig_h = img.size

        if self.max_side is not None and self.max_side > 0 and max(orig_w, orig_h) > self.max_side:
            scale_down = self.max_side / float(max(orig_w, orig_h))
            work_img = img.resize(
                (max(1, int(round(orig_w * scale_down))), max(1, int(round(orig_h * scale_down)))),
                resample=Image.Resampling.NEAREST,
            )
        else:
            work_img = img

        canvas, scale, pad_x, pad_y = letterbox_image(work_img, target_size=self.image_size)
        arr = np.asarray(canvas, dtype=np.float32) / 255.0
        inp = np.ascontiguousarray(
            np.transpose((arr - IMAGENET_MEAN) / IMAGENET_STD, (2, 0, 1))[None, ...]
        )

        t0 = time.perf_counter()
        grid = self.session.run(None, {self.input_name: inp})[0]
        self.last_detect_ms = (time.perf_counter() - t0) * 1000.0

        if grid.ndim == 4:
            grid = grid[0]
        _, grid_h, grid_w = grid.shape

        probs = 1.0 / (1.0 + np.exp(-np.clip(grid[0], -40.0, 40.0)))
        candidates = np.argwhere(probs >= self.conf_threshold)
        if len(candidates) == 0:
            return []

        work_w, work_h = work_img.size
        boxes_px: list[list[float]] = []
        scores: list[float] = []
        norm_boxes: list[BoxScore] = []

        for gy_idx, gx_idx in candidates:
            gy = int(gy_idx)
            gx = int(gx_idx)
            score = float(probs[gy, gx])

            cx_sq = (gx + float(grid[1, gy, gx])) / grid_w * self.image_size
            cy_sq = (gy + float(grid[2, gy, gx])) / grid_h * self.image_size
            w_sq = float(grid[3, gy, gx]) * self.image_size
            h_sq = float(grid[4, gy, gx]) * self.image_size

            x1_work = (cx_sq - 0.5 * w_sq - pad_x) / scale
            y1_work = (cy_sq - 0.5 * h_sq - pad_y) / scale
            w_work = w_sq / scale
            h_work = h_sq / scale

            x1_c = max(0.0, min(float(work_w), x1_work))
            y1_c = max(0.0, min(float(work_h), y1_work))
            w_c = max(0.0, min(float(work_w) - x1_c, w_work))
            h_c = max(0.0, min(float(work_h) - y1_c, h_work))
            if w_c <= 0.0 or h_c <= 0.0:
                continue

            boxes_px.append([x1_c, y1_c, w_c, h_c])
            scores.append(score)
            norm_boxes.append(
                (x1_c / work_w, y1_c / work_h, w_c / work_w, h_c / work_h, score)
            )

        if not boxes_px:
            return []

        indices = cv2.dnn.NMSBoxes(
            boxes_px,
            scores,
            score_threshold=self.conf_threshold,
            nms_threshold=self.nms_iou_threshold,
        )
        return [norm_boxes[int(i)] for i in np.array(indices).flatten()] if len(indices) else []


class YuNetDetector(BaseFaceDetector):
    def __init__(
        self,
        model_path: Path,
        score_threshold: float = 0.5,
        nms_iou_threshold: float = 0.3,
        max_side: int =480,
        name: str = "YuNet Baseline",
    ) -> None:
        super().__init__(name=name, model_path=model_path)
        cv2.setNumThreads(1)
        self.score_threshold = score_threshold
        self.nms_iou_threshold = nms_iou_threshold
        self.max_side = max_side
        self._input_size: tuple[int, int] = (320, 320)
        self._detector = cv2.FaceDetectorYN.create(
            str(self.model_path),
            "",
            self._input_size,
            score_threshold=self.score_threshold,
            nms_threshold=self.nms_iou_threshold,
        )

    def predict_norm(self, img_path: Path) -> list[BoxScore]:
        raw_bgr = cv2.imread(str(img_path))
        if raw_bgr is None:
            self.last_detect_ms = 0.0
            return []

        det_bgr, det_w, det_h = _downscale_bgr(raw_bgr, self.max_side)
        if (det_w, det_h) != self._input_size:
            self._detector.setInputSize((det_w, det_h))
            self._input_size = (det_w, det_h)

        t0 = time.perf_counter()
        _, faces = self._detector.detect(det_bgr)
        self.last_detect_ms = (time.perf_counter() - t0) * 1000.0

        if faces is None:
            return []

        out: list[BoxScore] = []
        for f in faces:
            x = max(0.0, min(1.0, float(f[0]) / max(det_w, 1)))
            y = max(0.0, min(1.0, float(f[1]) / max(det_h, 1)))
            w = max(0.0, min(1.0 - x, float(f[2]) / max(det_w, 1)))
            h = max(0.0, min(1.0 - y, float(f[3]) / max(det_h, 1)))
            if w > 0.0 and h > 0.0:
                out.append((x, y, w, h, float(f[-1])))
        return out


def evaluate_gate_binary(
    detector: BaseFaceDetector,
    pos_paths: list[Path],
    neg_paths: list[Path],
) -> dict[str, float]:
    latencies_ms: list[float] = []
    tp = fn = fp = tn = 0

    for img_path in pos_paths:
        preds, det_ms = detector.predict_norm_with_time(img_path)
        latencies_ms.append(det_ms)

        if preds:
            tp += 1
        else:
            fn += 1

    for neg_path in neg_paths:
        preds, det_ms = detector.predict_norm_with_time(neg_path)
        latencies_ms.append(det_ms)
        if preds:
            fp += 1
        else:
            tn += 1

    total = tp + fn + fp + tn
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    accuracy = (tp + tn) / total if total > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return {
        "size_mb": detector.size_mb,
        "gate_recall": recall,
        "gate_fpr": fpr,
        "gate_precision": precision,
        "gate_f1": f1,
        "gate_accuracy": accuracy,
        "latency_ms_1t": float(np.mean(latencies_ms)) if latencies_ms else 0.0,
    }


def save_all_eval_visuals(
    detector: BaseFaceDetector,
    image_paths: list[Path],
    out_dir: Path,
    prefix: str = "",
    max_images: int = 50,
) -> list[Path]:
    """Run inference on image_paths and save annotated visuals for all images."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    limit = len(image_paths) if max_images <= 0 else min(len(image_paths), max_images)
    for img_path in image_paths[:limit]:
        preds = detector.predict_norm(img_path)
        out_name = f"{prefix}{img_path.name}" if prefix else img_path.name
        out_path = out_dir / out_name
        save_prediction_visual(img_path=img_path, preds=preds, out_path=out_path)
        saved.append(out_path)

    return saved


def save_prediction_visual(
    img_path: Path,
    preds: list[BoxScore] | None,
    out_path: Path,
) -> Path:
    """Draw predicted bounding boxes and scores on img_path and write to out_path."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with Image.open(img_path) as raw_img:
        canvas = raw_img.convert("RGB")
    w, h = canvas.size
    draw = ImageDraw.Draw(canvas)

    for nx, ny, nw, nh, score in (preds or []):
        x1 = nx * w
        y1 = ny * h
        x2 = (nx + nw) * w
        y2 = (ny + nh) * h
        draw.rectangle([x1, y1, x2, y2], outline=(0, 255, 80), width=2)
        draw.text((x1 + 2, max(0.0, y1 - 12.0)), f"{score:.2f}", fill=(0, 255, 80))

    canvas.save(out_path, quality=90)
    return out_path