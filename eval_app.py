from __future__ import annotations

import math
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
import onnxruntime as ort
import streamlit as st

from src.evaluate import CustomGridDetector, YuNetDetector


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
MODELS_DIR = Path("models")
DEFAULT_IMAGE_SIZE = 192
IMAGES_PER_ROW = 4


def collect_images(folder: Path, limit: int | None = None) -> list[Path]:
    if not folder.exists() or not folder.is_dir():
        return []
    files = sorted(
        p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )
    return files[:limit] if limit is not None else files


def list_onnx_models(models_dir: Path = MODELS_DIR) -> list[str]:
    if not models_dir.exists() or not models_dir.is_dir():
        return []
    return sorted(p.name for p in models_dir.iterdir() if p.is_file() and p.suffix.lower() == ".onnx")


def infer_detector_kind(model_name: str) -> str:
    return "YuNet" if "yunet" in model_name.lower() else "CustomGrid"


def infer_image_size_from_onnx(model_path: Path, fallback: int = DEFAULT_IMAGE_SIZE) -> int:
    try:
        sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        shape = sess.get_inputs()[0].shape
        if len(shape) >= 4 and isinstance(shape[2], int) and shape[2] > 0:
            return int(shape[2])
    except Exception:
        pass
    return fallback


@st.cache_resource
def load_detector(
    kind: str,
    model_path_str: str,
    nms_iou: float,
    label: str,
):
    path = Path(model_path_str)
    if kind == "YuNet":
        return YuNetDetector(
            model_path=path,
            score_threshold=0.05,
            nms_iou_threshold=nms_iou,
            name=label,
        )
    img_size = infer_image_size_from_onnx(path, fallback=DEFAULT_IMAGE_SIZE)
    return CustomGridDetector(
        model_path=path,
        image_size=img_size,
        conf_threshold=0.05,
        nms_iou_threshold=nms_iou,
        name=label,
    )


@st.cache_data(show_spinner=False)
def run_raw_inference(
    kind: str,
    model_path_str: str,
    nms_iou: float,
    label: str,
    pos_paths_str: list[str],
    neg_paths_str: list[str],
) -> dict:
    """Run inference and cache normalized predictions for positive and negative images."""
    det = load_detector(kind, model_path_str, nms_iou, label)

    pos_preds: dict[str, list[tuple[float, float, float, float, float]]] = {}
    neg_preds: dict[str, list[tuple[float, float, float, float, float]]] = {}

    for p_str in pos_paths_str:
        boxes = det.predict_norm(Path(p_str))
        pos_preds[p_str] = [
            (float(x), float(y), float(w), float(h), float(s)) for x, y, w, h, s in boxes
        ]

    for n_str in neg_paths_str:
        boxes = det.predict_norm(Path(n_str))
        neg_preds[n_str] = [
            (float(x), float(y), float(w), float(h), float(s)) for x, y, w, h, s in boxes
        ]

    return {
        "size_mb": getattr(det, "size_mb", 0.0),
        "pos_preds": pos_preds,
        "neg_preds": neg_preds,
    }


def filter_boxes(
    boxes: list[tuple[float, float, float, float, float]],
    threshold: float,
) -> list[tuple[float, float, float, float, float]]:
    return [b for b in boxes if b[4] >= threshold]


def compute_gate_metrics(
    raw_cache: dict,
    pos_paths_str: list[str],
    neg_paths_str: list[str],
    threshold: float,
) -> dict[str, float]:
    tp = fn = fp = tn = 0
    scores: list[float] = []
    areas: list[float] = []
    boxes_per_pos: list[int] = []

    for p_str in pos_paths_str:
        kept = filter_boxes(raw_cache["pos_preds"].get(p_str, []), threshold)
        boxes_per_pos.append(len(kept))
        if kept:
            tp += 1
            for _, _, nw, nh, sc in kept:
                scores.append(sc)
                areas.append(nw * nh)
        else:
            fn += 1

    for n_str in neg_paths_str:
        kept = filter_boxes(raw_cache["neg_preds"].get(n_str, []), threshold)
        if kept:
            fp += 1
        else:
            tn += 1

    total = tp + fn + fp + tn
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    fnr = 1.0 - recall if (tp + fn) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    accuracy = (tp + tn) / total if total > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return {
        "size_mb": raw_cache["size_mb"],
        "gate_recall": recall,
        "gate_fnr": fnr,
        "gate_fpr": fpr,
        "gate_precision": precision,
        "gate_f1": f1,
        "gate_accuracy": accuracy,
        "pred_mean_score": float(np.mean(scores)) if scores else 0.0,
        "pred_mean_area": float(np.mean(areas)) if areas else 0.0,
        "pred_boxes_per_pos": float(np.mean(boxes_per_pos)) if boxes_per_pos else 0.0,
        "tp": tp,
        "fn": fn,
        "fp": fp,
        "tn": tn,
    }


def draw_boxes(
    img_path: Path,
    boxes: list[tuple[float, float, float, float, float]],
    color: tuple[int, int, int] = (0, 255, 80),
) -> Image.Image:
    with Image.open(img_path) as raw:
        canvas = raw.convert("RGB")
    w, h = canvas.size
    draw = ImageDraw.Draw(canvas)
    for nx, ny, nw, nh, score in boxes:
        x1 = nx * w
        y1 = ny * h
        x2 = (nx + nw) * w
        y2 = (ny + nh) * h
        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
        draw.text((x1 + 3, max(0.0, y1 - 14.0)), f"{score:.2f}", fill=color)
    return canvas


def main() -> None:
    st.set_page_config(page_title="Face Gate Screenshot Evaluator", layout="wide")
    st.title("Interactive Face Gate Evaluation on Screenshots")
    st.caption(
        "Select a model from the `models/` folder and adjust the `threshold` and `NMS IoU threshold` live."
    )

    available_models = list_onnx_models(MODELS_DIR)

    with st.sidebar:
        st.header("1. Model")
        if not available_models:
            st.error(f"No `.onnx` files found in `{MODELS_DIR}`.")
            return

        selected_model = st.selectbox("Available model", available_models, index=0)

        st.header("2. Thresholds")

        threshold = st.slider(
            "Confidence threshold",
            min_value=0.05,
            max_value=0.95,
            value=0.40,
            step=0.01,
            help=(
                "Filters detections by confidence score. "
                "Lower: fewer false negatives; Higher: fewer false positives."
            ),
        )

        nms_iou = st.slider(
            "NMS IoU threshold",
            min_value=0.10,
            max_value=0.80,
            value=0.40,
            step=0.05,
            help=(
                "Non-Maximum Suppression threshold (IoU between boxes) to remove duplicate boxes "
                "on the same face. Lower: suppresses more overlapping boxes; "
                "Higher: keeps more overlapping boxes."
            ),
        )

        st.header("3. Screenshot Folders")
        pos_dir = Path(st.text_input("Positive folder (with faces)", "data/screenshots/positive"))
        neg_dir = Path(st.text_input("Negative folder (without faces)", "data/screenshots/negative"))
        limit_val = st.number_input("Max images per folder (0 = all)", min_value=0, value=10, step=10)
        limit = None if limit_val == 0 else int(limit_val)

    kind = infer_detector_kind(selected_model)
    model_path = str(MODELS_DIR / selected_model)

    pos_paths = collect_images(pos_dir, limit=limit)
    neg_paths = collect_images(neg_dir, limit=limit)
    pos_strs = [str(p) for p in pos_paths]
    neg_strs = [str(p) for p in neg_paths]

    st.info(
        f"**Model:** `{selected_model}` ({kind}) · "
        f"**Images:** {len(pos_paths)} positive and {len(neg_paths)} negative."
    )

    if not pos_paths and not neg_paths:
        st.warning("No images found in the specified folders. Check the paths in the sidebar.")
        return

    raw_preds = run_raw_inference(kind, model_path, nms_iou, selected_model, pos_strs, neg_strs)
    metrics = compute_gate_metrics(raw_preds, pos_strs, neg_strs, threshold)

    # --- Metrics at current threshold ---
    st.subheader(f"Metrics at threshold = {threshold:.2f} (NMS IoU = {nms_iou:.2f})")
    st.dataframe(
        [
            {
                "Model": selected_model,
                "Size (MB)": round(metrics["size_mb"], 2),
                "Recall": round(metrics["gate_recall"], 4),
                "FNR (1-Rec)": round(metrics["gate_fnr"], 4),
                "FPR": round(metrics["gate_fpr"], 4),
                "Precision": round(metrics["gate_precision"], 4),
                "F1": round(metrics["gate_f1"], 4),
                "Accuracy": round(metrics["gate_accuracy"], 4),
                "Mean Area": round(metrics["pred_mean_area"], 4),
                "Boxes/Pos": round(metrics["pred_boxes_per_pos"], 2),
            }
        ],
        use_container_width=True,
    )

    # --- Threshold sweep ---
    st.subheader("Confidence thresholds (0.20, 0.35, 0.50, 0.65, 0.80)")
    sweep_thresholds = [0.20, 0.35, 0.50, 0.65, 0.80]
    sweep_rows = []
    for t in sweep_thresholds:
        m = compute_gate_metrics(raw_preds, pos_strs, neg_strs, t)
        sweep_rows.append(
            {
                "threshold": t,
                "Recall": round(m["gate_recall"], 3),
                "FNR": round(m["gate_fnr"], 3),
                "FPR": round(m["gate_fpr"], 3),
                "Precision": round(m["gate_precision"], 3),
                "F1": round(m["gate_f1"], 3),
            }
        )
    st.dataframe(sweep_rows, use_container_width=True)

    # --- Visual inspection: 4 images in a single row ---
    st.subheader("Visual inspection per screenshot")
    split_choice = st.radio("Image set", ["Positive", "Negative"], horizontal=True)
    active_paths = pos_paths if split_choice == "Positive" else neg_paths
    active_preds_map = raw_preds["pos_preds"] if split_choice == "Positive" else raw_preds["neg_preds"]

    if not active_paths:
        st.info("No images in this set.")
        return

    num_pages = math.ceil(len(active_paths) / IMAGES_PER_ROW)
    page = st.number_input(
        f"Group of 4 images (page 1 to {num_pages})",
        min_value=1,
        max_value=num_pages,
        value=1,
        step=1,
    )
    start_idx = (int(page) - 1) * IMAGES_PER_ROW
    batch_paths = active_paths[start_idx : start_idx + IMAGES_PER_ROW]

    cols = st.columns(IMAGES_PER_ROW)
    for col_i in range(IMAGES_PER_ROW):
        with cols[col_i]:
            if col_i < len(batch_paths):
                img_path = batch_paths[col_i]
                raw_boxes = active_preds_map.get(str(img_path), [])
                kept_boxes = filter_boxes(raw_boxes, threshold)
                st.markdown(
                    f"**`{img_path.name}`** · {len(kept_boxes)} boxes (>= {threshold:.2f})"
                )
                st.image(draw_boxes(img_path, kept_boxes, color=(0, 255, 80)), use_container_width=True)
            else:
                st.empty()


if __name__ == "__main__":
    main()