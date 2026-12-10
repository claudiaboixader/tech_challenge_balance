from __future__ import annotations

from pathlib import Path
import urllib.request

import torch
from torch.utils.data import DataLoader

from src.data import FaceGateBoxDataset, collect_negative_records, parse_wider_face_annotations
from src.model import ShuffleNetBoxGate, compute_box_gate_loss, export_and_quantize_onnx
from src.utils import get_file_size_mb

DEFAULT_YUNET_URL = (
    "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/"
    "models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
)
DEFAULT_YUNET_PATH = Path("models/face_detection_yunet_2023mar.onnx")

def evaluate_val_loader(
    model: torch.nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    pos_weight: float = 5.0,
    box_loss_weight: float = 5.0,
    iou_loss_weight: float = 1.0,
) -> tuple[float, float, float, float]:
    """Compute validation loss components without updating weights or running augmentations."""
    model.eval()
    total_loss = 0.0
    total_obj = 0.0
    total_box = 0.0
    total_iou = 0.0
    total_samples = 0

    with torch.no_grad():
        for x, y in val_loader:
            x = x.to(device)
            y = y.to(device)
            preds = model(x)
            loss, obj_val, box_val, iou_val = compute_box_gate_loss(
                preds,
                y,
                box_loss_weight=box_loss_weight,
                iou_loss_weight=iou_loss_weight,
                pos_weight=pos_weight,
            )

            batch_n = x.size(0)
            total_loss += float(loss.item()) * batch_n
            total_obj += float(obj_val) * batch_n
            total_box += float(box_val) * batch_n
            total_iou += float(iou_val) * batch_n
            total_samples += batch_n

    denom = max(total_samples, 1)
    return total_loss / denom, total_obj / denom, total_box / denom, total_iou / denom

def _compute_grid_pos_iou(
    preds: torch.Tensor,
    targets: torch.Tensor,
    pos_mask: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Return per-positive-cell IoU [N_pos] in normalized [0, 1] image coordinates."""
    _, _, grid_h, grid_w = targets.shape
    pos_coords_yx = torch.nonzero(pos_mask, as_tuple=False)[:, 1:]  # [N_pos, 2] -> (gy, gx)
    gy = pos_coords_yx[:, 0].to(dtype=preds.dtype)
    gx = pos_coords_yx[:, 1].to(dtype=preds.dtype)

    pred_box = preds[:, 1:5, :, :].permute(0, 2, 3, 1)[pos_mask]
    targ_box = targets[:, 1:5, :, :].permute(0, 2, 3, 1)[pos_mask]

    p_cx = (gx + pred_box[:, 0]) / float(grid_w)
    p_cy = (gy + pred_box[:, 1]) / float(grid_h)
    p_w = torch.clamp(pred_box[:, 2], min=0.0)
    p_h = torch.clamp(pred_box[:, 3], min=0.0)

    t_cx = (gx + targ_box[:, 0]) / float(grid_w)
    t_cy = (gy + targ_box[:, 1]) / float(grid_h)
    t_w = torch.clamp(targ_box[:, 2], min=0.0)
    t_h = torch.clamp(targ_box[:, 3], min=0.0)

    p_x1, p_y1 = p_cx - 0.5 * p_w, p_cy - 0.5 * p_h
    p_x2, p_y2 = p_cx + 0.5 * p_w, p_cy + 0.5 * p_h
    t_x1, t_y1 = t_cx - 0.5 * t_w, t_cy - 0.5 * t_h
    t_x2, t_y2 = t_cx + 0.5 * t_w, t_cy + 0.5 * t_h

    inter_w = torch.clamp(torch.minimum(p_x2, t_x2) - torch.maximum(p_x1, t_x1), min=0.0)
    inter_h = torch.clamp(torch.minimum(p_y2, t_y2) - torch.maximum(p_y1, t_y1), min=0.0)
    inter_area = inter_w * inter_h

    p_area = (p_x2 - p_x1) * (p_y2 - p_y1)
    t_area = (t_x2 - t_x1) * (t_y2 - t_y1)
    union_area = torch.clamp(p_area + t_area - inter_area, min=eps)

    return inter_area / union_area

def train_custom_model(
    model: torch.nn.Module = ShuffleNetBoxGate(),
    device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu"),
    output_path: Path = Path("models/custom.onnx"),
    epochs: int = 10,
    batch_size: int = 32,
    lr: float = 1e-3,
    image_size: int = 192,
    data_root: Path = Path("data"),
    negatives_dir: Path = Path("data/negatives/train"),
    val_negatives_dir: Path = Path("data/negatives/val"),
    max_per_class: int | None = 1200,
    val_max_per_class: int | None = 200,
    log_every: int = 20,
    pos_weight: float = 5.0,
) -> Path:
    print("[1/5] Collecting WIDER FACE train & val positives...", flush=True)
    train_pos = parse_wider_face_annotations(data_root=data_root, split="train", min_face_px=24)
    val_pos = parse_wider_face_annotations(data_root=data_root, split="val", min_face_px=24)
    print(f"[1/5] Found {len(train_pos)} train pos, {len(val_pos)} val pos", flush=True)

    print("[2/5] Collecting train & val negatives...", flush=True)
    train_neg_dir = negatives_dir
    val_neg_dir = val_negatives_dir

    train_neg = collect_negative_records(
        negatives_dir=train_neg_dir,
        limit=len(train_pos) if not max_per_class else max_per_class,
    )
    val_neg = collect_negative_records(
        negatives_dir=val_neg_dir,
        limit=len(val_pos) if not val_max_per_class else val_max_per_class,
    )
    print(f"[2/5] Found {len(train_neg)} train neg, {len(val_neg)} val neg", flush=True)

    train_pos = train_pos[:max_per_class]
    train_neg = train_neg[:max_per_class]

    val_pos = val_pos[:val_max_per_class]
    val_neg = val_neg[:val_max_per_class]

    train_records = train_pos + train_neg
    val_records = val_pos + val_neg
    if not train_records:
        raise RuntimeError("No training records found. Check WIDER FACE and data/negatives.")

    print(
        f"[3/5] Building train ({len(train_records)}) & val ({len(val_records)}) datasets...",
        flush=True,
    )
    grid_size = image_size // 16
    train_dataset = FaceGateBoxDataset(
        records=train_records,
        image_size=image_size,
        grid_size=grid_size,
        augment=True,
    )
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)

    val_loader = None
    if val_records:
        val_dataset = FaceGateBoxDataset(
            records=val_records,
            image_size=image_size,
            grid_size=grid_size,
            augment=False,
        )
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    ckpt_path = output_path.with_suffix(".pt")
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    best_metric = float("inf")

    total_batches = len(train_loader)
    print(
        f"[4/5] Training on {device} for {epochs} epochs ({total_batches} batches/epoch)...",
        flush=True,
    )

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        train_iou_sum = 0.0
        train_pos_cells = 0

        for batch_idx, (x, y) in enumerate(train_loader, start=1):
            x = x.to(device)
            y = y.to(device)

            optimizer.zero_grad()
            preds = model(x)
            loss, obj_val, box_val, iou_loss_val = compute_box_gate_loss(
                preds, y, pos_weight=pos_weight
            )
            loss.backward()
            optimizer.step()

            running_loss += float(loss.item()) * x.size(0)

            with torch.no_grad():
                pos_mask = y[:, 0, :, :] > 0.5
                if pos_mask.any():
                    ious = _compute_grid_pos_iou(preds, y, pos_mask)
                    train_iou_sum += float(ious.sum().item())
                    train_pos_cells += int(ious.numel())

            if batch_idx % log_every == 0 or batch_idx == total_batches:
                print(
                    f"Epoch {epoch}/{epochs} | Batch {batch_idx}/{total_batches} "
                    f"| loss: {loss.item():.4f} (obj: {obj_val:.4f}, box: {box_val:.4f}, iou: {iou_loss_val:.4f})",
                    flush=True,
                )

        train_loss = running_loss / len(train_dataset)
        train_iou = train_iou_sum / train_pos_cells if train_pos_cells > 0 else 0.0

        if val_loader is not None:
            val_loss, val_obj, val_box, val_iou = evaluate_val_loader(
                model, val_loader, device, pos_weight=pos_weight
            )
            print(
                f"Epoch {epoch}/{epochs} - train_loss: {train_loss:.4f} (iou: {train_iou:.4f}) "
                f"| val_loss: {val_loss:.4f} (obj: {val_obj:.4f}, box: {val_box:.4f}, iou: {val_iou:.4f})",
                flush=True,
            )
            monitor_loss = val_loss
        else:
            print(
                f"Epoch {epoch}/{epochs} - train_loss: {train_loss:.4f} (iou: {train_iou:.4f})",
                flush=True,
            )
            monitor_loss = train_loss

        if monitor_loss < best_metric:
            best_metric = monitor_loss
            torch.save(model.state_dict(), ckpt_path)

    print("[5/5] Exporting best checkpoint to ONNX...", flush=True)
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    export_and_quantize_onnx(
        model=model,
        output_path=output_path,
        image_size=image_size,
    )
    return output_path


def prepare_baseline(
    output_path: Path = DEFAULT_YUNET_PATH,
    url: str = DEFAULT_YUNET_URL,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not output_path.exists():
        print(f"Downloading YuNet ONNX baseline from {url} ...")
        urllib.request.urlretrieve(url, output_path)

    size_mb = get_file_size_mb(output_path)
    if size_mb < 0.05:
        raise RuntimeError(
            f"Downloaded file at {output_path} is only {size_mb:.4f} MB (likely an HTML or Git LFS pointer). "
            "Download face_detection_yunet_2023mar.onnx directly from OpenCV Zoo or Hugging Face."
        )

    under_budget = size_mb < 2.0
    print(f"Baseline ready: {output_path} | Size: {size_mb:.3f} MB | <2 MB: {under_budget}")
    return output_path


def run_train(args) -> None:
    if args.model == "baseline":
        prepare_baseline(output_path=DEFAULT_YUNET_PATH)
    elif args.model == "custom":
        print("Training with pos_weight: ", args.pos_weight)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = ShuffleNetBoxGate(pretrained=True).to(device)
        train_custom_model(
            model=model,
            device=device,
            output_path=Path(getattr(args, "output", "models/custom.onnx")),
            epochs=int(getattr(args, "epochs", 10)),
            batch_size=int(getattr(args, "batch_size", 32)),
            lr=float(getattr(args, "lr", 1e-3)),
            image_size=int(getattr(args, "image_size", 224)),
            data_root=Path(getattr(args, "data_root", "data")),
            negatives_dir=Path(getattr(args, "negatives_dir", "data/negatives")),
            pos_weight=float(getattr(args, "pos_weight", 3.5)),
        )
    else:
        raise ValueError(f"Unsupported model type: {args.model}")