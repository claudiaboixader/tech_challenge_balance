from __future__ import annotations

from pathlib import Path

from onnxruntime.quantization import QuantType, quantize_dynamic
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

class ShuffleNetBoxGate(nn.Module):
    """Ultra-lightweight stride-16 face gate (<1 MB quantized, fast on 1-thread CPU)."""

    def __init__(self, pretrained: bool = True, head_channels: int = 64) -> None:
        super().__init__()
        weights = models.ShuffleNet_V2_X0_5_Weights.DEFAULT if pretrained else None
        net = models.shufflenet_v2_x0_5(weights=weights)
        # Stride-16 feature map: (B, 96, H/16, W/16) -> 12x12 at image_size=192
        self.stem = nn.Sequential(
            net.conv1,
            net.maxpool,
            net.stage2,
            net.stage3,
        )
        self.head = nn.Sequential(
            nn.Conv2d(96, head_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(head_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(head_channels, 5, kernel_size=1, bias=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.stem(x)
        raw = self.head(feat)
        obj_logit = raw[:, 0:1, :, :]
        box_xywh = torch.sigmoid(raw[:, 1:5, :, :])
        return torch.cat([obj_logit, box_xywh], dim=1)
import torch
import torch.nn.functional as F


def _grid_pos_boxes_to_xyxy(
    boxes_pos: torch.Tensor,
    pos_coords_yx: torch.Tensor,
    grid_h: int,
    grid_w: int,
) -> torch.Tensor:
    """
    Convert positive grid boxes [N_pos, 4] (dx, dy, w, h) at grid indices
    pos_coords_yx [N_pos, 2] (gy, gx) into normalized [0, 1] [N_pos, 4] (x1, y1, x2, y2).
    """
    gy = pos_coords_yx[:, 0].to(dtype=boxes_pos.dtype)
    gx = pos_coords_yx[:, 1].to(dtype=boxes_pos.dtype)

    cx = (gx + boxes_pos[:, 0]) / float(grid_w)
    cy = (gy + boxes_pos[:, 1]) / float(grid_h)
    w = torch.clamp(boxes_pos[:, 2], min=0.0)
    h = torch.clamp(boxes_pos[:, 3], min=0.0)

    x1 = cx - 0.5 * w
    y1 = cy - 0.5 * h
    x2 = cx + 0.5 * w
    y2 = cy + 0.5 * h
    return torch.stack([x1, y1, x2, y2], dim=-1)


def _compute_pos_iou(
    pred_box: torch.Tensor,
    target_box: torch.Tensor,
    pos_coords_yx: torch.Tensor,
    grid_h: int,
    grid_w: int,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Return per-positive-cell IoU tensor of shape [N_pos]."""
    p_xyxy = _grid_pos_boxes_to_xyxy(pred_box, pos_coords_yx, grid_h, grid_w)
    t_xyxy = _grid_pos_boxes_to_xyxy(target_box, pos_coords_yx, grid_h, grid_w)

    inter_w = torch.clamp(
        torch.minimum(p_xyxy[:, 2], t_xyxy[:, 2]) - torch.maximum(p_xyxy[:, 0], t_xyxy[:, 0]),
        min=0.0,
    )
    inter_h = torch.clamp(
        torch.minimum(p_xyxy[:, 3], t_xyxy[:, 3]) - torch.maximum(p_xyxy[:, 1], t_xyxy[:, 1]),
        min=0.0,
    )
    inter_area = inter_w * inter_h

    p_area = torch.clamp(p_xyxy[:, 2] - p_xyxy[:, 0], min=0.0) * torch.clamp(
        p_xyxy[:, 3] - p_xyxy[:, 1], min=0.0
    )
    t_area = torch.clamp(t_xyxy[:, 2] - t_xyxy[:, 0], min=0.0) * torch.clamp(
        t_xyxy[:, 3] - t_xyxy[:, 1], min=0.0
    )
    union_area = torch.clamp(p_area + t_area - inter_area, min=eps)

    return inter_area / union_area


def compute_box_gate_loss(
    preds: torch.Tensor,
    targets: torch.Tensor,
    box_loss_weight: float = 5.0,
    iou_loss_weight: float = 1.0,
    pos_weight: float = 2.5,
) -> tuple[torch.Tensor, float, float, float]:
    pred_obj = preds[:, 0, :, :]
    target_obj = targets[:, 0, :, :]
    _, _, grid_h, grid_w = preds.shape

    pw = torch.tensor(pos_weight, device=preds.device, dtype=preds.dtype)
    obj_loss = F.binary_cross_entropy_with_logits(pred_obj, target_obj, pos_weight=pw)

    pos_mask = target_obj > 0.5
    if pos_mask.any():
        pos_coords_yx = torch.nonzero(pos_mask, as_tuple=False)[:, 1:]  # [N_pos, 2] -> (gy, gx)
        pred_box = preds[:, 1:5, :, :].permute(0, 2, 3, 1)[pos_mask]
        target_box = targets[:, 1:5, :, :].permute(0, 2, 3, 1)[pos_mask]

        box_loss = F.smooth_l1_loss(pred_box, target_box, beta=0.05)

        if iou_loss_weight > 0.0:
            ious = _compute_pos_iou(
                pred_box, target_box, pos_coords_yx, grid_h=grid_h, grid_w=grid_w
            )
            iou_loss = (1.0 - ious).mean()
        else:
            iou_loss = torch.zeros((), device=preds.device, dtype=preds.dtype)
    else:
        box_loss = torch.zeros((), device=preds.device, dtype=preds.dtype)
        iou_loss = torch.zeros((), device=preds.device, dtype=preds.dtype)

    total_loss = obj_loss + box_loss_weight * box_loss + iou_loss_weight * iou_loss
    return total_loss, float(obj_loss.item()), float(box_loss.item()), float(iou_loss.item())

def export_and_quantize_onnx(
    model: nn.Module,
    output_path: Path,
    image_size: int = 192,
    keep_fp32: bool = False,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fp32_path = output_path.with_suffix(".fp32.onnx")
    print(f"Exporting model to ONNX at {fp32_path} ...", flush=True)
    model_cpu = model.eval().cpu()
    dummy = torch.randn(1, 3, image_size, image_size, dtype=torch.float32)

    try:
        torch.onnx.export(
            model_cpu,
            dummy,
            str(fp32_path),
            input_names=["input"],
            output_names=["boxes_grid"],
            opset_version=17,
            dynamo=False,
        )
    except TypeError:
        torch.onnx.export(
            model_cpu,
            dummy,
            str(fp32_path),
            input_names=["input"],
            output_names=["boxes_grid"],
            opset_version=17,
        )

    try:
        quantize_dynamic(
            model_input=str(fp32_path),
            model_output=str(output_path),
            weight_type=QuantType.QInt8,
        )
        if not keep_fp32 and fp32_path.exists():
            fp32_path.unlink()
        return output_path
    except Exception as exc:
        print(f"Dynamic quantization skipped ({exc}); keeping FP32 ONNX at {fp32_path}", flush=True)
        return fp32_path