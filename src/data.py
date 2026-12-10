from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageOps
import torch
from torch.utils.data import Dataset
from torchvision import datasets, transforms

from src.utils import IMAGE_EXTS, IMAGENET_MEAN, IMAGENET_STD, letterbox_image


def parse_wider_face_annotations(
    data_root: Path,
    split: str = "train",
    min_face_px: int = 24,
) -> list[tuple[Path, list[list[float]]]]:
    """Return (image_path, [[x1, y1, x2, y2], ...]) in pixel coordinates."""
    split_dir = data_root / "widerface" / "wider_face_split"
    images_dir = data_root / "widerface" / f"WIDER_{split}" / "images"
    ann_file = split_dir / f"wider_face_{split}_bbx_gt.txt"

    if not ann_file.exists() or not images_dir.exists():
        datasets.WIDERFace(root=str(data_root), split=split, download=True)

    if not ann_file.exists():
        raise FileNotFoundError(f"Annotation file not found: {ann_file}")

    lines = [line.strip() for line in ann_file.read_text(encoding="utf-8").splitlines()]
    records: list[tuple[Path, list[list[float]]]] = []

    i = 0
    while i < len(lines):
        rel_path = lines[i]
        i += 1
        if i >= len(lines):
            break
        num_faces = int(lines[i])
        i += 1

        row_count = max(num_faces, 1)
        box_rows = lines[i : i + row_count]
        i += row_count

        if num_faces <= 0:
            continue

        boxes_xyxy: list[list[float]] = []
        for row in box_rows:
            parts = row.split()
            if len(parts) < 4:
                continue
            x, y, w, h = float(parts[0]), float(parts[1]), float(parts[2]), float(parts[3])
            if w >= min_face_px and h >= min_face_px:
                boxes_xyxy.append([x, y, x + w, y + h])

        if boxes_xyxy:
            img_path = images_dir / rel_path
            if img_path.exists():
                records.append((img_path, boxes_xyxy))

    return records


def collect_negative_records(
    negatives_dir: Path,
    limit: int | None = None,
) -> list[tuple[Path, list[list[float]]]]:
    if not negatives_dir.exists():
        raise FileNotFoundError(
            f"Negatives directory not found: {negatives_dir}. "
            "Place non-face / UI / scene images there (and exclude private or explicit content)."
        )

    paths = sorted(
        p for p in negatives_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )
    if limit is not None:
        paths = paths[:limit]

    # add "label" to negative samples (empty box list for each negative image)
    return [(p, []) for p in paths]


def encode_grid_targets(
    boxes_xyxy_norm: list[list[float]],
    grid_h: int,
    grid_w: int,
) -> torch.Tensor:
    """Encode normalized [x1, y1, x2, y2] boxes into (5, grid_h, grid_w) targets."""
    target = torch.zeros((5, grid_h, grid_w), dtype=torch.float32)
    for x1, y1, x2, y2 in boxes_xyxy_norm:
        w = max(0.0, min(1.0, x2) - max(0.0, x1))
        h = max(0.0, min(1.0, y2) - max(0.0, y1))
        if w <= 1e-4 or h <= 1e-4:
            continue

        cx = max(0.0, min(0.9999, 0.5 * (x1 + x2)))
        cy = max(0.0, min(0.9999, 0.5 * (y1 + y2)))

        gx = min(grid_w - 1, int(cx * grid_w))
        gy = min(grid_h - 1, int(cy * grid_h))

        target[0, gy, gx] = 1.0
        target[1, gy, gx] = cx * grid_w - gx
        target[2, gy, gx] = cy * grid_h - gy
        target[3, gy, gx] = w
        target[4, gy, gx] = h

    return target


class FaceGateBoxDataset(Dataset):
    def __init__(
        self,
        records: list[tuple[Path, list[list[float]]]],
        image_size: int = 224,
        grid_size: int = 7,
        augment: bool = True,
    ) -> None:
        self.records = records
        self.image_size = image_size
        self.grid_size = grid_size
        self.augment = augment
        self.color_jitter = transforms.ColorJitter(brightness=0.15, contrast=0.15)
        self.to_tensor = transforms.ToTensor()
        self.normalize = transforms.Normalize(
            mean=IMAGENET_MEAN.tolist(),
            std=IMAGENET_STD.tolist(),
        )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        img_path, boxes_xyxy = self.records[idx]
        with Image.open(img_path) as raw_img:
            img = raw_img.convert("RGB")

        canvas, scale, pad_x, pad_y = letterbox_image(img, target_size=self.image_size)

        norm_boxes: list[list[float]] = []
        for x1, y1, x2, y2 in boxes_xyxy:
            nx1 = (x1 * scale + pad_x) / self.image_size
            ny1 = (y1 * scale + pad_y) / self.image_size
            nx2 = (x2 * scale + pad_x) / self.image_size
            ny2 = (y2 * scale + pad_y) / self.image_size
            norm_boxes.append([nx1, ny1, nx2, ny2])

        if self.augment:
            canvas = self.color_jitter(canvas)
            if torch.rand(1).item() < 0.5:
                canvas = ImageOps.mirror(canvas)
                norm_boxes = [[1.0 - b[2], b[1], 1.0 - b[0], b[3]] for b in norm_boxes]

        tensor = self.normalize(self.to_tensor(canvas))
        target = encode_grid_targets(norm_boxes, grid_h=self.grid_size, grid_w=self.grid_size)
        return tensor, target