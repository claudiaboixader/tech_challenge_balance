from __future__ import annotations

import argparse
from pathlib import Path
import time

from src.data import IMAGE_EXTS, parse_wider_face_annotations
from src.evaluate import (
    BaseFaceDetector,
    CustomGridDetector,
    YuNetDetector,
    evaluate_gate_binary,
    save_prediction_visual,
    save_all_eval_visuals
)
from src.train import run_train


def _collect_image_paths(directory: Path, limit: int | None = None) -> list[Path]:
    if not directory.exists():
        return []
    paths = sorted(
        p for p in directory.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )
    return paths[:limit] if limit is not None else paths


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="balance-face-gate",
        description="CLI for training, evaluating, and running the Balance OS Face Gate.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # 1. train --model {baseline,custom}
    train_parser = subparsers.add_parser("train", help="Train/prepare a model")
    train_parser.add_argument(
        "--model",
        choices=["baseline", "custom"],
        required=True,
        help="Model type to train or prepare",
    )
    train_parser.add_argument(
        "--epochs", type=int, default=10, help="Training epochs (custom model only)"
    )
    train_parser.add_argument(
        "--output",
        type=Path,
        default=Path("models/custom.onnx"),
        help="Output path for exported custom ONNX model",
    )
    train_parser.add_argument(
        "--pos-weight", 
        type=float, 
        default=2.5, 
        help="Positive class weight for BCE loss"
    )
    train_parser.set_defaults(func=handle_train)

    # 2. eval --model {baseline,custom}
    eval_parser = subparsers.add_parser("eval", help="Evaluate a model on positive & negative splits")
    eval_parser.add_argument(
        "--model",
        choices=["baseline", "custom"],
        required=True,
        help="Model type to evaluate",
    )
    eval_parser.add_argument(
        "--pos-dir",
        type=Path,
        default=None,
        help="Optional folder of custom positive (face) images without WIDER FACE labels",
    )
    eval_parser.add_argument(
        "--negatives-dir",
        type=Path,
        default=None,
        help="Negative images directory (defaults to <data-root>/<split>/negatives)",
    )
    eval_parser.add_argument(
        "--threshold",
        type=float,
        default=0.22,
        help="Operating point threshold for binary gate decision",
    )
    eval_parser.add_argument(
        "--max-samples",
        type=int,
        default=200,
        help="Max positive and negative images to evaluate (use 0 for all)",
    )
    eval_parser.add_argument(
        "--vis-dir",
        type=Path,
        default=Path("output/evaluations"),
        help="Output directory for qualitative bounding-box images on positive samples",
    )
    eval_parser.add_argument(
        "--vis-count",
        type=int,
        default=20,
        help="Number of positive images to save with predicted boxes (0 to skip)",
    )
    eval_parser.add_argument(
        "--model-name",
        type=str,
        default="custom",
    )
    eval_parser.set_defaults(func=handle_eval)

    # 3. predict --model {baseline,custom} --image <path>
    predict_parser = subparsers.add_parser("predict", help="Run face gate on a single image")
    predict_parser.add_argument(
        "--model",
        choices=["baseline", "custom"],
        required=True,
        help="Model type to run inference with",
    )
    predict_parser.add_argument(
        "--image",
        type=Path,
        required=True,
        help="Path to input image",
    )
    predict_parser.add_argument(
        "--threshold",
        type=float,
        default=0.22,
        help="Operating point threshold for binary gate decision",
    )
    predict_parser.add_argument(
            "--model-name",
            type=str,
            default="custom",
        )
    predict_parser.set_defaults(func=handle_predict)

    return parser


def _build_detector(args: argparse.Namespace) -> BaseFaceDetector:
    custom_onnx = (
        Path(f"models/{args.model_name}.onnx")
    )
    if args.model == "baseline":
        return YuNetDetector(
            Path("models/face_detection_yunet_2023mar.onnx"),
            score_threshold=args.threshold,
        )
    return CustomGridDetector(
        custom_onnx,
        conf_threshold=args.threshold,
    )


def handle_train(args: argparse.Namespace) -> None:
    if args.model == "baseline":
        print("[baseline] Off-the-shelf baseline uses pre-trained weights—no training needed.")
        print("[baseline] Verifying baseline model weights are ready...")
    run_train(args)

def handle_eval(args: argparse.Namespace) -> None:
    det = _build_detector(args)
    limit = None if args.max_samples <= 0 else args.max_samples

    pos_records: list[tuple[Path, list[list[float]]]] = []
    if args.pos_dir is not None:
        custom_pos_paths = _collect_image_paths(args.pos_dir, limit=limit)
        pos_records = [(p, []) for p in custom_pos_paths]
    else:
        try:
            pos_records = parse_wider_face_annotations(
                data_root=Path("data"),
                split="val",
                min_face_px=24,
            )
            if limit is not None:
                pos_records = pos_records[:limit]
        except Exception as exc:
            print(
                f"[eval] No ground-truth positive annotations for WIDER FACE val ({exc}); "
                "running negative-only gate check."
            )
            pos_records = []

    pos_paths = [path for path, _ in pos_records]
    negatives_dir = args.negatives_dir or Path("data/negatives/val")
    neg_paths = _collect_image_paths(negatives_dir, limit=limit)

    metrics = evaluate_gate_binary(det, pos_paths=pos_paths, neg_paths=neg_paths)
    print(f"\n[{det.name}] threshold={args.threshold}")
    for key, val in metrics.items():
        print(f"  {key}: {val:.4f}" if isinstance(val, float) else f"  {key}: {val}")

    if args.vis_count > 0:
        vis_out = args.vis_dir / args.model
        saved_pos = save_all_eval_visuals(
            detector=det,
            image_paths=pos_paths,
            out_dir=vis_out,
            prefix="pos_",
            max_images=args.vis_count,
        )
        saved_neg = save_all_eval_visuals(
            detector=det,
            image_paths=neg_paths,
            out_dir=vis_out,
            prefix="neg_",
            max_images=args.vis_count,
        )
        print(
            f"Saved {len(saved_pos)} pos + {len(saved_neg)} neg visual images to: {vis_out}"
        )

def handle_predict(args: argparse.Namespace) -> None:
    if not args.image.exists():
        raise FileNotFoundError(f"Image not found: {args.image}")

    det = _build_detector(args)
    latencies = 0
    for i in range(5):
        # Steady-state single-image pure detection latency (excludes I/O & preprocessing)
        preds, latency = det.predict_norm_with_time(args.image)
        latencies+=latency
    latency_ms = latencies / 5

    out_dir = Path("output/predictions")
    out_path = out_dir / f"{args.model}_{args.image.name}"
    save_prediction_visual(img_path=args.image, preds=preds, out_path=out_path)

    score = max((p[4] for p in preds), default=0.0)
    passed = len(preds) > 0
    decision = "PASS -> run heavy classifier" if passed else "SKIP -> save battery"
    print(f"Model:     {det.name}")
    print(f"Image:     {args.image}")
    print(f"Output:    {out_path}")
    print(f"Boxes:     {len(preds)}")
    print(f"Score:     {score:.4f} (threshold={args.threshold})")
    print(f"Decision:  {decision}")
    print(f"Latency:   {latency_ms:.2f} ms (single-thread CPU)")

def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()