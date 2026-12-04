"""Module Inference cho Image CNN (Yedroudj-Net), tuan thu chuan StegoDetector cua TV5.

Cach goi trong he thong StegaDetect:
    from models.predict_image_cnn import ImageCNNDetector
    detector = ImageCNNDetector(model_dir="...") # hoac truyen checkpoint_path=...
    pred = detector.predict("duong/dan/anh.pgm")
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Optional, Tuple, Union

import torch

from evaluation.interface import StegoDetector
from inference.validate import validate_file
from models.image_cnn_dataset import load_grayscale_image_tensor
from models.yedroudj_net import load_model_checkpoint

ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_DIR = ROOT_DIR / "models" / "image_cnn"


class ImageCNNDetector(StegoDetector):
    """Bo du doan Cover/Stego dung Yedroudj-Net theo dung giao dien chung StegoDetector."""

    name: str = "Yedroudj-Net"
    modality: str = "image"

    def __init__(
        self,
        model_dir: Optional[Union[str, Path]] = None,
        checkpoint_path: Optional[Union[str, Path]] = None,
        config_path: Optional[Union[str, Path]] = None,
        device: Optional[str] = None,
        enforce_expected_size: bool = True,
    ) -> None:
        base_dir = Path(model_dir) if model_dir is not None else DEFAULT_MODEL_DIR
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path is not None else base_dir / "best_model.pth"
        if config_path is not None:
            self.config_path: Optional[Path] = Path(config_path)
        else:
            candidate = self.checkpoint_path.parent / "yedroudj_config.json"
            self.config_path = candidate if candidate.is_file() else None

        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model, self.config = load_model_checkpoint(
            checkpoint_path=self.checkpoint_path,
            config_path=self.config_path,
            device=self.device,
        )
        self.model.eval()

        self.name = str(self.config.get("model_name", "Yedroudj-Net"))
        self.threshold = float(self.config.get("classification_threshold", 0.5))
        if not 0.0 <= self.threshold <= 1.0:
            raise ValueError(f"Nguong phan loai khong hop le: {self.threshold}")

        raw_size = self.config.get("expected_size", [256, 256])
        self.expected_size: Optional[Tuple[int, int]] = (
            (int(raw_size[0]), int(raw_size[1])) if enforce_expected_size and raw_size else None
        )

    @torch.inference_mode()
    def predict_proba(self, file_path: str) -> float:
        """Nhan duong dan file anh, tra ve xac suat anh la Stego trong [0, 1]."""
        validate_file(str(file_path))
        tensor = load_grayscale_image_tensor(file_path, expected_size=self.expected_size)
        logits = self.model(tensor.unsqueeze(0).to(self.device))
        score = float(torch.softmax(logits, dim=1)[0, 1].item())
        if not math.isfinite(score) or not 0.0 <= score <= 1.0:
            raise RuntimeError(f"Xac suat du doan khong hop le: {score}")
        return score

    def predict(self, file_path: str, threshold: Optional[float] = None):
        """Su dung nguong toi uu da chon tren Validation neu khong truyen threshold rieng."""
        thr = self.threshold if threshold is None else float(threshold)
        return super().predict(file_path, threshold=thr)


def main() -> None:
    p = argparse.ArgumentParser(description="Du doan 1 file anh bang Yedroudj-Net.")
    p.add_argument("image_path", help="Duong dan anh (.pgm/.png/.bmp/.tif).")
    p.add_argument("--model-dir", default=None, help="Thu muc chua best_model.pth va yedroudj_config.json.")
    p.add_argument("--checkpoint", default=None, help="Duong dan truc tiep toi best_model.pth.")
    p.add_argument("--config", default=None, help="Duong dan truc tiep toi yedroudj_config.json.")
    p.add_argument("--threshold", type=float, default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--allow-any-size", action="store_true")
    args = p.parse_args()

    detector = ImageCNNDetector(
        model_dir=args.model_dir,
        checkpoint_path=args.checkpoint,
        config_path=args.config,
        device=args.device,
        enforce_expected_size=not args.allow_any_size,
    )
    pred = detector.predict(args.image_path, threshold=args.threshold)
    print(json.dumps({
        "file_path": args.image_path,
        "label": pred.label,
        "class_name": "stego" if pred.label == 1 else "cover",
        "score": round(pred.score, 6),
        "threshold_used": detector.threshold if args.threshold is None else args.threshold,
        "model_name": pred.model_name,
        "elapsed_sec": round(pred.elapsed_sec or 0.0, 6),
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
