"""Kien truc Yedroudj-Net (PyTorch) phat hien an ma anh mien khong gian.

Tham khao: M. Yedroudj, F. Comby, M. Chaumont,
"Yedroudj-Net: An Efficient CNN for Spatial Steganalysis" (ICASSP 2018).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import torch
import torch.nn as nn

from models.srm_filters import get_srm_kernels_tensor


class TLU(nn.Module):
    """Ham cat nguong TLU: gioi han gia tri trong [-T, +T] de giam anh huong bien anh manh."""

    def __init__(self, threshold: float = 3.0) -> None:
        super().__init__()
        self.threshold = float(threshold)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.clamp(x, min=-self.threshold, max=self.threshold)


def _conv_bn_pool_block(
    in_ch: int,
    out_ch: int,
    kernel_size: int,
    activation: nn.Module,
    bn_momentum: float = 0.1,
    use_pool: bool = True,
) -> nn.Sequential:
    """Khoi Conv -> BatchNorm -> Activation (-> AvgPool neu can)."""
    layers = [
        nn.Conv2d(in_ch, out_ch, kernel_size=kernel_size, padding=kernel_size // 2, bias=False),
        nn.BatchNorm2d(out_ch, affine=True, momentum=bn_momentum),
        activation,
    ]
    if use_pool:
        layers.append(nn.AvgPool2d(kernel_size=5, stride=2, padding=2))
    return nn.Sequential(*layers)


class YedroudjNet(nn.Module):
    """Mang CNN Yedroudj-Net cho anh xam 1 kenh.

    Quy uoc dau vao: Tensor (N, 1, H, W), dtype float32, gia tri pixel goc [0, 255].
    Quy uoc dau ra : Logits (N, 2) voi lop 0 = Cover, lop 1 = Stego.
    """

    def __init__(
        self,
        num_classes: int = 2,
        normalize_srm: bool = False,
        tlu1_threshold: float = 3.0,
        tlu2_threshold: float = 2.0,
        bn_momentum: float = 0.1,
    ) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.normalize_srm = bool(normalize_srm)
        self.tlu1_threshold = float(tlu1_threshold)
        self.tlu2_threshold = float(tlu2_threshold)
        self.bn_momentum = float(bn_momentum)

        # Khoi tien xu ly: 30 bo loc thong cao SRM co dinh (khong cap nhat khi train)
        self.srm = nn.Conv2d(1, 30, kernel_size=5, padding=2, bias=False)
        with torch.no_grad():
            self.srm.weight.copy_(get_srm_kernels_tensor(normalize=self.normalize_srm))
        self.srm.weight.requires_grad = False

        # Block 1: Conv 5x5 -> ABS -> BN -> TLU(3.0), KHONG Pooling de giu tin hieu nho
        self.conv1 = nn.Conv2d(30, 30, kernel_size=5, padding=2, bias=False)
        self.bn1 = nn.BatchNorm2d(30, affine=True, momentum=self.bn_momentum)
        self.tlu1 = TLU(self.tlu1_threshold)

        # Block 2 -> Block 5: giam dan kich thuoc bang AvgPool, cuoi cung Global AvgPool
        self.block2 = _conv_bn_pool_block(30, 30, 5, TLU(self.tlu2_threshold), self.bn_momentum)
        self.block3 = _conv_bn_pool_block(30, 32, 3, nn.ReLU(inplace=True), self.bn_momentum)
        self.block4 = _conv_bn_pool_block(32, 64, 3, nn.ReLU(inplace=True), self.bn_momentum)
        self.block5 = _conv_bn_pool_block(
            64, 128, 3, nn.ReLU(inplace=True), self.bn_momentum, use_pool=False
        )
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))

        # 3 lop Fully Connected phan loai Cover / Stego
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, self.num_classes),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        """Khoi tao Xavier cho cac lop Conv/Linear hoc duoc (bo qua lop SRM co dinh)."""
        for m in self.modules():
            if m is self.srm:
                continue
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def get_architecture_config(self) -> Dict[str, Any]:
        return {
            "model_type": "YedroudjNet",
            "num_classes": self.num_classes,
            "normalize_srm": self.normalize_srm,
            "tlu1_threshold": self.tlu1_threshold,
            "tlu2_threshold": self.tlu2_threshold,
            "bn_momentum": self.bn_momentum,
        }

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.srm(x)
        x = self.tlu1(self.bn1(torch.abs(self.conv1(x))))
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.global_pool(self.block5(x))
        return self.classifier(x)


def create_yedroudj_net(config: Optional[Dict[str, Any]] = None) -> YedroudjNet:
    cfg = config or {}
    return YedroudjNet(
        num_classes=int(cfg.get("num_classes", 2)),
        normalize_srm=bool(cfg.get("normalize_srm", False)),
        tlu1_threshold=float(cfg.get("tlu1_threshold", 3.0)),
        tlu2_threshold=float(cfg.get("tlu2_threshold", 2.0)),
        bn_momentum=float(cfg.get("bn_momentum", 0.1)),
    )


def save_model_checkpoint(
    model: YedroudjNet,
    checkpoint_path: Union[str, Path],
    config: Optional[Dict[str, Any]] = None,
    config_path: Optional[Union[str, Path]] = None,
) -> Path:
    """Luu trong so model (.pth) va file cau hinh JSON (neu truyen config_path)."""
    ckpt_path = Path(checkpoint_path)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    merged_config = model.get_architecture_config()
    if config:
        merged_config.update(config)

    torch.save({"model_state_dict": model.state_dict(), "config": merged_config}, ckpt_path)

    if config_path is not None:
        cfg_path = Path(config_path)
        cfg_path.parent.mkdir(parents=True, exist_ok=True)
        with cfg_path.open("w", encoding="utf-8") as f:
            json.dump(merged_config, f, indent=2, ensure_ascii=False)
    return ckpt_path


def load_model_checkpoint(
    checkpoint_path: Union[str, Path],
    config_path: Optional[Union[str, Path]] = None,
    device: Union[str, torch.device] = "cpu",
) -> Tuple[YedroudjNet, Dict[str, Any]]:
    """Tai lai model YedroudjNet va config tu checkpoint .pth."""
    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Khong tim thay checkpoint: {ckpt_path}")

    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    config: Dict[str, Any] = dict(checkpoint.get("config", {})) if isinstance(checkpoint, dict) else {}

    if config_path is not None:
        cfg_path = Path(config_path)
        if not cfg_path.is_file():
            raise FileNotFoundError(f"Khong tim thay file config: {cfg_path}")
        with cfg_path.open("r", encoding="utf-8") as f:
            config.update(json.load(f))

    model = create_yedroudj_net(config)
    state_dict = checkpoint["model_state_dict"] if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint else checkpoint
    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    model.eval()
    return model, config
