"""Giao dien chung ma moi mo hinh (RF, XGBoost, CNN, anh/am thanh) phai tuan thu.

Muc dich: cho phep module danh gia, benchmark va ung dung StegaDetect
goi moi mo hinh theo cung mot cach.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional


@dataclass
class Prediction:
    label: int            # 0 = Cover, 1 = Stego
    score: float          # xac suat Stego trong [0, 1]
    model_name: str
    elapsed_sec: Optional[float] = None


class StegoDetector(ABC):
    """Quy uoc dau vao / dau ra cho moi mo hinh."""

    name: str = "base"
    modality: str = "image"   # "image" hoac "audio"

    @abstractmethod
    def predict_proba(self, file_path: str) -> float:
        """Nhan duong dan file, tra ve xac suat Stego."""

    def predict(self, file_path: str, threshold: float = 0.5) -> Prediction:
        import time

        t0 = time.perf_counter()
        score = float(self.predict_proba(file_path))
        return Prediction(
            label=int(score >= threshold),
            score=score,
            model_name=self.name,
            elapsed_sec=time.perf_counter() - t0,
        )
