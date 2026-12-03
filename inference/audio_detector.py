
from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict
from pathlib import Path

import pandas as pd
import xgboost as xgb

from evaluation.interface import Prediction, StegoDetector
from features.audio_features import extract_features


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class AudioDetector(StegoDetector):

    name = "Audio XGBoost"
    modality = "audio"

    def __init__(self, model_path=None, config_path=None):

        self.model_path = Path(
            model_path or PROJECT_ROOT / "models/audio_xgboost.json"
        )

        self.config_path = Path(
            config_path or PROJECT_ROOT / "models/audio_config.json"
        )

        if not self.model_path.is_file():
            raise FileNotFoundError(self.model_path)

        if not self.config_path.is_file():
            raise FileNotFoundError(self.config_path)

        with open(self.config_path, encoding="utf-8") as f:
            self.config = json.load(f)

        self.name = self.config["model_name"]
        self.feature_names = self.config["feature_names"]
        self.extended = self.config["extended"]
        self.threshold = float(self.config["threshold"])

        if not 0 <= self.threshold <= 1:
            raise ValueError("Invalid classification threshold")

        self.model = xgb.XGBClassifier()
        self.model.load_model(str(self.model_path))

        expected = self.model.get_booster().feature_names

        if expected is not None and expected != self.feature_names:
            raise ValueError("Model and config features do not match")

        if self.model.n_features_in_ != len(self.feature_names):
            raise ValueError("Invalid number of model features")

    def predict_proba(self, file_path: str) -> float:

        features = extract_features(
            file_path,
            extended=self.extended
        )

        X = pd.DataFrame(
            [[features[name] for name in self.feature_names]],
            columns=self.feature_names
        )

        score = float(self.model.predict_proba(X)[0, 1])

        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("Invalid model score")

        return score

    def predict(
        self,
        file_path: str,
        threshold: float | None = None
    ) -> Prediction:

        threshold = (
            self.threshold if threshold is None
            else float(threshold)
        )

        if not 0 <= threshold <= 1:
            raise ValueError("Invalid classification threshold")

        return super().predict(
            file_path,
            threshold=threshold
        )


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Audio Steganalysis Inference"
    )

    parser.add_argument("--file", required=True)
    parser.add_argument("--model", default=None)
    parser.add_argument("--config", default=None)

    args = parser.parse_args()

    detector = AudioDetector(
        model_path=args.model,
        config_path=args.config
    )

    prediction = detector.predict(args.file)

    print(json.dumps(
        asdict(prediction),
        indent=2
    ))
