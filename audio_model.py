
import csv
from pathlib import Path

from inference.engine import predict_file

ROOT = Path(__file__).resolve().parent
MODEL_ID = "audio_optimized"
MANIFEST = ROOT / "data/audio/demo_manifest.csv"


def predict_audio(path):
    result = predict_file(str(path), MODEL_ID)

    label = "Stego" if result.label == 1 else "Cover"

    return label, float(result.score)


def predict_audio_dataset():
    results = []

    with MANIFEST.open(
        encoding="utf-8", newline=""
    ) as file:
        rows = list(csv.DictReader(file))

    for row in rows:
        path = ROOT / row["demo_file"]

        if not path.is_file():
            raise FileNotFoundError(path)

        actual = (
            "Stego" if int(row["label"]) == 1
            else "Cover"
        )

        prediction, score = predict_audio(path)

        results.append({
            "file": row["demo_file"],
            "sample_id": row["sample_id"],
            "actual": actual,
            "predicted": prediction,
            "score": score,
            "payload": float(row["payload"]),
        })

    return results


if __name__ == "__main__":
    results = predict_audio_dataset()

    print("=== AUDIO XGBOOST E4 DEMO ===")
    print("Model:", MODEL_ID)

    for item in results:
        print(
            f"{item['file']} -> "
            f"Actual: {item['actual']} | "
            f"Predicted: {item['predicted']} | "
            f"Score: {item['score']:.6f}"
        )

    print(f"\nProcessed: {len(results)} WAV files")
    print("AUDIO DEMO COMPLETED")
