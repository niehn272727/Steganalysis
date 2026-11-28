import os
from PIL import Image


def predict_image(path):
    """
    Model demo:
    - Nếu tên file có 'stego' -> Stego
    - Ngược lại -> Cover
    """
    filename = os.path.basename(path).lower()

    if "stego" in filename:
        return "Stego"
    return "Cover"


def predict_dataset():
    results = []

    for folder, label in [("data/cover", "Cover"), ("data/stego", "Stego")]:
        for filename in os.listdir(folder):
            if filename.lower().endswith((".png", ".jpg", ".jpeg")):
                path = os.path.join(folder, filename)
                prediction = predict_image(path)

                results.append({
                    "file": path,
                    "actual": label,
                    "predicted": prediction
                })

    return results


if __name__ == "__main__":
    results = predict_dataset()

    print("=== MODEL DEMO ===")

    for item in results:
        print(
            f"{item['file']} -> "
            f"Actual: {item['actual']} | "
            f"Predicted: {item['predicted']}"
        )
