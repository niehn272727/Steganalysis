import os


def predict_image(path):
    """
    Model demo:
    - Nếu tên file có 'stego' -> Stego, score = 1.0
    - Ngược lại -> Cover, score = 0.0
    """
    filename = os.path.basename(path).lower()

    if "stego" in filename:
        return "Stego", 1.0

    return "Cover", 0.0


def predict_dataset():
    results = []

    for folder, label in [("data/cover", "Cover"), ("data/stego", "Stego")]:
        for filename in os.listdir(folder):
            if filename.lower().endswith((".png", ".jpg", ".jpeg")):
                path = os.path.join(folder, filename)

                prediction, score = predict_image(path)

                results.append({
                    "file": path,
                    "actual": label,
                    "predicted": prediction,
                    "score": score
                })

    return results


if __name__ == "__main__":
    results = predict_dataset()

    print("=== MODEL DEMO ===")

    for item in results:
        print(
            f"{item['file']} -> "
            f"Actual: {item['actual']} | "
            f"Predicted: {item['predicted']} | "
            f"Score: {item['score']:.1f}"
        )