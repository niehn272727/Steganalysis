import os


def predict_audio(path):
    """
    Model demo cho audio.
    Hiện tại dùng tên file để kiểm tra pipeline,
    chưa phải mô hình AI thực tế.
    """

    filename = os.path.basename(path).lower()

    if "stego" in filename:
        return "Stego", 0.85

    return "Cover", 0.15


def predict_audio_dataset():
    results = []

    for folder, label in [
        ("data/audio/cover", "Cover"),
        ("data/audio/stego", "Stego")
    ]:
        for filename in os.listdir(folder):

            if filename.lower().endswith(".wav"):
                path = os.path.join(folder, filename)

                prediction, score = predict_audio(path)

                results.append({
                    "file": path,
                    "actual": label,
                    "predicted": prediction,
                    "score": score
                })

    return results


if __name__ == "__main__":

    results = predict_audio_dataset()

    print("=== AUDIO MODEL DEMO ===")

    for item in results:
        print(
            f"{item['file']} -> "
            f"Actual: {item['actual']} | "
            f"Predicted: {item['predicted']} | "
            f"Score: {item['score']:.2f}"
        )
