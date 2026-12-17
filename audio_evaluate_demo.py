
from audio_model import MODEL_ID, predict_audio_dataset
from evaluation.metrics import evaluate_binary
from inference.engine import get_threshold


def main():
    results = predict_audio_dataset()
    threshold = get_threshold(MODEL_ID)

    y_true = [
        1 if item["actual"] == "Stego" else 0
        for item in results
    ]

    y_score = [
        item["score"] for item in results
    ]

    for item in results:
        expected = (
            "Stego" if item["score"] >= threshold
            else "Cover"
        )

        assert item["predicted"] == expected, (
            f"Prediction mismatch: {item['file']}"
        )

    metrics = evaluate_binary(
        y_true,
        y_score,
        threshold=threshold,
    )

    print("=== AUDIO XGBOOST E4 DEMO EVALUATION ===")
    print("Model:", MODEL_ID)
    print("Threshold:", threshold)
    print("Samples:", len(results))

    print("\nClassification Metrics:")

    for key in [
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
    ]:
        print(f"{key:18s}: {metrics[key]:.6f}")

    tn = metrics["tn"]
    fp = metrics["fp"]
    fn = metrics["fn"]
    tp = metrics["tp"]

    specificity = tn / (tn + fp)
    fpr = fp / (tn + fp)
    balanced_accuracy = (
        metrics["recall"] + specificity
    ) / 2

    print(f"{'specificity':18s}: {specificity:.6f}")
    print(f"{'fpr':18s}: {fpr:.6f}")
    print(
        f"{'balanced_accuracy':18s}: "
        f"{balanced_accuracy:.6f}"
    )

    print("\nConfusion Matrix:")
    print(f"TN = {tn}")
    print(f"FP = {fp}")
    print(f"FN = {fn}")
    print(f"TP = {tp}")

    print("\nPrediction consistency: PASS")
    print("DEMO EVALUATION COMPLETED")
    print(
        "NOTE: These 10 samples are for demonstration "
        "only, not the official full test evaluation."
    )


if __name__ == "__main__":
    main()
