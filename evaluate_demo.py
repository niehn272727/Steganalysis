from model import predict_dataset
from evaluation.metrics import evaluate_binary

results = predict_dataset()

y_true = []
y_score = []

for item in results:
    true_label = 1 if item["actual"] == "Stego" else 0
    score = 1.0 if item["predicted"] == "Stego" else 0.0

    y_true.append(true_label)
    y_score.append(score)

metrics = evaluate_binary(y_true, y_score, threshold=0.5)

print("=== EVALUATION ===")
print(f"Accuracy  : {metrics['accuracy']:.3f}")
print(f"Precision : {metrics['precision']:.3f}")
print(f"Recall    : {metrics['recall']:.3f}")
print(f"F1        : {metrics['f1']:.3f}")
print(f"ROC-AUC   : {metrics['roc_auc']:.3f}")

print("\nConfusion Matrix:")
print(f"TN = {metrics['tn']}")
print(f"FP = {metrics['fp']}")
print(f"FN = {metrics['fn']}")
print(f"TP = {metrics['tp']}")