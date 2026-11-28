git add demo.py"""Chay thu cac module: evaluation, splits, validate (du lieu gia)."""
import numpy as np, pandas as pd, tempfile, os
from evaluation.metrics import evaluate_binary, choose_threshold_on_validation, results_table
from evaluation.splits import group_split, check_no_leakage
from inference.validate import validate_file

print("1) Module danh gia (100 Stego, phat hien 80)")
r = evaluate_binary([1]*100, [0.9]*80 + [0.1]*20)
print("   Recall =", r["recall"], "| bo sot (FN) =", r["fn"])

print("2) So sanh 2 mo hinh gia tren cung tap test")
rng = np.random.default_rng(0)
y = rng.integers(0, 2, 1000)
good = np.clip(y*0.6 + rng.normal(0.2, 0.2, 1000), 0, 1)
bad = rng.random(1000)
print(results_table({"mo_hinh_tot": evaluate_binary(y, good),
                     "mo_hinh_ngau_nhien": evaluate_binary(y, bad)})[["accuracy","recall","roc_auc"]].round(3))

print("3) Chia du lieu 70/15/15 theo group_id")
df = pd.DataFrame({"group_id": [i for i in range(200) for _ in range(2)], "label": [0,1]*200})
out = group_split(df)
print("   ti le:", out["split"].value_counts(normalize=True).round(2).to_dict())
print("   khong ro ri du lieu:", check_no_leakage(out))

print("4) Kiem tra file dau vao")
d = tempfile.mkdtemp()
for name in ["a.png", "b.wav"]:
    p = os.path.join(d, name); open(p, "wb").write(b"x")
    print("  ", name, "->", validate_file(p))
try:
    validate_file("khong_ton_tai.png")
except FileNotFoundError:
    print("   file khong ton tai -> bao loi dung")
