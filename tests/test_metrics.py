import numpy as np
import pandas as pd
import pytest

from evaluation.metrics import (
    choose_threshold_on_validation,
    evaluate_binary,
    results_table,
)
from evaluation.splits import check_no_leakage, group_split


def test_perfect_classifier():
    y = [0, 0, 1, 1]
    s = [0.1, 0.2, 0.8, 0.9]
    r = evaluate_binary(y, s)
    assert r["accuracy"] == 1.0 and r["roc_auc"] == 1.0
    assert (r["tn"], r["fp"], r["fn"], r["tp"]) == (2, 0, 0, 2)


def test_recall_example_from_brief():
    # 100 file Stego, phat hien 80 -> Recall = 80%
    y = [1] * 100
    s = [0.9] * 80 + [0.1] * 20
    r = evaluate_binary(y, s)
    assert r["recall"] == pytest.approx(0.8)
    assert r["fn"] == 20


def test_random_scores_auc_near_half():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 5000)
    s = rng.random(5000)
    assert abs(evaluate_binary(y, s)["roc_auc"] - 0.5) < 0.05


def test_invalid_labels_rejected():
    with pytest.raises(ValueError):
        evaluate_binary([0, 2], [0.1, 0.9])


def test_threshold_from_validation():
    y = [0, 0, 0, 1, 1, 1]
    s = [0.1, 0.2, 0.4, 0.6, 0.7, 0.9]
    t = choose_threshold_on_validation(y, s)
    assert 0.4 <= t <= 0.6


def test_results_table_shape():
    t = results_table({
        "A": evaluate_binary([0, 1], [0.2, 0.8]),
        "B": evaluate_binary([0, 1], [0.6, 0.4]),
    })
    assert list(t.index) == ["A", "B"] and "roc_auc" in t.columns


def test_group_split_no_leakage():
    # moi group co 1 Cover + 1 Stego (cung nguon)
    df = pd.DataFrame({
        "file": [f"{i}_{k}.png" for i in range(200) for k in ("cover", "stego")],
        "group_id": [i for i in range(200) for _ in range(2)],
        "label": [0, 1] * 200,
    })
    out = group_split(df)
    assert check_no_leakage(out)
    frac = out["split"].value_counts(normalize=True)
    assert frac["train"] == pytest.approx(0.70, abs=0.02)
    assert frac["val"] == pytest.approx(0.15, abs=0.02)
    assert frac["test"] == pytest.approx(0.15, abs=0.02)
