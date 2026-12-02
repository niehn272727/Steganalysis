import os
import sys

import pandas as pd

sys.path.insert(0, os.getcwd())  # chạy từ thư mục gốc dự án
from evaluation.splits import check_no_leakage, group_split

META_FILES = ["data/metadata/image_metadata.csv", "data/metadata/audio_metadata.csv"]
OUT_SPLITS = "data/metadata/splits.csv"
OUT_STATS = "data/metadata/dataset_stats.csv"
SEED = 42

parts = []
for path in META_FILES:
    if not os.path.exists(path):
        print("Bỏ qua (chưa có):", path)
        continue
    df = pd.read_csv(path, keep_default_na=False)
    out = group_split(df, group_col="group_id", ratios=(0.70, 0.15, 0.15), seed=SEED)
    assert check_no_leakage(out), "CÓ RÒ RỈ DỮ LIỆU: một group_id nằm ở nhiều tập!"
    parts.append(out)

all_df = pd.concat(parts, ignore_index=True)
all_df[["sample_id", "group_id", "modality", "split"]].to_csv(OUT_SPLITS, index=False)

stats = (all_df.groupby(["modality", "split", "class_name", "embed_method", "payload"])
         .size().reset_index(name="count"))
stats.to_csv(OUT_STATS, index=False)

print("Số nhóm (group_id) mỗi tập:")
print(all_df.groupby(["modality", "split"])["group_id"].nunique())
print()
print("Số mẫu theo lớp:")
print(pd.crosstab([all_df["modality"], all_df["split"]],
                  [all_df["class_name"], all_df["embed_method"]]))
print("\nĐã lưu:", OUT_SPLITS, "và", OUT_STATS)