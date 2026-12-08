"""Tạo bộ dữ liệu âm thanh mẫu nhỏ (chọn theo người nói, khớp với splits.csv)."""
import os
import random
import shutil

import pandas as pd

META = "data/metadata/audio_metadata.csv"
SPLITS = "data/metadata/splits.csv"
OUT_DIR = "data/processed/sample_audio"
SPK_PER_SPLIT = {"train": 4, "val": 1, "test": 1}   # số người nói mỗi tập
SEG_PER_SPK = 20                                    # số đoạn cover mỗi người
SEED = 42

meta = pd.read_csv(META, keep_default_na=False)
splits = pd.read_csv(SPLITS)
audio_splits = splits[splits["modality"] == "audio"]
spk_split = audio_splits.drop_duplicates("group_id").set_index("group_id")["split"]

random.seed(SEED)
chosen = []
for split, k in SPK_PER_SPLIT.items():
    spks = sorted(spk_split[spk_split == split].index)
    for spk in random.sample(spks, min(k, len(spks))):
        ids = sorted(meta.loc[meta["group_id"] == spk, "cover_id"].unique())[:SEG_PER_SPK]
        chosen += ids

sample = meta[meta["cover_id"].isin(chosen)].copy()
for i, row in sample.iterrows():
    rel = os.path.relpath(row["file_path"], "data/processed")   # audio/cover/<spk>/xxx.wav
    dst = os.path.join(OUT_DIR, rel)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copy2(row["file_path"], dst)
    sample.at[i, "file_path"] = rel.replace("\\", "/")

sample.to_csv(os.path.join(OUT_DIR, "sample_audio_metadata.csv"), index=False)
audio_splits[audio_splits["sample_id"].isin(sample["sample_id"])].to_csv(
    os.path.join(OUT_DIR, "sample_audio_splits.csv"), index=False)
shutil.make_archive("data/processed/sample_audio", "zip", OUT_DIR)

print("Số người nói:", sample["group_id"].nunique(), "| số đoạn cover:", len(chosen),
      "| số file:", len(sample))
print(sample.drop_duplicates("group_id")["group_id"].map(spk_split)
      .value_counts().rename("số người nói mỗi tập").to_string())
print("Đã tạo: data/processed/sample_audio.zip")