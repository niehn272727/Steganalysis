"""Kiểm tra metadata khớp file thực tế và ghép cặp cover <-> stego đúng (ảnh + âm thanh)."""
import os
import sys
import wave

import numpy as np
import pandas as pd
from PIL import Image

META = {"image": "data/metadata/image_metadata.csv",
        "audio": "data/metadata/audio_metadata.csv"}
DISK = {"image": ("data/raw/zenodo", ".pgm"), "audio": ("data/processed/audio", ".wav")}
errors = []


def err(msg):
    if len(errors) < 20:
        print("  LỖI:", msg)
    errors.append(msg)


def load_image(path, row):
    try:
        with Image.open(path) as im:
            if im.mode != "L" or im.size != (int(row["width"]), int(row["height"])):
                err(f"{path}: mode/kích thước không khớp metadata ({im.mode}, {im.size})")
            return np.array(im).astype(np.int16)
    except Exception as e:
        err(f"{path}: file hỏng hoặc không đọc được ({type(e).__name__})")
        return None


def load_audio(path, row):
    try:
        with wave.open(path) as w:
            n, sr = w.getnframes(), w.getframerate()
            if not (w.getnchannels() == 1 and w.getsampwidth() == 2
                    and sr == int(row["sample_rate"]) and n == int(float(row["duration_s"]) * sr)):
                err(f"{path}: định dạng WAV không khớp metadata")
            return np.frombuffer(w.readframes(n), dtype="<i2").astype(np.int16)
    except Exception as e:
        err(f"{path}: file hỏng hoặc không đọc được ({type(e).__name__})")
        return None


def check_pair(cover, stego, row):
    sid = row["sample_id"]
    if cover.shape != stego.shape:
        return err(f"{sid}: khác kích thước so với cover")
    if row["modality"] == "image":
        if np.abs(stego - cover).max() != 1:
            err(f"{sid}: ảnh stego không đổi ±1 so với cover")
    else:
        if not np.array_equal(stego >> 1, cover >> 1):
            err(f"{sid}: khác cover ở bit ngoài LSB")
        rate = float((stego != cover).mean())
        if abs(rate - float(row["payload"]) / 2) > 0.01:
            err(f"{sid}: tỷ lệ mẫu đổi {rate:.4f}, kỳ vọng ~{float(row['payload']) / 2:.4f}")


for modality, path in META.items():
    if not os.path.exists(path):
        print(f"Bỏ qua (chưa có): {path}")
        continue
    df = pd.read_csv(path, keep_default_na=False)
    print(f"[{modality}] {len(df)} dòng metadata, {df['cover_id'].nunique()} cover_id")
    if not df["sample_id"].is_unique:
        err(f"[{modality}] sample_id bị trùng")

    # 1) mọi file_path đều tồn tại, và không có file thừa trên đĩa
    exists = df["file_path"].map(os.path.exists)
    for p in df.loc[~exists, "file_path"].head(5):
        err(f"[{modality}] thiếu file: {p}")
    if (~exists).sum() > 5:
        err(f"[{modality}] tổng cộng thiếu {(~exists).sum()} file")
    root, ext = DISK[modality]
    on_disk = {os.path.normpath(os.path.join(d, f)) for d, _, fs in os.walk(root)
               for f in fs if f.endswith(ext)}
    in_meta = {os.path.normpath(p) for p in df["file_path"]}
    if on_disk - in_meta:
        err(f"[{modality}] có {len(on_disk - in_meta)} file trên đĩa không có trong metadata")
    print(f"  file trên đĩa: {len(on_disk)} | file trong metadata: {len(in_meta)}")

    # 2) nhãn khớp thư mục: label 0 <=> file nằm trong thư mục cover
    bad_label = (df["label"].astype(int) == 0) != df["file_path"].str.contains("/cover/")
    if bad_label.any():
        err(f"[{modality}] {int(bad_label.sum())} dòng có nhãn không khớp thư mục cover/stego")

    # 3) nội dung file khớp metadata + ghép cặp đúng
    loader = load_image if modality == "image" else load_audio
    df = df[exists]
    for k, (cid, g) in enumerate(df.groupby("cover_id"), 1):
        covers = g[g["label"].astype(int) == 0]
        stegos = g[g["label"].astype(int) == 1]
        if len(covers) != 1 or len(stegos) < 1:
            err(f"{cid}: cần đúng 1 cover và >=1 stego (có {len(covers)} cover, {len(stegos)} stego)")
            continue
        cover = loader(covers.iloc[0]["file_path"], covers.iloc[0])
        for _, row in stegos.iterrows():
            stego = loader(row["file_path"], row)
            if cover is not None and stego is not None:
                check_pair(cover, stego, row)
        if k % 2000 == 0:
            print(f"  đã kiểm tra {k} cover_id...")

print()
print("KẾT QUẢ: ĐẠT, không có lỗi." if not errors else f"KẾT QUẢ: {len(errors)} lỗi.")
sys.exit(1 if errors else 0)