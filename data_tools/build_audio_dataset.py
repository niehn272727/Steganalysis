"""Tạo bộ dữ liệu âm thanh: cover (đoạn 3 giây) + stego LSB replacement.

Chạy: python data_tools/build_audio_dataset.py
"""
import argparse
import csv
import os
import zlib

import numpy as np
import soundfile as sf

SR = 16000
SEG_SECONDS = 3
SEG_LEN = SR * SEG_SECONDS          # 48000 mẫu
PAYLOADS = [0.1, 0.2, 0.4]          # bit/mẫu
SEED = 42

COLUMNS = ["sample_id", "group_id", "cover_id", "modality", "label", "class_name",
           "embed_method", "payload", "payload_unit", "source", "file_path",
           "format", "height", "width", "sample_rate", "duration_s"]


def lsb_replace(seg, payload, rng):
    """Thay bit LSB của round(payload * N) mẫu (vị trí ngẫu nhiên) bằng bit ngẫu nhiên."""
    k = int(round(payload * len(seg)))
    pos = rng.choice(len(seg), size=k, replace=False)
    bits = rng.integers(0, 2, size=k).astype(np.int16)
    out = seg.copy()
    out[pos] = (out[pos] & np.int16(-2)) | bits
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/raw/librispeech/LibriSpeech/dev-clean")
    ap.add_argument("--out", default="data/processed/audio")
    ap.add_argument("--meta", default="data/metadata/audio_metadata.csv")
    ap.add_argument("--max-utts", type=int, default=0, help="chỉ để chạy thử: giới hạn số utterance")
    args = ap.parse_args()

    flacs = sorted(os.path.join(d, f) for d, _, fs in os.walk(args.root)
                   for f in fs if f.endswith(".flac"))
    if args.max_utts:
        flacs = flacs[: args.max_utts]
    print("Số file FLAC:", len(flacs))

    os.makedirs(os.path.dirname(args.meta), exist_ok=True)
    changed = {p: [] for p in PAYLOADS}
    n_seg = 0
    with open(args.meta, "w", newline="", encoding="utf-8") as fmeta:
        writer = csv.DictWriter(fmeta, fieldnames=COLUMNS)
        writer.writeheader()
        for u_idx, path in enumerate(flacs, 1):
            utt = os.path.basename(path)[:-5]            # vd 84-121123-0000
            speaker = utt.split("-")[0]
            x, sr = sf.read(path, dtype="int16")
            assert sr == SR and x.ndim == 1, f"{path}: cần 16 kHz mono"
            for i in range(len(x) // SEG_LEN):           # bỏ phần dư < 3 giây
                seg = x[i * SEG_LEN:(i + 1) * SEG_LEN]
                cover_id = f"aud_{utt}_s{i}"
                variants = [("cover", 0, "cover", "none", 0, seg)]
                for p in PAYLOADS:
                    rng = np.random.default_rng([SEED, zlib.crc32(f"{cover_id}_{p}".encode())])
                    stego = lsb_replace(seg, p, rng)
                    changed[p].append(float((stego != seg).mean()))
                    variants.append((f"lsb_{p}", 1, "stego", "LSB-replacement", p, stego))
                for folder, label, cls, method, p, data in variants:
                    rel = os.path.join(args.out, folder, speaker, f"{cover_id}.wav")
                    os.makedirs(os.path.dirname(rel), exist_ok=True)
                    sf.write(rel, data, SR, subtype="PCM_16")
                    writer.writerow({
                        "sample_id": f"{cover_id}_{folder}", "group_id": f"spk_{speaker}",
                        "cover_id": cover_id, "modality": "audio", "label": label,
                        "class_name": cls, "embed_method": method, "payload": p,
                        "payload_unit": "bps", "source": "LibriSpeech-dev-clean",
                        "file_path": rel.replace("\\", "/"), "format": "wav",
                        "height": "", "width": "", "sample_rate": SR,
                        "duration_s": SEG_SECONDS,
                    })
                n_seg += 1
            if u_idx % 200 == 0:
                print(f"  đã xử lý {u_idx}/{len(flacs)} file FLAC...")

    print("\nTổng số đoạn cover:", n_seg, "| tổng số file:", n_seg * 4)
    for p in PAYLOADS:
        print(f"Payload {p} bps: tỷ lệ mẫu bị đổi TB = {np.mean(changed[p]):.4f} (kỳ vọng ~{p/2:.3f})")
    print("Đã lưu metadata:", args.meta)


if __name__ == "__main__":
    main()