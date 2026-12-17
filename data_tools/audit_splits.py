"""Rà soát chia Train/Val/Test: leakage, tỷ lệ, ghép cặp, dấu vân tay Val/Test."""
import hashlib
import os

import pandas as pd

META = ["data/metadata/image_metadata.csv", "data/metadata/audio_metadata.csv"]
SPLITS = "data/metadata/splits.csv"
SPEAKERS = "data/raw/librispeech/LibriSpeech/SPEAKERS.TXT"
OUT = "results/tables/split_audit.csv"
TARGET = {"train": 0.70, "val": 0.15, "test": 0.15}
rows = []


def add(check, ok, detail):
    status = "INFO" if ok is None else ("PASS" if ok else "FAIL")
    rows.append({"check": check, "status": status, "detail": detail})
    print(f"{status:4} | {check} | {detail}")


splits = pd.read_csv(SPLITS)
meta = pd.concat([pd.read_csv(p, keep_default_na=False) for p in META], ignore_index=True)
add("splits.csv khớp metadata 1-1",
    splits["sample_id"].is_unique and set(splits["sample_id"]) == set(meta["sample_id"]),
    f"{len(splits)} dòng splits, {len(meta)} dòng metadata")
df = meta.merge(splits[["sample_id", "split"]], on="sample_id")

for m, g in df.groupby("modality"):
    by_group = g.groupby("group_id")["split"].nunique()
    add(f"[{m}] mỗi group_id chỉ thuộc 1 tập", (by_group == 1).all(),
        f"{len(by_group)} nhóm, {(by_group > 1).sum()} nhóm bị tách")
    by_cover = g.groupby("cover_id")["split"].nunique()
    add(f"[{m}] cover và các stego cùng cover_id nằm cùng tập", (by_cover == 1).all(),
        f"{len(by_cover)} cover_id, {(by_cover > 1).sum()} bị tách")
    sets = {s: set(x["group_id"]) for s, x in g.groupby("split")}
    overlap = len(sets["train"] & sets["val"]) + len(sets["train"] & sets["test"]) + len(sets["val"] & sets["test"])
    add(f"[{m}] không có nhóm chung giữa các tập", overlap == 0, f"số nhóm trùng: {overlap}")
    expected = 3 if m == "image" else 4
    per = g.groupby("cover_id").size()
    add(f"[{m}] mỗi cover_id đủ {expected} phiên bản", (per == expected).all(),
        f"{(per != expected).sum()} cover_id thiếu/thừa")
    ng, ns = g.groupby("split")["group_id"].nunique(), g.groupby("split").size()
    add(f"[{m}] tỷ lệ gần 70/15/15 (sai lệch < 2%)",
        all(abs(ns[s] / ns.sum() - TARGET[s]) < 0.02 for s in TARGET),
        "; ".join(f"{s}: {ng[s]} nhóm, {ns[s]} mẫu ({ns[s] / ns.sum():.1%})" for s in TARGET))
    for s in ("val", "test"):
        h = hashlib.sha256("\n".join(sorted(g.loc[g["split"] == s, "sample_id"])).encode()).hexdigest()[:16]
        add(f"[{m}] dấu vân tay tập {s} (mọi người phải ra cùng mã này)", None, h)

if os.path.exists(SPEAKERS):
    sex = {}
    for line in open(SPEAKERS, encoding="utf-8"):
        p = [x.strip() for x in line.split("|")]
        if not line.startswith(";") and len(p) >= 5 and p[2] == "dev-clean":
            sex["spk_" + p[0]] = p[1]
    a = df[df["modality"] == "audio"].drop_duplicates("group_id")
    tab = pd.crosstab(a["split"], a["group_id"].map(sex))
    add("[audio] giới tính người nói theo tập", None,
        "; ".join(f"{s}: {int(tab.loc[s].get('F', 0))} nữ / {int(tab.loc[s].get('M', 0))} nam" for s in tab.index))

os.makedirs(os.path.dirname(OUT), exist_ok=True)
pd.DataFrame(rows).to_csv(OUT, index=False)
n_fail = sum(r["status"] == "FAIL" for r in rows)
print(f"\nKẾT QUẢ: {'ĐẠT, không có leakage' if n_fail == 0 else str(n_fail) + ' mục LỖI'} | đã lưu {OUT}")