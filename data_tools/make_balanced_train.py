"""Tạo danh sách Train cân bằng E1 (Cover : Stego = 1:1), thống kê trước/sau, trọng số E2, biểu đồ."""
import os

import numpy as np
import pandas as pd

META = ["data/metadata/image_metadata.csv", "data/metadata/audio_metadata.csv"]
SPLITS = "data/metadata/splits.csv"
OUT_LIST = "data/metadata/train_balanced_E1.csv"
OUT_STATS = "results/tables/dataset_stats_before_after.csv"
OUT_W = "results/tables/class_weights_E2.csv"
FIG_DIR = "results/figures"
SEED = 42
KEEP = ["sample_id", "group_id", "cover_id", "modality", "label", "class_name",
        "embed_method", "payload", "split"]

meta = pd.concat([pd.read_csv(p, keep_default_na=False) for p in META], ignore_index=True)
splits = pd.read_csv(SPLITS)
df = meta.merge(splits[["sample_id", "split"]], on="sample_id")
df["label"] = df["label"].astype(int)
rng = np.random.default_rng(SEED)

# ---- E1: mỗi cover trong Train giữ lại + đúng 1 stego (chia đều các phương pháp/payload) ----
parts = []
for m in ["image", "audio"]:
    tr = df[(df["modality"] == m) & (df["split"] == "train")]
    cover, stego = tr[tr["label"] == 0], tr[tr["label"] == 1]
    variants = sorted(stego[["embed_method", "payload"]].drop_duplicates().itertuples(index=False, name=None))
    ids = sorted(cover["cover_id"].unique())
    rng.shuffle(ids)
    pick = pd.DataFrame({"cover_id": ids,
                         "embed_method": [variants[i % len(variants)][0] for i in range(len(ids))],
                         "payload": [variants[i % len(variants)][1] for i in range(len(ids))]})
    chosen = stego.merge(pick, on=["cover_id", "embed_method", "payload"])
    assert len(chosen) == len(cover), f"[{m}] số stego chọn khác số cover"
    parts += [cover, chosen]
e1 = pd.concat(parts, ignore_index=True)
assert e1["sample_id"].is_unique and (e1["split"] == "train").all()
e1[KEEP].to_csv(OUT_LIST, index=False)


# ---- thống kê trước/sau ----
def count(d, scenario):
    c = d.groupby(["modality", "class_name", "embed_method", "payload"]).size().reset_index(name="count")
    c.insert(1, "scenario", scenario)
    c["share_percent"] = (100 * c["count"] / c.groupby("modality")["count"].transform("sum")).round(2)
    return c


train = df[df["split"] == "train"]
stats = pd.concat([count(train, "E0_train"), count(e1, "E1_train"),
                   count(df[df["split"] == "val"], "val"), count(df[df["split"] == "test"], "test")],
                  ignore_index=True)
os.makedirs("results/tables", exist_ok=True)
stats.to_csv(OUT_STATS, index=False)

# ---- trọng số E2 ----
w = []
for m, g in train.groupby("modality"):
    n_c, n_s = int((g["label"] == 0).sum()), int((g["label"] == 1).sum())
    w.append({"modality": m, "n_cover": n_c, "n_stego": n_s, "weight_cover": 1.0,
              "weight_stego": round(n_c / n_s, 4)})
pd.DataFrame(w).to_csv(OUT_W, index=False)

print("Train trước (E0/E2) -> sau (E1):")
for m in ["image", "audio"]:
    b, a = train[train["modality"] == m], e1[e1["modality"] == m]
    print(f"  {m}: cover {int((b.label == 0).sum())} / stego {int((b.label == 1).sum())}"
          f"  ->  cover {int((a.label == 0).sum())} / stego {int((a.label == 1).sum())}")
print(stats[stats["scenario"] == "E1_train"].to_string(index=False))
print(pd.DataFrame(w).to_string(index=False))

# ---- biểu đồ ----
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.makedirs(FIG_DIR, exist_ok=True)
names = {"image": "Ảnh", "audio": "Âm thanh"}
stats["variant"] = stats.apply(
    lambda r: "Cover" if r["class_name"] == "cover" else f"{r['embed_method']} {r['payload']}", axis=1)
for m in ["image", "audio"]:
    d = stats[(stats["modality"] == m) & stats["scenario"].isin(["E0_train", "E1_train"])]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    pv = d.pivot_table(index="scenario", columns="class_name", values="count", aggfunc="sum")
    pv.loc[["E0_train", "E1_train"]].plot(kind="bar", rot=0, ax=axes[0], color=["#4c72b0", "#dd8452"])
    axes[0].set_title(f"{names[m]}: Cover vs Stego trong Train"); axes[0].set_ylabel("Số mẫu")
    pv2 = d.pivot_table(index="variant", columns="scenario", values="count", aggfunc="sum")
    pv2[["E0_train", "E1_train"]].plot(kind="bar", rot=20, ax=axes[1], color=["#8172b3", "#55a868"])
    axes[1].set_title(f"{names[m]}: theo phương pháp / payload")
    for ax in axes:
        for c in ax.containers:
            ax.bar_label(c, fontsize=8)
        ax.set_xlabel("")
        ax.set_ylim(0, ax.get_ylim()[1] * 1.3)
        ax.legend(loc="upper center", ncol=2, fontsize=8)
    plt.tight_layout(); plt.savefig(f"{FIG_DIR}/dist_{m}_train_before_after.png", dpi=150); plt.close()

sp = stats[stats["scenario"].isin(["E0_train", "val", "test"])].pivot_table(
    index="modality", columns="scenario", values="count", aggfunc="sum")[["E0_train", "val", "test"]]
ax = sp.rename(columns={"E0_train": "train"}).plot(kind="bar", rot=0, figsize=(6, 4))
ax.set_title("Số mẫu theo tập (Train/Val/Test)"); ax.set_ylabel("Số mẫu")
for c in ax.containers:
    ax.bar_label(c, fontsize=8)
plt.tight_layout(); plt.savefig(f"{FIG_DIR}/split_sizes.png", dpi=150); plt.close()
print("\nĐã lưu:", OUT_LIST, OUT_STATS, OUT_W, "và 3 biểu đồ trong", FIG_DIR)