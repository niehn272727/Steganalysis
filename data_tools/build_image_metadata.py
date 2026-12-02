import csv
import glob
import os
from PIL import Image

BASE = "data/raw/zenodo"
OUT = "data/metadata/image_metadata.csv"
PAYLOAD = 0.4  # bpp, theo bài báo PeerJ CS 7:e616

# (thư mục, hậu tố sample_id, label, class_name, embed_method, payload)
VARIANTS = [
    ("cover", "cover", 0, "cover", "none", 0),
    ("Wow", "wow", 1, "stego", "WOW", PAYLOAD),
    ("Suniward", "suniward", 1, "stego", "S-UNIWARD", PAYLOAD),
]

COLUMNS = ["sample_id", "group_id", "cover_id", "modality", "label", "class_name",
           "embed_method", "payload", "payload_unit", "source", "file_path",
           "format", "height", "width", "sample_rate", "duration_s"]


def index_folder(folder):
    paths = glob.glob(os.path.join(BASE, folder, "**", "*.pgm"), recursive=True)
    return {os.path.splitext(os.path.basename(p))[0]: p for p in paths}


indexes = {v[0]: index_folder(v[0]) for v in VARIANTS}
ids = sorted(set.intersection(*[set(d) for d in indexes.values()]), key=int)

os.makedirs(os.path.dirname(OUT), exist_ok=True)
counts = {}
with open(OUT, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=COLUMNS)
    writer.writeheader()
    for img_id in ids:
        for folder, suffix, label, cls, method, payload in VARIANTS:
            path = indexes[folder][img_id]
            with Image.open(path) as im:
                width, height = im.size
            writer.writerow({
                "sample_id": f"img_{img_id}_{suffix}",
                "group_id": f"img_{img_id}",
                "cover_id": f"img_{img_id}",
                "modality": "image",
                "label": label,
                "class_name": cls,
                "embed_method": method,
                "payload": payload,
                "payload_unit": "bpp",
                "source": "Zenodo-4884116",
                "file_path": path.replace("\\", "/"),
                "format": "pgm",
                "height": height,
                "width": width,
                "sample_rate": "",
                "duration_s": "",
            })
            counts[(cls, method)] = counts.get((cls, method), 0) + 1

print("Số nhóm (group_id):", len(ids))
for (cls, method), n in counts.items():
    print(f"  {cls} / {method}: {n}")
print("Đã lưu:", OUT)