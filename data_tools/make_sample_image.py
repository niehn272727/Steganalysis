import csv
import os
import random
import shutil

META = "data/metadata/image_metadata.csv"
OUT_DIR = "data/processed/sample"
N_GROUPS = 200
SEED = 42

with open(META, encoding="utf-8") as f:
    reader = csv.DictReader(f)
    columns = reader.fieldnames
    rows = list(reader)

groups = sorted({r["group_id"] for r in rows})
random.seed(SEED)
chosen = set(random.sample(groups, N_GROUPS))
sample_rows = [r for r in rows if r["group_id"] in chosen]

for r in sample_rows:
    rel = r["file_path"].replace("data/raw/zenodo/", "image/")
    dst = os.path.join(OUT_DIR, rel)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copy2(r["file_path"], dst)
    r["file_path"] = rel  # đường dẫn tương đối so với thư mục sample

with open(os.path.join(OUT_DIR, "sample_metadata.csv"), "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=columns)
    writer.writeheader()
    writer.writerows(sample_rows)

shutil.make_archive("data/processed/sample_image", "zip", OUT_DIR)
print("Số nhóm:", len(chosen), "| số ảnh:", len(sample_rows))
print("Đã tạo: data/processed/sample_image.zip")