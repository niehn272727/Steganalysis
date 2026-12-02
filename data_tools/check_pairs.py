import glob
import os
import numpy as np
from PIL import Image

BASE = "data/raw/zenodo"
OUT = "data/processed/pair_check.csv"


def index_folder(folder):
    # tìm mọi file .pgm (kể cả trong thư mục con), trả về {tên file: đường dẫn}
    paths = glob.glob(os.path.join(BASE, folder, "**", "*.pgm"), recursive=True)
    return {os.path.basename(p): p for p in paths}


def load(path):
    return np.array(Image.open(path)).astype(np.int16)


cover = index_folder("cover")
wow = index_folder("Wow")
suni = index_folder("Suniward")

print("Số ảnh: cover", len(cover), "| Wow", len(wow), "| Suniward", len(suni))
print("Tên cover thiếu ở Wow:", len(set(cover) - set(wow)),
      "| thiếu ở Suniward:", len(set(cover) - set(suni)))
print("Tên thừa ở Wow:", len(set(wow) - set(cover)),
      "| thừa ở Suniward:", len(set(suni) - set(cover)))

names = sorted(set(cover) & set(wow) & set(suni))
os.makedirs("data/processed", exist_ok=True)

rows = []
problems = []
for i, name in enumerate(names):
    c = load(cover[name])
    w = load(wow[name])
    s = load(suni[name])
    if not (c.shape == w.shape == s.shape):
        problems.append(name)
        continue
    dw = w - c
    ds = s - c
    rows.append((
        os.path.splitext(name)[0], c.shape[0], c.shape[1],
        int(np.abs(dw).max()), float((dw != 0).mean()),
        int(np.abs(ds).max()), float((ds != 0).mean()),
    ))
    if (i + 1) % 2000 == 0:
        print("  đã xử lý", i + 1, "ảnh...")

with open(OUT, "w") as f:
    f.write("id,height,width,wow_max_abs,wow_change_rate,suni_max_abs,suni_change_rate\n")
    for r in rows:
        f.write(",".join(str(x) for x in r) + "\n")

arr = np.array(rows, dtype=float)
print()
print("Ảnh kiểm tra được:", len(rows), "| lỗi kích thước:", len(problems))
print("Các kích thước gặp:", sorted(set((int(r[1]), int(r[2])) for r in rows)))
for label, mx, rate in [("WOW", 3, 4), ("S-UNIWARD", 5, 6)]:
    print(f"--- {label} ---")
    print("  chênh lệch lớn nhất mỗi pixel (các giá trị gặp):", sorted(set(int(x) for x in arr[:, mx])))
    print("  tỷ lệ pixel bị đổi: trung bình %.4f | nhỏ nhất %.4f | lớn nhất %.4f"
          % (arr[:, rate].mean(), arr[:, rate].min(), arr[:, rate].max()))
    print("  số ảnh stego GIỐNG HỆT cover (không có nhúng):", int((arr[:, rate] == 0).sum()))
print("Đã lưu chi tiết vào", OUT)