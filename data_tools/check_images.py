import glob
import os
from collections import Counter
from PIL import Image

BASE = "data/raw/zenodo"
for name in ["cover", "Wow", "Suniward"]:
    files = glob.glob(os.path.join(BASE, name, "**", "*.*"), recursive=True)
    exts = Counter(os.path.splitext(f)[1].lower() for f in files)
    print(f"{name}: {len(files)} file, đuôi file: {dict(exts)}")
    imgs = [f for f in files if f.lower().endswith(".pgm")]
    if imgs:
        im = Image.open(imgs[0])
        print("   ví dụ:", os.path.basename(imgs[0]), "| kích thước:", im.size, "| chế độ:", im.mode)