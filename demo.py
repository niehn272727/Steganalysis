"""Demo pipeline Steganalysis."""

import os
from inference.validate import validate_file


def load_data():
    cover_dir = "data/cover"
    stego_dir = "data/stego"

    cover_files = [
        os.path.join(cover_dir, f)
        for f in os.listdir(cover_dir)
        if f.lower().endswith((".png", ".jpg", ".jpeg"))
    ]

    stego_files = [
        os.path.join(stego_dir, f)
        for f in os.listdir(stego_dir)
        if f.lower().endswith((".png", ".jpg", ".jpeg"))
    ]

    return cover_files, stego_files


print("=== STEGANALYSIS DEMO ===")

cover_files, stego_files = load_data()

print(f"\n1) Du lieu Cover: {len(cover_files)} file")
print(f"2) Du lieu Stego: {len(stego_files)} file")

print("\n3) Kiem tra file:")

for path in cover_files + stego_files:
    result = validate_file(path)
    print(f"   {path} -> {result}")

print("\n4) Tong ket")
print(f"   Cover: {len(cover_files)}")
print(f"   Stego: {len(stego_files)}")
print(f"   Tong so anh: {len(cover_files) + len(stego_files)}")
