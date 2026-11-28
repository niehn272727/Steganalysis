# Quy uoc metadata (thong nhat voi TV1)

File `data/metadata/<modality>_metadata.csv`, moi dong la mot file du lieu:

| cot | y nghia |
|---|---|
| file | duong dan tuong doi trong data/ |
| modality | image / audio |
| label | 0 = Cover, 1 = Stego |
| group_id | ma nguon goc: Cover va Stego sinh ra tu no cung group_id (audio: cac doan cat tu cung ban ghi) |
| source | ten dataset goc (BOSSBase, LibriSpeech, ...) |
| embed_method | LSB, ... (rong voi Cover) |
| payload | ty le nhung (vd 0.1, 0.4 bpp/bpsp), rong voi Cover |
| split | train / val / test (sinh boi evaluation/splits.py) |
