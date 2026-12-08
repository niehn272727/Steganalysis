# Hướng dẫn dữ liệu (nhánh feature/data)

## 1. Tổng quan
| | Ảnh | Âm thanh |
|---|---|---|
| Nguồn | Zenodo 4884116 (cover gốc từ BOSSBase 1.01) | LibriSpeech dev-clean |
| Định dạng | PGM xám 8-bit, 256×256 | WAV PCM 16-bit, mono, 16 kHz, 3 giây |
| Phương pháp nhúng | WOW, S-UNIWARD | LSB replacement |
| Payload | 0.4 bpp | 0.1 / 0.2 / 0.4 bit/mẫu |
| Nhãn | Cover = 0, Stego = 1 | Cover = 0, Stego = 1 |
| `group_id` | `img_<số>` (một ảnh gốc) | `spk_<id>` (một người nói) |
| Giấy phép | CC BY 4.0 | CC BY 4.0 |

Quy ước nhúng âm thanh: với payload p, chọn ngẫu nhiên đúng p × 48.000 mẫu (seed cố định 42), thay bit LSB bằng bit ngẫu nhiên đều. Vì một nửa bit tình cờ trùng sẵn nên chỉ khoảng p/2 số mẫu thực sự đổi (5% / 10% / 20%).

## 2. Thống kê
Số mẫu (file) theo tập:

| Loại | Lớp / phương pháp | Train | Val | Test | Tổng |
|---|---|---|---|---|---|
| Ảnh | Cover | 7.000 | 1.500 | 1.500 | 10.000 |
| Ảnh | Stego WOW 0.4 bpp | 7.000 | 1.500 | 1.500 | 10.000 |
| Ảnh | Stego S-UNIWARD 0.4 bpp | 7.000 | 1.500 | 1.500 | 10.000 |
| Âm thanh | Cover | 3.556 | 746 | 765 | 5.067 |
| Âm thanh | Stego LSB 0.1 bit/mẫu | 3.556 | 746 | 765 | 5.067 |
| Âm thanh | Stego LSB 0.2 bit/mẫu | 3.556 | 746 | 765 | 5.067 |
| Âm thanh | Stego LSB 0.4 bit/mẫu | 3.556 | 746 | 765 | 5.067 |

Số nhóm: ảnh 7.000 / 1.500 / 1.500 (10.000 ảnh gốc); âm thanh 28 / 6 / 6 người nói (40 người).
Chi tiết đầy đủ: `data/metadata/dataset_stats.csv`.
Lưu ý: cover chỉ chiếm 1/3 (ảnh) và 1/4 (âm thanh) số mẫu, nên dùng class weight hoặc lấy mẫu cân bằng khi huấn luyện. Giữ nguyên các phiên bản cùng `cover_id` trong cùng một tập.
Tập val âm thanh hiện có 1 giọng nữ và 5 giọng nam (chia ngẫu nhiên theo người nói, seed 42).

## 3. Cấu trúc thư mục
```
data/raw/zenodo/{cover,Wow,Suniward}/...     ảnh gốc đã giải nén (không đưa lên git)
data/raw/librispeech/LibriSpeech/dev-clean/  âm thanh gốc (không đưa lên git)
data/processed/audio/{cover,lsb_0.1,lsb_0.2,lsb_0.4}/<người nói>/*.wav
data/metadata/{image_metadata,audio_metadata,splits,dataset_stats}.csv
data_tools/                                   mã dựng và kiểm tra dữ liệu
```

## 4. Dựng lại dữ liệu từ đầu
```bash
pip install numpy pillow pandas soundfile

# Ảnh (Zenodo 4884116)
mkdir -p data/raw/zenodo && cd data/raw/zenodo
wget -c -O cover.rar    "https://zenodo.org/records/4884116/files/cover.rar?download=1"
wget -c -O Wow.rar      "https://zenodo.org/records/4884116/files/Wow.rar?download=1"
wget -c -O Suniward.rar "https://zenodo.org/records/4884116/files/Suniward.rar?download=1"
md5sum cover.rar Wow.rar Suniward.rar   # so với MD5 trên trang Zenodo
sudo apt-get install -y libarchive-tools
mkdir cover Wow Suniward
bsdtar -xf cover.rar -C cover; bsdtar -xf Wow.rar -C Wow; bsdtar -xf Suniward.rar -C Suniward
cd ../../..

# Âm thanh (LibriSpeech dev-clean)
mkdir -p data/raw/librispeech
wget -c -P data/raw/librispeech https://www.openslr.org/resources/12/dev-clean.tar.gz
tar -xzf data/raw/librispeech/dev-clean.tar.gz -C data/raw/librispeech

# Dựng metadata, stego, chia tập
python data_tools/check_pairs.py            # kiểm tra cặp cover/stego (ảnh)
python data_tools/build_image_metadata.py
python data_tools/build_audio_dataset.py    # cắt 3 giây + nhúng LSB (~1,9 GB)
python data_tools/make_splits.py            # splits.csv + dataset_stats.csv
python data_tools/make_sample_image.py      # bộ mẫu ảnh
python data_tools/make_sample_audio.py      # bộ mẫu âm thanh
python -m pytest -q tests/test_splits.py    # kiểm tra rò rỉ dữ liệu
```

## 5. Metadata
Một dòng = một file. Cột: `sample_id, group_id, cover_id, modality, label, class_name, embed_method, payload, payload_unit, source, file_path, format, height, width, sample_rate, duration_s`.
- `group_id`: đơn vị chia tập (ảnh gốc hoặc người nói).
- `cover_id`: định danh bản cover; cover và mọi stego sinh từ nó dùng chung `cover_id`. Dùng cột này để ghép cặp cover ↔ stego.
- `payload_unit`: `bpp` (ảnh) hoặc `bps` (bit/mẫu, âm thanh); cover có payload = 0.
- `splits.csv`: `sample_id, group_id, modality, split` (train/val/test, tỷ lệ 70/15/15 theo `group_id`, seed 42, dùng `evaluation/splits.py`).

## 6. Nạp dữ liệu
```python
import pandas as pd
meta = pd.read_csv("data/metadata/image_metadata.csv", keep_default_na=False)
splits = pd.read_csv("data/metadata/splits.csv")
df = meta.merge(splits[["sample_id", "split"]], on="sample_id")
train = df[df["split"] == "train"]
```

## 7. Bộ dữ liệu mẫu
Ảnh: 200 nhóm × 3 phiên bản = 600 file (`sample_image.zip`). Âm thanh: 6 người nói (4 train, 1 val, 1 test) × 20 đoạn × 4 phiên bản = 480 file (`sample_audio.zip`). Mỗi gói kèm metadata và splits riêng; `file_path` trong gói tính từ thư mục giải nén.

## 8. Lưu ý xử lý (không làm mất dấu vết ẩn mã)
- Không resize, không nén JPEG, không đổi histogram khi lưu file ảnh. Ảnh Zenodo đã được resize về 256×256 từ BOSSBase trước khi nhúng.
- Âm thanh: không resample, không normalize âm lượng, không chuyển sang định dạng nén (MP3...). Giữ PCM 16-bit.
- Chuẩn hóa chỉ làm khi nạp dữ liệu vào mô hình, không ghi đè file gốc.

## 9. Nguồn và trích dẫn
- Ảnh: Tabares-Soto et al. (2021), Zenodo, DOI 10.5281/zenodo.4884116 (CC BY 4.0). Bài báo: *Sensitivity of deep learning applied to spatial image steganalysis*, PeerJ Computer Science 7:e616, DOI 10.7717/peerj-cs.616. BOSSBase 1.01: Bas, Filler, Pevný (2011), "Break Our Steganographic System", Information Hiding, tr. 59–70.
- Âm thanh: LibriSpeech (c) 2014 Vassil Panayotov, giấy phép CC BY 4.0 (xem LICENSE.TXT đi kèm).