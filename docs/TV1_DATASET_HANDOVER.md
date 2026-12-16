# TV1 - Bàn giao dataset, phân chia dữ liệu và danh sách Train cân bằng

> Tài liệu bàn giao thông tin kỹ thuật và minh chứng cho phần tổng hợp docs.

Nhánh: `feature/data` · Ngày: 13/12/2026 · Seed: 42

## 1. Phạm vi dataset

| Loại | Nguồn | Giấy phép | Định dạng | Cover | Stego | Tổng |
|---|---|---|---|---|---|---|
| Ảnh | Zenodo 4884116 (cover gốc từ BOSSBase 1.01, đã resize 256×256) | CC BY 4.0 | PGM xám 8-bit, 256×256 | 10.000 | 20.000 (WOW 10.000 + S-UNIWARD 10.000, 0.4 bpp) | 30.000 |
| Âm thanh | LibriSpeech dev-clean | CC BY 4.0 | WAV PCM 16-bit, mono, 16 kHz, 3 giây | 5.067 | 15.201 (LSB replacement 0,1 / 0,2 / 0,4 bit/mẫu, mỗi mức 5.067) | 20.268 |
| **Tổng** | | | | **15.067** | **35.201** | **50.268** |

Ghi chú: stego âm thanh do nhóm tự sinh (LSB replacement, vị trí ngẫu nhiên, bit ngẫu nhiên đều, seed 42); stego ảnh là dữ liệu công bố kèm bài báo PeerJ CS 7:e616. Mỗi đoạn cover âm thanh có 3 phiên bản stego; mỗi ảnh gốc có 2 phiên bản stego. Số lượng ở bảng theo metadata; kết quả đối chiếu file thực tế ở mục 2.

## 2. Xác minh theo metadata và file thực tế

Lệnh: `python data_tools/verify_metadata.py` (log: `results/tables/verify_metadata_log.txt`).

| Mục kiểm tra | Ảnh | Âm thanh |
|---|---|---|
| Số dòng metadata | 30.000 | 20.268 |
| Số file trên đĩa | [30.000] | [20.268] |
| File thiếu | [0] | [0] |
| File hỏng / không đọc được | [0] | [0] |
| Sai định dạng / kích thước | [0] | [0] |
| Nhãn không khớp thư mục cover/stego | [0] | [0] |
| Ghép cặp cover ↔ stego sai | [0] | [0] |

Kết luận: [đạt toàn bộ, không lỗi].

Cách kiểm tra ghép cặp: ảnh stego phải khác cover đúng ±1 trên pixel; âm thanh stego phải giống cover ở mọi bit ngoài LSB, và tỷ lệ mẫu bị đổi xấp xỉ payload/2 (sai lệch ≤ 0,01).

## 3. Phân bố theo phương pháp và payload (số mẫu)

**Ảnh** (payload duy nhất 0.4 bpp)

| Lớp / phương pháp | Train | Val | Test | Tổng |
|---|---|---|---|---|
| Cover | 7.000 | 1.500 | 1.500 | 10.000 |
| Stego WOW | 7.000 | 1.500 | 1.500 | 10.000 |
| Stego S-UNIWARD | 7.000 | 1.500 | 1.500 | 10.000 |

**Âm thanh**

| Lớp / payload | Train | Val | Test | Tổng |
|---|---|---|---|---|
| Cover | 3.556 | 746 | 765 | 5.067 |
| Stego LSB 0,1 bit/mẫu | 3.556 | 746 | 765 | 5.067 |
| Stego LSB 0,2 bit/mẫu | 3.556 | 746 | 765 | 5.067 |
| Stego LSB 0,4 bit/mẫu | 3.556 | 746 | 765 | 5.067 |

Chi tiết: `data/metadata/dataset_stats.csv` và `results/tables/dataset_stats_before_after.csv`.

## 4. Rà soát split và kiểm tra leakage

Quy tắc: `evaluation/splits.py` (`group_split`), seed 42, tỷ lệ 70/15/15 theo `group_id` (ảnh: một ảnh gốc; âm thanh: một người nói). Cover và các stego cùng `cover_id` luôn cùng tập.

| | Train | Val | Test |
|---|---|---|---|
| Ảnh: số nhóm | 7.000 | 1.500 | 1.500 |
| Ảnh: số mẫu | 21.000 | 4.500 | 4.500 |
| Âm thanh: số người nói | 28 | 6 | 6 |
| Âm thanh: số mẫu | 14.224 (70,2%) | 2.984 (14,7%) | 3.060 (15,1%) |

Kết quả kiểm tra (`python data_tools/audit_splits.py` → `results/tables/split_audit.csv`): [11 mục PASS, 0 FAIL, 5 mục ].

Dấu vân tay Val/Test (SHA-256 rút gọn của danh sách `sample_id`, dùng để xác nhận mọi người dùng cùng tập):

| | Val | Test |
|---|---|---|
| Ảnh | [5b6e507997d5c54c] | [aa6f347819a45edb] |
| Âm thanh | [a08ebb53a63b66a5] | [4ea948a7419d84ef] |

Quyết định: [giữ split hiện có vì không phát hiện leakage]. Val và Test giữ cố định cho E0/E1/E2; ngưỡng và mô hình chọn trên Val, Test chỉ dùng đánh giá cuối.

Giới tính người nói theo tập: Giới tính người nói theo tập: Train 16 nữ / 12 nam; Val 1 nữ / 5 nam; Test 3 nữ / 3 nam. 
Chia theo người nói ngẫu nhiên nên giới tính giữa các tập có thể lệch; đây là hạn chế cần ghi nhận khi diễn giải kết quả âm thanh.

## 5. Train cân bằng E1 và trọng số E2

**E1:** mỗi cover trong Train giữ lại cùng đúng một stego của chính nó, chọn xen kẽ các phương pháp/payload (seed 42). Cặp cover ↔ stego được giữ nguyên, không sửa file gốc. Val và Test không đổi.

| Train | E0 / E2 (trước) | E1 (sau) |
|---|---|---|
| Ảnh: Cover | 7.000 | 7.000 |
| Ảnh: Stego | 14.000 | 7.000 (WOW 3.500 + S-UNIWARD 3.500) |
| Âm thanh: Cover | 3.556 | 3.556 |
| Âm thanh: Stego | 10.668 | 3.556 (LSB 0,1: 1.186; 0,2: 1.185; 0,4: 1.185) |

**E2:** giữ nguyên Train; trọng số Cover = 1, Stego = N_cover / N_stego: ảnh **0,5**; âm thanh **0,3333** (`results/tables/class_weights_E2.csv`).

Val/Test (không đổi): ảnh mỗi tập 1.500 Cover / 3.000 Stego; âm thanh Val 746 / 2.238, Test 765 / 2.295 (Cover / Stego).

Danh sách E1: `data/metadata/train_balanced_E1.csv` (21.112 dòng: 14.000 ảnh + 7.112 âm thanh). Cách dùng: nạp file, lọc theo `modality`, lấy `sample_id` rồi ghép với `image_metadata.csv` / `audio_metadata.csv` để lấy `file_path`.

## 6. Biểu đồ phân bố

![Ảnh: trước/sau cân bằng](../results/figures/dist_image_train_before_after.png)
![Âm thanh: trước/sau cân bằng](../results/figures/dist_audio_train_before_after.png)
![Số mẫu theo tập](../results/figures/split_sizes.png)

## 7. Đã sửa gì, lý do, hạn chế

- Thêm cột `cover_id` vào metadata (16 cột): với âm thanh `group_id` là người nói nên cần `cover_id` để ghép cover ↔ stego.
- Nâng `verify_metadata.py`: báo đầy đủ file hỏng, kiểm tra nhãn khớp thư mục, ghép cặp.
- Giữ nguyên split vì kiểm tra không phát hiện leakage (xem mục 4); nhờ đó E0/E1/E2 so sánh trên cùng Val/Test.
- Hạn chế:
  - Ảnh chỉ có một mức payload (0.4 bpp), nên không phân tích theo payload cho ảnh.
  - Ảnh Zenodo đã resize 256×256 từ BOSSBase trước khi nhúng.
  - Stego âm thanh do nhóm tự sinh bằng LSB replacement; do bit ngẫu nhiên trùng sẵn, chỉ khoảng một nửa số mẫu được nhúng thực sự thay đổi (5% / 10% / 20%).
  - Phần dư cuối mỗi câu (< 3 giây) bị bỏ, khoảng 21,6% thời lượng.
  - E1 loại khoảng 50% (ảnh) và 67% (âm thanh) stego khỏi Train nên mất một phần đa dạng.
  - Tập Val âm thanh lệch giới tính (xem mục 4).

## 8. Đường dẫn dataset và tái lập

- Ảnh: https://zenodo.org/records/4884116 (cover.rar, Wow.rar, Suniward.rar) · 
- Âm thanh (`audio_full.zip`, giải nén vào `data/processed/audio/`): 
- Hướng dẫn dựng dữ liệu: `docs/DATA_GUIDE.md` (mục 4).
- Link Drive: https://drive.google.com/drive/folders/1yvNc78P5m2ZFTFGssB7X3DZsrS9oVIOI

```bash
python data_tools/build_image_metadata.py
python data_tools/build_audio_dataset.py
python data_tools/make_splits.py
python data_tools/verify_metadata.py | tee results/tables/verify_metadata_log.txt
python data_tools/audit_splits.py
python data_tools/make_balanced_train.py
python -m pytest -q tests/test_splits.py
```

## 9. Danh sách file bàn giao

| File | Nội dung |
|---|---|
| `data/metadata/image_metadata.csv`, `audio_metadata.csv` | Metadata 16 cột |
| `data/metadata/splits.csv` | Chia Train/Val/Test theo `group_id` |
| `data/metadata/train_balanced_E1.csv` | Danh sách Train cân bằng E1 |
| `results/tables/dataset_stats_before_after.csv` | Thống kê trước/sau |
| `results/tables/class_weights_E2.csv` | Trọng số E2 |
| `results/tables/split_audit.csv` | Kết quả rà soát leakage |
| `results/tables/verify_metadata_log.txt` | Log xác minh file |
| `results/figures/*.png` | Biểu đồ phân bố |
| `data_tools/*.py` | Mã dựng, kiểm tra dữ liệu |