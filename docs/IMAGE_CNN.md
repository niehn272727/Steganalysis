# Hướng dẫn nhánh Image CNN (`feature/image-cnn` – TV3)

Tài liệu tóm tắt dễ hiểu cho người mới về phần **Yedroudj-Net (PyTorch)** trong dự án **StegaDetect**.

---

## 1. Vì sao bản thử Giai đoạn 1 bị kẹt ở 50% và bản này đã sửa gì?
Ở Giai đoạn 1, mô hình bị dự đoán ngẫu nhiên (`Val Acc = 50%`, `Loss = 0.6931`) vì 3 lý do chính:
1. **Thiếu 30 bộ lọc SRM thật:** Bản thử dùng `Conv2d` khởi tạo ngẫu nhiên đóng băng, nên không lọc được nội dung ảnh để tách nhiễu ẩn mã. Bản mới đã nạp đúng **30 ma trận lọc thông cao SRM (5×5)** có tổng bằng `0`.
2. **Chia pixel cho `255.0`:** Đưa pixel về `[0, 1]` làm biên độ nhiễu `±1` thu nhỏ `255` lần, khiến hàm cắt ngưỡng `TLU(3.0)` và `TLU(2.0)` mất tác dụng. Bản mới giữ nguyên thang **`[0, 255]` dạng `float32`**.
3. **Dữ liệu thử GĐ1 quá nhiễu:** GĐ1 dùng ảnh tổng hợp có nhiễu ngẫu nhiên lớn hơn tín hiệu LSB. GĐ2 chạy trực tiếp trên ảnh `.pgm` `256×256` thật của bộ **Zenodo 4884116** (`WOW` và `S-UNIWARD`, `0.4 bpp`).

---

## 2. Mỗi file trong nhánh làm nhiệm vụ gì?

| File | Nhiệm vụ chính (hiểu đơn giản) |
|---|---|
| `models/srm_filters.py` | Tạo 30 bộ lọc SRM (5×5) cố định để tách nhiễu phần dư từ ảnh gốc. |
| `models/yedroudj_net.py` | Khai báo mạng CNN `YedroudjNet` (SRM → Block 1 có `ABS` + `TLU(3)`, không pooling → Block 2 có `TLU(2)` → Block 3–5 → 3 lớp FC) và hàm lưu/nạp checkpoint `.pth`. |
| `models/image_cnn_dataset.py` | Đọc `image_metadata.csv` + `splits.csv`, kiểm tra chống Data Leakage, giữ pixel `[0, 255]`, ghép cặp `(Cover, Stego)` khi train (50% Cover – 50% Stego mỗi batch). |
| `models/train_image_cnn.py` | Chạy train trên GPU, lưu `best_model.pth`, `last_checkpoint.pth`, `yedroudj_config.json`, chọn ngưỡng trên Validation, đánh giá Test và vẽ biểu đồ. |
| `models/predict_image_cnn.py` | Class `ImageCNNDetector(StegoDetector)` dùng để suy luận 1 ảnh theo đúng chuẩn chung của TV5. |
| `tests/test_image_cnn.py` | Bộ unit test chạy offline (không cần tải dataset) để kiểm tra không lỗi shape, không chia `/255.0`, không rò rỉ dữ liệu và khớp interface TV5. |

---

## 3. Cách chạy thử & huấn luyện

### Kiểm tra nhanh offline (Unit Tests)
```bash
python -m models.srm_filters
pytest tests/test_image_cnn.py -q
```

### Huấn luyện trên bộ Zenodo 4884116
```bash
# Bước 1: Sanity Check 250 nhóm WOW (~2-3 phút trên GPU T4)
python -m models.train_image_cnn --embed-method WOW --max-groups 250 --max-val-groups 100 --epochs 25

# Bước 2: Baseline 1.000 nhóm WOW (đối chiếu với Image ML của TV2)
python -m models.train_image_cnn --embed-method WOW --max-groups 1000 --epochs 60

# Bước 3: Mô hình tổng hợp ALL (WOW + S-UNIWARD) cho hệ thống demo
python -m models.train_image_cnn --embed-method ALL --max-groups 1000 --epochs 60
```
*(Bỏ `--max-groups` để train toàn bộ 7.000 nhóm train. Nếu Colab bị ngắt giữa chừng, thêm `--resume <đường_dẫn>/last_checkpoint.pth`.)*

---

## 4. Cách tích hợp cho TV5 (`evaluation/interface.py`)
```python
from models.predict_image_cnn import ImageCNNDetector

detector = ImageCNNDetector(
    checkpoint_path="runs/image_cnn/baseline_wow_1000/best_model.pth",
    config_path="runs/image_cnn/baseline_wow_1000/yedroudj_config.json",
)
pred = detector.predict("duong/dan/anh.pgm")
# pred.label: 0 (Cover) hoặc 1 (Stego)
# pred.score: xác suất Stego trong [0, 1]
```

Hoặc chạy nhanh bằng dòng lệnh:
```bash
python -m models.predict_image_cnn path/to/image.pgm --checkpoint path/to/best_model.pth
```
