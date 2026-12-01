
# StegaDetect – Image Machine Learning Module

## 1. Tổng quan

Module Image ML thực hiện phát hiện ẩn mã trong ảnh số
bằng phương pháp học máy, kết hợp:

- SPAM-686: trích xuất đặc trưng thống kê.
- Sealwatch: thư viện triển khai SPAM.
- XGBoost: mô hình phân loại nhị phân.
- Scikit-learn: đánh giá hiệu năng mô hình.
- Pytest: kiểm thử tự động.

Quy ước nhãn:

| Label | Class | Description |
|---|---|---|
| 0 | Cover | Ảnh không chứa dữ liệu nhúng |
| 1 | Stego | Ảnh chứa dữ liệu nhúng |

## 2. Kiến trúc hệ thống

### 2.1. Training Pipeline

```mermaid
flowchart TD
    A[Cover and Stego Dataset] --> B[Metadata Validation]
    B --> C[SPAM-686 Feature Extraction]
    C --> D[Feature Matrix]
    D --> E[Train / Validation / Test]
    E --> F[XGBoost Training]
    F --> G[Validation Threshold Selection]
    G --> H[Test Evaluation]
    H --> I[Model and Evaluation Artifacts]
```

### 2.2. Inference Pipeline

```mermaid
flowchart TD
    A[Input Image] --> B[Input Validation]
    B --> C[SPAM-686 Extraction]
    C --> D[XGBoost Classifier]
    D --> E[Stego Score]
    E --> F[Classification Threshold]
    F --> G[Cover or Stego Prediction]
```

### 2.3. Cấu trúc thư mục

```text
Steganalysis/
├── benchmarks/
│   └── benchmark_spam.py
├── data/
│   ├── raw/
│   ├── metadata/
│   │   ├── image_metadata.csv
│   │   └── image_ml_sample.csv
│   └── processed/
│       └── image_ml/
├── features/
│   ├── spam.py
│   ├── spam_custom.py
│   └── extract_image_features.py
├── models/
│   ├── train_image_ml.py
│   ├── predict_image_ml.py
│   └── image_ml/
├── evaluation/
│   ├── interface.py
│   ├── metrics.py
│   └── splits.py
├── results/
│   └── image_ml/
├── tests/
│   ├── fixtures/
│   │   └── generate_image_ml_smoke_data.py
│   ├── test_spam.py
│   ├── test_spam_custom.py
│   ├── test_extract_image_features.py
│   ├── test_predict_image_ml.py
│   └── test_train_image_ml.py
└── docs/
    └── IMAGE_ML.md
```

Một số thư mục và file dữ liệu chỉ được tạo sau khi
chuẩn bị dataset hoặc thực thi pipeline.

## 3. Môi trường phát triển

Môi trường đã sử dụng để kiểm thử:

| Thành phần | Phiên bản |
|---|---|
| Python | 3.11.9 |
| NumPy | 2.4.6 |
| Pandas | 3.1.2 |
| Scikit-learn | 1.9.1 |
| XGBoost | 3.2.0 |
| Sealwatch | 2026.6 |
| Pytest | 9.2.0 |

Nền tảng phát triển:

- GitHub Codespaces.
- Linux.
- CPU-based training.

### Cài đặt thư viện

```bash
python -m pip install -r requirements.txt
python -m pip check
```

Khuyến nghị sử dụng Python 3.11 và môi trường ảo.

## 4. Yêu cầu dữ liệu

### 4.1. Định dạng ảnh

Phiên bản hiện tại hỗ trợ:

- Ảnh grayscale 8-bit.
- Kiểu dữ liệu uint8.
- Kích thước tối thiểu 4 x 4 pixel.
- Định dạng ảnh được Pillow hỗ trợ.

Không tự động chuyển đổi ảnh RGB sang grayscale.

Không resize hoặc thực hiện các phép biến đổi có thể
làm thay đổi dấu vết nhúng sau khi tạo ảnh Stego.

### 4.2. Metadata

File metadata chính thức:

```text
data/metadata/image_metadata.csv
```

Các trường bắt buộc:

| Field | Description |
|---|---|
| file | Đường dẫn tương đối tính từ data/ |
| modality | image |
| label | 0 hoặc 1 |
| group_id | Định danh ảnh nguồn |
| source | Nguồn dataset |
| embed_method | Thuật toán nhúng |
| payload | Tỷ lệ nhúng |
| split | train, val hoặc test |

Đối với ảnh Cover, embed_method và payload để trống.

Đối với ảnh Stego, embed_method và payload phải
được cung cấp.

### 4.3. Kiểm soát Data Leakage

Ảnh Cover và các ảnh Stego được tạo từ cùng một
ảnh nguồn phải có cùng group_id.

Một group_id không được xuất hiện đồng thời trong
nhiều tập Train, Validation hoặc Test.

Module Image ML sử dụng trực tiếp split được cung cấp
trong metadata, không tự chia lại dataset.

Image ML và Image CNN cần sử dụng cùng tập dữ liệu
và cùng quy tắc phân chia để đảm bảo so sánh công bằng.

## 5. Trích xuất đặc trưng SPAM-686

SPAM (Subtractive Pixel Adjacency Matrix) biểu diễn
các phụ thuộc thống kê giữa những sai phân pixel
lân cận nhằm hỗ trợ phát hiện dấu vết nhúng.

Cấu hình:

| Parameter | Value |
|---|---|
| Threshold T | 3 |
| Straight features | 343 |
| Diagonal features | 343 |
| Total features | 686 |
| Data type | float32 |
| Backend | Sealwatch |

Module chính:

```text
features/spam.py
```

Phiên bản tự triển khai:

```text
features/spam_custom.py
```

Phiên bản tự triển khai được giữ lại để nghiên cứu
và so sánh kỹ thuật, không được xem là tương đương
hoàn toàn với phiên bản Sealwatch.

Sealwatch được sử dụng trong pipeline chính thức.

### 5.1. Thực thi Feature Extraction

```bash
python -m features.extract_image_features \
  --metadata data/metadata/image_metadata.csv \
  --output data/processed/image_ml
```

### 5.2. Sản phẩm đầu ra

```text
data/processed/image_ml/
├── spam_features.npy
├── spam_metadata.csv
└── spam_extraction_stats.json
```

Trong đó:

- spam_features.npy: ma trận đặc trưng N x 686.
- spam_metadata.csv: metadata tương ứng từng dòng.
- spam_extraction_stats.json: thống kê quá trình trích xuất.

## 6. Huấn luyện mô hình XGBoost

### 6.1. Hyperparameters

| Parameter | Value |
|---|---|
| objective | binary:logistic |
| n_estimators | 1000 |
| max_depth | 4 |
| learning_rate | 0.03 |
| subsample | 0.8 |
| colsample_bytree | 0.8 |
| eval_metric | logloss |
| early_stopping_rounds | 50 |
| tree_method | hist |
| device | cpu |
| random_state | 42 |
| n_jobs | 4 |

Đây là cấu hình baseline ban đầu, chưa phải cấu hình
tối ưu được xác nhận bằng thực nghiệm.

### 6.2. Training

```bash
python -m models.train_image_ml \
  --feature-dir data/processed/image_ml \
  --model-dir models/image_ml \
  --result-dir results/image_ml
```

### 6.3. Quy trình huấn luyện

1. Kiểm tra ma trận đặc trưng và metadata.
2. Đọc các tập Train, Validation và Test.
3. Huấn luyện XGBoost trên tập Train.
4. Sử dụng Validation để thực hiện Early Stopping.
5. Chọn ngưỡng phân loại theo F1-score trên Validation.
6. Đánh giá mô hình trên tập Test độc lập.
7. Lưu mô hình, cấu hình và kết quả đánh giá.

Không sử dụng tập Test để lựa chọn hyperparameters
hoặc ngưỡng phân loại.

### 6.4. Model Artifacts

```text
models/image_ml/
├── spam_xgboost.json
└── spam_xgboost_config.json
```

File JSON lưu mô hình bằng định dạng gốc của XGBoost.

File cấu hình lưu thông tin bộ trích xuất đặc trưng,
ngưỡng phân loại, phiên bản thư viện, hyperparameters
và các thông số cần thiết để khôi phục mô hình.

## 7. Đánh giá mô hình

### 7.1. Evaluation Metrics

- Accuracy.
- Precision.
- Recall.
- F1-score.
- ROC-AUC.
- Confusion Matrix.
- False Positive Rate (FPR).
- False Negative Rate (FNR).
- Detection Error (PE).
- Training Time.
- Inference Time.

Detection Error được tính theo:

```text
FPR = FP / (FP + TN)
FNR = FN / (FN + TP)

PE = 0.5 * (FPR + FNR)
```

### 7.2. Evaluation Artifacts

```text
results/image_ml/
├── metrics.json
├── predictions.csv
├── training_history.csv
├── dataset_splits.csv
├── confusion_matrix.png
├── roc_curve.png
├── learning_curve.png
└── feature_importance.png
```

Thời gian suy luận trong Training Pipeline chỉ đo
bước dự đoán trên ma trận đặc trưng đã trích xuất.

Thời gian trong Inference Pipeline bao gồm cả đọc ảnh,
trích xuất đặc trưng và phân loại.

Hai loại thời gian cần được báo cáo riêng biệt.

## 8. Inference API

### 8.1. Giao diện tích hợp

Module tuân thủ giao diện chung:

```text
evaluation/interface.py
```

Class tích hợp:

```python
from models.predict_image_ml import ImageMLDetector
```

### 8.2. Khởi tạo mô hình

```python
detector = ImageMLDetector(
    model_dir="models/image_ml"
)
```

Nên khởi tạo detector một lần khi hệ thống bắt đầu
thay vì tải lại mô hình sau mỗi yêu cầu dự đoán.

### 8.3. Dự đoán ảnh

```python
result = detector.predict(
    "path/to/image.png"
)

print(result.label)
print(result.score)
print(result.model_name)
print(result.elapsed_sec)
```

### 8.4. Prediction Interface

| Field | Type | Description |
|---|---|---|
| label | int | 0 = Cover, 1 = Stego |
| score | float | Điểm dự đoán Stego trong [0, 1] |
| model_name | str | Tên mô hình |
| elapsed_sec | float | Thời gian suy luận |

Score là đầu ra predict_proba của XGBoost, chưa được
xác nhận là xác suất đã hiệu chỉnh (calibrated probability).

### 8.5. Tích hợp với giao diện hệ thống

```python
from models.predict_image_ml import ImageMLDetector

detector = ImageMLDetector(
    model_dir="models/image_ml"
)

def analyze_image(file_path):

    prediction = detector.predict(file_path)

    return {
        "modality": "image",
        "model": prediction.model_name,
        "label": prediction.label,
        "class_name": (
            "Stego" if prediction.label == 1
            else "Cover"
        ),
        "stego_score": prediction.score,
        "elapsed_sec": prediction.elapsed_sec,
    }
```

Đây là ví dụ tích hợp dành cho TV5.

### 8.6. Input Validation

Module kiểm tra:

- File ảnh không tồn tại.
- Ảnh không phải grayscale 8-bit.
- Kích thước ảnh không hợp lệ.
- Ngưỡng phân loại không hợp lệ.
- Model hoặc configuration không tồn tại.
- Configuration không tương thích.
- Số chiều đặc trưng không tương thích.
- Điểm dự đoán không hợp lệ.

Ứng dụng tích hợp cần xử lý các exception và hiển thị
thông báo phù hợp cho người dùng.

## 9. Kiểm thử hệ thống

### 9.1. Automated Testing

```bash
python -m pytest \
  tests/test_spam.py \
  tests/test_spam_custom.py \
  tests/test_extract_image_features.py \
  tests/test_predict_image_ml.py \
  tests/test_train_image_ml.py -v
```

Phạm vi kiểm thử:

| Test Suite | Test Cases |
|---|---:|
| SPAM Sealwatch | 11 |
| Custom SPAM | 8 |
| Feature Extraction | 13 |
| Inference Pipeline | 16 |
| Training Pipeline | 15 |
| Total | 63 |

### 9.2. Synthetic Smoke Test

Tạo dữ liệu kiểm thử:

```bash
python tests/fixtures/generate_image_ml_smoke_data.py
```

Huấn luyện thử nghiệm:

```bash
python -m models.train_image_ml \
  --feature-dir data/processed/image_ml_smoke \
  --model-dir models/image_ml_smoke \
  --result-dir results/image_ml_smoke
```

Dữ liệu giả lập chỉ phục vụ kiểm tra khả năng vận hành
của Training Pipeline.

Không sử dụng các chỉ số từ Synthetic Smoke Test
làm kết quả nghiên cứu chính thức.

Không triển khai mô hình giả lập cho người dùng.

### 9.3. Benchmark Feature Extraction

```bash
python -m benchmarks.benchmark_spam
```

Benchmark phục vụ so sánh thời gian trích xuất giữa
phiên bản SPAM tự triển khai và phiên bản Sealwatch.

Cần chuẩn bị ảnh mẫu theo yêu cầu của benchmark.

Kết quả trên một ảnh mẫu không đại diện cho hiệu năng
trên toàn bộ dataset.

## 10. Phạm vi và hạn chế

Phiên bản hiện tại:

- Hỗ trợ ảnh grayscale 8-bit.
- Sử dụng SPAM-686 và XGBoost làm baseline.
- Có pipeline trích xuất, huấn luyện và suy luận.
- Có cơ chế kiểm tra Data Leakage qua group_id.
- Có bộ kiểm thử tự động.
- Chưa tích hợp SRM vào pipeline chính thức.
- Chưa xác nhận khả năng tổng quát hóa trên ảnh thực tế.
- Chưa có kết quả đánh giá trên dataset chính thức.

Các hướng phát triển tiếp theo:

- Huấn luyện trên dataset chính thức.
- Đánh giá ảnh hưởng của payload.
- So sánh các thuật toán nhúng trong dataset.
- Tích hợp SRM hoặc SRMQ1.
- Benchmark SPAM và SRM.
- So sánh Image ML với Image CNN.
- Phân tích False Positive và False Negative.
- Đánh giá hiệu năng trên dữ liệu chưa từng gặp.

## 11. Tài liệu tham khảo

[1] T. Pevny, P. Bas and J. Fridrich,
Steganalysis by Subtractive Pixel Adjacency Matrix,
IEEE Transactions on Information Forensics and Security,
2010.

https://doi.org/10.1109/TIFS.2010.2045842

[2] J. Fridrich and J. Kodovsky,
Rich Models for Steganalysis of Digital Images,
IEEE Transactions on Information Forensics and Security,
2012.

https://dde.binghamton.edu/kodovsky/pdf/TIFS2012-SRM.pdf

[3] Sealwatch – Steganalysis Library.

https://github.com/uibk-uncover/sealwatch

[4] Binghamton University – Feature Extractors.

https://dde.binghamton.edu/download/feature_extractors/

[5] XGBoost Documentation.

https://xgboost.readthedocs.io/

[6] Scikit-learn – Model Evaluation.

https://scikit-learn.org/stable/modules/model_evaluation.html

[7] Aletheia – Steganalysis Tool.

https://github.com/daniellerch/aletheia

[8] Pytest Documentation.

https://docs.pytest.org/

---

Project: StegaDetect

Module: Image Machine Learning

Responsibility: TV2

Status: Baseline implementation and software testing.
Official dataset evaluation pending.
