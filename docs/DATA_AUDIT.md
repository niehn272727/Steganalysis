# StegaDetect – Dataset Audit Report

## 1. Mục tiêu

Kiểm tra tính nhất quán của metadata, quy trình phân chia dữ liệu, nguy cơ Data Leakage và khả năng sử dụng tập test chung để đánh giá các mô hình.

## 2. Quy chuẩn dữ liệu

- Cover = 0, Stego = 1.
- Group Split: Train/Validation/Test = 70/15/15.
- Random seed: 42.
- Các mẫu cùng group_id không được nằm ở nhiều tập khác nhau.
- Threshold được lựa chọn trên Validation.
- Test chỉ sử dụng để đánh giá, không dùng để điều chỉnh mô hình.

## 3. Thống kê Dataset

| Dataset | Train | Validation | Test | Tổng |
|---|---:|---:|---:|---:|
| Image | 21000 | 4500 | 4500 | 30000 |
| Audio | 14224 | 2984 | 3060 | 20268 |
| Tổng | 35224 | 7484 | 7560 | 50268 |

Tổng số nhóm: 10040.

## 4. Kiểm tra tính toàn vẹn dữ liệu

| Tiêu chí | Kết quả |
|---|---|
| Duplicate sample_id | 0 |
| Missing values trong splits.csv | 0 |
| Metadata và split khớp nhau | 50268/50268 |
| Group mismatch | 0 |
| Group Leakage trong split chung | 0 |
| Train–Validation overlap | 0 |
| Train–Test overlap | 0 |
| Validation–Test overlap | 0 |

Kết luận: PASS đối với các tiêu chí đã kiểm tra.

## 5. Xác minh split của các mô hình

| Mô hình | Số mẫu test | Khớp split chung |
|---|---:|---|
| SPAM + XGBoost | 81 | PASS |
| SRM + XGBoost | 81 | PASS |
| Yedroudj-Net ALL | 4500 | PASS |
| Yedroudj-Net WOW | 3000 | PASS |
| Audio XGBoost Baseline | 3060 | PASS |
| Audio XGBoost Extended | 3060 | PASS |

SPAM và SRM có danh sách Train, Validation và Test giống nhau hoàn toàn.

Kết quả xác minh CNN và Audio dựa trên các file test_predictions.csv hiện có trong repository.

## 6. Common Image Benchmark

File: results/system_benchmark/common_image_test.csv

- Tổng số ảnh: 81.
- Tổng số nhóm: 27.
- Cover: 27.
- WOW: 27.
- S-UNIWARD: 27.
- Missing files: 0.

Tập benchmark được xác định từ giao của các tập test SPAM, SRM và CNN ALL hiện có.

## 7. Class Imbalance

Image có tỷ lệ Cover/Stego là 1:2.

Audio có tỷ lệ Cover/Stego là 1:3.

Do đó, quá trình đánh giá cần kết hợp Accuracy, Balanced Accuracy, Precision, Recall, F1-score, ROC-AUC, Specificity và Confusion Matrix.

## 8. Hạn chế và lưu ý

- Các mô hình có quy mô huấn luyện khác nhau.
- Tập benchmark chung 81 ảnh có quy mô tương đối nhỏ.
- Việc xác minh tập test không chứng minh toàn bộ quá trình huấn luyện không có Data Leakage.
- Cần xác minh checkpoint và cấu hình tương ứng trước khi benchmark cuối cùng.
- CNN đang được huấn luyện lại trên Kaggle; kết quả mới chưa được tích hợp.
- Không điều chỉnh threshold dựa trên tập test.

## 9. Kết luận

Metadata và split chung đáp ứng các tiêu chí nhất quán đã kiểm tra. Tập benchmark chung đã được chuẩn bị để phục vụ quá trình so sánh các mô hình Image. Các kết quả kiểm tra được sử dụng làm minh chứng cho công việc System Integration & Evaluation của TV5.