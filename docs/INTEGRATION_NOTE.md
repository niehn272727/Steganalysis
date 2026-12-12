# STEGADETECT - INTEGRATION NOTE

## 1. Thông tin chung

- Thành viên: TV5 - Nhiên.
- Vai trò: System Integration & Evaluation.
- Branch: feature/system.
- Integration branch: dev.
- Ngày cập nhật: 08/12/2026.

## 2. Kiểm tra mã nguồn

Trước khi tích hợp, thực hiện:

- Đồng bộ mã nguồn từ dev.
- Kiểm tra module của TV1, TV2, TV3 và TV4.
- Kiểm tra interface của từng mô hình.
- Kiểm tra model, checkpoint và config.
- Kiểm tra dependencies.
- Chạy unit test.
- Kiểm tra metadata và data splitting.

## 3. Chuẩn hóa dữ liệu

Image:
- Grayscale 8-bit.
- Kích thước 256x256.
- PGM, PNG, BMP, TIFF.
- Không resize sau khi nhúng.

Audio:
- WAV PCM 16-bit.
- Mono, 16000 Hz.
- Thời lượng 3 giây.

Quy định chung:
- Cover = 0.
- Stego = 1.
- Score trong khoảng [0, 1].
- File tối đa 50 MiB.
- Threshold được xác định trên Validation.
- Không tối ưu threshold trên Test.
- Split theo group_id, tỷ lệ mục tiêu 70/15/15.

## 4. Chuẩn hóa interface

Sử dụng evaluation/interface.py.

Các mô hình trả về Prediction gồm:

- label
- score
- model_name
- elapsed_sec

Quy tắc:

    score >= threshold: Stego
    score < threshold: Cover

Score không mặc nhiên là xác suất đã hiệu chỉnh.

## 5. Tích hợp các mô hình

### 5.1. SPAM + XGBoost

- Module: models/predict_image_ml.py.
- Class: ImageMLDetector.
- Model ID: spam.
- Feature extractor: SPAM-686.
- Model directory: models/image_ml_spam_benchmark/.
- Threshold: 0.534911572933197.
- n_jobs: 2.

### 5.2. SRM + XGBoost

- Module: models/predict_image_ml.py.
- Class: ImageMLDetector.
- Model ID: srm.
- Feature extractor: Full SRM.
- Model directory: models/image_ml_srm_pilot/.
- Threshold: 0.47825324535369873.
- n_jobs: 2.

### 5.3. Yedroudj-Net

- Module: models/predict_image_cnn.py.
- Class: ImageCNNDetector.
- Model ID: cnn.
- Device: CPU.
- Threshold: 0.3107031583786011.

CNN được huấn luyện lại trên Kaggle GPU do
checkpoint ban đầu chưa có trong Codespaces.

Quy trình thực hiện:

1. Chuẩn bị notebook Kaggle.
2. Đồng bộ source code từ dev.
3. Khôi phục dataset Zenodo.
4. Kiểm tra dataset và SRM filters.
5. Huấn luyện Yedroudj-Net với 1000 training groups.
6. Sử dụng cấu hình ALL, 60 epochs, seed 42.
7. Xuất checkpoint và kết quả thành ZIP.
8. Tải ZIP về máy.
9. Upload ZIP lên Codespaces.
10. Xác minh SHA256 và kiểm tra ZIP.
11. Giải nén checkpoint và config.
12. Copy checkpoint vào models/image_cnn/.
13. Kiểm tra load model trên CPU.
14. Kiểm thử inference và giao diện.
15. Benchmark trên 81 mẫu Test chung.
16. Đối chiếu kết quả giữa GPU và CPU.

Kết quả huấn luyện mới:

    results/image_cnn/baseline_all_1000_tv5/

Không ghi đè kết quả cũ của TV3.

### 5.4. Audio XGBoost

- Module: inference/audio_detector.py.
- Class: AudioDetector.
- Model ID: audio.
- Model: models/audio_xgboost.json.
- Config: models/audio_config.json.
- Threshold: 0.32919636368751526.

Audio Baseline được sử dụng trên giao diện.

Audio Extended chỉ được sử dụng để benchmark
và so sánh thực nghiệm.

## 6. Xây dựng Inference Engine

Module: inference/engine.py.

Các chức năng:

- MODEL_REGISTRY: quản lý danh sách mô hình.
- missing_files(): kiểm tra file cần thiết.
- list_models(): cung cấp trạng thái mô hình.
- get_detector(): khởi tạo và cache detector.
- predict_file(): kiểm tra và dự đoán.
- get_threshold(): lấy threshold.

Backend không cần trực tiếp xử lý riêng
từng loại mô hình.

## 7. Kết nối Backend

Module: app.py.

Quy trình xử lý:

1. Nhận file và model_id.
2. Kiểm tra model được lựa chọn.
3. Kiểm tra file mô hình.
4. Kiểm tra định dạng file upload.
5. Chuẩn hóa tên file.
6. Lưu file vào thư mục tạm.
7. Gọi Inference Engine.
8. Nhận Prediction và threshold.
9. Trả kết quả về giao diện.
10. Dọn file tạm.

## 8. Xây dựng Frontend

Các file:

- templates/index.html
- static/css/style.css
- static/js/app.js

Chức năng:

- Upload ảnh hoặc âm thanh.
- Lựa chọn mô hình.
- Hiển thị trạng thái mô hình.
- Kiểm tra file phía client.
- Hiển thị trạng thái đang phân tích.
- Hiển thị Cover hoặc Stego.
- Hiển thị score, threshold và latency.
- Hiển thị thông báo lỗi.

## 9. Luồng xử lý tổng thể

    User
      -> Frontend
      -> Flask Backend
      -> Inference Engine
      -> Input Validation
      -> Selected Detector
      -> Prediction
      -> Flask Backend
      -> Frontend
      -> Result

## 10. Kết quả kiểm thử

| Hạng mục | Kết quả |
|---|---|
| Model Integration | 4/4 |
| Full Regression Test | 238/238 PASS |
| System Integration Test | 23/23 PASS |
| Manual UI Testing | 14/14 PASS |
| Exception Testing | 9/9 PASS |
| Prediction Consistency | 6363/6363 PASS |
| CNN GPU/CPU Consistency | 81/81 PASS |
| Dependency Check | PASS |

Exception Testing được thực hiện trước khi
bổ sung checkpoint CNN.

Manual UI Testing xác nhận chức năng xử lý,
không đồng nghĩa với Accuracy 100%.

## 11. Benchmark

Image Common Test Set: 81 mẫu.

| Model | Accuracy | F1 | ROC-AUC | Balanced Accuracy |
|---|---:|---:|---:|---:|
| SPAM | 66.67% | 78.74% | 63.58% | 53.70% |
| SRM | 74.07% | 83.72% | 74.35% | 61.11% |
| CNN | 82.72% | 88.52% | 87.65% | 74.07% |

Audio Common Test Set: 3060 mẫu.

| Model | Accuracy | F1 | ROC-AUC | Balanced Accuracy |
|---|---:|---:|---:|---:|
| Baseline | 74.41% | 85.04% | 51.36% | 51.83% |
| Extended | 72.12% | 83.44% | 51.14% | 50.61% |

Tổng cộng 6363 lượt dự đoán benchmark.

CNN có kết quả tốt nhất trên tập ảnh chung,
nhưng vẫn có tỷ lệ cảnh báo nhầm cao.

Audio ROC-AUC gần mức phân loại ngẫu nhiên.

Không so sánh trực tiếp Image và Audio như
hai mô hình trên cùng một tập dữ liệu.

## 12. Minh chứng thực nghiệm

CNN training results:

    results/image_cnn/baseline_all_1000_tv5/

CNN system benchmark:

    results/system_benchmark/cnn/20261208T060849601192Z/

Final system report:

    results/system_benchmark/report/20261208T061153020437Z/

Báo cáo gồm 6 file dữ liệu và tài liệu,
10 biểu đồ trong thư mục figures/.

## 13. Hướng dẫn chuẩn bị checkpoint CNN

Nhận file CNN_baseline_all_1000.zip từ TV5
qua nguồn chia sẻ đáng tin cậy của nhóm.

SHA256 của ZIP:

    341431e22f575413e67c50da092eaa3fd2b1022680a58beaafcfcc88b12f28a2

Kiểm tra SHA256 trước khi giải nén.

Hai file cần thiết:

    models/image_cnn/best_model.pth
    models/image_cnn/yedroudj_config.json

Lấy hai file từ thư mục trong ZIP:

    checkpoints/baseline_all_1000/

Checkpoint và config phải thuộc cùng một
lần huấn luyện.

Không ghi đè checkpoint khác khi chưa
kiểm tra nguồn gốc và phiên bản.

Checkpoint .pth không được commit trực tiếp
do quy định .gitignore.

Sau khi chuẩn bị checkpoint, kiểm tra:

    python -c "from inference.engine import get_detector; print(get_detector('cnn').name)"

Nếu thiếu checkpoint, giao diện sẽ vô hiệu hóa CNN.

## 14. Hướng dẫn chạy hệ thống

Sau khi Pull Request được merge vào dev:

    git checkout dev
    git pull origin dev

Chuẩn bị môi trường Python tương thích:

    python -m pip install -r requirements-system.txt
    python -m pip check

Việc cài đặt trên môi trường sạch chưa
được kiểm chứng.

Chuẩn bị checkpoint theo mục 13.

Chuẩn bị dataset theo docs/DATA_GUIDE.md
nếu cần chạy benchmark.

Kiểm tra mô hình:

    python -c "from inference.engine import list_models; print(list_models())"

Chạy ứng dụng:

    python app.py

Truy cập:

    http://127.0.0.1:5000

Trong Codespaces, mở Ports và forwarded port 5000.
Giữ port ở chế độ Private khi phát triển.

Kiểm thử:

    python -m pytest tests/test_system_integration.py -v
    python -m pytest -q

## 15. Hạn chế và hướng phát triển

- Chưa kiểm chứng cài đặt trên môi trường sạch.
- Checkpoint CNN cần được chia sẻ riêng.
- Tập benchmark ảnh chung còn nhỏ.
- Tỷ lệ False Positive còn cao.
- Audio ROC-AUC còn thấp.
- Thời gian inference phụ thuộc phần cứng.
- Chưa xác định đầy đủ nguyên nhân biến động
  latency của SPAM.
- Chưa triển khai production server.
- Cần đánh giá khả năng tổng quát hóa.

## 16. Trạng thái bàn giao

- Kiểm tra code: Completed.
- Tích hợp model: Completed on Codespaces.
- Backend: Completed.
- Frontend: Completed.
- Benchmark: Completed.
- Final Regression Test: PASS.
- Integration Note: Completed.
- Checkpoint distribution: Pending.
- Clean environment verification: Pending.
- Final Pull Request: Pending.

---

## 17. Tích hợp Image ML Optimization V3

### 17.1. Mục tiêu

- Tích hợp các cấu hình cải tiến Image ML.
- Giảm ảnh hưởng của mất cân bằng lớp Cover/Stego.
- Giữ nguyên mô hình và kết quả Baseline V2.
- Bổ sung giao diện so sánh thực nghiệm.

### 17.2. Các bước tích hợp

1. Kiểm tra branch feature/image-ml-optimization.
2. Kiểm tra mã nguồn, model, config và kết quả E0-E5.
3. Kiểm tra xung đột và merge vào feature/system-v3.
4. Kiểm thử 12 cấu hình SPAM và SRM.
5. Đối chiếu Validation/Test và kiểm tra group leakage.
6. Chọn cấu hình theo Validation Balanced Accuracy.
7. Bổ sung model vào Unified Inference Engine.
8. Đồng bộ threshold và tên mô hình hiển thị.
9. Tạo module inference/optimization_view.py.
10. Kết nối dữ liệu Benchmark với Flask.
11. Tạo templates/optimization.html.
12. Tích hợp bảng so sánh và sáu biểu đồ thực nghiệm.
13. Kiểm tra giao diện và upload ảnh.
14. Đối chiếu kết quả inference với predictions.csv.
15. Bổ sung regression test và chạy toàn bộ test.

### 17.3. Cấu hình triển khai

| Model ID | Configuration | Threshold |
|---|---|---:|
| spam_optimized | E5_balanced_ba | 0.5391827821731567 |
| srm_optimized | E3_baseline_ba | 0.6550536155700684 |

SPAM E5 sử dụng dữ liệu Train cân bằng và chọn
threshold theo Balanced Accuracy.

SRM E3 giữ phương pháp huấn luyện baseline và
chọn threshold theo Balanced Accuracy.

Hai cấu hình được chọn dựa trên Validation,
không lựa chọn dựa trên kết quả Test.

### 17.4. Kết quả thực nghiệm

| Model | Baseline BA | Optimized BA |
|---|---:|---:|
| SPAM | 53.70% | 61.11% |
| SRM | 61.11% | 67.59% |

SPAM tăng 7.41 điểm phần trăm Balanced Accuracy.

SRM tăng 6.48 điểm phần trăm Balanced Accuracy.

Cả hai cấu hình giảm cảnh báo nhầm Cover,
nhưng Recall giảm và số mẫu Stego bị bỏ sót tăng.

### 17.5. Kiểm thử và nghiệm thu

- 12/12 cấu hình thực nghiệm được kiểm tra.
- 972/972 lượt dự đoán khớp nhãn đã lưu.
- Sai lệch score tối đa: 2.97e-8.
- SPAM Optimized qua Engine: 81/81 khớp.
- SRM Optimized qua Engine: 81/81 khớp.
- System Integration Test: 23/23.
- V3 Regression Test: 26/26.
- Full Project Test: 288/288.
- Thời gian Full Test: 31.09 giây.
- Kiểm tra dependencies: PASS.
- Git diff check: PASS.
- Kiểm tra tải 16 biểu đồ: PASS.

Tỷ lệ khớp kết quả inference không phải Accuracy
của mô hình trên nhãn thực tế.

### 17.6. Các file tích hợp chính

- inference/engine.py
- inference/optimization_view.py
- app.py
- templates/index.html
- templates/benchmark.html
- templates/optimization.html
- static/css/style.css
- tests/test_system_integration.py
- tests/test_system_v3.py

### 17.7. Giới hạn

- Kết quả Image ML thuộc thực nghiệm pilot.
- Validation gồm 96 mẫu, Test gồm 81 mẫu.
- Chưa đánh giá khả năng tổng quát trên dữ liệu ngoài.
- CNN và Audio vẫn sử dụng cấu hình Baseline V2.
- Không diễn giải Stego Score là tỷ lệ dữ liệu ẩn.
- Cần kiểm tra khả năng tái lập trên môi trường mới.

## 18. Kiem tra kha nang tai trien khai System V3

### 18.1. Phan phoi model

- Commit checkpoint CNN: af62b4e.
- Checkpoint size: 1796533 bytes.
- Model artifacts: 12/12 available.
- Model Registry: 6/6 available.
- CNN SHA256 verification: PASS.

### 18.2. Clean Clone Verification

Clone branch feature/system-v3 sang thu muc doc lap:

    /workspaces/Steganalysis-clean-test

Ket qua:

- Model Loading: 6/6 PASS.
- Full Test Suite: 288/288 PASS.
- Runtime: 27.57 seconds.
- Dependency Check: PASS.
- Flask Homepage: HTTP 200.
- Baseline V2 Dashboard: PASS.
- Optimization V3 Dashboard: PASS.

### 18.3. Dependency Resolution

Kiem tra bang lenh:

    python -m pip install --dry-run --ignore-installed -r requirements-system.txt

Ket qua: PASS.

Qua trinh phan giai dependencies thanh cong.
Chua cai dat lai toan bo thu vien do gioi han dung luong.

### 18.4. Gioi han

Clean Clone su dung moi truong Python 3.14.2 hien co.
Chua xac minh fresh installation tren moi truong doc lap.
Khong dong nhat ket qua kiem thu voi Accuracy cua model.
CNN va Audio cai tien se duoc tich hop khi san sang.

## 19. Dong bo bieu do voi cau hinh trien khai V3

### 19.1. Van de phat hien

- Bieu do goc cua TV2 so sanh E0 va E5 cho ca SPAM va SRM.
- System V3 trien khai SPAM E5 va SRM E3.
- Cau hinh duoc chon dua tren Validation Balanced Accuracy.

### 19.2. Giai phap

- Tao module benchmarks/deployment_figures.py.
- Doc so lieu truc tiep tu experiment_summary.csv.
- Tao deployment_before_after.png.
- Tao deployment_confusion_matrix.png.
- Cap nhat inference/optimization_view.py.
- Giu nguyen bieu do va ket qua goc cua TV2.
- Khong thay doi model, threshold hoac du lieu.

### 19.3. Ket qua

- SPAM E0 -> E5: BA 53.70% -> 61.11%.
- SRM E0 -> E3: BA 61.11% -> 67.59%.
- Confusion Matrix khop cau hinh trien khai.
- Dashboard hien thi du 6 bieu do.
- Bon bieu do con lai the hien toan bo E0-E5.
- Full Regression Test: 288/288 PASS.
- Runtime: 31.55 seconds.
- Dependency Check: PASS.
- Git Diff Check: PASS.

### 19.4. Tai tao bieu do

    python -m benchmarks.deployment_figures

## 20. External Audio Evaluation - Cover Pilot

### 20.1. Dataset
- Source: LibriSpeech test-clean.
- Total source files: 2620 FLAC.
- External speakers: 40.
- Overlapping speakers with dev-clean: 0.
- Available 3-second segments: 5135.
- Selected Cover samples: 50.
- Random seed: 42.
- Input: WAV PCM 16-bit, mono, 16 kHz, 3 seconds.

### 20.2. Evaluation protocol
- Model: Audio XGBoost baseline.
- Original threshold: 0.32919636368751526.
- No retraining or threshold adjustment.
- Input validation: 50/50 PASS.
- Prediction consistency: 50/50 PASS.

### 20.3. Results
- True Negative: 4.
- False Positive: 46.
- Specificity: 8%.
- False Positive Rate: 92%.
- Internal V2 FPR: 93.33%.

### 20.4. Limitations
- High false positive rate persists on external Cover samples.
- Speaker independence has been verified.
- Both datasets belong to LibriSpeech.
- External Stego samples are pending.
- Binary classification evaluation is incomplete.
- Accuracy, Recall, F1 and ROC-AUC for the full
  external dataset have not been established.

### 20.5. Evidence
- results/external_benchmark/audio_cover/metrics.csv
- results/external_benchmark/audio_cover/predictions.csv
