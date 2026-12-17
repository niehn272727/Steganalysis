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

## 21. External Image Cover Benchmark and Dashboard

### 21.1. Muc tieu

- Danh gia kha nang nhan dien Cover tren du lieu ben ngoai.
- Kiem tra kha nang giam canh bao nham sau toi uu Image ML.
- Giu nguyen model va threshold da chon tren Validation.
- Tich hop ket qua External Image va Audio vao Dashboard V3.

### 21.2. Kiem tra du lieu noi bo

- Tong so anh Cover noi bo: 10000.
- So fingerprint SHA256 pixel duy nhat: 9996.
- So nhom anh trung lap: 4.
- So ban ghi thuoc cac nhom trung lap: 8.
- Khong phat hien nhom trung lap xuyen Train/Val/Test.
- Khong thay doi dataset va split hien tai.

### 21.3. Chuan bi External Image

- Dataset: BOWS2.
- Nguon: http://dud.inf.tu-dresden.de/~westfeld/rsp/bows2-1g.tar.gz
- Kiem tra archive va giai nen thanh cong.
- Tong so anh PGM doc duoc: 1001.
- Dinh dang goc: grayscale 8-bit, 512x512.
- So loi doc anh: 0.
- Kiem tra fingerprint voi Cover noi bo bang 4 resize methods:
  BILINEAR, BICUBIC, LANCZOS va BOX.
- Tong so phep so sanh fingerprint: 4004.
- Khong phat hien fingerprint trung khop.
- Chon 50 anh Cover voi random seed 42.
- Resize BICUBIC xuong 256x256.
- Metadata: data/external/metadata/image_cover.csv.
- Validate input: 50/50 PASS.

### 21.4. Quy trinh tich hop

1. Kiem tra tai nguyen va nguon dataset.
2. Tao fingerprint cho anh Cover noi bo.
3. Audit duplicate va cross-split leakage.
4. Tai, giai nen va kiem tra BOWS2.
5. Kiem tra fingerprint Internal va External.
6. Chon 50 anh Cover va tao metadata.
7. Validate input theo chuan inference.
8. Kiem tra kha nang load 5 model anh.
9. Chay inference tren cung 50 anh Cover.
10. Luu predictions va metrics.
11. Audit 250 du doan va 5 bang metrics.
12. Tao 4 bieu do External Benchmark.
13. Tao module inference/external_view.py.
14. Tao template templates/external.html.
15. Ket noi context processor va figure routes trong Flask.
16. Include section 07 vao templates/index.html.
17. Bo sung CSS cho bo cuc bieu do 2x2.
18. Kiem tra giao dien va regression test.

### 21.5. Ket qua External Image Cover

| Model | Samples | TN | FP | Specificity | FPR |
|---|---:|---:|---:|---:|---:|
| SPAM E0 | 50 | 1 | 49 | 2% | 98% |
| SRM E0 | 50 | 0 | 50 | 0% | 100% |
| Yedroudj-Net | 50 | 7 | 43 | 14% | 86% |
| SPAM E5 | 50 | 30 | 20 | 60% | 40% |
| SRM E3 | 50 | 17 | 33 | 34% | 66% |

- SPAM E5 giam FPR 58 diem phan tram.
- SPAM E5 giam 29 canh bao nham.
- SRM E3 giam FPR 34 diem phan tram.
- SRM E3 giam 17 canh bao nham.
- Prediction consistency: 250/250 PASS.
- Common test samples: 50/50 PASS.
- Metrics consistency: 5/5 PASS.

### 21.6. External Audio Cover

- Dataset: LibriSpeech test-clean.
- So mau Cover: 50.
- So nguoi noi: 40.
- Khong phat hien speaker ID trung voi dev-clean.
- TN: 4.
- FP: 46.
- Specificity: 8%.
- External FPR: 92%.
- Internal FPR: 93.33%.
- Audio baseline van co ty le canh bao nham cao.

### 21.7. Dashboard External Evaluation

- Bo sung section 07: Danh gia du lieu ben ngoai.
- External Image Cover: 50 mau.
- External Audio Cover: 50 mau.
- Tong so luot du doan: 300.
- Hien thi TN, FP, Specificity, FPR va Threshold.
- Hien thi Mean va P95 inference time cho Image.
- So sanh Baseline va Optimized.
- So sanh Internal va External Audio.
- Doc metrics truc tiep tu CSV.
- Hien thi 4 bieu do theo bo cuc 2x2.
- Giu nguyen Baseline V2 va Optimization V3.

### 21.8. Kiem thu

- External View: PASS.
- Homepage: HTTP 200.
- External figure routes: 4/4 HTTP 200.
- Invalid figure routes: HTTP 404.
- Desktop visual inspection: PASS.
- External tests: 27/27 PASS (0.49s).
- Full regression tests: 315/315 PASS (28.71s).
- Python environment: 3.14.2.

### 21.9. File minh chung

- benchmarks/external_figures.py
- inference/external_view.py
- templates/external.html
- tests/test_external_view.py
- results/external_benchmark/data_audit/
- results/external_benchmark/image_cover/metrics.csv
- results/external_benchmark/image_cover/predictions.csv
- results/external_benchmark/audio_cover/metrics.csv
- results/external_benchmark/audio_cover/predictions.csv
- results/external_benchmark/figures/

### 21.10. Han che va huong phat trien

- Day la Cover-only pilot benchmark.
- Chua co External Stego cho Image va Audio.
- Chua danh gia day du Recall, F1, Balanced Accuracy va ROC-AUC.
- Exact fingerprint khong chung minh tinh doc lap hoan toan.
- Chua kiem tra near-duplicate va nguon goc anh day du.
- Resize co the lam thay doi phan bo dac trung.
- Hai tap Audio deu thuoc LibriSpeech.
- FPR cua cac model van con cao.
- Khong ket luan model da san sang trien khai thuc te.
- Can bo sung External Stego va mo rong kich thuoc mau.
- Can lap lai benchmark de xac nhan do on dinh cua latency.
- Chua kiem tra giao dien tren thiet bi di dong.

## 22. Final Integration - Audio Stage 3

### 22.1. Merge and code review

- Branch: feature/system-final.
- Audio merge commit: fba4339.
- Merge completed without conflicts.
- Reviewed AudioDetector, model configuration,
  experiment results and verification script.
- Audio optimization unit tests: 12/12 PASS.

### 22.2. Model integration

- Preserved the original Audio XGBoost baseline.
- Added audio_optimized to the Unified Inference Engine.
- Selected experiment: E4_weighted_ba.
- Selection criterion: validation balanced accuracy.
- Training samples: 14224.
- Validation samples: 2984.
- Test samples: 3060.
- Scale pos weight: 0.3333333333333333.
- Classification threshold: 0.5009183883666992.
- Both audio configurations use 32 features.
- Model registry: 7 available configurations.
- No model retraining or threshold adjustment.

### 22.3. Evaluation results

| Metric | Audio baseline E1 | Audio E4 |
|---|---:|---:|
| Accuracy | 74.41% | 53.30% |
| Precision | 75.71% | 75.87% |
| Recall | 96.99% | 55.34% |
| F1-score | 85.04% | 64.00% |
| Specificity | 6.67% | 47.19% |
| Balanced Accuracy | 51.83% | 51.26% |
| False Positive Rate | 93.33% | 52.81% |
| ROC-AUC | 0.5136 | 0.5136 |

E4 reduces false positives by 310 samples and
40.52 percentage points in FPR.

However, recall decreases by 41.66 percentage
points and test balanced accuracy decreases
by approximately 0.57 percentage points.

Both configurations are preserved for comparison.
E4 is not considered universally superior.

### 22.4. Independent inference verification

- Verification through Unified Inference Engine.
- Official test samples: 3060.
- Missing files: 0.
- Score matches: 3060/3060.
- Label matches: 3060/3060.
- Score tolerance: 1e-6.
- Maximum score difference: 6.968078614111306e-08.
- Mean inference time: 17.09 ms.
- P95 inference time: 27.98 ms.
- Total verification time: 81.16 seconds.
- Status: PASS.

Prediction consistency is not classification accuracy.

### 22.5. Regression testing

- Updated two existing registry tests.
- Added five Audio E4 integration tests.
- Targeted tests: 40/40 PASS.
- Full regression tests: 337/337 PASS.
- Regression duration: 30.32 seconds.
- Dependency check: PASS.
- Git diff check: PASS.

### 22.6. Evidence

- inference/engine.py
- benchmarks/verify_audio_final.py
- tests/test_audio_final.py
- tests/test_system_integration.py
- models/audio_optimization/E4_weighted_ba/
- results/tables/audio/optimization/
- results/final_integration/audio/summary.json
- results/final_integration/audio/inference_consistency.csv

### 22.7. Remaining work

- Update the final dashboard for Audio E4.
- Evaluate Audio E4 on external samples.
- Include Audio E4 in the final system benchmark.
- Update Chapter 5 with final evaluation results.
- Improve audio discrimination beyond near-random AUC.

---

## 23. Stage 3 - Full Image ML Integration

### 23.1. Kiểm tra sản phẩm bàn giao

- Kiểm tra mã nguồn, checkpoint, config và kết quả thực nghiệm của TV2.
- Full SPAM có 6 thực nghiệm E0-E5.
- Full SRM có 4 thực nghiệm E0-E3.
- Sản phẩm TV2 đã được merge vào main trước khi tích hợp.
- Không merge lại hoặc huấn luyện lại mô hình.

### 23.2. Lựa chọn cấu hình triển khai

Lựa chọn dựa trên Validation Balanced Accuracy,
không lựa chọn dựa trên kết quả tập Test.

| Model | Configuration | Features | Threshold |
|---|---|---:|---:|
| SPAM Full | E3_baseline_ba | 686 | 0.6686973571777344 |
| SRM Full | E3_baseline_ba | 34671 | 0.6683765053749084 |

- SPAM E3 có Validation BA đạt 65.65%.
- SRM E3 có Validation BA đạt 75.08%.
- SRM E3 tái sử dụng checkpoint E0 và config E3.
- Không sao chép checkpoint hoặc thay đổi trọng số.

### 23.3. Quy trình tích hợp

1. Kiểm tra constructor của ImageMLDetector.
2. Bổ sung tham số model_path và config_path.
3. Giữ tương thích với các mô hình Pilot.
4. Bổ sung spam_full và srm_full vào MODEL_REGISTRY.
5. Cập nhật detector cache từ 7 lên 9.
6. Kết nối checkpoint và config tương ứng.
7. Kiểm tra feature dimension và best iteration.
8. Kiểm tra threshold của từng mô hình.
9. Kiểm tra khả năng load model.
10. Xác minh dự đoán thông qua predict_file.

Kết quả: 9/9 cấu hình Available, không thiếu file.

### 23.4. Xác minh dữ liệu kiểm thử

Kết hợp splits.csv và image_metadata.csv theo
sample_id và group_id để xây dựng tập Test chính thức.

- Test samples: 4500.
- Group IDs: 1500.
- Cover: 1500.
- Stego: 3000.
- Duplicate sample IDs: 0.
- Missing files: 0.
- Sample ID consistency: PASS.
- Group ID consistency: PASS.
- Label consistency: PASS.
- File path consistency: PASS.

SPAM Full và SRM Full sử dụng cùng tập Test chính thức.

### 23.5. Kết quả thực nghiệm của TV2

| Metric | SPAM Full E0 | SPAM Full E3 | SRM Full E0 | SRM Full E3 |
|---|---:|---:|---:|---:|
| Balanced Accuracy (%) | 60.07 | 64.87 | 72.33 | 75.25 |
| FPR (%) | 77.87 | 37.27 | 50.13 | 27.73 |
| Recall (%) | 98.00 | 67.00 | 94.80 | 78.23 |

SPAM E3 tăng Balanced Accuracy khoảng 4.80 điểm
phần trăm và giảm FPR 40.60 điểm phần trăm.

SRM E3 tăng Balanced Accuracy khoảng 2.92 điểm
phần trăm và giảm FPR 22.40 điểm phần trăm.

Việc giảm cảnh báo nhầm đi kèm sự suy giảm Recall.
Do đó, không kết luận mô hình tối ưu tốt hơn trên
mọi chỉ số đánh giá.

### 23.6. Independent Inference Consistency

TV5 thực hiện xác minh độc lập thông qua Unified
Inference Engine trên toàn bộ 4500 mẫu Test của
mỗi mô hình.

| Metric | SPAM Full E3 | SRM Full E3 |
|---|---:|---:|
| Total samples | 4500 | 4500 |
| Score matches | 4500 | 4500 |
| Label matches | 4500 | 4500 |
| Max score difference | 2.979812618875144e-08 | 2.979812618875144e-08 |
| Mean inference (ms) | 2.12 | 60.36 |
| Median inference (ms) | 1.66 | 57.12 |
| P95 inference (ms) | 4.23 | 78.55 |
| Total time (s) | 166.03 | 279.89 |
| Status | PASS | PASS |

- Score tolerance: 1e-6.
- Total verified predictions: 9000/9000.
- Score consistency: 100%.
- Label consistency: 100%.

Consistency không đồng nghĩa với Accuracy 100%.
Inference latency được ghi nhận từ Detector,
không phải độ trễ end-to-end của toàn hệ thống.

### 23.7. Unit Test và Regression Test

- Full Image ML Unit Test: 11/11 PASS.
- Targeted Integration Test: 39/39 PASS.
- Full Regression Test: 348/348 PASS.
- Regression execution time: 33.42 seconds.
- pip check: No broken requirements found.
- git diff --check: PASS.

Cập nhật các test kiểm tra Model Registry từ
7 lên 9 cấu hình, giữ nguyên các test trước đó.

### 23.8. Minh chứng và mã nguồn

- models/predict_image_ml.py
- inference/engine.py
- benchmarks/verify_image_ml_final.py
- tests/test_image_ml_final.py
- tests/test_system_integration.py
- results/final_integration/image_ml/spam_full/summary.json
- results/final_integration/image_ml/spam_full/inference_consistency.csv
- results/final_integration/image_ml/srm_full/summary.json
- results/final_integration/image_ml/srm_full/inference_consistency.csv

### 23.9. Trạng thái và công việc tiếp theo

Full Image ML Integration: PASS.

Giữ nguyên các cấu hình Pilot để phục vụ đối sánh.
Tiếp tục tích hợp CNN Optimization, cập nhật
External Benchmark, giao diện, Final Benchmark
và báo cáo tổng hợp.

## 24. Stage 3 External Cover Benchmark

### 24.1. Objective

Extend the existing External Cover Pilot benchmark to the
selected Stage 3 models while preserving the original
benchmark results and figures.

The external evaluation measures false alarms on unseen
Cover samples using fixed validation-selected thresholds.

### 24.2. Dataset verification

Image dataset:

- Source: BOWS2.
- Samples: 50 Cover images.
- Groups: 50.
- Format: 8-bit grayscale PGM.
- Resolution: 256 x 256.
- Resize method: BICUBIC.
- Unique pixel hashes: 50.
- Metadata and pixel hash verification: PASS.

Audio dataset:

- Source: LibriSpeech test-clean.
- Samples: 50 Cover audio files.
- Speaker groups: 40.
- Format: WAV PCM 16-bit.
- Channels: Mono.
- Sample rate: 16000 Hz.
- Duration: 3 seconds.
- Metadata and audio format verification: PASS.

All 100 external Cover files passed input verification.

### 24.3. Integration procedure

1. Inspect the existing external datasets and pilot results.
2. Verify metadata, sample IDs, labels and file paths.
3. Verify image dimensions, pixel hashes and audio format.
4. Inspect the unified inference engine.
5. Create benchmarks/external_benchmark_final.py.
6. Load each model through get_detector().
7. Obtain the fixed threshold through get_threshold().
8. Perform one warm-up prediction before timing.
9. Run inference through predict_file().
10. Save per-sample predictions and model-level metrics.
11. Independently verify the saved prediction records.
12. Aggregate pilot and final benchmark results.
13. Generate and validate five final benchmark figures.
14. Execute regression tests and dependency checks.

No model retraining or threshold adjustment was performed
using the external dataset.

### 24.4. Benchmark commands

```bash
python -m benchmarks.external_benchmark_final --model spam_full
python -m benchmarks.external_benchmark_final --model srm_full
python -m benchmarks.external_benchmark_final --model audio_optimized
python -m benchmarks.external_report_final
python -m benchmarks.external_figures_final
```

### 24.5. External Image Cover results

All models were evaluated on 50 BOWS2 Cover samples.

| Model | TN | FP | Specificity | FPR |
|---|---:|---:|---:|---:|
| SPAM Baseline | 1 | 49 | 2% | 98% |
| SPAM Pilot E5 | 30 | 20 | 60% | 40% |
| SPAM Full E3 | 16 | 34 | 32% | 68% |
| SRM Baseline | 0 | 50 | 0% | 100% |
| SRM Pilot E3 | 17 | 33 | 34% | 66% |
| SRM Full E3 | 18 | 32 | 36% | 64% |
| CNN Baseline | 7 | 43 | 14% | 86% |
| CNN Full E1 | Pending | Pending | Pending | Pending |

SPAM Full E3 reduced FPR by 30 percentage points
compared with the baseline, corresponding to 15 fewer
false positives.

However, SPAM Full E3 produced more false positives
than SPAM Pilot E5 on this external Cover dataset.

SRM Full E3 reduced FPR by 36 percentage points
compared with the baseline, corresponding to 18 fewer
false positives.

A larger training dataset does not necessarily guarantee
better generalization to an external data distribution.

### 24.6. External Audio Cover results

| Model | TN | FP | Specificity | FPR |
|---|---:|---:|---:|---:|
| Audio Baseline | 4 | 46 | 8% | 92% |
| Audio E4 | 22 | 28 | 44% | 56% |

Audio E4 reduced FPR by 36 percentage points,
corresponding to 18 fewer false positives.

Although the optimized configuration reduced false
alarms, its external FPR remained relatively high.

### 24.7. Fixed deployment thresholds

| Model | Threshold |
|---|---:|
| SPAM Full E3 | 0.6686973571777344 |
| SRM Full E3 | 0.6683765053749084 |
| Audio E4 | 0.5009183883666992 |

Thresholds were obtained directly from the deployed
detectors and were not selected using external samples.

### 24.8. Inference latency

| Model | Mean (ms) | Median (ms) | P95 (ms) |
|---|---:|---:|---:|
| SPAM Full E3 | 2.74 | 1.93 | 4.71 |
| SRM Full E3 | 67.12 | 63.25 | 87.32 |
| Audio E4 | 27.97 | 23.70 | 45.46 |

Timing was measured around predict_file(), including
input validation and detector inference.

Model loading and the initial warm-up prediction were
excluded from per-sample latency measurements.

SPAM was approximately 24.5 times faster than SRM
in this benchmark run.

These measurements do not include browser upload,
network latency or frontend rendering.

### 24.9. Saved artifacts

Scripts:

- benchmarks/external_benchmark_final.py
- benchmarks/external_report_final.py
- benchmarks/external_figures_final.py
- tests/test_external_final.py

Output directory:

results/final_integration/external/

Per-model artifacts:

- predictions.csv
- metrics.csv
- summary.json

Combined artifacts:

- all_metrics.csv
- image_metrics.csv
- audio_metrics.csv
- comparison.csv
- summary.json

Figures:

- image_cover_comparison.png
- image_cover_confusion.png
- fpr_reduction.png
- audio_cover_comparison.png
- final_inference_time.png

The original results/external_benchmark directory
was preserved.

### 24.10. Verification results

- External input verification: 100/100 PASS.
- New prediction consistency audit: 150/150 PASS.
- Metadata consistency: PASS.
- Threshold consistency: PASS.
- Metrics consistency: PASS.
- Latency consistency: PASS.
- PNG file integrity: 5/5 PASS.
- External Final regression tests: 17/17 PASS.
- Full system regression tests: 365/365 PASS.
- Full test execution time: 41.47 seconds.
- Dependency check: PASS.

### 24.11. Current benchmark status

- Unique external samples: 100.
- Image Cover samples: 50.
- Audio Cover samples: 50.
- Evaluated configurations: 9.
- Historical pilot predictions: 300.
- New final predictions: 150.
- Total aggregated predictions: 450.
- Pending model: cnn_full.
- External Stego available: No.
- Status: PARTIAL.

### 24.12. Limitations and pending work

The current external evaluation contains Cover samples
only. Therefore, it supports evaluation of specificity,
false positive rate and inference latency.

Recall, F1-score, Balanced Accuracy and ROC-AUC cannot
be meaningfully evaluated on this Cover-only dataset.

The reported FPR improvements do not establish improved
overall steganalysis performance.

Historical pilot results and new final results were
collected in separate benchmark runs. Latency comparisons
across these runs require caution.

CNN Full E1 remains pending until its corresponding
Stage 3 checkpoint is provided by TV3.

External Stego samples remain pending dataset preparation
and verification.

The regression tests verify saved benchmark artifacts
and their consistency, not overall model accuracy.

PNG validation confirms file integrity but does not
replace visual inspection of chart layouts.

The final external report can be regenerated after the
remaining CNN configuration has been integrated.

## 25. Tích hợp và hoàn thiện giao diện Final UI

### 25.1. Mục tiêu

Hoàn thiện giao diện StegaDetect nhằm tích hợp thống nhất
các mô hình phát hiện ẩn mã, kết quả thực nghiệm Stage 3,
kết quả đánh giá dữ liệu bên ngoài và chức năng phân tích
ảnh, âm thanh trên cùng một nền tảng.

### 25.2. Các thành phần đã triển khai

Giao diện được tổ chức thành 9 khu vực:

1. Phân tích dữ liệu.
2. Kết quả phân tích.
3. Trạng thái mô hình.
4. Quy trình xử lý.
5. Đánh giá hiệu suất mô hình Baseline.
6. Tối ưu mô hình Image ML.
7. Đánh giá dữ liệu bên ngoài Pilot.
8. Đánh giá mô hình Stage 3.
9. External Benchmark Final.

Các kết quả thực nghiệm của những giai đoạn trước được
giữ nguyên để phục vụ đối chiếu và so sánh.

### 25.3. Phân nhóm mô hình

Danh sách mô hình được tổ chức thành ba nhóm:

- Baseline Models.
- Pilot Optimization.
- Stage 3 - Full Dataset.

Hệ thống hiện có 9 cấu hình mô hình trong danh sách
đăng ký, đồng thời hiển thị trạng thái của CNN Full E1
đang chờ bổ sung checkpoint.

Không sử dụng checkpoint Baseline thay thế cho
checkpoint CNN Full E1.

### 25.4. Dashboard Stage 3

Module inference/stage3_view.py thực hiện đọc,
chuẩn hóa và tổng hợp kết quả thực nghiệm.

Dashboard trình bày:

- Accuracy, Precision, Recall, F1-score và ROC-AUC.
- Balanced Accuracy, Specificity, FPR và FNR.
- Ngưỡng phân loại của từng mô hình.
- Confusion Matrix.
- Kết quả kiểm tra tính nhất quán của inference.
- Trạng thái tích hợp và các hạn chế.

Quy mô tập Test:

- Image: 4.500 mẫu.
- Audio: 3.060 mẫu.

Ba mô hình Stage 3 đã được tích hợp và xác minh:

- SPAM-686 + XGBoost Full E3: 4.500 dự đoán.
- Full SRM + XGBoost Full E3: 4.500 dự đoán.
- Audio XGBoost E4 Optimized: 3.060 dự đoán.

Tổng cộng 12.060 dự đoán đã được kiểm tra tính
nhất quán với kết quả thực nghiệm chính thức.

CNN Full E1 hiện chỉ hiển thị kết quả nghiên cứu,
chưa được xác minh inference trong hệ thống.

### 25.5. External Benchmark Final

Module inference/external_final_view.py tổng hợp
kết quả đánh giá dữ liệu bên ngoài.

Quy mô đánh giá:

- 50 ảnh Cover từ BOWS2.
- 50 mẫu âm thanh Cover từ LibriSpeech test-clean.
- 100 mẫu dữ liệu phân biệt.
- 9 cấu hình mô hình.
- 450 lượt dự đoán.

Giao diện tích hợp 5 biểu đồ:

- image_cover_comparison.png
- image_cover_confusion.png
- audio_cover_comparison.png
- fpr_reduction.png
- final_inference_time.png

Do dữ liệu bên ngoài hiện chỉ gồm Cover, kết quả
được sử dụng để đánh giá cảnh báo nhầm, Specificity,
FPR và thời gian inference.

Không sử dụng kết quả Cover-only để kết luận về
Recall, F1-score, Balanced Accuracy hoặc ROC-AUC
trên dữ liệu bên ngoài.

Trạng thái External Benchmark Final: PARTIAL,
do chưa tích hợp CNN Full E1 và chưa có External Stego.

### 25.6. Cải tiến giao diện

- Thu gọn bố cục các khu vực từ 01 đến 09.
- Đồng bộ kích thước tiêu đề, thẻ thống kê và bảng.
- Giảm khoảng trắng và padding không cần thiết.
- Sắp xếp thông tin ảnh bên cạnh ảnh xem trước.
- Tích hợp xem trước ảnh, waveform và trình phát audio.
- Hiển thị điểm dự đoán và ngưỡng phân loại.
- Phân biệt kết quả Cover và Stego.
- Bổ sung CSS responsive cho màn hình nhỏ.
- Giữ nguyên chức năng và số liệu thực nghiệm.

Giao diện desktop đã được kiểm tra thủ công.
Responsive mobile chưa được xác nhận đầy đủ.

### 25.7. Các file triển khai

File cập nhật:

- app.py
- static/css/style.css
- templates/index.html

File bổ sung:

- inference/model_view.py
- inference/stage3_view.py
- inference/external_final_view.py
- templates/stage3.html
- templates/external_final.html
- tests/test_final_ui.py

### 25.8. Kiểm thử chức năng

Bộ Final UI gồm 19 trường hợp:

- Phân nhóm mô hình: 1 test.
- Dữ liệu Stage 3: 1 test.
- External Final: 1 test.
- Trang chủ: 1 test.
- Truy xuất biểu đồ PNG: 5 test.
- Từ chối đường dẫn không hợp lệ: 4 test.
- Upload dữ liệu hợp lệ: 4 test.
- Upload dữ liệu không hợp lệ: 2 test.

Kết quả upload:

| Model | File | Expected | Result |
|---|---|---|---|
| spam_full | cover_3.pgm | Cover | PASS |
| srm_full | suniward_3.pgm | Stego | PASS |
| audio_optimized | audio_cover.wav | Cover | PASS |
| audio_optimized | audio_lsb_01.wav | Stego | PASS |
| spam_full | invalid.txt | Reject | PASS |
| srm_full | broken.pgm | Reject | PASS |

Các mẫu demo trên chỉ xác minh luồng xử lý và kết quả
mong đợi của từng trường hợp, không đại diện cho độ
chính xác tổng thể của mô hình.

### 25.9. Kết quả Regression Test

- Regression trước khi bổ sung test mới: 365 PASS.
- Final UI Test: 19 PASS trong 4,56 giây.
- Full Regression Test: 384 PASS trong 41,06 giây.
- Dependency Check: PASS.
- Git Diff Check: PASS.

Không có test thất bại hoặc bị bỏ qua trong lần chạy
toàn bộ kiểm thử trên môi trường hiện tại.

### 25.10. Hướng dẫn chạy lại

Chạy ứng dụng:

    python app.py

Mở port 5000 trên GitHub Codespaces.

Kiểm thử giao diện:

    python -m pytest tests/test_final_ui.py -v

Kiểm thử toàn bộ hệ thống:

    python -m pytest -q

Kiểm tra thư viện:

    python -m pip check

### 25.11. Hạn chế và công việc tiếp theo

- Chờ checkpoint CNN Full E1 từ TV3.
- Hoàn thiện kiểm tra responsive mobile.
- Bổ sung đánh giá External Stego khi có dữ liệu.
- Thực hiện Final Benchmark thống nhất.
- Kiểm tra khả năng tái lập trên môi trường sạch.
- Hoàn thiện README và tài liệu bàn giao cuối cùng.

## 26. Final Benchmark and Evaluation Integration

### 26.1. Objectives

TV5 consolidated the experimental results from Baseline,
Pilot Optimization and Stage 3 into a unified evaluation
pipeline for StegaDetect.

The objectives were to:

- Standardize evaluation metrics across models.
- Verify comparable test samples.
- Recompute metrics from original predictions.
- Consolidate inference consistency and latency results.
- Generate research figures and a reproducible report.
- Preserve the original experimental results.

### 26.2. Implementation files

| File | Responsibility |
|---|---|
| benchmarks/final_sample_audit.py | Verify sample IDs, labels and group IDs |
| benchmarks/final_benchmark.py | Consolidate evaluation metrics |
| benchmarks/final_latency.py | Consolidate inference timing |
| benchmarks/final_figures.py | Generate research figures |
| benchmarks/final_report.py | Generate Markdown report |
| tests/test_final_benchmark.py | Validate final benchmark artifacts |

### 26.3. Evaluation pipeline

1. Collect original experimental results.
2. Identify compatible test datasets.
3. Audit sample IDs, labels and group IDs.
4. Normalize evaluation metrics.
5. Consolidate results by comparison group.
6. Collect inference verification results.
7. Separate latency measurement scopes.
8. Generate tables, figures and reports.
9. Recompute metrics from original predictions.
10. Run regression tests.

### 26.4. Internal comparison groups

| Group | Configurations | Test samples per configuration |
|---|---:|---:|
| Image Pilot | 5 | 81 |
| Image Full | 4 | 4500 |
| Audio Full | 3 | 3060 |
| Total configurations | 12 | - |

Sample audit result: 11/11 PASS.

No missing samples, extra samples or label/group mismatches
were detected in the selected comparison checks.

The audit does not establish raw file hash equivalence.

Pilot and Full results are reported separately because
they use different evaluation cohorts.

### 26.5. Image Pilot results

| Model | BA (%) | FPR (%) | ROC-AUC (%) |
|---|---:|---:|---:|
| SPAM Baseline | 53.70 | 85.19 | 63.58 |
| SRM Baseline | 61.11 | 77.78 | 74.35 |
| CNN Baseline | 74.07 | 51.85 | 87.65 |
| SPAM Pilot E5 | 61.11 | 40.74 | 62.83 |
| SRM Pilot E3 | 67.59 | 51.85 | 74.35 |

### 26.6. Image Full results

| Model | BA (%) | FPR (%) | ROC-AUC (%) | Status |
|---|---:|---:|---:|---|
| CNN Baseline TV5 | 67.73 | 59.53 | 81.02 | Historical research |
| SPAM Full E3 | 64.87 | 37.27 | 73.65 | Verified inference |
| SRM Full E3 | 75.25 | 27.73 | 85.82 | Verified inference |
| CNN Full E1 | 71.98 | 23.73 | 82.61 | Research only |

SRM Full E3 achieved the highest Balanced Accuracy
and ROC-AUC among the evaluated Image Full configurations.

CNN Full E1 achieved the lowest FPR but its integrated
inference remains pending checkpoint availability.

Compared with CNN Baseline TV5, CNN Full E1 increased
Balanced Accuracy by 4.25 percentage points and reduced
FPR by 35.80 percentage points.

### 26.7. Audio Full results

| Model | BA (%) | FPR (%) | ROC-AUC (%) |
|---|---:|---:|---:|
| Audio Baseline | 51.83 | 93.33 | 51.36 |
| Audio Extended | 50.61 | 92.42 | 51.14 |
| Audio E4 | 51.26 | 52.81 | 51.36 |

Audio E4 reduced FPR by 40.52 percentage points.

However:

- Balanced Accuracy decreased by 0.57 percentage points.
- Recall decreased by 41.66 percentage points.
- ROC-AUC remained close to 0.5.

The optimization reduced false alarms but did not improve
overall discrimination on the evaluated test dataset.

### 26.8. Stage 3 inference consistency

| Model | Samples | Matching labels | Status |
|---|---:|---:|---|
| SPAM Full E3 | 4500 | 4500 | PASS |
| SRM Full E3 | 4500 | 4500 | PASS |
| Audio E4 | 3060 | 3060 | PASS |
| CNN Full E1 | 4500 | N/A | PENDING |

Total verified predictions: 12060.

All three verified models reproduced the original
prediction labels and scores within the configured
numerical tolerance.

Inference consistency represents reproducibility of
experiment outputs, not classification accuracy.

### 26.9. Inference latency

| Model | Mean (ms) | P95 (ms) |
|---|---:|---:|
| SPAM Full E3 | 2.1166 | 4.2261 |
| SRM Full E3 | 60.3650 | 78.5522 |
| Audio E4 | 17.0878 | 27.9841 |
| CNN Full E1 | N/A | N/A |

Latency consolidation produced 18 records:

- 16 measured records.
- 1 pending record.
- 1 unavailable historical record.

Measurement scopes:

- Historical System Benchmark.
- Stage 3 Inference Verification.
- External Cover Benchmark.

Classifier-only timing was excluded.

Historical measurements were collected in separate runs
and do not constitute a controlled simultaneous speed test.

### 26.10. External benchmark

- Image Cover samples: 50.
- Audio Cover samples: 50.
- Unique samples: 100.
- Evaluated configurations: 9.
- Total predictions: 450.
- Evaluation scope: Cover only.
- Status: PARTIAL.

External Stego data remains unavailable.

External Cover evaluation supports Specificity and FPR
analysis but cannot establish Stego Recall, F1,
Balanced Accuracy or ROC-AUC.

### 26.11. Generated artifacts

Output directory:

`results/final_integration/benchmark/`

Generated artifacts:

- all_metrics.csv
- image_pilot_comparison.csv
- image_full_comparison.csv
- audio_full_comparison.csv
- inference_consistency.csv
- external_cover_metrics.csv
- sample_audit.csv
- sample_audit_summary.json
- latency_comparison.csv
- latency_summary.json
- summary.json
- final_benchmark_report.md

The figures directory contains nine PNG figures at 300 DPI:

1. Image Pilot metrics.
2. Image Full metrics.
3. Audio Full metrics.
4. Image Full Balanced Accuracy.
5. Image Full False Positive Rate.
6. Image Full Confusion Matrices.
7. Audio Full Confusion Matrices.
8. Stage 3 Inference Latency.
9. External Cover False Positive Rate.

All nine PNG files passed format and integrity checks.

The Markdown report contains 11 sections and 162 lines.

### 26.12. Reproduction commands

Run from the repository root:

```bash
python -m benchmarks.final_sample_audit
python -m benchmarks.final_benchmark
python -m benchmarks.final_latency
python -m benchmarks.final_figures
python -m benchmarks.final_report
```

### 26.13. Validation commands

```bash
python -m pytest tests/test_final_benchmark.py -v
python -m pytest -q
python -m pip check
git diff --check
```

Validation results:

| Check | Result |
|---|---|
| Sample audit | 11/11 PASS |
| Internal metric recomputation | 12/12 configurations PASS |
| Figure integrity | 9/9 PASS |
| Final Benchmark tests | 27 passed in 6.44s |
| Full regression tests | 411 passed in 41.42s |
| Dependency check | No broken requirements found |

### 26.14. Remaining limitations

- CNN Full E1 checkpoint and integrated inference are pending.
- External Stego evaluation is unavailable.
- Historical latency measurements have different runtime conditions.
- Sample audit does not verify raw file hashes.
- Figures passed technical checks but visual review remains pending.
- Mobile responsive UI verification remains pending.
- Results are limited to the evaluated datasets, embedding methods
  and payloads.

### 26.15. Integration status

Final Benchmark implementation and automated validation
are complete for the currently available artifacts.

Overall evaluation status remains PARTIAL because CNN Full
integrated inference and External Stego evaluation are pending.

---

## 27. Tich hop CNN Full - Stage 3

### 27.1. Muc tieu

Tich hop mo hinh Yedroudj-Net toi uu cua TV3 vao
Unified Inference Engine va giao dien StegaDetect.

Giu nguyen cac mo hinh Baseline, Pilot va Stage 3
da duoc tich hop truoc do.

### 27.2. Lua chon cau hinh

- Model ID: cnn_full.
- Architecture: Yedroudj-Net.
- Experiment: E1_balanced_full.
- Selection: Balanced Accuracy tren Validation.
- Training samples: 14000.
- Validation samples: 4500.
- Test samples: 4500.
- Classification threshold: 0.5282148122787476.
- Validation Balanced Accuracy: 73.3333%.
- Validation ROC-AUC: 0.83900444.

Cau hinh duoc lua chon dua tren Validation,
khong toi uu threshold tren Test.

### 27.3. San pham ban giao

Thu muc checkpoint:

models/image_cnn_optimization/E1_balanced_full/

Bao gom:

- best_model.pth
- yedroudj_config.json
- selection.json

SHA256 cua checkpoint:

8b8833832f8c002069b89fecbb00d6e65a6299d5f1bc5d0a3721a2faeecfd701

Checkpoint va config da duoc doi chieu voi
san pham ban giao cua TV3.

### 27.4. Quy trinh tich hop

1. Kiem tra checkpoint, config va selection.
2. Doi chieu ket qua nghien cuu cua TV3.
3. Kiem tra metadata va Test split.
4. Dang ky cnn_full trong MODEL_REGISTRY.
5. Su dung ImageCNNDetector de tai checkpoint.
6. Su dung threshold tu config.
7. Tich hop predict_file va get_threshold.
8. Kiem tra dinh dang dau vao.
9. Doi chieu toan bo 4500 du doan.
10. Phan tich sai lech gan threshold.
11. Cap nhat Stage 3 Dashboard.
12. Bo sung regression tests.

### 27.5. Quy chuan dau vao va dau ra

Dau vao:

- Anh grayscale 8-bit.
- Kich thuoc 256 x 256.
- Tensor float32.
- Pixel scale: [0, 255].
- Khong resize anh trong inference.

Dau ra:

- Label: Cover = 0, Stego = 1.
- Score: xac suat lop Stego theo softmax.
- Model name.
- Inference elapsed time.

Quy tac phan loai:

- Score >= threshold: Stego.
- Score < threshold: Cover.

### 27.6. Kiem chung inference tren Full Test

Moi truong:

- Device: CPU.
- CPU threads: 2.
- PyTorch: 2.15.0+cu132.
- Test samples: 4500.
- Cover: 1500.
- Stego: 3000.

Ket qua:

| Criterion | Result |
|---|---:|
| Metadata consistency | PASS |
| Missing files | 0 |
| Score tolerance | 0.001 |
| Score matches | 4500/4500 |
| Label matches | 4499/4500 |
| Label agreement | 99.9778% |
| Max score difference | 0.0007675588 |
| Mean score difference | 0.0000600844 |
| P95 score difference | 0.0002106011 |
| Strict consistency | FAIL |
| Deployment assessment | PASS_WITH_WARNING |

### 27.7. Phan tich sai lech

Chi co mot mau bi thay doi nhan:

- Sample ID: img_8582_cover.
- True label: Cover.
- TV3 score: 0.527990996837616.
- Engine score: 0.5283709764480591.
- Threshold: 0.5282148122787476.
- Score difference: 0.00037997961044311523.
- TV3 prediction: Cover.
- Engine prediction: Stego.

Hai score nam o hai phia cua threshold.

Chay lai mau nay 5 lan tren CPU cho cung score
va cung nhan du doan.

CPU score range: 0.0.

Ket qua cho thay sai lech on dinh tren mau da kiem tra.
Chua xac dinh chinh xac nguyen nhan sai so
giua hai moi truong thuc thi.

Khong thay doi checkpoint, threshold hoac nhan du doan
de ep ket qua kiem chung thanh PASS.

### 27.8. Tieu chi chap nhan trien khai

Danh gia trien khai duoc bo sung sau khi phan tich
ket qua kiem chung tuyet doi.

Tieu chi:

- Tat ca score nam trong dung sai 0.001.
- Label agreement >= 99.9%.
- Tat ca nhan sai lech nam gan threshold
  trong pham vi dung sai.
- Khong thay doi threshold.

Ket qua: PASS_WITH_WARNING.

Day la post-hoc deployment assessment,
khong thay the strict consistency test
va khong phai tieu chi duoc dat truoc thuc nghiem.

### 27.9. So sanh ket qua GPU va CPU

| Metric | TV3 GPU | Engine CPU |
|---|---:|---:|
| Accuracy | 70.5556% | 70.5333% |
| Precision | 85.0859% | 85.0503% |
| Recall | 67.7000% | 67.7000% |
| F1 | 75.4037% | 75.3898% |
| ROC-AUC | 0.82611756 | 0.82610278 |
| Balanced Accuracy | 71.9833% | 71.9500% |
| Specificity | 76.2667% | 76.2000% |
| FPR | 23.7333% | 23.8000% |
| TN | 1144 | 1143 |
| FP | 356 | 357 |
| FN | 969 | 969 |
| TP | 2031 | 2031 |

Engine CPU phat sinh them mot False Positive.
Balanced Accuracy giam 0.0333 diem phan tram.

### 27.10. Inference latency

| Metric | Result |
|---|---:|
| Mean inference | 130.7111 ms |
| Median inference | 122.2011 ms |
| P95 inference | 173.8258 ms |
| Total verification time | 691.6969 s |

Day la thoi gian do trong dot kiem chung CPU,
khong phai benchmark dong thoi co kiem soat
giua tat ca mo hinh.

### 27.11. Cap nhat an toan checkpoint

Cap nhat models/yedroudj_net.py:

- Chuyen weights_only=False sang weights_only=True.
- CNN Baseline: SAFE LOAD PASS.
- CNN Full: SAFE LOAD PASS.
- Checkpoint roundtrip test: PASS.

Giam rui ro khi deserialize checkpoint.

### 27.12. Cap nhat giao dien

Cap nhat:

- inference/stage3_view.py
- templates/stage3.html

Hien thi rieng:

- Strict verified models: 3/4.
- Assessed models: 4/4.
- Strict verified predictions: 12060.
- Assessed predictions: 16560.
- Matched labels: 16559.
- Warning models: cnn_full.
- Pending Stage 3 assessments: 0.

Bo sung bang so sanh GPU va CPU.

Giu trang thai Strict FAIL va PASS_WITH_WARNING
de tranh nham lan voi kiem chung tuyet doi.

### 27.13. San pham minh chung

Thu muc:

results/final_integration/image_cnn/cnn_full/

Cac file:

- summary.json
- inference_consistency.csv
- mismatches.csv
- deployment_assessment.json
- deployment_metrics.csv

Scripts:

- benchmarks/verify_image_cnn_final.py
- benchmarks/assess_cnn_deployment.py

### 27.14. Tai lap thuc nghiem

Chay kiem chung Full Test:

    python -m benchmarks.verify_image_cnn_final

Lenh tren tra ve strict FAIL trong dot thuc nghiem
da ghi nhan, do mot nhan bi thay doi.

Tiep tuc danh gia trien khai:

    python -m benchmarks.assess_cnn_deployment

Ket qua da ghi nhan: PASS_WITH_WARNING.

Can co day du dataset Test va checkpoint.

### 27.15. Regression tests

    python -m pytest tests/test_image_cnn.py tests/test_image_cnn_final.py tests/test_system_integration.py tests/test_final_ui.py -v

Ket qua:

- Image CNN: 10 passed.
- Image CNN Final: 8 passed.
- System Integration: 27 passed.
- Final UI: 19 passed.
- Total: 64 passed in 24.45 seconds.
- pip check: PASS.
- git diff --check: PASS.

### 27.16. Trang thai va gioi han

CNN Full da duoc tich hop vao Engine va Dashboard.

Model Registry: 10 configurations.

Strict consistency: FAIL.
Deployment assessment: PASS_WITH_WARNING.

Cac cong viec tiep theo:

- External Cover Benchmark cho CNN Full.
- Dong bo Final Benchmark va Latency.
- Cap nhat figures va report.
- Kiem tra giao dien truc quan.
- Chay lai toan bo regression tests.
- Kiem tra reproducibility.

External Stego evaluation van chua kha dung.

---

## 28. Hoan thien External Cover Benchmark

### 28.1. Muc tieu

Bo sung CNN Full E1 vao External Benchmark,
hoan thanh danh gia 10 cau hinh mo hinh.

Khong huan luyen lai model.
Khong thay doi checkpoint hoac threshold.
Khong chay lai 450 du doan da co.

### 28.2. Du lieu danh gia

- Image source: BOWS2.
- Image Cover: 50 samples.
- Audio source: LibriSpeech test-clean.
- Audio Cover: 50 samples.
- Unique external samples: 100.
- Evaluation scope: cover_only.

CNN Full su dung cung 50 anh Cover
voi cac mo hinh anh truoc do.

### 28.3. Quy trinh tich hop

1. Kiem tra metadata va file dau vao.
2. Kiem tra checkpoint va threshold.
3. Tai CNN Full qua Unified Inference Engine.
4. Warm-up model.
5. Chay inference tren 50 anh Cover.
6. Luu predictions, metrics va summary.
7. Kiem chung doc lap cac chi so.
8. Tong hop ket qua 10 mo hinh.
9. Tao lai bieu do External.
10. Kiem tra Dashboard va Flask routes.

### 28.4. Ket qua CNN Full E1

- Model ID: cnn_full.
- Threshold: 0.5282148122787476.
- Samples: 50.
- Groups: 50.
- True Negative: 30.
- False Positive: 20.
- Specificity: 60%.
- False Positive Rate: 40%.
- Mean inference: 139.8919 ms.
- Median inference: 132.3072 ms.
- P95 inference: 186.9005 ms.
- Total time: 7.0025 seconds.
- Benchmark execution: PASS.
- Independent verification: PASS.

### 28.5. So sanh CNN Baseline va Full E1

| Metric | Baseline | Full E1 |
|---|---:|---:|
| Samples | 50 | 50 |
| TN | 7 | 30 |
| FP | 43 | 20 |
| Specificity | 14% | 60% |
| FPR | 86% | 40% |

CNN Full E1 giam 46 diem phan tram FPR.
So canh bao nham giam 23 anh.
Muc giam FP tuong doi la 53.4884%.

### 28.6. Tong hop External Benchmark

| Model | TN | FP | Specificity | FPR |
|---|---:|---:|---:|---:|
| SPAM Baseline | 1 | 49 | 2% | 98% |
| SPAM Pilot E5 | 30 | 20 | 60% | 40% |
| SPAM Full E3 | 16 | 34 | 32% | 68% |
| SRM Baseline | 0 | 50 | 0% | 100% |
| SRM Pilot E3 | 17 | 33 | 34% | 66% |
| SRM Full E3 | 18 | 32 | 36% | 64% |
| CNN Baseline | 7 | 43 | 14% | 86% |
| CNN Full E1 | 30 | 20 | 60% | 40% |
| Audio Baseline | 4 | 46 | 8% | 92% |
| Audio E4 | 22 | 28 | 44% | 56% |

- Models evaluated: 10.
- Total predictions: 500.
- Unique samples: 100.
- Pending models: 0.
- External Cover benchmark status: COMPLETE.

### 28.7. San pham minh chung

Thu muc:

results/final_integration/external/cnn_full/

Bao gom:

- predictions.csv
- metrics.csv
- summary.json

Cap nhat bao cao tong hop:

- all_metrics.csv
- image_metrics.csv
- comparison.csv
- summary.json

### 28.8. Bieu do va Dashboard

Cac bieu do da duoc tao lai:

- image_cover_comparison.png
- image_cover_confusion.png
- audio_cover_comparison.png
- fpr_reduction.png
- final_inference_time.png

Ket qua:

- Figure generation: PASS.
- PNG integrity: 5/5 PASS.
- Resolution: 180 DPI.
- External Dashboard: PASS.
- Homepage: HTTP 200.
- Figure routes: 5/5 PASS.
- External UI smoke test: PASS.

### 28.9. Tai lap thuc nghiem

    python -m benchmarks.external_benchmark_final --model cnn_full
    python -m benchmarks.external_report_final
    python -m benchmarks.external_figures_final

Can co checkpoint va External Cover Dataset.

### 28.10. Nhan xet va gioi han

CNN Full E1 co FPR thap nhat trong nhom
mo hinh anh Stage 3 tren 50 anh BOWS2.

Tuy nhien, FPR 40% van la muc canh bao
nham cao trong trien khai thuc te.

External Stego chua kha dung.

Khong su dung ket qua Cover-only de ket luan
Recall, F1, Balanced Accuracy hoac ROC-AUC
tren du lieu External.

Thoi gian inference duoc do trong cac dot
thuc nghiem khac nhau, khong phai benchmark
dong thoi co kiem soat.

Trang thai COMPLETE chi ap dung cho pham vi
External Cover Benchmark.

### 28.11. Final External Regression Tests

Cap nhat tests/test_external_final.py:

- Bo sung cnn_full vao danh sach model.
- Kiem tra checkpoint output artifacts.
- Kiem tra 50 predictions cua CNN Full.
- Kiem tra threshold, TN, FP va metrics.
- Doi chieu cung tap anh giua SPAM, SRM va CNN.
- Bat buoc bao cao co du 10 mo hinh.
- Kiem tra CNN giam 46 diem phan tram FPR.
- Kiem tra CNN giam 23 false positives.

Cap nhat tests/test_final_ui.py:

- Models evaluated: 10.
- Total predictions: 500.
- Pending models: 0.
- External status: COMPLETE.
- External Stego available: False.

Ket qua kiem thu:

- External regression tests: 20/20 PASS.
- Final UI tests: 19/19 PASS.
- Total: 39/39 PASS.
- Execution time: 3.13 seconds.
- Pip check: PASS.
- Git diff check: PASS.

Cac gia tri TN va FP duoc co dinh theo
ket qua thuc nghiem da luu de phat hien
thay doi ngoai du kien trong bao cao.

Khong thay doi checkpoint, threshold
hoac huan luyen lai mo hinh.

External Cover Benchmark: COMPLETE.


## 29. Final Benchmark Synchronization and Regression Testing

### 29.1. Muc tieu

Dong bo ket qua Final Benchmark sau khi tich hop CNN Full E1
va hoan thanh External Cover Benchmark.

Phan biet ket qua nghien cuu goc, tinh nhat quan inference
va trang thai chap nhan trien khai.

Khong huan luyen lai mo hinh, khong thay doi threshold.

### 29.2. Cac module cap nhat

- benchmarks/final_benchmark.py
- benchmarks/final_latency.py
- benchmarks/final_figures.py
- benchmarks/final_report.py
- tests/test_final_benchmark.py

Tong hop ket qua tu cac artifacts da co.

### 29.3. Internal Benchmark

| Group | Configurations | Samples/configuration |
|---|---:|---:|
| Image Pilot | 5 | 81 |
| Image Full | 4 | 4500 |
| Audio Full | 3 | 3060 |

- Total configurations: 12.
- Metric validation: PASS.
- Sample audit: 11/11 PASS.

Sample audit kiem tra sample ID, label va group ID,
khong xac nhan tinh dong nhat hash cua file goc.

### 29.4. Stage 3 Inference Consistency

| Model | Samples | Score matches | Label matches | Strict | Deployment |
|---|---:|---:|---:|---|---|
| SPAM Full E3 | 4500 | 4500 | 4500 | PASS | PASS |
| SRM Full E3 | 4500 | 4500 | 4500 | PASS | PASS |
| CNN Full E1 | 4500 | 4500 | 4499 | FAIL | PASS_WITH_WARNING |
| Audio E4 | 3060 | 3060 | 3060 | PASS | PASS |

- Stage 3 models: 4.
- Strict verified models: 3.
- Strict verified predictions: 12060.
- Deployment assessed models: 4.
- Assessed predictions: 16560.
- Matching predictions: 16559.
- Warning models: cnn_full.
- Pending models: None.

Final status: COMPLETE_WITH_WARNING.

Inference agreement khong phai classification accuracy.

### 29.5. CNN Full E1 - GPU va CPU

- Threshold: 0.5282148122787476.
- Score tolerance: 0.001.
- Score matches: 4500/4500.
- Label matches: 4499/4500.
- Label agreement: 99.9778%.
- Maximum score difference: 0.0007675588130950928.
- Near-threshold mismatches: 1.

| Metric | TV3 GPU | TV5 CPU |
|---|---:|---:|
| Accuracy | 70.5556% | 70.5333% |
| Precision | 85.0859% | 85.0503% |
| Recall | 67.7000% | 67.7000% |
| F1 | 75.4037% | 75.3898% |
| ROC-AUC | 82.6118% | 82.6103% |
| Balanced Accuracy | 71.9833% | 71.9500% |
| Specificity | 76.2667% | 76.2000% |
| FPR | 23.7333% | 23.8000% |
| TN | 1144 | 1143 |
| FP | 356 | 357 |
| FN | 969 | 969 |
| TP | 2031 | 2031 |

CPU phat sinh them mot false positive gan threshold.

Giu nguyen ket qua nghien cuu GPU cua TV3.
Ket qua CPU duoc bao cao rieng.

Deployment acceptance su dung tieu chi post-hoc.
Strict consistency van la FAIL.

Khong thay doi checkpoint va threshold.
Nguyen nhan chinh xac cua sai lech so hoc chua duoc xac dinh.

### 29.6. Final Latency

- Total records: 19.
- Measured: 18.
- Pending: 0.
- Not available: 1.

| Model | Mean (ms) | P95 (ms) |
|---|---:|---:|
| SPAM Full E3 | 2.116646 | 4.226054 |
| SRM Full E3 | 60.364985 | 78.552235 |
| CNN Full E1 | 130.711091 | 173.825838 |
| Audio E4 | 17.087767 | 27.984107 |

Audio Baseline External khong co du lieu latency.

Cac phep do duoc thuc hien trong nhung dot khac nhau,
khong phai kiem thu toc do dong thoi co kiem soat.

### 29.7. External Cover Benchmark

- Image Cover samples: 50.
- Audio Cover samples: 50.
- Unique samples: 100.
- Evaluated configurations: 10.
- Total predictions: 500.
- Pending models: None.
- External Stego available: False.
- Status: COMPLETE.

CNN Full E1: TN = 30, FP = 20, FPR = 40%.

So voi CNN Baseline, FPR giam tu 86% xuong 40%,
tuong ung giam 46 diem phan tram va 23 false positives.

Trang thai COMPLETE chi ap dung cho External Cover.

Chua the ket luan Recall, F1, BA va ROC-AUC
tren du lieu External do thieu mau Stego.

### 29.8. Ket qua nghien cuu chinh

Image Full:

- SRM Full E3 co BA cao nhat: 75.25%.
- SRM Full E3 co ROC-AUC cao nhat: 85.82%.
- CNN Full E1 co FPR thap nhat: 23.73% tren GPU.
- CNN Full E1 CPU co FPR: 23.80%.

Audio Full:

- Audio E4 giam FPR 40.52 diem phan tram.
- BA giam 0.57 diem phan tram.
- Recall giam 41.66 diem phan tram.
- ROC-AUC van gan muc phan loai ngau nhien.

Giam false positives khong dong nghia voi
cai thien toan bo hieu qua phan loai.

### 29.9. Final Figures

Da tao lai 9 bieu do:

1. 01_image_pilot_metrics.png
2. 02_image_full_metrics.png
3. 03_audio_full_metrics.png
4. 04_image_full_balanced_accuracy.png
5. 05_image_full_fpr.png
6. 06_image_full_confusion.png
7. 07_audio_full_confusion.png
8. 08_stage3_inference_latency.png
9. 09_external_cover_fpr.png

- Figure integrity: 9/9 PASS.
- Resolution: 300 DPI.
- Source data verification: PASS.

Bieu do CNN giu ket qua GPU goc va bo sung canh bao CPU.
Latency co du 4 mo hinh Stage 3.
External co du 10 cau hinh.

Con can kiem tra bo cuc bieu do truc quan.

### 29.10. Final Report

File bao cao:

results/final_integration/benchmark/final_benchmark_report.md

- Main sections: 11.
- Linked figures: 9.
- Report lines: 224.
- Content checks: 28/28 PASS.

Bao cao phan biet Strict Consistency va Deployment Status,
dong thoi trinh bay rieng ket qua GPU va CPU.

### 29.11. Regression Testing

Moi truong: Linux GitHub Codespaces, Python 3.14.2.

| Test module | Passed |
|---|---:|
| Final Benchmark | 31/31 |
| External Benchmark | 20/20 |
| Final UI | 19/19 |
| Image CNN Final | 8/8 |
| Total | 78/78 |

- Final Benchmark tests: 31 passed in 2.90s.
- Combined tests: 78 passed in 5.66s.
- Pip check: PASS.
- Git diff check: PASS.

Day la ket qua kiem thu cac module lien quan.
Van can chay full repository regression.

### 29.12. Reproduction Commands

```bash
python -m benchmarks.final_sample_audit
python -m benchmarks.final_benchmark
python -m benchmarks.final_latency
python -m benchmarks.final_figures
python -m benchmarks.final_report

python -m pytest tests/test_final_benchmark.py -v

python -m pytest tests/test_final_benchmark.py tests/test_external_final.py tests/test_final_ui.py tests/test_image_cnn_final.py -v

pip check
git diff --check
```

Cac lenh tren tong hop lai ket qua tu artifacts da co,
khong huan luyen lai mo hinh.

### 29.13. Completion Status

Final Benchmark: COMPLETE_WITH_WARNING.

Da hoan thanh:

- Internal Benchmark.
- Sample Audit.
- Stage 3 Deployment Assessment.
- Final Latency.
- External Cover Benchmark.
- Final Figures.
- Final Report.
- Targeted Regression Tests.

Cong viec con lai:

- Full repository regression.
- Kiem tra giao dien desktop va mobile.
- Kiem tra truc quan bieu do.
- Clean-environment reproducibility.
- Hoan thien README va tai lieu ban giao.
- Push va Pull Request.

## 30. Final Repository Regression Testing

### 30.1. Muc tieu

Kiem thu toan bo he thong StegaDetect sau khi
tich hop du 10 mo hinh va dong bo Final Benchmark.

Xac nhan tinh on dinh cua ma nguon, dependency,
model registry, inference engine, Flask va giao dien.

### 30.2. Repository Status

- Branch: feature/system-final.
- Tested commit: 325166f.
- Ahead origin/main: 16 commits.
- Changed files compared with origin/main: 139.
- Insertions: 78458.
- Deletions: 50.
- Working tree before testing: Clean.

### 30.3. Environment Verification

- Platform: Linux GitHub Codespaces.
- Python: 3.14.2.
- Pytest: 9.2.0.
- Dependency check: PASS.
- Compile check: PASS.

Cac module duoc kiem tra cu phap:

- app.py
- inference/
- evaluation/
- models/
- features/
- benchmarks/
- tests/

### 30.4. Full Repository Regression

| Item | Result |
|---|---:|
| Collected tests | 430 |
| Passed | 430 |
| Failed | 0 |
| Skipped | 0 |
| Execution time | 46.05 seconds |

Full repository regression: PASS.

So luong test tang tu 411 len 430 sau khi
tich hop CNN Full va dong bo Final Benchmark.

### 30.5. Model Registry and Loading

| Model ID | Threshold | Status |
|---|---:|---|
| spam | 0.5349115729 | PASS |
| srm | 0.4782532454 | PASS |
| spam_optimized | 0.5391827822 | PASS |
| srm_optimized | 0.6550536156 | PASS |
| spam_full | 0.6686973572 | PASS |
| srm_full | 0.6683765054 | PASS |
| cnn | 0.3107031584 | PASS |
| cnn_full | 0.5282148123 | PASS |
| audio_optimized | 0.5009183884 | PASS |
| audio | 0.3291963637 | PASS |

- Registered models: 10/10.
- Available models: 10/10.
- Loaded models: 10/10.
- Missing model files: 0.
- Valid thresholds: 10/10.

Tat ca mo hinh duoc tai thong qua
Unified Inference Engine.

### 30.6. Inference Smoke Testing

Su dung cac mau demo:

- cover_3.pgm
- suniward_3.pgm
- audio_cover.wav
- audio_lsb_01.wav

Moi mo hinh duoc kiem thu voi mot mau Cover
va mot mau Stego.

| Model | Cover prediction | Stego prediction | Correct |
|---|---:|---:|---:|
| spam | 1 | 1 | 1/2 |
| srm | 1 | 1 | 1/2 |
| spam_optimized | 0 | 0 | 1/2 |
| srm_optimized | 0 | 1 | 2/2 |
| spam_full | 0 | 1 | 2/2 |
| srm_full | 0 | 1 | 2/2 |
| cnn | 1 | 1 | 1/2 |
| cnn_full | 1 | 1 | 1/2 |
| audio_optimized | 0 | 1 | 2/2 |
| audio | 1 | 1 | 1/2 |

Quy uoc: Cover = 0, Stego = 1.

- Technical PASS: 20/20.
- Correct predictions: 14/20.
- TN: 5.
- FP: 5.
- FN: 1.
- TP: 9.

Tat ca score nam trong khoang [0, 1].
Tat ca label phu hop voi threshold tuong ung.

Technical PASS khong dong nghia voi
du doan dung nhan trong moi truong hop.

Ket qua demo khong duoc su dung thay the
ket qua danh gia tren tap Test chinh thuc.

### 30.7. Flask and System Integration

| Test module | Passed |
|---|---:|
| System Integration | 27/27 |
| Final UI | 19/19 |
| Total | 46/46 |

Execution time: 7.44 seconds.

Cac noi dung kiem thu bao gom:

- Model registry.
- Model inference.
- Homepage va static files.
- Upload va prediction.
- Input validation.
- Stage 3 dashboard.
- External benchmark dashboard.
- Figure routes.
- Invalid input handling.

System Integration and Final UI: PASS.

### 30.8. HTTP Verification

| Resource | Expected | Result |
|---|---:|---|
| Homepage | 200 | PASS |
| image_cover_comparison.png | 200 | PASS |
| audio_cover_comparison.png | 200 | PASS |
| image_cover_confusion.png | 200 | PASS |
| fpr_reduction.png | 200 | PASS |
| final_inference_time.png | 200 | PASS |
| missing.png | 404 | PASS |
| summary.json | 404 | PASS |
| all_metrics.csv | 404 | PASS |

HTTP verification: 9/9 PASS.

Cac figure hop le tra ve MIME type image/png.

### 30.9. Troubleshooting

Trong lan chay smoke test dau tien,
thu tu tham so predict_file bi dao.

Incorrect:

predict_file(model_id, str(path))

Correct:

predict_file(str(path), model_id)

Da sua lenh kiem thu va chay lai thanh cong.

Khong can thay doi inference/engine.py,
checkpoint hoac threshold.

### 30.10. Reproduction Commands

```bash
git status
python --version
python -m pytest --version
pip check

python -m compileall -q app.py inference evaluation models features benchmarks tests

python -m pytest --collect-only -q
python -m pytest -q --durations=10

python -m pytest tests/test_system_integration.py tests/test_final_ui.py -v --durations=10

git diff --check
```

### 30.11. Limitations and Remaining Tasks

- CNN Full E1 strict consistency: FAIL.
- CNN deployment: PASS_WITH_WARNING.
- External benchmark chi co du lieu Cover.
- Du lieu demo hien co trong Codespaces
  nhung chua duoc Git theo doi.
- Can kiem tra kha nang tai lap tren moi truong sach.
- Can kiem tra truc quan giao dien desktop, mobile
  va bo cuc cac bieu do.

Khong huan luyen lai mo hinh.
Khong thay doi threshold de toi uu tren mau demo.

### 30.12. Final Regression Status

- Full repository tests: 430/430 PASS.
- Model loading: 10/10 PASS.
- Inference smoke test: 20/20 PASS.
- Flask and UI tests: 46/46 PASS.
- HTTP verification: 9/9 PASS.
- Dependency check: PASS.
- Compile check: PASS.
- Git diff check: PASS.

Cac test chay rieng la kiem tra bo sung,
khong cong don vao 430 full repository tests.

Final Repository Regression: PASS.


## 31. Final Reproducibility and Clean Clone Verification

### 31.1. Muc tieu

Kiem tra kha nang trien khai lai he thong StegaDetect tu repository sach sau khi hoan thanh tich hop cac mo hinh Stage 3.

Qua trinh kiem tra bao gom:

- Dong bo moi truong va phien ban thu vien.
- Kiem tra tinh day du cua checkpoint va model configuration.
- Xac minh tinh toan ven cua cac file mo hinh.
- Chuan bi du lieu demo co the tai lap.
- Chay lai toan bo regression test.
- Kiem tra ung dung Flask tren ban clone sach.

### 31.2. Dong bo moi truong

Moi truong kiem thu:

| Thanh phan | Gia tri |
|---|---|
| Python | 3.14.2 |
| Operating system | Linux |
| Architecture | x86_64 |
| PyTorch | 2.15.0+cu132 |
| CUDA available | False |
| Dependency version check | 14/14 PASS |
| Pip check | PASS |
| Packages snapshot | 163 entries |

Cac file duoc cap nhat:

- requirements-system.txt
- docs/environment/packages.txt
- docs/environment/system_info.txt

Giu nguyen requirements.txt dung chung cua nhom.

Commit:

`5327049 - docs(system): update final deployment environment`

### 31.3. Kiem tra du lieu demo

Thu muc data/demo_samples duoc loai tru khoi Git thong qua .gitignore.

Qua trinh kiem tra phat hien 6 luot regression test phu thuoc truc tiep vao 4 file demo:

- cover_3.pgm
- suniward_3.pgm
- audio_cover.wav
- audio_lsb_01.wav

Neu thieu cac file nay, 2 CNN tests se that bai va 4 UI tests se bi skip.

Khong thay doi test assertion de che giau viec thieu du lieu.

### 31.4. Xac minh nguon du lieu demo

Du lieu anh duoc doi chieu truc tiep voi dataset Zenodo-4884116.

| Demo sample | Source path |
|---|---|
| cover_3.pgm | data/raw/zenodo/cover/cover/3.pgm |
| suniward_3.pgm | data/raw/zenodo/Suniward/stego/3.pgm |
| wow_3.pgm | data/raw/zenodo/Wow/stego/3.pgm |

Ket qua: 3/3 image samples MATCH.

Du lieu audio duoc xac minh bang SHA256 va metadata.

Source: LibriSpeech-dev-clean.

Cover ID: aud_1462-170138-0000_s0.

Audio Cover:

`data/processed/audio/cover/1462/aud_1462-170138-0000_s0.wav`

Audio LSB 0.1:

`data/processed/audio/lsb_0.1/1462/aud_1462-170138-0000_s0.wav`

Ket qua: 2/2 audio samples MATCH.

### 31.5. Xay dung script chuan bi du lieu demo

Bo sung module:

`data_tools/prepare_demo_samples.py`

Lenh thuc thi:

`python -m data_tools.prepare_demo_samples`

Chuc nang:

- Kiem tra su ton tai cua file nguon.
- Xac minh SHA256 cua du lieu nguon.
- Tao thu muc demo neu chua ton tai.
- Sao chep 5 file demo da xac minh.
- Kiem tra SHA256 sau khi sao chep.
- Khong ghi de file demo co noi dung khac.
- Ho tro chay lai khi du lieu da ton tai.

Script khong tu dong tai dataset va khong thay doi du lieu nguon.

### 31.6. Kiem thu script chuan bi du lieu

| Noi dung | Ket qua |
|---|---|
| Source verification | 5/5 PASS |
| Existing demo verification | 5/5 PASS |
| Fresh demo creation | 5/5 PASS |
| Repeated execution | PASS |
| CNN regression | 8/8 PASS |
| Final UI regression | 19/19 PASS |
| Combined regression | 27/27 PASS |
| Execution time | 11.62 seconds |

Kiem tra tao moi du lieu duoc thuc hien trong thu muc tam, khong anh huong den dataset hien co.

Commit:

`30ac118 - feat(data): add reproducible demo sample preparation`

### 31.7. Tao ban clone sach

Repository goc:

`/workspaces/Steganalysis`

Repository kiem thu:

`/workspaces/Steganalysis-final-check`

Branch: feature/system-final.

Tested commit: 30ac118.

Lenh clone:

```bash
git clone --no-local --single-branch \
  --branch feature/system-final \
  /workspaces/Steganalysis \
  /workspaces/Steganalysis-final-check
```

Ban clone duoc tao tu repository local de kiem tra cac commit chua push.

Ket qua:

- Clone status: PASS.
- Initial repository size: 134 MB.
- Working tree: Clean.
- Demo directory: Not present, as expected.
- Model registry: 10/10 available.

### 31.8. Kiem tra moi truong tren ban clone

Thuc hien:

```bash
python --version
python -m pip check
python -m pip install --dry-run --no-index -r requirements-system.txt
```

Ket qua:

- Python 3.14.2.
- No broken requirements found.
- All declared system dependencies already satisfied.
- Requirements dry-run: PASS.

Ban clone su dung moi truong Python hien co cua Codespaces.

### 31.9. Xac minh tinh toan ven cua mo hinh

Doi chieu SHA256 cua tat ca file duoc Git theo doi trong thu muc models/ giua repository goc va ban clone.

| Noi dung | Ket qua |
|---|---|
| Tracked model directory files | 76 |
| Matching SHA256 | 76 |
| Missing files | 0 |
| Hash mismatches | 0 |
| File integrity | 76/76 PASS |
| Available model configurations | 10/10 PASS |

Ket qua xac nhan cac file mo hinh duoc theo doi boi Git duoc sao chep day du va khong thay doi noi dung.

### 31.10. Chuan bi du lieu tren ban clone

Chi sao chep 5 file nguon can thiet tu dataset local sang dung cau truc thu muc cua ban clone.

Source preparation: 5/5 PASS.

Chay:

`python -m data_tools.prepare_demo_samples`

Ket qua:

- COPIED: cover_3.pgm.
- COPIED: suniward_3.pgm.
- COPIED: wow_3.pgm.
- COPIED: audio_cover.wav.
- COPIED: audio_lsb_01.wav.
- Demo preparation: 5/5 PASS.

Khong can sao chep toan bo dataset de chay regression test.

### 31.11. Full regression tren ban clone sach

Lenh:

`python -m pytest -q --durations=10`

| Noi dung | Ket qua |
|---|---|
| Passed | 430 |
| Failed | 0 |
| Skipped | 0 |
| Execution time | 34.77 seconds |
| Regression status | PASS |

So sanh voi repository goc:

| Repository | Passed | Execution time |
|---|---:|---:|
| Original integration repository | 430/430 | 46.05 s |
| Clean clone repository | 430/430 | 34.77 s |

Thoi gian kiem thu chi mang tinh tham khao do tai nguyen va tai he thong co the thay doi.

Khong su dung chenh lech thoi gian nay de ket luan ve muc cai thien hieu nang cua mo hinh.

### 31.12. Kiem tra ung dung Flask

Su dung Flask test client de kiem tra homepage va cac dashboard.

| Noi dung | Ket qua |
|---|---|
| Homepage HTTP status | 200 |
| Stage 3 dashboard | PASS |
| External benchmark dashboard | PASS |
| Clean clone application | PASS |

Ket qua cho thay ung dung co the khoi tao va render cac thanh phan dashboard tren ban clone sach.

### 31.13. Kiem tra trang thai cuoi

- Git working tree: Clean.
- Git diff check: PASS.
- Repository size after testing: 136 MB.
- Workspace capacity: 32 GB.
- Available storage: 5.0 GB.
- Storage utilization: 84%.

Khong phat sinh thay doi doi voi cac file duoc Git theo doi sau qua trinh kiem thu.

### 31.14. Gioi han cua reproducibility verification

Qua trinh kiem thu xac nhan kha nang trien khai lai he thong tu repository sach trong moi truong Python da duoc cai dat.

Cac gioi han:

- Chua xac minh cai dat dependencies trong moi truong hoan toan moi.
- Requirements dry-run khong thay the qua trinh cai dat thuc te.
- Du lieu demo phu thuoc vao dataset nguon.
- Chua xac minh quyen phan phoi lai du lieu demo.
- Khong dua toan bo dataset len GitHub.
- Chua tai lap toan bo qua trinh huan luyen cac mo hinh.
- Ban clone duoc tao tu repository local, chua phai tu remote GitHub sau khi push.
- CNN Full E1 van co trang thai deployment PASS_WITH_WARNING do 1/4500 nhan du doan khac voi ket qua GPU goc.

### 31.15. Ket luan

Clean repository verification: PASS.

Model file integrity: 76/76 PASS.

Model registry: 10/10 PASS.

Demo sample preparation: 5/5 PASS.

Full regression: 430/430 PASS.

Clean clone application: PASS.

Fresh dependency installation: NOT VERIFIED.

He thong da duoc xac minh kha nang trien khai lai tu ma nguon sach, voi dieu kien su dung moi truong tuong thich va du lieu demo da xac minh.

Final system integration status: PASS_WITH_WARNING.

## 32. Final UI - Desktop and Mobile Responsive Verification

### 32.1. Muc tieu

Kiem tra giao dien StegaDetect sau khi tich hop day du
10 cau hinh mo hinh, ket qua Stage 3 va External Benchmark.

### 32.2. Moi truong kiem thu

- Deployment: GitHub Codespaces.
- Backend: Flask.
- Browser: Google Chrome.
- Port: 5000.
- Desktop: kiem tra truc quan tren trinh duyet.
- Mobile: Chrome DevTools Responsive Mode.
- Mobile viewport: 390 x 844 pixels.
- Test date: 2026-12-17.

### 32.3. Kiem tra giao dien

| Hang muc | Ket qua |
|---|---|
| Header va System Online | PASS |
| System Overview | PASS |
| Upload File | PASS |
| Model Selection | PASS |
| Analysis Button | PASS |
| Input Preview | PASS |
| Analysis Result | PASS |
| Model Registry 10/10 | PASS |
| Processing Pipeline | PASS |
| Baseline Image Evaluation | PASS |
| Baseline Audio Evaluation | PASS |
| Baseline Figures | PASS |
| Image ML Optimization | PASS |
| External Evaluation | PASS |
| Stage 3 Evaluation | PASS |
| External Benchmark Final | PASS |
| Horizontal Table Scrolling | PASS |
| Footer | PASS |

Tong ket checklist: 18/18 PASS.

### 32.4. Kiem thu phan tich tren Mobile

- Input: cover_3.pgm.
- Model: SPAM-686 + XGBoost (Full E3).
- Format: PGM.
- Image size: 256 x 256.
- Color mode: Grayscale.
- Bit depth: 8-bit.
- Stego score: 60.78%.
- Classification threshold: 66.87%.
- Expected label: Cover.
- Predicted label: Cover.
- Input Preview: PASS.
- Result Rendering: PASS.
- Overall: PASS.

Diem du doan nho hon nguong phan loai.
He thong tra ve nhan Cover dung voi nhan thuc te.

### 32.5. Kiem tra Responsive Layout

- Cac the thong tin tu sap xep theo kich thuoc man hinh.
- Danh sach mo hinh chuyen sang bo cuc mot cot.
- Processing Pipeline chuyen sang chieu doc.
- Bang so lieu co thanh cuon ngang rieng.
- Bieu do co gian theo chieu rong khung hien thi.
- Footer tu xuong dong va can giua.
- Khong ghi nhan loi tran khung nghiem trong
  trong cac khu vuc da kiem tra.

### 32.6. Kiem tra so lieu hien thi

- Available models: 10/10.
- Stage 3 Image Test: 4500 samples.
- Stage 3 Audio Test: 3060 samples.
- Strict Verified Models: 3/4.
- Assessed Predictions: 16560.
- Matching Predictions: 16559.
- CNN Full E1: PASS_WITH_WARNING.
- CNN Strict Consistency: FAIL.
- External Image Cover: 50 samples.
- External Audio Cover: 50 samples.
- External Model Configurations: 10.
- External Final Predictions: 500.
- External Cover Evaluation: COMPLETE.

### 32.7. Gioi han kiem thu

- Mobile duoc kiem tra bang Chrome DevTools,
  chua kiem thu tren thiet bi di dong that.
- Chua kiem tra day du cac trinh duyet va viewport khac.
- Mot so chu trong bieu do nho tren man hinh mobile.
- Kiem thu upload truc quan tren mobile su dung mot
  mau anh Cover, khong thay the bo regression test.
- External Benchmark hien chi co du lieu Cover.
- Canh bao sai lech GPU/CPU cua CNN duoc giu nguyen.

### 32.8. Ket luan

Final UI Verification: PASS.
Responsive UI Verification: PASS.
Manual UI Checklist: 18/18 PASS.

Giao dien dap ung yeu cau demo va trinh bay
ket qua nghien cuu trong pham vi da kiem thu.

Khong can thay doi HTML, CSS, checkpoint,
threshold hoac inference engine sau kiem thu nay.

## 33. Final Figure Audit and Handover Evidence

### 33.1. Muc tieu

Kiem tra tinh toan ven, noi dung hien thi va tinh nhat quan cua cac bieu do phuc vu bao cao nghien cuu va ban giao he thong.

### 33.2. Danh sach minh chung

| Hang muc | Duong dan |
|---|---|
| Project Overview | README.md |
| Integration Documentation | docs/INTEGRATION_NOTE.md |
| Dataset Documentation | docs/DATA_GUIDE.md |
| Dataset Handover | docs/TV1_DATASET_HANDOVER.md |
| System Environment | docs/environment/system_info.txt |
| Installed Packages | docs/environment/packages.txt |
| Final Benchmark Report | results/final_integration/benchmark/final_benchmark_report.md |
| Final Metrics | results/final_integration/benchmark/all_metrics.csv |
| Inference Consistency | results/final_integration/benchmark/inference_consistency.csv |
| Sample Audit | results/final_integration/benchmark/sample_audit.csv |
| Latency Comparison | results/final_integration/benchmark/latency_comparison.csv |
| Final Benchmark Figures | results/final_integration/benchmark/figures/ |
| External Benchmark Results | results/final_integration/external/ |
| External Benchmark Figures | results/final_integration/external/figures/ |
| CNN Deployment Assessment | results/final_integration/image_cnn/cnn_full/deployment_assessment.json |
| Demo Preparation | data_tools/prepare_demo_samples.py |

### 33.3. Final Benchmark Figures

| STT | File | Status |
|---|---|---|
| 01 | 01_image_pilot_metrics.png | PASS |
| 02 | 02_image_full_metrics.png | PASS |
| 03 | 03_audio_full_metrics.png | PASS |
| 04 | 04_image_full_balanced_accuracy.png | PASS |
| 05 | 05_image_full_fpr.png | PASS |
| 06 | 06_image_full_confusion.png | PASS |
| 07 | 07_audio_full_confusion.png | PASS |
| 08 | 08_stage3_inference_latency.png | PASS |
| 09 | 09_external_cover_fpr.png | PASS |

Tat ca 9 bieu do Final Benchmark duoc xuat voi do phan giai 300 DPI.

### 33.4. External Benchmark Figures

| File | Status |
|---|---|
| audio_cover_comparison.png | PASS |
| final_inference_time.png | PASS |
| fpr_reduction.png | PASS |
| image_cover_comparison.png | PASS |
| image_cover_confusion.png | PASS |

Tat ca 5 bieu do External Benchmark duoc xuat voi do phan giai 180 DPI.

### 33.5. Van de phat hien va xu ly

Trong qua trinh kiem tra truc quan, bieu do External Cover FPR su dung chu thich original GPU metrics cho CNN Full E1.

Chu thich nay khong phu hop vi External Benchmark Final duoc thuc hien bang CPU.

Cac thay doi:

- Bo sung tham so note cho ham single_metric().
- Giu nguyen chu thich cua cac bieu do nghien cuu GPU.
- Cap nhat chu thich CPU cho bieu do 08 va 09.
- Giu nguyen trang thai PASS_WITH_WARNING.
- Loai bo thiet lap grid trung lap.
- Chuan hoa khoang trang trong ma nguon.

Chu thich moi:

CNN Full E1: CPU inference; deployment PASS_WITH_WARNING.

Khong thay doi checkpoint, threshold, inference engine hoac ket qua thuc nghiem.

### 33.6. Tao lai bieu do

Lenh:

`python -m benchmarks.final_figures`

Ket qua:

- Generated figures: 9/9.
- Updated figures: 08 and 09.
- Unchanged figures: 7/7.
- Figure generation: PASS.

### 33.7. Kiem thu sau khi cap nhat

| Verification | Result |
|---|---|
| Python Syntax | PASS |
| Benchmark Regression | 31/31 PASS |
| Regression Runtime | 2.39 seconds |
| Final Benchmark Visual Review | 9/9 PASS |
| PNG File Integrity | 14/14 PASS |
| Git Tracked Figures | 14/14 PASS |
| Git Diff Check | PASS |

Kiem tra PNG bao gom kha nang doc file, kich thuoc anh, thong tin DPI va trang thai Git tracking.

### 33.8. Gioi han

- External Benchmark chi danh gia du lieu Cover.
- Inference latency duoc tong hop tu cac lan kiem thu lich su, khong phai benchmark dong thoi trong dieu kien kiem soat.
- CNN Full E1 van co strict consistency FAIL va deployment PASS_WITH_WARNING.
- Kiem tra truc quan khong thay the kiem thu so lieu tu dong.

### 33.9. Ket luan

Final Benchmark Figure Review: PASS.

Final Figure Integrity: 14/14 PASS.

Benchmark Regression: 31/31 PASS.

Figure Handover Evidence: READY.

Cac bieu do da duoc kiem tra va co the su dung trong bao cao, slide va tai lieu ban giao trong pham vi ket qua da xac minh.


## 34. Final Browser Verification and UI Refinement

### 34.1. Muc tieu

Kiem tra giao dien lan cuoi truoc khi ban giao he thong StegaDetect, xu ly cac loi hien thi va canh bao trinh duyet.

### 34.2. Van de phat hien

- Favicon chua duoc khai bao, gay loi HTTP 404.
- 25 hinh anh lazy-loaded chua co thuoc tinh width va height.
- Nguy co dich chuyen bo cuc khi tai hinh anh (CLS).

### 34.3. Noi dung xu ly

- Tao static/favicon.ico.
- Khai bao favicon trong templates/index.html.
- Bo sung ham figure_dimensions trong app.py.
- Su dung Pillow de doc kich thuoc goc cua cac bieu do hop le.
- Bo sung width va height trong 4 template:
  - benchmark.html
  - optimization.html
  - external.html
  - external_final.html
- Giu nguyen CSS va cau truc Responsive hien tai.
- Khoi dong lai Flask de ap dung thay doi Backend.

### 34.4. Ket qua kiem tra

| Hang muc | Ket qua |
|---|---|
| Python version | 3.14.2 |
| Dependency check | PASS |
| Python compile | PASS |
| Git diff check | PASS |
| Favicon HTTP | 200 OK |
| Benchmark image dimensions | 10/10 PASS |
| Optimization image dimensions | 6/6 PASS |
| External image dimensions | 4/4 PASS |
| External Final image dimensions | 5/5 PASS |
| Total image dimensions | 25/25 PASS |
| Browser Console | 0 errors |
| Browser Issues | 0 issues |
| Full Regression Test | 430/430 PASS |
| Regression duration | 125.04 seconds |
| Mobile External Final visual review | PASS |

### 34.5. Pham vi thay doi

Cac thay doi chi lien quan den hien thi giao dien va toi uu tai hinh anh.

Khong thay doi:

- Model checkpoint.
- Classification threshold.
- Inference Engine.
- Dataset va metadata.
- Benchmark metrics.
- Ket qua nghien cuu goc.
- Trang thai CNN PASS_WITH_WARNING.

### 34.6. Gioi han kiem tra

Mobile Responsive duoc kiem tra bang Chrome DevTools, chua kiem tra tren thiet bi di dong that.

Mot so chu trong bieu do co kich thuoc nho tren man hinh Mobile. Cac bieu do Benchmark va Optimization chua duoc mo lai day du trong lan kiem tra truc quan cuoi.

### 34.7. Ket luan

Da xu ly loi favicon va 25 canh bao kich thuoc hinh anh. Toan bo 430 regression tests deu PASS. Giao dien san sang cho buoc ra soat tai lieu va ban giao cuoi cung.