# StegaDetect - Image & Audio Steganalysis System

**Final System Integration - Stage 3**

- Model configurations: 10/10 available.
- Regression tests: 430/430 PASS.
- Clean clone verification: PASS.
- External Cover Evaluation: COMPLETE.
- Final integration status: PASS_WITH_WARNING.

## 1. Giới thiệu

StegaDetect là hệ thống phát hiện thông tin ẩn trong ảnh và âm thanh bằng các phương pháp Machine Learning và Deep Learning.

Hệ thống tích hợp các mô hình Steganalysis thông qua Inference Engine dùng chung, cung cấp giao diện Web để phân tích dữ liệu, so sánh hiệu quả mô hình và trình bày kết quả thực nghiệm.

Dự án được xây dựng phục vụ mục đích nghiên cứu và học tập.

## 2. Mục tiêu

- Phát hiện và phân loại dữ liệu Cover/Stego.
- Nghiên cứu các phương pháp trích xuất đặc trưng ảnh và âm thanh.
- So sánh Machine Learning và Deep Learning.
- Đánh giá ảnh hưởng của mất cân bằng dữ liệu và ngưỡng phân loại.
- Chuẩn hóa quy trình huấn luyện, đánh giá và triển khai.
- Tích hợp các mô hình vào một hệ thống thống nhất.
- Đánh giá khả năng tổng quát hóa trên dữ liệu bên ngoài.
- Kiểm tra khả năng tái triển khai hệ thống.

## 3. Kiến trúc hệ thống

### Research Pipeline

```mermaid
flowchart TD
    A[Dataset] --> B[Preprocessing]
    B --> C[Group-based Splitting]
    C --> D[Feature Extraction / CNN]
    D --> E[Model Training]
    E --> F[Validation and Threshold Selection]
    F --> G[Test Evaluation]
    G --> H[Benchmark and Comparison]
    H --> I[Model Integration]
```

### Inference Pipeline

```mermaid
flowchart TD
    A[Upload Image or Audio] --> B[Input Validation]
    B --> C[Model Selection]
    C --> D[Unified Inference Engine]
    D --> E[Feature Extraction / CNN]
    E --> F[Stego Score]
    F --> G[Classification Threshold]
    G --> H[Cover or Stego]
    H --> I[Flask Web Interface]
```

## 4. Các mô hình tích hợp

Hệ thống cuối cùng cung cấp 10 cấu hình mô hình, chia thành ba nhóm.

| Model ID | Model | Modality | Group |
|---|---|---|---|
| spam | SPAM-686 + XGBoost | Image | Baseline |
| srm | Full SRM + XGBoost | Image | Baseline |
| cnn | Yedroudj-Net | Image | Baseline |
| audio | Audio XGBoost | Audio | Baseline |
| spam_optimized | SPAM E5 | Image | Pilot Optimization |
| srm_optimized | SRM E3 | Image | Pilot Optimization |
| spam_full | SPAM Full E3 | Image | Stage 3 |
| srm_full | SRM Full E3 | Image | Stage 3 |
| cnn_full | Yedroudj-Net Full E1 | Image | Stage 3 |
| audio_optimized | Audio XGBoost E4 | Audio | Stage 3 |

Tất cả 10 cấu hình đều khả dụng và đã kiểm tra khả năng tải mô hình.

Audio XGBoost Extended được giữ lại phục vụ benchmark nghiên cứu, không thuộc 10 cấu hình triển khai trên giao diện.

CNN Full E1 có trạng thái triển khai PASS_WITH_WARNING do sai lệch một nhãn giữa kết quả GPU gốc và CPU triển khai.

## 5. Công nghệ sử dụng

| Thành phần | Công nghệ |
|---|---|
| Programming | Python |
| Data Processing | NumPy, Pandas, SciPy |
| Machine Learning | Scikit-learn, XGBoost |
| Deep Learning | PyTorch |
| Image Features | SPAM, SRM, Sealwatch |
| Image Processing | Pillow |
| Audio Processing | Librosa, SoundFile |
| Backend | Flask |
| Frontend | HTML, CSS, JavaScript |
| Visualization | Matplotlib |
| Testing | Pytest |
| Development | GitHub, GitHub Codespaces |

## 6. Cấu trúc dự án

```text
Steganalysis/
├── app.py
├── benchmarks/
├── data/
├── data_tools/
├── docs/
│   └── environment/
├── evaluation/
├── features/
├── inference/
├── models/
├── notebooks/
├── results/
│   └── final_integration/
│       ├── audio/
│       ├── benchmark/
│       ├── external/
│       ├── image_cnn/
│       └── image_ml/
├── static/
├── templates/
├── tests/
├── requirements.txt
├── requirements-system.txt
└── README.md
```

## 7. Dataset

### 7.1. Image Dataset

Nguồn: Zenodo 4884116.

| Class | Samples |
|---|---:|
| Cover | 10000 |
| WOW | 10000 |
| S-UNIWARD | 10000 |
| Total | 30000 |

- Format: PGM grayscale 8-bit.
- Image size: 256 x 256 pixels.
- Payload: 0.4 bpp.

Dataset: https://zenodo.org/records/4884116

### 7.2. Audio Dataset

Nguồn: LibriSpeech dev-clean.

| Class | Samples |
|---|---:|
| Cover | 5067 |
| LSB 0.1 | 5067 |
| LSB 0.2 | 5067 |
| LSB 0.4 | 5067 |
| Total | 20268 |

- Format: WAV PCM 16-bit.
- Channel: Mono.
- Sample rate: 16000 Hz.
- Duration: 3 seconds.

Dataset: https://www.openslr.org/12

### 7.3. Data Splitting

| Modality | Train | Validation | Test | Total |
|---|---:|---:|---:|---:|
| Image | 21000 | 4500 | 4500 | 30000 |
| Audio | 14224 | 2984 | 3060 | 20268 |
| Total | 35224 | 7484 | 7560 | 50268 |

Dữ liệu được chia theo group_id với tỷ lệ mục tiêu 70/15/15.

- Image: phân nhóm theo ảnh gốc.
- Audio: phân nhóm theo người nói.
- Không để cùng group_id xuất hiện ở nhiều split.
- Các phương án cân bằng dữ liệu chỉ áp dụng trên Train.
- Validation và Test được giữ nguyên.

### 7.4. External Dataset

| Dataset | Modality | Class | Samples |
|---|---|---|---:|
| BOWS2 | Image | Cover | 50 |
| LibriSpeech test-clean | Audio | Cover | 50 |
| Total | | | 100 |

External Benchmark hiện chỉ đánh giá dữ liệu Cover.

Tài liệu:

- [DATA_GUIDE](docs/DATA_GUIDE.md)
- [DATA_AUDIT](docs/DATA_AUDIT.md)
- [TV1_DATASET_HANDOVER](docs/TV1_DATASET_HANDOVER.md)

## 8. Quy ước nghiên cứu

- Cover = 0.
- Stego = 1.
- Score Stego thuộc khoảng [0, 1].
- Score không mặc nhiên là xác suất đã hiệu chỉnh.
- Score không đại diện cho tỷ lệ payload.
- Ngưỡng phân loại được lựa chọn trên Validation.
- Không lựa chọn mô hình hoặc threshold dựa trên Test.
- Image và Audio được đánh giá riêng.
- Không sử dụng Accuracy làm chỉ số đánh giá duy nhất.

Các chỉ số đánh giá:

- Accuracy.
- Precision.
- Recall.
- F1-score.
- ROC-AUC.
- Balanced Accuracy.
- Specificity.
- False Positive Rate.
- False Negative Rate.
- Confusion Matrix.
- Inference Time.

Interface chung được định nghĩa tại evaluation/interface.py.

## 9. Quy chuẩn dữ liệu đầu vào

### Image

- Grayscale 8-bit.
- Kích thước 256 x 256 pixels.
- PGM, PNG, BMP hoặc TIFF.
- Không resize ảnh sau quá trình nhúng.

### Audio

- WAV PCM 16-bit.
- Mono.
- Sample rate: 16000 Hz.
- Thời lượng: 3 giây.

Kích thước file tối đa: 50 MiB.

Hệ thống kiểm tra dữ liệu đầu vào trước khi thực hiện inference.

## 10. Cài đặt môi trường

### 10.1. Môi trường đã kiểm thử

- GitHub Codespaces.
- Linux x86_64.
- Python 3.14.2.
- PyTorch 2.15.0+cu132.
- CUDA available: False.
- Inference device: CPU.

### 10.2. Cài đặt dependencies

```bash
python -m pip install -r requirements-system.txt
python -m pip check
```

File requirements.txt được giữ lại cho quy trình phát triển chung của nhóm.

File requirements-system.txt ghi nhận các phiên bản thư viện chính đã được kiểm thử trong môi trường tích hợp.

Thông tin môi trường:

- [System Information](docs/environment/system_info.txt)
- [Installed Packages](docs/environment/packages.txt)

Lưu ý: việc cài đặt dependencies từ đầu trong môi trường hoàn toàn mới chưa được xác minh. Clean clone được kiểm thử bằng môi trường Python hiện có.

## 11. Chuẩn bị dữ liệu demo

Các dataset dung lượng lớn và thư mục data/demo_samples không được đưa trực tiếp lên GitHub.

Để tái lập bộ dữ liệu demo, cần chuẩn bị đúng năm file nguồn sau:

| Demo sample | Source path |
|---|---|
| cover_3.pgm | data/raw/zenodo/cover/cover/3.pgm |
| suniward_3.pgm | data/raw/zenodo/Suniward/stego/3.pgm |
| wow_3.pgm | data/raw/zenodo/Wow/stego/3.pgm |
| audio_cover.wav | data/processed/audio/cover/1462/aud_1462-170138-0000_s0.wav |
| audio_lsb_01.wav | data/processed/audio/lsb_0.1/1462/aud_1462-170138-0000_s0.wav |

Sau khi chuẩn bị các file nguồn:

```bash
python -m data_tools.prepare_demo_samples
```

Kết quả dự kiến:

```text
DEMO PREPARATION: 5/5 PASS
```

Script thực hiện:

- Kiểm tra sự tồn tại của file nguồn.
- Xác minh SHA256.
- Sao chép dữ liệu vào data/demo_samples.
- Kiểm tra tính toàn vẹn sau khi sao chép.
- Hỗ trợ chạy lại mà không ghi đè dữ liệu khác nội dung.

Script không tự động tải dataset hoặc tạo lại toàn bộ dữ liệu nghiên cứu.

Chi tiết: [prepare_demo_samples.py](data_tools/prepare_demo_samples.py).

## 12. Chạy ứng dụng

```bash
python app.py
```

Truy cập:

http://127.0.0.1:5000

Nếu sử dụng GitHub Codespaces:

1. Mở tab PORTS.
2. Kiểm tra port 5000.
3. Chọn Open in Browser.
4. Giữ port ở chế độ Private khi phát triển.

### Chức năng giao diện

- Upload ảnh hoặc âm thanh.
- Lựa chọn một trong 10 cấu hình mô hình.
- Kiểm tra định dạng dữ liệu đầu vào.
- Hiển thị kết quả Cover/Stego.
- Hiển thị score, threshold và inference time.
- Xem trước ảnh đầu vào.
- Hiển thị waveform và phát lại âm thanh.
- Hiển thị trạng thái mô hình.
- Hiển thị quy trình xử lý.
- Baseline Evaluation Dashboard.
- Image ML Optimization Dashboard.
- External Pilot Evaluation Dashboard.
- Stage 3 Evaluation Dashboard.
- External Benchmark Final Dashboard.
- Hiển thị bảng số liệu và biểu đồ nghiên cứu.
- Responsive layout cho Desktop và Mobile.

## 13. Kết quả thực nghiệm Baseline và Pilot

### 13.1. Image Baseline

Tập Test chung gồm 81 mẫu: 27 Cover và 54 Stego.

| Model | Accuracy | F1 | ROC-AUC | Balanced Accuracy |
|---|---:|---:|---:|---:|
| SPAM | 66.67% | 78.74% | 63.58% | 53.70% |
| SRM | 74.07% | 83.72% | 74.35% | 61.11% |
| Yedroudj-Net | 82.72% | 88.52% | 87.65% | 74.07% |

### 13.2. Image ML Pilot Optimization

Thực nghiệm 12 cấu hình E0-E5 cho SPAM và SRM.

| Model | Baseline BA | Optimized BA | Improvement |
|---|---:|---:|---:|
| SPAM E0 -> E5 | 53.70% | 61.11% | +7.41 pp |
| SRM E0 -> E3 | 61.11% | 67.59% | +6.48 pp |

Cấu hình được lựa chọn dựa trên Balanced Accuracy của Validation.

Kết quả Pilot chỉ đại diện cho tập Test gồm 81 mẫu và không được so sánh trực tiếp với kết quả Full Dataset như một thực nghiệm cùng điều kiện.

### 13.3. Audio Baseline

Tập Test gồm 3060 mẫu: 765 Cover và 2295 Stego.

| Model | Accuracy | F1 | ROC-AUC | Balanced Accuracy |
|---|---:|---:|---:|---:|
| Audio Baseline | 74.41% | 85.04% | 51.36% | 51.83% |
| Audio Extended | 72.12% | 83.44% | 51.14% | 50.61% |

ROC-AUC của Audio gần 0.5, cho thấy khả năng phân biệt hai lớp còn hạn chế.

## 14. Kết quả Stage 3

### 14.1. Image Full Dataset

Tập Test chung gồm 4500 mẫu: 1500 Cover và 3000 Stego.

| Model | Balanced Accuracy | ROC-AUC | FPR |
|---|---:|---:|---:|
| CNN Baseline TV5 | 67.73% | 81.02% | 59.53% |
| SPAM Full E3 | 64.87% | 73.65% | 37.27% |
| SRM Full E3 | 75.25% | 85.82% | 27.73% |
| CNN Full E1 | 71.98% | 82.61% | 23.73% |

Nhận xét:

- SRM Full E3 có Balanced Accuracy và ROC-AUC cao nhất trong nhóm Image Full được so sánh.
- CNN Full E1 có FPR thấp nhất trong nhóm trên.
- Kết quả CNN Full E1 trong bảng là kết quả thực nghiệm GPU gốc của TV3.
- Kết quả triển khai CPU được đánh giá riêng.
- Không lựa chọn mô hình dựa trên một chỉ số duy nhất.

### 14.2. Audio Optimization

| Model | Balanced Accuracy | ROC-AUC | FPR |
|---|---:|---:|---:|
| Audio Baseline | 51.83% | 51.36% | 93.33% |
| Audio Extended | 50.61% | 51.14% | 92.42% |
| Audio E4 | 51.26% | 51.36% | 52.81% |

Audio E4 giảm FPR khoảng 40.52 điểm phần trăm so với Baseline.

Tuy nhiên, Recall giảm đáng kể và Balanced Accuracy không được cải thiện. Việc giảm cảnh báo nhầm tạo ra sự đánh đổi với khả năng phát hiện Stego.

### 14.3. Inference Time

| Model | Mean inference time |
|---|---:|
| SPAM Full E3 | 2.12 ms |
| SRM Full E3 | 60.36 ms |
| CNN Full E1 | 130.71 ms |
| Audio E4 | 17.09 ms |

Các giá trị được tổng hợp từ những lần kiểm thử triển khai đã ghi nhận, không phải benchmark đồng thời trong điều kiện tài nguyên được kiểm soát tuyệt đối.

## 15. Inference Consistency

| Model | Test samples | Matching labels | Strict status | Deployment status |
|---|---:|---:|---|---|
| SPAM Full E3 | 4500 | 4500 | PASS | PASS |
| SRM Full E3 | 4500 | 4500 | PASS | PASS |
| CNN Full E1 | 4500 | 4499 | FAIL | PASS_WITH_WARNING |
| Audio E4 | 3060 | 3060 | PASS | PASS |
| Total | 16560 | 16559 | 3/4 PASS | 4/4 assessed |

Tỷ lệ nhất quán nhãn tổng hợp: khoảng 99.994%.

Inference Consistency đo mức độ trùng khớp giữa kết quả thực nghiệm và kết quả triển khai, không phải Accuracy của mô hình.

### 15.1. CNN Full E1 Deployment Assessment

- Original environment: GPU.
- Deployment environment: Codespaces CPU.
- Threshold: 0.5282148122787476.
- Matching labels: 4499/4500.
- Label agreement: 99.9778%.
- Score matches within tolerance 0.001: 4500/4500.
- Maximum score difference: approximately 0.00076756.
- Near-threshold mismatches: 1.
- Strict consistency: FAIL.
- Deployment status: PASS_WITH_WARNING.

Mẫu sai lệch có score nằm gần ngưỡng phân loại.

Nguyên nhân chính xác chưa được xác định; kết quả phù hợp với khả năng có sai khác tính toán giữa các môi trường.

Tiêu chí chấp nhận triển khai được xác lập sau khi quan sát sai lệch, không thay thế tiêu chí kiểm thử nghiêm ngặt ban đầu.

Checkpoint và threshold không bị thay đổi để loại bỏ sai lệch.

### 15.2. CNN GPU và CPU

| Metric | Original GPU | Deployment CPU |
|---|---:|---:|
| Accuracy | 70.5556% | 70.5333% |
| Balanced Accuracy | 71.9833% | 71.9500% |
| ROC-AUC | 82.6118% | 82.6103% |
| FPR | 23.7333% | 23.8000% |
| TN | 1144 | 1143 |
| FP | 356 | 357 |
| FN | 969 | 969 |
| TP | 2031 | 2031 |

Kết quả GPU gốc được giữ nguyên trong báo cáo nghiên cứu.

## 16. External Benchmark Final

External Benchmark sử dụng 100 mẫu Cover riêng biệt:

- 50 ảnh BOWS2.
- 50 âm thanh LibriSpeech test-clean.
- 10 cấu hình mô hình.
- 500 lượt dự đoán.

| Model | External FPR |
|---|---:|
| SPAM Baseline | 98% |
| SPAM Pilot E5 | 40% |
| SPAM Full E3 | 68% |
| SRM Baseline | 100% |
| SRM Pilot E3 | 66% |
| SRM Full E3 | 64% |
| CNN Baseline | 86% |
| CNN Full E1 | 40% |
| Audio Baseline | 92% |
| Audio E4 | 56% |

### So sánh Baseline và Stage 3

| Model | Baseline FPR | Stage 3 FPR | Reduction |
|---|---:|---:|---:|
| SPAM | 98% | 68% | 30 pp |
| SRM | 100% | 64% | 36 pp |
| CNN | 86% | 40% | 46 pp |
| Audio | 92% | 56% | 36 pp |

External Evaluation Status: COMPLETE.

Kết quả cho thấy các cấu hình Stage 3 giảm tỷ lệ cảnh báo nhầm trên tập Cover bên ngoài đã kiểm tra.

Do chưa có External Stego, không thể đánh giá đầy đủ Recall, F1, Balanced Accuracy hoặc ROC-AUC trên tập này.

Không khẳng định khả năng tổng quát hóa hoàn toàn chỉ dựa trên kết quả Cover-only.

## 17. Checkpoint và Model Configuration

Các checkpoint và configuration cần thiết cho 10 cấu hình triển khai đã được đưa vào repository.

CNN Baseline:

```text
models/image_cnn/best_model.pth
models/image_cnn/yedroudj_config.json
```

CNN Full E1:

```text
models/image_cnn_optimization/E1_balanced_full/
├── best_model.pth
├── yedroudj_config.json
└── selection.json
```

Checkpoint và configuration phải thuộc cùng một cấu hình mô hình tương thích và đến từ nguồn đáng tin cậy.

Hệ thống kiểm tra các file cần thiết trước khi cho phép sử dụng mô hình.

Không cần huấn luyện lại các mô hình đã tích hợp để chạy demo.

## 18. Kiểm thử hệ thống

Sau khi chuẩn bị dependencies và dữ liệu demo:

```bash
python -m pytest tests/ -q
```

Kiểm thử riêng System Integration và Final UI:

```bash
python -m pytest tests/test_system_integration.py tests/test_final_ui.py -v
```

### Final Regression Results

| Testing | Result |
|---|---|
| Full Regression | 430/430 PASS |
| Failed Tests | 0 |
| Skipped Tests | 0 |
| Model Registry | 10/10 PASS |
| Model Loading | 10/10 PASS |
| Technical Inference Smoke Test | 20/20 PASS |
| System Integration | 27/27 PASS |
| Final UI Regression | 19/19 PASS |
| HTTP Route Verification | 9/9 PASS |
| Dependency Check | PASS |
| Desktop and Mobile Manual Checklist | 18/18 PASS |
| Final Browser Console | 0 errors |
| Final Browser Issues | 0 issues |
| Favicon HTTP Verification | 200 OK |
| Lazy Image Dimensions | 25/25 PASS |
| Post-UI Regression | 430/430 PASS |
| Post-UI Regression Runtime | 125.04 seconds |

Technical Smoke Test xác nhận 20 lượt inference thực thi đúng giao diện kỹ thuật, không có nghĩa cả 20 mẫu đều được phân loại chính xác.

Trong smoke test, 14/20 mẫu được phân loại đúng.

Mobile UI được kiểm tra bằng Chrome DevTools tại viewport 390 x 844 pixels, chưa kiểm tra trên thiết bị di động thật.

## 19. Reproducibility

Clean clone được tạo từ repository local tại commit 30ac118.

| Verification | Result |
|---|---|
| Clean Clone | PASS |
| Initial Repository Size | 134 MB |
| Tracked Model File Integrity | 76/76 SHA256 MATCH |
| Model Registry | 10/10 PASS |
| Source Sample Preparation | 5/5 PASS |
| Demo Sample Preparation | 5/5 PASS |
| Full Regression | 430/430 PASS |
| Clean Clone Runtime | 34.77 seconds |
| Flask Homepage | HTTP 200 |
| Stage 3 Dashboard | PASS |
| External Final Dashboard | PASS |
| Dependency Resolution | Dry-run PASS |
| Git Working Tree | Clean |
| Final Repository Size | 136 MB |

Bản clone chỉ cần năm file nguồn demo phù hợp để thực hiện bộ regression test đã ghi nhận, không cần sao chép toàn bộ dataset.

Các giới hạn:

- Sử dụng môi trường Python đã cài đặt.
- Chưa xác minh fresh dependency installation.
- Chưa tái lập toàn bộ quá trình huấn luyện.
- Dữ liệu demo phụ thuộc vào nguồn dataset.
- Chưa xác minh quyền phân phối lại dữ liệu demo.
- Clean clone được thực hiện từ repository local trước khi push.

## 20. Final Benchmark và báo cáo

Các module tổng hợp kết quả:

```bash
python -m benchmarks.final_sample_audit
python -m benchmarks.final_benchmark
python -m benchmarks.final_latency
python -m benchmarks.final_figures
python -m benchmarks.final_report
```

Các module sử dụng kết quả thực nghiệm và minh chứng đã lưu. Không mặc nhiên thực hiện lại toàn bộ quá trình huấn luyện hoặc inference trên dataset gốc.

### Final Benchmark Artifacts

- [Final Benchmark Report](results/final_integration/benchmark/final_benchmark_report.md)
- [All Metrics](results/final_integration/benchmark/all_metrics.csv)
- [Benchmark Summary](results/final_integration/benchmark/summary.json)
- [Image Pilot Comparison](results/final_integration/benchmark/image_pilot_comparison.csv)
- [Image Full Comparison](results/final_integration/benchmark/image_full_comparison.csv)
- [Audio Full Comparison](results/final_integration/benchmark/audio_full_comparison.csv)
- [Inference Consistency](results/final_integration/benchmark/inference_consistency.csv)
- [Latency Comparison](results/final_integration/benchmark/latency_comparison.csv)
- [Sample Audit](results/final_integration/benchmark/sample_audit.csv)
- [Sample Audit Summary](results/final_integration/benchmark/sample_audit_summary.json)

### External Benchmark Artifacts

- [External Summary](results/final_integration/external/summary.json)
- [External All Metrics](results/final_integration/external/all_metrics.csv)
- [External Image Metrics](results/final_integration/external/image_metrics.csv)
- [External Audio Metrics](results/final_integration/external/audio_metrics.csv)
- [External Comparison](results/final_integration/external/comparison.csv)

Final Benchmark tổng hợp 12 cấu hình thực nghiệm thuộc các nhóm Image Pilot, Image Full và Audio Full.

Các cấu hình benchmark lịch sử không đồng nhất với 10 cấu hình đang triển khai trên giao diện.

## 21. Tài liệu dự án

| Document | Description |
|---|---|
| [DATA_GUIDE](docs/DATA_GUIDE.md) | Hướng dẫn dữ liệu |
| [DATA_AUDIT](docs/DATA_AUDIT.md) | Kiểm tra dữ liệu |
| [TV1_DATASET_HANDOVER](docs/TV1_DATASET_HANDOVER.md) | Bàn giao Dataset Stage 3 |
| [IMAGE_ML](docs/IMAGE_ML.md) | Image Machine Learning |
| [IMAGE_CNN](docs/IMAGE_CNN.md) | Image Deep Learning |
| [AUDIO_ML](docs/AUDIO_ML.md) | Audio Steganalysis |
| [SYSTEM_INTEGRATION](docs/SYSTEM_INTEGRATION.md) | Quy trình tích hợp hệ thống |
| [INTEGRATION_NOTE](docs/INTEGRATION_NOTE.md) | Nhật ký tích hợp, kiểm thử và bàn giao |
| [Environment](docs/environment/) | Môi trường thực nghiệm |
| [Final Benchmark Report](results/final_integration/benchmark/final_benchmark_report.md) | Báo cáo tổng hợp cuối |

INTEGRATION_NOTE.md ghi nhận các bước kết nối, kiểm tra, xử lý vấn đề và xác minh kết quả trong quá trình phát triển.

## 22. Phân công thành viên

| Member | Responsibility |
|---|---|
| TV1 | Dataset & Preprocessing |
| TV2 | Image Machine Learning |
| TV3 | Image Deep Learning |
| TV4 | Audio Steganalysis |
| TV5 | System Integration & Evaluation |

## 23. Nhánh làm việc

- main: Phiên bản ổn định.
- dev: Nhánh tích hợp trong quá trình phát triển.
- feature/data: Dataset và preprocessing.
- feature/image-ml: Image Machine Learning.
- feature/image-cnn: Image Deep Learning.
- feature/audio: Audio Steganalysis.
- feature/system: System Integration & Evaluation.
- feature/system-v3: Tích hợp và tối ưu giai đoạn trước.
- feature/image-ml-optimization: Image ML Optimization.
- feature/system-final: Final System Integration.

Các thay đổi cuối được bàn giao thông qua Pull Request và review của nhóm.

Không phát triển trực tiếp trên main.

## 24. Trạng thái dự án

### Completed

- [x] Dataset và metadata.
- [x] Group-based data splitting.
- [x] Dataset Stage 3 audit.
- [x] Image ML Baseline.
- [x] Image ML Pilot Optimization.
- [x] Image ML Full Optimization.
- [x] CNN Baseline Integration.
- [x] CNN Full Integration with Deployment Assessment.
- [x] Audio Baseline.
- [x] Audio Optimization.
- [x] Unified Inference Engine.
- [x] Input Validation.
- [x] Flask Backend.
- [x] Web Interface.
- [x] External Pilot Evaluation.
- [x] External Final Cover Evaluation.
- [x] Final Benchmark.
- [x] Final Benchmark Report and Figures.
- [x] Full Regression Test.
- [x] Model File Integrity Verification.
- [x] Demo Sample Preparation.
- [x] Clean Clone Verification.
- [x] Dependency Resolution Dry-run.
- [x] Desktop UI Verification.
- [x] Mobile Responsive Verification.
- [x] Integration Documentation.

### Pending or Not Verified

- [ ] Fresh Environment Installation.
- [ ] Full Training Reproduction.
- [ ] External Stego Evaluation.
- [ ] Physical Mobile Device Testing.
- [ ] Final Pull Request and Team Review.

## 25. Hạn chế và hướng phát triển

- Các mô hình vẫn tồn tại False Positive và False Negative.
- Audio ROC-AUC gần mức phân loại ngẫu nhiên.
- Giảm FPR có thể làm giảm Recall.
- External Benchmark hiện chỉ có Cover.
- CNN Full E1 có một sai lệch nhãn giữa GPU và CPU.
- Tiêu chí chấp nhận triển khai CNN được xác lập sau khi quan sát sai lệch.
- Chưa xác minh cài đặt từ môi trường hoàn toàn mới.
- Chưa tái lập toàn bộ quá trình huấn luyện.
- Chưa kiểm thử trên nhiều thiết bị và trình duyệt thực tế.
- Cần mở rộng phương pháp nhúng, payload và dataset.
- Cần cải thiện khả năng tổng quát hóa và hiệu quả inference.

StegaDetect chưa được xác nhận phù hợp cho triển khai production.

## 26. Kết luận

StegaDetect đã tích hợp thành công 10 cấu hình mô hình phát hiện ẩn mã ảnh và âm thanh trong một hệ thống thống nhất.

Hệ thống cung cấp giao diện phân tích dữ liệu, dashboard nghiên cứu, kết quả benchmark, tài liệu tích hợp và quy trình kiểm thử có thể tái lập trong phạm vi đã xác minh.

- Model Availability: 10/10.
- Full Regression: 430/430 PASS.
- Stage 3 Matching Labels: 16559/16560.
- External Cover Predictions: 500.
- Clean Clone Verification: PASS.
- Final System Integration: PASS_WITH_WARNING.

Trạng thái PASS_WITH_WARNING phản ánh giới hạn nhất quán của CNN Full E1 và không được diễn giải thành việc tất cả mô hình đạt độ chính xác tuyệt đối.