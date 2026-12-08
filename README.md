
# StegaDetect - Image & Audio Steganalysis System

## 1. Giới thiệu

StegaDetect là hệ thống phát hiện thông tin ẩn
trong ảnh và âm thanh bằng các phương pháp
Machine Learning và Deep Learning.

Hệ thống tích hợp nhiều mô hình phát hiện ẩn mã
thông qua Inference Engine dùng chung và cung cấp
giao diện Web để phân tích dữ liệu.

## 2. Mục tiêu

- Phát hiện và phân loại dữ liệu Cover/Stego.
- So sánh các phương pháp Steganalysis.
- Chuẩn hóa quy trình huấn luyện và đánh giá.
- Tích hợp các mô hình vào một ứng dụng thống nhất.
- Đánh giá hiệu quả và thời gian xử lý.

## 3. Pipeline

```mermaid
flowchart TD
    A[Dataset] --> B[Preprocessing]
    B --> C[Feature Extraction / CNN]
    C --> D[Model Training]
    D --> E[Benchmark]
    E --> F[Evaluation]
    F --> G[Inference Engine]
    G --> H[Flask Application]
```

## 4. Các mô hình

| Model | Modality | Status |
|---|---|---|
| SPAM-686 + XGBoost | Image | Integrated |
| Full SRM + XGBoost | Image | Integrated |
| Yedroudj-Net | Image | Integrated |
| Audio XGBoost Baseline | Audio | Integrated |
| Audio XGBoost Extended | Audio | Benchmark only |

Audio Extended được sử dụng trong thực nghiệm
mở rộng, chưa tích hợp vào giao diện.

## 5. Công nghệ sử dụng

- Python
- NumPy, Pandas, SciPy
- Scikit-learn
- XGBoost
- PyTorch
- Sealwatch
- Pillow
- Librosa, SoundFile
- Flask
- HTML, CSS, JavaScript
- Matplotlib
- Pytest

## 6. Cấu trúc dự án

    Steganalysis/
    ├── app.py
    ├── benchmarks/
    ├── data/
    ├── data_tools/
    ├── docs/
    ├── evaluation/
    ├── features/
    ├── inference/
    ├── models/
    ├── notebooks/
    ├── results/
    ├── static/
    │   ├── css/
    │   └── js/
    ├── templates/
    ├── tests/
    ├── requirements.txt
    ├── requirements-system.txt
    └── README.md

## 7. Dataset

### Image

- Zenodo 4884116.
- 10000 Cover.
- 10000 WOW.
- 10000 S-UNIWARD.
- Payload: 0.4 bpp.
- Tổng số mẫu: 30000.

Nguồn:
https://zenodo.org/records/4884116

### Audio

- LibriSpeech dev-clean.
- 5067 Cover.
- 15201 Stego.
- Payload: 0.1, 0.2, 0.4 bit/sample.
- Tổng số mẫu: 20268.

Nguồn:
https://www.openslr.org/12

Hướng dẫn chuẩn bị dữ liệu:
[DATA_GUIDE.md](docs/DATA_GUIDE.md).

## 8. Quy ước chung

- Cover = 0, Stego = 1.
- Mỗi mô hình trả về score Stego trong [0, 1].
- Score không mặc nhiên là xác suất đã hiệu chỉnh.
- Interface chung: evaluation/interface.py.
- Chia dữ liệu 70/15/15 theo group_id.
- Không để cùng group_id xuất hiện ở nhiều split.
- Ngưỡng phân loại được chọn trên Validation.
- Test chỉ sử dụng để đánh giá cuối.
- Ảnh và âm thanh benchmark riêng.
- Không thay đổi threshold dựa trên kết quả Test.

Chi tiết kiểm tra dữ liệu:
[DATA_AUDIT.md](docs/DATA_AUDIT.md).

## 9. Quy chuẩn đầu vào

### Image

- Grayscale 8-bit.
- Kích thước 256 x 256 pixels.
- PGM, PNG, BMP hoặc TIFF.
- Không resize sau quá trình nhúng.

### Audio

- WAV PCM 16-bit.
- Mono.
- Sample rate: 16000 Hz.
- Thời lượng: 3 giây.

Kích thước file tối đa: 50 MiB.

## 10. Cài đặt

### Môi trường tích hợp đã kiểm tra

- GitHub Codespaces.
- Python 3.14.2.
- Linux x86_64.

Cài đặt dependencies cho hệ thống tích hợp:

```bash
python -m pip install -r requirements-system.txt
python -m pip check
```

File requirements.txt được giữ lại cho quy trình
phát triển chung của nhóm.

requirements-system.txt ghi nhận các phiên bản
thư viện đã được kiểm tra trong môi trường
tích hợp hiện tại.

Việc cài đặt trên môi trường hoàn toàn mới
chưa được xác minh.

## 11. Chạy ứng dụng

```bash
python app.py
```

Truy cập:

http://127.0.0.1:5000

Nếu sử dụng GitHub Codespaces:

1. Mở tab Ports.
2. Kiểm tra port 5000.
3. Mở forwarded address.
4. Giữ port ở chế độ Private khi phát triển.

### Chức năng giao diện

- Upload ảnh hoặc âm thanh.
- Lựa chọn mô hình phân tích.
- Kiểm tra dữ liệu đầu vào.
- Hiển thị Cover hoặc Stego.
- Hiển thị score và threshold.
- Hiển thị thời gian inference.
- Hiển thị trạng thái mô hình.
- Xử lý và thông báo lỗi.

## 12. Checkpoint CNN

CNN yêu cầu hai file:

    models/image_cnn/best_model.pth
    models/image_cnn/yedroudj_config.json

Checkpoint và config phải thuộc cùng một lần
huấn luyện và đến từ nguồn đáng tin cậy.

CNN đã được huấn luyện lại trên Kaggle GPU
và tích hợp thành công trên Codespaces CPU.

Checkpoint được xác minh SHA256 và kiểm tra
tính nhất quán giữa hai môi trường.

- Model: Yedroudj-Net (ALL).
- Threshold: 0.3107031583786011.
- Checkpoint inference: PASS.
- Cross-environment consistency: 81/81 PASS.

Checkpoint best_model.pth không được commit
trực tiếp lên GitHub do quy định .gitignore.
Thành viên cần nhận checkpoint từ nguồn
chia sẻ đáng tin cậy của nhóm.

Kết quả huấn luyện mới được lưu tại:

    results/image_cnn/baseline_all_1000_tv5/

Không ghi đè kết quả huấn luyện trước đó của TV3.

Giao diện sẽ vô hiệu hóa mô hình khi thiếu
các file cần thiết.

## 13. Kiểm thử

Chạy toàn bộ test:

```bash
python -m pytest tests/ -q
```

Chạy riêng kiểm thử tích hợp:

```bash
python -m pytest tests/test_system_integration.py -v
```

### Kết quả đã ghi nhận

| Testing | Result |
|---|---|
| Full Test Suite | 238/238 PASS |
| System Integration | 23/23 PASS |
| Manual Integration | 14/14 successful |
| Exception Handling | 9/9 PASS |
| Prediction Consistency | 6363/6363 PASS |

Final Regression Test sau tích hợp CNN:

- Full Test Suite: 238/238 PASS (42.88 giây).
- System Integration: 23/23 PASS (11.98 giây).
- CNN Integration: PASS.
- Dependency Check: PASS.
- Manual UI: 14/14 lượt xử lý thành công.

Kiểm thử ngoại lệ 9/9 được thực hiện trước
khi bổ sung checkpoint CNN.

Consistency và Integration PASS không đồng
nghĩa với Accuracy 100%.

## 14. Benchmark

### Image

```bash
python -m benchmarks.system_benchmark --model spam
python -m benchmarks.system_benchmark --model srm
```

Sau khi chuẩn bị CNN checkpoint:

```bash
python -m benchmarks.system_benchmark --model cnn
```

### Audio

```bash
python -m benchmarks.system_benchmark --model audio
python -m benchmarks.system_benchmark --model audio_extended
```

### Tổng hợp báo cáo

```bash
python -m benchmarks.system_report
```

Bổ sung CNN vào báo cáo:

```bash
python -m benchmarks.system_report --cnn-run RUN_ID
```

RUN_ID là tên thư mục benchmark CNN đã xác nhận.

System Report sử dụng các run ID được chỉ định
trong module để tránh lấy nhầm kết quả.

## 15. Kết quả thực nghiệm sơ bộ

### Image - Common Test Set

81 mẫu: 27 Cover và 54 Stego.

| Model | Accuracy | F1 | ROC-AUC | Balanced Acc. |
|---|---:|---:|---:|---:|
| SPAM | 66.67% | 78.74% | 63.58% | 53.70% |
| SRM | 74.07% | 83.72% | 74.35% | 61.11% |
| Yedroudj-Net | 82.72% | 88.52% | 87.65% | 74.07% |

### Audio - Common Test Set

3060 mẫu: 765 Cover và 2295 Stego.

| Model | Accuracy | F1 | ROC-AUC | Balanced Acc. |
|---|---:|---:|---:|---:|
| Baseline | 74.41% | 85.04% | 51.36% | 51.83% |
| Extended | 72.12% | 83.44% | 51.14% | 50.61% |

### Nhận xét

- SRM có hiệu quả phân loại tốt hơn SPAM
  trên tập Test chung hiện tại.
- Audio Baseline có hiệu quả tổng thể tốt hơn
  Audio Extended.
- Các mô hình còn tỷ lệ cảnh báo nhầm cao.
- Audio ROC-AUC gần mức phân loại ngẫu nhiên.
- Không sử dụng Accuracy làm chỉ số duy nhất.
- Yedroudj-Net có ROC-AUC và Balanced Accuracy
  cao nhất trên tập Test ảnh chung gồm 81 mẫu.
- CNN phát hiện đúng 54/54 mẫu Stego nhưng
  vẫn cảnh báo nhầm 14/27 mẫu Cover.
- CNN có thời gian inference trung bình
  184.41 ms trên Codespaces CPU.
- Kết quả chỉ đại diện cho tập Test hiện tại,
  không khẳng định khả năng tổng quát hóa.

## 16. Tài liệu dự án

| Document | Description |
|---|---|
| [DATA_GUIDE](docs/DATA_GUIDE.md) | Hướng dẫn dữ liệu |
| [DATA_AUDIT](docs/DATA_AUDIT.md) | Kiểm tra dữ liệu |
| [IMAGE_ML](docs/IMAGE_ML.md) | Image ML |
| [IMAGE_CNN](docs/IMAGE_CNN.md) | Image CNN |
| [AUDIO_ML](docs/AUDIO_ML.md) | Audio ML |
| [SYSTEM_INTEGRATION](docs/SYSTEM_INTEGRATION.md) | Quy trình tích hợp |
| [INTEGRATION_NOTE](docs/INTEGRATION_NOTE.md) | Các bước nối và hướng dẫn bàn giao |
| [Environment](docs/environment/) | Môi trường thực nghiệm |

Báo cáo và biểu đồ:

    results/system_benchmark/report/

Báo cáo tổng hợp mới nhất:

    results/system_benchmark/report/20261208T061153020437Z/

CNN benchmark run:

    results/system_benchmark/cnn/20261208T060849601192Z/

Báo cáo gồm 6 file dữ liệu và tài liệu,
10 biểu đồ, 5 cấu hình thực nghiệm.

## 17. Nhánh làm việc

- main: Phiên bản ổn định.
- dev: Nhánh tích hợp.
- feature/data: Dataset và preprocessing.
- feature/image-ml: Image Machine Learning.
- feature/image-cnn: Image Deep Learning.
- feature/audio: Audio Steganalysis.
- feature/system: System Integration & Evaluation.

Pull Request vào dev và cần ít nhất
một thành viên review.

Không phát triển trực tiếp trên main.

## 18. Phân công thành viên

| Member | Responsibility |
|---|---|
| TV1 | Dataset & Preprocessing |
| TV2 | Image Machine Learning |
| TV3 | Image Deep Learning |
| TV4 | Audio Steganalysis |
| TV5 | System Integration & Evaluation |

## 19. Trạng thái dự án

- [x] Dataset và metadata.
- [x] Data splitting.
- [x] Image ML.
- [x] Audio ML.
- [x] Inference Engine.
- [x] Input Validation.
- [x] Flask Backend.
- [x] Web Interface.
- [x] System Integration Tests.
- [x] Preliminary Benchmark.
- [x] Preliminary System Report.
- [x] Integration Documentation Draft.
- [x] CNN Checkpoint Integration (Codespaces).
- [x] Final Benchmark.
- [x] Final Regression Test.
- [ ] Clean Environment Verification.
- [x] Final Documentation.
- [ ] Final Pull Request.

## 20. Hạn chế và hướng phát triển

StegaDetect hiện là hệ thống nghiên cứu và
minh họa phục vụ học tập.

Các hướng cải thiện:

- Hoàn thiện quy trình phân phối checkpoint CNN.
- Mở rộng tập dữ liệu thực nghiệm.
- Giảm tỷ lệ False Positive.
- Cải thiện khả năng tổng quát hóa.
- Tối ưu thời gian inference.
- Đánh giá thêm phương pháp nhúng và payload.
- Hoàn thiện khả năng triển khai hệ thống.

Hệ thống chưa được xác nhận phù hợp cho
triển khai production.
