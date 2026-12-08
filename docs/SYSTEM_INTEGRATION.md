
# STEGADETECT – SYSTEM INTEGRATION & EVALUATION

## 1. Thông tin chung

- Dự án: StegaDetect.
- Thành viên phụ trách: TV5 – Nhiên.
- Vai trò: System Integration & Evaluation.
- Nhánh phát triển: feature/system.
- Nhánh tích hợp: dev.
- Trạng thái: Tích hợp hoàn thành 4/4 mô hình trên Codespaces.

## 2. Mục tiêu

Xây dựng hệ thống phát hiện thông tin ẩn trong ảnh
và âm thanh bằng cách tích hợp các mô hình của
nhóm vào một ứng dụng thống nhất.

Các mục tiêu chính:

- Kiểm tra mã nguồn và khả năng tương thích.
- Chuẩn hóa đầu vào và đầu ra của mô hình.
- Xây dựng Inference Engine dùng chung.
- Kết nối mô hình với Flask Backend.
- Xây dựng giao diện phân tích ảnh và âm thanh.
- Kiểm thử chức năng và tích hợp hệ thống.
- Đánh giá, so sánh hiệu quả các mô hình.
- Lưu tài liệu và minh chứng thực nghiệm.

## 3. Kiến trúc hệ thống

```mermaid
flowchart TD
    A[User] --> B[Frontend]
    B --> C[Flask Backend]
    C --> D[Inference Engine]
    D --> E[Input Validation]
    E --> F{Model Selection}
    F --> G[SPAM + XGBoost]
    F --> H[SRM + XGBoost]
    F --> I[Yedroudj-Net]
    F --> J[Audio XGBoost]
    G --> K[Prediction Interface]
    H --> K
    I --> K
    J --> K
    K --> C
    C --> B
```

Hệ thống được chia thành các lớp:

1. Presentation Layer: HTML, CSS, JavaScript.
2. Application Layer: Flask Backend.
3. Inference Layer: Model Registry và Inference Engine.
4. Model Layer: Các mô hình Image ML, CNN và Audio.
5. Evaluation Layer: Metrics, benchmark và báo cáo.

## 4. Cấu trúc các module tích hợp

| Module | Chức năng |
|---|---|
| app.py | Backend và xử lý HTTP request |
| templates/index.html | Giao diện người dùng |
| static/css/style.css | Thiết kế giao diện |
| static/js/app.js | Xử lý tương tác phía client |
| inference/engine.py | Điều phối các mô hình |
| inference/validate.py | Kiểm tra dữ liệu đầu vào |
| inference/audio_detector.py | Inference Audio |
| models/predict_image_ml.py | Inference Image ML |
| models/predict_image_cnn.py | Inference CNN |
| evaluation/interface.py | Interface dự đoán chung |
| evaluation/metrics.py | Các chỉ số đánh giá |
| evaluation/splits.py | Phân chia dữ liệu theo nhóm |
| benchmarks/system_benchmark.py | Benchmark thống nhất |
| benchmarks/system_report.py | Tổng hợp kết quả |
| tests/test_system_integration.py | Kiểm thử tích hợp |
| requirements-system.txt | Dependencies đã kiểm tra |
| docs/DATA_AUDIT.md | Báo cáo kiểm tra dữ liệu |

## 5. Quy trình tích hợp

### 5.1. Bước 1 – Đồng bộ mã nguồn

Đồng bộ các module đã được tích hợp vào nhánh dev
từ các thành viên phụ trách dữ liệu, Image ML,
Image CNN và Audio.

Nhánh feature/system được cập nhật từ dev trước
khi triển khai tích hợp hệ thống.

Các thao tác Git tham khảo:

    git checkout dev
    git pull origin dev
    git checkout feature/system
    git merge dev

Không phát triển trực tiếp trên nhánh main.

### 5.2. Bước 2 – Kiểm tra môi trường

Kiểm tra phiên bản Python, thư viện và khả năng
import các module.

Môi trường tích hợp đã kiểm tra:

- Python 3.14.2.
- Linux x86_64.
- GitHub Codespaces.
- CPU: 2 logical CPUs.
- XGBoost 3.2.0.
- PyTorch 2.15.0.
- Flask 3.1.3.

Kiểm tra dependency:

    python --version
    python -m pip check

Kết quả: Không phát hiện xung đột dependency
trong môi trường hiện tại.

Thông tin chi tiết được lưu tại:

    docs/environment/packages.txt
    docs/environment/system_info.txt

Việc cài đặt lại trên môi trường hoàn toàn mới
chưa được xác minh.

### 5.3. Bước 3 – Chuẩn hóa dữ liệu đầu vào

#### Image

- Ảnh grayscale 8-bit.
- Kích thước 256 x 256 pixels.
- Định dạng hỗ trợ: PGM, PNG, BMP, TIFF.
- Không resize ảnh sau quá trình nhúng.
- Không tự động chuyển RGB sang grayscale.

#### Audio

- Định dạng WAV.
- PCM 16-bit.
- Mono.
- Sample rate: 16000 Hz.
- Duration: 3 giây.
- Tổng số mẫu âm thanh: 48000 samples.

#### Quy định chung

- Kích thước file tối đa: 50 MiB.
- Kiểm tra định dạng và nội dung file.
- Kiểm tra sự tương thích giữa file và mô hình.
- Từ chối dữ liệu không đúng quy chuẩn.

Các chức năng kiểm tra được triển khai tại:

    inference/validate.py

### 5.4. Bước 4 – Chuẩn hóa đầu ra

Các mô hình sử dụng Prediction Interface
được định nghĩa trong evaluation/interface.py.

Cấu trúc kết quả:

| Thuộc tính | Ý nghĩa |
|---|---|
| label | Nhãn dự đoán |
| score | Điểm dự đoán Stego |
| model_name | Tên mô hình |
| elapsed_sec | Thời gian inference |

Quy ước:

- Cover = 0.
- Stego = 1.
- Score nằm trong khoảng [0, 1].
- Score không mặc nhiên là xác suất đã hiệu chỉnh.
- Threshold được lấy từ cấu hình mô hình.
- Không tối ưu threshold trên tập Test.

Quy tắc phân loại:

    score >= threshold: Stego
    score < threshold: Cover

### 5.5. Bước 5 – Xây dựng Inference Engine

Module:

    inference/engine.py

Inference Engine đóng vai trò trung gian giữa
Backend và các mô hình phát hiện ẩn mã.

Các chức năng chính:

- MODEL_REGISTRY: Danh sách mô hình.
- missing_files(): Kiểm tra file mô hình còn thiếu.
- list_models(): Trả về danh sách và trạng thái.
- get_detector(): Khởi tạo và lưu cache mô hình.
- predict_file(): Kiểm tra và thực hiện dự đoán.
- get_threshold(): Lấy threshold của mô hình.

Model Registry giúp Backend sử dụng một cơ chế
điều phối thống nhất thay vì gọi trực tiếp từng
mô hình.

Trạng thái available chỉ xác nhận các file cần
thiết tồn tại, không thay thế kiểm thử load model.

### 5.6. Bước 6 – Tích hợp Image ML

Hai mô hình được tích hợp:

- SPAM-686 + XGBoost.
- Full SRM + XGBoost.

Sử dụng class ImageMLDetector tại:

    models/predict_image_ml.py

SPAM model directory:

    models/image_ml_spam_benchmark/

SRM model directory:

    models/image_ml_srm_pilot/

Inference Engine lựa chọn feature extractor
tương ứng với model_id.

Quy trình:

    Image
    -> Input Validation
    -> Feature Extraction
    -> XGBoost
    -> Stego Score
    -> Threshold
    -> Prediction

SPAM sử dụng 686 đặc trưng.
Full SRM sử dụng 34671 đặc trưng.

Số luồng XGBoost được chuẩn hóa thành n_jobs=2
để phù hợp với môi trường Codespaces hiện tại.

### 5.7. Bước 7 – Tích hợp Image CNN

Mô hình: Yedroudj-Net.

Module inference:

    models/predict_image_cnn.py

Class:

    ImageCNNDetector

Các file cần thiết:

    models/image_cnn/best_model.pth
    models/image_cnn/yedroudj_config.json

CNN đã được khai báo trong Model Registry.

Trạng thái hiện tại: COMPLETED trên Codespaces.

CNN được huấn luyện lại trên Kaggle GPU và
triển khai inference trên Codespaces CPU.

Thông tin checkpoint:

- Model: Yedroudj-Net (ALL).
- Training groups: 1000.
- Epochs: 60.
- Seed: 42.
- Best epoch: 54.
- Threshold: 0.3107031583786011.
- Checkpoint load: PASS.
- Inference Engine: PASS.
- Web Integration: PASS.

File ZIP được xác minh SHA256:

    341431e22f575413e67c50da092eaa3fd2b1022680a58beaafcfcc88b12f28a2

Checkpoint và config đã được đối chiếu
với file gốc sau khi giải nén.

Kết quả huấn luyện được lưu riêng tại:

    results/image_cnn/baseline_all_1000_tv5/

Không ghi đè kết quả trước đó của TV3.

Checkpoint .pth được chia sẻ riêng,
không commit trực tiếp vào repository.

Checkpoint và config phải thuộc cùng một lần
huấn luyện. Không sử dụng kết quả benchmark cũ
để đại diện cho checkpoint mới.

Kết quả đối chiếu Kaggle GPU và Codespaces CPU:

- Matched samples: 81/81.
- Same group: 81/81.
- Same actual label: 81/81.
- Same predicted label: 81/81.
- Same score within tolerance: 81/81.
- Absolute tolerance: 1e-5.
- Maximum absolute difference: 8.344650268554688e-06.

Cross-environment consistency: PASS.

### 5.8. Bước 8 – Tích hợp Audio

Mô hình chính: Audio XGBoost Baseline.

Module:

    inference/audio_detector.py

Class:

    AudioDetector

Các file mô hình:

    models/audio_xgboost.json
    models/audio_config.json

Quy trình:

    Audio
    -> Input Validation
    -> Audio Feature Extraction
    -> XGBoost
    -> Stego Score
    -> Threshold
    -> Prediction

Audio Baseline sử dụng 31 đặc trưng.

Audio Extended sử dụng 64 đặc trưng và được
đánh giá bổ sung trong System Benchmark.

Phiên bản Extended chưa được đưa vào giao diện.

### 5.9. Bước 9 – Kết nối Flask Backend

Module:

    app.py

Backend thực hiện:

1. Nhận file và model_id từ người dùng.
2. Kiểm tra mô hình được lựa chọn.
3. Kiểm tra sự tồn tại của file mô hình.
4. Kiểm tra định dạng file tải lên.
5. Chuẩn hóa tên file bằng secure_filename.
6. Lưu file vào thư mục tạm.
7. Gọi predict_file() của Inference Engine.
8. Nhận Prediction và threshold.
9. Trả kết quả về giao diện.
10. Tự động dọn thư mục tạm.

Các lỗi được xử lý và hiển thị thông báo phù hợp.

Ứng dụng sử dụng Flask development server,
chưa triển khai production server.

### 5.10. Bước 10 – Xây dựng giao diện

Các file giao diện:

    templates/index.html
    static/css/style.css
    static/js/app.js

Chức năng:

- Upload ảnh và âm thanh.
- Lựa chọn mô hình.
- Hiển thị hướng dẫn định dạng đầu vào.
- Hiển thị trạng thái mô hình.
- Vô hiệu hóa mô hình thiếu file cần thiết.
- Hiển thị trạng thái đang phân tích.
- Hiển thị kết quả Cover hoặc Stego.
- Hiển thị score, threshold và thời gian xử lý.
- Hiển thị thông báo lỗi.

Giao diện hỗ trợ bố cục responsive.

## 6. Quy chuẩn đánh giá

### 6.1. Dataset

Image:

- Zenodo 4884116.
- 10000 Cover.
- 10000 WOW.
- 10000 S-UNIWARD.
- Payload: 0.4 bpp.

Audio:

- LibriSpeech dev-clean.
- 5067 Cover.
- 15201 Stego.
- Payload: 0.1, 0.2, 0.4 bit/sample.

Tổng số mẫu: 50268.

### 6.2. Data splitting

Dữ liệu được phân chia theo group_id với tỷ lệ
mục tiêu 70/15/15 cho Train, Validation và Test.

Các mẫu thuộc cùng nhóm không được xuất hiện
đồng thời trong nhiều tập dữ liệu.

- Image: 10000 nhóm ảnh.
- Audio: 40 nhóm người nói.

Kết quả kiểm tra metadata và split:

- Không trùng sample_id.
- Không phát hiện group leakage trong split.
- Metadata khớp với danh sách split.

Chi tiết tại docs/DATA_AUDIT.md.

Việc kiểm tra split không tự nó chứng minh toàn
bộ quá trình huấn luyện không có data leakage.

### 6.3. Evaluation metrics

- Accuracy.
- Precision.
- Recall.
- F1-score.
- ROC-AUC.
- Specificity.
- Balanced Accuracy.
- False Positive Rate.
- False Negative Rate.
- Detection Error.
- Confusion Matrix.
- Inference latency.

Không chỉ sử dụng Accuracy do tập dữ liệu
Cover và Stego có số lượng không cân bằng.

## 7. Kiểm thử hệ thống

### 7.1. Automated testing

Các lệnh kiểm thử:

    python -m pytest tests/ -q

    python -m pytest tests/test_system_integration.py -v

Kết quả đã ghi nhận:

Final Regression Test ngày 08/12/2026:

- Full test suite: 238/238 PASS (42.88 giây).
- System Integration: 23/23 PASS (11.98 giây).
- CNN Integration với checkpoint thật: PASS.
- Dependency Check: PASS.

Cơ chế xử lý thiếu checkpoint CNN đã được
kiểm tra ở giai đoạn trước tích hợp.

### 7.2. Manual testing

Kiểm thử upload và dự đoán:

- SPAM: 3 mẫu.
- SRM: 3 mẫu.
- Audio Baseline: 4 mẫu.
- CNN: 4 mẫu, gồm kiểm thử bổ sung Cover.

Tổng cộng 14/14 lượt xử lý thành công.

Trong đó 10/14 lượt cho nhãn phân loại đúng.

Giao diện đã được xác nhận hiển thị cả hai
trạng thái Cover và Stego.

Mẫu Cover bổ sung được chọn để kiểm thử
nhánh hiển thị, không dùng để tính Accuracy.

Đây là kiểm thử chức năng trên các mẫu được chọn,
không phải kết quả đánh giá Accuracy chính thức.

### 7.3. Exception testing

Đã kiểm tra:

- Không chọn file.
- Định dạng không hỗ trợ.
- Ảnh RGB.
- Ảnh sai kích thước.
- Audio sai thời lượng.
- File không tương thích với mô hình.
- File bị lỗi.
- File vượt kích thước cho phép.
- CNN thiếu checkpoint.

Kết quả: 9/9 trường hợp được xử lý đúng.

## 8. System Benchmark

### 8.1. Quy trình

Module:

    benchmarks/system_benchmark.py

Các mô hình ảnh được đánh giá trên cùng
81 mẫu Test, gồm 27 Cover và 54 Stego.

Các mô hình âm thanh được đánh giá trên
3060 mẫu Test, gồm 765 Cover và 2295 Stego.

Mỗi mô hình sử dụng threshold đã được xác định
từ Validation.

Không thay đổi threshold trong quá trình Test.

Các mô hình có thể sử dụng số lượng dữ liệu
huấn luyện khác nhau.

### 8.2. Kết quả Image ML và CNN

| Metric | SPAM | SRM | CNN |
|---|---:|---:|---:|
| Samples | 81 | 81 | 81 |
| Accuracy | 0.666667 | 0.740741 | 0.827160 |
| Precision | 0.684932 | 0.720000 | 0.794118 |
| Recall | 0.925926 | 1.000000 | 1.000000 |
| F1 | 0.787402 | 0.837209 | 0.885246 |
| ROC-AUC | 0.635802 | 0.743484 | 0.876543 |
| Balanced Accuracy | 0.537037 | 0.611111 | 0.740741 |
| Specificity | 0.148148 | 0.222222 | 0.481481 |
| Mean inference (ms) | 74.364381 | 67.049090 | 184.410132 |

CNN đạt hiệu quả phân loại tốt nhất trên
tập Test chung hiện tại nhưng có thời gian
inference trung bình cao hơn hai mô hình ML.

Confusion Matrix:

| Model | TN | FP | FN | TP |
|---|---:|---:|---:|---:|
| SPAM | 4 | 23 | 4 | 50 |
| SRM | 6 | 21 | 0 | 54 |
| CNN | 13 | 14 | 0 | 54 |

CNN vẫn cảnh báo nhầm 14/27 mẫu Cover.

Kết quả này không đại diện cho toàn bộ
4500 mẫu Test trong thực nghiệm Kaggle.

### 8.3. Kết quả Audio

| Metric | Baseline | Extended |
|---|---:|---:|
| Samples | 3060 | 3060 |
| Accuracy | 0.744118 | 0.721242 |
| Precision | 0.757143 | 0.752451 |
| Recall | 0.969935 | 0.936383 |
| F1 | 0.850430 | 0.834401 |
| ROC-AUC | 0.513614 | 0.511370 |
| Balanced Accuracy | 0.518301 | 0.506100 |
| Specificity | 0.066667 | 0.075817 |
| Mean inference (ms) | 25.965201 | 45.361133 |

### 8.4. Consistency testing

Đối chiếu kết quả inference với các kết quả
thực nghiệm trước khi tích hợp.

| Model | Matched predictions | Status |
|---|---:|---|
| SPAM | 81/81 | PASS |
| SRM | 81/81 | PASS |
| Audio Baseline | 3060/3060 | PASS |
| Audio Extended | 3060/3060 | PASS |
| CNN | 81/81 | PASS |

Tổng cộng: 6363/6363 lượt dự đoán nhất quán.

Sai số score cho phép:

- Image ML và Audio: 1e-6.
- CNN GPU/CPU: 1e-5.

Sai lệch score CNN tối đa:
8.344650268554688e-06.

Sai lệch score Audio tối đa:
5.960464477539063e-08.

Consistency không đồng nghĩa với Accuracy 100%.

### 8.5. Báo cáo tự động

Module:

    benchmarks/system_report.py

Lệnh chạy:

    python -m benchmarks.system_report

Báo cáo sơ bộ được giữ lại tại:

    results/system_benchmark/report/20261208T040249042257Z/

Báo cáo tổng hợp sau tích hợp CNN:

    results/system_benchmark/report/20261208T061153020437Z/

Lệnh tạo báo cáo đầy đủ:

    python -m benchmarks.system_report --cnn-run 20261208T060849601192Z

Sản phẩm:

- 6 file báo cáo.
- 10 biểu đồ.
- Bảng Metrics.
- Confusion Matrix.
- ROC Curve.
- Biểu đồ thời gian inference.
- Phân tích embedding method.
- Phân tích payload.

Báo cáo đã bao gồm 5 cấu hình thực nghiệm.

Đã xác nhận tồn tại đủ 10 biểu đồ PNG.
Đã kiểm tra trực quan 5 biểu đồ ảnh mới.
Năm biểu đồ audio mới chưa được kiểm tra
trực quan lại.

## 9. Hướng dẫn chạy hệ thống

### 9.1. Cài đặt dependencies

Sử dụng môi trường Python tương thích với
requirements-system.txt.

    python -m pip install -r requirements-system.txt
    python -m pip check

Lệnh cài đặt là hướng dẫn tái lập môi trường,
chưa được kiểm chứng trên môi trường sạch.

### 9.2. Chuẩn bị dữ liệu

Thực hiện theo:

    docs/DATA_GUIDE.md

Đảm bảo dữ liệu và metadata sử dụng đúng
đường dẫn quy định trong dự án.

Dữ liệu raw và processed không được đưa toàn bộ
lên GitHub.

### 9.3. Chạy ứng dụng

    python app.py

Truy cập:

    http://127.0.0.1:5000

Trong GitHub Codespaces, sử dụng Ports và
mở forwarded port 5000.

Giữ port ở chế độ Private khi phát triển.

### 9.4. Chạy benchmark

    python -m benchmarks.system_benchmark --model spam
    python -m benchmarks.system_benchmark --model srm
    python -m benchmarks.system_benchmark --model audio
    python -m benchmarks.system_benchmark --model audio_extended

Sau khi CNN được tích hợp:

    python -m benchmarks.system_benchmark --model cnn

Mỗi lần benchmark tạo thư mục timestamp riêng,
không ghi đè kết quả trước đó.

### 9.5. Tạo báo cáo

    python -m benchmarks.system_report

Sau khi có CNN benchmark, sử dụng:

    python -m benchmarks.system_report --cnn-run RUN_ID

Thay RUN_ID bằng tên thư mục benchmark CNN
đã được xác nhận.

## 10. Ưu điểm

- Kiến trúc module hóa.
- Interface dự đoán thống nhất.
- Có khả năng tích hợp nhiều mô hình.
- Kiểm tra dữ liệu trước inference.
- Quản lý và tái sử dụng detector bằng cache.
- Có cơ chế xử lý ngoại lệ.
- Có giao diện minh họa trực quan.
- Benchmark và báo cáo có thể tái tạo.
- Có kiểm thử tự động và kiểm thử tích hợp.

## 11. Hạn chế

- Checkpoint CNN cần được phân phối riêng cho thành viên.
- Tập Test chung Image ML còn nhỏ.
- Các mô hình có tỷ lệ False Positive cao.
- Audio ROC-AUC gần mức phân loại ngẫu nhiên.
- Dữ liệu chưa đại diện đầy đủ tình huống thực tế.
- Thời gian inference phụ thuộc môi trường chạy.
- Chưa xác định nguyên nhân đầy đủ của biến động
  thời gian inference SPAM.
- Chưa kiểm tra cài đặt trên môi trường sạch.
- Chưa triển khai production server.

## 12. Hướng phát triển

- Hoàn thiện quy trình phân phối checkpoint CNN.
- Mở rộng dữ liệu thực nghiệm.
- Cải thiện khả năng phân biệt Cover và Stego.
- Giảm tỷ lệ cảnh báo nhầm.
- Tối ưu thời gian inference.
- Đánh giá thêm các phương pháp nhúng và payload.
- Kiểm tra khả năng tổng quát hóa.
- Hoàn thiện quy trình triển khai ứng dụng.

## 13. Trạng thái bàn giao

| Hạng mục | Trạng thái |
|---|---|
| Kiểm tra code | Completed |
| Chuẩn hóa interface | Completed |
| Input Validation | Completed |
| Inference Engine | Completed |
| Image ML Integration | Completed |
| Audio Integration | Completed |
| CNN Integration | Completed on Codespaces |
| Flask Backend | Completed |
| Frontend | Completed |
| Automated Testing | 238/238 PASS |
| System Benchmark | Completed - 5 configurations |
| System Report | Completed |
| Documentation | Completed |
| Final Regression Test | PASS |
| Pull Request vào dev | Pending |

Tích hợp và kiểm thử cuối đã hoàn thành
trên môi trường Codespaces hiện tại.

Các công việc bàn giao còn lại:

- Integration Note đã hoàn thành: docs/INTEGRATION_NOTE.md.
- Chia sẻ checkpoint CNN cho thành viên.
- Kiểm chứng cài đặt trên môi trường sạch.
- Commit, push và Pull Request vào dev.
