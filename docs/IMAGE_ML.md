
# StegaDetect – Image Machine Learning Module


> **Project:** StegaDetect – Image & Audio Steganalysis System
>
> **Module:** Image Machine Learning
>
> **Responsibility:** TV2
>
> **Updated:** 16/12/2026
>
> **Status:** Pilot benchmark and Full Dataset SPAM/SRM XGBoost experiments completed. System integration and cross-model evaluation are in progress.


## 1. Tổng quan và mục tiêu nghiên cứu

### 1.1. Giới thiệu

Module Image Machine Learning là một thành phần của hệ thống StegaDetect, thực hiện phát hiện ẩn mã trong ảnh số bằng phương pháp học máy dựa trên đặc trưng thống kê.

Hệ thống tập trung vào bài toán phân loại nhị phân, xác định ảnh đầu vào thuộc một trong hai lớp:

| Label | Class | Description |
|---|---|---|
| 0 | Cover | Ảnh không chứa dữ liệu nhúng |
| 1 | Stego | Ảnh chứa dữ liệu nhúng |

Hai phương pháp được triển khai và so sánh:

- SPAM-686 kết hợp XGBoost.
- Full SRM kết hợp XGBoost.

Cả hai phương pháp sử dụng thư viện Sealwatch để trích xuất đặc trưng và XGBoost để thực hiện phân loại.

### 1.2. Mục tiêu nghiên cứu

- Nghiên cứu các phương pháp phát hiện ẩn mã dựa trên đặc trưng thống kê của ảnh.
- Triển khai bộ trích xuất đặc trưng SPAM-686 và Full SRM.
- Xây dựng mô hình phân loại nhị phân bằng XGBoost.
- So sánh khả năng phát hiện ẩn mã của hai phương pháp trên cùng tập dữ liệu.
- Đánh giá sự đánh đổi giữa hiệu quả phân loại và chi phí tính toán.
- Xây dựng quy trình suy luận có khả năng tích hợp vào hệ thống StegaDetect.
- Đảm bảo tính nhất quán và khả năng tái lập kết quả thực nghiệm.

### 1.3. Phạm vi nghiên cứu

Module tập trung vào ảnh grayscale 8-bit và hai thuật toán nhúng thích nghi:

- WOW (Wavelet Obtained Weights).
- S-UNIWARD (Spatial Universal Wavelet Relative Distortion).

Bài toán nghiên cứu là phát hiện sự tồn tại của dữ liệu nhúng, không phải khôi phục nội dung thông điệp bí mật.

Module đã hoàn thành thực nghiệm Pilot gồm 600 ảnh và các thí nghiệm SPAM-686, Full SRM kết hợp XGBoost trên Full Dataset gồm 30.000 ảnh. Các kết quả Full Dataset được lưu riêng theo experiment E0–E5 của SPAM và E0–E3 của SRM. Giai đoạn tiếp theo tập trung vào tích hợp, kiểm chứng inference end-to-end và đánh giá chéo trong hệ thống StegaDetect.

## 2. Cơ sở khoa học và công trình liên quan

### 2.1. Phương pháp SPAM

SPAM (Subtractive Pixel Adjacency Matrix) được nghiên cứu bởi T. Pevny, P. Bas và J. Fridrich trong công trình:

Steganalysis by Subtractive Pixel Adjacency Matrix, IEEE Transactions on Information Forensics and Security, 2010.

DOI: https://doi.org/10.1109/TIFS.2010.2045842

Phương pháp khai thác sự phụ thuộc thống kê giữa các sai phân pixel lân cận nhằm phát hiện những thay đổi do quá trình nhúng dữ liệu gây ra.

SPAM-686 được lựa chọn làm phương pháp baseline vì có số chiều đặc trưng tương đối thấp, phù hợp với việc xây dựng mô hình học máy và đánh giá chi phí tính toán.

### 2.2. Phương pháp Spatial Rich Model

Spatial Rich Model (SRM) được nghiên cứu bởi J. Fridrich và J. Kodovsky trong công trình:

Rich Models for Steganalysis of Digital Images, IEEE Transactions on Information Forensics and Security, 2012.

DOI: https://doi.org/10.1109/TIFS.2012.2190402

SRM sử dụng nhiều nhóm bộ lọc phần dư, lượng tử hóa và thống kê đồng xuất hiện để biểu diễn các phụ thuộc thống kê phức tạp trong ảnh.

Full SRM được lựa chọn nhằm đánh giá liệu việc mở rộng không gian đặc trưng có cải thiện khả năng phát hiện ẩn mã so với SPAM-686 hay không.

### 2.3. Phương pháp XGBoost

XGBoost được giới thiệu bởi T. Chen và C. Guestrin trong công trình:

XGBoost: A Scalable Tree Boosting System, Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining, 2016.

DOI: https://doi.org/10.1145/2939672.2939785

XGBoost là phương pháp học máy dựa trên gradient boosting với các cây quyết định, có khả năng mô hình hóa những quan hệ phi tuyến giữa các đặc trưng đầu vào.

Trong nghiên cứu này, XGBoost được sử dụng làm bộ phân loại chung cho SPAM và SRM nhằm hạn chế sự khác biệt về phương pháp phân loại khi thực hiện benchmark.

Việc kết hợp SPAM hoặc SRM với XGBoost là lựa chọn thiết kế của nhóm, không phải sự tái hiện nguyên bản toàn bộ phương pháp phân loại trong các bài báo SPAM và SRM.

### 2.4. Phân biệt công trình nghiên cứu và phần triển khai

| Thành phần | Nguồn hoặc phương pháp triển khai |
|---|---|
| Nguyên lý SPAM | Pevny, Bas và Fridrich |
| Nguyên lý SRM | Fridrich và Kodovsky |
| Nguyên lý XGBoost | Chen và Guestrin |
| Bộ trích xuất SPAM và SRM | Sealwatch |
| Bộ phân loại | XGBoost Library |
| Chuẩn hóa metadata | Nhóm xây dựng |
| Feature Extraction Pipeline | Nhóm xây dựng |
| Training Pipeline | Nhóm xây dựng |
| Evaluation Pipeline | Nhóm xây dựng |
| Inference Pipeline | Nhóm xây dựng |
| Benchmark Comparison | Nhóm xây dựng |
| Automated Testing | Nhóm xây dựng |

Nhóm không tuyên bố phát minh thuật toán SPAM, SRM hoặc XGBoost.

Đóng góp của module nằm ở việc tích hợp các phương pháp đã được nghiên cứu vào một quy trình thống nhất, kiểm thử phần mềm và đánh giá thực nghiệm trong phạm vi dataset của đề tài.

## 3. Kiến trúc hệ thống Image ML

### 3.1. Kiến trúc tổng thể

```mermaid
flowchart TD
    A[Image Dataset] --> B[Metadata Adapter]
    B --> C[Metadata Validation]
    C --> D[Predefined Dataset Splits]

    D --> E[SPAM-686 Extraction]
    D --> F[Full SRM Extraction]

    E --> G[686-dimensional Features]
    F --> H[34671-dimensional Features]

    G --> I[SPAM XGBoost Training]
    H --> J[SRM XGBoost Training]

    I --> K[Validation and Threshold Selection]
    J --> L[Validation and Threshold Selection]

    K --> M[Test Evaluation]
    L --> N[Test Evaluation]

    M --> O[Benchmark Comparison]
    N --> O

    M --> P[SPAM Model Artifacts]
    N --> Q[SRM Model Artifacts]

    P --> R[Image ML Inference]
    Q --> R

    R --> S[StegaDetect System]
```

Kiến trúc gồm các phân hệ chính:

- Chuẩn hóa và kiểm tra dữ liệu.
- Trích xuất đặc trưng.
- Huấn luyện mô hình.
- Đánh giá và benchmark.
- Suy luận và tích hợp hệ thống.

Hai mô hình được huấn luyện độc lập. Module không ghép vector SPAM và SRM thành một vector đặc trưng chung.

### 3.2. Training Pipeline

```mermaid
flowchart TD
    A[Normalized Metadata] --> B[Validate Metadata]
    B --> C[Select Feature Extractor]
    C --> D[Extract Image Features]
    D --> E[Save Feature Matrix]
    E --> F[Load Predefined Splits]

    F --> G[Training Set]
    F --> H[Validation Set]
    F --> I[Test Set]

    G --> J[XGBoost Training]
    H --> J

    J --> K[Early Stopping]
    K --> L[Select Threshold on Validation]
    H --> L

    L --> M[Final Test Evaluation]
    I --> M

    M --> N[Save Model and Results]
```

Tập Train được sử dụng để huấn luyện mô hình.

Tập Validation được sử dụng để theo dõi logloss, thực hiện early stopping và lựa chọn ngưỡng phân loại.

Tập Test chỉ được sử dụng để đánh giá mô hình sau khi hoàn thành các bước huấn luyện và lựa chọn ngưỡng.

### 3.3. Inference Pipeline

```mermaid
flowchart TD
    A[Input Image] --> B[Validate Image]
    B --> C[Select Loaded Detector]

    C --> D{Feature Extractor}

    D -->|SPAM| E[Extract 686 Features]
    D -->|SRM| F[Extract 34671 Features]

    E --> G[SPAM XGBoost]
    F --> H[SRM XGBoost]

    G --> I[Stego Score]
    H --> I

    I --> J[Apply Model-specific Threshold]
    J --> K[Cover or Stego Prediction]
    K --> L[Return Prediction Result]
```

Mỗi detector sử dụng đúng bộ trích xuất đặc trưng, mô hình và ngưỡng phân loại tương ứng với cấu hình đã lưu.

### 3.4. Cấu trúc thư mục

```text
Steganalysis/
├── benchmarks/
│   ├── benchmark_spam.py
│   └── compare_image_ml.py
├── data/
│   ├── raw/
│   ├── metadata/
│   └── processed/
├── features/
│   ├── metadata_adapter.py
│   ├── spam.py
│   ├── spam_custom.py
│   ├── srm.py
│   └── extract_image_features.py
├── models/
│   ├── train_image_ml.py
│   ├── predict_image_ml.py
│   ├── image_ml_pilot/
│   ├── image_ml_spam_benchmark/
│   └── image_ml_srm_pilot/
├── evaluation/
│   ├── interface.py
│   ├── metrics.py
│   └── splits.py
├── results/
│   ├── image_ml_pilot/
│   ├── image_ml_spam_benchmark/
│   ├── image_ml_srm_pilot/
│   └── image_ml_comparison/
├── tests/
│   ├── fixtures/
│   ├── test_spam.py
│   ├── test_spam_custom.py
│   ├── test_srm.py
│   ├── test_metadata_adapter.py
│   ├── test_extract_image_features.py
│   ├── test_srm_pipeline.py
│   ├── test_train_image_ml.py
│   ├── test_train_srm.py
│   ├── test_predict_image_ml.py
│   ├── test_predict_srm.py
│   ├── test_compare_image_ml.py
│   ├── test_metrics.py
│   └── test_validate.py
└── docs/
    └── IMAGE_ML.md
```

Dataset gốc và ma trận đặc trưng được lưu cục bộ, không đưa trực tiếp lên GitHub.

Model artifacts, configuration, kết quả đánh giá và thống kê thực nghiệm pilot được lưu trong repository để hỗ trợ tích hợp và tái lập benchmark.

## 4. Môi trường phát triển

### 4.1. Phần mềm và thư viện

| Thành phần | Phiên bản |
|---|---|
| Python | 3.11.9 |
| NumPy | 2.4.6 |
| Pandas | 3.1.2 |
| Scikit-learn | 1.9.1 |
| XGBoost | 3.2.0 |
| Sealwatch | 2026.6 |
| Pillow | 13.0.0 |
| Pytest | 9.2.0 |

### 4.2. Môi trường thực nghiệm

- Nền tảng: GitHub Codespaces.
- Hệ điều hành: Linux.
- Phương thức huấn luyện: CPU.
- XGBoost CPU threads trong benchmark: 2.
- Random seed: 42.


### 4.3. Cài đặt môi trường

Môi trường thực nghiệm sử dụng Python 3.11.9 trên GitHub Codespaces.

Để đảm bảo sử dụng đúng phiên bản Python, nhóm sử dụng uv để quản lý phiên bản Python và tạo môi trường ảo.

Các lệnh cài đặt trên môi trường mới đã có uv:

```bash
uv python install 3.11.9
uv venv --python 3.11.9 --seed .venv
source .venv/bin/activate

python -m pip install -r requirements.txt
python -m pip check
python --version
```

Kết quả phiên bản Python mong đợi:

```text
Python 3.11.9
```

File requirements.txt chứa các thư viện cần thiết cho toàn bộ dự án StegaDetect.

Trong đó, Sealwatch được cố định tại phiên bản 2026.6.

Các phiên bản thư viện thực tế sử dụng trong quá trình huấn luyện được lưu trong configuration của từng mô hình.

Do requirements.txt chưa cố định toàn bộ phiên bản thư viện, việc cài đặt tại các thời điểm khác nhau có thể tạo ra môi trường phụ thuộc khác nhau.

Khi tái lập thực nghiệm, cần đối chiếu các phiên bản thư viện với bảng môi trường phát triển và configuration tương ứng.


## 5. Dataset và chuẩn hóa dữ liệu

### 5.1. Nguồn dữ liệu

Dataset ảnh do TV1 chuẩn bị từ bộ dữ liệu được công bố trên Zenodo, record 4884116.

Nguồn:

https://zenodo.org/records/4884116

Theo thông tin chuẩn bị dữ liệu của TV1, ảnh nguồn được xây dựng từ BOSSBase và có các phiên bản Cover, WOW và S-UNIWARD.

Nguồn tham khảo BOSSBase:

https://dde.binghamton.edu/download/

### 5.2. Đặc điểm dataset

| Thuộc tính | Giá trị |
|---|---|
| Modality | Image |
| Image format | PGM |
| Color mode | Grayscale |
| Bit depth | 8-bit |
| Image size | 256 x 256 |
| Cover label | 0 |
| Stego label | 1 |
| Embedding methods | WOW, S-UNIWARD |
| Stego payload | 0.4 bpp |

Ảnh được chuẩn bị trước khi đưa vào module Image ML.

Không resize, chuyển đổi màu hoặc thực hiện các phép biến đổi có khả năng làm thay đổi dấu vết nhúng sau khi tạo ảnh Stego.

### 5.3. Dataset đầy đủ và bộ Pilot

| Class | Full Dataset | Pilot Dataset |
|---|---:|---:|
| Cover | 10000 | 200 |
| WOW | 10000 | 200 |
| S-UNIWARD | 10000 | 200 |
| Total | 30000 | 600 |
| Source groups | 10000 | 200 |

Full Dataset là phạm vi dữ liệu được mô tả trong metadata do TV1 cung cấp.

Pilot Dataset là bộ dữ liệu đã được sử dụng để thực hiện trích xuất đặc trưng, huấn luyện, đánh giá và benchmark hai mô hình Image ML.

Không sử dụng kết quả Pilot để thay thế kết quả thực nghiệm trên Full Dataset.

### 5.4. Phân chia dữ liệu

Phân chia Full Dataset theo metadata:

| Split | Cover | WOW | S-UNIWARD | Total |
|---|---:|---:|---:|---:|
| Train | 7000 | 7000 | 7000 | 21000 |
| Validation | 1500 | 1500 | 1500 | 4500 |
| Test | 1500 | 1500 | 1500 | 4500 |
| Total | 10000 | 10000 | 10000 | 30000 |

Phân chia thực tế của Pilot Dataset:

| Split | Cover | WOW | S-UNIWARD | Total | Groups |
|---|---:|---:|---:|---:|---:|
| Train | 141 | 141 | 141 | 423 | 141 |
| Validation | 32 | 32 | 32 | 96 | 32 |
| Test | 27 | 27 | 27 | 81 | 27 |
| Total | 200 | 200 | 200 | 600 | 200 |

Tỷ lệ phân chia thực tế của Pilot:

- Train: 70.5%.
- Validation: 16.0%.
- Test: 13.5%.

Module sử dụng trực tiếp split được cung cấp, không tự phân chia lại dataset.

### 5.5. Metadata Adapter

Module:

```text
features/metadata_adapter.py
```

Metadata Adapter chuyển đổi metadata chung của TV1 thành định dạng tương thích với Image ML Pipeline.

Nguồn metadata:

```text
data/metadata/image_metadata.csv
data/metadata/splits.csv
```

Các trường metadata cốt lõi sau chuẩn hóa:

| Field | Description |
|---|---|
| file | Đường dẫn tương đối tính từ data/ |
| modality | Loại dữ liệu image |
| label | Nhãn 0 hoặc 1 |
| group_id | Định danh nhóm ảnh nguồn |
| source | Nguồn dataset |
| embed_method | Thuật toán nhúng |
| payload | Tỷ lệ nhúng |
| split | train, val hoặc test |

Các trường định danh và thông tin nguồn bổ sung được giữ lại để phục vụ truy vết dữ liệu.

Đối với ảnh Cover, embed_method và payload được chuẩn hóa thành giá trị trống trong schema của Image ML.

Đối với ảnh Stego, thuật toán nhúng và payload phải hợp lệ.

### 5.6. Quy trình chuẩn hóa metadata

```mermaid
flowchart TD
    A[Image Metadata CSV] --> C[Validate Input Schema]
    B[Dataset Splits CSV] --> C

    C --> D[Filter Image Modality]
    D --> E[Validate Labels and Embedding Metadata]
    E --> F[Normalize File Paths]
    F --> G[Join by Sample ID]
    G --> H[Validate Group and Split Consistency]
    H --> I{Metadata Valid}

    I -->|No| J[Raise Validation Error]
    I -->|Yes| K[Normalized Image Metadata]
```

Metadata Adapter kiểm tra:

- Các trường bắt buộc.
- Sample ID trùng lặp hoặc không hợp lệ.
- Nhãn Cover và Stego.
- Thuật toán nhúng và payload.
- Đường dẫn dữ liệu.
- Tính nhất quán giữa metadata và splits.
- Sự trùng lặp nhóm ảnh nguồn giữa các tập dữ liệu.

### 5.7. Kiểm soát Data Leakage

Ảnh Cover và các ảnh Stego được tạo từ cùng một ảnh nguồn phải thuộc cùng group_id.

Một group_id không được xuất hiện đồng thời trong nhiều tập Train, Validation hoặc Test.

```mermaid
flowchart TD
    A[Source Image Group] --> B[Cover]
    A --> C[WOW Stego]
    A --> D[S-UNIWARD Stego]

    B --> E[Same Group ID]
    C --> E
    D --> E

    E --> F{Assign Entire Group}

    F --> G[Train]
    F --> H[Validation]
    F --> I[Test]
```

Cơ chế kiểm tra group_id giúp hạn chế nguy cơ rò rỉ dữ liệu giữa các tập.

Tuy nhiên, kiểm tra metadata không chứng minh rằng dataset hoàn toàn không có ảnh trùng lặp về nội dung hoặc các dạng rò rỉ dữ liệu khác.

Khi so sánh Image ML với Image CNN, cần sử dụng cùng danh sách mẫu và cùng quy tắc phân chia dữ liệu.

### 5.8. Kiểm tra ảnh đầu vào

Các bộ trích xuất hiện tại yêu cầu ảnh grayscale 8-bit với kiểu dữ liệu uint8.

| Feature Extractor | Minimum Image Size |
|---|---|
| SPAM-686 | 4 x 4 pixels |
| Full SRM | 16 x 16 pixels |

Đây là giới hạn kiểm tra đầu vào của pipeline triển khai, không phải giới hạn lý thuyết chung của mọi phiên bản SPAM và SRM.

Hệ thống không tự động chuyển đổi ảnh RGB sang grayscale.

Khả năng đọc các định dạng ảnh khác phụ thuộc vào Pillow và điều kiện kiểm tra đầu vào. Kết quả thực nghiệm hiện tại chỉ được xác nhận trên ảnh PGM grayscale 256 x 256.

Việc chấp nhận một ảnh đầu vào không đồng nghĩa với việc mô hình đã được xác nhận có khả năng tổng quát hóa trên loại ảnh đó.

## 6. Thuật toán trích xuất đặc trưng SPAM-686

### 6.1. Nguyên lý thuật toán

SPAM (Subtractive Pixel Adjacency Matrix) là phương pháp trích xuất đặc trưng thống kê được đề xuất bởi Pevny, Bas và Fridrich [1].

Thay vì phân tích trực tiếp giá trị pixel, SPAM phân tích sự phụ thuộc giữa các sai phân pixel lân cận trong ảnh.

Ảnh tự nhiên thường tồn tại mối tương quan không gian giữa các pixel. Quá trình nhúng dữ liệu có thể làm thay đổi những mối tương quan này, mặc dù sự thay đổi khó nhận biết bằng mắt thường.

SPAM sử dụng các thống kê chuyển tiếp Markov để biểu diễn sự phụ thuộc giữa các sai phân liên tiếp.

### 6.2. Biểu diễn ảnh đầu vào

Ảnh grayscale được biểu diễn dưới dạng ma trận:

```math
I \in \{0,1,\ldots,255\}^{H \times W}
```

Trong đó:

- I: ma trận ảnh đầu vào.
- H: chiều cao ảnh.
- W: chiều rộng ảnh.
- I(i,j): giá trị pixel tại hàng i và cột j.

Trong thực nghiệm Pilot:

```math
H = W = 256
```

### 6.3. Tính sai phân pixel

Sai phân theo một hướng không gian được biểu diễn tổng quát:

```math
D_{i,j}^{(u,v)} = I_{i,j} - I_{i+u,j+v}
```

Trong đó (u,v) biểu diễn hướng giữa hai pixel lân cận.

SPAM xem xét tám hướng:

- Ngang sang phải.
- Ngang sang trái.
- Dọc xuống dưới.
- Dọc lên trên.
- Bốn hướng đường chéo.

Việc sử dụng nhiều hướng giúp biểu diễn các phụ thuộc không gian khác nhau trong ảnh.

Các phép tính chỉ thực hiện tại những vị trí có chỉ số pixel hợp lệ.

### 6.4. Giới hạn miền sai phân

Để giới hạn số trạng thái thống kê, sai phân được giới hạn trong miền:

```math
D \in [-T,T]
```

Phép giới hạn có thể biểu diễn:

```math
\widetilde{D} = \max(-T,\min(T,D))
```

Cấu hình triển khai sử dụng:

```math
T = 3
```

Do đó, miền giá trị sau khi giới hạn gồm bảy trạng thái:

```math
\{-3,-2,-1,0,1,2,3\}
```

Việc giới hạn miền sai phân giúp kiểm soát số chiều đặc trưng và tập trung vào các biến động pixel có biên độ nhỏ.

### 6.5. Thống kê chuyển tiếp Markov

Mô hình Markov bậc hai xem xét sự phụ thuộc của một trạng thái sai phân vào hai trạng thái liên tiếp.

Dạng xác suất chuyển tiếp tổng quát:

```math
M_{a,b,c}
=
P(D_{k+2}=c \mid D_k=a,D_{k+1}=b)
```

Trong đó:

- a, b, c là các trạng thái sai phân.
- k là vị trí trong chuỗi sai phân theo một hướng.

Dạng ước lượng xác suất có điều kiện:

```math
M_{a,b,c}
=
\frac{N(a,b,c)}
{\sum_{z=-T}^{T}N(a,b,z)}
```

Trong đó N(a,b,c) là số lần xuất hiện của bộ ba trạng thái tương ứng.

Công thức trên trình bày nguyên lý thống kê chuyển tiếp Markov của SPAM.

Trong triển khai thực tế, module sử dụng trực tiếp Sealwatch. Cách chuẩn hóa histogram, thứ tự trạng thái và thứ tự làm phẳng vector được xác định bởi phiên bản thư viện sử dụng.

Không giả định rằng phiên bản SPAM tự triển khai tương đương hoàn toàn với Sealwatch.

Cần phân biệt xác suất chuyển tiếp có điều kiện trong mô hình Markov của công trình gốc [1] với cách chuẩn hóa thống kê đồng xuất hiện trong triển khai Sealwatch [4].

Công thức xác suất có điều kiện ở trên được sử dụng để giải thích cơ sở lý thuyết của SPAM, không phải công thức khẳng định sự tương đương tuyệt đối với mã nguồn Sealwatch.

Trong thực nghiệm chính, nhóm sử dụng trực tiếp vector đặc trưng do Sealwatch trả về nhằm đảm bảo tính nhất quán giữa quá trình huấn luyện và suy luận.

### 6.6. Tổng hợp vector đặc trưng

Các đặc trưng theo hướng ngang và dọc được tổng hợp thành nhóm Straight.

Các đặc trưng theo hướng chéo được tổng hợp thành nhóm Diagonal.

Với T = 3, số trạng thái là:

```math
2T+1=7
```

Số tổ hợp của ba trạng thái:

```math
(2T+1)^3=7^3=343
```

Mỗi nhóm tạo ra 343 đặc trưng.

Vector SPAM cuối cùng có số chiều:

```math
d_{\text{SPAM}}=2 \times 343=686
```

Vector đầu ra:

```math
\mathbf{x}_{\text{SPAM}}\in\mathbb{R}^{686}
```

### 6.7. Lưu đồ thuật toán SPAM-686

```mermaid
flowchart TD
    A[Start] --> B[Read Grayscale Image]
    B --> C{Valid Input}

    C -->|No| D[Raise Validation Error]
    C -->|Yes| E[Compute Directional Pixel Differences]

    E --> F[Limit Difference States with T = 3]
    F --> G[Compute Directional Transition Statistics]

    G --> H[Aggregate Horizontal and Vertical Directions]
    G --> I[Aggregate Diagonal Directions]

    H --> J[343 Straight Features]
    I --> K[343 Diagonal Features]

    J --> L[Concatenate Feature Groups]
    K --> L

    L --> M[Convert to Float32]
    M --> N{686 Finite Features}

    N -->|No| D
    N -->|Yes| O[Return SPAM Feature Vector]
    O --> P[End]
```

Lưu đồ mô tả nguyên lý thuật toán kết hợp với các bước kiểm tra đầu vào và đầu ra trong module của nhóm.

### 6.8. Cấu hình triển khai

| Parameter | Value |
|---|---|
| Feature extractor | SPAM-686 |
| Backend | Sealwatch |
| Sealwatch version | 2026.6 |
| Threshold T | 3 |
| Straight features | 343 |
| Diagonal features | 343 |
| Total features | 686 |
| Output dtype | float32 |
| Minimum image size | 4 x 4 |

Module chính:

```text
features/spam.py
```

Module sử dụng API trích xuất SPAM của Sealwatch:

```python
sw.spam.extract(image, T=3, rounded=False)
```

Các nhóm đặc trưng được kết hợp thành vector 686 chiều và chuyển sang kiểu float32.

Module kiểm tra số chiều và tính hữu hạn của toàn bộ giá trị đặc trưng trước khi trả kết quả.

### 6.9. Phiên bản SPAM tự triển khai

Module:

```text
features/spam_custom.py
```

Phiên bản tự triển khai được xây dựng nhằm nghiên cứu các bước tính sai phân, thống kê Markov và tổng hợp đặc trưng.

Kết quả đối chiếu cho thấy vector đặc trưng của phiên bản tự triển khai không tương đương hoàn toàn với Sealwatch.

Do đó:

- Phiên bản tự triển khai chỉ phục vụ nghiên cứu và kiểm thử kỹ thuật.
- Sealwatch được sử dụng trong pipeline thực nghiệm chính.
- Không sử dụng kết quả từ hai cách triển khai như những vector có thể thay thế trực tiếp cho nhau.

### 6.10. Lý do lựa chọn SPAM-686

SPAM-686 được lựa chọn làm baseline vì:

- Có cơ sở khoa học từ công trình nghiên cứu đã công bố.
- Khai thác tương quan không gian giữa các pixel.
- Có số chiều đặc trưng tương đối thấp.
- Chi phí lưu trữ và tính toán thấp hơn Full SRM.
- Phù hợp với các mô hình học máy truyền thống.
- Có thư viện triển khai hỗ trợ tái lập thực nghiệm.

Hạn chế của SPAM là không gian đặc trưng tương đối nhỏ, có thể không biểu diễn đầy đủ những thay đổi phức tạp do các thuật toán nhúng thích nghi gây ra.

Khả năng phát hiện thực tế phụ thuộc vào dataset, payload và bộ phân loại sử dụng.

Trong công trình nghiên cứu gốc [1], Pevny, Bas và Fridrich sử dụng Support Vector Machine (SVM) làm bộ phân loại.

Trong đề tài này, nhóm kế thừa phương pháp biểu diễn đặc trưng SPAM-686 thông qua Sealwatch và sử dụng XGBoost thay cho SVM.

Việc lựa chọn XGBoost nhằm đáp ứng yêu cầu đề tài và tạo điều kiện so sánh SPAM-686 với Full SRM trong cùng cấu hình bộ phân loại.

Đây là phương án thực nghiệm của nhóm, không phải bản tái lập hoàn toàn mô hình phân loại trong công trình SPAM gốc.

## 7. Thuật toán trích xuất đặc trưng Full SRM

### 7.1. Nguyên lý thuật toán

Spatial Rich Model (SRM) được đề xuất bởi Fridrich và Kodovsky [2].

SRM xây dựng một không gian đặc trưng phong phú từ nhiều loại phần dư ảnh và thống kê đồng xuất hiện.

Khác với SPAM chủ yếu khai thác sai phân pixel lân cận, SRM sử dụng nhiều nhóm bộ lọc và các phép biến đổi phần dư nhằm mô tả đa dạng hơn cấu trúc thống kê của ảnh.

Các thành phần chính gồm:

- Residual extraction: trích xuất phần dư.
- Quantization: lượng tử hóa.
- Truncation: giới hạn miền giá trị.
- Co-occurrence: thống kê đồng xuất hiện.
- Symmetrization: khai thác tính đối xứng.
- Feature aggregation: tổng hợp đặc trưng.

### 7.2. Trích xuất phần dư ảnh

Phần dư tuyến tính có thể được biểu diễn tổng quát:

```math
R_k = I * K_k
```

Trong đó:

- I: ảnh đầu vào.
- K_k: bộ lọc phần dư thứ k.
- R_k: ma trận phần dư tương ứng.
- *: phép tích chập.

Ví dụ minh họa bộ lọc sai phân bậc nhất:

```math
K=[-1,1]
```

Bộ lọc này biểu diễn sự thay đổi giữa các pixel lân cận.

SRM sử dụng nhiều nhóm phần dư, bao gồm các phần dư tuyến tính và các phần dư phi tuyến được xây dựng từ những phép kết hợp như minimum và maximum.

Do đó, biểu thức tích chập trên chỉ mô tả trường hợp phần dư tuyến tính, không đại diện cho toàn bộ phép biến đổi trong Full SRM.

Mục đích của bước trích xuất phần dư là làm giảm ảnh hưởng của nội dung ảnh và tăng khả năng biểu diễn những biến động thống kê cục bộ.

### 7.3. Lượng tử hóa phần dư

Phần dư được lượng tử hóa theo bước lượng tử q.

Dạng biểu diễn tổng quát:

```math
Q_{i,j}
=
\operatorname{round}
\left(\frac{R_{i,j}}{q}\right)
```

Trong đó:

- R(i,j): giá trị phần dư.
- q: bước lượng tử.
- Q(i,j): giá trị sau lượng tử hóa.

Sử dụng nhiều bước lượng tử giúp mô tả phần dư ở các mức độ khác nhau.

Cấu hình Sealwatch trong nghiên cứu sử dụng:

```python
qs = [
    [1, 2],
    [1, 1.5, 2],
    [1, 1.5, 2],
    [1, 1.5, 2],
    [1, 1.5, 2]
]
```

Đây là cấu hình các nhóm bước lượng tử được truyền vào API Sealwatch, không phải một bước lượng tử duy nhất áp dụng cho toàn bộ bộ lọc.

### 7.4. Giới hạn phần dư

Sau khi lượng tử hóa, các giá trị phần dư được giới hạn trong miền hữu hạn.

Dạng biểu diễn tổng quát:

```math
\widetilde{Q}_{i,j}
=
\max(-T,\min(T,Q_{i,j}))
```

Trong đó T là giới hạn trạng thái của thống kê phần dư.

Các tham số nội bộ của bộ trích xuất được quản lý bởi Sealwatch.

Module của nhóm không tự xây dựng lại toàn bộ các bộ lọc và quy tắc lượng tử hóa của SRM.

### 7.5. Thống kê đồng xuất hiện

Co-occurrence biểu diễn tần suất xuất hiện đồng thời của các trạng thái phần dư liên tiếp.

Đối với một chuỗi phần dư gồm bốn trạng thái, thống kê đồng xuất hiện có thể biểu diễn:

```math
C(a,b,c,d)
=
\frac{N(a,b,c,d)}
{\sum_{u,v,w,z}N(u,v,w,z)}
```

Trong đó:

- a, b, c, d: các trạng thái phần dư đã lượng tử hóa và giới hạn.
- N(a,b,c,d): số lần xuất hiện của tổ hợp trạng thái.
- C(a,b,c,d): tần suất đồng xuất hiện đã chuẩn hóa.

Thống kê đồng xuất hiện cho phép mô tả sự phụ thuộc giữa nhiều phần dư liên tiếp thay vì chỉ phân tích từng phần dư riêng lẻ.

Đây là biểu thức minh họa thống kê đồng xuất hiện bậc bốn. Các submodel cụ thể trong SRM sử dụng những quy tắc tổng hợp và đối xứng tương ứng.

### 7.6. Đối xứng hóa và tổng hợp đặc trưng

SRM khai thác các tính đối xứng phù hợp của thống kê phần dư, chẳng hạn:

- Đối xứng dấu.
- Đối xứng khi đảo thứ tự.
- Quan hệ giữa các hướng không gian.

Các phép đối xứng giúp tổng hợp những trạng thái thống kê tương đương và giảm số chiều dư thừa.

Các nhóm thống kê được tổ chức thành nhiều submodel.

Cấu hình Full SRM sử dụng trong module tạo ra:

```math
N_{\text{submodels}}=106
```

Sau khi làm phẳng và kết hợp các submodel:

```math
d_{\text{SRM}}=34671
```

Vector đầu ra:

```math
\mathbf{x}_{\text{SRM}}
\in\mathbb{R}^{34671}
```

Số chiều 34671 là kết quả của cấu hình Full SRM cụ thể được triển khai bởi Sealwatch.

Không tính số chiều Full SRM bằng cách nhân đơn giản số submodel với một kích thước cố định, vì các submodel có cấu trúc và số chiều khác nhau.

### 7.7. Lưu đồ thuật toán Full SRM

```mermaid
flowchart TD
    A[Start] --> B[Read Grayscale Image]
    B --> C{Valid Input}

    C -->|No| D[Raise Validation Error]
    C -->|Yes| E[Apply Residual Filter Families]

    E --> F[Linear and Nonlinear Residuals]
    F --> G[Quantize Residuals]
    G --> H[Truncate Residual States]
    H --> I[Compute Co-occurrence Statistics]
    I --> J[Apply Submodel-specific Symmetries]
    J --> K[Aggregate SRM Submodels]

    K --> L{106 Submodels}

    L -->|No| D
    L -->|Yes| M[Flatten Submodels]

    M --> N[Convert to Float32]
    N --> O{34671 Finite Features}

    O -->|No| D
    O -->|Yes| P[Return Full SRM Feature Vector]

    P --> Q[End]
```

Lưu đồ trình bày nguyên lý xử lý tổng quát của SRM và các bước kiểm tra được thực hiện trong module của nhóm.

Các nhánh xử lý riêng của từng submodel được thực hiện bên trong Sealwatch.

### 7.8. Cấu hình triển khai

| Parameter | Value |
|---|---|
| Feature extractor | Full SRM |
| Backend | Sealwatch |
| Sealwatch version | 2026.6 |
| Directional | True |
| Number of submodels | 106 |
| Feature dimension | 34671 |
| Output dtype | float32 |
| Minimum image size | 16 x 16 |

Module:

```text
features/srm.py
```

API sử dụng:

```python
submodels = sw.srm.extract(
    image,
    qs=[
        [1, 2],
        [1, 1.5, 2],
        [1, 1.5, 2],
        [1, 1.5, 2],
        [1, 1.5, 2]
    ],
    directional=True
)
```

Vector đặc trưng được tạo bằng:

```python
features = np.asarray(
    sw.tools.flatten(submodels),
    dtype=np.float32
)
```

Module kiểm tra:

- Ảnh grayscale hai chiều.
- Kiểu dữ liệu uint8.
- Kích thước ảnh tối thiểu.
- Số lượng submodel bằng 106.
- Số chiều đặc trưng bằng 34671.
- Toàn bộ giá trị đặc trưng hữu hạn.

### 7.9. Kiểm chứng triển khai

Module Full SRM đã được đối chiếu với lời gọi trực tiếp API Sealwatch trên một ảnh mẫu.

Kết quả:

| Verification | Result |
|---|---|
| Number of submodels | 106 |
| Feature dimension | 34671 |
| Output dtype | float32 |
| Finite values | Passed |
| Exact feature equality | Passed |
| Maximum absolute difference | 0 |

Kết quả xác nhận wrapper của nhóm tạo ra vector tương ứng với lời gọi Sealwatch trực tiếp trong trường hợp kiểm thử.

Đây không phải kiểm chứng độc lập rằng Sealwatch tương đương tuyệt đối với mọi triển khai SRM khác hoặc với toàn bộ mã nguồn MATLAB gốc.

### 7.10. Lý do lựa chọn Full SRM

Full SRM được lựa chọn vì:

- Có nền tảng từ công trình nghiên cứu về Rich Models.
- Biểu diễn nhiều loại phần dư ảnh.
- Khai thác các phụ thuộc thống kê phức tạp.
- Phù hợp với mục tiêu benchmark đặc trưng truyền thống trong đề tài.
- Cho phép nghiên cứu sự đánh đổi giữa số chiều đặc trưng và hiệu quả phát hiện.
- Có triển khai thư viện hỗ trợ thực nghiệm.

Full SRM được sử dụng như phương pháp đối chứng có không gian đặc trưng phong phú hơn SPAM-686.

Các hạn chế:

- Số chiều đặc trưng lớn.
- Chi phí trích xuất và lưu trữ cao.
- Thời gian huấn luyện và suy luận lớn hơn trong thực nghiệm Pilot.
- Có nguy cơ overfitting khi số mẫu huấn luyện nhỏ so với độ phức tạp của không gian đặc trưng.

Việc tăng số chiều đặc trưng không đảm bảo mô hình luôn có hiệu quả phân loại tốt hơn trên mọi dataset.

Trong công trình nghiên cứu gốc [2], Fridrich và Kodovsky sử dụng Ensemble Classifier để xây dựng bộ phát hiện ẩn mã dựa trên Rich Models.

Trong đề tài này, nhóm kế thừa phương pháp biểu diễn đặc trưng Full SRM thông qua thư viện Sealwatch và kết hợp với bộ phân loại XGBoost [3].

Sự kết hợp này là phương án thực nghiệm của nhóm nhằm đáp ứng yêu cầu đề tài và đảm bảo tính nhất quán khi benchmark với SPAM-686.

Do đó, nghiên cứu hiện tại không được xem là bản tái lập hoàn toàn phương pháp phân loại trong công trình SRM gốc.

## 8. Thuật toán phân loại XGBoost

### 8.1. Phát biểu bài toán phân loại

Tập dữ liệu đặc trưng được biểu diễn:

```math
\mathcal{D}
=
\{(\mathbf{x}_i,y_i)\}_{i=1}^{N}
```

Trong đó:

- N: số mẫu ảnh.
- x_i: vector đặc trưng của ảnh thứ i.
- y_i: nhãn thực tế thuộc tập {0,1}.

Đối với SPAM:

```math
\mathbf{x}_i\in\mathbb{R}^{686}
```

Đối với Full SRM:

```math
\mathbf{x}_i\in\mathbb{R}^{34671}
```

Mục tiêu là xây dựng bộ phân loại có khả năng phân biệt ảnh Cover và Stego dựa trên vector đặc trưng.

### 8.2. Nguyên lý Gradient Boosting

XGBoost xây dựng một mô hình tổ hợp gồm nhiều cây quyết định.

Mỗi cây mới được bổ sung nhằm cải thiện hàm mục tiêu của mô hình hiện tại.

Đầu ra thô của mô hình có thể biểu diễn:

```math
z_i=b+\sum_{k=1}^{K}f_k(\mathbf{x}_i)
```

Trong đó:

- b: giá trị khởi tạo của mô hình.
- K: số cây.
- f_k: hàm dự đoán của cây thứ k.
- z_i: điểm dự đoán thô.

Đối với bài toán phân loại nhị phân, hàm sigmoid chuyển điểm thô thành điểm dự đoán Stego:

```math
p_i=\frac{1}{1+e^{-z_i}}
```

Giá trị p_i nằm trong khoảng từ 0 đến 1.

Trong module, điểm này được sử dụng làm stego_score.

Điểm dự đoán chưa được kiểm chứng là xác suất đã hiệu chỉnh.

Trong quá trình boosting, learning rate kiểm soát mức đóng góp của cây mới vào mô hình hiện tại.

Quá trình cập nhật điểm dự đoán thô có thể biểu diễn:

```math
z_i^{(t)}
=
z_i^{(t-1)}
+
\eta f_t(\mathbf{x}_i)
```

Trong đó:

- eta: learning rate.
- f_t: cây quyết định được xây dựng tại vòng boosting thứ t.
- z_i^(t): điểm dự đoán thô sau vòng boosting thứ t.

Trong thực nghiệm, nhóm sử dụng learning_rate = 0.03.

Learning rate nhỏ giúp hạn chế mức thay đổi của mô hình tại mỗi vòng boosting, nhưng có thể yêu cầu nhiều vòng huấn luyện hơn.

Trong biểu thức tổng các cây ở trên, hệ số learning rate có thể được xem là đã tích hợp vào đóng góp của từng cây.

### 8.3. Hàm mất mát Binary Log Loss

Hàm mất mát cho một mẫu:

```math
l(y_i,p_i)
=
-\left[
y_i\log(p_i)
+
(1-y_i)\log(1-p_i)
\right]
```

Hàm mất mát tăng khi mô hình đưa ra dự đoán sai với điểm dự đoán có độ chắc chắn cao.

Trong cấu hình thực nghiệm:

```text
objective = binary:logistic
eval_metric = logloss
```

Logloss trên Validation được sử dụng để theo dõi quá trình huấn luyện và thực hiện early stopping.

### 8.4. Hàm mục tiêu có regularization

Hàm mục tiêu tổng quát của XGBoost:

```math
\mathcal{L}
=
\sum_{i=1}^{N}l(y_i,p_i)
+
\sum_{k=1}^{K}\Omega(f_k)
```

Thành phần regularization của một cây có thể biểu diễn:

```math
\Omega(f)
=
\gamma L
+
\frac{1}{2}\lambda
\sum_{j=1}^{L}w_j^2
```

Trong đó:

- L: số nút lá.
- w_j: trọng số của nút lá thứ j.
- gamma: hệ số phạt độ phức tạp của cây.
- lambda: hệ số regularization L2.

Regularization giúp kiểm soát độ phức tạp của mô hình.

Các công thức trình bày nguyên lý XGBoost theo công trình của Chen và Guestrin [3].

Module sử dụng thư viện XGBoost để thực hiện quá trình tối ưu hóa, không tự triển khai lại thuật toán xây dựng cây.

### 8.5. Tối ưu hóa bậc hai

Tại vòng boosting thứ t, XGBoost sử dụng thông tin đạo hàm bậc nhất và bậc hai của hàm mất mát.

```math
g_i
=
\frac{\partial l(y_i,z_i)}
{\partial z_i}
```

```math
h_i
=
\frac{\partial^2 l(y_i,z_i)}
{\partial z_i^2}
```

Đối với Binary Log Loss kết hợp sigmoid:

```math
g_i=p_i-y_i
```

```math
h_i=p_i(1-p_i)
```

Xấp xỉ hàm mục tiêu tại vòng boosting thứ t:

```math
\widetilde{\mathcal{L}}^{(t)}
=
\sum_{i=1}^{N}
\left[
g_i f_t(\mathbf{x}_i)
+
\frac{1}{2}h_i f_t^2(\mathbf{x}_i)
\right]
+
\Omega(f_t)
```

Các thông tin gradient và Hessian hỗ trợ quá trình lựa chọn cấu trúc cây và trọng số nút lá.

### 8.6. Tiêu chí lựa chọn điểm chia

Gọi G và H lần lượt là tổng gradient và tổng Hessian của các mẫu tại một nút.

Trọng số tối ưu của nút lá trong dạng mục tiêu L2:

```math
w^*=-\frac{G}{H+\lambda}
```

Mức cải thiện khi chia một nút thành hai nút con:

```math
Gain
=
\frac{1}{2}
\left[
\frac{G_L^2}{H_L+\lambda}
+
\frac{G_R^2}{H_R+\lambda}
-
\frac{(G_L+G_R)^2}
{H_L+H_R+\lambda}
\right]
-\gamma
```

Trong đó:

- G_L, H_L: tổng gradient và Hessian của nút con trái.
- G_R, H_R: tổng gradient và Hessian của nút con phải.

Công thức thể hiện nguyên lý đánh giá lợi ích của một phép chia trong XGBoost.

Triển khai sử dụng tree_method=hist, tức phương pháp xây dựng cây dựa trên histogram.

Các công thức trọng số nút lá và Split Gain ở trên được trình bày theo dạng hàm mục tiêu có regularization L2 trong công trình gốc [3].

Công thức trọng số nút lá giả định cấu trúc cây đã được xác định và không xét thành phần regularization L1.

Trong triển khai thực tế, thư viện XGBoost còn áp dụng các tham số và điều kiện xây dựng cây tương ứng với configuration của mô hình.

Nhóm không tự triển khai lại thuật toán tối ưu hóa hoặc thuật toán tìm điểm chia của XGBoost.

### 8.7. Early Stopping

Mô hình được cấu hình tối đa 1000 vòng boosting.

Sau mỗi vòng, logloss trên tập Validation được theo dõi.

Nếu logloss không cải thiện trong 50 vòng liên tiếp, quá trình huấn luyện được dừng sớm.

Mô hình sử dụng best_iteration tương ứng với kết quả Validation tốt nhất theo tiêu chí logloss.

Early stopping giúp hạn chế việc tiếp tục tăng độ phức tạp của mô hình khi hiệu quả trên Validation không còn cải thiện.

### 8.8. Lựa chọn ngưỡng phân loại

Ngưỡng phân loại không được cố định bắt buộc tại 0.5.

Với điểm dự đoán p và ngưỡng tau:

```math
\hat{y}
=
\begin{cases}
1,&p\geq\tau\\
0,&p<\tau
\end{cases}
```

Ngưỡng được lựa chọn dựa trên F1-score của tập Validation:

```math
\tau^*
=
\underset{\tau\in\mathcal{T}}
{\operatorname{argmax}}
\ F_1(\tau)
```

Trong đó T là tập các ngưỡng ứng viên được xác định từ điểm dự đoán trên Validation.

Hai mô hình có ngưỡng phân loại riêng vì phân bố điểm dự đoán của chúng khác nhau.

Ngưỡng đã lựa chọn được lưu trong configuration và sử dụng khi đánh giá Test cũng như khi thực hiện inference.

Tập Test không được sử dụng để lựa chọn ngưỡng.

Việc tối đa hóa F1-score có thể ưu tiên khả năng phát hiện lớp Stego, đặc biệt khi số mẫu Stego lớn hơn số mẫu Cover.

Do đó, cần đánh giá thêm FPR, FNR, Detection Error và Balanced Accuracy.

### 8.9. Lưu đồ thuật toán XGBoost

```mermaid
flowchart TD
    A[Start] --> B[Load Training and Validation Features]
    B --> C[Initialize Prediction Scores]
    C --> D[Compute Gradient and Hessian]

    D --> E[Build Histogram-based Decision Tree]
    E --> F[Evaluate Candidate Splits]
    F --> G[Determine Leaf Weights]
    G --> H[Update Ensemble Predictions]

    H --> I[Evaluate Validation Log Loss]
    I --> J[Track Best Iteration]

    J --> K{Stopping Condition Met}

    K -->|No| D
    K -->|Yes| L[Use Best Iteration]

    L --> M[Predict Validation Scores]
    M --> N[Evaluate Candidate Thresholds]
    N --> O[Select Maximum Validation F1]
    O --> P[Save Model and Threshold]
    P --> Q[End]
```

Lưu đồ kết hợp nguyên lý huấn luyện XGBoost với quy trình early stopping và lựa chọn ngưỡng do nhóm tích hợp.

### 8.10. Hyperparameters

Hai mô hình sử dụng cùng cấu hình XGBoost trong thực nghiệm Benchmark:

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
| n_jobs | 2 |

Ý nghĩa của các tham số:

| Parameter | Description |
|---|---|
| n_estimators | Số vòng boosting tối đa |
| max_depth | Độ sâu tối đa của mỗi cây |
| learning_rate | Mức đóng góp của mỗi vòng boosting |
| subsample | Tỷ lệ mẫu sử dụng trong mỗi vòng |
| colsample_bytree | Tỷ lệ đặc trưng được lấy mẫu cho mỗi cây |
| early_stopping_rounds | Số vòng không cải thiện trước khi dừng |
| tree_method | Phương pháp xây dựng cây |
| random_state | Seed phục vụ khả năng tái lập |
| n_jobs | Số luồng CPU được cấu hình |

Đây là cấu hình baseline chung phục vụ so sánh, không phải bộ hyperparameters tối ưu đã được xác nhận cho từng bộ trích xuất.

Cùng cấu hình không đồng nghĩa với việc hai mô hình có cùng số cây tối ưu hoặc cùng số đặc trưng được sử dụng trong mỗi cây.

### 8.11. Lý do lựa chọn XGBoost

XGBoost được lựa chọn vì:

- Phù hợp với dữ liệu đặc trưng dạng vector.
- Có khả năng mô hình hóa các quan hệ phi tuyến.
- Hỗ trợ regularization và early stopping.
- Hỗ trợ huấn luyện trên CPU.
- Có khả năng xử lý dữ liệu nhiều chiều.
- Cung cấp điểm dự đoán phục vụ lựa chọn ngưỡng.
- Hỗ trợ lưu và khôi phục mô hình bằng định dạng JSON.
- Phù hợp với yêu cầu sử dụng XGBoost trong mô tả đề tài.

Sử dụng cùng một bộ phân loại giúp tập trung phân tích sự khác biệt giữa hai phương pháp trích xuất đặc trưng.

Tuy nhiên, cấu hình chung có thể chưa tối ưu riêng cho SPAM hoặc Full SRM.

Nghiên cứu hiện tại không kết luận XGBoost tốt hơn mọi bộ phân loại khác vì chưa thực hiện benchmark đầy đủ với SVM, Random Forest hoặc Ensemble Classifier.

Cơ sở lý thuyết của bộ phân loại được kế thừa từ công trình XGBoost của Chen và Guestrin [3].

Các quyết định thực nghiệm của nhóm bao gồm:

- Kết hợp XGBoost với SPAM-686 và Full SRM.
- Sử dụng cùng cấu hình hyperparameters để benchmark.
- Theo dõi Validation Log Loss để thực hiện early stopping.
- Lựa chọn ngưỡng phân loại theo F1-score trên Validation.
- Đánh giá trên tập Test độc lập.
- Xây dựng giao diện inference thống nhất.

Các quyết định trên thuộc quy trình thực nghiệm của StegaDetect, không phải những thành phần bắt buộc trong thuật toán XGBoost gốc.

### 8.12. Tổng hợp phương pháp lựa chọn

| Component | SPAM-686 + XGBoost | Full SRM + XGBoost |
|---|---|---|
| Feature representation | Pixel difference statistics | Rich residual statistics |
| Feature dimension | 686 | 34671 |
| Feature backend | Sealwatch | Sealwatch |
| Classifier | XGBoost | XGBoost |
| Classification task | Binary | Binary |
| Threshold selection | Maximum validation F1 | Maximum validation F1 |
| Research role | Low-dimensional baseline | Rich-model comparison |

Hai phương pháp tạo thành hai pipeline phân loại độc lập.

Mục tiêu benchmark là đánh giá sự đánh đổi giữa khả năng phát hiện ẩn mã, số chiều đặc trưng và chi phí tính toán trong cùng điều kiện thực nghiệm.

## 9. Quy trình trích xuất đặc trưng và huấn luyện

### 9.1. Chuẩn hóa metadata

Metadata đầu vào được cung cấp bởi TV1 và sử dụng chung cho các thành viên thực hiện mô hình phát hiện ẩn mã trong ảnh.

Các file đầu vào cần có:

- data/metadata/image_metadata.csv
- data/metadata/splits.csv

Hai file phải sử dụng cùng hệ thống Sample ID và Group ID.

Metadata Adapter thực hiện chuẩn hóa dữ liệu theo schema của Image ML Pipeline, đồng thời giữ nguyên thông tin phân chia Train, Validation và Test do TV1 cung cấp.

Việc chuẩn hóa metadata không đồng nghĩa với việc toàn bộ ảnh gốc đã được tải xuống hoặc kiểm tra tính hợp lệ.

Trước khi trích xuất đặc trưng, cần đảm bảo các file ảnh tương ứng tồn tại tại đường dẫn được khai báo trong metadata.

Đối với Full Dataset, thực hiện chuẩn hóa metadata bằng lệnh:

```bash
python -m features.metadata_adapter
```

File đầu ra:

```text
data/processed/image_ml_input/image_metadata.csv
```

Đối với Pilot Dataset, metadata đã được chuẩn hóa và lưu tại:

```text
data/processed/image_ml_pilot_input/image_metadata.csv
```

Metadata sau chuẩn hóa được sử dụng chung cho cả SPAM-686 và Full SRM.

Không thực hiện phân chia lại dataset trong quá trình trích xuất hoặc huấn luyện.

### 9.2. Feature Extraction Pipeline

Module:

```text
features/extract_image_features.py
```

Pipeline hỗ trợ hai lựa chọn:

| Argument | Feature Extractor |
|---|---|
| spam | SPAM-686 |
| srm | Full SRM |

Quy trình xử lý:

```mermaid
flowchart TD
    A[Start] --> B[Load Normalized Metadata]
    B --> C[Validate Metadata]
    C --> D[Select Feature Extractor]
    D --> E[Initialize Feature Matrix]

    E --> F[Read Next Image]
    F --> G[Validate Image]
    G --> H[Extract Feature Vector]
    H --> I[Validate Dimension and Finite Values]
    I --> J[Store Feature Vector and Metadata]
    J --> K[Record Extraction Time]

    K --> L{More Images}
    L -->|Yes| F
    L -->|No| M[Validate Complete Feature Matrix]

    M --> N[Generate Extraction Statistics]
    N --> O[Save Features and Metadata]
    O --> P[End]
```

Mỗi dòng trong ma trận đặc trưng tương ứng với một dòng metadata.

Thứ tự mẫu được giữ nguyên để đảm bảo tính nhất quán giữa đặc trưng, nhãn và kết quả dự đoán.

### 9.3. Trích xuất đặc trưng SPAM-686

Lệnh đã sử dụng trong thực nghiệm Pilot:

```bash
python -m features.extract_image_features \
    --metadata data/processed/image_ml_pilot_input/image_metadata.csv \
    --output data/processed/image_ml_pilot \
    --feature-extractor spam
```

Sản phẩm đầu ra:

```text
data/processed/image_ml_pilot/
├── spam_features.npy
├── spam_metadata.csv
└── spam_extraction_stats.json
```

Kích thước ma trận đặc trưng:

```math
X_{\text{SPAM}}\in\mathbb{R}^{600\times686}
```

Kiểu dữ liệu: float32.

### 9.4. Trích xuất đặc trưng Full SRM

Lệnh đã sử dụng:

```bash
python -m features.extract_image_features \
    --metadata data/processed/image_ml_pilot_input/image_metadata.csv \
    --output data/processed/image_ml_srm_pilot \
    --feature-extractor srm
```

Sản phẩm đầu ra:

```text
data/processed/image_ml_srm_pilot/
├── srm_features.npy
├── srm_metadata.csv
└── srm_extraction_stats.json
```

Kích thước ma trận đặc trưng:

```math
X_{\text{SRM}}\in\mathbb{R}^{600\times34671}
```

Kiểu dữ liệu: float32.

### 9.5. Kiểm tra tính nhất quán của đặc trưng

Trước khi huấn luyện và benchmark, hai bộ đặc trưng được kiểm tra về:

- Số lượng mẫu.
- Thứ tự mẫu.
- Nhãn phân loại.
- Group ID.
- Dataset split.
- Số chiều đặc trưng.
- Kiểu dữ liệu.
- Tính hữu hạn của giá trị đặc trưng.
- Sự nhất quán giữa metadata và ma trận đặc trưng.

Kết quả:

| Verification | SPAM-686 | Full SRM |
|---|---|---|
| Number of samples | 600 | 600 |
| Feature dimension | 686 | 34671 |
| Data type | float32 | float32 |
| All features finite | Passed | Passed |
| Metadata consistency | Passed | Passed |
| Group split leakage | Not detected | Not detected |

Metadata tương ứng của hai bộ đặc trưng đã được đối chiếu và xác nhận giống nhau.

### 9.6. Huấn luyện SPAM-686 + XGBoost

Để thống nhất cấu hình CPU với Full SRM, mô hình SPAM được huấn luyện lại với n_jobs=2.

Lệnh thực nghiệm Benchmark:

```bash
python -m models.train_image_ml \
    --feature-dir data/processed/image_ml_pilot \
    --model-dir models/image_ml_spam_benchmark \
    --result-dir results/image_ml_spam_benchmark \
    --feature-extractor spam \
    --n-jobs 2
```

Model artifacts:

```text
models/image_ml_spam_benchmark/
├── spam_xgboost.json
└── spam_xgboost_config.json
```

Mô hình SPAM ban đầu vẫn được lưu tại:

```text
models/image_ml_pilot/
```

Tuy nhiên, các số liệu so sánh chính thức trong Benchmark sử dụng mô hình được huấn luyện lại với hai CPU threads.

### 9.7. Huấn luyện Full SRM + XGBoost

Lệnh thực nghiệm:

```bash
python -m models.train_image_ml \
    --feature-dir data/processed/image_ml_srm_pilot \
    --model-dir models/image_ml_srm_pilot \
    --result-dir results/image_ml_srm_pilot \
    --feature-extractor srm \
    --n-jobs 2
```

Model artifacts:

```text
models/image_ml_srm_pilot/
├── srm_xgboost.json
└── srm_xgboost_config.json
```

### 9.8. Training and Evaluation Pipeline

Module:

```text
models/train_image_ml.py
```

```mermaid
flowchart TD
    A[Load Feature Matrix and Metadata] --> B[Validate Feature Dimensions]
    B --> C[Load Predefined Dataset Splits]

    C --> D[Training Features]
    C --> E[Validation Features]
    C --> F[Test Features]

    D --> G[Initialize XGBoost]
    G --> H[Train Model]
    E --> H

    H --> I[Monitor Validation Log Loss]
    I --> J[Early Stopping and Best Iteration]

    J --> K[Predict Validation Scores]
    E --> K

    K --> L[Select Maximum F1 Threshold]
    L --> M[Freeze Model and Threshold]

    M --> N[Predict Test Scores]
    F --> N

    N --> O[Calculate Evaluation Metrics]
    O --> P[Generate Evaluation Figures]
    P --> Q[Save Model and Configuration]
    Q --> R[Save Experiment Results]
```

Các mô hình được huấn luyện độc lập trên cùng tập mẫu.

Tập Test không được sử dụng trong quá trình lựa chọn ngưỡng phân loại hoặc early stopping.

### 9.9. Sản phẩm đầu ra của thực nghiệm

Mỗi mô hình lưu các artifact đánh giá:

```text
results/<experiment_name>/
├── metrics.json
├── predictions.csv
├── dataset_splits.csv
├── training_history.csv
├── confusion_matrix.png
├── roc_curve.png
├── learning_curve.png
├── feature_importance.png
├── inference_verification.json
└── <extractor>_extraction_stats.json
```

Ý nghĩa:

| Artifact | Description |
|---|---|
| metrics.json | Chỉ số huấn luyện và đánh giá |
| predictions.csv | Kết quả dự đoán từng mẫu Test |
| dataset_splits.csv | Metadata và phân chia dữ liệu |
| training_history.csv | Lịch sử logloss |
| confusion_matrix.png | Ma trận nhầm lẫn |
| roc_curve.png | Đường cong ROC |
| learning_curve.png | Diễn biến quá trình huấn luyện |
| feature_importance.png | Mức độ quan trọng của đặc trưng |
| inference_verification.json | Kết quả kiểm chứng inference |
| extraction_stats.json | Thống kê trích xuất đặc trưng |

Tên file thống kê thực tế có tiền tố spam hoặc srm.

Các lệnh trích xuất và huấn luyện có cơ chế bảo vệ artifact đã tồn tại. Khi thực nghiệm lại, cần sử dụng thư mục đầu ra mới thay vì ghi đè kết quả gốc.

## 10. Phương pháp đánh giá mô hình

### 10.1. Confusion Matrix

Quy ước lớp Stego là lớp dương tính.

| Actual / Predicted | Cover (0) | Stego (1) |
|---|---|---|
| Cover (0) | TN | FP |
| Stego (1) | FN | TP |

Trong đó:

- TP: ảnh Stego được dự đoán đúng.
- TN: ảnh Cover được dự đoán đúng.
- FP: ảnh Cover bị dự đoán nhầm thành Stego.
- FN: ảnh Stego bị dự đoán nhầm thành Cover.

### 10.2. Accuracy

Accuracy biểu diễn tỷ lệ mẫu được phân loại đúng:

```math
Accuracy=
\frac{TP+TN}{TP+TN+FP+FN}
```

Accuracy có thể gây hiểu nhầm khi số lượng mẫu giữa hai lớp không cân bằng.

### 10.3. Precision

Precision biểu diễn tỷ lệ ảnh thực sự là Stego trong số các ảnh được dự đoán là Stego:

```math
Precision=
\frac{TP}{TP+FP}
```

Precision thấp cho thấy các dự đoán Stego chứa nhiều trường hợp báo động sai.

### 10.4. Recall

Recall biểu diễn tỷ lệ ảnh Stego được phát hiện đúng:

```math
Recall=
\frac{TP}{TP+FN}
```

Recall cao cho thấy mô hình bỏ sót ít ảnh Stego hơn.

Tuy nhiên, Recall cao không đảm bảo khả năng nhận diện chính xác ảnh Cover.

### 10.5. F1-score

F1-score là trung bình điều hòa của Precision và Recall:

```math
F_1=
\frac{2\times Precision\times Recall}
{Precision+Recall}
```

F1-score được sử dụng để lựa chọn ngưỡng phân loại trên Validation.

### 10.6. False Positive Rate

FPR biểu diễn tỷ lệ ảnh Cover bị nhận nhầm thành Stego:

```math
FPR=
\frac{FP}{FP+TN}
```

FPR là chỉ số quan trọng trong steganalysis vì tỷ lệ báo động sai cao có thể làm giảm giá trị sử dụng của hệ thống.

### 10.7. False Negative Rate

FNR biểu diễn tỷ lệ ảnh Stego bị bỏ sót:

```math
FNR=
\frac{FN}{FN+TP}
```

FNR càng thấp thì tỷ lệ bỏ sót ảnh Stego càng nhỏ.

### 10.8. Detection Error

Detection Error với trọng số hai lớp bằng nhau được tính:

```math
P_E=
\frac{FPR+FNR}{2}
```

Giá trị thấp hơn thể hiện kết quả phân loại tốt hơn theo tiêu chí cân bằng giữa hai loại lỗi.

Detection Error trong tài liệu này được tính tại ngưỡng phân loại đã chọn trên Validation.

Đây không phải minimum detection error được tối ưu trực tiếp trên tập Test.

### 10.9. Balanced Accuracy

Balanced Accuracy là trung bình của Recall và Specificity:

```math
Specificity=
\frac{TN}{TN+FP}
```

```math
BalancedAccuracy=
\frac{Recall+Specificity}{2}
```

Từ định nghĩa trên:

```math
BalancedAccuracy=1-P_E
```

Chỉ số này hỗ trợ đánh giá công bằng hơn khi số lượng ảnh Cover và Stego khác nhau.

### 10.10. ROC Curve và ROC-AUC

ROC Curve biểu diễn quan hệ giữa True Positive Rate và False Positive Rate khi thay đổi ngưỡng phân loại.

```math
TPR=Recall
```

```math
ROC(\tau)=(FPR(\tau),TPR(\tau))
```

ROC-AUC là diện tích dưới đường cong ROC:

```math
AUC=\int_0^1 TPR(FPR)\,dFPR
```

Ý nghĩa:

| ROC-AUC | Interpretation |
|---|---|
| 0.5 | Khả năng xếp hạng tương đương ngẫu nhiên |
| Greater than 0.5 | Có khả năng phân biệt hai lớp |
| 1.0 | Xếp hạng hoàn hảo trên tập đánh giá |

ROC-AUC được tính từ điểm dự đoán, không phải từ nhãn dự đoán tại một ngưỡng cố định.

ROC-AUC không chứng minh điểm dự đoán đã được hiệu chỉnh thành xác suất chính xác.

### 10.11. Chỉ số hiệu năng tính toán

Nghiên cứu ghi nhận:

- Feature dimension.
- Feature matrix storage.
- Feature extraction time.
- Training time.
- Classifier inference time.
- End-to-End inference time.
- Median inference time.
- P95 inference time.

Thời gian phân loại trên ma trận đặc trưng:

```math
t_{\text{classifier}}
=
\frac{t_{\text{batch prediction}}}{N}
```

Thời gian End-to-End bao gồm:

```math
t_{\text{E2E}}
=
t_{\text{image loading}}
+
t_{\text{feature extraction}}
+
t_{\text{classification}}
```

Thời gian thực tế còn có thể bao gồm chi phí kiểm tra đầu vào và xử lý kết quả.

Median biểu diễn giá trị trung vị của thời gian suy luận.

P95 biểu diễn phân vị 95 của thời gian suy luận quan sát được.

Classifier inference time và End-to-End inference time phải được báo cáo riêng vì có phạm vi đo khác nhau.

## 11. Kết quả thực nghiệm Pilot

### 11.1. Thiết kế thực nghiệm

Thực nghiệm sử dụng:

- 600 ảnh grayscale PGM.
- 200 nhóm ảnh nguồn.
- 200 ảnh Cover.
- 200 ảnh WOW.
- 200 ảnh S-UNIWARD.
- Payload 0.4 bpp đối với ảnh Stego.
- 423 ảnh Train.
- 96 ảnh Validation.
- 81 ảnh Test.

Hai mô hình sử dụng cùng danh sách mẫu, cùng split, cùng cấu hình XGBoost và cùng phương pháp lựa chọn ngưỡng.

Các khác biệt chính nằm ở phương pháp trích xuất đặc trưng và mô hình được học từ những đặc trưng đó.

### 11.2. Kết quả trích xuất đặc trưng

| Metric | SPAM-686 | Full SRM |
|---|---:|---:|
| Number of images | 600 | 600 |
| Feature dimension | 686 | 34671 |
| Feature matrix shape | 600 x 686 | 600 x 34671 |
| Data type | float32 | float32 |
| Storage bytes | 1646400 | 83210400 |
| Storage MB | 1.6464 | 83.2104 |
| Total extraction time (s) | 0.4275 | 39.0437 |
| Average extraction time (ms) | 0.7103 | 65.0677 |
| Standard deviation (ms) | 0.2231 | 18.6091 |
| All features finite | True | True |

Dung lượng MB được tính theo hệ thập phân:

```math
1\ MB=10^6\ bytes
```

Dung lượng trên biểu diễn phần dữ liệu của ma trận float32, không bao gồm toàn bộ overhead của file và chương trình.

### 11.3. Kết quả huấn luyện

| Metric | SPAM-686 | Full SRM |
|---|---:|---:|
| CPU threads | 2 | 2 |
| Training time (s) | 4.5354 | 101.5506 |
| Best iteration | 138 | 44 |
| Effective boosting rounds | 139 | 45 |
| Best validation logloss | 0.611176 | 0.624445 |
| Validation ROC-AUC | 0.625488 | 0.582031 |
| Validation F1-score | 0.821192 | 0.815287 |
| Classification threshold | 0.534912 | 0.478253 |

Best iteration của XGBoost sử dụng chỉ số bắt đầu từ 0.

Số vòng boosting được sử dụng khi dự đoán tương ứng với best_iteration + 1.

Ngưỡng phân loại thực tế được lưu với đầy đủ độ chính xác trong configuration:

```text
SPAM: 0.534911572933197
SRM:  0.47825324535369873
```

### 11.4. Learning Curve

#### SPAM-686

![SPAM learning curve](../results/image_ml_spam_benchmark/learning_curve.png)

Hình: Diễn biến logloss trên Train và Validation của mô hình SPAM-686 kết hợp XGBoost.

#### Full SRM

![SRM learning curve](../results/image_ml_srm_pilot/learning_curve.png)

Hình: Diễn biến logloss trên Train và Validation của mô hình Full SRM kết hợp XGBoost.

Learning Curve được sử dụng để quan sát quá trình tối ưu hóa và sự khác biệt giữa hiệu quả trên Train và Validation.

Đối với Full SRM, logloss trên Train tiếp tục giảm trong khi Validation không cải thiện tương ứng sau best iteration.

Đây là dấu hiệu cho thấy cần quan tâm đến nguy cơ overfitting, đặc biệt khi tập Train chỉ gồm 423 ảnh trong khi không gian đặc trưng có 34671 chiều.

### 11.5. Kết quả phân loại trên Test

| Metric | SPAM-686 | Full SRM |
|---|---:|---:|
| Test samples | 81 | 81 |
| Accuracy | 0.666667 | 0.740741 |
| Precision | 0.684932 | 0.720000 |
| Recall | 0.925926 | 1.000000 |
| F1-score | 0.787402 | 0.837209 |
| ROC-AUC | 0.635802 | 0.743484 |
| FPR | 0.851852 | 0.777778 |
| FNR | 0.074074 | 0.000000 |
| Detection Error | 0.462963 | 0.388889 |
| Balanced Accuracy | 0.537037 | 0.611111 |

Full SRM đạt các chỉ số phân loại trên Test tốt hơn SPAM-686 trong thực nghiệm Pilot.

Tuy nhiên, mức FPR của cả hai mô hình vẫn cao và khả năng nhận diện Cover còn hạn chế.

### 11.6. Confusion Matrix

#### SPAM-686

![SPAM confusion matrix](../results/image_ml_spam_benchmark/confusion_matrix.png)

| Actual / Predicted | Cover | Stego |
|---|---:|---:|
| Cover | 4 | 23 |
| Stego | 4 | 50 |

Mô hình phân loại đúng 54 trên 81 ảnh.

Trong 27 ảnh Cover, chỉ có 4 ảnh được nhận diện đúng.

Trong 54 ảnh Stego, có 50 ảnh được phát hiện đúng và 4 ảnh bị bỏ sót.

#### Full SRM

![SRM confusion matrix](../results/image_ml_srm_pilot/confusion_matrix.png)

| Actual / Predicted | Cover | Stego |
|---|---:|---:|
| Cover | 6 | 21 |
| Stego | 0 | 54 |

Mô hình phân loại đúng 60 trên 81 ảnh.

Full SRM phát hiện đúng toàn bộ 54 ảnh Stego trong tập Test Pilot.

Tuy nhiên, 21 trên 27 ảnh Cover vẫn bị nhận nhầm thành Stego.

Recall bằng 100% chỉ phản ánh kết quả trên tập Test hiện tại, không chứng minh mô hình có thể phát hiện mọi ảnh Stego trong thực tế.

### 11.7. ROC Curve

#### SPAM-686

![SPAM ROC curve](../results/image_ml_spam_benchmark/roc_curve.png)

ROC-AUC = 0.635802.

#### Full SRM

![SRM ROC curve](../results/image_ml_srm_pilot/roc_curve.png)

ROC-AUC = 0.743484.

Full SRM có khả năng xếp hạng ảnh Cover và Stego tốt hơn SPAM trên tập Test Pilot theo tiêu chí ROC-AUC.

### 11.8. Feature Importance

#### SPAM-686

![SPAM feature importance](../results/image_ml_spam_benchmark/feature_importance.png)

#### Full SRM

![SRM feature importance](../results/image_ml_srm_pilot/feature_importance.png)

Feature Importance được xác định theo tiêu chí gain của các đặc trưng được sử dụng trong mô hình XGBoost đến best iteration.

Các biểu đồ thể hiện những đặc trưng có đóng góp lớn vào quá trình xây dựng cây quyết định.

Feature Importance không chứng minh quan hệ nhân quả và không đủ để kết luận một đặc trưng cụ thể luôn đại diện cho dấu vết của một thuật toán nhúng.

Việc diễn giải ý nghĩa của từng đặc trưng cần đối chiếu với thứ tự vector và cấu trúc submodel tương ứng.

### 11.9. Kiểm chứng End-to-End Inference

Hai mô hình được tải lại từ model artifacts và thực hiện dự đoán trực tiếp trên 81 ảnh Test.

Kết quả được đối chiếu với predictions.csv đã lưu trong quá trình đánh giá.

| Verification | SPAM-686 | Full SRM |
|---|---:|---:|
| Test samples | 81 | 81 |
| Consistent predictions | 81 | 81 |
| Inconsistent predictions | 0 | 0 |
| Consistency rate | 100% | 100% |
| Correct predictions | 54 | 60 |
| Incorrect predictions | 27 | 21 |
| Score tolerance | 1e-6 | 1e-6 |
| Maximum score difference | 2.88864e-8 | 2.95311e-8 |
| Verification status | SUCCESS | SUCCESS |

Kết quả xác nhận inference pipeline tạo ra nhãn và điểm dự đoán nhất quán với kết quả đánh giá đã lưu trong phạm vi sai số cho phép.

Consistency rate bằng 100% không đồng nghĩa với Accuracy bằng 100%.

Báo cáo kiểm chứng SPAM được tạo từ quá trình kiểm thử thực tế.

Báo cáo kiểm chứng Full SRM được lưu lại từ các kết quả terminal của quá trình kiểm thử thực tế.

### 11.10. Kết quả thời gian suy luận

| Metric | SPAM-686 | Full SRM |
|---|---:|---:|
| Classifier time (ms/sample) | 0.009852 | 0.094147 |
| Average E2E time (ms) | 1.1872 | 71.0863 |
| Median E2E time (ms) | 1.1487 | 68.7761 |
| P95 E2E time (ms) | 1.2583 | 83.0162 |
| Total E2E time (ms) | 96.1638 | 5757.9912 |

Classifier time được đo khi dự đoán trên ma trận đặc trưng đã có sẵn.

End-to-End time bao gồm đọc ảnh, trích xuất đặc trưng và phân loại.

Thời gian suy luận không bao gồm chi phí tải lại mô hình cho từng ảnh.

## 12. Benchmark SPAM-686 và Full SRM

### 12.1. Mục tiêu Benchmark

Benchmark được xây dựng nhằm so sánh:

- Khả năng phân loại Cover và Stego.
- Khả năng phân biệt hai lớp theo ROC-AUC.
- Tỷ lệ báo động sai và bỏ sót.
- Hiệu quả đối với từng thuật toán nhúng.
- Chi phí trích xuất đặc trưng.
- Chi phí huấn luyện.
- Chi phí suy luận.
- Dung lượng ma trận đặc trưng.

### 12.2. Điều kiện so sánh

| Experimental Condition | Status |
|---|---|
| Same image samples | Verified |
| Same metadata | Verified |
| Same Train/Validation/Test splits | Verified |
| Same test sample order | Verified |
| Same ground-truth labels | Verified |
| Same XGBoost parameters | Verified |
| Same threshold selection method | Verified |
| CPU threads configured as 2 | Verified |
| Group split leakage | Not detected |

Hai mô hình sử dụng ngưỡng phân loại riêng được lựa chọn trên Validation.

Điều kiện trên giúp giảm các yếu tố gây nhiễu khi so sánh.

Tuy nhiên, các phép đo thời gian được thực hiện trong những lần chạy riêng biệt và chưa được lặp lại nhiều lần dưới điều kiện phần cứng được kiểm soát chặt chẽ.

### 12.3. Benchmark Comparison Pipeline

Module:

```text
benchmarks/compare_image_ml.py
```

```mermaid
flowchart TD
    A[SPAM Experiment Artifacts] --> C[Load Experiment Results]
    B[SRM Experiment Artifacts] --> C

    C --> D[Validate Metadata Consistency]
    D --> E[Validate Test Sample Order]
    E --> F[Validate Model Parameters]
    F --> G[Validate Prediction Scores]
    G --> H[Recalculate Evaluation Metrics]
    H --> I[Validate Inference Verification]
    I --> J[Validate Feature Dimensions]

    J --> K{Experiments Consistent}

    K -->|No| L[Raise Validation Error]
    K -->|Yes| M[Build Benchmark Summary]

    M --> N[Build Embedding Method Summary]
    N --> O[Generate Comparison Figures]
    O --> P[Save CSV and PNG Artifacts]
    P --> Q[End]
```

Benchmark đọc các artifact thực nghiệm đã lưu, kiểm tra tính nhất quán và tạo bảng cùng biểu đồ so sánh.

Benchmark không huấn luyện lại mô hình và không trích xuất lại đặc trưng.

### 12.4. Sản phẩm đầu ra

```text
results/image_ml_comparison/
├── benchmark_summary.csv
├── embedding_method_summary.csv
├── classification_comparison.png
├── roc_comparison.png
├── confusion_matrix_comparison.png
├── detection_error_comparison.png
├── execution_time_comparison.png
├── feature_dimension_comparison.png
└── embedding_method_comparison.png
```

Tổng cộng:

- 2 bảng số liệu CSV.
- 7 biểu đồ PNG.

### 12.5. So sánh các chỉ số phân loại

![Classification comparison](../results/image_ml_comparison/classification_comparison.png)

Hình: So sánh Accuracy, Precision, Recall, F1-score và ROC-AUC giữa SPAM-686 và Full SRM kết hợp XGBoost.

| Metric | SPAM-686 | Full SRM | Difference |
|---|---:|---:|---:|
| Accuracy (%) | 66.67 | 74.07 | +7.41 pp |
| Precision (%) | 68.49 | 72.00 | +3.51 pp |
| Recall (%) | 92.59 | 100.00 | +7.41 pp |
| F1-score (%) | 78.74 | 83.72 | +4.98 pp |
| ROC-AUC | 0.6358 | 0.7435 | +0.1077 |

pp: percentage points, tức điểm phần trăm.

Chênh lệch được tính từ số liệu gốc trước khi làm tròn.

Full SRM phân loại đúng nhiều hơn SPAM 6 ảnh trên tập Test gồm 81 ảnh.

Kết quả cho thấy lợi thế quan sát được của Full SRM trên bộ Pilot, nhưng chưa đủ để kết luận sự cải thiện có ý nghĩa thống kê hoặc có thể tổng quát hóa sang dataset khác.

### 12.6. So sánh ROC Curve

![ROC comparison](../results/image_ml_comparison/roc_comparison.png)

Hình: So sánh đường cong ROC của hai mô hình trên cùng tập Test.

ROC-AUC của Full SRM cao hơn SPAM khoảng 0.1077.

Kết quả phản ánh sự cải thiện khả năng xếp hạng hai lớp trên Test Pilot.

Tuy nhiên, ROC-AUC trên Validation của Full SRM thấp hơn SPAM:

| Split | SPAM-686 | Full SRM |
|---|---:|---:|
| Validation | 0.6255 | 0.5820 |
| Test | 0.6358 | 0.7435 |

Sự khác biệt giữa Validation và Test cho thấy kết quả có thể nhạy với thành phần mẫu trong từng tập dữ liệu.

Cần đánh giá trên tập dữ liệu lớn hơn trước khi đưa ra kết luận tổng quát.

### 12.7. So sánh Confusion Matrix

![Confusion matrix comparison](../results/image_ml_comparison/confusion_matrix_comparison.png)

Hình: So sánh ma trận nhầm lẫn của SPAM-686 và Full SRM.

| Metric | SPAM-686 | Full SRM |
|---|---:|---:|
| True Negative | 4 | 6 |
| False Positive | 23 | 21 |
| False Negative | 4 | 0 |
| True Positive | 50 | 54 |

Full SRM giảm số ảnh Stego bị bỏ sót từ 4 xuống 0 và giảm số ảnh Cover bị nhận nhầm từ 23 xuống 21.

Mặc dù vậy, khả năng nhận diện Cover của cả hai mô hình vẫn còn thấp.

### 12.8. So sánh Detection Error

![Detection error comparison](../results/image_ml_comparison/detection_error_comparison.png)

Hình: So sánh False Positive Rate, False Negative Rate và Detection Error.

| Metric | SPAM-686 | Full SRM |
|---|---:|---:|
| FPR (%) | 85.19 | 77.78 |
| FNR (%) | 7.41 | 0.00 |
| Detection Error (%) | 46.30 | 38.89 |
| Balanced Accuracy (%) | 53.70 | 61.11 |

Full SRM giảm Detection Error khoảng 7.41 điểm phần trăm so với SPAM.

Tỷ lệ FPR cao là hạn chế quan trọng cần được xem xét khi lựa chọn mô hình cho hệ thống thực tế.

### 12.9. So sánh thời gian thực thi

![Execution time comparison](../results/image_ml_comparison/execution_time_comparison.png)

Hình: So sánh thời gian trích xuất đặc trưng, huấn luyện, phân loại và suy luận End-to-End.

| Metric | SPAM-686 | Full SRM | SRM/SPAM |
|---|---:|---:|---:|
| Extraction (ms) | 0.7103 | 65.0677 | 91.61x |
| Training (s) | 4.5354 | 101.5506 | 22.39x |
| Classifier (ms) | 0.009852 | 0.094147 | 9.56x |
| End-to-End (ms) | 1.1872 | 71.0863 | 59.88x |

SPAM có lợi thế rõ rệt về chi phí tính toán trong thực nghiệm hiện tại.

Full SRM yêu cầu nhiều thời gian hơn để xây dựng vector đặc trưng có số chiều lớn.

Các tỷ lệ trên chỉ mô tả những phép đo đã thực hiện, không phải hệ số hiệu năng cố định trên mọi thiết bị hoặc dataset.

### 12.10. So sánh số chiều đặc trưng

![Feature dimension comparison](../results/image_ml_comparison/feature_dimension_comparison.png)

Hình: So sánh số chiều vector và dung lượng ma trận đặc trưng.

| Metric | SPAM-686 | Full SRM |
|---|---:|---:|
| Feature dimension | 686 | 34671 |
| Feature storage (MB) | 1.6464 | 83.2104 |

Tỷ lệ số chiều:

```math
\frac{34671}{686}\approx50.54
```

Vì hai ma trận có cùng số mẫu và cùng kiểu float32, tỷ lệ dung lượng phần dữ liệu đặc trưng cũng xấp xỉ 50.54 lần.

Không gian đặc trưng lớn hơn giúp Full SRM biểu diễn nhiều loại thống kê phần dư hơn, đồng thời làm tăng chi phí lưu trữ và xử lý.

### 12.11. So sánh theo thuật toán nhúng

![Embedding method comparison](../results/image_ml_comparison/embedding_method_comparison.png)

Hình: So sánh tỷ lệ phân loại đúng ảnh Cover và ảnh Stego theo WOW, S-UNIWARD.

| Model | Method | Samples | Correct | Incorrect | Correct rate |
|---|---|---:|---:|---:|---:|
| SPAM-686 | Cover | 27 | 4 | 23 | 14.81% |
| SPAM-686 | WOW | 27 | 25 | 2 | 92.59% |
| SPAM-686 | S-UNIWARD | 27 | 25 | 2 | 92.59% |
| Full SRM | Cover | 27 | 6 | 21 | 22.22% |
| Full SRM | WOW | 27 | 27 | 0 | 100.00% |
| Full SRM | S-UNIWARD | 27 | 27 | 0 | 100.00% |

Đối với Cover, tỷ lệ phân loại đúng tương ứng với Specificity.

Đối với WOW và S-UNIWARD, tỷ lệ phân loại đúng tương ứng với Recall trên từng nhóm ảnh Stego.

Đây không phải bài toán phân loại đa lớp để nhận diện thuật toán nhúng.

Mô hình chỉ dự đoán hai nhãn Cover và Stego. Thông tin WOW và S-UNIWARD được sử dụng để phân tích kết quả theo từng nhóm dữ liệu.

### 12.12. So sánh với Majority-class Baseline

Tập Test gồm:

- 27 ảnh Cover.
- 54 ảnh Stego.

Nếu một bộ phân loại luôn dự đoán Stego, kết quả sẽ là:

| Metric | Always-Stego Baseline |
|---|---:|
| Accuracy | 66.67% |
| Precision | 66.67% |
| Recall | 100.00% |
| F1-score | 80.00% |
| FPR | 100.00% |
| FNR | 0.00% |
| Detection Error | 50.00% |
| Balanced Accuracy | 50.00% |

So sánh:

| Metric | Always-Stego | SPAM-686 | Full SRM |
|---|---:|---:|---:|
| Accuracy (%) | 66.67 | 66.67 | 74.07 |
| F1-score (%) | 80.00 | 78.74 | 83.72 |
| Detection Error (%) | 50.00 | 46.30 | 38.89 |
| Balanced Accuracy (%) | 50.00 | 53.70 | 61.11 |

Majority-class Baseline được tính trực tiếp từ phân bố nhãn của tập Test, không phải một mô hình học máy được huấn luyện riêng.

Kết quả cho thấy Accuracy của SPAM bằng với phương pháp luôn dự đoán Stego.

Tuy nhiên, SPAM có Balanced Accuracy cao hơn và Detection Error thấp hơn Majority-class Baseline.

Full SRM cải thiện cả Accuracy, F1-score và Balanced Accuracy so với baseline này.

Phân tích trên cho thấy không nên chỉ sử dụng Accuracy hoặc Recall để đánh giá hệ thống steganalysis.

### 12.13. Khả năng tái lập Benchmark

Các file thống kê trích xuất đã được sao lưu vào thư mục kết quả thực nghiệm:

```text
results/image_ml_spam_benchmark/spam_extraction_stats.json
results/image_ml_srm_pilot/srm_extraction_stats.json
```

Nội dung hai file sao lưu đã được kiểm tra và xác nhận giống với file gốc trong data/processed/.

Benchmark sử dụng các artifact đã được lưu trong Git repository.

Có thể tái tạo bảng và biểu đồ trong thư mục tạm bằng lệnh:

```bash
python -m pytest \
    tests/test_compare_image_ml.py::test_benchmark_regeneration \
    -v
```

Bộ kiểm thử sử dụng thư mục tạm để không ghi đè các kết quả gốc.

Chương trình benchmark chính:

```bash
python -m benchmarks.compare_image_ml
```

Chương trình sẽ từ chối thực thi nếu thư mục đầu ra đã chứa kết quả.

Khả năng tái lập ở đây đề cập đến việc tái tạo bảng và biểu đồ từ artifact đã lưu.

Để tái lập toàn bộ quá trình trích xuất, huấn luyện và suy luận, cần có dataset gốc, metadata tương ứng và môi trường phần mềm phù hợp.

### 12.14. Kết luận Benchmark

Trong phạm vi Pilot Dataset:

- Full SRM đạt ROC-AUC cao hơn SPAM-686.
- Full SRM đạt Accuracy và Balanced Accuracy cao hơn.
- Full SRM giảm Detection Error.
- SPAM có chi phí trích xuất, huấn luyện và suy luận thấp hơn.
- Cả hai mô hình vẫn có tỷ lệ báo động sai cao.
- Hai inference pipeline đều tạo kết quả nhất quán với artifact đánh giá.

SPAM-686 phù hợp với vai trò baseline có chi phí tính toán thấp.

Full SRM phù hợp với vai trò phương pháp rich-model đối chứng để nghiên cứu khả năng cải thiện hiệu quả phân loại.

Chưa lựa chọn một mô hình tối ưu cuối cùng cho mọi trường hợp sử dụng.

Cần thực nghiệm trên Full Dataset, phân tích ngưỡng phân loại và đánh giá khả năng tổng quát hóa trước khi đưa ra quyết định triển khai chính thức.

## 13. Inference Pipeline và tích hợp hệ thống

### 13.1. Mục tiêu

Inference Pipeline được xây dựng nhằm cung cấp giao diện dự đoán thống nhất cho hai mô hình:

- SPAM-686 + XGBoost.
- Full SRM + XGBoost.

Module tiếp nhận đường dẫn ảnh, trích xuất đặc trưng tương ứng, thực hiện phân loại và trả về kết quả dự đoán.

Inference Pipeline không yêu cầu huấn luyện lại mô hình khi thực hiện dự đoán.

### 13.2. Các module liên quan

```text
evaluation/interface.py
models/predict_image_ml.py
features/spam.py
features/srm.py
```

Trong đó:

| Module | Responsibility |
|---|---|
| evaluation/interface.py | Định nghĩa giao diện detector chung |
| models/predict_image_ml.py | Tải mô hình và thực hiện inference |
| features/spam.py | Trích xuất đặc trưng SPAM-686 |
| features/srm.py | Trích xuất đặc trưng Full SRM |

### 13.3. Giao diện detector chung

Module Image ML sử dụng giao diện StegoDetector được định nghĩa trong evaluation/interface.py.

Các thành phần chính:

- name: tên mô hình.
- modality: loại dữ liệu.
- predict_proba(file_path): trả về điểm dự đoán Stego.
- predict(file_path, threshold): trả về kết quả phân loại.

Cấu trúc Prediction:

```python
@dataclass
class Prediction:
    label: int
    score: float
    model_name: str
    elapsed_sec: Optional[float] = None
```

Ý nghĩa các trường:

| Field | Type | Description |
|---|---|---|
| label | int | 0: Cover, 1: Stego |
| score | float | Điểm dự đoán Stego |
| model_name | str | Tên mô hình sử dụng |
| elapsed_sec | float | Thời gian suy luận tính bằng giây |

Điểm score nằm trong khoảng từ 0 đến 1.

Điểm này chưa được xác nhận là xác suất đã hiệu chỉnh, do đó không nên diễn giải trực tiếp thành mức độ chắc chắn tuyệt đối của mô hình.

### 13.4. Khởi tạo mô hình SPAM-686

```python
from models.predict_image_ml import ImageMLDetector

spam_detector = ImageMLDetector(
    model_dir="models/image_ml_spam_benchmark",
    feature_extractor="spam",
    n_jobs=2
)
```

Model artifacts:

```text
models/image_ml_spam_benchmark/
├── spam_xgboost.json
└── spam_xgboost_config.json
```

Cấu hình chính:

| Property | Value |
|---|---|
| Model name | SPAM-686 + XGBoost |
| Modality | image |
| Feature dimension | 686 |
| Best iteration | 138 |
| Classification threshold | 0.534911572933197 |

### 13.5. Khởi tạo mô hình Full SRM

```python
from models.predict_image_ml import ImageMLDetector

srm_detector = ImageMLDetector(
    model_dir="models/image_ml_srm_pilot",
    feature_extractor="srm",
    n_jobs=2
)
```

Model artifacts:

```text
models/image_ml_srm_pilot/
├── srm_xgboost.json
└── srm_xgboost_config.json
```

Cấu hình chính:

| Property | Value |
|---|---|
| Model name | Full SRM + XGBoost |
| Modality | image |
| Feature dimension | 34671 |
| Best iteration | 44 |
| Classification threshold | 0.47825324535369873 |

### 13.6. Thực hiện dự đoán

Ví dụ sử dụng SPAM:

```python
image_path = "path/to/image.pgm"

prediction = spam_detector.predict(image_path)

print("Model:", prediction.model_name)
print("Label:", prediction.label)
print("Stego score:", prediction.score)
print("Elapsed seconds:", prediction.elapsed_sec)
```

Ví dụ sử dụng Full SRM:

```python
prediction = srm_detector.predict(image_path)

print("Model:", prediction.model_name)
print("Label:", prediction.label)
print("Stego score:", prediction.score)
print("Elapsed seconds:", prediction.elapsed_sec)
```

Đường dẫn image_path phải được thay thế bằng đường dẫn ảnh thực tế.

Hai mô hình sử dụng cùng cấu trúc kết quả, giúp hệ thống tích hợp không cần xây dựng hai giao diện xử lý riêng biệt.

### 13.7. Lấy điểm dự đoán

```python
spam_score = spam_detector.predict_proba(image_path)

srm_score = srm_detector.predict_proba(image_path)
```

Phương thức predict_proba trả về điểm dự đoán của lớp Stego.

Phương thức này không trực tiếp trả về nhãn Cover hoặc Stego.

### 13.8. Sử dụng ngưỡng phân loại

Mặc định, ImageMLDetector sử dụng ngưỡng phân loại được lưu trong configuration.

```python
prediction = spam_detector.predict(image_path)
```

Có thể truyền ngưỡng tùy chỉnh:

```python
prediction = spam_detector.predict(
    image_path,
    threshold=0.5
)
```

Ngưỡng 0.5 trong ví dụ chỉ nhằm minh họa cách sử dụng API.

Khi tái lập kết quả thực nghiệm, phải sử dụng ngưỡng mặc định đã được lựa chọn trên Validation.

Không thay đổi ngưỡng dựa trên kết quả Test rồi báo cáo lại như một đánh giá độc lập.

### 13.9. Lưu đồ chi tiết Inference Pipeline

```mermaid
flowchart TD
    A[Initialize ImageMLDetector] --> B[Load Model Configuration]
    B --> C[Load XGBoost Model]
    C --> D[Validate Model and Feature Compatibility]

    D --> E[Receive Image Path]
    E --> F{Image Exists and Is Valid}

    F -->|No| G[Raise Input Error]
    F -->|Yes| H[Load Grayscale Image]

    H --> I{Configured Feature Extractor}

    I -->|SPAM| J[Extract 686 Features]
    I -->|SRM| K[Extract 34671 Features]

    J --> L[Validate Feature Vector]
    K --> L

    L --> M[Reshape Feature Vector]
    M --> N[XGBoost Predict Proba]
    N --> O[Obtain Stego Score]

    O --> P[Load Classification Threshold]
    P --> Q{Score Greater Than or Equal to Threshold}

    Q -->|Yes| R[Label 1 Stego]
    Q -->|No| S[Label 0 Cover]

    R --> T[Build Prediction Result]
    S --> T

    T --> U[Return Label Score Model Name and Time]
```

### 13.10. Kiểm tra tính tương thích của mô hình

ImageMLDetector thực hiện các kiểm tra cần thiết khi khởi tạo và suy luận:

- Model file tồn tại.
- Configuration file tồn tại.
- Feature extractor được hỗ trợ.
- Số chiều đặc trưng phù hợp với configuration.
- Số chiều đầu vào của mô hình phù hợp với bộ trích xuất.
- Best iteration nhất quán với thông tin mô hình.
- Ngưỡng phân loại hợp lệ.
- Số CPU threads hợp lệ.
- Ảnh đầu vào hợp lệ.
- Vector đặc trưng có số chiều chính xác và giá trị hữu hạn.

Các kiểm tra này giúp hạn chế việc sử dụng nhầm mô hình SPAM với vector Full SRM hoặc ngược lại.

### 13.11. Hướng dẫn tích hợp cho TV5

Khuyến nghị khởi tạo các detector một lần khi hệ thống bắt đầu hoạt động:

```python
from models.predict_image_ml import ImageMLDetector

IMAGE_ML_DETECTORS = {
    "spam": ImageMLDetector(
        model_dir="models/image_ml_spam_benchmark",
        feature_extractor="spam",
        n_jobs=2
    ),
    "srm": ImageMLDetector(
        model_dir="models/image_ml_srm_pilot",
        feature_extractor="srm",
        n_jobs=2
    )
}
```

Ví dụ hàm tích hợp:

```python
def predict_image_ml(file_path, method="spam"):
    if method not in IMAGE_ML_DETECTORS:
        raise ValueError("Unsupported Image ML method.")

    detector = IMAGE_ML_DETECTORS[method]
    result = detector.predict(file_path)

    return {
        "modality": "image",
        "method": method,
        "model_name": result.model_name,
        "predicted_label": result.label,
        "class_name": "stego" if result.label == 1 else "cover",
        "score": float(result.score),
        "elapsed_sec": result.elapsed_sec
    }
```

Đây là ví dụ adapter tích hợp được đề xuất cho TV5, không phải xác nhận rằng hàm này đã tồn tại trong module hệ thống.

Nếu hệ thống có schema kết quả chung khác, TV5 cần ánh xạ các trường tương ứng.

### 13.12. Luồng tích hợp hệ thống đề xuất

```mermaid
flowchart TD
    A[User Uploads Image] --> B[System Validates Uploaded File]
    B --> C[Select Image Detection Model]

    C --> D{Detection Method}

    D -->|SPAM| E[SPAM Detector]
    D -->|Full SRM| F[SRM Detector]
    D -->|CNN| G[Image CNN Detector]

    E --> H[Unified Prediction Result]
    F --> H
    G --> H

    H --> I[System Result Processing]
    I --> J[Display Detection Result]
    I --> K[Display Model and Execution Time]
```

Lưu đồ thể hiện phương án tích hợp đề xuất giữa Image ML và Image CNN.

Image CNN thuộc phạm vi triển khai của TV3.

Giao diện hệ thống và việc tích hợp cuối cùng thuộc phạm vi triển khai của TV5.

### 13.13. Yêu cầu đối với hệ thống tích hợp

- Không resize ảnh trước khi chuyển vào Image ML Detector.
- Không tự động chuyển ảnh RGB thành grayscale.
- Không sử dụng nhầm model file và configuration file.
- Không cố định ngưỡng 0.5 thay cho ngưỡng đã lưu.
- Không tải lại mô hình cho mỗi lần dự đoán nếu không cần thiết.
- Xử lý lỗi đầu vào và lỗi suy luận phù hợp.
- Không diễn giải score thành xác suất chắc chắn tuyệt đối.
- Hiển thị rõ mô hình đang được sử dụng.
- Thông báo phạm vi dữ liệu mà mô hình đã được đánh giá.

SPAM có thể được cung cấp như lựa chọn suy luận nhanh.

Full SRM có thể được cung cấp như lựa chọn rich-model để so sánh kết quả.

Đây là đề xuất phục vụ phiên bản Pilot, chưa phải quyết định triển khai mô hình cuối cùng.

## 14. Kiểm thử và khả năng tái lập

### 14.1. Mục tiêu kiểm thử

Bộ kiểm thử được xây dựng nhằm xác nhận:

- Tính hợp lệ của dữ liệu đầu vào.
- Tính nhất quán của metadata.
- Số chiều và kiểu dữ liệu của đặc trưng.
- Khả năng huấn luyện mô hình.
- Khả năng lưu và tải lại mô hình.
- Tính chính xác của công thức đánh giá.
- Tính nhất quán của inference.
- Khả năng tái tạo kết quả benchmark.
- Khả năng phát hiện cấu hình không hợp lệ.
- Khả năng bảo vệ artifact đã tồn tại.

Kiểm thử phần mềm không thay thế cho đánh giá hiệu quả khoa học của mô hình.

### 14.2. Cấu trúc bộ kiểm thử

| Test Module | Scope |
|---|---|
| test_spam.py | Bộ trích xuất SPAM |
| test_spam_custom.py | Phiên bản SPAM tự triển khai |
| test_srm.py | Bộ trích xuất Full SRM |
| test_metadata_adapter.py | Chuẩn hóa và kiểm tra metadata |
| test_extract_image_features.py | Feature Extraction Pipeline |
| test_srm_pipeline.py | Full SRM Extraction Pipeline |
| test_train_image_ml.py | Huấn luyện Image ML |
| test_train_srm.py | Huấn luyện Full SRM |
| test_predict_image_ml.py | SPAM Inference |
| test_predict_srm.py | Full SRM Inference |
| test_compare_image_ml.py | Benchmark Comparison |
| test_metrics.py | Các chỉ số đánh giá |
| test_validate.py | Kiểm tra dữ liệu |

Bộ kiểm thử bao gồm unit tests, integration tests và regression tests.

### 14.3. Kiểm thử toàn bộ module

Lệnh:

```bash
python -m pytest -q
```

Kết quả ghi nhận sau khi hoàn thành Benchmark Comparison:

```text
197 passed in 15.52s
```

Kết quả trên phản ánh trạng thái mã nguồn tại lần kiểm thử đã ghi nhận.

Thời gian chạy có thể thay đổi giữa các môi trường.

### 14.4. Kiểm thử Full SRM

Các nhóm kiểm thử đã thực hiện:

| Test Group | Passed |
|---|---:|
| Full SRM feature extraction | 19 |
| Full SRM extraction pipeline | 10 |
| Full SRM training | 13 |
| Full SRM inference | 33 |

Các nhóm trên là những phần thuộc bộ kiểm thử tổng thể, không phải số lượng kiểm thử bổ sung ngoài 197 tests.

Các lệnh chạy riêng:

```bash
python -m pytest tests/test_srm.py -q

python -m pytest tests/test_srm_pipeline.py -q

python -m pytest tests/test_train_srm.py -q

python -m pytest tests/test_predict_srm.py -q
```

### 14.5. Kiểm thử Benchmark Comparison

Lệnh:

```bash
python -m pytest tests/test_compare_image_ml.py -q
```

Kết quả ghi nhận:

```text
22 passed in 5.10s
```

Các kiểm thử bao gồm:

- Đọc artifact thực nghiệm.
- Kiểm tra tính nhất quán của metadata.
- Kiểm tra thứ tự mẫu Test.
- Kiểm tra nhãn và điểm dự đoán.
- Kiểm tra cấu hình mô hình.
- Phát hiện artifact không hợp lệ.
- Kiểm tra kết quả tổng hợp.
- Tái tạo bảng CSV và biểu đồ.
- Kiểm tra cơ chế bảo vệ thư mục đầu ra.

Benchmark regression tests sử dụng các artifact Pilot đã lưu trong repository.

### 14.6. Smoke Test

Module tạo dữ liệu kiểm thử tổng hợp:

```text
tests/fixtures/generate_image_ml_smoke_data.py
```

Smoke Test được sử dụng để xác nhận pipeline có thể hoạt động trên dữ liệu đặc trưng tổng hợp.

Dữ liệu tổng hợp không đại diện cho ảnh Cover hoặc Stego thực tế.

Các chỉ số Accuracy, F1-score hoặc ROC-AUC từ Smoke Test không được sử dụng làm bằng chứng về hiệu quả phát hiện ẩn mã.

### 14.7. Benchmark phiên bản SPAM tự triển khai

Module:

```text
benchmarks/benchmark_spam.py
```

Benchmark kỹ thuật được thực hiện trên một ảnh grayscale mẫu camera.png.

Nguồn ảnh:

https://github.com/scikit-image/scikit-image

Điều kiện đo:

- Kích thước ảnh: 512 x 512.
- Một lần warm-up.
- 20 lần đo.
- So sánh phiên bản SPAM tự triển khai với Sealwatch.

Kết quả:

| Implementation | Average time (ms) | Standard deviation (ms) |
|---|---:|---:|
| Custom SPAM | 23.8318 | 1.0805 |
| Sealwatch SPAM | 2.4416 | 0.0935 |

Tỷ lệ thời gian quan sát được xấp xỉ 9.76 lần.

Tuy nhiên, kết quả vector đặc trưng của hai phiên bản không tương đương hoàn toàn.

Do đó, đây chỉ là benchmark kỹ thuật giữa hai cách triển khai hiện có, không phải phép so sánh hiệu năng giữa hai thuật toán đã được chứng minh tương đương.

Sealwatch được lựa chọn cho thực nghiệm chính.

### 14.8. Kiểm chứng mô hình sau khi lưu

Quy trình kiểm chứng:

```mermaid
flowchart TD
    A[Saved Model and Configuration] --> B[Initialize Detector]
    C[Saved Test Predictions] --> D[Load Reference Results]

    B --> E[Read Test Images]
    E --> F[Run End-to-End Inference]

    F --> G[Compare Predicted Labels]
    D --> G

    G --> H[Compare Prediction Scores]
    H --> I[Check Numerical Tolerance]

    I --> J{All Samples Consistent}

    J -->|Yes| K[Verification Success]
    J -->|No| L[Verification Failure]
```

Cả SPAM và Full SRM đều đạt kết quả nhất quán trên 81/81 ảnh Test.

Sai số tối đa giữa điểm dự đoán trực tiếp và điểm dự đoán đã lưu nhỏ hơn ngưỡng 1e-6.

Kết quả xác nhận tính nhất quán của pipeline sau khi tải lại mô hình, không xác nhận rằng tất cả dự đoán đều đúng với nhãn thực tế.

### 14.9. Quản lý phiên bản

Module được phát triển trên branch:

```text
feature/image-ml
```

Các mốc phát triển chính:

| Commit | Development Milestone |
|---|---|
| e628736 | Metadata Adapter |
| 63fbb33 | SPAM Pilot Model and Results |
| 1ece845 | Full SRM Feature Extractor |
| a4fc64d | Full SRM Extraction Pipeline |
| cc8ae37 | Full SRM Training Pipeline |
| eff8cc9 | Full SRM Inference |
| cf6b2eb | SPAM and Full SRM Benchmark |

Các commit lưu lại quá trình phát triển và hỗ trợ truy vết thay đổi mã nguồn.

### 14.10. Điều kiện tái lập thực nghiệm

Để tái lập toàn bộ thực nghiệm, cần:

1. Mã nguồn tại phiên bản tương ứng.
2. Dataset gốc hoặc Pilot Dataset.
3. Metadata và split tương ứng.
4. Môi trường Python và phiên bản thư viện phù hợp.
5. Cấu hình bộ trích xuất đặc trưng.
6. Cấu hình XGBoost.
7. Tài nguyên CPU, RAM và dung lượng lưu trữ phù hợp.

Các artifact đã lưu cho phép kiểm tra mô hình và tái tạo benchmark mà không cần huấn luyện lại.

Tuy nhiên, tái lập toàn bộ kết quả từ ảnh gốc vẫn yêu cầu dataset tương ứng.

## 15. Thảo luận, hạn chế và hướng phát triển

### 15.1. Đánh giá kết quả đạt được

Module đã hoàn thành:

- Chuẩn hóa metadata chung.
- Trích xuất SPAM-686.
- Trích xuất Full SRM.
- Huấn luyện hai mô hình XGBoost trên Pilot Dataset.
- Lựa chọn ngưỡng phân loại trên Validation.
- Đánh giá trên Test Dataset.
- Lưu model artifacts và configuration.
- Xây dựng inference pipeline thống nhất.
- Kiểm chứng kết quả inference.
- Benchmark hai phương pháp.
- Kiểm thử tự động.
- Chuẩn bị giao diện tích hợp hệ thống.

Các kết quả trên xác nhận tính khả thi về mặt triển khai của hai phương pháp Image ML.

### 15.2. Sự đánh đổi giữa hiệu quả phát hiện và tài nguyên

Trong thực nghiệm Pilot, Full SRM đạt:

- ROC-AUC cao hơn.
- Accuracy cao hơn.
- Balanced Accuracy cao hơn.
- Detection Error thấp hơn.

Tuy nhiên, Full SRM yêu cầu:

- Vector đặc trưng lớn hơn.
- Dung lượng lưu trữ lớn hơn.
- Thời gian trích xuất dài hơn.
- Thời gian huấn luyện dài hơn.
- Thời gian suy luận dài hơn.

SPAM có ưu thế về chi phí tính toán nhưng khả năng phân biệt hai lớp còn hạn chế trong thực nghiệm hiện tại.

Việc lựa chọn mô hình cần xem xét đồng thời chất lượng phân loại, tỷ lệ báo động sai và yêu cầu tài nguyên.

### 15.3. Phạm vi và giới hạn kết luận

Module đã có kết quả Pilot trên 600 ảnh và thực nghiệm Full Dataset trên 30.000 ảnh. Tuy nhiên, các kết quả này chỉ phản ánh dataset hiện tại với ảnh grayscale PGM 256 x 256, hai phương pháp nhúng WOW và S-UNIWARD, payload 0.4 bpp.

Việc mở rộng số lượng ảnh giúp đánh giá ổn định hơn so với Pilot, nhưng chưa đủ để khẳng định khả năng tổng quát hóa sang nguồn ảnh, payload hoặc thuật toán nhúng khác.

Các thí nghiệm E0–E5 của SPAM và E0–E3 của SRM sử dụng những mục tiêu lựa chọn ngưỡng khác nhau; vì vậy cần nêu rõ tiêu chí F1 hoặc Balanced Accuracy khi so sánh kết quả.

### 15.4. Hạn chế về tỷ lệ báo động sai

FPR của SPAM:

```math
FPR_{\text{SPAM}}=85.19\%
```

FPR của Full SRM:

```math
FPR_{\text{SRM}}=77.78\%
```

Cả hai mô hình đều nhận nhầm nhiều ảnh Cover thành Stego.

Đây là hạn chế quan trọng đối với hệ thống phát hiện ẩn mã.

Một mô hình có Recall cao nhưng FPR quá lớn có thể tạo ra nhiều cảnh báo không chính xác.

Cần nghiên cứu thêm:

- Lựa chọn ngưỡng theo Balanced Accuracy.
- Lựa chọn ngưỡng theo Detection Error.
- Điều chỉnh trọng số lớp.
- Phân tích Precision-Recall Curve.
- Đánh giá khả năng hiệu chỉnh điểm dự đoán.

Các phương pháp trên cần được lựa chọn và đánh giá bằng Validation, không tối ưu trực tiếp trên Test.

### 15.5. Hạn chế về phân bố lớp

Dataset hiện tại có tỷ lệ:

```math
Cover:Stego=1:2
```

Việc sử dụng F1-score của lớp Stego để lựa chọn ngưỡng có thể dẫn đến xu hướng ưu tiên phát hiện lớp Stego.

Do đó, Accuracy, Precision, Recall và F1-score cần được phân tích cùng với FPR, FNR, Balanced Accuracy và Detection Error.

### 15.6. Hạn chế về payload

Dataset ảnh hiện tại sử dụng payload 0.4 bpp.

Chưa thực hiện thực nghiệm với nhiều mức payload khác nhau.

Do đó, chưa thể đánh giá:

- Ảnh hưởng của payload đến khả năng phát hiện.
- Khả năng phát hiện ở payload thấp.
- Mối quan hệ giữa payload và ROC-AUC.
- Khả năng tổng quát hóa giữa các mức payload.

Phân tích ảnh hưởng của payload đối với ảnh số được xem là hướng thực nghiệm bổ sung.

### 15.7. Hạn chế về khả năng tổng quát hóa

Hai mô hình hiện được đánh giá trên:

- Ảnh grayscale.
- Định dạng PGM.
- Kích thước 256 x 256.
- Hai thuật toán nhúng WOW và S-UNIWARD.
- Payload 0.4 bpp.

Chưa có đủ thực nghiệm để xác nhận hiệu quả đối với:

- Ảnh RGB.
- Ảnh JPEG có dấu vết nhúng trong miền nén.
- Dataset có nguồn ảnh khác.
- Thuật toán nhúng chưa xuất hiện trong quá trình huấn luyện.
- Ảnh có kích thước khác.
- Ảnh đã trải qua các phép biến đổi hoặc nén lại.

Khả năng đọc một định dạng ảnh không đồng nghĩa với khả năng phát hiện đáng tin cậy trên định dạng đó.

### 15.8. Hạn chế về kiểm soát Data Leakage

Module đã kiểm tra tính nhất quán của group_id và dataset split.

Không phát hiện group_id xuất hiện đồng thời trong nhiều tập dữ liệu.

Tuy nhiên, chưa thực hiện đầy đủ:

- Kiểm tra hash nội dung của toàn bộ ảnh.
- Phát hiện ảnh gần trùng lặp.
- Đánh giá độc lập nguồn gốc của toàn bộ dataset.

Do đó, kết quả kiểm tra hiện tại chỉ xác nhận không phát hiện rò rỉ theo quy tắc group_id đã triển khai.

### 15.9. Hạn chế về Benchmark

Hai mô hình sử dụng cùng cấu hình XGBoost để hỗ trợ so sánh.

Tuy nhiên:

- Chưa tối ưu hyperparameters riêng cho từng mô hình.
- Chưa thực hiện nhiều random seeds.
- Chưa thực hiện đánh giá độ bất định của các chỉ số.
- Chưa thực hiện kiểm định ý nghĩa thống kê.
- Chưa đo hiệu năng lặp lại trong môi trường được kiểm soát đầy đủ.
- Chưa so sánh với các bộ phân loại khác như Random Forest, SVM hoặc Ensemble Classifier.

Vì vậy, các kết quả Pilot chỉ được xem là benchmark ban đầu, chưa đủ cơ sở để đưa ra kết luận tổng quát.

### 15.10. Tài nguyên và xử lý Full Dataset

Full Dataset gồm 30000 ảnh và đã được sử dụng trong các thí nghiệm SPAM-686 và Full SRM. Dung lượng ma trận đặc trưng float32 được tính:

Dung lượng ma trận đặc trưng float32 được tính:

```math
Storage=N\times d\times4
```

Trong đó:

- N: số lượng ảnh.
- d: số chiều đặc trưng.
- 4: số byte của một giá trị float32.

Ước tính:

| Feature Extractor | Matrix Shape | Estimated Storage |
|---|---|---:|
| SPAM-686 | 30000 x 686 | 82.32 MB |
| Full SRM | 30000 x 34671 | 4.16052 GB |

Các giá trị sử dụng đơn vị lưu trữ thập phân.

Dung lượng trên chưa bao gồm:

- Dataset ảnh gốc.
- Metadata.
- Bản sao dữ liệu khi phân chia Train, Validation và Test.
- Bộ nhớ tạm của quá trình trích xuất.
- Bộ nhớ sử dụng khi xây dựng histogram của XGBoost.
- Model artifacts và kết quả đánh giá.

Môi trường Codespaces tại thời điểm kiểm tra có khoảng 7.8 GiB RAM và khoảng 4.6 GB dung lượng đĩa còn trống theo số liệu đã ghi nhận.

Do ma trận Full SRM có kích thước lớn, quá trình huấn luyện được thực hiện bằng cơ chế External Memory để hạn chế nhu cầu nạp toàn bộ dữ liệu vào RAM. Các lần chạy cần theo dõi dung lượng đĩa tạm và khả năng tiếp tục từ checkpoint.

### 15.11. Hướng tối ưu tài nguyên

Các phương án cần nghiên cứu:

- Trích xuất đặc trưng theo batch.
- Lưu ma trận đặc trưng bằng memory mapping.
- Hạn chế tạo bản sao dữ liệu không cần thiết.
- Nghiên cứu XGBoost External Memory.
- Sử dụng môi trường có RAM và dung lượng đĩa lớn hơn.
- Đánh giá khả năng giảm chiều đặc trưng nếu phù hợp.

Trong thực nghiệm Full SRM, nhóm đã sử dụng XGBoost External Memory và cơ chế checkpoint/resume. Các phương án giảm chiều đặc trưng hoặc thay đổi biểu diễn dữ liệu vẫn cần được đánh giá riêng trước khi áp dụng.

Mọi phương pháp giảm chiều hoặc biến đổi đặc trưng có tham số học từ dữ liệu phải được fit trên Train để hạn chế Data Leakage.

### 15.12. Kế hoạch thực nghiệm tiếp theo

| Priority | Task | Status |
|---|---|---|
| 1 | Hoàn thành Pilot SPAM | Completed |
| 2 | Hoàn thành Pilot Full SRM | Completed |
| 3 | Benchmark SPAM và Full SRM | Completed |
| 4 | Kiểm thử inference | Completed |
| 5 | Bàn giao model artifacts và API | Pending |
| 6 | Tích hợp vào StegaDetect | Pending |
| 7 | Huấn luyện SPAM và Full SRM trên Full Dataset | Completed |
| 8 | So sánh với Image CNN | Pending |
| 9 | Phân tích và tối ưu ngưỡng | Pending |
| 10 | Đánh giá khả năng tổng quát hóa | Pending |

Trạng thái Completed áp dụng cho các thí nghiệm đã có artifact và kết quả tương ứng. Việc tích hợp end-to-end vào toàn bộ hệ thống StegaDetect và đánh giá chéo với Image CNN vẫn đang chờ hoàn tất.

### 15.13. Kết luận module

Module Image Machine Learning đã xây dựng hai pipeline phát hiện ẩn mã dựa trên SPAM-686 và Full SRM kết hợp XGBoost. Ngoài benchmark Pilot, nhóm đã hoàn thành các thí nghiệm trên Full Dataset 30.000 ảnh với nhiều cấu hình lựa chọn ngưỡng và xử lý mất cân bằng lớp.

Kết quả Full Dataset cho thấy Full SRM có hiệu quả phân loại tổng thể tốt hơn SPAM trong các cấu hình Balanced Accuracy được báo cáo, nhưng chi phí huấn luyện cao hơn đáng kể. SPAM có ưu thế về tốc độ và tài nguyên, trong khi hiệu quả phát hiện phụ thuộc rõ rệt vào tiêu chí chọn ngưỡng.

Các kết quả là bằng chứng thực nghiệm trên dataset và cấu hình hiện tại, chưa chứng minh khả năng tổng quát hóa trên mọi nguồn ảnh hoặc thuật toán nhúng. Công việc tiếp theo là hoàn thiện tích hợp, kiểm thử end-to-end và so sánh với phương pháp học sâu.

## 16. Kết quả thực nghiệm trên Full Dataset

### 16.1. Thiết kế thực nghiệm

Full Dataset gồm 30.000 ảnh, được chia theo metadata có sẵn:

| Split | Cover | Stego (WOW + S-UNIWARD) | Total |
|---|---:|---:|---:|
| Train | 7000 | 14000 | 21000 |
| Validation | 1500 | 3000 | 4500 |
| Test | 1500 | 3000 | 4500 |
| Total | 10000 | 20000 | 30000 |

Hai pipeline được thực hiện độc lập:

| Pipeline | Feature dimension | Classifier |
|---|---:|---|
| SPAM-686 | 686 | XGBoost |
| Full SRM | 34671 | XGBoost |

Các experiment SPAM E0–E5 và SRM E0–E3 khảo sát những cách xử lý mất cân bằng lớp và tiêu chí lựa chọn ngưỡng khác nhau. Ngưỡng được chọn trên Validation; Test chỉ dùng để đánh giá cuối cùng.

### 16.2. Cấu hình huấn luyện và xử lý tài nguyên

Cấu hình XGBoost cơ sở:

| Parameter | Value |
|---|---:|
| n_estimators | 1000 |
| max_depth | 4 |
| learning_rate | 0.03 |
| subsample | 0.8 |
| colsample_bytree | 0.8 |
| eval_metric | logloss |
| early_stopping_rounds | 50 |
| tree_method | hist |
| random_state | 42 |
| n_jobs | 2 |

Full SRM có 34.671 đặc trưng trên mỗi ảnh. Để xử lý ma trận lớn, pipeline sử dụng XGBoost External Memory thông qua `xgb.train` và `DMatrix` external-memory. Cấu hình thực nghiệm sử dụng `max_bin=64`, `max_cached_hist_node=2` và cache tại `/tmp`. Cơ chế checkpoint/resume hỗ trợ tiếp tục các lần chạy dài khi cần.

Các thành phần triển khai liên quan gồm:

```text
features/extract_srm_checkpoint.py
models/srm_external_data.py
models/train_srm_external.py
```

### 16.3. Kết quả SPAM-686 trên Full Dataset

SPAM được chạy với sáu cấu hình E0–E5. Các chỉ số dưới đây được tính trên Test:

| Experiment | Accuracy | Precision | Recall | F1 | ROC-AUC | FPR | FNR | Balanced Accuracy | Detection Error |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E0 – Baseline F1 | 0.7271 | 0.7157 | 0.9800 | 0.8272 | 0.7365 | 0.7787 | 0.0200 | 0.6007 | 0.3993 |
| E1 – Weighted F1 | 0.7278 | 0.7169 | 0.9777 | 0.8272 | 0.7349 | 0.7720 | 0.0223 | 0.6028 | 0.3972 |
| E2 – Balanced F1 | 0.7318 | 0.7216 | 0.9730 | 0.8287 | 0.7339 | 0.7507 | 0.0270 | 0.6112 | 0.3888 |
| E3 – Baseline BA | 0.6558 | 0.7824 | 0.6700 | 0.7219 | 0.7365 | 0.3727 | 0.3300 | 0.6487 | 0.3513 |
| E4 – Weighted BA | 0.6387 | 0.7928 | 0.6200 | 0.6958 | 0.7349 | 0.3240 | 0.3800 | 0.6480 | 0.3520 |
| E5 – Balanced BA | 0.6622 | 0.7788 | 0.6890 | 0.7312 | 0.7339 | 0.3913 | 0.3110 | 0.6488 | 0.3512 |

Ngưỡng phân loại được chọn trên Validation:

| Experiment | Threshold | Class weighting / sampling |
|---|---:|---|
| E0 | 0.499026 | Baseline, scale_pos_weight = 1.0 |
| E1 | 0.367980 | Weighted, scale_pos_weight = 0.5 |
| E2 | 0.358432 | Balanced training subset: 7000 Cover + 7000 Stego |
| E3 | 0.668697 | Baseline |
| E4 | 0.520933 | Weighted, scale_pos_weight = 0.5 |
| E5 | 0.494965 | Balanced training subset: 7000 Cover + 7000 Stego |

Thời gian huấn luyện SPAM:

| Experiment | Training time (seconds) |
|---|---:|
| E0 | 72.92 |
| E1 | 71.88 |
| E2 | 61.16 |
| E3 | 72.54 |
| E4 | 71.52 |
| E5 | 61.03 |

Các experiment tối ưu F1 có Recall cao nhưng FPR lớn. Khi chuyển sang lựa chọn ngưỡng theo Balanced Accuracy, FPR giảm đáng kể, đổi lại Recall giảm. Đây là sự đánh đổi giữa phát hiện Stego và hạn chế báo động nhầm ảnh Cover.

### 16.4. Kết quả Full SRM trên Full Dataset

Full SRM được chạy với bốn experiment E0–E3:

| Experiment | Accuracy | Precision | Recall | F1 | ROC-AUC | FPR | FNR | Balanced Accuracy | Detection Error |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E0 – Baseline F1 | 0.7982 | 0.7909 | 0.9480 | 0.8623 | 0.8582 | 0.5013 | 0.0520 | 0.7233 | 0.2767 |
| E1 – Balanced F1 | 0.7931 | 0.7742 | 0.9737 | 0.8625 | 0.8508 | 0.5680 | 0.0263 | 0.7028 | 0.2972 |
| E2 – Weighted F1 | 0.7944 | 0.7776 | 0.9687 | 0.8627 | 0.8569 | 0.5540 | 0.0313 | 0.7073 | 0.2927 |
| E3 – Baseline BA | 0.7624 | 0.8494 | 0.7823 | 0.8145 | 0.8582 | 0.2773 | 0.2177 | 0.7525 | 0.2475 |

Ngưỡng phân loại được chọn trên Validation:

| Experiment | Threshold | Ghi chú |
|---|---:|---|
| E0 | 0.558147 | Baseline, tối ưu F1 |
| E1 | 0.338901 | Balanced, tối ưu F1 |
| E2 | 0.387493 | Weighted, tối ưu F1 |
| E3 | 0.668377 | Baseline, tối ưu Balanced Accuracy |

E3 sử dụng lại mô hình đã huấn luyện ở E0 (`training_reused=true`, `retraining_performed=false`); experiment này chỉ lựa chọn ngưỡng mới theo Balanced Accuracy trên Validation, không huấn luyện lại mô hình.

Thời gian huấn luyện các mô hình SRM:

| Experiment | Training time (seconds) |
|---|---:|
| E0 | 15914.67 |
| E1 | 10623.42 |
| E2 | 14203.65 |
| E3 | Không huấn luyện lại, dùng model E0 |

### 16.5. So sánh cấu hình Balanced Accuracy

Để so sánh khả năng cân bằng giữa hai lớp, có thể đối chiếu SPAM E3 và SRM E3, là các cấu hình baseline lựa chọn ngưỡng theo Balanced Accuracy:

| Metric | SPAM E3 | Full SRM E3 |
|---|---:|---:|
| Accuracy | 0.6558 | 0.7624 |
| Precision | 0.7824 | 0.8494 |
| Recall | 0.6700 | 0.7823 |
| F1-score | 0.7219 | 0.8145 |
| ROC-AUC | 0.7365 | 0.8582 |
| FPR | 0.3727 | 0.2773 |
| FNR | 0.3300 | 0.2177 |
| Balanced Accuracy | 0.6487 | 0.7525 |
| Detection Error | 0.3513 | 0.2475 |

Trong cặp cấu hình này, Full SRM có Balanced Accuracy cao hơn 0.1038 và Detection Error thấp hơn 0.1038. Tuy nhiên, thời gian huấn luyện SRM E0 là 15914.67 giây, trong khi SPAM E3 mất 72.54 giây. SRM E3 dùng lại mô hình E0 nên không phát sinh lần huấn luyện mới.

### 16.6. Nhận xét và giới hạn diễn giải

- Full SRM đạt ROC-AUC và Balanced Accuracy cao hơn SPAM trong các cấu hình được báo cáo, nhưng cần nhiều tài nguyên và thời gian huấn luyện hơn.
- Các experiment tối ưu F1 thường ưu tiên Recall lớp Stego, đồng thời có thể làm tăng FPR.
- Các experiment tối ưu Balanced Accuracy tạo sự cân bằng tốt hơn giữa TPR và TNR, nhưng không nhất thiết đạt F1 cao nhất.
- Không nên so sánh trực tiếp các experiment có mục tiêu lựa chọn ngưỡng khác nhau mà không nêu rõ tiêu chí.
- Kết quả là benchmark trên dataset 30.000 ảnh và cấu hình hiện tại; chưa phải bằng chứng tổng quát cho mọi dataset, payload hoặc thuật toán nhúng.

### 16.7. Vị trí lưu artifact

Model artifacts, configuration, metrics, predictions và training history được lưu theo từng experiment trong các thư mục Full Dataset, tách riêng cho SPAM và SRM. Dataset gốc và các ma trận đặc trưng dung lượng lớn được quản lý cục bộ, không mặc định đưa toàn bộ lên Git repository.

## 17. Tài liệu tham khảo


### 17.1. Công trình nghiên cứu nền tảng

[1] T. Pevny, P. Bas, and J. Fridrich, "Steganalysis by Subtractive Pixel Adjacency Matrix," IEEE Transactions on Information Forensics and Security, vol. 5, no. 2, pp. 215-224, 2010.

DOI: https://doi.org/10.1109/TIFS.2010.2045842

[2] J. Fridrich and J. Kodovsky, "Rich Models for Steganalysis of Digital Images," IEEE Transactions on Information Forensics and Security, vol. 7, no. 3, pp. 868-882, 2012.

DOI: https://doi.org/10.1109/TIFS.2012.2190402

PDF:

https://dde.binghamton.edu/kodovsky/pdf/TIFS2012-SRM.pdf

[3] T. Chen and C. Guestrin, "XGBoost: A Scalable Tree Boosting System," Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining, pp. 785-794, 2016.

DOI: https://doi.org/10.1145/2939672.2939785

### 17.2. Thư viện và tài liệu kỹ thuật

[4] Sealwatch, Steganalysis Feature Extraction Library.

https://github.com/uibk-uncover/sealwatch

[5] Digital Data Embedding Laboratory, Steganalysis Feature Extractors.

https://dde.binghamton.edu/download/feature_extractors/

[6] XGBoost Documentation.

https://xgboost.readthedocs.io/

[7] Scikit-learn Documentation, Model Evaluation.

https://scikit-learn.org/stable/modules/model_evaluation.html

[8] NumPy Documentation.

https://numpy.org/doc/

[9] Pillow Documentation.

https://pillow.readthedocs.io/

[10] Pytest Documentation.

https://docs.pytest.org/

### 17.3. Nguồn dữ liệu

[11] Zenodo Dataset, Record 4884116.

https://zenodo.org/records/4884116

DOI: https://doi.org/10.5281/zenodo.4884116

[12] Digital Data Embedding Laboratory, BOSSBase Dataset Resources.

https://dde.binghamton.edu/download/

[13] Scikit-image, Example Image Data.

https://github.com/scikit-image/scikit-image

### 17.4. Artifact thực nghiệm nội bộ

Các nguồn số liệu thực nghiệm của module:

```text
models/image_ml_spam_benchmark/spam_xgboost_config.json
models/image_ml_srm_pilot/srm_xgboost_config.json

results/image_ml_spam_benchmark/metrics.json
results/image_ml_spam_benchmark/predictions.csv
results/image_ml_spam_benchmark/spam_extraction_stats.json
results/image_ml_spam_benchmark/inference_verification.json

results/image_ml_srm_pilot/metrics.json
results/image_ml_srm_pilot/predictions.csv
results/image_ml_srm_pilot/srm_extraction_stats.json
results/image_ml_srm_pilot/inference_verification.json

results/image_ml_comparison/benchmark_summary.csv
results/image_ml_comparison/embedding_method_summary.csv
```

Các bảng số liệu và nhận xét thực nghiệm trong tài liệu được xây dựng từ những artifact trên.

Các công thức và nguyên lý thuật toán được trình bày dựa trên công trình nghiên cứu nền tảng.

Các lưu đồ, pipeline tích hợp, bộ kiểm thử và phân tích benchmark là nội dung tổng hợp và triển khai của nhóm.

---
