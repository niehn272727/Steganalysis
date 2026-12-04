# StegaDetect – Image Deep Learning Module

> **Project:** StegaDetect – Image & Audio Steganalysis System
>
> **Module:** Image Deep Learning (Yedroudj-Net)
>
> **Responsibility:** TV3 (minhnhat014765)
>
> **Updated:** 04/12/2026
>
> **Status:** Stage 2 baseline training, evaluation, and inference module completed.

---

## 1. Tổng quan và mục tiêu của phần phụ trách

### 1.1. Giới thiệu

Module **Image Deep Learning** là thành phần học sâu của hệ thống **StegaDetect**, thực hiện bài toán phát hiện ẩn mã trong ảnh số bằng mạng nơ-ron tích chập (CNN) trên nền tảng **PyTorch**. Khác với nhánh Image Machine Learning (trích xuất đặc trưng thủ công SPAM/SRM rồi phân loại bằng XGBoost), nhánh Image Deep Learning học trực tiếp biểu diễn phân cấp từ phần dư nhiễu của ảnh thông qua kiến trúc chuyên biệt **Yedroudj-Net** [1].

Hệ thống giải quyết bài toán phân loại nhị phân trên ảnh grayscale 8-bit kích thước `256 × 256`:

| Label | Class | Mô tả |
|---|---|---|
| `0` | Cover | Ảnh gốc không chứa dữ liệu nhúng |
| `1` | Stego | Ảnh đã được nhúng thông tin ẩn (WOW hoặc S-UNIWARD, payload `0.4 bpp`) |

### 1.2. Mục tiêu

- Khảo sát các kiến trúc CNN chuyên biệt cho bài toán phát hiện ẩn mã ảnh miền không gian (`Yedroudj-Net`, `Xu-Net`, `Ye-Net`, `SRNet`).
- Triển khai đầy đủ kiến trúc **Yedroudj-Net** bằng PyTorch với khối tiền xử lý gồm 30 bộ lọc thông cao SRM cố định.
- Xây dựng pipeline nạp dữ liệu theo cặp (`Paired Batch`) dựa trên `data/metadata/image_metadata.csv` và `data/metadata/splits.csv`, bảo đảm không xảy ra rò rỉ dữ liệu (`Data Leakage`).
- Huấn luyện và đánh giá mô hình baseline trên GPU thực tế cho cả trường hợp đơn thuật toán (`WOW`) và hỗn hợp (`WOW + S-UNIWARD`), đối chiếu với kết quả Image ML (TV2).
- Đóng gói module suy luận `ImageCNNDetector` tuân thủ đúng giao diện `StegoDetector` (`evaluation/interface.py`) để TV5 tích hợp vào hệ thống StegaDetect.

### 1.3. Phạm vi hiện tại

- Phiên bản Giai đoạn 2 đã hoàn thành huấn luyện baseline với **1.000 nhóm ảnh nguồn** trong tập Train (tương đương 2.000 ảnh/epoch cho cấu hình `WOW` và 4.000 ảnh/epoch cho cấu hình `ALL`), và **đánh giá trên toàn bộ tập Validation (3.000–4.500 ảnh) và tập Test độc lập (3.000–4.500 ảnh)** của bộ dữ liệu Zenodo 4884116.
- Chưa thực hiện huấn luyện trên toàn bộ 7.000 nhóm Train và chưa thử nghiệm trên nhiều mức payload khác nhau (`0.1–0.2 bpp`) hay ảnh JPEG/RGB.

---

## 2. Cơ sở lý thuyết, thuật toán và công thức sử dụng

### 2.1. Đặc thù của bài toán Steganalysis đối với CNN

Các mạng CNN nhận diện vật thể thông thường (như ResNet, VGG) thường thất bại trong bài toán Steganalysis vì:
1. Tín hiệu ẩn mã thích nghi (như WOW, S-UNIWARD ở `0.4 bpp`) chỉ làm thay đổi giá trị pixel $\Delta X_{i,j} \in \{-1, 0, +1\}$ trên một tỷ lệ nhỏ điểm ảnh tại vùng kết cấu phức tạp.
2. Trong khi đó, nội dung ảnh tự nhiên (độ sáng, biên vật thể lớn) có biên độ biến thiên hàng chục đến hàng trăm mức xám, lớn hơn rất nhiều so với nhiễu ẩn mã (tỷ số tín hiệu trên nhiễu SNR rất thấp).
3. Các lớp tích chập học từ đầu kết hợp Pooling sớm sẽ làm mượt ảnh, triệt tiêu dấu vết ẩn mã yếu trước khi mạng kịp học.

Do đó, CNN cho Steganalysis cần tách **phần dư nhiễu (noise residual)** ngay ở tầng đầu, hạn chế Pooling ở các tầng sớm và kiểm soát biên độ kích hoạt.

### 2.2. Khối tiền xử lý với 30 bộ lọc thông cao SRM cố định

Thay vì học bộ lọc đầu từ dữ liệu ngẫu nhiên, tầng đầu tiên sử dụng **30 bộ lọc thông cao Spatial Rich Model (SRM)** kích thước $5 \times 5$ cố định (`requires_grad = False`, `bias = False`) theo đề xuất của Fridrich & Kodovsky [2] và Yedroudj et al. [1]:

$$R^{(k)} = K^{(k)} * X, \quad k \in \{1, 2, \dots, 30\}$$

Trong đó $X \in \{0, 1, \dots, 255\}^{256 \times 256}$ là ảnh xám đầu vào và mỗi bộ lọc $K^{(k)} \in \mathbb{R}^{5 \times 5}$ đều có tính chất tổng hệ số bằng 0 ($\sum_{u,v} K^{(k)}_{u,v} = 0$) nhằm loại bỏ thành phần nội dung một chiều (DC) của ảnh:

- **8 bộ lọc bậc 1 (`1st`):** tính sai phân lân cận theo 8 hướng ($E, W, S, N, SE, NW, SW, NE$).
- **4 bộ lọc bậc 2 (`2nd`):** theo 4 trục ($H, V, D_1, D_2$), dạng $X_{-d} - 2X_0 + X_{+d}$.
- **8 bộ lọc bậc 3 (`3rd`):** theo 8 hướng, dạng $X_{-d} - 3X_0 + 3X_{+d} - X_{+2d}$.
- **1 bộ lọc `SQUARE 3×3` (`KB`) & 1 bộ lọc `SQUARE 5×5` (`KV`):** ước lượng nhiễu đa hướng xung quanh tâm.
- **4 bộ lọc `EDGE 3×3` & 4 bộ lọc `EDGE 5×5`:** bắt phần dư theo 4 hướng biên xoay $90^\circ$.

Theo bài báo Yedroudj-Net [1], 30 bộ lọc SRM giữ nguyên hệ số nguyên gốc (tâm tối đa là `-12` ở `KV` và `E5a`) mà không chia chuẩn hóa về `[-1, 1]` để giữ độ nhạy cao hơn cho các bộ lọc bậc cao.

### 2.3. Chuẩn hóa thang pixel $[0, 255]$ và lý do không chia $255.0$

Ảnh được đọc nguyên bản `uint8` rồi chuyển sang `float32` trong dải **$[0.0, 255.0]$**, **không** chia cho $255.0$. Lý do toán học:
- Nếu chia $255.0$, sai phân $\pm 1$ mức xám suy giảm thành $\pm \frac{1}{255} \approx \pm 0.00392$, đồng thời phương sai phần dư tại vùng trơn giảm $255^2 = 65.025$ lần (xấp xỉ $\epsilon = 10^{-5}$ của `BatchNorm2d`), khiến chuẩn hóa lô bóp nghẹt tín hiệu nhúng.
- Các ngưỡng cắt của hàm `TLU` ($T=3.0$ và $T=2.0$) sau `BatchNorm` sẽ hoạt động ổn định khi độ lớn phần dư nằm đúng thang tự nhiên $[0, 255]$.

### 2.4. Lớp ABS và hàm kích hoạt cắt ngưỡng TLU

- **Lớp ABS (`|·|`):** Đặt duy nhất tại **Block 1** ngay sau `Conv1` và trước `BatchNorm2d` (`Conv1(bias=False) -> |·| -> BN1`). Phép lấy trị tuyệt đối khai thác tính đối xứng dấu của nhiễu ẩn mã quanh giá trị `0`.
- **Hàm cắt ngưỡng TLU (Truncated Linear Unit):**

$$\text{TLU}(x; T) = \text{clip}(x, -T, T) = \max(-T, \min(T, x))$$

Trong triển khai, Block 1 sử dụng $T_1 = 3.0$ và Block 2 sử dụng $T_2 = 2.0$ để kìm hãm các giá trị ngoại lai quá lớn tại biên vật thể mạnh, tăng tỷ số tín hiệu nhiễu trên nhiễu nền.

### 2.5. Phân lớp, hàm mất mát và cơ chế Paired Batch

- Sau 5 khối tích chập, đặc trưng $128 \times H' \times W'$ đi qua **Global Average Pooling** (`AdaptiveAvgPool2d((1, 1))`) tạo vector $128$ chiều, rồi qua 3 lớp Fully Connected ($128 \to 256 \to 1024 \to 2$) cho ra logits $z = (z_0, z_1)$.
- Xác suất ảnh thuộc lớp Stego được tính qua hàm Softmax:

$$\hat{y} = P(\text{Stego} \mid X) = \frac{e^{z_1}}{e^{z_0} + e^{z_1}}$$

- Hàm mất mát huấn luyện là **Cross-Entropy Loss**:

$$\mathcal{L}(y, z) = -\Big[y \log(\hat{y}) + (1 - y) \log(1 - \hat{y})\Big], \quad y \in \{0, 1\}$$

- **Paired Batch:** Trong mỗi mini-batch lúc huấn luyện, mỗi ảnh Stego luôn đi cặp cùng đúng ảnh Cover gốc (cùng `cover_id`), tạo batch kích thước $2P$ gồm $P$ Cover và $P$ Stego (trong thực nghiệm $P = 8 \Rightarrow 16$ ảnh/batch). Cách ghép này cân bằng 50/50 ngay trong từng batch (kể cả khi gộp WOW + S-UNIWARD) và giúp `BatchNorm` giảm phương sai gây ra bởi nội dung ảnh khác nhau.
- **D4 Dihedral Augmentation:** Áp dụng 8 phép biến đổi bảo toàn cấu trúc lưới pixel (xoay $0^\circ, 90^\circ, 180^\circ, 270^\circ$ và lật ngang, **không nội suy**) giống hệt nhau cho cả hai ảnh trong cặp `(Cover, Stego)`.

### 2.6. Chỉ số đánh giá và lựa chọn ngưỡng

Theo quy ước chung của `evaluation/metrics.py`, ngưỡng phân loại $\tau$ được chọn trên tập **Validation** (tối đa hóa F1-score, tuyệt đối không dùng Test để chọn ngưỡng). Các chỉ số đánh giá gồm:

- **Accuracy:** $\frac{TP + TN}{TP + TN + FP + FN}$
- **Balanced Accuracy** (quan trọng khi tập Val/Test có tỷ lệ `Cover:Stego = 1:2`): $\frac{1}{2}\left(\frac{TP}{TP + FN} + \frac{TN}{TN + FP}\right)$
- **Precision:** $\frac{TP}{TP + FP}$, **Recall (TPR):** $\frac{TP}{TP + FN}$, **F1-score:** $\frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$
- **FPR (Báo động sai):** $\frac{FP}{FP + TN}$, **FNR (Bỏ sót Stego):** $\frac{FN}{FN + TP}$
- **ROC-AUC:** Diện tích dưới đường cong ROC biểu diễn quan hệ giữa $TPR$ và $FPR$ qua mọi ngưỡng phân loại.

### 2.7. Phân biệt công trình nền tảng và phần nhóm triển khai

| Thành phần | Nguồn / Trách nhiệm triển khai |
|---|---|
| Kiến trúc Yedroudj-Net, TLU, vị trí ABS/Pooling | M. Yedroudj, F. Comby, M. Chaumont (ICASSP 2018) [1] |
| 30 bộ lọc thông cao SRM 5×5 | J. Fridrich, J. Kodovsky (TIFS 2012) [2] |
| Dataset gốc & nhãn Cover/WOW/S-UNIWARD | Zenodo 4884116 [6] / BOSSBase [7], TV1 chuẩn bị metadata |
| Module `srm_filters.py`, `yedroudj_net.py`, `image_cnn_dataset.py` | TV3 triển khai bằng PyTorch |
| Pipeline train, Checkpoint, Early Stopping, Inference `ImageCNNDetector` | TV3 triển khai tuân thủ `evaluation/` của TV5 |
| Bộ kiểm thử tự động `test_image_cnn.py` | TV3 triển khai bằng Pytest |

---

## 3. Lý do lựa chọn thuật toán, phương pháp

### 3.1. So sánh lựa chọn kiến trúc CNN cho Image Steganalysis

| Kiến trúc | Đặc điểm kỹ thuật | Lý do chọn / đối chiếu |
|---|---|---|
| **Yedroudj-Net** *(Được chọn)* | 30 bộ lọc SRM cố định; ABS + TLU ở các tầng đầu; không Pooling ở Block 1; 5 khối tích chập + Global AvgPool + 3 FC. | Nhẹ (~1.39 GB VRAM), ít nhạy với siêu tham số, dễ hội tụ trên dữ liệu vừa/nhỏ (1.000–10.000 cặp) và tối ưu cho ảnh grayscale miền không gian `256×256` [1]. |
| **Xu-Net** [3] | Chỉ dùng 1 bộ lọc thông cao cố định ở đầu, dùng Tanh ở các tầng đầu. | Biểu diễn nhiễu ban đầu hạn chế hơn so với 30 bộ lọc SRM đa hướng; tỷ lệ lỗi cao hơn Yedroudj-Net trên BOSSBase [1]. |
| **Ye-Net** [4] | Dùng 30 bộ lọc SRM nhưng kiến trúc sâu hơn (nhiều lớp Conv và không dùng BatchNorm chuẩn ở bản gốc), sử dụng Selection-Channel. | Đòi hỏi nhiều dữ liệu và tinh chỉnh khởi tạo chặt hơn, khó hội tụ ổn định trong khung thời gian gấp ở GĐ2 [1]. |
| **SRNet** [5] | Không dùng bộ lọc thủ công, dùng các khối Residual không Pooling để tự học phần dư. | Mạnh cho cả miền không gian và JPEG nhưng tốn nhiều VRAM và thời gian huấn luyện hơn; để ở phương án mở rộng giai đoạn sau nếu dư tài nguyên. |

### 3.2. Lựa chọn chiến lược huấn luyện

- **Optimizer `AdamW(lr=1e-3, weight_decay=1e-4)` + `ReduceLROnPlateau`:** Trong bài báo gốc [1], tác giả dùng `SGD` tới ~900 epoch (mất nhiều giờ trên tập lớn). Thực nghiệm với `AdamW` giúp thoát khỏi vùng đoán ngẫu nhiên (`50%`) nhanh chóng chỉ trong vài epoch đầu, phù hợp hạn mức GPU và tiến độ GĐ2.
- **Hai cấu hình thực nghiệm song song:**
  1. `baseline_wow_1000` (chỉ `WOW 0.4 bpp`): giữ đúng tỷ lệ 1:1 Cover/Stego trên mọi tập để đối chiếu thuật toán đơn lẻ với nhánh Image ML.
  2. `baseline_all_1000` (gộp `WOW + S-UNIWARD`): mô hình tổng quát dùng cho module suy luận của hệ thống **StegaDetect** vì thực tế người dùng tải ảnh lên không biết trước thuật toán nhúng nào đã được dùng.

---

## 4. Sơ đồ thuật toán và sơ đồ quy trình thực hiện

### 4.1. Sơ đồ kiến trúc mạng Yedroudj-Net

```mermaid
flowchart LR
    X["Input Grayscale<br/>(N, 1, 256, 256)<br/>Range [0, 255]"] --> SRM["30 Fixed SRM Filters<br/>5x5, bias=False<br/>requires_grad=False"]
    SRM --> B1["Block 1<br/>Conv 5x5 (30->30) -> ABS -> BN -> TLU(3)<br/>NO Pooling"]
    B1 --> B2["Block 2<br/>Conv 5x5 (30->30) -> BN -> TLU(2)<br/>AvgPool 5x5 (s=2)"]
    B2 --> B3["Block 3<br/>Conv 3x3 (30->32) -> BN -> ReLU<br/>AvgPool 5x5 (s=2)"]
    B3 --> B4["Block 4<br/>Conv 3x3 (32->64) -> BN -> ReLU<br/>AvgPool 5x5 (s=2)"]
    B4 --> B5["Block 5 + GAP<br/>Conv 3x3 (64->128) -> BN -> ReLU<br/>AdaptiveAvgPool2d(1,1)"]
    B5 --> FC["Classifier (3 FC)<br/>128 -> 256 -> 1024 -> 2<br/>Softmax -> P(Stego)"]
```

### 4.2. Sơ đồ quy trình dữ liệu và huấn luyện

```mermaid
flowchart TD
    A["image_metadata.csv + splits.csv"] --> B["Filter image & Merge by sample_id"]
    B --> C{"check_no_leakage(group_id)"}
    C -->|False| D["Raise ValueError (Data Leakage)"]
    C -->|True| E["Filter Method: WOW / S-UNIWARD / ALL"]

    E --> F["Train Split<br/>PairedImageStegoDataset<br/>+ D4 Augment (50% C / 50% S)"]
    E --> G["Val Split<br/>SingleImageStegoDataset<br/>(No Cover Duplication)"]
    E --> H["Test Split<br/>SingleImageStegoDataset<br/>(Independent Evaluation)"]

    F --> I["YedroudjNet Training<br/>AdamW + GradClip + Early Stopping"]
    G --> I
    I --> J["Save best_model.pth & last_checkpoint.pth"]

    J --> K["Select Threshold on Val<br/>(choose_threshold_on_validation)"]
    G --> K
    K --> L["Final Evaluation on Test<br/>(evaluate_binary + Plots)"]
    H --> L
```

### 4.3. Sơ đồ quy trình suy luận (`ImageCNNDetector`)

```mermaid
flowchart TD
    A["Input Image Path"] --> B["validate_file()<br/>(Ton tai, <=50MB, duoi hop le)"]
    B --> C["Load Grayscale 8-bit<br/>float32 [0, 255], khong resize"]
    C --> D["YedroudjNet Forward (eval mode)"]
    D --> E["Softmax -> score = P(Stego)"]
    E --> F{"score >= threshold (tu yedroudj_config.json)"}
    F -->|True| G["Prediction(label=1, Stego)"]
    F -->|False| H["Prediction(label=0, Cover)"]
```

---

## 5. Công cụ, thư viện và các thông số sử dụng

### 5.1. Môi trường thực nghiệm thực tế

| Thành phần | Giá trị thực tế khi chạy Kaggle |
|---|---|
| Nền tảng | Kaggle Notebook (Linux Container) |
| GPU | NVIDIA Tesla T4 (VRAM `15.64 GB`) |
| PyTorch | `2.11.0+cu130` (CUDA enabled) |
| Thư viện chính | `torch`, `numpy`, `pandas`, `Pillow`, `scikit-learn`, `matplotlib`, `pytest` |
| Peak VRAM tiêu thụ khi train | `1389.98 MB` (~`1.39 GB`) |

*(Mã nguồn cũng tương thích với danh sách thư viện dùng chung trong `requirements.txt` của dự án).*

### 5.2. Thông số kiến trúc và huấn luyện

| Nhóm tham số | Tham số | Giá trị |
|---|---|---|
| Dữ liệu đầu vào | Định dạng & kích thước | `.pgm` grayscale 8-bit, `256 × 256` |
| | Thang giá trị pixel | `float32` trong `[0.0, 255.0]` (không `/255.0`) |
| | Augmentation (Train) | D4 dihedral (xoay 90° ngẫu nhiên + lật ngang, đồng bộ theo cặp) |
| Kiến trúc Yedroudj-Net | Số bộ lọc SRM | `30` kernel `5×5`, `normalize_srm=False`, `requires_grad=False` |
| | Ngưỡng TLU | `tlu1_threshold = 3.0`, `tlu2_threshold = 2.0` |
| | BatchNorm momentum | `0.1` |
| | Khởi tạo trọng số học được | Xavier Normal (`Conv2d`, `Linear`), `bias=False` trước `BN` |
| Huấn luyện | Batch size (Train) | `8` cặp/batch = `16` ảnh/batch (`8 Cover + 8 Stego`) |
| | Batch size (Val / Test) | `32` ảnh/batch |
| | Optimizer | `AdamW(lr=1e-3, weight_decay=1e-4)` |
| | Scheduler | `ReduceLROnPlateau(factor=0.5, patience=5, min_lr=1e-6)` |
| | Gradient clipping | `max_norm = 1.0` |
| | Số epoch & Early Stopping | `60` epoch, `patience = 15`, `min_delta = 1e-4` |
| | Random seed | `42` |

---

## 6. Các bước triển khai thực tế

1. **Khắc phục lỗi Giai đoạn 1 (từ 50% ngẫu nhiên):**
   - Bản chạy thử GĐ1 (`YedroudjNetProto` trên Colab) bị kẹt ở `Val Acc = 50.00%`, `Val Loss = 0.6931` do chưa nạp 30 trọng số SRM thật, chia pixel cho `255.0` và thử trên ảnh nhiễu nhân tạo.
   - Ở GĐ2, đã thay thế bằng `models/srm_filters.py` chứa chính xác 30 ma trận SRM có tổng bằng `0` và giữ nguyên thang pixel `[0, 255]`.
2. **Xử lý dữ liệu Zenodo 4884116 & đồng bộ nhánh `dev`:**
   - Tạo nhánh `feature/image-cnn` từ `origin/dev` để kế thừa `data/metadata/image_metadata.csv`, `data/metadata/splits.csv`, `evaluation/` và `inference/validate.py`.
   - Khi chuyển sang chạy trên Kaggle Notebook, phát hiện công cụ `bsdtar` gặp lỗi header/checksum khi giải nén file `.rar` của Zenodo (`5370.pgm`, `267.pgm`). Đã khắc phục bằng `unrar`/`unar`, kiểm tra `md5sum` chuẩn xác của 3 gói `cover.rar`, `Wow.rar`, `Suniward.rar` và kiểm tra đủ `30.000/30.000` ảnh tồn tại trước khi train.
3. **Xây dựng mã nguồn theo module & kiểm thử offline:**
   - Cấu trúc mã nguồn:
     - `models/srm_filters.py`: Khởi tạo và kiểm tra 30 bộ lọc SRM.
     - `models/yedroudj_net.py`: Kiến trúc `YedroudjNet`, lưu và tải checkpoint.
     - `models/image_cnn_dataset.py`: Đọc metadata/splits, kiểm tra chống rò rỉ dữ liệu, `PairedImageStegoDataset`, `SingleImageStegoDataset`.
     - `models/train_image_cnn.py`: Script huấn luyện CLI, Early Stopping, Checkpoint, đánh giá và vẽ biểu đồ.
     - `models/predict_image_cnn.py`: Class `ImageCNNDetector(StegoDetector)` tuân thủ chuẩn giao tiếp nhóm.
     - `tests/test_image_cnn.py`: Bộ kiểm thử đơn vị (chạy `pytest tests/test_image_cnn.py -q` đạt `5 passed in 4.13s`).
4. **Huấn luyện Baseline và đóng gói kết quả:**
   - Chạy huấn luyện 2 cấu hình `baseline_wow_1000` (21.44 phút) và `baseline_all_1000` (40.00 phút) trên Kaggle Tesla T4, lưu toàn bộ kết quả đánh giá vào `results/image_cnn/`.

---

## 7. Kết quả thực nghiệm, bảng số liệu, biểu đồ và nhận xét

### 7.1. Bảng số liệu tổng hợp

#### A. Mô hình đơn thuật toán `baseline_wow_1000` (Train 1.000 cặp WOW; đánh giá trên toàn bộ Val/Test)

| Tập | Số mẫu (Cover / Stego) | Threshold | Loss | Accuracy | Balanced Acc | Precision | Recall | F1-score | ROC-AUC | TN / FP / FN / TP |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Validation | 3.000 (1.500 / 1.500) | 0.3749 | 0.5290 | 68.43% | 68.43% | 62.54% | 91.93% | 0.7444 | **0.7947** | 674 / 826 / 121 / 1379 |
| **Test** | 3.000 (1.500 / 1.500) | 0.3749 | 0.5260 | **67.80%** | **67.80%** | 62.05% | **91.67%** | 0.7400 | **0.7961** | 659 / 841 / 125 / 1375 |

#### B. Mô hình tổng hợp `baseline_all_1000` (Train 1.000 nhóm WOW + S-UNIWARD; đánh giá trên toàn bộ Val/Test)

| Tập / Nhánh đánh giá | Số mẫu (Cover / Stego) | Threshold | Loss | Accuracy | Balanced Acc | Precision | Recall | F1-score | ROC-AUC | TN / FP / FN / TP |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Validation (Tổng hợp) | 4.500 (1.500 / 3.000) | 0.3292 | 0.4947 | 77.40% | 68.80% | 76.85% | 94.60% | 0.8481 | **0.8122** | 645 / 855 / 162 / 2838 |
| **Test (Tổng hợp)** | 4.500 (1.500 / 3.000) | 0.3292 | 0.4871 | **77.00%** | **67.82%** | 76.15% | **95.37%** | 0.8468 | **0.8114** | 604 / 896 / 139 / 2861 |
| ↳ *Test: Cover vs S-UNIWARD* | 3.000 (1.500 / 1.500) | 0.3292 | — | 67.97% | 67.97% | 61.56% | 95.67% | 0.7492 | **0.8132** | 604 / 896 / 65 / 1435 |
| ↳ *Test: Cover vs WOW* | 3.000 (1.500 / 1.500) | 0.3292 | — | 67.67% | 67.67% | 61.41% | 95.07% | 0.7462 | **0.8096** | 604 / 896 / 74 / 1426 |

#### C. Thời gian huấn luyện và tài nguyên đo được

| Cấu hình | Số cặp/epoch | Số epoch | Tổng thời gian | TB mỗi epoch | Peak VRAM |
|---|---:|---:|---:|---:|---:|
| `baseline_wow_1000` | 1.000 (2.000 ảnh) | 60 | 1.286,34 giây (~21,44 phút) | 21,44 giây | 1.389,98 MB |
| `baseline_all_1000` | 2.000 (4.000 ảnh) | 60 | 2.399,95 giây (~40,00 phút) | 40,00 giây | 1.389,98 MB |

### 7.2. Biểu đồ kết quả thực nghiệm

#### Mô hình `baseline_wow_1000`
![Loss và Accuracy - WOW](../results/image_cnn/baseline_wow_1000/loss_acc_curve.png)

| ROC Curve (Test Set - WOW) | Confusion Matrix (Test Set - WOW) |
|---|---|
| ![ROC WOW](../results/image_cnn/baseline_wow_1000/roc_curve.png) | ![CM WOW](../results/image_cnn/baseline_wow_1000/confusion_matrix.png) |

#### Mô hình `baseline_all_1000` (WOW + S-UNIWARD)
![Loss và Accuracy - ALL](../results/image_cnn/baseline_all_1000/loss_acc_curve.png)

| ROC Curve (Test Set - ALL) | Confusion Matrix (Test Set - ALL) |
|---|---|
| ![ROC ALL](../results/image_cnn/baseline_all_1000/roc_curve.png) | ![CM ALL](../results/image_cnn/baseline_all_1000/confusion_matrix.png) |

### 7.3. Đối chiếu sơ bộ với nhánh Image ML (TV2)

| Mô hình | Nhánh | Dữ liệu Train / Test | Accuracy (Test) | Balanced Acc (Test) | ROC-AUC (Test) |
|---|---|---|---:|---:|---:|
| SPAM-686 + XGBoost | TV2 (Pilot) | 423 ảnh / 81 ảnh | 66.67% | 53.70% | 0.6358 |
| Full SRM + XGBoost | TV2 (Pilot) | 423 ảnh / 81 ảnh | 74.07% | 61.11% | 0.7435 |
| **Yedroudj-Net (WOW)** | TV3 (Baseline) | 2.000 ảnh / 3.000 ảnh | 67.80% | 67.80% | **0.7961** |
| **Yedroudj-Net (ALL)** | TV3 (Baseline) | 4.000 ảnh / 4.500 ảnh | **77.00%** | **67.82%** | **0.8114** |

*(Lưu ý: Hai nhánh hiện mới chạy trên quy mô tập Train khác nhau: TV2 đang chạy trên bộ Pilot 600 ảnh gồm 81 ảnh Test, trong khi TV3 đánh giá trên toàn bộ 3.000–4.500 ảnh Test của dataset. Sẽ thực hiện benchmark ngang bằng trên cùng tập 1.000/7.000 nhóm ở giai đoạn tiếp theo).*

### 7.4. Nhận xét chi tiết

1. **Mô hình đã học được đặc trưng ẩn mã thật và tổng quát tốt:** Cả hai mô hình đều vượt xa mức ngẫu nhiên `0.50` của GĐ1, đạt `ROC-AUC = 0.7961` (`WOW`) và `0.8114` (`ALL`). Sự chênh lệch giữa Validation AUC và Test AUC cực nhỏ (`< 0.002`), chứng tỏ mô hình không bị Overfitting và không bị rò rỉ dữ liệu.
2. **Học gộp WOW + S-UNIWARD giúp tăng hiệu năng:** Khi học cả hai thuật toán (`baseline_all_1000`), không chỉ phát hiện được cả `S-UNIWARD` (`AUC = 0.8132`) mà chính `WOW` cũng tăng từ `0.7961` lên `0.8096` nhờ dữ liệu phong phú hơn gấp đôi.
3. **Đánh đổi giữa Recall cao và False Positive Rate (FPR):** Do hàm `choose_threshold_on_validation` chọn ngưỡng tối ưu theo F1-score (`0.3749` và `0.3292`), mô hình phát hiện rất tốt ảnh Stego (`Recall = 91.67%` và `95.37%`, ít bỏ sót), nhưng tỷ lệ nhận nhầm ảnh Cover thành Stego còn cao (`FPR = 56.07%` ở `WOW` và `59.73%` ở `ALL`). Tại ngưỡng mặc định `0.50` ở các epoch cuối trên Validation, `Balanced Accuracy` thực tế đã đạt mức `69.3% – 71.3%`.
4. **Dao động ở đường Val Loss:** Ở biểu đồ `loss_acc_curve.png`, `Val Loss` còn dao động lên xuống trong 45 epoch đầu rồi mới ổn định dần khi learning rate giảm xuống `1.25e-4` / `6.25e-5`. Nguyên nhân chính là batch size nhỏ (`16` ảnh) khiến thống kê `BatchNorm` dao động và số lượng dữ liệu train mới chiếm `1.000 / 7.000` nhóm.

---

## 8. Hạn chế và hướng cải thiện

### 8.1. Hạn chế hiện tại

1. **Chưa khai thác hết quy mô dữ liệu:** Mới huấn luyện trên `1.000 / 7.000` nhóm ảnh nguồn (~14.3% dữ liệu Train). Đường `Val AUC` vẫn có xu hướng tăng tại epoch 60, cho thấy mô hình chưa đạt tới giới hạn năng lực.
2. **Tỷ lệ báo động sai (`FPR`) cao ở ngưỡng F1:** Trên tập Val/Test có tỷ lệ `Cover:Stego = 1:2`, việc tối ưu ngưỡng theo `F1` của lớp Stego kéo ngưỡng xuống thấp (`0.3292`), gây ra `896/1500` (`59.73%`) ảnh Cover bị cảnh báo nhầm.
3. **Giới hạn phạm vi tổng quát:** Mô hình hiện tại mới chỉ được kiểm chứng trên ảnh `.pgm` grayscale `256 × 256` từ BOSSBase/Zenodo với 2 thuật toán `WOW` và `S-UNIWARD` tại đúng 1 mức payload `0.4 bpp`. Chưa kiểm chứng trên payload thấp (`0.1–0.2 bpp`), ảnh RGB, ảnh JPEG nén mất dữ liệu hoặc ảnh nguồn ngoài phân bố.
4. **Cơ chế chống Data Leakage:** Dựa trên `group_id` từ metadata của TV1, chưa kiểm tra trùng lặp nội dung ảnh ở mức hash pixel.

### 8.2. Hướng cải thiện cho Giai đoạn 3 (06–09/12/2026)

- **Mở rộng lên Full Dataset (7.000 nhóm Train):** Chạy bỏ giới hạn `--max-groups` và tăng lên `80–120` epoch (ước tính ~2–3 giờ trên GPU Kaggle P100/T4, hoàn toàn nằm trong hạn mức 30h/tuần).
- **Tăng tính ổn định huấn luyện:** Thử tăng `pairs-per-batch` từ `8` lên `16` (32 ảnh/batch) và thử tinh chỉnh bằng `SGD(lr=0.01, momentum=0.95)` hoặc tiếp tục fine-tune từ checkpoint tốt nhất để làm mượt đường `Val Loss`.
- **Tối ưu ngưỡng phân loại theo cân bằng lớp:** Thử nghiệm lựa chọn ngưỡng trên Validation theo **Balanced Accuracy** hoặc **Youden's J** ($TPR - FPR$) để giảm mạnh `FPR` cho hệ thống ứng dụng thực tế.
- **Mở rộng kiến trúc đối chiếu (nếu đủ thời gian):** Thử nghiệm thêm `SRNet` [5] hoặc so sánh đối chứng ngang hàng với `Full SRM + XGBoost` của TV2 trên cùng toàn bộ tập Test.

---

## 9. Hướng dẫn chạy code và tích hợp hệ thống

### 9.1. Kiểm thử nhanh offline (không cần tải dataset)

```bash
python -m models.srm_filters
pytest tests/test_image_cnn.py -q
```

### 9.2. Huấn luyện từ đầu hoặc chạy tiếp trên GPU

```bash
# Chạy kiểm tra nhanh 250 cặp WOW
python -m models.train_image_cnn --embed-method WOW --max-groups 250 --max-val-groups 100 --epochs 25

# Chạy Baseline 1.000 nhóm hỗn hợp WOW + S-UNIWARD
python -m models.train_image_cnn --embed-method ALL --max-groups 1000 --epochs 60

# Huấn luyện toàn bộ 7.000 nhóm Train (Giai đoạn 3)
python -m models.train_image_cnn --embed-method ALL --epochs 100 --pairs-per-batch 16

# Chạy tiếp nếu bị ngắt giữa chừng
python -m models.train_image_cnn --embed-method ALL --epochs 100 --resume runs/image_cnn/<run_name>/last_checkpoint.pth
```

*(Hoặc mở trực tiếp notebook `notebooks/phase2_image_cnn_kaggle.ipynb` trên Kaggle với GPU P100/T4 x2 và Internet ON).*

### 9.3. Tích hợp `ImageCNNDetector` vào hệ thống StegaDetect (cho TV5)

File trọng số `.pth` được chia sẻ riêng qua Google Drive (do `.gitignore` chặn `*.pt`/`*.pth`). Đặt cặp file **`best_model.pth`** và **`yedroudj_config.json`** (khuyên dùng bản `baseline_all_1000`) vào cùng một thư mục (mặc định `models/image_cnn/`) và gọi theo chuẩn `StegoDetector`:

```python
from models.predict_image_cnn import ImageCNNDetector

# Nạp mô hình một lần khi khởi động ứng dụng
detector = ImageCNNDetector(model_dir="models/image_cnn")

# Dự đoán 1 file ảnh (.pgm, .png, .bmp, .tif)
pred = detector.predict("duong/dan/toi/anh.pgm")
# pred.label      -> 0 (Cover) hoặc 1 (Stego)
# pred.score      -> Xác suất Stego trong [0.0, 1.0]
# pred.model_name -> "Yedroudj-Net (ALL)"
# pred.elapsed_sec
```

Hoặc kiểm tra trực tiếp bằng dòng lệnh:

```bash
python -m models.predict_image_cnn path/to/image.pgm --model-dir models/image_cnn
```

**Lưu ý bắt buộc khi tích hợp:**
- Không resize ảnh và không chia pixel cho `255.0` trước khi đưa vào detector (module tự đọc và kiểm tra kích thước `256×256`, hoặc truyền `enforce_expected_size=False` nếu muốn thử nghiệm ảnh grayscale kích thước khác mà không resize).
- Giữ đúng file `yedroudj_config.json` đi kèm với `best_model.pth` tương ứng để áp dụng đúng ngưỡng `classification_threshold` đã tối ưu trên Validation.

---

## 10. Nguồn tài liệu tham khảo

### 10.1. Công trình khoa học nền tảng

[1] M. Yedroudj, F. Comby, and M. Chaumont, *"Yedroudj-Net: An Efficient CNN for Spatial Steganalysis,"* IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP), pp. 2092–2096, 2018.  
PDF: https://www.lirmm.fr/~chaumont/publications/ICASSP-2018_YEDROUDJ_COMBY_CHAUMONT_Yedrouj-Net.pdf

[2] J. Fridrich and J. Kodovsky, *"Rich Models for Steganalysis of Digital Images,"* IEEE Transactions on Information Forensics and Security, vol. 7, no. 3, pp. 868–882, 2012.  
DOI: https://doi.org/10.1109/TIFS.2012.2190402 | PDF: https://dde.binghamton.edu/kodovsky/pdf/TIFS2012-SRM.pdf

[3] G. Xu, H.-Z. Wu, and Y.-Q. Shi, *"Structural Design of Convolutional Neural Networks for Steganalysis,"* IEEE Signal Processing Letters, vol. 23, no. 5, pp. 708–712, 2016 (Xu-Net).

[4] J. Ye, J. Ni, and Y. Yi, *"Deep Learning Hierarchical Representations for Image Steganalysis,"* IEEE Transactions on Information Forensics and Security, vol. 12, no. 11, pp. 2545–2557, 2017 (Ye-Net).

[5] M. Boroumand, M. Chen, and J. Fridrich, *"Deep Residual Network for Steganalysis of Digital Images,"* IEEE Transactions on Information Forensics and Security, vol. 14, no. 5, pp. 1181–1193, 2019 (SRNet).  
arXiv: https://arxiv.org/abs/1901.06838

### 10.2. Nguồn dữ liệu và mã nguồn tham khảo

[6] R. Tabares-Soto et al., *"Sensitivity of deep learning applied to spatial image steganalysis dataset,"* Zenodo Record 4884116, 2021.  
DOI: https://doi.org/10.5281/zenodo.4884116 | PeerJ Computer Science: https://doi.org/10.7717/peerj-cs.616

[7] P. Bas, T. Filler, and T. Pevný, *"Break Our Steganographic System (BOSSBase 1.01),"* Information Hiding, pp. 59–70, 2011.  
URL: https://dde.binghamton.edu/download/

[8] Official Yedroudj-Net Repository (LIRMM): https://github.com/yedmed/steganalysis_with_CNN_Yedroudj-Net

[9] Deep-Steganalysis (PyTorch reference implementations): https://github.com/albblgb/Deep-Steganalysis

[10] PyTorch Documentation: https://pytorch.org/docs/stable/

### 10.3. Artifact thực nghiệm nội bộ trong repository

- `results/image_cnn/baseline_wow_1000/{metrics_summary.csv, metrics_summary.json, training_history.csv, test_predictions.csv, yedroudj_config.json, loss_acc_curve.png, roc_curve.png, confusion_matrix.png}`
- `results/image_cnn/baseline_all_1000/{metrics_summary.csv, metrics_summary.json, training_history.csv, test_predictions.csv, yedroudj_config.json, loss_acc_curve.png, roc_curve.png, confusion_matrix.png}`
