# StegaDetect – Audio Machine Learning Module

> **Project:** StegaDetect – Image & Audio Steganalysis System
>
> **Module:** Audio Machine Learning
>
> **Responsibility:** TV4
>
> **Updated:** 03/12/2026
>
> **Status:** Full-dataset training, benchmark, inference and local unit testing completed. Integration pending; detection performance remains limited.

## 1. Tổng quan và mục tiêu nghiên cứu

### 1.1. Giới thiệu

Audio Steganalysis là bài toán phát hiện sự tồn tại của thông tin được nhúng trong tín hiệu âm thanh. Khác với giải mã thông điệp, mục tiêu ở đây chỉ là phân biệt file không chứa dữ liệu nhúng (Cover) và file đã được nhúng (Stego). Module sử dụng học máy có giám sát trên các đặc trưng thống kê, thay vì phân loại trực tiếp waveform bằng mạng neural.

| Label | Class | Ý nghĩa |
|---|---|---|
| 0 | Cover | Audio không chứa dữ liệu nhúng |
| 1 | Stego | Audio đã nhúng bằng LSB Replacement |

### 1.2. Mục tiêu và phạm vi

- Xây dựng pipeline kiểm tra dữ liệu, trích xuất đặc trưng, huấn luyện, đánh giá và suy luận.
- Khai thác entropy, bit-plane, histogram và sai phân tín hiệu để khảo sát dấu vết LSB.
- So sánh Baseline (32 đặc trưng) và Extended (64 đặc trưng, bổ sung spectral và MFCC) trên cùng dữ liệu và cấu hình XGBoost.
- Đánh giá riêng các payload 0.1, 0.2, 0.4 bit/mẫu; phân tích chi phí tính toán và giới hạn phát hiện.
- Cung cấp detector tương thích interface chung cho TV5.

Phạm vi hiện tại là WAV PCM16 mono 16 kHz, dài 3 giây, nguồn LibriSpeech dev-clean. Không khẳng định khả năng phát hiện mọi phương pháp ẩn mã hoặc khôi phục thông điệp. Random Forest và Audio CNN chưa được thực nghiệm ở giai đoạn này.

## 2. Cơ sở khoa học và công trình liên quan

### 2.1. Lý thuyết thông tin và thống kê

Shannon [1] định nghĩa entropy để đo độ bất định của biến ngẫu nhiên. Trong module này, entropy được áp dụng lên phân bố bit-plane, biên độ và sai phân. Đây là liên hệ trực tiếp với nội dung entropy và ẩn mã LSB trong bài giảng môn Lý thuyết thông tin mã hóa [2]. Entropy không phải bằng chứng độc lập về sự tồn tại của thông điệp: tín hiệu tự nhiên cũng có thể có entropy cao.

### 2.2. Phát hiện LSB bằng thống kê

Westfeld và Pfitzmann [3] trình bày hướng tấn công thống kê dựa trên các cặp giá trị trong ảnh. Việc thay LSB có thể chuyển số chẵn thành số lẻ liền kề và ngược lại. Module vận dụng trực giác này cho histogram mẫu PCM, kết hợp thống kê bit và sai phân. Đây là bộ đặc trưng tự triển khai, không phải bản tái hiện đầy đủ thuật toán chi-square của công trình [3], vốn nghiên cứu ảnh.

### 2.3. Đặc trưng miền tần số và MFCC

MFCC mô tả phổ tín hiệu trên thang Mel, thường dùng trong xử lý tiếng nói [4]. Module bổ sung MFCC và thống kê phổ để khảo sát liệu thông tin miền tần số có hỗ trợ phân loại hay không. Không giả định trước rằng đặc trưng nhận dạng tiếng nói sẽ nhạy với LSB.

### 2.4. XGBoost và lý do lựa chọn

XGBoost [5] là phương pháp gradient boosting trên cây quyết định, phù hợp với dữ liệu dạng bảng và quan hệ phi tuyến giữa các đặc trưng. Lựa chọn vì có thể huấn luyện trên CPU, hỗ trợ trọng số lớp, xuất model JSON và kiểm tra feature importance. Hai cấu hình dùng cùng thuật toán để tập trung khảo sát đóng góp của nhóm đặc trưng bổ sung. Không có kết quả so sánh thực nghiệm với Random Forest hay CNN để khẳng định XGBoost tốt hơn các phương pháp đó.

## 3. Kiến trúc hệ thống Audio ML

```mermaid
flowchart TD
    A[Dataset TV1: WAV + metadata + splits] --> B[Kiểm tra định dạng và leakage]
    B --> C[Trích xuất 64 đặc trưng]
    C --> D[Baseline 32]
    C --> E[Extended 64]
    D --> F[XGBoost baseline]
    E --> G[XGBoost extended]
    F --> H[Validation: AUC và threshold F1]
    G --> H
    H --> I[Chọn model theo validation AUC]
    H --> J[Test benchmark cả hai model]
    I --> K[Model JSON + config JSON]
    K --> L[AudioDetector]
    L --> M[Interface chung TV5]
    J --> N[CSV và biểu đồ]
```

| Thành phần | File |
|---|---|
| Đọc WAV và đặc trưng | `features/audio_features.py` |
| Kiểm tra và trích xuất dataset | `features/extract_audio_dataset.py` |
| Huấn luyện, chọn model, benchmark | `models/train_audio_xgboost.py` |
| Interface chung | `evaluation/interface.py` |
| Metrics chung | `evaluation/metrics.py` |
| Inference | `inference/audio_detector.py` |
| Kiểm thử | `tests/test_audio.py` |

## 4. Môi trường phát triển

Thực nghiệm chạy trên macOS Apple Silicon (arm64), CPU, Python 3.11.18, XGBoost 3.2.0, seed mô hình 42, `n_jobs=4`. Dùng môi trường ảo `.venv` và libomp trên macOS.

| Thư viện | Phiên bản trong log cài đặt | Vai trò |
|---|---|---|
| NumPy | 2.4.6 | Mảng, bitwise, FFT, thống kê |
| pandas | 3.1.2 | Metadata, CSV, feature matrix |
| SciPy | 1.17.1 | Skewness, kurtosis |
| scikit-learn | 1.9.1 | Metrics |
| XGBoost | 3.2.0 | Phân loại |
| librosa | 0.11.0 | MFCC |
| SoundFile | 0.14.0 | Đọc PCM16 |
| Matplotlib | 3.11.2 | Biểu đồ |
| pytest | 9.2.0 | Unit tests |

Chưa ghi nhận chính xác model CPU, dung lượng RAM, peak RAM hoặc mức sử dụng CPU trong lần chạy. Không suy diễn các thông số tài nguyên này từ thời gian chạy.

## 5. Dataset và chuẩn hóa dữ liệu

### 5.1. Nguồn dữ liệu

TV1 xây dựng dữ liệu từ LibriSpeech dev-clean [6], giấy phép CC BY 4.0 theo `docs/DATA_GUIDE.md` trên nhánh `feature/data` [7]. TV4 sử dụng dữ liệu đã chuẩn bị, không tự tạo lại bộ chính thức.

| Lớp | Payload (bit/mẫu) | Train | Validation | Test | Tổng |
|---|---:|---:|---:|---:|---:|
| Cover | 0 | 3556 | 746 | 765 | 5067 |
| Stego | 0.1 | 3556 | 746 | 765 | 5067 |
| Stego | 0.2 | 3556 | 746 | 765 | 5067 |
| Stego | 0.4 | 3556 | 746 | 765 | 5067 |
| Tổng | | 14224 | 2984 | 3060 | 20268 |
| Số người nói | | 28 | 6 | 6 | 40 |

Tỷ lệ 70/15/15 áp dụng theo nhóm người nói, không yêu cầu tỷ lệ số file chính xác bằng tỷ lệ nhóm. Cover chiếm 25%, Stego chiếm 75%. Validation có 1 người nói nữ và 5 người nói nam theo hướng dẫn TV1.

### 5.2. Metadata và kiểm soát leakage

Metadata có 16 cột: `sample_id, group_id, cover_id, modality, label, class_name, embed_method, payload, payload_unit, source, file_path, format, height, width, sample_rate, duration_s`. File splits có `sample_id, group_id, modality, split`.

`group_id` định danh người nói; `cover_id` định danh đoạn gốc và ba bản Stego tương ứng. Pipeline lọc modality audio, ghép metadata và splits theo sample_id/group_id với kiểm tra one-to-one, kiểm tra thiếu file, nhãn, payload và sự nhất quán của split. Không chia lại dataset. Cả người nói và cover_id không được xuất hiện ở nhiều split.

### 5.3. Kiểm tra đầu vào

- WAV PCM16, mono, sample rate 16000 Hz, đúng 48000 mẫu.
- Đọc `int16`, chuyển `int32` để tính sai phân và tránh overflow.
- Không resample, normalize âm lượng hoặc ghi lại audio trước khi tính bit-plane.
- Chỉ chuyển sang float theo tỷ lệ 32768 cho các phép tính đặc trưng tín hiệu.

Archive ban đầu thiếu dữ liệu; bản thay thế đã được kiểm tra đủ 20268 WAV, 5067 mỗi thư mục, mỗi WAV có kích thước 96044 byte và `unzip -t` không báo lỗi. Sau đó pipeline đọc thành công toàn bộ file. Kiểm tra kích thước là kiểm tra bổ trợ, không thay thế kiểm tra định dạng PCM.

## 6. Cơ sở lý thuyết PCM và LSB Replacement

### 6.1. PCM 16-bit

Một đoạn âm thanh gồm $N=f_sT=16000\times3=48000$ mẫu nguyên có dấu, trong khoảng $[-32768,32767]$. Bit-plane thứ $k$ được lấy bằng phép dịch bit và AND:

$$b_{i,k}=(x_i\gg k)\mathbin{\&}1.$$

LSB là $k=0$. Phép toán bit được thực hiện trên mẫu nguyên, không trên waveform float.

### 6.2. Cơ chế nhúng của dataset

Theo TV1, với payload $p$, chọn đúng $pN$ vị trí và thay LSB bằng bit ngẫu nhiên đều $m_i$:

$$x'_i=x_i-(x_i\bmod 2)+m_i.$$

Với các vị trí không được chọn, $x'_i=x_i$. Tại vị trí được chọn, sai lệch là -1, 0 hoặc +1. Nếu bit nhúng độc lập và đều, xác suất thực sự đổi mẫu là 1/2, nên tỷ lệ đổi kỳ vọng là $p/2$.

| Payload | Vị trí được chọn | Số mẫu đổi kỳ vọng |
|---|---:|---:|
| 0.1 | 4800 | 2400 |
| 0.2 | 9600 | 4800 |
| 0.4 | 19200 | 9600 |

Đây là giá trị lý thuyết theo quy trình TV1, không phải số mẫu đổi đã đo lại bởi TV4. Thay đổi nhỏ khiến việc phân biệt bằng thống kê toàn cục trở nên khó khăn.

## 7. Thuật toán trích xuất đặc trưng

### 7.1. Shannon entropy

Với histogram có số đếm $c_j$, $q_j=c_j/\sum_l c_l$, entropy được tính:

$$H(q)=-\sum_{j:q_j>0}q_j\log_2 q_j.$$

Đơn vị bit. Với bit-plane nhị phân, entropy tối đa 1 bit khi tỷ lệ 0 và 1 bằng nhau. Module bỏ qua bin rỗng và trả 0 nếu tổng số đếm bằng 0.

### 7.2. Bit-plane và LSB (10 đặc trưng)

Tính tỷ lệ bit 1 và entropy cho bốn bit-plane thấp nhất ($k=0,1,2,3$):

$$r_k=\frac1N\sum_i b_{i,k},\qquad H_k=-r_k\log_2r_k-(1-r_k)\log_2(1-r_k).$$

Hai đặc trưng bổ sung với $b_i=b_{i,0}$:

$$T=\frac1{N-1}\sum_{i=0}^{N-2}\mathbf1[b_i\ne b_{i+1}],$$

$$A=\frac2N\sum_{j=0}^{N/2-1}\mathbf1[b_{2j}=b_{2j+1}].$$

$T$ là tỷ lệ chuyển bit liên tiếp; $A$ là tỷ lệ đồng nhất của cặp không chồng lấn. Không phải ma trận co-occurrence đầy đủ.

### 7.3. Histogram và entropy (6 đặc trưng)

Histogram $h(v)$ gồm 65536 bin cho miền PCM16. Đặt $e_j=h(-32768+2j)$ và $o_j=h(-32767+2j)$.

$$C=\frac1N\sum_j\frac{(e_j-o_j)^2}{e_j+o_j+\epsilon},\qquad D=\frac1N\sum_j|e_j-o_j|.$$

Trong code, $\epsilon=10^{-12}$. $C$ là đặc trưng chi-square-like chuẩn hóa theo N, không phải p-value hay kiểm định giả thuyết hoàn chỉnh. $D$ đo độ lệch tuyệt đối giữa các cặp histogram. Bốn đặc trưng còn lại: entropy histogram toàn phần, tỷ lệ bin khác 0, entropy histogram chẵn và entropy histogram lẻ (mỗi histogram được chuẩn hóa riêng).

### 7.4. Sai phân bậc một và hai (12 đặc trưng)

$$d_i^{(1)}=x_{i+1}-x_i,\qquad d_i^{(2)}=x_{i+2}-2x_{i+1}+x_i.$$

Sai phân loại bỏ một phần thành phần tín hiệu chậm biến thiên và khảo sát thay đổi cục bộ giữa mẫu liên tiếp. Với mỗi dãy sai phân $d$ dài $M$, tính sáu thống kê:

$$\mu=\frac1M\sum_i d_i,\quad \sigma=\sqrt{\frac1M\sum_i(d_i-\mu)^2},$$

$$\operatorname{MA}(d)=\frac1M\sum_i|d_i|,\quad Z(d)=\frac1M\sum_i\mathbf1[d_i=0],$$

$$\operatorname{skew}(d)=\frac{\frac1M\sum_i(d_i-\mu)^3}{\sigma^3},\quad \operatorname{kurt}(d)=\frac{\frac1M\sum_i(d_i-\mu)^4}{\sigma^4}-3.$$

Sáu giá trị lưu là mean absolute, standard deviation, zero ratio, entropy của phân bố giá trị sai phân, skewness và excess kurtosis. Mean ở công thức trên chỉ phục vụ tính moment, không phải một feature riêng. SciPy sử dụng mặc định bias=True, kurtosis Fisher; khi phương sai gần 0, skewness và kurtosis được đặt 0. Sai phân là dạng phần dư đơn giản, chưa triển khai residual filter bank.

### 7.5. Thống kê tín hiệu (4 đặc trưng)

Đặt $y_i=x_i/32768$. Tính mean, standard deviation, RMS và zero-crossing rate:

$$\operatorname{RMS}=\sqrt{\frac1N\sum_i y_i^2},\quad \operatorname{ZCR}=\frac1{N-1}\sum_{i=0}^{N-2}\mathbf1[\operatorname{signbit}(y_i)\ne\operatorname{signbit}(y_{i+1})].$$

ZCR sử dụng signbit như code, không dùng tích hai mẫu để xác định đổi dấu.

### 7.6. Spectral features (6 đặc trưng bổ sung)

Dùng FFT một phía trên toàn đoạn, không áp dụng STFT cho nhóm sáu đặc trưng này:

$$X_k=\sum_{n=0}^{N-1}y_n e^{-2\pi i kn/N},\quad P_k=|X_k|^2,\quad f_k=kf_s/N.$$

Đặt $q_k=P_k/(\sum_jP_j+\epsilon)$. Spectral entropy sử dụng hàm entropy trên $P_k$; centroid và bandwidth:

$$C_f=\sum_k f_kq_k,\qquad B_f=\sqrt{\sum_k(f_k-C_f)^2q_k}.$$

Spectral flatness, với $K$ bin:

$$F=\frac{\exp(K^{-1}\sum_k\ln(P_k+\epsilon))}{K^{-1}\sum_kP_k+\epsilon}.$$

Hai tỷ lệ năng lượng còn lại là $\sum_{f_k<2000}q_k$ và $\sum_{f_k\ge4000}q_k$. Các đặc trưng này mô tả phổ tổng thể, không phải đặc trưng chuyên biệt đã được xác nhận cho LSB.

### 7.7. MFCC (26 đặc trưng bổ sung)

MFCC biểu diễn phổ log-Mel bằng phép biến đổi cosine rời rạc. Với năng lượng filter bank Mel $E_{m,t}$ ở frame $t$, biểu thức khái quát (bỏ qua hệ số chuẩn hóa DCT) là:

$$c_{r,t}\propto\sum_{m=0}^{L-1}\log(E_{m,t})\cos\left[\frac{\pi r(m+1/2)}L\right].$$

Implementation gọi `librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)` [8], dùng mặc định thư viện cho STFT, Mel filter bank, log-power và DCT. Công thức trên minh họa nguyên lý, không thay thế chi tiết mặc định của librosa. Với mỗi coefficient, tính mean và standard deviation qua các frame. Tổng cộng 13 × 2 = 26 feature. Không sử dụng delta MFCC.

### 7.8. Tổng hợp feature vector

| Nhóm | Baseline | Extended |
|---|---:|---:|
| Bit-plane/LSB | 10 | 10 |
| Histogram/entropy | 6 | 6 |
| Differences | 12 | 12 |
| Signal statistics | 4 | 4 |
| Spectral | 0 | 6 |
| MFCC | 0 | 26 |
| Tổng | 32 | 64 |

```mermaid
flowchart TD
    A[WAV PCM16] --> B{Đúng định dạng và độ dài?}
    B -->|Không| C[Báo lỗi]
    B -->|Có| D[Mẫu nguyên int32]
    D --> E[Bit-plane và LSB]
    D --> F[Histogram và entropy]
    D --> G[Sai phân bậc 1 và 2]
    D --> H[Float nội bộ và signal statistics]
    E --> I[32 baseline features]
    F --> I
    G --> I
    H --> I
    H --> J[FFT và MFCC nếu extended]
    I --> K[Feature vector theo cấu hình]
    J --> K
    K --> L[Kiểm tra số chiều và giá trị hữu hạn]
```

Các giá trị NaN/Inf được thay bằng 0 ở hàm trích xuất; pipeline kiểm tra lại tính hữu hạn và thứ tự cột. Đây là biện pháp ổn định số học, không chứng minh mọi feature đều có ý nghĩa phân loại. Không triển khai KL divergence hoặc feature selection riêng trong Stage 2.

## 8. Thuật toán phân loại XGBoost

### 8.1. Nguyên lý

Với vector đặc trưng $z$, ensemble cây cho raw score $s(z)=b+\sum_{t=1}^K\eta f_t(z)$ (biểu diễn khái quát), và sigmoid chuyển thành score phân loại:

$$\hat p(z)=\frac1{1+e^{-s(z)}}.$$

XGBoost tối ưu loss và regularization [5]:

$$\mathcal L=\sum_i w_i[-y_i\ln\hat p_i-(1-y_i)\ln(1-\hat p_i)]+\sum_t\Omega(f_t),$$

$$\Omega(f)=\gamma T+\frac12\lambda\sum_{j=1}^T a_j^2.$$

$T$ là số lá, $a_j$ là trọng số lá. Đây là dạng mục tiêu cây với L2 regularization; code sử dụng objective `binary:logistic` và mặc định thư viện cho các tham số regularization không khai báo.

Ở mỗi vòng boosting, XGBoost dùng gradient và Hessian của loss để xây dựng cây mới. Dạng xấp xỉ bậc hai:

$$\widetilde{\mathcal L}^{(t)}=\sum_i[g_i f_t(z_i)+\tfrac12h_i f_t(z_i)^2]+\Omega(f_t).$$

Với logistic loss có trọng số, $g_i=w_i(\hat p_i-y_i)$ và $h_i=w_i\hat p_i(1-\hat p_i)$. Cây được thêm tuần tự nhằm giảm mục tiêu. Implementation dùng thư viện XGBoost, không tự cài thuật toán xây cây.

### 8.2. Class weight và hyperparameters

$$\text{scale\_pos\_weight}=N_{cover}/N_{stego}=3556/10668=1/3.$$

Trọng số này giảm ảnh hưởng của lớp Stego đông hơn trong loss, nhưng không đảm bảo cân bằng tỷ lệ lỗi tại ngưỡng phân loại.

| Tham số | Giá trị |
|---|---|
| n_estimators | 200 |
| max_depth | 4 |
| learning_rate | 0.05 |
| subsample | 0.8 |
| colsample_bytree | 0.8 |
| objective | binary:logistic |
| eval_metric | logloss |
| tree_method | hist |
| scale_pos_weight | 0.3333333333333333 |
| random_state | 42 |
| n_jobs | 4 |

Đây là cấu hình cố định để so sánh hai feature set, không phải kết quả grid search. Không dùng early stopping trong lần chạy này.

### 8.3. Chọn model và threshold

Fit trên Train, lấy score trên Validation. Dùng precision-recall curve để chọn threshold tối đa F1 cho mỗi model. Sau đó chọn model có Validation ROC-AUC lớn hơn. Test chỉ dùng báo cáo benchmark của các cấu hình đã fit, không dùng chọn threshold hoặc model.

$$\tau^*=\arg\max_{\tau\in\mathcal T_{val}}F_1(\tau),\qquad \hat y=\mathbf1[\hat p\ge\tau^*].$$

Score chưa được hiệu chỉnh xác suất; không diễn giải trực tiếp thành độ tin cậy.

## 9. Quy trình trích xuất và huấn luyện

```mermaid
flowchart TD
    A[Đọc metadata và splits] --> B[Kiểm tra ID, nhãn, file và leakage]
    B --> C[Trích xuất features cho từng WAV]
    C --> D[CSV và summary JSON]
    D --> E[Train / Validation / Test theo split TV1]
    E --> F[Fit hai XGBoost trên Train]
    F --> G[Validation scores]
    G --> H[Chọn threshold theo F1]
    G --> I[Chọn model theo AUC]
    H --> J[Đánh giá Test với threshold đã khóa]
    I --> K[Lưu selected model và config]
    J --> L[Metrics, predictions, ROC và importance]
```

Thực hiện Pilot trên 480 file trước để kiểm tra pipeline. Sau khi TV1 cung cấp archive đầy đủ, trích xuất 64 feature trên 20268 file, dùng 32 cột tương ứng cho Baseline. Các cột metadata như sample_id, group_id, cover_id, payload, label, split và file_path không được đưa vào feature matrix. Không sử dụng phép chuẩn hóa học từ toàn bộ dataset.

Mỗi model được lưu cùng cấu hình, thứ tự feature và threshold. Test benchmark tổng thể và theo payload dùng chung model và threshold của cấu hình tương ứng, không fit riêng model theo từng payload.

## 10. Phương pháp đánh giá

Quy ước positive = Stego. TP là Stego dự đoán đúng, TN là Cover dự đoán đúng, FP là Cover bị báo Stego, FN là Stego bị bỏ sót.

$$Accuracy=\frac{TP+TN}{TP+TN+FP+FN},\quad Precision=\frac{TP}{TP+FP},\quad Recall=\frac{TP}{TP+FN}.$$

$$F_1=\frac{2Precision\cdot Recall}{Precision+Recall},\quad FPR=\frac{FP}{FP+TN},\quad FNR=\frac{FN}{FN+TP}.$$

$$Specificity=1-FPR,\quad BA=\frac{Recall+Specificity}{2},\quad P_E=\frac{FPR+FNR}{2}.$$

ROC biểu diễn TPR theo FPR khi thay đổi threshold. AUC là diện tích dưới ROC; 0.5 tương ứng khả năng xếp hạng ngẫu nhiên, 1 là phân biệt hoàn hảo. AUC có thể diễn giải là xác suất score Stego lớn hơn score Cover cộng nửa xác suất hòa. Metrics chung sử dụng scikit-learn [9]; BA và detection error trong tài liệu được tính bổ sung từ confusion matrix.

Benchmark từng payload dùng 765 Cover và 765 Stego tương ứng. Cùng 765 Cover được tái sử dụng trong ba phép so sánh, vì vậy không cộng ba confusion matrix để suy ra overall. Overall gồm 765 Cover và 2295 Stego.

## 11. Kết quả thực nghiệm Pilot

### 11.1. Stage 1 – Synthetic PoC

Stage 1 sử dụng dữ liệu tổng hợp để kiểm tra tính khả thi. Artifact `TV4_Audio_PoC.zip`, `results/metrics.csv` ghi nhận 84 mẫu Train và 18 mẫu Test cho từng payload. AUC lần lượt 0.4074, 0.6173, 0.4691. Đây là thí nghiệm nhỏ, không chứng minh khả năng tổng quát hóa. Stage 2 triển khai lại bộ 32 đặc trưng theo hướng PoC, không khẳng định hai implementation giống hoàn toàn. Không so sánh trực tiếp AUC hai giai đoạn như mức cải thiện vì khác dữ liệu và protocol.

### 11.2. Stage 2 – Pilot trên LibriSpeech

480 WAV, 6 người nói (4 Train, 1 Validation, 1 Test), 120 file mỗi lớp/payload; Train 320, Validation 80, Test 80. Trích xuất 64 feature trong 8.108 giây.

| Model | Val AUC | Val F1 | Test AUC | Test Accuracy | Test F1 | Fit (s) |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 0.5392 | 0.8633 | 0.5183 | 0.7125 | 0.8296 | 0.209 |
| Extended | 0.5483 | 0.8613 | 0.4717 | 0.7125 | 0.8296 | 0.171 |

| Payload | Baseline AUC | Extended AUC |
|---|---:|---:|
| 0.1 | 0.5100 | 0.4650 |
| 0.2 | 0.4900 | 0.4300 |
| 0.4 | 0.5550 | 0.5200 |

Extended được chọn ở Pilot theo Validation AUC, không theo Test. Cả hai model có TN=1, FP=19, FN=4, TP=56 trên Pilot Test. Một người nói ở mỗi tập Validation/Test không đủ đại diện cho biến thiên tiếng nói. Pilot là tập con của dữ liệu chính thức, nên Full Test không hoàn toàn độc lập với dữ liệu đã xem trong Pilot. Kết quả Pilot mang tính thăm dò; không dùng để khẳng định Extended tốt hơn.

## 12. Kết quả Full Dataset và Benchmark

### 12.1. Validation và lựa chọn model

| Model | Features | Val AUC | Val F1 | Threshold |
|---|---:|---:|---:|---:|
| Baseline | 32 | 0.5211 | 0.8571 | 0.32919636368751526 |
| Extended | 64 | 0.5102 | 0.8572 | 0.4012572169303894 |

Baseline được chọn theo Validation AUC. Tại threshold đã chọn, Baseline dự đoán toàn bộ 2984 mẫu Validation là Stego (TN=0, FP=746, FN=0, TP=2238). Đây là hạn chế của tiêu chí tối ưu F1 trong phân bố lớp hiện tại.

### 12.2. Overall Test

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Baseline | 0.7441 | 0.7571 | 0.9699 | 0.8504 | 0.5136 |
| Extended | 0.7212 | 0.7525 | 0.9364 | 0.8344 | 0.5114 |

| Model | TN | FP | FN | TP | FPR | Balanced Accuracy |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 51 | 714 | 69 | 2226 | 93.33% | 51.83% |
| Extended | 58 | 707 | 146 | 2149 | 92.42% | 50.61% |

Confusion matrix Baseline:

| Actual / Predicted | Cover | Stego |
|---|---:|---:|
| Cover | 51 | 714 |
| Stego | 69 | 2226 |

### 12.3. Benchmark theo payload

| Model | Payload | N | Accuracy | Precision | Recall | F1 | AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 0.1 | 1530 | 0.5072 | 0.5038 | 0.9477 | 0.6579 | 0.4987 |
| Baseline | 0.2 | 1530 | 0.5163 | 0.5086 | 0.9660 | 0.6664 | 0.5078 |
| Baseline | 0.4 | 1530 | 0.5314 | 0.5163 | 0.9961 | 0.6801 | 0.5343 |
| Extended | 0.1 | 1530 | 0.5020 | 0.5011 | 0.9281 | 0.6508 | 0.4939 |
| Extended | 0.2 | 1530 | 0.5039 | 0.5021 | 0.9320 | 0.6526 | 0.5153 |
| Extended | 0.4 | 1530 | 0.5124 | 0.5066 | 0.9490 | 0.6606 | 0.5249 |

![ROC Curve](../results/figures/audio/roc_curve.png)

![Payload AUC](../results/figures/audio/payload_auc.png)

AUC tăng nhẹ theo payload ở cả hai cấu hình, phù hợp giả thuyết mức nhúng cao tạo nhiều thay đổi hơn. Tuy nhiên, mức AUC cao nhất chỉ 0.5343; chưa có kiểm định ý nghĩa thống kê hoặc khoảng tin cậy để khẳng định xu hướng ổn định.

### 12.4. So sánh majority-class baseline

Nếu luôn dự đoán Stego, Accuracy=75%, Precision=75%, Recall=100%, F1=0.8571, Balanced Accuracy=50%, FPR=100%, AUC=0.5 nếu score cố định. Accuracy và F1 của hai model thấp hơn quy tắc này. Baseline giảm FPR nhưng vẫn báo sai 714/765 Cover; detection error khoảng 48.17%. Kết quả gần ngẫu nhiên, không đủ cho triển khai phát hiện thực tế.

### 12.5. Feature importance

![Feature Importance](../results/figures/audio/feature_importance.png)

| Feature | Importance |
|---|---:|
| sample_entropy | 0.03555073 |
| diff1_std | 0.035493948 |
| zero_crossing_rate | 0.03454317 |
| bit3_entropy | 0.034148946 |
| bit2_entropy | 0.034068882 |
| lsb_pair_agreement | 0.03355274 |

Importance lấy từ `feature_importances_` của XGBoost cho selected model. Giá trị tương đối đồng đều (khoảng 0.0271–0.0356), chưa có feature vượt trội. Importance phản ánh cách model sử dụng feature, không chứng minh quan hệ nhân quả hoặc khả năng phát hiện độc lập. Chưa có ablation riêng từng nhóm LSB, histogram, entropy hay MFCC; chỉ so sánh 32 với 64 feature.

### 12.6. Runtime và tài nguyên

| Hạng mục | Thời gian |
|---|---:|
| Full feature extraction | 182.08 s |
| Trung bình trích xuất/file | 8.98 ms |
| Baseline fit | 0.283 s |
| Extended fit | 0.365 s |
| Training và benchmark tổng | 1.194 s |
| Cover inference example | 42.96 ms |
| Stego inference example | 16.97 ms |

Thời gian fit không bao gồm trích xuất feature. Hai thời gian inference chỉ là smoke test, không phải benchmark latency trung bình; gồm feature extraction và prediction, không gồm model loading. Selected model JSON khoảng 408 KiB theo `ls -lh`. Chưa đo peak RAM hoặc throughput nhiều lần.

## 13. Inference Pipeline và tích hợp hệ thống

### 13.1. Interface và lưu đồ

`AudioDetector` kế thừa `StegoDetector` từ `evaluation/interface.py`. Model và config chính thức nằm tại `models/audio_xgboost.json` và `models/audio_config.json`.

```mermaid
flowchart TD
    A[Khởi tạo AudioDetector] --> B[Load model và config]
    B --> C[Nhận đường dẫn WAV]
    C --> D{Input hợp lệ?}
    D -->|Không| E[Báo lỗi]
    D -->|Có| F[Extract features theo config]
    F --> G[Sắp xếp theo feature_names]
    G --> H[XGBoost predict_proba]
    H --> I{Score >= threshold?}
    I -->|Có| J[Label 1]
    I -->|Không| K[Label 0]
    J --> L[Prediction: label, score, model_name, elapsed_sec]
    K --> L
```

### 13.2. Chạy CLI

```bash
python -m inference.audio_detector --file data/processed/audio/cover/1272/aud_1272-128104-0000_s0.wav
```

### 13.3. Tích hợp Python cho TV5

```python
from inference.audio_detector import AudioDetector

detector = AudioDetector()
prediction = detector.predict("path/to/audio.wav")
print(prediction.label, prediction.score)
print(prediction.model_name, prediction.elapsed_sec)
```

Output gồm label (0/1), score trong [0,1], model_name và elapsed_sec. Threshold mặc định lấy từ config; có thể ghi đè bằng đối số threshold. Để nhất quán benchmark, TV5 không nên tự truyền 0.5 thay cho threshold đã lưu. Chỉ hỗ trợ WAV PCM16 mono 16 kHz đúng 3 giây; không tự resample, chuyển FLAC/MP3 hoặc cắt audio trong detector. Hệ thống cần thông báo lỗi input và giới hạn độ tin cậy của model. Chưa xác nhận tích hợp UI hoặc PR đã merge.

### 13.4. Smoke test thực tế

| Input | Nhãn thật | Label dự đoán | Score | Runtime (s) |
|---|---:|---:|---:|---:|
| Cover 1272 | 0 | 1 | 0.46278757 | 0.04296362 |
| Stego 0.4 cùng cover_id | 1 | 1 | 0.47511697 | 0.01696567 |

Hai lần chạy trả về đúng cấu trúc output; Cover bị phân loại sai. Đây là kiểm chứng kỹ thuật, không phải bằng chứng model phân loại tốt.

## 14. Kiểm thử và khả năng tái lập

### 14.1. Unit tests

| Test | Kết quả |
|---|---|
| test_entropy | PASS |
| test_read_audio | PASS |
| test_baseline_features | PASS |
| test_extended_features | PASS |
| test_feature_consistency | PASS |
| test_invalid_sample_rate | PASS |
| test_invalid_duration | PASS |
| test_invalid_channels | PASS |
| test_invalid_subtype | PASS |
| test_audio_inference | PASS |
| test_threshold_override | PASS |

Audio: 11/11 passed (3.52 s). Toàn bộ tests trên nhánh feature/audio tại thời điểm chạy: 21/21 passed (3.29 s). Synthetic WAV trong unit tests chỉ kiểm tra chức năng, không dùng đánh giá hiệu quả phát hiện.

### 14.2. Tái lập thực nghiệm

Chạy từ thư mục gốc repository. Cài Python 3.11 và libomp nếu cần trên macOS Apple Silicon:

```bash
brew install python@3.11 libomp
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install numpy pandas scipy scikit-learn xgboost librosa soundfile matplotlib seaborn pytest
```

Dùng các phiên bản tại mục 4 nếu cần tái lập môi trường chính xác. Lấy archive đầy đủ do TV1 cung cấp, đặt tại `data/processed/audio_full.zip`:

```bash
mkdir -p data/processed/audio
unzip -t data/processed/audio_full.zip
unzip -q data/processed/audio_full.zip -d data/processed/audio
find data/processed/audio -type f -name '*.wav' | wc -l
```

Kết quả mong đợi: 20268 WAV. Lấy metadata chính thức (splits chứa cả image và audio, script tự lọc):

```bash
git fetch origin
git show origin/feature/data:data/metadata/audio_metadata.csv > data/processed/audio_metadata.csv
git show origin/feature/data:data/metadata/splits.csv > data/processed/audio_splits.csv
```

```bash
python -m features.extract_audio_dataset \
  --root . \
  --metadata data/processed/audio_metadata.csv \
  --splits data/processed/audio_splits.csv \
  --output data/processed/audio_full_features.csv \
  --extended

python -m models.train_audio_xgboost \
  --features data/processed/audio_full_features.csv \
  --output runs/audio_full
```

Export model và kết quả:

```bash
cp runs/audio_full/audio_xgboost.json models/audio_xgboost.json
cp runs/audio_full/audio_config.json models/audio_config.json
mkdir -p results/tables/audio results/figures/audio models/audio_experiments
cp runs/audio_full/*.csv results/tables/audio/
cp runs/audio_full/experiment_summary.json results/tables/audio/
cp data/processed/audio_full_features.json results/tables/audio/
cp runs/audio_full/*.png results/figures/audio/
cp runs/audio_full/audio_baseline.json runs/audio_full/audio_extended.json models/audio_experiments/
cp runs/audio_full/config_baseline.json runs/audio_full/config_extended.json models/audio_experiments/
python -m pytest tests/test_audio.py -v
python -m pytest -q
```

Dataset, feature CSV lớn, `.venv` và `runs/` không đưa lên Git. Các model JSON, config, metrics và biểu đồ đã được copy ra thư mục tracked dự kiến. Làm việc trên feature/audio, tạo PR vào dev theo quy định nhóm. Cần ghi nhận commit dữ liệu và môi trường cụ thể để tăng khả năng tái lập; chưa ghi hash trong log hiện tại.

## 15. Thảo luận, hạn chế và hướng phát triển

### 15.1. Đánh giá kết quả

Pipeline đã xử lý toàn bộ dataset thực tế, so sánh hai cấu hình, xuất model, thực hiện inference và vượt qua kiểm thử phần mềm. Tuy nhiên, kết quả ROC-AUC gần 0.5 và FPR cao cho thấy khả năng phát hiện chưa đáng tin cậy. Thành công kỹ thuật không đồng nghĩa thành công về chất lượng mô hình.

### 15.2. Giả thuyết giải thích

- LSB replacement chỉ thay đổi biên độ tối đa một đơn vị ở vị trí nhúng; biến thiên tiếng nói có thể che lấp dấu hiệu này.
- Các thống kê toàn đoạn có thể làm mất thông tin cục bộ và phụ thuộc giữa các mẫu.
- MFCC và spectral features mô tả đặc tính âm thanh nói chung; việc tăng số chiều không đảm bảo tăng tín hiệu phân loại.
- Tối ưu F1 trên Validation có 75% Stego ưu tiên recall; ngưỡng thấp dẫn đến FPR cao. Thay threshold có thể thay đổi điểm vận hành nhưng không tự cải thiện AUC.

Các nguyên nhân trên là giả thuyết cần kiểm chứng bằng phân tích feature theo cặp, ablation và thực nghiệm bổ sung, không phải kết luận nhân quả đã xác nhận.

### 15.3. Hạn chế

- Chỉ một nguồn audio và một thuật toán nhúng, ba payload cố định.
- Speaker-disjoint split giảm leakage nhưng chưa kiểm chứng khả năng tổng quát hóa ngoài LibriSpeech; Validation ít người nói và lệch giới tính.
- Pilot có dữ liệu nằm trong Full Dataset, do đó Full Test không phải tập độc lập hoàn toàn với quá trình thăm dò.
- Chưa đo khoảng tin cậy, chưa lặp nhiều seed, chưa ablation từng nhóm đặc trưng.
- Chưa thử Random Forest, Audio CNN, KL divergence, co-occurrence đầy đủ hoặc bộ lọc residual chuyên biệt.
- Chưa đo peak RAM, CPU utilization, latency phân bố; chưa xác nhận UI tích hợp.

### 15.4. Hướng cải thiện

Ưu tiên phân tích độ thay đổi feature giữa Cover/Stego cùng cover_id trên Train, nghiên cứu đặc trưng theo cửa sổ, LSB co-occurrence và residual statistics. Thử cân bằng sampling hoặc threshold theo Balanced Accuracy/Youden's J trên Validation, so sánh Random Forest và XGBoost dưới cùng protocol. Audio CNN là hướng giai đoạn sau. Mọi thay đổi cần lựa chọn trên Train/Validation; nếu đã dùng Test để định hướng cải tiến, cần một holdout độc lập mới để đánh giá cuối đáng tin cậy.

### 15.5. Kết luận

Baseline 32 + XGBoost được chọn theo Validation ROC-AUC. Extended 64 không cải thiện AUC trong thí nghiệm hiện tại. Module sẵn sàng bàn giao về mặt interface và artifact, nhưng chỉ phù hợp nghiên cứu và demonstration có cảnh báo giới hạn, chưa đủ chất lượng cho ứng dụng phát hiện thực tế.

## 16. Tài liệu tham khảo

### 16.1. Cơ sở lý thuyết và công trình nền tảng

[1] C. E. Shannon, “A Mathematical Theory of Communication,” Bell System Technical Journal, 1948. https://doi.org/10.1002/j.1538-7305.1948.tb01338.x

[2] Tài liệu môn Lý thuyết thông tin mã hóa: `Slide1 (1).pptx` (entropy), `Bai_giang_An_ma_Thuy_van_so.pptx` (ẩn mã và thủy vân số), `demo_stego.py` (minh họa LSB trên ảnh). Tài liệu nội bộ môn học; không gán tác giả khi chưa có thông tin xác nhận.

[3] A. Westfeld and A. Pfitzmann, “Attacks on Steganographic Systems,” Information Hiding, LNCS 1768, 2000. https://doi.org/10.1007/10719724_5 — nguồn lý thuyết liên quan đến thống kê cặp giá trị; không phải thuật toán audio được tái hiện nguyên bản.

[4] S. Davis and P. Mermelstein, “Comparison of Parametric Representations for Monosyllabic Word Recognition in Continuously Spoken Sentences,” IEEE Transactions on Acoustics, Speech, and Signal Processing, 1980. https://doi.org/10.1109/TASSP.1980.1163420

[5] T. Chen and C. Guestrin, “XGBoost: A Scalable Tree Boosting System,” KDD, 2016. https://doi.org/10.1145/2939672.2939785

### 16.2. Dataset và tài liệu kỹ thuật

[6] V. Panayotov, G. Chen, D. Povey and S. Khudanpur, “LibriSpeech: An ASR corpus based on public domain audio books,” ICASSP, 2015. https://doi.org/10.1109/ICASSP.2015.7178964 ; dataset: https://www.openslr.org/12/

[7] StegaDetect, TV1, `docs/DATA_GUIDE.md`, `data/metadata/audio_metadata.csv`, `data/metadata/splits.csv`, nhánh feature/data. https://github.com/niehn272727/Steganalysis/tree/feature/data

[8] librosa, MFCC documentation. https://librosa.org/doc/main/generated/librosa.feature.mfcc.html

[9] scikit-learn, Model evaluation. https://scikit-learn.org/stable/modules/model_evaluation.html

[10] XGBoost documentation. https://xgboost.readthedocs.io/

[11] NumPy documentation. https://numpy.org/doc/

[12] SciPy statistics documentation. https://docs.scipy.org/doc/scipy/reference/stats.html

[13] SoundFile documentation. https://python-soundfile.readthedocs.io/

[14] pytest documentation. https://docs.pytest.org/

Các nguồn trên cung cấp cơ sở lý thuyết và tài liệu kỹ thuật liên quan; không hàm ý đã tái hiện đầy đủ từng công trình. Bộ đặc trưng, pipeline và thí nghiệm là implementation của module TV4. Các DOI và liên kết tham khảo bổ sung cần được đối chiếu khi hoàn thiện báo cáo chung.

### 16.3. Artifact thực nghiệm nội bộ

- [`models/audio_config.json`](../models/audio_config.json): cấu hình selected model, validation metrics.
- [`models/audio_xgboost.json`](../models/audio_xgboost.json): model chính thức.
- [`models/audio_experiments/`](../models/audio_experiments/): hai model và config thí nghiệm.
- [`validation_metrics.csv`](../results/tables/audio/validation_metrics.csv), [`test_metrics.csv`](../results/tables/audio/test_metrics.csv), [`test_predictions.csv`](../results/tables/audio/test_predictions.csv): kết quả thực nghiệm.
- [`feature_importance.csv`](../results/tables/audio/feature_importance.csv), [`experiment_summary.json`](../results/tables/audio/experiment_summary.json), [`audio_full_features.json`](../results/tables/audio/audio_full_features.json): thống kê và runtime.
- [`results/figures/audio/`](../results/figures/audio/): ROC, payload AUC, feature importance.
- Pilot: log Terminal ngày 03/12/2026 và `runs/audio_sample/` (local, không tracked).
- Stage 1: `TV4_Audio_PoC.zip`, `results/metrics.csv` (artifact giai đoạn trước).

Số liệu trong tài liệu dựa trên log chạy thực tế và artifact được xuất ngày 03/12/2026. Các công thức BA, FPR và runtime trung bình được tính từ số liệu đó. Khi thay đổi dataset, thuật toán, feature set hoặc kết quả, cần cập nhật tài liệu cùng model/config và artifact tương ứng.
