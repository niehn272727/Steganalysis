
# Audio Steganalysis – Demo Dataset

## 1. Dataset

Bộ dữ liệu phục vụ kiểm thử và trình diễn Audio
Steganalysis, gồm 10 file WAV:

- 5 Cover và 5 Stego.
- PCM 16-bit, mono, 16 kHz, thời lượng 3 giây.
- Nguồn: LibriSpeech dev-clean.
- Phương pháp nhúng: LSB Replacement.
- Payload: 0.1, 0.2 và 0.4 bit/mẫu.

Các mẫu được chọn từ tập test chính thức với
random seed 42, không dựa trên kết quả dự đoán
của mô hình.

Thông tin nguồn gốc, nhãn, payload và đường dẫn
gốc được lưu trong demo_manifest.csv.

## 2. Chạy demo

Sau khi cài đặt môi trường và dependencies
theo README của dự án, chạy từ thư mục gốc:

```bash
python audio_model.py
python audio_evaluate_demo.py
```

Demo sử dụng Audio XGBoost E4 thông qua
inference.engine với model ID audio_optimized.

Threshold được đọc trực tiếp từ cấu hình model.

Không cần tải full dataset để chạy 10 mẫu demo
đã được cung cấp trong repository.

## 3. Tái tạo bộ mẫu

Nếu đã có full dataset trong thư mục dự án:

```bash
python create_audio_sample.py
```

Nếu dataset nằm trong thư mục dự án khác:

```bash
python create_audio_sample.py --dataset-root /path/to/project
```

Script kiểm tra định dạng WAV, ghép cặp theo
cover_id và xác minh thay đổi bit LSB trước
khi sao chép dữ liệu.

Hướng dẫn tải và dựng full dataset:
../../docs/DATA_GUIDE.md

## 4. Giới hạn đánh giá

Bộ 10 mẫu chỉ phục vụ kiểm thử và trình diễn
pipeline, không đại diện cho hiệu năng tổng thể
của mô hình.

Kết quả đánh giá chính thức sử dụng toàn bộ
3.060 mẫu test, gồm 765 Cover và 2.295 Stego.

Không sử dụng kết quả demo để lựa chọn lại
mô hình hoặc điều chỉnh threshold.

## 5. Nguồn và giấy phép

LibriSpeech ASR Corpus
Copyright (c) 2014 Vassil Panayotov.

Source: https://www.openslr.org/12/

License: Creative Commons Attribution 4.0
International (CC BY 4.0).

https://creativecommons.org/licenses/by/4.0/

Modifications: segmentation into 3-second PCM
WAV clips and LSB embedding for Stego samples.

Reference:
Panayotov, V., Chen, G., Povey, D., and
Khudanpur, S. (2015). LibriSpeech: An ASR
Corpus Based on Public Domain Audio Books.
IEEE ICASSP 2015.
