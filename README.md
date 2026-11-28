# StegaDetect - Image & Audio Steganalysis System

Pipeline: Dataset -> Preprocessing -> Feature Extraction -> Model Training -> Benchmark -> Evaluation -> Inference -> Application.

## Quy uoc
- Cover = 0, Stego = 1; moi mo hinh tra ve xac suat Stego (`evaluation/interface.py`).
- Chia du lieu 70/15/15 theo `group_id` (`evaluation/splits.py`) de tranh Data Leakage.
- Nguong phan loai chon tren Validation, Test chi dung danh gia cuoi.
- Anh va am thanh benchmark rieng.

## Nhanh lam viec
`main` (on dinh) <- `dev` <- `feature/data`, `feature/image-ml`, `feature/image-cnn`, `feature/audio`, `feature/system`.
Pull request vao `dev`, it nhat 1 nguoi review.

## Chay thu
```
pip install -r requirements.txt
pytest -q
```
