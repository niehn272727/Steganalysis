# StegaDetect System Benchmark

Generated: 2026-12-08T06:11:56.239215+00:00

## Selected benchmark runs

- spam: 20261208T034321394503Z
- srm: 20261208T034334319347Z
- audio: 20261208T035340572930Z
- audio_extended: 20261208T035804373168Z
- cnn: 20261208T060849601192Z

## Evaluation protocol

- Cover = 0; Stego = 1.
- Thresholds are fixed from validation.
- Image models use the same 81 test images.
- Audio models use the same 3060 test samples.
- Image and audio are evaluated separately.
- Model training-set sizes may differ.
- Inference timing includes input validation.

## Image results

| Model | Samples | Accuracy | F1 | AUC | Balanced Acc. | Mean ms |
|---|---:|---:|---:|---:|---:|---:|
| SPAM-686 + XGBoost | 81 | 0.6667 | 0.7874 | 0.6358 | 0.5370 | 74.3644 |
| SRM + XGBoost | 81 | 0.7407 | 0.8372 | 0.7435 | 0.6111 | 67.0491 |
| Yedroudj-Net | 81 | 0.8272 | 0.8852 | 0.8765 | 0.7407 | 184.4101 |

## Audio results

| Model | Samples | Accuracy | F1 | AUC | Balanced Acc. | Mean ms |
|---|---:|---:|---:|---:|---:|---:|
| Audio Baseline | 3060 | 0.7441 | 0.8504 | 0.5136 | 0.5183 | 25.9652 |
| Audio Extended | 3060 | 0.7212 | 0.8344 | 0.5114 | 0.5061 | 45.3611 |

## Limitations

- Image test subset: 27 Cover and 54 Stego.
- Audio test set: 765 Cover and 2295 Stego.
- Always predicting Stego gives 66.67% image accuracy
  and 75% audio accuracy.
- Accuracy alone is insufficient.
- Latency may vary with system load.
- Results do not establish real-world generalization.
- Audio payload subsets reuse matched Cover samples.
- Payload subsets are not independent test sets.
