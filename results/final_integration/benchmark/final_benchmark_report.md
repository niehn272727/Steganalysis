# STEGADETECT - FINAL BENCHMARK REPORT

## 1. Evaluation overview

- Status: COMPLETE_WITH_WARNING
- Internal configurations: 12
- Sample audit: 11/11 PASS
- Verified Stage 3 models: 3/4
- Strict verified predictions: 12060
- Deployment assessed models: 4/4
- Assessed predictions: 16560
- Matching predictions: 16559
- Warning models: cnn_full
- Pending models: None

Internal and external results are reported separately.
Pilot and full-dataset results must not be treated as
directly comparable performance measurements.

## 2. Evaluation methodology

- Cover label: 0.
- Stego label: 1.
- Model selection and threshold selection use Validation.
- Test results are reserved for final evaluation.
- Balanced Accuracy = (Recall + Specificity) / 2.
- FPR = FP / (FP + TN).
- Sample audit checks sample ID, label and group ID.
- Sample audit does not verify raw file hashes.

## 3. Image Pilot - 81 test samples

| Model | Samples | Accuracy | Precision | Recall | F1 | AUC | BA | FPR | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| SPAM-686 + XGBoost | 81 | 66.67% | 68.49% | 92.59% | 78.74% | 63.58% | 53.70% | 85.19% | historical_system_benchmark |
| Full SRM + XGBoost | 81 | 74.07% | 72.00% | 100.00% | 83.72% | 74.35% | 61.11% | 77.78% | historical_system_benchmark |
| Yedroudj-Net (ALL) | 81 | 82.72% | 79.41% | 100.00% | 88.52% | 87.65% | 74.07% | 51.85% | historical_system_benchmark |
| SPAM + XGBoost (Pilot) | 81 | 61.73% | 75.56% | 62.96% | 68.69% | 62.83% | 61.11% | 40.74% | historical_pilot |
| SRM + XGBoost (Pilot) | 81 | 74.07% | 77.05% | 87.04% | 81.74% | 74.35% | 67.59% | 51.85% | historical_pilot |

![Image Pilot](figures/01_image_pilot_metrics.png)

## 4. Image Full - 4500 test samples

| Model | Samples | Accuracy | Precision | Recall | F1 | AUC | BA | FPR | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Yedroudj-Net (Baseline TV5) | 4500 | 76.82% | 76.14% | 95.00% | 84.53% | 81.02% | 67.73% | 59.53% | historical_research |
| SPAM-686 + XGBoost (Full E3) | 4500 | 65.58% | 78.24% | 67.00% | 72.19% | 73.65% | 64.87% | 37.27% | verified_inference |
| Full SRM + XGBoost (Full E3) | 4500 | 76.24% | 84.94% | 78.23% | 81.45% | 85.82% | 75.25% | 27.73% | verified_inference |
| Yedroudj-Net (Full E1) | 4500 | 70.56% | 85.09% | 67.70% | 75.40% | 82.61% | 71.98% | 23.73% | deployment_with_warning |

CNN Full E1 retains the original TV3 GPU research metrics.
CPU deployment metrics are reported separately in Section 6.

![Image Full](figures/02_image_full_metrics.png)

![Balanced Accuracy](figures/04_image_full_balanced_accuracy.png)

![False Positive Rate](figures/05_image_full_fpr.png)

![Image Confusion Matrices](figures/06_image_full_confusion.png)

## 5. Audio Full - 3060 test samples

| Model | Samples | Accuracy | Precision | Recall | F1 | AUC | BA | FPR | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Audio XGBoost baseline | 3060 | 74.41% | 75.71% | 96.99% | 85.04% | 51.36% | 51.83% | 93.33% | historical_system_benchmark |
| Audio XGBoost extended | 3060 | 72.12% | 75.25% | 93.64% | 83.44% | 51.14% | 50.61% | 92.42% | historical_system_benchmark |
| Audio XGBoost (E4 Optimized) | 3060 | 53.30% | 75.87% | 55.34% | 64.00% | 51.36% | 51.26% | 52.81% | verified_inference |

![Audio Full](figures/03_audio_full_metrics.png)

![Audio Confusion Matrices](figures/07_audio_full_confusion.png)

## 6. Inference consistency

| Model | Samples | Score matches | Label matches | Maximum score difference | Score tolerance | Strict status | Deployment status |
|---|---:|---:|---:|---:|---:|---|---|
| spam_full | 4500 | 4500 | 4500 | 2.979812618875144e-08 | 1e-06 | PASS | PASS |
| srm_full | 4500 | 4500 | 4500 | 2.979812618875144e-08 | 1e-06 | PASS | PASS |
| cnn_full | 4500 | 4500 | 4499 | 0.0007675588130950928 | 0.001 | FAIL | PASS_WITH_WARNING |
| audio_optimized | 3060 | 3060 | 3060 | 6.968078614111306e-08 | 1e-06 | PASS | PASS |

Inference consistency measures agreement with
original experiment outputs, not classification accuracy.

### 6.1. CNN Full E1 - GPU versus CPU deployment

- Strict consistency: FAIL
- Deployment status: PASS_WITH_WARNING
- Threshold: 0.5282148122787476
- Score tolerance: 0.001
- Score matches: 4500/4500
- Label matches: 4499/4500
- Label agreement: 99.9778%
- Maximum score difference: 0.0007675588
- Near-threshold mismatches: 1
- Acceptance policy: post_hoc_deployment_assessment

| Metric | TV3 GPU | TV5 CPU | Difference |
|---|---:|---:|---:|
| accuracy | 70.5556% | 70.5333% | -0.0222 pp |
| precision | 85.0859% | 85.0503% | -0.0356 pp |
| recall | 67.7000% | 67.7000% | +0.0000 pp |
| f1 | 75.4037% | 75.3898% | -0.0140 pp |
| roc_auc | 82.6118% | 82.6103% | -0.0015 pp |
| balanced_accuracy | 71.9833% | 71.9500% | -0.0333 pp |
| specificity | 76.2667% | 76.2000% | -0.0667 pp |
| fpr | 23.7333% | 23.8000% | +0.0667 pp |
| fnr | 32.3000% | 32.3000% | +0.0000 pp |
| tn | 1144 | 1143 | -1 |
| fp | 356 | 357 | +1 |
| fn | 969 | 969 | +0 |
| tp | 2031 | 2031 | +0 |

The CPU deployment produces one additional false positive.
The mismatch occurs near the original classification threshold.
The exact cause of the numerical difference has not been established.
The observed difference is consistent with numerical runtime variation.

Deployment acceptance uses a post-hoc assessment:
- Score tolerance: 0.001.
- Minimum label agreement: 99.9%.
- All label mismatches must be near the threshold.

The checkpoint and threshold remain unchanged.
PASS_WITH_WARNING does not replace the strict FAIL result.

## 7. Inference latency

- Timing records: 19
- Measured: 18
- Pending: 0
- Not available: 1

| Model | Measurement scope | Samples | Mean (ms) | Median (ms) | P95 (ms) | Status |
|---|---|---:|---:|---:|---:|---|
| spam | historical_system_benchmark | 81 | 74.36 | 62.86 | 190.60 | MEASURED |
| srm | historical_system_benchmark | 81 | 67.05 | 58.30 | 105.93 | MEASURED |
| audio | historical_system_benchmark | 3060 | 25.97 | 17.74 | 65.17 | MEASURED |
| audio_extended | historical_system_benchmark | 3060 | 45.36 | 45.90 | 65.31 | MEASURED |
| cnn | historical_system_benchmark | 81 | 184.41 | 169.42 | 271.23 | MEASURED |
| spam_full | stage3_inference_verification | 4500 | 2.12 | 1.66 | 4.23 | MEASURED |
| srm_full | stage3_inference_verification | 4500 | 60.36 | 57.12 | 78.55 | MEASURED |
| cnn_full | stage3_inference_verification | 4500 | 130.71 | 122.20 | 173.83 | MEASURED |
| audio_optimized | stage3_inference_verification | 3060 | 17.09 | N/A | 27.98 | MEASURED |
| spam | external_cover_benchmark | 50 | 6.64 | N/A | 6.81 | MEASURED |
| spam_optimized | external_cover_benchmark | 50 | 2.47 | N/A | 5.38 | MEASURED |
| spam_full | external_cover_benchmark | 50 | 2.74 | 1.93 | 4.71 | MEASURED |
| srm | external_cover_benchmark | 50 | 67.90 | N/A | 101.62 | MEASURED |
| srm_optimized | external_cover_benchmark | 50 | 61.54 | N/A | 79.95 | MEASURED |
| srm_full | external_cover_benchmark | 50 | 67.12 | 63.25 | 87.32 | MEASURED |
| cnn | external_cover_benchmark | 50 | 116.52 | N/A | 134.94 | MEASURED |
| cnn_full | external_cover_benchmark | 50 | 139.89 | 132.31 | 186.90 | MEASURED |
| audio | external_cover_benchmark | 50 | N/A | N/A | N/A | NOT_AVAILABLE |
| audio_optimized | external_cover_benchmark | 50 | 27.97 | 23.70 | 45.46 | MEASURED |

![Stage 3 Latency](figures/08_stage3_inference_latency.png)

Timing scopes are separated. Historical measurements
are not controlled simultaneous speed tests.

## 8. External Cover benchmark

- External Cover status: COMPLETE
- Unique samples: 100
- Evaluated configurations: 10
- Total predictions: 500

| Model | Source | Samples | TN | FP | Specificity | FPR |
|---|---|---:|---:|---:|---:|---:|
| SPAM Baseline | BOWS2 | 50 | 1 | 49 | 2.00% | 98.00% |
| SPAM Pilot E5 | BOWS2 | 50 | 30 | 20 | 60.00% | 40.00% |
| SPAM Full E3 | BOWS2 | 50 | 16 | 34 | 32.00% | 68.00% |
| SRM Baseline | BOWS2 | 50 | 0 | 50 | 0.00% | 100.00% |
| SRM Pilot E3 | BOWS2 | 50 | 17 | 33 | 34.00% | 66.00% |
| SRM Full E3 | BOWS2 | 50 | 18 | 32 | 36.00% | 64.00% |
| CNN Baseline | BOWS2 | 50 | 7 | 43 | 14.00% | 86.00% |
| CNN Full E1 | BOWS2 | 50 | 30 | 20 | 60.00% | 40.00% |
| Audio Baseline | LibriSpeech-test-clean | 50 | 4 | 46 | 8.00% | 92.00% |
| Audio E4 | LibriSpeech-test-clean | 50 | 22 | 28 | 44.00% | 56.00% |

![External Cover FPR](figures/09_external_cover_fpr.png)

External evaluation contains Cover samples only.
It cannot establish Stego recall, F1, BA or ROC-AUC.

## 9. Main findings

- Highest Image Full BA: Full SRM + XGBoost (Full E3) (75.25%).
- Lowest Image Full FPR: Yedroudj-Net (Full E1) (23.73%).
- Audio E4 FPR reduction: 40.52 percentage points.
- Audio E4 BA change: -0.57 percentage points.
- Audio E4 recall change: -41.66 percentage points.
- CNN Full E1 retains the original GPU research results.
- CNN Full E1 CPU deployment has 71.95% BA and 23.80% FPR.
- CNN Full E1 deployment is accepted with a warning, not strict equivalence.
- External CNN Full E1 reduces FPR from 86% to 40% on 50 Cover images.
- External Cover evaluation includes all 10 configurations and 500 predictions.
- Audio ROC-AUC remains close to random discrimination.
- Reduced false alarms do not necessarily imply improved overall discrimination.

## 10. Limitations

- Results are limited to the evaluated datasets, embedding methods and payloads.
- Different benchmark scopes must remain separate.
- External Stego evaluation is unavailable.
- External COMPLETE status applies only to Cover evaluation.
- CNN CPU deployment has one near-threshold label mismatch.
- CNN deployment acceptance criteria were established post-hoc.
- Strict consistency remains FAIL for CNN Full E1.
- GPU and CPU metrics must not be treated as identical.
- Historical latency measurements may have different runtime conditions.

## 11. Reproduction commands

```bash
python -m benchmarks.final_sample_audit
python -m benchmarks.final_benchmark
python -m benchmarks.final_latency
python -m benchmarks.final_figures
python -m benchmarks.final_report
```
