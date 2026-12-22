# S6b Rubik Pi Export Candidates

Three Pareto candidates exported locally with `export_rubik.py` and evaluated on masked SFR/CVDE validation (168 frames) and masked Berkeley test (332 frames, 500 clip+frame bootstrap draws).

> **No final export is selected here.** Berkeley was used during model development and its labels are unreviewed; final selection happens in **S11** after benchmarking all candidates on the Rubik Pi 3 NPU delegate and scoring on reviewed 2026 footage (`val_2026` to pick, `test_2026` scored once).

Binary `.tflite` files live in `bumper_vision/runs/train3/export_s6b/` (T9) and `bumper_vision/results/weights/` (local, git-ignored). Their full `.tflite.meta.json` sidecars (hashes, tensor layouts & quantization scales for S6, op breakdown, tool versions, and validation/Berkeley CIs) and arm-matched calibration manifests (`train/calibration/`) are committed in git.

## Pareto Candidates

| Candidate | Arch / Training | Quant Mode | Calibration Manifest (SHA-256) | Size | Ops | Val th | Val mAP50 | Val mAP50-95 | Test mAP50 | Test mAP50-95 | Test P | Test R | Test Hidden R | Test FA/img |
|---|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `yolo11s_r2all_s0_fp16.tflite` | YOLO11s `r2all_s0` (unmasked) | `fp16` (float32 I/O) | none | 19.07 MB | 514 fp / 1 uint8 / 1 int64 (516) | 0.38 | 0.862 (+0.000) | 0.545 (+0.000) | 0.736 (-0.000) | 0.416 (-0.000) | 0.819 | 0.651 | 0.536 | 0.157 |
| `yolo11s_r2all_s0_int8_mixed.tflite` | YOLO11s `r2all_s0` (unmasked) | `int8_mixed` (uint8 I/O) | `r2all_s0_200.txt` (`c2b0ae733492`) | 10.19 MB | 8 fp / 333 int8 / 1 int64 (342) | 0.37 | 0.806 (-0.056) | 0.471 (-0.074) | 0.690 (-0.046) | 0.358 (-0.058) | 0.777 | 0.626 | 0.512 | 0.196 |
| `yolo11n_r23all_s0_masked_int8_mixed.tflite` | YOLO11n `r23all_s0` (**masked**) | `int8_mixed` (uint8 I/O) | `r23all_s0_200.txt` (`d51a14f3e6ea`) | 3.18 MB | 8 fp / 333 int8 / 1 int64 (342) | 0.40 | 0.761 (-0.056) | 0.449 (-0.071) | 0.682 (-0.018) | 0.343 (-0.049) | 0.873 | 0.551 | 0.459 | 0.087 |

- `yolo11s_r2all_s0_int8_mixed.tflite` (`42d48ef1404f...`) is byte-for-byte reproducible across runs.
- `yolo11s_r2all_s0_fp16.tflite` (`d3251ee368e6...`) eliminates the 2.51 px uint8 box output quantization step (`boxes` output is `float32`) at half the FP32 size.
- `yolo11n_r23all_s0_masked_int8_mixed.tflite` (`54d3a3e41892...`) is the compact 3.18 MB PhotonVision-compatible INT8 candidate trained end-to-end with `ignore.json` masking; it improves +0.027 Berkeley mAP50 over the legacy unmasked/blind-calibrated `n_best.tflite` (0.655 -> 0.682) with 0.087 FA/img.

## PTQ Gap Decomposition (YOLO11s `r2all_s0`, 500 bootstrap draws vs `yolo11s_r2all_s0_float`)

| Variant | Calibration | Test mAP50 (gap, 95% CI) | Test mAP50-95 (gap, 95% CI) |
|---|---|---|---|
| `yolo11s_r2all_s0_float` (38.01 MB) | none | 0.736 | 0.417 |
| `yolo11s_r2all_s0_fp16` (19.07 MB) | none | 0.736 (-0.000, -0.000 to +0.000) | 0.416 (-0.000, -0.000 to +0.000) |
| `yolo11s_r2all_s0_float_bytes_boxes_scores` | simulated uint8 outputs only | 0.701 (-0.035, -0.061 to +0.001) | 0.378 (-0.039, -0.065 to -0.016) |
| `yolo11s_r2all_s0_int8_mixed` (10.19 MB) | `r2all_s0_200.txt` (arm-matched) | 0.690 (-0.046, -0.077 to -0.000) | 0.358 (-0.058, -0.087 to -0.026) |
| `s_real429` (10.19 MB) | `r2all_s0_real429.txt` (real-only) | 0.674 (-0.061, -0.090 to -0.027) | 0.359 (-0.057, -0.084 to -0.027) |
| `s_r3folder200` (10.19 MB) | `r3_train_folder_200.txt` (blind R3 dir) | 0.674 (-0.062, -0.091 to -0.014) | 0.350 (-0.066, -0.092 to -0.037) |
| `s_r3folder200_whole` (9.99 MB) | `r3_train_folder_200.txt` (whole INT8) | 0.484 (-0.252, -0.318 to -0.167) | 0.218 (-0.198, -0.238 to -0.156) |

Key takeaway: arm-matched calibration (`r2all_s0_200.txt`) recovers +0.016 Berkeley mAP50 over blind R3 directory calibration (0.674 -> 0.690). Of the remaining -0.046 mAP50 gap vs FP32, **-0.035 (76%)** is purely from PhotonVision's uint8 `boxes` output step (`640/255 = 2.51 px`), while INT8 network quantization itself costs only -0.011 mAP50.

## `ignore.json` Masked vs Unmasked Training (`r23all_e64_s0`, YOLO11n, 64 epochs, CPU PyTorch eval)

| Run | Val th | Val mAP50 | Val mAP50-95 | Val P | Val R | Test mAP50 | Test mAP50-95 | Test P | Test R | Test Hidden R | Test FA/img |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Unmasked (`runs/train3/main/r23all_e64_s0`) | 0.21 | 0.808 | 0.536 | 0.819 | 0.755 | 0.695 | 0.397 | 0.783 | 0.640 | 0.527 | 0.193 |
| Masked (`runs/train3/masked/r23all_e64_s0`) | 0.28 | 0.830 | 0.537 | 0.835 | 0.770 | 0.699 | 0.396 | 0.827 | 0.623 | 0.522 | 0.142 |
