# S6b Rubik Pi Export Candidates

Three Pareto candidates exported locally with `export_rubik.py` and evaluated on masked SFR/CVDE validation (168 frames) and masked Berkeley test (332 frames, 500 clip+frame bootstrap draws).

> **No final export is selected here.** Berkeley was used during model development and its labels are unreviewed; final selection happens in **S11** after benchmarking all candidates on the Rubik Pi 3 NPU delegate and scoring on reviewed 2026 footage (`val_2026` to pick, `test_2026` scored once).

Binary `.tflite` files live in `bumper_vision/runs/train3/export_s6b/` (T9) and `bumper_vision/results/weights/` (local, git-ignored). Their full `.tflite.meta.json` sidecars (hashes, tensor layouts & quantization scales for S6, op breakdown, tool versions, and validation/Berkeley CIs) and arm-matched calibration manifests (`train/calibration/`) are committed in git.

## Pareto Candidates

| Candidate | Arch / Training | Quant Mode | Calibration Manifest (SHA-256) | Size | Ops | Val th | Val mAP50 | Val mAP50-95 | Test mAP50 | Test mAP50-95 | Test P | Test R | Test Hidden R | Test FA/img |
|---|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `yolo11s_r2all_s0_fp16.tflite` | YOLO11s `r2all_s0` (unmasked) | `fp16` (float32 I/O, **not PhotonVision drop-in**) | none | 19.07 MB | 514 fp / 1 uint8 / 1 int64 (516) | 0.38 | 0.862 (+0.000) | 0.545 (+0.000) | 0.736 (-0.000) | 0.416 (-0.000) | 0.819 | 0.651 | 0.536 | 0.157 |
| `yolo11s_r2all_s0_int8_mixed.tflite` | YOLO11s `r2all_s0` (unmasked) | `int8_mixed` (uint8 I/O) | `r2all_s0_200.txt` (`c2b0ae733492`) | 10.19 MB | 8 fp / 333 int8 / 1 int64 (342) | 0.37 | 0.806 (-0.056) | 0.471 (-0.074) | 0.690 (-0.046) | 0.358 (-0.058) | 0.777 | 0.626 | 0.512 | 0.196 |
| `yolo11n_r23all_s0_masked_int8_mixed.tflite` | YOLO11n `r23all_s0` (**masked**) | `int8_mixed` (uint8 I/O) | `r23all_s0_200.txt` (`d51a14f3e6ea`) | 3.18 MB | 8 fp / 333 int8 / 1 int64 (342) | 0.40 | 0.761 (-0.056) | 0.449 (-0.071) | 0.682 (-0.018) | 0.343 (-0.049) | 0.873 | 0.551 | 0.459 | 0.087 |

- `yolo11s_r2all_s0_int8_mixed.tflite` (`42d48ef1404f...`) is byte-for-byte reproducible across runs and directly compatible with stock PhotonVision `uint8` I/O.
- `yolo11s_r2all_s0_fp16.tflite` (`d3251ee368e6...`) eliminates the 2.51 px uint8 box output quantization step (`boxes` and `scores` outputs are `float32`) at half the FP32 size, **but is NOT compatible with PhotonVision as-is**: its input tensor is `float32`, whereas PhotonVision (`TFLiteObjectDetector.java:91`) and `TFLiteJNI` (`tflite_jni.cpp:455`) reject non-`uint8` inputs (even with the local float-output patch). Deploying FP16 on the Rubik Pi 3 requires a custom Rubik Pi runner or a PhotonVision/TFLiteJNI input-path change before `S11`.
- `yolo11n_r23all_s0_masked_int8_mixed.tflite` (`54d3a3e41892...`) is the compact 3.18 MB PhotonVision-compatible INT8 candidate trained end-to-end with `ignore.json` masking; it improves +0.027 Berkeley mAP50 over the legacy unmasked/blind-calibrated `n_best.tflite` (0.655 -> 0.682) with 0.087 FA/img (val mAP50 gap vs its FP32 export: -0.056, 95% CI -0.115 to -0.005).

## PTQ Gap Decomposition (YOLO11s `r2all_s0`, 500 bootstrap draws vs `yolo11s_r2all_s0_float`)

| Variant | Calibration | Test mAP50 (gap, 95% CI) | Test mAP50-95 (gap, 95% CI) |
|---|---|---|---|
| `yolo11s_r2all_s0_float` (38.01 MB) | none | 0.7360 | 0.4165 |
| `yolo11s_r2all_s0_fp16` (19.07 MB) | none | 0.7359 (-0.0001, -0.0002 to +0.0001) | 0.4164 (-0.0001, -0.0004 to +0.0002) |
| `s_float_bytes_scores` | simulated uint8 scores only | 0.7339 (-0.0021, -0.0032 to +0.0003) | 0.4160 (-0.0005, -0.0027 to +0.0029) |
| `s_float_bytes_boxes` | simulated uint8 boxes only | 0.7028 (-0.0332, -0.0606 to +0.0013) | 0.3777 (-0.0388, -0.0666 to -0.0152) |
| `yolo11s_r2all_s0_float_bytes_boxes_scores` | simulated uint8 boxes + scores | 0.7015 (-0.0345, -0.0613 to +0.0002) | 0.3777 (-0.0388, -0.0653 to -0.0159) |
| `yolo11s_r2all_s0_int8_mixed` (10.19 MB) | `r2all_s0_200.txt` (arm-matched) | 0.6897 (-0.0463, -0.0778 to -0.0004) | 0.3584 (-0.0581, -0.0873 to -0.0273) |
| `s_real429` (10.19 MB) | `r2all_s0_real429.txt` (real-only) | 0.6745 (-0.0615, -0.0910 to -0.0277) | 0.3595 (-0.0570, -0.0860 to -0.0281) |
| `s_r3folder200` (10.19 MB) | `r3_train_folder_200.txt` (blind R3 dir) | 0.6741 (-0.0619, -0.0923 to -0.0144) | 0.3504 (-0.0661, -0.0941 to -0.0377) |
| `s_r3folder200_whole` (9.99 MB) | `r3_train_folder_200.txt` (whole INT8) | 0.4839 (-0.2521, -0.3191 to -0.1700) | 0.2181 (-0.1984, -0.2386 to -0.1577) |

Key takeaway: arm-matched calibration (`r2all_s0_200.txt`) recovers +0.0156 Berkeley mAP50 over blind R3 directory calibration (0.6741 -> 0.6897). Relative to the full -0.0463 mAP50 drop of `yolo11s_r2all_s0_int8_mixed` (`0.6897`) vs FP32 (`0.7360`), the separate output-rounding ablations are:
- boxes-only (`640/255 = 2.51 px` uint8 step): `0.7028` (`-0.0332`, `71.7%` of the total drop)
- scores-only (`1/256` uint8 step): `0.7339` (`-0.0021`, `4.5%`)
- combined boxes + scores: `0.7015` (`-0.0345`, `74.6%`)
- remaining difference from combined boxes + scores (`0.7015`) to mixed INT8 (`0.6897`): `0.0118` (`25.4%`)

These terms are non-additive because box-coordinate rounding, score quantization, NMS/IoU matching, and internal INT8 weight/activation quantization interact (for example, boxes-only `-0.0332` plus scores-only `-0.0021` sums to `-0.0353`, vs `-0.0345` when applied together). Still, uint8 box output quantization is the dominant single contributor, and keeping outputs in float would require either the FP16 runtime change above or a mixed-INT8 float-output runtime path.

## `ignore.json` Masked vs Unmasked Training (`r23all_e64_s0`, YOLO11n, 64 epochs, CPU PyTorch eval)

| Run | Val th | Val mAP50 | Val mAP50-95 | Val P | Val R | Test mAP50 | Test mAP50-95 | Test P | Test R | Test Hidden R | Test FA/img |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Unmasked (`runs/train3/main/r23all_e64_s0`) | 0.21 | 0.808 | 0.536 | 0.819 | 0.755 | 0.695 | 0.397 | 0.783 | 0.640 | 0.527 | 0.193 |
| Masked (`runs/train3/masked/r23all_e64_s0`) | 0.28 | 0.830 | 0.537 | 0.835 | 0.770 | 0.699 | 0.396 | 0.827 | 0.623 | 0.522 | 0.142 |
