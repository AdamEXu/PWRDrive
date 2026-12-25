"""EXPERIMENT E0-REDO — the depth-inference operating-point sweep.

Reuses the 8 front_right frames already captured in
sessions/depth_calibration/E0/frames.npz (RGB + GT z-depth).

Sweep: {model.onnx fp32, model_fp16.onnx} x providers
{[CoreML,CPU], [CPU]} x input_hw {(266,350),(392,518),(518,686)} — 12 configs.
Per config: 2 warmups on frame 0, then per-frame session-run latency +
ORACLE-aligned absrel/delta1 (oracle isolates network quality; no anchors).
One config additionally records an RSS delta as a memory datapoint.

Writes sessions/depth_calibration/E0/results.json (the one deliverable).
Run: uv run python scripts/depth_exp/e0_operating_point.py
"""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

import numpy as np

from pwrdrive.perception.depth import (
    DepthEstimator,
    depth_metrics,
    load_frames,
    metric_from_relative,
    oracle_scale_shift,
)

CAM = "front_right"
OUT = Path("/Users/adam/Developer/FIR/src/PWRDrive/sessions/depth_calibration/E0")
FRAMES_NPZ = OUT / "frames.npz"
_MODEL_DIR = Path(__file__).resolve().parents[2] / "assets" / "models" / "depth"

_PRECISIONS = {"fp32": "model.onnx", "fp16": "model_fp16.onnx"}
_PROVIDERS = {
    "CoreML": ["CoreMLExecutionProvider", "CPUExecutionProvider"],
    "CPU": ["CPUExecutionProvider"],
}
_INPUT_HWS = [(266, 350), (392, 518), (518, 686)]

# Which config gets the memory measurement (representative mid-size CoreML fp32).
_MEM_CFG = ("fp32", "CoreML", (392, 518))


def _rss_kb() -> int:
    """Current resident set size of this process in KB (macOS `ps`)."""
    try:
        out = subprocess.check_output(
            ["ps", "-o", "rss=", "-p", str(__import__("os").getpid())]
        )
        return int(out.strip())
    except Exception:  # noqa: BLE001
        return -1


def _oracle_metrics(pred_inv: np.ndarray, depth_gt: np.ndarray) -> dict:
    s, t = oracle_scale_shift(pred_inv, depth_gt)
    if not (np.isfinite(s) and np.isfinite(t)):
        return {"absrel": float("nan"), "delta1": 0.0, "rmse": float("nan"),
                "n_valid": 0}
    pred_m = metric_from_relative(pred_inv, s, t)
    return depth_metrics(pred_m, depth_gt)


def sweep(records) -> tuple[list[dict], dict]:
    rows: list[dict] = []
    mem_datapoint: dict = {}
    for prec, fname in _PRECISIONS.items():
        model_path = _MODEL_DIR / fname
        for prov_name, prov_list in _PROVIDERS.items():
            for (h, w) in _INPUT_HWS:
                tag = f"{prec}/{prov_name}/{h}x{w}"
                is_mem = (prec, prov_name, (h, w)) == _MEM_CFG
                rss_before = _rss_kb() if is_mem else None
                t_init = time.perf_counter()
                try:
                    est = DepthEstimator(model_path, input_hw=(h, w),
                                         providers=prov_list)
                except Exception as e:  # noqa: BLE001
                    print(f"[sweep] {tag} INIT FAILED: {e}")
                    rows.append({"config": tag, "precision": prec,
                                 "provider_req": prov_name, "input_h": h,
                                 "input_w": w, "error": f"init: {e}"})
                    continue
                init_ms = (time.perf_counter() - t_init) * 1000.0

                # 2 warmups on frame 0.
                try:
                    for _ in range(2):
                        est.predict(records[0].rgb)
                except Exception as e:  # noqa: BLE001
                    print(f"[sweep] {tag} WARMUP FAILED: {e}")
                    rows.append({"config": tag, "precision": prec,
                                 "provider_req": prov_name, "input_h": h,
                                 "input_w": w,
                                 "provider_active": est.active_provider,
                                 "error": f"warmup: {e}"})
                    continue

                for fi, rec in enumerate(records):
                    pred_inv = est.predict(rec.rgb)
                    lat = est.last_latency_ms
                    m = _oracle_metrics(pred_inv, rec.depth_gt)
                    # NaN/garbage guard (known ORT-CoreML fp16 risk).
                    finite_frac = float(np.isfinite(pred_inv).mean())
                    rows.append({
                        "config": tag, "precision": prec,
                        "provider_req": prov_name,
                        "provider_active": est.active_provider,
                        "input_h": h, "input_w": w, "frame": fi,
                        "latency_ms": float(lat),
                        "oracle_absrel": float(m["absrel"]),
                        "oracle_delta1": float(m["delta1"]),
                        "oracle_rmse": float(m["rmse"]),
                        "n_valid": int(m["n_valid"]),
                        "pred_finite_frac": finite_frac,
                        "pred_min": float(np.nanmin(pred_inv)),
                        "pred_max": float(np.nanmax(pred_inv)),
                    })

                if is_mem:
                    rss_after = _rss_kb()
                    mem_datapoint = {
                        "config": tag,
                        "rss_before_kb": rss_before,
                        "rss_after_kb": rss_after,
                        "rss_delta_kb": (rss_after - rss_before)
                        if (rss_before and rss_before > 0) else None,
                        "rss_delta_mb": round((rss_after - rss_before) / 1024.0, 1)
                        if (rss_before and rss_before > 0) else None,
                    }

                sel = [r for r in rows if r.get("config") == tag
                       and "latency_ms" in r]
                lats = np.array([r["latency_ms"] for r in sel])
                ars = np.array([r["oracle_absrel"] for r in sel])
                d1s = np.array([r["oracle_delta1"] for r in sel])
                ffs = np.array([r["pred_finite_frac"] for r in sel])
                print(f"[sweep] {tag:<20} active={est.active_provider:<26} "
                      f"init={init_ms:6.0f}ms lat_med={np.median(lats):7.1f}ms "
                      f"absrel={np.nanmean(ars):.4f} d1={np.nanmean(d1s):.3f} "
                      f"finite={np.mean(ffs):.3f}")
                del est
    return rows, mem_datapoint


def summarize(rows: list[dict]) -> list[dict]:
    by_cfg: dict[str, list[dict]] = {}
    for r in rows:
        if "latency_ms" not in r:
            continue
        by_cfg.setdefault(r["config"], []).append(r)
    out = []
    for cfg, rs in by_cfg.items():
        lats = np.array([r["latency_ms"] for r in rs])
        ffs = np.array([r["pred_finite_frac"] for r in rs])
        absrels = np.array([r["oracle_absrel"] for r in rs])
        # Flag numerically-broken configs (garbage predictions).
        garbage = bool(np.mean(ffs) < 0.999) or bool(
            not np.all(np.isfinite(absrels)))
        out.append({
            "config": cfg,
            "precision": rs[0]["precision"],
            "provider_req": rs[0]["provider_req"],
            "provider_active": rs[0]["provider_active"],
            "input_h": rs[0]["input_h"], "input_w": rs[0]["input_w"],
            "latency_med_ms": float(np.median(lats)),
            "latency_mean_ms": float(np.mean(lats)),
            "latency_p90_ms": float(np.percentile(lats, 90)),
            "latency_min_ms": float(np.min(lats)),
            "latency_max_ms": float(np.max(lats)),
            "oracle_absrel_mean": float(np.nanmean(absrels)),
            "oracle_delta1_mean": float(np.nanmean(
                [r["oracle_delta1"] for r in rs])),
            "oracle_rmse_mean": float(np.nanmean(
                [r["oracle_rmse"] for r in rs])),
            "pred_finite_frac_mean": float(np.mean(ffs)),
            "numerically_ok": not garbage,
            "hz_per_camera": float(1000.0 / np.median(lats)),
        })
    out.sort(key=lambda d: d["latency_med_ms"])
    return out


def recommend(summary: list[dict]) -> dict:
    """Fastest numerically-OK config within ~2 absrel points (0.02) of best."""
    ok = [s for s in summary if s["numerically_ok"]]
    if not ok:
        return {}
    best_absrel = min(s["oracle_absrel_mean"] for s in ok)
    eligible = [s for s in ok if s["oracle_absrel_mean"] <= best_absrel + 0.02]
    eligible.sort(key=lambda d: d["latency_med_ms"])
    return {"best_absrel": best_absrel, "recommended": eligible[0]}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    records = load_frames(FRAMES_NPZ)
    print(f"[main] loaded {len(records)} frames from {FRAMES_NPZ}\n")

    rows, mem = sweep(records)
    summary = summarize(rows)
    rec = recommend(summary)

    # Does CoreML EP ever beat CPU EP? Compare per (precision,input_hw) pair.
    coreml_vs_cpu = []
    for prec in _PRECISIONS:
        for (h, w) in _INPUT_HWS:
            c = next((s for s in summary if s["precision"] == prec
                      and s["provider_req"] == "CoreML"
                      and s["input_h"] == h and s["input_w"] == w), None)
            p = next((s for s in summary if s["precision"] == prec
                      and s["provider_req"] == "CPU"
                      and s["input_h"] == h and s["input_w"] == w), None)
            if c and p:
                coreml_vs_cpu.append({
                    "precision": prec, "input_hw": [h, w],
                    "coreml_med_ms": c["latency_med_ms"],
                    "cpu_med_ms": p["latency_med_ms"],
                    "coreml_faster": c["latency_med_ms"] < p["latency_med_ms"],
                    "speedup_cpu_over_coreml": round(
                        c["latency_med_ms"] / p["latency_med_ms"], 3),
                })
    coreml_ever_wins = any(x["coreml_faster"] for x in coreml_vs_cpu)

    out = {
        "meta": {
            "experiment": "E0-redo",
            "cam": CAM,
            "n_frames": len(records),
            "frame_poses": [list(r.robot_pose) for r in records],
            "n_configs": len(summary),
            "warmups": 2,
            "runtime_s": round(time.time() - t0, 1),
            "ort_providers_available": None,
        },
        "config_summary": summary,
        "recommendation": rec,
        "coreml_vs_cpu": coreml_vs_cpu,
        "coreml_ever_beats_cpu": coreml_ever_wins,
        "memory_datapoint": mem,
        "rows": rows,
    }
    import onnxruntime as ort
    out["meta"]["ort_providers_available"] = ort.get_available_providers()

    results_path = OUT / "results.json"
    with open(results_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n[main] wrote {results_path} ({results_path.stat().st_size} bytes)")

    # Console table.
    print("\n" + "=" * 92)
    print(f"{'config':<20} {'active_provider':<26} {'lat_med':>9} "
          f"{'absrel':>8} {'delta1':>7} {'Hz':>6} {'ok':>4}")
    for s in summary:
        print(f"{s['config']:<20} {s['provider_active']:<26} "
              f"{s['latency_med_ms']:8.1f}ms {s['oracle_absrel_mean']:8.4f} "
              f"{s['oracle_delta1_mean']:7.3f} {s['hz_per_camera']:6.1f} "
              f"{str(s['numerically_ok']):>4}")
    if rec:
        r = rec["recommended"]
        print(f"\nRECOMMEND: {r['config']}  {r['latency_med_ms']:.1f}ms  "
              f"absrel={r['oracle_absrel_mean']:.4f}  "
              f"{r['hz_per_camera']:.1f} Hz/cam  (best absrel={rec['best_absrel']:.4f})")
    print(f"CoreML ever beats CPU: {coreml_ever_wins}")
    print(f"Memory datapoint: {mem}")
    print(f"Total runtime {out['meta']['runtime_s']}s")


if __name__ == "__main__":
    main()
