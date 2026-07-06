# Engine feasibility benchmark — MuJoCo 3.10.0 on M3 Max (2026-07-04)

Throwaway benchmark (`scratchpad/bench_mujoco.py`, not kept in repo) validating the
engine pick against v1's worst case: REBUILT-scale scene — 16.54 × 8.07 m walled
field, N free-body fuel spheres (150 mm, 0.23 kg) in dense piles, 6 robot-sized
55 kg boxes force-driven through the piles continuously.

## Physics throughput (single thread, `implicitfast`)

| fuel | dt | solver/iters | steps/s | realtime factor | max contacts |
|------|-----|--------------|---------|-----------------|--------------|
| 100  | 4ms | Newton/20    | 3700    | 14.8×           | 137  |
| 300  | 4ms | Newton/20    | 1354    | 5.4×            | 339  |
| 500  | 4ms | Newton/20    | 801     | 3.2×            | 549  |
| 1000 | 4ms | Newton/20    | 357     | 1.4×            | 1163 |
| 500  | 2ms | Newton/20    | 806     | 1.6×            | 548  |
| 500  | 4ms | CG/50        | 1051    | 4.2×            | 551  |
| 500  | 5ms | Newton/10    | 803     | 4.0×            | 546  |

REBUILT stages 504 fuel (≤600 at champs). At the realistic 500–600 range the sim
runs 3–4× realtime on one core with everything colliding at once — comfortable
headroom for realtime driving plus rendering, and piles at rest cost less than
this worst case (all six robots plowing simultaneously).

## Offscreen rendering (same scene @500 fuel, physics step included)

| view | fps |
|------|-----|
| top-down orthographic 1920×1080 | 56 |
| robot camera 640×480 | 106 |
| robot camera 1280×720 | 90 |

Notes:
- MuJoCo 3.10 MJCF: orthographic camera is `projection="orthographic"` (the old
  `orthographic="true"` attribute is gone); offscreen buffer needs
  `<visual><global offwidth/offheight></visual>`.
- Camera feeds can render at reduced rate (e.g. 20–30 fps) independent of the
  60 fps top-down view; physics headroom covers both.

## Conclusion

MuJoCo satisfies the local-sandbox mode natively on Apple Silicon with large
margin. GPU-massively-parallel path for future training: MJX / MuJoCo Warp on
Linux/CUDA from the same MJCF model family. Engine pick: **MuJoCo**.
