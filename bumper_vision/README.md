# bumper_vision

Pilot for a small YOLO detector of robot bumpers (`red_bumper`, `blue_bumper`) that tests whether
Blender Cycles renders help when real footage is scarce. Target: 640x640, quantized, PhotonVision on
a Rubik Pi 3.

## Label convention

- One box per robot per visible bumper set, tight around the visible bumper pixels, not the robot.
- Skip a robot whose visible bumper is too small or too hidden for a person to identify.
- Never label the camera robot's own bumpers; mask or crop them consistently.

## Layout

- `blender/`: scripts run by Blender's own Python.
- `robots/`: procedural robot generator, see below.
- `render/`: synthetic frames with labels, see below.
- `real/`: builds the labelled dataset of real footage.
- `train/`: trains and compares detectors, see below.
- `data/` (ignored): datasets, renders, CAD, downloads, and the portable Blender in `data/tools/`.
- `runs/` (ignored): checkpoints and run output.

## Real dataset

1920x1080 frames from robot-mounted GoPros. SFR and CVDE are train and val, split by match; Berkeley
is test only. The scripts in `real/` run in this order:

1. `extract.py` decodes keyframes (1 fps) of the clips in `clips.json` and drops near-duplicates.
2. `select_frames.py` picks an even spread per clip into `frames.txt`.
3. `prelabel.py` proposes boxes with LLMDet (`uv run` reads its inline dependencies). Run it on
   Side B.
4. `apply_review.py` turns the hand review in `review/*.txt` into `labels.json`.
5. `export.py` writes `data/real/yolo/` and contact sheets, and refreshes `real/COUNTS.md`.

`sheet.py` draws numbered proposals for reviewing. Rows below the camera robot's own bumper are
cropped off, so image heights vary (`common.py`, `clips.json`).

`yolo/ignore.json` lists regions (class, x1, y1, x2, y2 in pixels) holding reflections and bumpers
too small or hidden to label. Do not count detections there as false positives. Frames whose labels
most need a human look are in `real/berkeley_to_review.txt`.

## Blender

Blender 5.2.6 LTS. Check which Cycles backend works on a machine with:

    <Blender> -b --factory-startup --python-exit-code 1 -P blender/check_cycles.py -- --device METAL --out smoke.png

Use an absolute path for `--out`.

## Robots

In Blender, with `robots/` on `sys.path`:

    info = robot.build_robot(spec.sample_spec(seed, alliance="red"), robot_id=1, location=(x, y, 0), heading=0.4)
    index = labels.render_index(scene, "/tmp/index.exr")
    boxes = labels.boxes(index, [info], min_pixels=80)

- Metres, origin on the floor at the frame centre, +X forward. The same seed gives the same robot.
- Bumper cloth, numbers and tape have `pass_index = robot_id`; everything else has 0. Give every robot in a
  scene its own id and leave `pass_index` at 0 on field objects.
- Set a true `see_through` property on clear objects (polycarbonate walls) so labels pass through them.
- Use the Standard view transform. AgX washes the bumper colours out.

- `sample_spec(..., cart=True)` puts the robot on a cart and lifts its root; `bumpers_on=False` leaves the bumpers
  off, so it never gets a box. To show a robot being carried, raise `location` and tilt `info["root"]`.
- `spec["covers"]` lists what hangs over each bumper side (`covering.py`). Place robots by `spec.footprint(spec)`,
  which counts covers and the cart.
- Cloth colours (`RED_CLOTH`, `BLUE_CLOTH` in `spec.py`) are fitted to SFR training frames after the whole pipeline.
  After changing lights, exposure or `render/camera.py`, compare again:

      uv run --no-project --with opencv-python-headless --with numpy robots/colour.py real=data/real/yolo synth=data/synth/yolo --only sfr --out runs/robots/colour

`robots/render_sheet.py` renders a contact set (`--close`, `--cart`, `--covers`); `robots/check_robots.py` builds
robots without rendering and checks bumper size, tags, number placement, footprint and leaks. Run both the same way
as `check_cycles.py`.

## Synthetic dataset

    <Blender> -b --factory-startup --python-exit-code 1 -P render/render_set.py -- --seeds 1000-1499 --out data/synth/raw
    uv run --no-project --with opencv-python-headless --with numpy render/finish.py data/synth/raw data/synth/yolo
    uv run --no-project --with opencv-python-headless --with numpy render/sheet.py data/synth/yolo runs/render/sheet.jpg

`render_set.py` skips finished seeds, so it can be stopped and resumed, and split across machines by seed
range (`--device cpu` without a GPU). The other two run anywhere and never re-render. `worker.sh` restarts a range after
a crash; `sync.sh` collects frames from several machines and stops two workers that share a range where they meet.

- `match.py`: where the camera is (`VIEWS`: low, high, beside a reef looking down, queueing outside the rail), whether it is
  a match or the set-up around one, and what each robot does (`ACTIONS`, including behind the reef branches, behind another
  robot, cut off at the frame edge and almost touching). In set-up, robots also stand on carts or are lifted by two people.
- `extras.py`: barge lights, people, the camera robot's own mechanism, clear plastic over the lens, motion blur.
- `clutter.py`: bins, totes, crates, carts, tool chests, mats and clothing, mostly red and blue, never labelled.
- `camera.py`: lens softness, noise, exposure, white balance, sharpening and JPEG for GoPros and robot cameras.
- `boxes.py`: label rule. Boxes come from a robot-id map at twice the image size, so they cover visible bumper
  pixels only and ignore motion blur. Clear sheets, nets and fences are left out of that map. Bumpers too small, too hidden,
  without visible colour or erased by blur go to `ignore.json`. Hairline slivers do not stretch a box.

Each JSON has `view`, `phase`, `loose`, `guard` and `reef_top_px640`, the visible area of the coloured reef tops.
Sizes there are in pixels of a frame 640 wide. Frames with a deck across the bottom are cropped like the real ones;
the camera robot's bumper is never drawn.

The pilot set is seeds 1000-1499 at 832 px wide and 48 samples. Seeds 1310-1499 came from a Linux CPU, where
every bumper number uses the built-in block font. It predates the `VIEWS`, clutter and carts above. Mean time per frame: 14.2 s on an M1 Pro (Metal), 24.6 s on a
Ryzen 7 5700G. `data.yaml` points val at the same images; use real frames for validation.

The round 2 set is seeds 2000-3999 in `data/synth/r2/{raw,yolo}`: 1996 frames (4 too dark), 1521 red and 1310 blue labels,
514 frames without a label. Every machine used the same code, scenes and fonts (`scenes/fetch_assets.py`). Seeds 2000-2191,
2650-2673, 3194-3439 and 3750-3830 were planned just before f4eb3c2, so fewer of their robots stand behind a reef.
`render/counts.py` counts labels by size and hard case. Mean time per frame: 9.2 s on an M3 Max running two or three at once,
16.3 s on an M1 Pro, 28.7 s on the Ryzen. The problems it fixes were found in round 1's Berkeley results, so Berkeley is no
longer a fully independent test for it; image appearance was tuned against SFR training frames only.

## Training comparison

YOLO11n at 640x640 from COCO weights, 16 epochs of 928 images (928 steps) for every arm, so arms differ only in what
the images are. `prepare.py` writes the arms, `train.py` and `predict.py` run on Side B in `train/.venv`
(torch 2.16.0, ultralytics 8.4.249), and the rest run anywhere:

    uv run --no-project --with opencv-python-headless --with numpy python train/prepare.py data/real/yolo data/synth/yolo data/train640
    .venv/bin/python train.py both --seed 0 --epochs 16 --project ../runs/train/main
    .venv/bin/python predict.py test ../runs/train/pred/test ../runs/train/main/both_s*
    uv run --no-project --with opencv-python-headless --with numpy python train/report.py runs/train/pred --split test --arms real both synth synth124

- `score.py` drops detections inside `ignore.json` regions, which Ultralytics' own validation counts as false alarms.
- Checkpoint, NMS (0.5) and confidence threshold come from the validation split. Berkeley was scored once.
- `intervals.py` resamples matches, `disagree.py` draws consistent errors for review, `examples.py` makes one summary image.

Berkeley, 3 seeds, mean and standard deviation:

| | real | real + synthetic | synthetic | 124 synthetic |
|---|---|---|---|---|
| mAP50 | 0.544 ± 0.023 | 0.599 ± 0.024 | 0.518 ± 0.033 | 0.426 ± 0.029 |
| mAP50-95 | 0.284 ± 0.014 | 0.321 ± 0.008 | 0.253 ± 0.007 | 0.197 ± 0.012 |
