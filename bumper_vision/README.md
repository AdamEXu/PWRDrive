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
Sizes there are in pixels of a frame 640 wide. `NNNNNN_id.png` also has values from 200 for what is in front (`labels.COVERS`). Frames with a deck across the bottom are cropped like the real ones;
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

### Round 3 set: the 2026 field

    <Blender> -b --factory-startup --python-exit-code 1 -P scenes/field_2026/render_set.py -- --width 960 --seeds 5000-6009 --out data/synth/r3/raw
    uv run --no-project --with opencv-python-headless --with numpy render/finish.py data/synth/r3/raw data/synth/r3/yolo --unreadable render/unreadable_r3.txt
    uv run --no-project --with opencv-python-headless --with numpy render/check_set.py data/synth/r3/raw data/synth/r3/yolo

`render/guarded.sh` runs the first command on a Mac in use: one Blender, low priority, frozen while the machine is hot.

The set has 1030 images (4 more were too dark): 861 red and 781 blue labels, 224 images without a label. In 584 images (57%) at
least one labelled bumper is 20 to 75% hidden. Labels by hidden share: under 5% 493, 5-20% 175, 20-40% 278, 40-60% 338, 60-75%
178, over 75% 180. Seeds 4000-4023 were the pilot, with more coloured light and camera robot parts than the rest, and seeds
5000-5074 asked for more hidden bumpers (`HIDE` 0.72). Mean time per frame: 10.7 s on an M3 Max, 26.6 s on an M1 Pro (7 frames),
57 s on a Ryzen 7 5700G (2 frames). `unreadable_r3.txt` lists 14 boxes that a hand review of the faintest ones moved to `ignore.json`.

- Hidden bumpers: `scenes/field_2026/match.py` puts one robot behind another or behind a structure, and `hide.py` drops FUEL,
  a person or a part of the camera robot into the line of sight, until a drawn share (20 to 75%) is hidden.
- `visible_fraction.json` lists the visible share of every labelled bumper in label-line order. 1 means everything the robot
  alone would show inside the frame; its own body, its intake and the frame edge do not count as hiding. `frames.json` says
  what hides the rest (`hidden_by`). Clear panels do not hide.
- Cameras: half are the lenses above. The rest stand for the planned robot camera, an Arducam B0495 at 960x600, half with
  its stock lens (77 to 86 degrees, since the true distortion is unknown) and half with a 120 degree lens (114 to 126) of
  varying barrel distortion (`scenes/lenses.py`). Blender renders the distortion, so the id map and labels have it too;
  `scenes/check_lenses.py` measures that they agree within 0.25 px. Mounts follow `docs/camera_hardware.md`. The sensor model in
  `camera.py` is a guess: the camera has not been bought or measured.
- `spec.broaden()` adds fabrics, sheens, wear and outlined numbers; `vary_lamps()` adds tinted, coloured, uneven and dim halls.
- 8% of frames are planned without bumpers, with red and blue clutter in the set-up scenes.

## Training comparison, round 1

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

## Training comparison, round 2

64 epochs of 928 images (3,712 steps) for every arm; real-only validation mAP50 does not improve at 128. Arms with
synthetic images draw half of each epoch from them, going through every image before repeating. Seeds 0 and 2 ran on
an M3 Max, seed 1 on an M1 Pro, so all arms of a seed share a machine.

    uv run --no-project --with opencv-python-headless --with numpy python train/prepare.py data/real/yolo data/synth/yolo data/synth/r2/yolo data/train640_r2
    sh train/queue.sh runs/train2/main "real 0 64 _e64" "r1 0 64 _e64" "r2few 0 64 _e64" "r2all 0 64 _e64"
    train/.venv/bin/python train/predict.py val runs/train2/pred/val runs/train2/main/*_s?     (then test)
    uv run --no-project --with opencv-python-headless --with numpy python train/report.py runs/train2/pred --split test

`queue.sh` skips finished runs and continues interrupted ones. `misses.py` and `false_alarms.py` sort errors by cause and
place, the latter from the hand review in `berkeley_alarms.txt`.

Berkeley (332 frames, 361 boxes), mean and standard deviation over 3 seeds, thresholds from validation:

| | mAP50 | mAP50-95 | precision | recall | reef-top alarms per run |
|---|---|---|---|---|---|
| real only (429) | 0.540 ± 0.015 | 0.282 ± 0.011 | 0.74 | 0.49 | 7.7 |
| real + 497 round 1 | 0.637 ± 0.015 | 0.341 ± 0.006 | 0.80 | 0.55 | 8.3 |
| real + 497 round 2 | 0.677 ± 0.012 | 0.374 ± 0.006 | 0.82 | 0.58 | 1.7 |
| real + 1,996 round 2 | 0.707 ± 0.013 | 0.401 ± 0.014 | 0.87 | 0.58 | 0.7 |
| same, YOLO11s | 0.733 ± 0.014 | 0.432 ± 0.012 | 0.82 | 0.65 | 2.0 |
| same, YOLO11n at 960 px (1 seed) | 0.772 | 0.456 | 0.86 | 0.65 | not reviewed |
| half the real + 1,996 round 2 (2 seeds) | 0.675 ± 0.010 | 0.382 ± 0.003 | 0.79 | 0.60 | not reviewed |

Resampling matches and frames, 95% intervals for the mAP50 gap: round 2 over round 1 at equal count +0.014 to +0.076;
1,996 over 497 round 2 images -0.003 to +0.054.

Berkeley has now been scored in both rounds, and round 1's errors on it chose what round 2 fixed, so it is no longer an
independent test. Its labels have not had a human review: about 12 of 159 reviewed alarms look like unlabelled bumpers.
