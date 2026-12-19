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
- `data/` (ignored): datasets, renders, CAD, downloads, and the portable Blender in `data/tools/`.
- `runs/` (ignored): checkpoints and run output.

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

`robots/render_sheet.py` renders a contact set; `robots/check_robots.py` builds robots without rendering and
checks bumper size, tags, number placement and leaks. Run both the same way as `check_cycles.py`.
