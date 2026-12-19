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
- `data/` (ignored): datasets, renders, CAD, downloads, and the portable Blender in `data/tools/`.
- `runs/` (ignored): checkpoints and run output.

## Blender

Blender 5.2.6 LTS. Check which Cycles backend works on a machine with:

    <Blender> -b --factory-startup --python-exit-code 1 -P blender/check_cycles.py -- --device METAL --out smoke.png

Use an absolute path for `--out`.
