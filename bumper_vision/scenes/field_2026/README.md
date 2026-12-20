# 2026 REBUILT field scene

The 2025 scene's frame and interface (`../README.md`) on the 2026 field: metres, WPILib blue origin, Z up, carpet at
z = 0, x 0 to 16.541, y 0 to 8.069. Crowd, hall, lights and camera come from the shared code.

    <Blender> -b --factory-startup --python-exit-code 1 -P scenes/field_2026/build_field.py    # data/field_2026/field.blend
    <Blender> -b --factory-startup --python-exit-code 1 -P scenes/field_2026/check_scene.py -- runs/field_2026/tags
    uv run --no-project --with opencv-python-headless --with numpy scenes/field_2026/check_tags.py runs/field_2026/tags
    <Blender> -b --factory-startup --python-exit-code 1 -P scenes/field_2026/render_set.py -- --seeds 2026000-2026009 --out data/synth/raw_2026

`build_field.py` copies the CAD from the AdvantageScope cache and needs about 2 minutes. `build_people.py` and
`fetch_assets.py` in `scenes/` must have run too. `render/finish.py` works on the output unchanged.

- `hide.py`: hides part of a bumper behind FUEL, people or the camera robot's own parts, measured by ray casting.
- `layout.py`: floor plan and AprilTag cells. `fuel.py`: where the balls lie. `match.py`: robot and camera poses.
- `randomize.py`: `setup()` and the rest of the shared interface. It swaps the field-specific functions of
  `scenes/randomize.py` while that runs, so changes there carry over.
- `render_set.py` runs `render/render_set.py` with these modules in place of the 2025 ones.

Every field object and ball has `pass_index` 0. Clear panels and the hub nets have `see_through` set.

## FUEL

0 to about 410 balls on the carpet (median about 100): loose, in drifts and heaps against walls, hubs, outposts and
robots, or in the staged rows and depots. More wait in the outposts or fly in arcs to a hub.

## Approximate

- Robots never stand on a bump or directly below a trench arm, because generated robots cannot tilt and most are too
  tall. They do enter and leave trenches.
- Piles come from dropping balls into the lowest gap, not from physics. Balls do not deform.
- The hub's fuel counter keeps its plates but loses rollers and wiring. Fasteners are gone.
- Emblems, small print and sign layouts are made up. The tags lack their small "ID" text.
- Colours and carpet tone were matched by eye and by medians to CVDE training frames only.

## Sources

| Asset | Source | Licence |
|---|---|---|
| 2026 field `model.glb` (V2) | [AdvantageScopeAssets](https://github.com/Mechanical-Advantage/AdvantageScopeAssets/releases), `Field3d_2026FRCFieldV2`, from the local AdvantageScope cache | Conversion: BSD 3-clause, Littleton Robotics. The CAD (FE-2026) belongs to FIRST: personal, non-commercial use, no redistribution |
| Tag poses | `assets/field/2026-rebuilt-welded.json`, WPILib | BSD 3-clause |
| Tag cells | 36h11 family, read from OpenCV's dictionary | Apache 2.0 (OpenCV), BSD 2-clause (AprilTag) |

Do not publish `field.blend`, the GLB or meshes derived from them. Everything else is listed in `../SOURCES.md`.
