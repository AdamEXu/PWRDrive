# REEFSCAPE field scene

A light Blender 5.2 version of the official 2025 field CAD, plus a randomizer for everything around it.

## Frame

WPILib blue origin. Metres, Z up, carpet at z = 0. The origin is the corner at the blue alliance wall on
the right-hand side of the blue drivers; +x points to the red alliance wall, +y to the blue drivers' left.
The field spans x 0 to 17.548, y 0 to 8.052. Yaw is counter-clockwise from +x.
`check_scene.py` confirms four AprilTags land within 5 mm of the WPILib map.

## Build

    uv run --no-project scenes/fetch_assets.py
    <Blender> -b --factory-startup --python-exit-code 1 -P scenes/build_field.py    # data/field/field.blend
    <Blender> -b --factory-startup --python-exit-code 1 -P scenes/build_people.py   # data/field/people.blend
    <Blender> -b --factory-startup --python-exit-code 1 -P scenes/check_scene.py

To render on another machine, copy `scenes/`, `data/field/*.blend` and `data/assets/polyhaven/`.

## Use from a render script

```python
sys.path.insert(0, "scenes")
import randomize

bpy.ops.wm.open_mainfile(filepath=str(randomize.FIELD_BLEND))
scene = randomize.render_settings(640, 360, samples=64)
randomize.use_gpu()
for seed in range(500):
    info = randomize.setup(seed)          # lens="normal"|"wide"|"gopro" and robots=N are optional
    for r in info["robots"]:              # free, non-overlapping floor poses in front of the camera
        ...                               # put a robot at r["x"], r["y"], r["yaw"], r["alliance"]
    randomize.auto_expose(seed)           # meters the finished scene
    bpy.ops.render.render(write_still=True)
```

- `setup(seed)` is repeatable and removes what the previous call made. It does not remove your robots, unless
  you link them into the `RND` collection.
- Robot poses keep 0.68 m of clearance radius, so footprints up to about 0.96 m square fit at any yaw.
- The camera stands where its own robot would be. Only a 0.35 m circle around it is kept clear; no robot body is
  drawn. Add one, or a mask, if the camera should see its own robot.
- A `plan` object replaces the random poses, see `render/match.py`. People and props stay out of the places it takes.
- `info` is plain JSON: camera pose and lens, venue, lights, crowd size, pieces, cage heights.

Both `scenes/` and `robots/` can be on `sys.path` together: their module names do not clash.
On an M1 Pro (Metal, 64 samples, denoised) expect about 9 to 14 s per 640x360 frame and 12 to 42 s at 960x540.

## Labels

Give bumpers a `pass_index` of 1 or more: everything here uses 0. `setup()` marks the field's clear sheets, nets and
fences `see_through`, and `robots/labels.py` hides those, so it gives the safest map. Without it, clear sheets, nets and wire fence use
transparent shaders without refraction and `pass_alpha_threshold` is 0.5, so the object-index pass sees
bumpers behind polycarbonate. Always box from a pass, not from pinhole math, because `gopro` is a
fisheye: radius = 2 f tan(theta / 2). The index pass has no anti-aliasing.

## What is randomized

- Venue: 75% generated halls (size, floor, walls, beams, pads, 15% dark event halls), 25% photographed backdrops.
- Light: fixture type, spacing, colour temperature, failed lamps, windows, coloured stage light, exposure,
  white balance and tone curve.
- People: bleacher crowd, drivers, human players, striped referees, volunteers, and crew on the field in 18% of scenes.
- Things that are red or blue but not bumpers: totes, mats, coolers, bins, chairs, tables, numbered signs, rail
  banners, seats, wall pads, LED numbers, the audience screen, shirts, and the field's own tape and cages.
- Pieces: loose CORAL and ALGAE, scored CORAL, remaining reef ALGAE, staged marks.
- Cages shallow or deep, carpet tone and wear, seams, 700 to 4500 tyre marks and scuffs, haze on the clear sheets.
- Shade of the red and blue panels on top of the reefs (`REEF_RED`, `REEF_BLUE`). The CAD (part GE-25307) colours them plain
  red and blue, 0.51 m up under a clear dome, so only cameras higher than that see them.
- Camera: 0.18 to 1.05 m high, pitch within 22 degrees, small roll. Horizontal view 58 to 82 degrees (normal, 40%),
  82 to 102 (wide, 20%) or 108 to 140 (gopro, 40%).

## Differences from the real thing

- Added because the CAD has none: clear upper driver-station windows, station signs and stack lights.
- The reef's hidden steel and small hardware are removed; 2.78 M CAD triangles become about 0.40 M.
- Carpet against SFR training frames, at 640 px wide after camera effects (medians): brightness 86 vs 89, contrast at
  about 1, 3 and 9 px 2.6, 2.2, 1.5 vs 3.1, 2.4, 2.5. Large stains are still weaker than real.
- No motion blur, sensor noise, lens flare or compression. Add them as image augmentation after labelling.
- The sign on the barge is blank, and people up close have jagged collars, plain faces and no glasses, bags or badges.
