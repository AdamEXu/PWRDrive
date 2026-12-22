"""The demo and measurement scripts that build a CAD Sim, each run as a process for a short pass and
judged by what it leaves behind: the pictures, the files and the figures it prints."""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
import zipfile
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
import PIL.Image
import pytest

REPO = Path(__file__).resolve().parent.parent
CAMERAS = ("front_left", "front_right", "rear_left", "rear_right")

# For a script with no option for a short pass: it is loaded as a module, its own tables are cut
# down, and its own entry function runs. A name it no longer has is an error, not a new global.
DRIVE = """
import importlib.util, sys
from pathlib import Path
sys.argv = sys.argv[1:]
spec = importlib.util.spec_from_file_location("script", sys.argv[0])
script = sys.modules["script"] = importlib.util.module_from_spec(spec)
spec.loader.exec_module(script)
def put(**values):
    for name, value in values.items():
        assert hasattr(script, name), f"the script has no {name}"
        setattr(script, name, value)
"""


def run(script: str, *args: object, drive: str = "", code: int = 0, **env: str) -> str:
    kept = os.environ.copy()
    for name in ("PWRDRIVE_CAMERA_RIG", "CLAUDE_JOB_DIR"):
        kept.pop(name, None)
    dummy = {"SDL_VIDEODRIVER": "dummy", "SDL_AUDIODRIVER": "dummy", "PWRDRIVE_NO_JOYSTICK": "1"}
    path = os.pathsep.join(p for p in (str(REPO), os.environ.get("PYTHONPATH", "")) if p)
    done = subprocess.run(
        [sys.executable, *(["-c", DRIVE + drive] if drive else []), str(REPO / "scripts" / script),
         *map(str, args)],
        cwd=REPO, env=kept | dummy | {"PYTHONPATH": path} | env,
        capture_output=True, text=True, timeout=900,
    )  # fmt: skip
    assert done.returncode == code, f"{script} exited {done.returncode}:\n{done.stderr[-1500:]}"
    return done.stdout + (done.stderr if code else "")


NUMBER = re.compile(r"(?<![\w.])[-+]?(?:\d[\d,]*(?:\.\d+)?|nan|inf)")


def figures(text: str, label: str) -> list[float]:
    """The numbers after ``label`` on the one line that starts with it."""
    rest = [s[len(label) :] for line in text.splitlines() if (s := line.strip()).startswith(label)]
    assert len(rest) == 1, f"{len(rest)} lines start with {label!r} in:\n{text}"
    return [float(n.replace(",", "")) for n in NUMBER.findall(rest[0])]


def picture(path: Path) -> np.ndarray:
    assert path.is_file(), f"{path.name} was not written"
    return cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)


def files(folder: Path) -> list[str]:
    return sorted(p.name for p in folder.iterdir())


def count(rgb: np.ndarray, low: tuple, high: tuple) -> int:
    return int(cv2.inRange(rgb, np.array(low), np.array(high)).astype(bool).sum())


# (x, y, yaw in degrees) of each camera on the robot, from the robot code.
MOUNTS = {
    "front_left": (0.0813, 0.324, 45.0),
    "front_right": (0.136, -0.324, -52.904),
    "rear_left": (-0.0813, 0.324, 135.0),
    "rear_right": (-0.297, -0.297, 225.0),
}
FOV = 66.8  # deg, vertical; the four calibrated cameras are within 0.3 of it
TAG_HALF = 0.1651 / 2
FIELD_TAGS = {
    tag["ID"]: tag["pose"]
    for tag in json.loads((REPO / "assets/field/2026-rebuilt-welded.json").read_text())["tags"]
}


def robot_seen_from(rgb: np.ndarray, camera: str, fov: float = FOV) -> np.ndarray:
    """Field (x, y, yaw) of the robot whose ``camera`` took this picture, from the AprilTags in it
    and nothing the simulator says."""
    detector = cv2.aruco.ArucoDetector(
        cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    )
    quads, ids, _ = detector.detectMarkers(np.ascontiguousarray(rgb))
    assert ids is not None, f"no AprilTag in the {camera} picture"
    world, pixels = [], []
    for quad, tag in zip(quads, ids.ravel(), strict=True):
        at, q = (FIELD_TAGS[int(tag)][k] for k in ("translation", "rotation"))
        yaw = 2 * math.atan2(q["quaternion"]["Z"], q["quaternion"]["W"])
        for (right, up), pixel in zip(((1, -1), (-1, -1), (-1, 1), (1, 1)), quad[0], strict=True):
            side = right * TAG_HALF
            world.append((at["x"] - math.sin(yaw) * side, at["y"] + math.cos(yaw) * side,
                          at["z"] + up * TAG_HALF))  # fmt: skip
            pixels.append(pixel)
    h, w = rgb.shape[:2]
    focal = h / 2 / math.tan(math.radians(fov / 2))
    k = np.array([[focal, 0, w / 2], [0, focal, h / 2], [0, 0, 1]])
    world, pixels = np.array(world, float), np.array(pixels, float)
    _, r, t = cv2.solvePnP(world, pixels, k, None, flags=cv2.SOLVEPNP_SQPNP)
    r, t = cv2.solvePnPRefineLM(world, pixels, k, None, r, t)
    to_world = cv2.Rodrigues(r)[0].T
    lens, ahead = (-to_world @ t).ravel(), to_world[:, 2]
    mx, my, aim = MOUNTS[camera]
    yaw = math.remainder(math.atan2(ahead[1], ahead[0]) - math.radians(aim), math.tau)
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([lens[0] - c * mx + s * my, lens[1] - s * mx - c * my, yaw])


WATCH_PERF = """
import json, mujoco, numpy as np
phases, drawn = [], {"top-down": 0, "feeds": 0, "meshes": 0, "bump": 0}
class Sim(script.Sim):
    def reset(self, *args, **kwargs):
        phases.append([])
        return super().reset(*args, **kwargs)
    def step(self, controls):
        state = super().step(controls)
        phases[-1].append(state.robot_pose[:, :2].copy())
        return state
class TopDownRenderer(script.TopDownRenderer):
    def render(self):
        drawn["top-down"] += 1
        return super().render()
class FeedRenderer(script.FeedRenderer):
    def render_all(self):
        drawn["feeds"] += 1
        images = super().render_all()
        geoms = self._renderer.scene.geoms[: self._renderer.scene.ngeom]
        drawn["meshes"] = sum(g.type == mujoco.mjtGeom.mjGEOM_MESH for g in geoms)
        r, g, b = np.moveaxis(images["rear_left"].astype(int), -1, 0)
        drawn["bump"] = int(((r > 150) & (g > 70) & (g < 150) & (b < 70)).sum())
        return images
put(Sim=Sim, TopDownRenderer=TopDownRenderer, FeedRenderer=FeedRenderer)
assert script.main() == 0
def path(phase):
    return float(np.linalg.norm(np.diff(phase, axis=0), axis=2).sum(axis=0).min())
print("WATCHED", json.dumps(drawn | {"ticks": [len(p) for p in phases],
                                     "path": [path(p) for p in phases if len(p) > 100]}))
"""


def test_step5_perf_runs_at_the_baseline():
    out = run("step5_perf.py", drive=WATCH_PERF)

    watched = json.loads(out.partition("WATCHED ")[2])
    # 20 ticks of warm-up in every phase, then 180; the paced phase is 400 long.
    assert watched["ticks"] == [0, 200, 200, 20, 200, 420]
    assert min(watched["path"]) > 3.0, "all six robots drive in every phase"
    assert watched["meshes"] > 300, "the feeds draw the CAD scene"
    assert watched["bump"] > 30_000, "with the field in it: a BUMP fills 0.15 of the rear left view"
    # 180 ticks at 50 Hz: the top-down view on each, the 24 fps feeds on every second one.
    assert (watched["top-down"], watched["feeds"]) == (180, 90)

    prepared, compiled = figures(out, "asset prep"), figures(out, "MJCF compile (6 robots+504):")
    assert len(prepared) == len(compiled) == 1 and prepared[0] >= 0 < compiled[0] < math.inf
    source, kept, percent = figures(out, "triangles:")
    assert source > 10e6 and kept > 1e6 and percent == pytest.approx(100 * kept / source, abs=0.06)
    nbody, ngeom, ncam = figures(out, "model:")
    assert nbody > 504 and ngeom > 504 and ncam == 5, "504 balls; one top-down view and four feeds"

    (physics,) = figures(out, "physics only (no render):")
    (serial,) = figures(out, "top-down 60fps + 4 feeds@24fps, serial:")
    assert 0 < serial < physics < math.inf
    flat_out, _target = figures(out, "D1 physics flat-out, FULL rendering on:")
    during_d1 = figures(out, "renders during D1:")
    assert 0 < flat_out < math.inf and len(during_d1) == 3
    assert np.isfinite(during_d1).all() and min(during_d1) >= 0

    (wall,) = figures(out, "D2 paced 50 Hz app cadence for")
    assert 7.9 <= wall < math.inf, "400 ticks of 20 ms"
    mean, p95, worst, budget = figures(out, "physics tick cost:")
    assert 0 < mean <= worst and p95 <= worst < math.inf and budget == 20
    assert mean * 0.4 <= wall + 0.1, "400 ticks fit in the time it says they took"
    drawn, shown, *_targets = figures(out, "top-down:")
    assert 0 < shown <= drawn + 1 < math.inf
    front, rear, *_targets = figures(out, "feeds:")
    assert 0 < front < math.inf and 0 < rear < math.inf
    (panels,) = figures(out, "panel recomposes:")
    assert 0 < panels < math.inf
    latency, late, to_screen, step, render, blit = figures(out, "top-down latency:")
    assert 0.1 < latency <= late < 10_000 and render == latency
    assert step == pytest.approx(mean, abs=0.06) and blit == 10, "half a tick until the next blit"
    assert to_screen == pytest.approx(step + render + blit, abs=0.7)


def bumpers(top_down: np.ndarray, low: tuple, high: tuple) -> np.ndarray:
    """Field (x, y) of each square bumper ring of that colour, by x."""
    mask = (cv2.inRange(top_down, np.array(low), np.array(high)) > 0).astype(np.uint8)
    _, _, boxes, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    rings = [(x + w / 2, y + h / 2) for x, y, w, h, _ in boxes[1:] if min(w, h) > 70]
    # 91.05 px per metre: the 16.541 m between the walls are 1506 px of the 1600.
    return np.array(sorted((8.27 + (x - 800) / 91.05, 4.035 - (y - 450) / 91.05)
                           for x, y in rings)).reshape(-1, 2)  # fmt: skip


LABEL = ((200, 185, 50), (255, 245, 110))


def check_step5_shots(out: Path) -> None:
    run("step5_shots.py", out)
    assert files(out) == ["step5_feeds_grid.png", "step5_field_meshes.png",
                          "step5_robot_closeup.png"]  # fmt: skip
    top = picture(out / "step5_field_meshes.png")
    close = picture(out / "step5_robot_closeup.png")
    grid = picture(out / "step5_feeds_grid.png")
    assert (top.shape, close.shape, grid.shape) == ((900, 1600, 3), (600, 1200, 3), (1200, 1600, 3))

    # Where 2.4 s of jostling leaves them, each 0.4 to 0.8 m from where the script put it.
    blue = bumpers(top, (0, 0, 120), (80, 80, 255))
    red = bumpers(top, (150, 0, 0), (255, 60, 60))
    assert blue == pytest.approx(np.array([(5.68, 5.61), (5.75, 1.64), (7.15, 4.76)]), abs=0.2)
    assert red == pytest.approx(np.array([(10.42, 4.22), (10.70, 2.73), (10.79, 6.38)]), abs=0.2)

    # Seen from above, each of the two BUMPs is about 55 by 225 pixels on either side of its HUB.
    orange = cv2.inRange(top, np.array((150, 70, 0)), np.array((255, 160, 70))) > 0
    assert orange[:, :800].sum() > 15_000 and orange[:, 800:].sum() > 15_000

    half = close[60::2, ::2]
    _, _, (x, y), _ = cv2.minMaxLoc(cv2.matchTemplate(top, half, cv2.TM_SQDIFF))
    # Two renders of one scene: now and then the Mac's GPU rounds a few pixels one level apart.
    assert cv2.absdiff(top[y : y + 270, x : x + 600], half).max() <= 2, "the same scene, twice"
    r0 = (800 + (7.15 - 8.27) * 91.05, 450 - (4.76 - 4.035) * 91.05)
    assert (x + 300, y - 30 + 150) == pytest.approx(r0, abs=60), "with robot0 in the middle"

    for k, camera in enumerate(CAMERAS):
        row, column = divmod(k, 2)
        tile = grid[600 * row : 600 * row + 600, 800 * column : 800 * column + 800]
        assert count(tile[:40], *LABEL) > 150, f"no label on {camera}"
        # One distant tag in each: half a metre, 0.3 rad.
        x, y, yaw = robot_seen_from(tile, camera)
        assert (x, y) == pytest.approx((7.15, 4.76), abs=0.5), camera
        assert yaw == pytest.approx(0.13, abs=0.3), camera
    assert count(top[:40], *LABEL) > 150 and count(close[:40], *LABEL) > 150


def check_export_camera_dataset(out: Path) -> None:
    printed = run("export_camera_dataset.py", "--images", 8, "--out", out)
    (dataset,), (archive,) = out.glob("camera_dataset_*"), out.glob("*.zip")
    assert files(dataset) == ["current", "manifest.csv", "proposed"]
    names = sorted(f"{camera}_{capture:05d}.jpg" for camera in CAMERAS for capture in (0, 1))
    assert files(dataset / "current") == files(dataset / "proposed") == names
    assert figures(printed, "DONE")[0] == 16

    head, *rows = (dataset / "manifest.csv").read_text().split()
    assert head == "capture,sim_tick,camera,robot_x,robot_y,robot_yaw"
    rows = [row.split(",") for row in rows]
    assert [(int(r[0]), int(r[1]), r[2]) for r in rows] == [
        (capture, 25 * (capture + 1), camera) for capture in (0, 1) for camera in CAMERAS
    ]
    poses = np.array([[float(v) for v in r[3:]] for r in rows])
    # From (3, 4) it is off to its first waypoint until the HUB stops it.
    assert poses == pytest.approx(np.repeat([(3.398, 3.947, 0), (3.391, 3.925, 0)], 4, 0), abs=0.05)

    for name in names:
        gray = cv2.imread(str(dataset / "current" / name), cv2.IMREAD_UNCHANGED)
        colour = picture(dataset / "proposed" / name)
        assert (gray.shape, colour.shape) == ((1200, 1600), (1200, 1920, 3)), name
        shift = cv2.cvtColor(colour, cv2.COLOR_RGB2GRAY)
        off = {}
        # 66.8 against 66.0 degrees: the wider view shows the same scene 1.5 % smaller.
        for scale in (0.97, 0.985, 1.0):
            m = np.array([[scale, 0, 800 - 960 * scale], [0, scale, 600 - 600 * scale]])
            same = cv2.warpAffine(shift, m, (1600, 1200)).astype(int) - gray
            off[scale] = np.abs(same[100:-100, 100:-100]).mean()
        assert off[0.985] < 0.8 * min(off[0.97], off[1.0]) and off[0.985] < 2, f"{name}: {off}"
    bump = picture(dataset / "proposed" / "front_left_00000.jpg")
    assert count(bump, (150, 70, 0), (255, 150, 70)) > 100_000, "the BUMP beside it is orange"

    for capture in (0, 1):
        name = f"{{}}_{capture:05d}.jpg"
        seen = [robot_seen_from(picture(dataset / folder / name.format(camera)), camera, fov)
                for folder, fov in (("current", FOV), ("proposed", 66.0))
                for camera in ("front_left", "front_right", "rear_right")]  # fmt: skip
        assert np.median(seen, axis=0) == pytest.approx(poses[4 * capture], abs=0.12)

    with zipfile.ZipFile(archive) as z:
        packed = {n: z.read(n) for n in z.namelist()}
    assert packed == {str(p.relative_to(dataset)): p.read_bytes()
                      for p in dataset.rglob("*") if p.is_file()}  # fmt: skip


def check_ball_journey(out: Path) -> None:
    printed = run("sim/ball_journey.py", "--out", out, "--ticks", 230, "--every", 5)
    first = dict(re.findall(r"first (\S+) +at tick (\d+)", printed))
    assert list(first) == ["-", "HOPPERED", "IN_FLIGHT"]
    assert int(first["HOPPERED"]) == pytest.approx(83, abs=5)
    assert int(first["IN_FLIGHT"]) == pytest.approx(203, abs=5)
    assert files(out) == ["ball_journey.gif"]
    assert "(46 frames)" in printed

    gif = PIL.Image.open(out / "ball_journey.gif")
    assert (gif.n_frames, gif.size) == (46, (900, 560))
    frames = {}
    for tick in (0, 100, 195, 200, 210, 215, 220, 225):
        gif.seek(tick // 5)
        frames[tick] = np.array(gif.convert("RGB"))[:530]
    # It starts beside the HUB, which fills the first pictures, and backs out to the depot.
    hub = {t: count(f, (70, 50, 0), (200, 170, 60)) / f[..., 0].size for t, f in frames.items()}
    assert hub[0] > 0.2 and hub[100] < 0.05, hub

    def robot(frame: np.ndarray) -> tuple[float, float]:
        ys, xs = np.nonzero(cv2.inRange(frame, np.array((0, 0, 110)), np.array((60, 60, 255))))
        assert len(xs) > 1000, "the blue bumper is not in the picture"
        return xs.mean(), ys.mean()

    def airborne(frame: np.ndarray) -> list[float]:
        mask = cv2.inRange(frame, np.array((150, 120, 0)), np.array((255, 255, 90)))
        _, _, boxes, centres = cv2.connectedComponentsWithStats(mask)
        return [y for (x, y), box in zip(centres[1:], boxes[1:], strict=True)
                if box[4] > 100 and y < 290 and abs(x - 560) < 100]  # fmt: skip

    for tick in (100, 195, 200, 210, 215, 220, 225):
        assert robot(frames[tick]) == pytest.approx((510, 376), abs=15), "the camera follows it"
    assert airborne(frames[195]) == airborne(frames[200]) == []
    heights = [airborne(frames[tick]) for tick in (210, 215, 220, 225)]
    assert [len(h) for h in heights] == [1, 1, 1, 1], f"one ball above the robot: {heights}"
    assert (np.diff(np.concatenate(heights)) < -20).all(), f"and it climbs: {heights}"

    too_short = run("sim/ball_journey.py", "--out", out, "--ticks", 40, "--every", 20, code=1)
    assert "no ball was ever launched" in too_short


WATCH_RENDERS = """
import time
import numpy as np
import pwrdrive.render.cameras as cameras
render, step = cameras.FeedRenderer.render, script.Sim.step
taken, spent = [], {"camera": [], "physics": []}
def timed(kind, call, *args):
    start = time.perf_counter()
    result = call(*args)
    spent[kind].append((time.perf_counter() - start) * 1e3)
    return result
def watched(self, camera):
    taken.append((camera, timed("camera", render, self, camera)))
    return taken[-1][1]
cameras.FeedRenderer.render = watched
class Sim(script.Sim):
    def step(self, controls):
        return timed("physics", step, self, controls)
put(Sim=Sim)
script.main()
np.savez(OUT, cameras=[c for c, _ in taken], images=np.stack([i for _, i in taken]), **spent)
"""


def check_render_rate(out: Path) -> None:
    taken = out / "taken.npz"
    printed = run("perception/render_rate.py", "--ticks", 5, "--res", "640x480",
                  drive=f"OUT = {str(taken)!r}{WATCH_RENDERS}")  # fmt: skip
    assert "resolution (640, 480), cameras 4, robots 6, fuel 504" in printed
    physics, realtime = figures(printed, "physics tick     median")
    camera, rate = figures(printed, "render per cam   median")
    tick, with_cameras = figures(printed, "tick + 4 cams   median")
    (hours,) = figures(printed, "1 M image-steps at 4 cams:")
    assert min(physics, camera) > 0.1, "ms"
    assert realtime == pytest.approx(20 / physics, rel=0.02)
    assert rate == pytest.approx(1000 / camera, rel=0.02)
    assert tick == pytest.approx(physics + 4 * camera, abs=0.01)
    assert with_cameras == pytest.approx(20 / tick, rel=0.02)
    assert hours == pytest.approx(tick * 1e3 / 3600, rel=0.02)

    pictures = np.load(taken)
    # The five timed ticks come after ten of warm-up.
    assert physics == pytest.approx(np.median(pictures["physics"][10:]), rel=0.05)
    per_camera = pictures["camera"].reshape(-1, 4).mean(axis=1)
    assert camera == pytest.approx(np.median(per_camera[10:]), rel=0.05)
    assert list(pictures["cameras"]) == list(CAMERAS) * (10 + 5)
    images = pictures["images"]
    assert images.shape == (60, 480, 640, 3)
    # This scene has no AprilTags. The HUB, the BUMP and the balls are in the front left view, and
    # every tick of every camera shows something new, for the robots drive.
    front = images[0]
    assert count(front, (70, 50, 0), (200, 170, 60)) > 5000
    assert count(front, (150, 70, 0), (255, 150, 70)) > 5000
    assert count(front, (150, 120, 0), (255, 255, 90)) > 5000
    ticks = images.reshape(15, 4, 480, 640, 3).astype(int)
    change = np.abs(np.diff(ticks, axis=0)).mean(axis=(2, 3, 4))
    assert (change > 0.05).all(), change
    assert (np.abs(ticks[-1] - ticks[0]).mean(axis=(1, 2, 3)) > 1.5).all()


def section(text: str, start: str, end: str = "\n\n") -> str:
    assert text.count(start) == 1, f"{text.count(start)} times {start!r} in:\n{text}"
    return text.partition(start)[2].partition(end)[0]


MATCHES = """
import json, math
record, matched = script.Rec, []
def Rec(*values):
    made = record(*values)
    if math.isfinite(made.pos_err):
        matched.append(made.target)
    return made
put(Rec=Rec)
script.main()
print("TARGETS FOUND", json.dumps(sorted(set(matched))))
"""


def check_robot_detect_eval(out: Path) -> None:
    printed = run("perception/robot_detect_eval.py", "--rollouts", 1, "--seconds", 1)
    assert "rig ar0234_5cam (1920, 1200)  cameras 5" in printed
    assert figures(printed, "n =") == [75, 15, 5], "five targets, fifteen frames, five cameras"
    ranges = section(printed, "BY GROUND-TRUTH RANGE\n")
    counted = [figures(ranges, band)[0] for band in
               ("0.0-1.5 m", "1.5-3.0 m", "3.0-5.0 m", "5.0-8.0 m", "8.0-99.0 m")]  # fmt: skip
    assert counted == [1, 21, 5, 3, 43]
    # The detector finds each target 1.5 to 3 m away within 0.1 m of where the script put it, with
    # the right alliance: one that is drawn anywhere else is a miss of metres.
    _, close, p50, p90, recall, p50_matched, close_matched, alliance, tracked, _ = figures(
        ranges, "1.5-3.0 m")  # fmt: skip
    assert close == recall == close_matched == alliance == 100.0
    assert p50 == p50_matched < 0.12 and p90 < 0.3 and tracked < 0.2

    # The HUBs, the BUMPs and the walls hide most of the others: 22 instead of 41 without them.
    shown = section(printed, "BY GROUND-TRUTH VISIBLE FRACTION (best camera)\n")
    seen = [figures(shown, share)[0] for share in
            ("full  >=0.95", "partial 0.60-0.95", "partial 0.30-0.60", "partial 0.05-0.30",
             "occluded <0.05")]  # fmt: skip
    assert seen == pytest.approx([3, 17, 7, 5, 41], abs=2)

    whole = section(printed, "OVERALL (targets with any band sample in any frustum): n=73\n")
    assert figures(whole, "recall") == pytest.approx([31.5], abs=3)
    assert figures(whole, "alliance ID correct") == [100.0]
    p50, p90 = figures(whole, "position error")
    assert p50 < 0.12 and p90 < 0.35
    detections, *_ = figures(whole, "detections")
    assert detections == pytest.approx(39, abs=3)
    sweep = section(printed, "TRACKER SWEEP on the recorded detection stream", "TRACKER HONESTY")
    rows = np.array([[float(v) for v in line.split()] for line in sweep.splitlines()[2:] if line])
    assert rows[:, :2].tolist() == [[a, g] for a in (1.5, 2.5, 4.0, 6.0) for g in (9.21, 5.99)]
    assert np.isfinite(rows).all() and (rows[:, 2] > 20).all() and (rows[:, 6] < 0.2).all()

    # The first rollout only ever finds blue robots. This one finds r5 too, which is red.
    other = run("perception/robot_detect_eval.py", "--rollouts", 1, "--seconds", 1, "--seed", 19,
                drive=MATCHES)  # fmt: skip
    assert json.loads(other.partition("TARGETS FOUND ")[2]) == [1, 2, 5]
    assert figures(other, "alliance ID correct") == [100.0]


DIAG = """
put(PLACEMENTS=[script.PLACEMENTS[k] for k in (1, 7, 16)])
script.main()
"""


def check_robot_detect_diag(out: Path) -> None:
    printed = run("perception/robot_detect_diag.py", drive=DIAG)
    # 25 degrees to the left at 2 and 3 m, and one inside the field that the script passes over.
    placed, pairs, in_view = figures(printed, "placements")
    assert (placed, pairs, in_view) == (3, 8, 2)
    (rows,), (pixels,), (runs,) = (
        figures(printed, label)
        for label in ("mean row window", "alliance chroma px / frame", "column runs / frame")
    )
    assert rows == pytest.approx(273, abs=3)
    assert pixels == pytest.approx(10446, rel=0.03), "the red bumper as these two views show it"
    assert runs == pytest.approx(448, rel=0.03)
    (fragments,), (gated, rejected), (confident,) = (
        figures(printed, label)
        for label in ("fragments >= min_cols", "survived the gates", "above min_confidence")
    )
    assert fragments == pytest.approx(25, abs=2) and gated + rejected == fragments
    assert 2 <= confident <= gated
    assert figures(printed, "detections near the true bearing:") == [2]
    # One detection per opponent, 0.18 m long at 2 m and 0.27 m short at 3 m.
    bias, _p50, _p90 = figures(printed, "range residual   bias")
    assert bias == pytest.approx(-0.047, abs=0.05)
    assert (_p50, _p90) == pytest.approx((0.223, 0.260), abs=0.05)
    bias, error = figures(printed, "bearing residual bias")
    assert bias == error == pytest.approx(1.0, abs=0.3)


MEASURE = """
build, opponents = script._sim, []
def three_opponents(poses, seed=7):
    if len(poses) == 2:
        opponents.append(poses[1])
        if len(opponents) not in (2, 8, 17):
            raise ValueError("left out of the short pass")
    return build(poses, seed)
put(_sim=three_opponents)
script.fuel_pass()
script.robot_pass()
"""


def check_measure_detectors(out: Path) -> None:
    printed = run("perception/measure_detectors.py", drive=MEASURE)
    fuel, robots = printed.split("robot_detect over ")
    assert figures(fuel, "fuel_detect over") == [16, 800, 53]
    # Half of the balls it reports are within 0.11 m of a real one, seen from four places.
    p50, p90 = figures(fuel, "pos err (m)")
    assert p50 == pytest.approx(0.106, abs=0.02) and p90 == pytest.approx(0.71, abs=0.1)
    assert figures(fuel, "ghost rate (>1 m)") == pytest.approx([3.8], abs=2)
    recall, poses = figures(fuel, "recall <3 m")
    assert recall == pytest.approx(38.4, abs=4) and poses == 2
    balls = [figures(fuel, f"range {band} m") for band in ("0.0-1.5", "1.5-3.0", "3.0-4.5")]
    assert [b[0] for b in balls] == [28, 7, 18]
    assert [b[1] for b in balls] == pytest.approx([0.065, 0.106, 0.561], abs=0.03)

    # Three of the eighteen opponents; the script passes over the one that stands in the field.
    assert robots.startswith("8 rendered 800x600 frames (ov2311_4cam), 2 opponent placements\n")
    assert figures(robots, "raw detections") == [3]
    p50, p90 = figures(robots, "BEST-of-4-cam err to the true opponent (m):")
    assert (p50, p90) == pytest.approx((0.19, 0.21), abs=0.03)
    assert "placements with a detection within 0.5 m: 2/2\n" in robots
    assert "with the opponent inside a frustum: 2/8\n" in robots
    seen = figures(robots, "restricted to those:")
    assert seen[:2] == [p50, p90]
    for part in (fuel, robots):
        cost = figures(part, "detect cost")
        assert 0 < cost[0] <= cost[1] < math.inf


LIGHT_TAGS = """
build, built = script._sim, []
def two_ranges(*args, **kwargs):
    if len(built) == 6:
        raise SystemExit(0)
    built.append(args)
    return build(*args, **kwargs)
put(_sim=two_ranges)
script.tags()
"""
LIGHT_DEPTH = """
import pwrdrive.render.cameras as cameras
cameras.CAMERA_ORDER = ("front_right",)
put(_depth_poses=lambda: [(2.4, 5.5585, 0.0)])
script.depth()
"""


def check_lighting_ab(out: Path) -> None:
    contrast = run("perception/lighting_ab.py", "contrast").splitlines()[1:]
    table = {(mode, float(em)): [float(v) for v in row]
             for mode, em, *row in map(str.split, contrast)}  # fmt: skip
    # Black, white, Michelson contrast, decision margin. Without its emission a tag under the
    # overhead rig is half as bright with the same contrast; the headlight saturates it either way.
    lit, dark = [10.6, 203, 0.90, 119], [4.9, 96, 0.90, 57]
    headlight = [10.4, 199, 0.90, 117]
    near = [2, 4, 0.02, 4]
    assert list(table) == [("headlight", 0.55), ("headlight", 0.0),
                           ("overhead", 0.55), ("overhead", 0.0)]  # fmt: skip
    for row, expected in zip(table.values(), (headlight, headlight, lit, dark), strict=True):
        assert (np.abs(np.array(row) - expected) < near).all(), table

    tags = run("perception/lighting_ab.py", drive=LIGHT_TAGS).splitlines()
    assert "headlight em=0.55" in tags[1] and "overhead em=0.0 " in tags[1]
    # Decision margin, reprojection error and mean brightness at 1.5 and 2 m, tag 20 found by all.
    expected = {1.5: ((120.4, 95.4), (120.4, 69.5), (58.7, 67.2)),
                2.0: ((119.8, 86.6), (120.2, 72.2), (58.6, 70.4))}  # fmt: skip
    assert [float(line.split("|")[0]) for line in tags[3:]] == [1.5, 2.0]
    for line in tags[3:]:
        distance, *cells = line.split("|")
        for cell, (margin, brightness) in zip(cells, expected[float(distance)], strict=True):
            found, m, reprojection, luma = cell.split()
            assert found == "Y" and 0 < float(reprojection) < 0.3, line
            assert float(m) == pytest.approx(margin, abs=3), line
            assert float(luma) == pytest.approx(brightness, abs=2), line

    depth = run("perception/lighting_ab.py", drive=LIGHT_DEPTH)
    modes = [section(depth, "headlight:\n"), section(depth + "\n\n", "overhead:\n")]
    assert modes[0] != modes[1]
    for mode in modes:
        rows = {source: figures(mode, source) for source in ("apriltags", "geometry", "truth16")}
        for source, (absrel, p90, delta1, oracle, passed, views) in rows.items():
            assert absrel == p90 and 0 < absrel < 1 and 0.4 < delta1 <= 1, (source, mode)
            assert 0.15 < oracle < 0.3 and passed <= views == 1, (source, mode)
        # Anchored on the field seen from where the robot really is, the fit is as good as the best.
        assert abs(rows["geometry"][0] - rows["geometry"][3]) < 0.03, mode
        assert rows["truth16"][0] < rows["truth16"][3] + 0.02, mode
        assert rows["apriltags"][4] == 1, "four AprilTags in this view"


SEAM = """
put(RANGES=(2.0, 3.0), SWEEP=(-40, -20, -10, -4, 4, 10, 20, 40))
script.main()
"""


def check_forward_seam(out: Path) -> None:
    printed = run("perception/forward_seam.py", drive=SEAM)
    aims = "front_left=+45.0 front_right=-52.9 rear_left=+135.0 rear_right=+225.0 rear_left_out="
    built = section(printed, f"\nas_built: aims {aims}+202.6\n")
    moved = section(printed, f"\nfifth_fwd: aims {aims}+0.0\n")
    for text, blind, thin, margin, at in ((built, 38, 54, -180, -13), (moved, 31, 48, 13, -26)):
        assert figures(text, "bearings in NO image") == [blind, 360]
        assert figures(text, "bearings under 8 deg from an image edge") == [thin, 360]
        assert figures(text, "worst margin in |bearing|<=30 deg") == [margin, at]

    own_body = section(printed, "EGO SELF-OCCLUSION").splitlines()[2:]
    assert [row.split()[0][:3] for row in own_body] == ["1.5", "2.0", "3.0", "4.0", "6.0"]
    blocked = [len(re.findall("world", row)) for row in own_body]
    assert blocked == [0, 0, 0, 10, 5], "the HUB hides what is behind it, the robot hides nothing"
    assert [len(re.findall(r"\bok\b", row)) for row in own_body] == [11, 11, 11, 1, 6]

    # The wedge ahead that no camera covers as built, and the fifth camera closing it at 2 m.
    sweep = section(printed, "DETECTOR SWEEP", "\n\n\n")
    rows = re.findall(r"r= (\d\.\d)  (\S+)  (\d/8)", sweep)
    assert rows == [("2.0", "##---###", "5/8"), ("3.0", "##---###", "5/8"),
                    ("2.0", "########", "8/8"), ("3.0", "##x--###", "5/8")]  # fmt: skip
    assert re.findall(r"= (\d+/16) = ([\d.]+)%", sweep) == [("10/16", "62.5"), ("13/16", "81.2")]


BAND = """
put(RANGES=(2.5, 5.0), ASPECTS=(0, 60), CAMERAS=("front_left", "rear_left"))
script.main()
"""


def check_sim_band_calibration(out: Path) -> None:
    printed = run("perception/sim_band_calibration.py", drive=BAND)
    rows = [line.split() for line in printed.splitlines()[1:9]]
    assert [len(r) for r in rows] == [9] * 8, f"eight views of the bumper:\n{printed}"
    placed = [(r[0], float(r[1]), int(r[2])) for r in rows]
    assert placed == [(camera, distance, turn) for camera in ("front_left", "rear_left")
                      for distance in (2.5, 5.0) for turn in (0, 60)]  # fmt: skip
    # The bumper covers half as many columns from twice as far.
    columns = [int(r[3]) for r in rows]
    assert columns == pytest.approx([452, 433, 221, 209, 476, 453, 164, 127], abs=12)
    top, bottom, height = (np.array([float(r[k]) for r in rows]) for k in (4, 6, 8))
    # The bumper mesh ends 0.083 m up; near and face-on, other parts stand in front of its edge.
    assert top == pytest.approx([0.107, 0.074, 0.082, 0.081, 0.080, 0.079, 0.081, 0.081], abs=0.005)
    assert bottom == pytest.approx([0.033, 0.036, 0.022, 0.005, 0.009, 0.003, 0.004, 0.005],
                                   abs=0.005)  # fmt: skip
    assert height == pytest.approx(top - bottom, abs=2e-4)
    assert figures(printed, "z_hi =") == pytest.approx([top.mean(), top.std()], abs=2e-4)
    assert figures(printed, "z_lo =") == pytest.approx([bottom.mean(), bottom.std()], abs=2e-4)
    assert figures(printed, "height =")[0] == pytest.approx((top - bottom).mean(), abs=2e-4)


# (distance ahead of the camera, to its left, height or None to leave it on the floor), and the
# share of the picture that the blocker then hides.
LADDER = {
    (2.0, 0.0, None): 0.044,
    (1.0, 0.0, None): 0.122,
    (0.4, 0.0, None): 0.347,
    (1.2, 0.35, None): 0.085,
    (1.2, -0.35, None): 0.088,
    (0.5, 0.0, 0.70): 1.0,
}


def check_ladder(out: Path, script: str, *more: str) -> tuple[str, dict]:
    drive = f"put(OUT=Path({str(out)!r}), RUNGS={list(LADDER)!r})\nscript.main()\n"
    printed = run(script, drive=drive)
    results = json.loads((out / "results.json").read_text())
    pictures = [f"bucket_{share:03d}.png" for share in (0, 10, 25, 100)]
    assert files(out) == sorted([*pictures, "results.json", *more])
    assert {Path(p).name for p in results["png_paths"].values()} == {*pictures, *more}

    lens, ahead = (np.array(results["meta"][k]) for k in ("cam_pos", "cam_fwd_xy"))
    # The front left camera of a robot on (6.0, 2.5) that faces 120 degrees looks along 165.
    assert lens == pytest.approx((5.679, 2.409, 0.473), abs=0.01)
    assert ahead == pytest.approx((math.cos(math.radians(165)), math.sin(math.radians(165))),
                                  abs=0.01)  # fmt: skip
    baseline, *rungs = results["records"]
    assert baseline["occ_frac"] == 0 and baseline["kind"] == "baseline"
    assert [(r["dist_m"], r["lat_m"], r["z"]) for r in rungs] == list(LADDER)
    assert [r["kind"] for r in rungs] == ["natural"] * 5 + ["tall"]
    left = np.array([-ahead[1], ahead[0]])
    for rung, (distance, side, _) in zip(rungs, LADDER, strict=True):
        offset = np.array(rung["blocker_xy"]) - lens[:2]
        assert (offset @ ahead, offset @ left) == pytest.approx((distance, side), abs=0.002)
    assert [r["occ_frac"] for r in rungs] == pytest.approx(list(LADDER.values()), abs=0.01)

    hidden = {}
    for name in pictures:
        panels = picture(out / name)
        assert panels.shape == (600, 4 * 800, 3)
        view, _, _, marked = (p[30:].astype(int) for p in np.split(panels, 4, axis=1))
        # The last panel is the view at 60 % with red over what the blocker hides.
        hidden[name] = marked[..., 0] - 0.6 * view[..., 0] > 60
    shares = [h.mean() for h in hidden.values()]
    if script.endswith("e2_occlusion.py"):
        assert shares == pytest.approx([0, 0.092, 0.365, 1.0], abs=0.02)
    column = np.nonzero(hidden["bucket_010.png"])[1].mean()
    assert column > 480, "the blocker of this picture stands 0.35 m to the right"
    red = [count(picture(out / name)[30:, :800], (120, 0, 0), (255, 60, 60))
           for name in ("bucket_000.png", "bucket_010.png")]  # fmt: skip
    assert red[1] > red[0] + 4000, "and it has a red bumper"
    return printed, results


def check_e2_occlusion(out: Path) -> None:
    printed, results = check_ladder(out, "depth_exp/e2_occlusion.py")
    baseline, *rungs = results["records"]
    assert [r["n_tags"] for r in results["records"]] == [4, 4, 4, 4, 4, 4, 0]
    assert [r["gate_ok"] for r in rungs] == [True] * 5 + [False]
    # A fit on four tags is a tenth to a fifth off over the whole picture with nothing in the way.
    assert 0.08 < baseline["oracle_whole_absrel"] < baseline["anchor_whole_absrel"] < 0.2
    assert results["baseline"]["n_tags"] == 4 and results["baseline"]["gate_ok"] is True
    assert results["baseline"]["whole_absrel"] == baseline["anchor_whole_absrel"]
    for rung in rungs[:5]:
        # What the blocker covers is worse than the rest of the same picture.
        assert 0 < rung["anchor_clean_absrel"] < rung["anchor_occ_absrel"] < 2
        assert rung["anchor_occ_n"] == pytest.approx(rung["occ_frac"] * 480_000, rel=0.02)
        assert rung["anchor_occ_n"] + rung["anchor_clean_n"] == rung["anchor_whole_n"]
    found = results["analysis"]
    assert found["first_occ_frac_zero_tag"] == rungs[-1]["occ_frac"]
    assert [f["rung"] for f in found["full_block_signature"]] == ["d0.5_lat0.0_z0.7"]
    curve = [c["occ_frac"] for c in found["clean_survival_curve"]]
    assert curve == sorted(r["occ_frac"] for r in rungs)
    for verdicts in found["gate_roc"].values():
        assert sum(verdicts.values()) == 6 and verdicts["no_depth_rejected"] == 1
    bad = [r["rung"] for r in rungs[:5] if r["anchor_whole_near_absrel"] > 0.3]
    assert [d["rung"] for d in found["gate_missed_bad_frames"]] == bad == ["d0.4_lat0.0_zNone"]
    assert "baseline_tags=4" in printed


# Three of five anchors lie on the blocker in the lower left corner, and two of those are outliers.
ANCHORS = """
import json
import numpy as np
blocker = np.zeros((600, 800), bool)
blocker[500:, :100] = True
anchors = np.array([(50, 550), (60, 560), (70, 570), (550, 50), (400, 300)], float)
fits = np.array([False, True, False, True, True])
print(json.dumps(script.geo_spatial(anchors, fits, blocker)))
"""


def check_e5_occlusion(out: Path) -> None:
    printed, results = check_ladder(out, "depth_exp/e5_occlusion.py", "coplanar_danger_pose.png")
    assert "est_pose=(6.0, 2.5, 2.094)" in printed
    baseline, *rungs = results["records"]
    assert [r["tag_n_tags"] for r in results["records"]] == [4, 4, 4, 4, 4, 4, 0]
    # Anchors on the field geometry from the true pose fit as well as the best affine there is.
    assert baseline["geo_n_anchors"] == 200 and baseline["geo_gate_ok"] is True
    assert 0.05 < baseline["geo_whole_absrel"] < baseline["tag_whole_absrel"] < 0.2
    assert baseline["geo_disagree_frac"] < 0.05 and baseline["geo_frac_anchors_on_occ"] == 0
    for rung in rungs:
        # The anchors are spread over the picture, so they meet the blocker about as it does.
        assert rung["geo_n_anchors"] == 200
        assert rung["geo_frac_anchors_on_occ"] == pytest.approx(rung["occ_frac"], abs=0.12)
        assert rung["geo_outlier_fraction"] == pytest.approx(
            1 - rung["geo_n_inliers"] / 200, abs=1e-9)  # fmt: skip
    five = json.loads(run("depth_exp/e5_occlusion.py", drive=ANCHORS))
    assert five == pytest.approx(
        {"n_outliers": 2, "frac_anchors_on_occ": 3 / 5, "outlier_precision": 1,
         "outlier_recall": 2 / 3, "inlier_on_occ_frac": 1 / 3})  # fmt: skip
    unhurt = picture(out / "bucket_000.png")[:, 2400:]
    assert robot_seen_from(unhurt, "front_left") == pytest.approx((6.0, 2.5, 2.094), abs=0.05)

    found = results["analysis"]
    survived = [s["occ_frac"] for s in found["clean_survival"]]
    assert survived == sorted(r["occ_frac"] for r in rungs)
    assert [f["rung"] for f in found["near_full_block"]] == ["d0.5_lat0.0_z0.7"]
    coplanar = found["coplanar_danger_pose"]
    assert coplanar["pose"] == pytest.approx((8.25, 1.6, 2.356), abs=1e-6)
    away = picture(out / "coplanar_danger_pose.png")[:, 2400:]
    assert robot_seen_from(away, "front_left") == pytest.approx((8.25, 1.6, 2.356), abs=0.06)
    # Three tags at one depth give a scale far off the true one and still pass the gate.
    assert coplanar["tag"]["n_tags"] == 3 and coplanar["tag"]["gate_ok"] is True
    assert not 0.7 < coplanar["tag"]["scale_ratio_vs_oracle"] < 1.4
    assert coplanar["geo"]["scale_ratio_vs_oracle"] == pytest.approx(1, abs=0.1)
    assert coplanar["geo"]["whole_absrel"] < 0.12 < coplanar["tag"]["whole_absrel"]


# Part B repeats inferences to average their time; a few of each are enough to see it work.
MULTICAM = """
b1, b2, b3 = script.b1_round_robin, script.b2_two_instances, script.b3_end_to_end
put(OUT=OUT, FRAMES_NPZ=OUT / "frames.npz", POSES=script.POSES[:2],
    b1_round_robin=lambda records, est, n_frames: b1(records, est, 4),
    b2_two_instances=lambda records, n_frames: b2(records, 2),
    b3_end_to_end=lambda scene, est, n_rounds: b3(scene, est, 2))
script.main()
"""


def check_e4_multicam(out: Path) -> None:
    run("depth_exp/e4_multicam.py", drive=f"OUT = Path({str(out)!r}){MULTICAM}")
    assert files(out) == ["frames.npz", "mosaic_clean.png", "mosaic_occluded.png", "results.json"]
    poses = [(1.914, 4.423, 0.572), (1.573, 6.535, 1.329)]
    frames = np.load(out / "frames.npz")
    assert int(frames["n"]) == 8
    assert [str(frames[f"{i}_cam"]) for i in range(8)] == [*CAMERAS, *CAMERAS]
    placed = np.array([frames[f"{i}_pose"] for i in range(8)])
    assert placed == pytest.approx(np.repeat(poses, 4, axis=0), abs=1e-6)
    for i, camera, pose in ((1, "front_right", poses[0]), (7, "rear_right", poses[1])):
        assert robot_seen_from(frames[f"{i}_rgb"], camera) == pytest.approx(pose, abs=0.05)

    results = json.loads((out / "results.json").read_text())
    rows = results["part_a_per_frame"]
    assert [(r["pose_idx"], r["cam"]) for r in rows] == [(p, c) for p in (0, 1) for c in CAMERAS]
    assert [r["n_tags"] for r in rows] == [1, 3, 0, 0, 0, 1, 0, 4]
    covered = [np.isfinite(frames[f"{i}_depth"]).mean() for i in range(8)]
    assert covered == pytest.approx([0.521, 0.705, 1, 0.704, 0.702, 0.563, 1, 0.674], abs=0.01)
    assert [r["geom_frac"] for r in rows] == pytest.approx(covered, abs=1e-6)
    for r in rows:
        if r["cam"] != "rear_left":  # its own arm fills a fifth of that view
            assert 0.03 < r["oracle_absrel"] < 0.3 and r["oracle_scale"] > 0, r
        assert r["apr_align_ok"] is (r["n_tags"] > 0), r
        assert np.isfinite(r["apr_absrel"]) == r["apr_align_ok"], r
    summary = results["part_a_summary"]["per_cam"]
    assert {c: (s["n_frames"], s["n_tags_total"]) for c, s in summary.items()} == {
        "front_left": (2, 1), "front_right": (2, 4), "rear_left": (2, 0), "rear_right": (2, 4),
    }  # fmt: skip

    b1, b2, b3 = (results[f"part_{part}"] for part in
                  ("b1_round_robin_one_instance", "b2_two_instances", "b3_end_to_end"))  # fmt: skip
    for part in (b1, b2, b3):
        rates = [v for k, v in part.items() if k != "rss_mb_delta_second_instance"]
        assert np.isfinite(rates).all() and min(rates) > 0, part
    assert (b1["n_frames"], b2["n_frames_per_thread"], b3["n_frames"]) == (4, 2, 8)
    assert b1["throughput_fps_total"] == pytest.approx(4 / b1["wall_s"])
    assert b1["hz_per_camera"] == pytest.approx(1 / b1["wall_s"])
    assert 0.9 * b1["wall_s"] * 1e3 < 4 * b1["mean_ms"] <= b1["wall_s"] * 1e3
    assert b2["concurrent_throughput_fps"] == pytest.approx(4 / b2["concurrent_wall_s"])
    assert b2["parallel_speedup_vs_sequential"] == pytest.approx(
        2 * b2["sequential_one_thread_wall_s_for_n"] / b2["concurrent_wall_s"])  # fmt: skip
    stages = sum(b3[f"{stage}_mean_ms"] for stage in ("grab", "predict", "anchor_fit"))
    assert b3["total_mean_ms"] == pytest.approx(stages, rel=1e-3)
    assert b3["hz_per_camera_e2e"] == pytest.approx(2 / b3["wall_s"])

    clean, blocked = (picture(out / f"mosaic_{n}.png") for n in ("clean", "occluded"))
    assert clean.shape == blocked.shape == (28 + 4 * 600, 3 * 800, 3)
    for row, camera in enumerate(CAMERAS):
        # The clean mosaic is taken from the pose with the most anchors: the first.
        views = [m[28 + 600 * row + 30:28 + 600 * (row + 1), :800].astype(int)
                 for m in (clean, blocked)]  # fmt: skip
        apart = [np.abs(views[0] - frames[f"{4 * p + row}_rgb"][30:]).mean() for p in (0, 1)]
        assert apart[0] < 4 < apart[1], f"{camera}: {apart}"
        # In the other one a robot stands 1.1 m in front of every camera: its green turret.
        r, g, b = np.moveaxis(views[1], -1, 0)
        turret = (g > 1.6 * r) & (g > 1.6 * b) & (g > 25) & (g < 120)
        assert turret.sum() > 3000, camera
        assert np.median(np.nonzero(turret)[1]) == pytest.approx(400, abs=80), camera


def check_depth_smoke(out: Path) -> None:
    printed = run("depth_smoke.py", CLAUDE_JOB_DIR=str(out))
    tags = "{'front_left': 1, 'front_right': 4, 'rear_left': 0, 'rear_right': 2}"
    assert f"tags per camera: {tags}" in printed
    assert "selected camera: front_right (robot_pose=(2.4, 5.5585, " in printed
    latency, found = figures(printed, "inference latency:")
    assert 0 < latency < math.inf and found == 4
    # AprilTag corners, sixteen true depths, and the best fit there is.
    assert figures(printed, "anchors") == [16, 16]
    scales, absrel, delta1 = (figures(printed, k) for k in ("scale (s)", "absrel", "delta1"))
    assert np.isfinite([*figures(printed, "shift (t)"), *figures(printed, "rmse (m)")]).all()
    assert scales == pytest.approx([0.19] * 3, abs=0.02)
    assert absrel == pytest.approx([0.295, 0.14, 0.15], abs=0.05)
    assert delta1 == pytest.approx([0.81, 0.905, 0.89], abs=0.05)
    assert figures(printed, "condition") == pytest.approx([0.0497, 0.289], abs=0.003)
    assert printed.count("align.ok                    True          True") == 1
    assert printed.count("gate.ok                     True         False") == 1
    _, measured = figures(printed, "n_valid")
    assert measured == pytest.approx(347_700, rel=0.01)

    assert files(out) == ["tmp"] and files(out / "tmp") == ["depth_smoke.png"]
    panels = picture(out / "tmp" / "depth_smoke.png")
    assert panels.shape == (600, 3 * 800, 3)
    view, predicted, truth = np.split(panels, 3, axis=1)
    assert robot_seen_from(view, "front_right") == pytest.approx((2.4, 5.5585, 0), abs=0.03)
    # Black in the true depth is where nothing is: the sky, which the network cannot leave out.
    black = [count(p[30:], (0, 0, 0), (0, 0, 0)) / p[30:, :, 0].size for p in (truth, predicted)]
    assert black[0] == pytest.approx((480_000 - measured - 30 * 800) / (570 * 800), abs=0.02)
    assert black[1] == 0


CHECKS: dict[str, Callable[[Path], None]] = {
    "step5_shots": check_step5_shots,
    "export_camera_dataset": check_export_camera_dataset,
    "ball_journey": check_ball_journey,
    "render_rate": check_render_rate,
    "robot_detect_eval": check_robot_detect_eval,
    "robot_detect_diag": check_robot_detect_diag,
    "lighting_ab": check_lighting_ab,
    "measure_detectors": check_measure_detectors,
    "forward_seam": check_forward_seam,
    "sim_band_calibration": check_sim_band_calibration,
    "e2_occlusion": check_e2_occlusion,
    "e4_multicam": check_e4_multicam,
    "e5_occlusion": check_e5_occlusion,
    "depth_smoke": check_depth_smoke,
}


@pytest.mark.parametrize("script", CHECKS)
def test_scripts_that_build_a_cad_sim_run_at_the_baseline(script, tmp_path):
    CHECKS[script](tmp_path)
