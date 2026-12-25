"""REPLAY mode — scrub a recorded session (DESIGN §5/§6, ``pwrdrive replay <file>``).

Re-renders the top-down view + HUD **from recorded state** (DESIGN §5): each recorded
tick's robot/fuel poses are written into a *display* ``MjData`` and realized with
``mj_forward`` — no stepping, no dynamics. Because the top-down / feed renderers read the
same live ``MjData`` in live and replay modes, camera panels work in replay too.

Deterministic: the same file always yields the same frames (``frame_hash`` proves it in
the tests) — replay is pure state playback of the recorded ``fuel_pos`` / ``robot_*``.

Controls:
    SPACE       play / pause
    LEFT/RIGHT  step one tick back / forward
    UP/DOWN     jump +/- 1 second (50 ticks)
    HOME/END    first / last tick
    [ / ]       speed 0.25x .. 4x (halve / double)
    C           toggle camera-feed side panel (if the session's config has meshes)
    ESC         quit

The timeline bar along the bottom is colored by period/shift (from the recorded MATCH
block) with a playhead marker.

This lives in ``app/`` (display code). Imports render + record + core; never imported by
core (dependency rule, DESIGN §2).
"""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

from pwrdrive.core.sim import Sim
from pwrdrive.record.reader import SessionReader

# Period code -> RGB for the timeline bar (mirrors the HUD period palette).
_PERIOD_BAR = {
    -1: (70, 70, 78),  # pre/post
    0: (70, 110, 200),  # AUTO — blue
    1: (150, 150, 160),  # TRANSITION — gray
    2: (70, 180, 110),  # SHIFT 1 — green
    3: (110, 190, 90),  # SHIFT 2
    4: (170, 190, 70),  # SHIFT 3
    5: (200, 170, 60),  # SHIFT 4
    6: (210, 100, 60),  # ENDGAME — orange/red
}
_SPEEDS = (0.25, 0.5, 1.0, 2.0, 4.0)
_QUAT_IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])


class ReplayScene:
    """Realizes a recorded ``State`` into a display ``MjData`` for re-rendering.

    Owns a headless ``Sim`` purely for its compiled model + address helpers (it never
    steps). ``apply(state)`` writes the recorded robot + fuel poses into ``sim._data`` and
    calls ``mj_forward`` so any renderer reading that ``MjData`` draws the recorded frame.
    """

    def __init__(self, reader: SessionReader):
        self._reader = reader
        config = reader.rebuild_config()
        if config.num_robots != reader.num_robots or config.fuel.pool_size != reader.pool_size:
            raise ValueError("session header config disagrees with its recorded shapes")
        # Display sim: primitive-visual path (visual=None) is enough for the top-down view;
        # replay never steps physics, so contacts/RNG are irrelevant here.
        self._sim = Sim(config)
        self._sim.reset(config.seed)  # baseline qpos/model mutations; poses overwritten below.
        self._data = self._sim._data  # noqa: SLF001 (app is a core consumer)
        self._model = self._sim.model
        self._n = config.num_robots
        self._pool = config.fuel.pool_size

        # Cache robot free-joint qpos addresses (same lookup the Sim uses).
        self._robot_qadr = [
            int(self._model.jnt_qposadr[mujoco.mj_name2id(
                self._model, mujoco.mjtObj.mjOBJ_JOINT, f"robot{i}_free")])
            for i in range(self._n)
        ]
        # Fuel qpos block base (contiguous — FuelSystem guarantees this).
        jid0 = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_JOINT, "fuel0_free")
        self._fuel_q0 = int(self._model.jnt_qposadr[jid0])

    @property
    def sim(self) -> Sim:
        return self._sim

    def apply(self, state) -> None:
        """Write a recorded ``State`` into the display MjData and realize it (mj_forward).

        Robots use the recorded full quaternion (``robot_quat``) so orientation is exact;
        fuel uses the recorded position with identity orientation (spheres — orientation is
        visually irrelevant and not recorded). Velocities are zeroed (no dynamics)."""
        qpos = self._data.qpos
        qpos_full = np.zeros_like(qpos)
        qpos_full[:] = qpos  # start from current, overwrite the free joints we own.
        for i in range(self._n):
            a = self._robot_qadr[i]
            qpos_full[a : a + 3] = [
                state.robot_pose[i, 0],
                state.robot_pose[i, 1],
                state.robot_z[i],
            ]
            qpos_full[a + 3 : a + 7] = state.robot_quat[i]
        # Fuel positions (contiguous 7-wide free joints).
        for b in range(self._pool):
            a = self._fuel_q0 + 7 * b
            qpos_full[a : a + 3] = state.fuel_pos[b]
            qpos_full[a + 3 : a + 7] = _QUAT_IDENTITY
        self._data.qpos[:] = qpos_full
        self._data.qvel[:] = 0.0
        mujoco.mj_forward(self._model, self._data)


def _timeline_colors(reader: SessionReader, width: int) -> np.ndarray:
    """(width, 3) uint8 strip colored by the recorded period at each pixel column.

    Samples one tick per pixel column across the whole session so the bar reflects the
    period/shift progression without loading every row into memory."""
    strip = np.zeros((width, 3), dtype=np.uint8)
    nt = max(reader.num_ticks, 1)
    for x in range(width):
        tick = min(int(x / width * nt), nt - 1)
        period = int(reader.state_at(tick).match.period)
        strip[x] = _PERIOD_BAR.get(period, _PERIOD_BAR[-1])
    return strip


def _timeline_bar(strip: np.ndarray):
    """The period-colored strip as a pygame ``Surface`` of the bar's height."""
    import pygame

    bar_h = 14
    return pygame.surfarray.make_surface(np.repeat(strip[:, np.newaxis], bar_h, axis=1))


def _draw_timeline(frame, bar, playhead: float) -> None:
    """Blit the timeline bar + playhead onto the bottom of a pygame ``Surface``."""
    w, h = frame.get_size()
    y0 = h - bar.get_height()
    frame.blit(bar, (0, y0))
    # Playhead: a white vertical line.
    px = int(np.clip(playhead, 0.0, 1.0) * (w - 1))
    left, right = max(0, px - 1), min(w, px + 2)
    frame.fill((255, 255, 255), (left, y0 - 4, right - left, h - y0 + 4))


def run_replay(path: str | Path, *, headless_probe: int | None = None) -> int:
    """Open a recorded session and scrub it interactively (DESIGN §6 deliverable 4).

    ``headless_probe`` (test hook): if set, render that many frames without a window and
    return 0 — lets CI exercise the render path with no display.
    """
    reader = SessionReader(path)
    scene = ReplayScene(reader)

    from pwrdrive.render.hud import HudRenderer
    from pwrdrive.render.topdown import TopDownRenderer

    renderer = TopDownRenderer(scene.sim)
    hud = HudRenderer()
    alliance_names = scene.sim.robot_alliance_names
    nt = max(reader.num_ticks, 1)

    def render_tick(tick: int):
        state = reader.state_at(tick)
        scene.apply(state)
        return hud.render_surface(renderer.render(), state, alliance_names)

    # Headless probe: render a few frames deterministically and return (no window).
    if headless_probe is not None:
        for k in range(headless_probe):
            render_tick(min(k, nt - 1))
        renderer.close()
        return 0

    import pygame

    pygame.init()
    bar = _timeline_bar(_timeline_colors(reader, renderer.width))
    screen = pygame.display.set_mode((renderer.width, renderer.height))
    pygame.display.set_caption(f"PWRDrive REPLAY — {Path(path).name}")
    clock = pygame.time.Clock()
    hint_font = pygame.font.SysFont("monospace", 15)

    tick = 0
    playing = False
    speed_i = _SPEEDS.index(1.0)
    frac = 0.0  # sub-tick accumulator for fractional-speed playback.

    shown = None
    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_SPACE:
                    playing = not playing
                elif event.key == pygame.K_LEFT:
                    tick = max(0, tick - 1)
                    playing = False
                elif event.key == pygame.K_RIGHT:
                    tick = min(nt - 1, tick + 1)
                    playing = False
                elif event.key == pygame.K_UP:
                    tick = min(nt - 1, tick + 50)
                elif event.key == pygame.K_DOWN:
                    tick = max(0, tick - 50)
                elif event.key == pygame.K_HOME:
                    tick = 0
                elif event.key == pygame.K_END:
                    tick = nt - 1
                elif event.key == pygame.K_RIGHTBRACKET:
                    speed_i = min(len(_SPEEDS) - 1, speed_i + 1)
                elif event.key == pygame.K_LEFTBRACKET:
                    speed_i = max(0, speed_i - 1)
            elif pygame.WINDOWSHOWN <= event.type <= pygame.WINDOWDISPLAYCHANGED:
                shown = None

        if playing:
            frac += _SPEEDS[speed_i]
            advance = int(frac)
            frac -= advance
            tick += advance
            if tick >= nt - 1:
                tick = nt - 1
                playing = False

        if shown != (tick, playing, speed_i):
            shown = (tick, playing, speed_i)
            screen.blit(render_tick(tick), (0, 0))
            _draw_timeline(screen, bar, tick / max(nt - 1, 1))
            state = "PLAY" if playing else "PAUSE"
            hint = (
                f"[{state} {_SPEEDS[speed_i]:g}x]  tick {tick}/{nt - 1}  "
                "SPACE play  <-/-> step  up/dn +-1s  Home/End  [ ] speed  ESC quit"
            )
            screen.blit(hint_font.render(hint, True, (220, 220, 220)), (12, 8))
            pygame.display.flip()
        clock.tick(60)

    renderer.close()
    pygame.quit()
    return 0
