"""Drive the robot with the flightstick (`pwrdrive run --flightstick`).

    uv run python -m pwrdrive.control.flightstick    # live axes and buttons, no simulator
"""

from __future__ import annotations

import argparse
import time
from collections import deque
from collections.abc import Sequence

from pwrdrive.config.models import RobotParams
from pwrdrive.control.source import ControlSource, RobotCommand
from pwrdrive.control.stick import (
    AXES,
    BUTTONS,
    STALE_S,
    Binding,
    Hid,
    HidApi,
    Sample,
    Stick,
    StickReader,
    deadband,
    ns,
)
from pwrdrive.trim_wheel import TrimDecoder

DEBOUNCE_S = 0.03
SHOW_S = 0.2
SHOW_STILL_S = 2.0
PRESSES_KEPT = 64

# 0-based, as in PWRUPCore's `FlightStick.ButtonEnum`.
BUTTON_NAMES = (
    "A", "B", "X", "Y", "B5", "B6", "B7", "B8", "LEFTSLIDERUP", "LEFTSLIDERDOWN",
    "RIGHTSLIDERUP", "RIGHTSLIDERDOWN", "MYSTERYBUTTON", "MYSTERYBUTTON2", "SCROLLPRESS",
    "B16", "B17", "TRIGGER", "B19", "XBOX", "SCREENSHARE", "UPLOAD",
)  # fmt: skip
INTAKE = BUTTON_NAMES.index("TRIGGER")
WHEEL = BUTTON_NAMES.index("SCROLLPRESS")
EXTAKE = BUTTON_NAMES.index("B17")
STOW = BUTTON_NAMES.index("Y")
SHOOT = BUTTON_NAMES.index("A")
ACTIONS = {
    INTAKE: "intake while held",
    EXTAKE: "extake / unclog while held",
    STOW: "stow the intake while held",
    SHOOT: "fire while held, with the intake: at our hub from our zone, else a pass to our side; "
    "let go: it shoots what is inside and stops",
}


WHEEL_LINES = (
    "  trim wheel     two presses: self-driving on; one press: off; moving the stick takes over",
    "                 roll: stance, up = defense (shown only, changes nothing in this build)",
)


def button_name(button: int) -> str:
    return BUTTON_NAMES[button] if button < len(BUTTON_NAMES) else "unnamed"


def control_map_lines(red: bool = False, fsd: bool = False) -> list[str]:
    convention = (
        [
            "  RED alliance: push = -x, left on the top-down view, as on the real robot. The",
            "  keyboard stays blue-origin (W = +x), so directions flip when the stick takes over.",
        ]
        if red
        else ["  BLUE alliance: push = +x, right on the top-down view, the same as W."]
    )
    return [
        "flightstick:",
        "  push / pull    drive away from / toward your alliance wall (field-relative)",
        "  left / right   drive left / right as seen from your alliance wall",
        "  twist          rotate",
        *convention,
        *(f"  {button_name(b):<14} {action}" for b, action in ACTIONS.items()),
        *(WHEEL_LINES if fsd else ()),
    ]


class Buttons:
    """A button is held while the newest report has it down, and until `DEBOUNCE_S` after the
    last report that had. A tap that falls between two sim ticks still counts."""

    def __init__(self) -> None:
        self._down: dict[int, int] = {}
        self._newest = 0

    def catch_up(self, reports: Sequence[Sample | None], now: int) -> None:
        """Follow only the reports that can still change `held(now)`: while the source is not
        polled, thousands pile up."""
        settled = (
            i
            for i, s in enumerate(reversed(reports), 1)
            if s is None or now - s.t >= ns(DEBOUNCE_S)
        )
        for s in reports[-next(settled, len(reports)) :]:
            self.follow(s)

    def follow(self, s: Sample | None) -> None:
        self._newest = s.buttons if s else 0
        if s is None:
            self._down.clear()
            return
        for b in range(BUTTONS):
            if s.buttons >> b & 1:
                self._down[b] = s.t

    def held(self, now: int) -> set[int]:
        return {
            b for b, t in self._down.items() if self._newest >> b & 1 or now - t < ns(DEBOUNCE_S)
        }


class FlightstickSource:
    """The stick as a `ControlSource`, shaped as `dash_sim --stick` shapes it: a 5% per-axis
    deadband rescaled to full deflection, no expo, times the robot's per-axis envelope.

    `fallback` drives until the stick's first report. From then on the stick has the robot: with
    no report for `STALE_S` the command is all zero until reports come again."""

    def __init__(
        self,
        robot_params: RobotParams,
        reader: StickReader,
        *,
        red: bool = False,
        fallback: ControlSource | None = None,
    ):
        self._rp = robot_params
        self._reader = reader
        # The robot negates both translation axes on red (`SwerveMoveTeleop`).
        self._binding = Binding(flip_forward=red, flip_strafe=red)
        self._fallback = fallback
        self._buttons = Buttons()
        self._newest: Sample | None = None
        self._wheel = TrimDecoder()
        self._presses: deque[int | None] = deque(maxlen=PRESSES_KEPT)
        self._notches = 0

    def presses(self) -> list[int | None]:
        """When the trim wheel was pressed since the last call, None for each break in the
        reports, up to the last poll."""
        out = list(self._presses)
        self._presses.clear()
        return out

    def notches(self) -> int:
        """Detents the trim wheel rolled since the last call, DOWN positive, up to the last
        poll."""
        out, self._notches = self._notches, 0
        return out

    def _fresh(self, s: Sample | None) -> bool:
        return s is not None and self._reader.clock() - s.t <= ns(STALE_S)

    @property
    def lost(self) -> bool:
        return self._reader.reports > 0 and not self._fresh(self._reader.latest())

    @property
    def label(self) -> str:
        if self._reader.reports == 0:
            return "keyboard (no flightstick)" if self._fallback else "no flightstick"
        return "FLIGHTSTICK LOST" if self.lost else "flightstick"

    @property
    def on_fallback(self) -> bool:
        return self._reader.reports == 0

    def raw(self) -> Stick:
        """The deflections before the deadband, centred when the stick is lost."""
        s = self._newest
        return self._binding.stick(s) if self._fresh(s) else Stick(0.0, 0.0, 0.0)

    def poll(self) -> RobotCommand:
        if self._reader.reports == 0:
            return self._fallback.poll() if self._fallback else RobotCommand()
        reports, now = self._reader.take(), self._reader.clock()
        self._buttons.catch_up(reports, now)
        presses, notches = self._wheel.follow(reports)
        self._presses += presses
        self._notches += notches
        if reports:
            self._newest = reports[-1]
        s = self._newest
        if s is None or not self._fresh(s):
            return RobotCommand()
        stick, held = self._binding.stick(s), self._buttons.held(now)
        return RobotCommand(
            vx=deadband(stick.x) * self._rp.max_vel,
            vy=deadband(stick.y) * self._rp.max_vel,
            omega=deadband(stick.r) * self._rp.max_omega,
            intake_active=INTAKE in held,
            extake=EXTAKE in held,
            shoot=SHOOT in held,
            stow=STOW in held,
        )


def watch(hid: Hid, seconds: float) -> None:
    """Print the live axes, what they command on blue, and every press and release."""
    reader = StickReader(hid).start()
    binding, params, buttons = Binding(), RobotParams(), Buttons()
    wheel, rolled = TrimDecoder(), 0
    held: set[int] = set()
    shown, shown_at = "", -SHOW_STILL_S
    end = time.monotonic() + seconds
    try:
        while (now := time.monotonic()) < end:
            time.sleep(0.01)
            for s in reader.take():
                presses, notches = wheel.follow([s])
                if any(t is not None for t in presses):
                    print(f"  button {WHEEL:2d} {button_name(WHEEL):<15} PRESSED", flush=True)
                if notches:
                    rolled += notches
                    print(f"  trim wheel {'DOWN' if notches > 0 else 'UP'} {abs(notches)}, "
                          f"{rolled:+d} detents in all", flush=True)  # fmt: skip
                buttons.follow(s)
                before, held = held, buttons.held(s.t) - {WHEEL} if s else set()
                for b in sorted(before ^ held):
                    edge = "PRESSED " if b in held else "released"
                    print(f"  button {b:2d} {button_name(b):<15} {edge} "
                          f"{ACTIONS.get(b, 'does nothing')}", flush=True)  # fmt: skip
            s = reader.latest()
            if s is None or now - shown_at < SHOW_S:
                continue
            k = binding.stick(s)
            line = (
                "axes " + " ".join(f"{s.axes[i]:+.2f}" for i in range(AXES))
                + f" | forward {deadband(k.x) * params.max_vel:+.2f} m/s"
                + f"  left {deadband(k.y) * params.max_vel:+.2f} m/s"
                + f"  ccw {deadband(k.r) * params.max_omega:+.2f} rad/s"
            )  # fmt: skip
            if line != shown or now - shown_at >= SHOW_STILL_S:
                print(line, flush=True)
                shown, shown_at = line, now
    except KeyboardInterrupt:
        pass
    finally:
        reader.close()
    print(f"{reader.reports} reports read")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Show the flightstick live (read only, shared)")
    p.add_argument("--seconds", type=float, default=30.0)
    args = p.parse_args(argv)
    print("\n".join(control_map_lines()))
    watch(HidApi(), args.seconds)


if __name__ == "__main__":
    main()
