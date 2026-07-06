"""Control sources (DESIGN §4). Imports core; core never imports control.

A ControlSource maps external input (keyboard now; HID joysticks at build step 4) to a
per-robot chassis command. The app owns all display/video init; control sources touch
no video (DESIGN §3.0)."""

from pwrdrive.control.hid import (
    ControllerManager,
    HidSource,
    JoystickBackend,
    PygameJoystickBackend,
)
from pwrdrive.control.keyboard import KeyboardSource
from pwrdrive.control.source import ControlSource, IdleSource

__all__ = [
    "ControlSource",
    "ControllerManager",
    "HidSource",
    "IdleSource",
    "JoystickBackend",
    "KeyboardSource",
    "PygameJoystickBackend",
]
