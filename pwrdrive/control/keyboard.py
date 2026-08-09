"""Keyboard control source (DESIGN §4).

WASD translate (field-relative), Q/E rotate. Reads pygame key state; the app owns
pygame init/video. Field-relative means WASD map to world-frame velocity directions
regardless of robot heading (the swerve model is holonomic).
"""

from __future__ import annotations

import pygame

from pwrdrive.config.models import RobotParams
from pwrdrive.control.source import RobotCommand


class KeyboardSource:
    """Maps the current pygame key state to a field-relative chassis command.

    Mapping (field-relative, WPILib blue-origin frame):
      W / S -> +x / -x   (toward red wall / toward blue wall)
      A / D -> +y / -y   (toward far side / toward scoring table)
      Q / E -> +omega / -omega (CCW / CW)
      SPACE -> intake (the ONE mechanism control — the robot intakes then AUTO-FIRES; there
               is no shoot button, mechanism rebuild), X -> extake / Unclog (reverse-eject
               the frontmost path ball).
      F     -> manual-fire TRIGGER: only consulted for a robot configured with
               ``shooting.manual_fire = true`` (a future policy-control mode). With the
               default auto-fire (``manual_fire = false``) the F ``shoot`` flag is IGNORED by
               the sim — balls fire automatically on transit completion. (Toggling
               manual_fire itself is an app-level concern, not a per-tick command.)
    Speeds scale to the robot's command envelope. (M = start match is an app-level event,
    not a per-tick command, so it is handled by the app's event loop, not here.)
    """

    def __init__(self, robot_params: RobotParams):
        self._rp = robot_params

    def poll(self) -> RobotCommand:
        keys = pygame.key.get_pressed()
        vx = vy = omega = 0.0
        if keys[pygame.K_w]:
            vx += 1.0
        if keys[pygame.K_s]:
            vx -= 1.0
        if keys[pygame.K_a]:
            vy += 1.0
        if keys[pygame.K_d]:
            vy -= 1.0
        if keys[pygame.K_q]:
            omega += 1.0
        if keys[pygame.K_e]:
            omega -= 1.0

        # No diagonal normalization: max_vel is a PER-AXIS cap on the real robot
        # (SwerveSubsystem.java:266-267), so W+A is a full-deflection command on both axes
        # and reaches max_vel*sqrt(2) = 4.95 m/s, exactly as the driver's square-gated
        # flight stick does when pushed into a corner. Normalizing to a disc would give the
        # keyboard a 3.5 m/s ceiling the real robot does not have.
        return RobotCommand(
            vx=vx * self._rp.max_vel,
            vy=vy * self._rp.max_vel,
            omega=omega * self._rp.max_omega,
            intake_active=bool(keys[pygame.K_SPACE]),
            extake=bool(keys[pygame.K_x]),
            shoot=bool(keys[pygame.K_f]),
        )
