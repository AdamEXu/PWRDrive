"""Shared knowledge about the 4765 robot's SPARK CAN bus, used by the log pipeline.

Maps CAN device ids to subsystems and classifies the REV Status Logger channel leaves.
Kept deliberately small and dependency-free so every stage can import it.

Provenance of the id map: the team's robot code (see the log-pipeline notes in
``docs/robot_logs.md``). Only the 2026 controller ids appear here; the 2024 climber id
(14) is intentionally excluded as out of scope.
"""

from __future__ import annotations

# CAN device id -> (short subsystem key, human label). The short key is the on-disk name.
CAN_ID_TO_SUBSYSTEM: dict[int, tuple[str, str]] = {
    30: ("turret", "Turret"),
    31: ("shooter_leader", "Shooter leader"),
    32: ("shooter_follower", "Shooter follower"),
    33: ("intake_roller", "Intake roller"),
    34: ("intake_wrist", "Intake wrist"),
    35: ("index", "Index"),
    46: ("climber", "Climber"),
}

# Numeric channel leaf -> tidy column name. These become the wide, uniform-grid columns.
NUMERIC_CHANNELS: dict[str, str] = {
    "APPLIED_OUTPUT": "applied_output",  # commanded duty cycle, -1..1
    "CURRENT": "current_a",  # motor output current, amps
    "VOLTAGE": "voltage_v",  # bus voltage seen by the controller, volts
    "MOTOR_TEMPERATURE": "motor_temp_c",  # winding temp, deg C
    "PRIMARY_ENCODER_POSITION": "primary_pos",  # integrated relative encoder, rotations
    "PRIMARY_ENCODER_VELOCITY": "primary_vel",  # RPM
    "DUTY_CYCLE_ENCODER_POSITION": "duty_pos",  # absolute duty-cycle encoder, rotations
    "DUTY_CYCLE_ENCODER_VELOCITY": "duty_vel",  # RPM
}

# Boolean leaves worth keeping as edge events (faults, warnings, limit switches).
# Everything under FAULT/ and WARNING/ is captured dynamically; these are the extras.
BOOL_EVENT_LEAVES: frozenset[str] = frozenset(
    {
        "HARD_FORWARD_LIMIT_REACHED",
        "HARD_REVERSE_LIMIT_REACHED",
        "SOFT_FORWARD_LIMIT_REACHED",
        "SOFT_REVERSE_LIMIT_REACHED",
    }
)

# Leaves we deliberately drop (constant/uninformative for calibration).
IGNORE_LEAF_PREFIXES: tuple[str, ...] = ("FIRMWARE", "RESERVED")


def parse_channel(name: str) -> tuple[int, str] | None:
    """Split ``REV/Spark-<id>/<leaf...>`` into ``(can_id, leaf)``.

    ``leaf`` keeps any sub-path (e.g. ``FAULT/CAN_FAULT``). Returns None if the name is
    not a recognised REV Spark channel.
    """
    parts = name.split("/")
    if len(parts) < 3 or parts[0] != "REV" or not parts[1].startswith("Spark-"):
        return None
    try:
        can_id = int(parts[1].split("-", 1)[1])
    except ValueError:
        return None
    return can_id, "/".join(parts[2:])


def subsystem_key(can_id: int) -> str:
    """Stable on-disk subsystem name for a CAN id (falls back to ``spark_<id>``)."""
    hit = CAN_ID_TO_SUBSYSTEM.get(can_id)
    return hit[0] if hit else f"spark_{can_id}"
