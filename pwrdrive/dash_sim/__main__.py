"""A simulated robot for the team dashboard: `/dash/*` on NT4, driven by the learned driver.

uv run python -m pwrdrive.dash_sim                     # 127.0.0.1:5810, 2026 field
uv run python -m pwrdrive.dash_sim --game 2025 --cycle PARKED:10,HUMAN:20,FSD:40
uv run python -m pwrdrive.dash_sim --record runs/dash_sim/run.wpilog
uv run python -m pwrdrive.dash_sim --scenario tap-goto     # see --help for the list
uv run python -m pwrdrive.dash_sim --stick                 # our flightstick drives
"""

import os

for _name, _value in (("NUMBA_NUM_THREADS", "2"), ("OMP_NUM_THREADS", "1"),
                      ("VECLIB_MAXIMUM_THREADS", "1"), ("OPENBLAS_NUM_THREADS", "1")):  # fmt: skip
    os.environ.setdefault(_name, _value)

import argparse  # noqa: E402
import logging  # noqa: E402
import shutil  # noqa: E402
import signal  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import ntcore  # noqa: E402

from . import contract as c  # noqa: E402
from .record import Recorder, info  # noqa: E402
from .scenarios import SCENARIOS, scenario  # noqa: E402
from .server import (  # noqa: E402
    FAULTS,
    PUSHES,
    Clock,
    Options,
    SimRobot,
    boot_id,
    parse_cycle,
    start_server,
)
from .stick import (  # noqa: E402
    DOUBLE_PRESS_S,
    STANCE_GAIN,
    STANCE_STEP,
    TRIM_AXIS,
    Binding,
    HidApi,
    LiveStick,
    StickReader,
    TrimWheel,
)
from .world import DEFAULT_DRIVER, GAMES, MEASURED, SimWorld  # noqa: E402

log = logging.getLogger("dash_sim")
CYCLE = "HUMAN:15,REST:15,FSD:30"
STICK_CYCLE = "HUMAN:3600"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=c.PORT)
    p.add_argument("--game", choices=GAMES, default="2026", help="field and human-like robots")
    p.add_argument("--driver", default=str(DEFAULT_DRIVER), help="learned driver checkpoint")
    p.add_argument(
        "--cycle",
        help="stretches and seconds, repeated: PARKED, AUTO, HUMAN (driving), REST (enabled, "
        f"hands off: dashboard taps engage), FSD (engaged by the driver's control); default "
        f"{CYCLE}, with --stick {STICK_CYCLE} and only PARKED, AUTO and HUMAN",
    )
    p.add_argument(
        "--scenario",
        choices=sorted(SCENARIOS),
        help="scripted taps, takeovers, refusals and timeouts; sets the cycle",
    )
    p.add_argument("--perfect-perception", action="store_true", help="/dash/robots is the truth")
    p.add_argument(
        "--check-driver-engage",
        action="store_true",
        help="run the engage check before the driver's own engage control too (version 3 on "
        "2026 fails it on most first plans, so FSD stretches then often do not start)",
    )
    p.add_argument(
        "--takeover",
        choices=sorted(PUSHES),
        help="how our driver takes FSD back when an FSD stretch ends (default fast; with "
        "--stick the stick takes it back)",
    )
    p.add_argument("--seed", type=int, help="world seed; default: new every run")
    p.add_argument("--level", type=int, default=2, choices=(0, 1, 2), help="our human's skill")
    p.add_argument(
        "--no-fsd-caps", action="store_true", help="caps 10: no FSD, no fsd.*, no grey ghost"
    )
    p.add_argument(
        "--teleop-clock",
        type=float,
        default=0.0,
        metavar="S",
        help="practice countdown of S seconds while enabled (2026 teleop: 140)",
    )
    p.add_argument("--autos", default=",".join(("Left", "Middle", "Right")))
    p.add_argument("--fault", action="append", choices=FAULTS, default=[])
    p.add_argument("--seconds", type=float, default=0.0, help="stop after this long; 0 = never")
    p.add_argument("--record", metavar="PATH.wpilog", help="log every /dash topic to a wpilog")
    p.add_argument("--no-shield", action="store_true", help="learned driver without safety filter")
    g = p.add_argument_group(
        "flightstick",
        "--stick: our robot is driven by the flightstick (10f5:7055, F2 firmware, PC mode), read "
        "only and shared with the dashboard, instead of the simulated driver. A double press of "
        "the trim wheel (button 14) engages FSD's own play behind fsd.goto's engage check, and "
        "the dashboard's fsd.goto engages a trip; one press of the wheel or the stick (15% for "
        "100 ms, 50% at once) takes FSD back. Rolling the wheel (axis 7) sets the stance. Axes "
        "and buttons are WPILib's, 0-based. The defaults are 2026Rebuilt's: forward -axis 1, "
        "left -axis 0, counter-clockwise -axis 2; no button drives (B5 and B6 re-zero heading).",
    )
    g.add_argument("--stick", action="store_true", help="drive with the real flightstick")
    g.add_argument("--stick-forward-axis", type=int, default=1, metavar="N")
    g.add_argument("--stick-strafe-axis", type=int, default=0, metavar="N")
    g.add_argument("--stick-twist-axis", type=int, default=2, metavar="N")
    g.add_argument("--stick-flip-forward", action="store_true", help="forward is +axis")
    g.add_argument("--stick-flip-strafe", action="store_true", help="left is +axis")
    g.add_argument("--stick-flip-twist", action="store_true", help="counter-clockwise is +axis")
    g.add_argument(
        "--stick-double-press-s",
        type=float,
        default=DOUBLE_PRESS_S,
        metavar="S",
        help=f"longest gap between the two presses that engage (default {DOUBLE_PRESS_S})",
    )
    g.add_argument(
        "--stick-stance-gain",
        type=float,
        default=STANCE_GAIN,
        metavar="G",
        help=f"stance points per unit of trim wheel roll, axis -1 to 1 (default {STANCE_GAIN:g}; "
        "negative reverses it)",
    )
    g.add_argument(
        "--stick-stance-step",
        type=int,
        default=STANCE_STEP,
        metavar="N",
        help=f"the stance moves in steps of N points (default {STANCE_STEP})",
    )
    g.add_argument(
        "--stick-trim-axis",
        type=int,
        default=TRIM_AXIS,
        metavar="N",
        help=f"the trim wheel's axis (default {TRIM_AXIS}, the Dial)",
    )
    g.add_argument(
        "--stick-deadband",
        type=float,
        default=0.05,
        metavar="F",
        help="the robot's driving deadband, rescaled (default 0.05); FSD takeover still reads "
        "the raw stick",
    )
    args = p.parse_args()
    if args.stick and (args.scenario or args.takeover):
        p.error("--stick drives with the real stick: no --scenario or --takeover")
    try:
        wheel = TrimWheel(args.stick_double_press_s, args.stick_stance_gain,
                          args.stick_stance_step, args.stick_trim_axis)  # fmt: skip
    except ValueError as e:
        p.error(str(e))
    if not 0.0 <= args.stick_deadband < 1.0:
        p.error("--stick-deadband must be at least 0 and below 1")
    args.takeover = args.takeover or "fast"
    args.cycle = args.cycle or (STICK_CYCLE if args.stick else CYCLE)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    os.nice(15)

    if not os.path.exists(args.driver):
        raise SystemExit(f"{args.driver} is missing; see the README section 'Dashboard simulator'")
    seed = args.seed if args.seed is not None else int.from_bytes(os.urandom(4), "little")
    measured = MEASURED[args.game]
    log.warning("learned driver on the %s field: %s", args.game, measured)
    world = SimWorld(args.game, args.driver, seed=seed, human_level=args.level,
                     shield=not args.no_shield)  # fmt: skip
    started = time.monotonic()
    world.warm_up()
    log.info("warmed up in %.1f s", time.monotonic() - started)
    script = scenario(args.scenario) if args.scenario else None
    live = None
    if args.stick:
        binding = Binding(
            forward=args.stick_forward_axis,
            strafe=args.stick_strafe_axis,
            twist=args.stick_twist_axis,
            flip_forward=args.stick_flip_forward,
            flip_strafe=args.stick_flip_strafe,
            flip_twist=args.stick_flip_twist,
        )
        live = LiveStick(StickReader(HidApi(), watch=wheel.button).start(), binding,
                         deadband=args.stick_deadband, wheel=wheel)  # fmt: skip
        log.info("flightstick drives: %s, driving deadband %.3f, %s", binding, live.deadband,
                 wheel)  # fmt: skip
    if script is not None:
        log.info("scenario %s: %s", script.name, script.about)
    options = Options(
        host=args.host,
        port=args.port,
        cycle=parse_cycle(script.cycle if script else args.cycle),
        perfect_perception=args.perfect_perception,
        takeover=args.takeover,
        seed=seed,
        check_driver_engage=args.check_driver_engage,
        fsd_caps=not args.no_fsd_caps,
        autos=tuple(a for a in args.autos.split(",") if a),
        faults=frozenset(args.fault),
        teleop_clock_s=args.teleop_clock,
        measured=measured,
    )
    inst, folder = start_server(args.host, args.port)
    boot = boot_id()
    recorder = None
    if args.record:
        run = {k: v for k, v in vars(args).items() if args.stick or not k.startswith("stick")}
        recorder = Recorder(inst, args.record, info(boot, seed, run, sys.argv[1:]))
        log.info("recording to %s", args.record)
    clock = Clock()
    hooks = {} if recorder is None else recorder.hooks()
    robot = SimRobot(world, options, inst, now=clock.stamp, boot=boot, scenario=script, stick=live,
                     **hooks)  # fmt: skip
    if recorder is not None:
        recorder.boot(boot, clock.stamp())
    log.info("NT4 server on %s:%d, seed %d, faults %s", args.host, args.port, seed,
             sorted(options.faults) or "none")  # fmt: skip
    stop = False

    def halt(*_):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGINT, halt)
    signal.signal(signal.SIGTERM, halt)
    started = time.monotonic()
    try:
        while not stop and not (args.seconds and time.monotonic() - started >= args.seconds):
            clock.wait()
            robot.loop()
            if recorder is not None:
                recorder.boot(robot.boot, clock.stamp())
                if robot.loops % round(1 / c.LOOP_S) == 0:
                    recorder.flush()
    finally:
        log.info("stopping after %.1f s, %d late loops", robot.t, clock.overruns)
        robot.close()
        if live is not None:
            live.reader.close()
        if recorder is not None:
            recorder.close()
        inst.stopServer()
        ntcore.NetworkTableInstance.destroy(inst)
        shutil.rmtree(folder, ignore_errors=True)


if __name__ == "__main__":
    main()
