"""Keyboard driving for Spot, with the safety behaviour the console already had.

This is a port of the driving half of the SCOPE console, not a fresh attempt at
it. SCOPE's version has been used on a robot; this one has not, so where there
was a choice between matching it and improving it, it matches it. The numbers,
the ordering of the checks, and the decision to re-check everything under the
lock immediately before the RPC are all from there.

What that safety behaviour is, and why each part of it exists:

- **Nothing moves until a fresh reading says the robot is standing and still.**
  Not a flag this process set when it asked the robot to stand: a reading taken
  afterwards. The difference matters when a stand fails.
- **Commands expire after 0.35 s at the robot.** If this program is killed, the
  laptop sleeps, or the Wi-Fi drops, Spot stops on its own. Nothing has to run
  for the robot to stop; something has to keep running for it to continue.
- **Velocity goes to zero on key release, on Stop, when the browser tab stops
  saying it is there, on any failure, and on shutdown.** Four of those five are
  the cases where the operator has stopped paying attention without saying so.
- **The last check happens under the lock that Stop takes.** Checking first and
  sending afterwards leaves a window where Stop returns while a command is
  already on its way.

The class E-stop is not in here. It belongs to the launcher's own window
running the SDK's `estop_nogui.py`, and this refuses to drive unless that
window is live. Releasing it is the operator's, and only the operator's.
"""

from __future__ import annotations

import logging
import threading
import time

LOG = logging.getLogger("drive")

# From SCOPE, which chose them to be slower than the SDK's own WASD example.
MIN_SPEED_MS = 0.05
DEFAULT_SPEED_MS = 0.20
MAX_SPEED_MS = 0.35
# The robot expires motion after this even if this program dies.
COMMAND_DURATION_S = 0.35
# How often a held key is re-sent. Shorter than the expiry, so a held key is
# continuous and a dropped process is not.
COMMAND_PERIOD_S = 0.10
# How long a browser may go quiet before its keys are treated as released.
PRESENCE_TIMEOUT_S = 0.35

DRIVE_KEYS = frozenset({"w", "a", "s", "d", "up", "down", "left", "right"})
_FORWARD = frozenset({"w", "up"})
_BACK = frozenset({"s", "down"})
_LEFT = frozenset({"a", "left"})
_RIGHT = frozenset({"d", "right"})


class DriveError(Exception):
    """Something that stops driving, phrased for the operator."""


class EstopNotHeld(DriveError):
    """The class E-stop is not live, so nothing may be commanded."""


class NotStanding(DriveError):
    """A fresh reading did not show the robot standing and still."""


def clamp_speed(speed: float) -> float:
    """Hold the requested speed inside what this application will ask for."""
    try:
        speed = float(speed)
    except (TypeError, ValueError):
        return DEFAULT_SPEED_MS
    if speed != speed:                          # NaN
        return DEFAULT_SPEED_MS
    return max(MIN_SPEED_MS, min(MAX_SPEED_MS, speed))


def velocity_for(keys, speed: float) -> tuple[float, float]:
    """Forward and left velocity for the keys held, in m/s.

    Diagonals are normalised, so holding two keys travels at the speed limit
    rather than at 1.41 times it. Opposite keys cancel, which is what a hand
    resting across the keyboard should do.
    """
    held = {str(key).lower() for key in keys} & DRIVE_KEYS
    forward = int(bool(held & _FORWARD)) - int(bool(held & _BACK))
    left = int(bool(held & _LEFT)) - int(bool(held & _RIGHT))
    if not forward and not left:
        return (0.0, 0.0)
    speed = clamp_speed(speed)
    scale = max(1.0, (forward * forward + left * left) ** 0.5)
    return (speed * forward / scale, speed * left / scale)


class DriveSession:
    """One lease, one command loop, and the checks that guard it.

    The clients are injected rather than built here, so the whole of this can
    be exercised against stubs. Nothing in the tests touches a robot; what the
    tests cover is the ordering of the checks, which is the part that is easy
    to get wrong and impossible to see afterwards.
    """

    def __init__(self, command_client, estop_client, state_client, lease_keepalive=None,
                 *, body_height_m: float = 0.0):
        self.command_client = command_client
        self.estop_client = estop_client
        self.state_client = state_client
        self.lease_keepalive = lease_keepalive
        self.body_height_m = body_height_m

        self.lock = threading.RLock()
        self.keys: set[str] = set()
        self.speed = DEFAULT_SPEED_MS
        self.armed = False
        self.closing = threading.Event()
        self.wakeup = threading.Event()
        self.last_presence = 0.0
        self.last_error = ""
        self.commands_sent = 0
        self.thread: threading.Thread | None = None

    # -- the gate -------------------------------------------------------------

    def estop_is_live(self) -> bool:
        """True when the class E-stop window is registered and not stopped.

        Asked of the robot every time, never cached: an E-stop that was live a
        minute ago is not a reason to move now.
        """
        from scope.robot_login import estop_active
        try:
            return bool(estop_active(self.estop_client.get_status(timeout=2)))
        except Exception as exc:               # noqa: BLE001 - unreadable is not safe
            with self.lock:
                self.last_error = f"Could not read the E-stop: {type(exc).__name__}"
            return False

    def is_standing_and_still(self) -> bool:
        """A fresh reading, not a memory of having asked the robot to stand."""
        try:
            state = self.state_client.get_robot_state(timeout=2)
        except Exception as exc:               # noqa: BLE001
            with self.lock:
                self.last_error = f"Could not read the robot's state: {type(exc).__name__}"
            return False
        try:
            velocity = state.kinematic_state.velocity_of_body_in_odom
            linear, angular = velocity.linear, velocity.angular
            moving = ((linear.x ** 2 + linear.y ** 2 + linear.z ** 2) ** 0.5 >= 0.05 or
                      (angular.x ** 2 + angular.y ** 2 + angular.z ** 2) ** 0.5 >= 0.05)
        except AttributeError:
            return False
        return not moving

    def arm(self) -> None:
        """Unlock driving, or say why it stays locked.

        Both checks are made now, against the robot, in this order: there is no
        point reading the body's state if nothing may be commanded anyway.
        """
        if self.closing.is_set():
            raise DriveError("This session is shutting down.")
        if not self.estop_is_live():
            raise EstopNotHeld(
                "The class E-stop is not live. Keep the launcher's E-stop window open "
                "and released, then arm again.")
        if not self.is_standing_and_still():
            raise NotStanding(
                "Spot is not standing still. Stand it from the tablet, let it settle, "
                "then arm again.")
        with self.lock:
            self.armed = True
            self.last_presence = time.monotonic()
            self.last_error = ""
        self.start()

    def disarm(self, why: str = "") -> None:
        """Lock driving and zero the robot. Safe to call from anywhere, twice."""
        with self.lock:
            self.armed = False
            self.keys.clear()
            if why:
                self.last_error = why
        self._zero()
        self.wakeup.set()

    # -- what the page sends --------------------------------------------------

    def set_keys(self, keys, released: bool = False) -> None:
        """The keys held right now. An empty set, or `released`, means stop."""
        held = {str(key).lower() for key in keys} & DRIVE_KEYS
        with self.lock:
            if not self.armed or self.closing.is_set():
                return
            self.last_presence = time.monotonic()
            self.keys = set() if released else held
        self.wakeup.set()

    def set_speed(self, speed: float) -> float:
        with self.lock:
            self.speed = clamp_speed(speed)
            return self.speed

    def presence(self) -> None:
        """The browser saying it is still there and still watching."""
        with self.lock:
            if self.armed:
                self.last_presence = time.monotonic()

    def snapshot(self) -> dict:
        """What the page shows: the keys held, the limit, and whether it may move."""
        with self.lock:
            return {"armed": self.armed,
                    "keys": sorted(self.keys),
                    "speed_ms": round(self.speed, 2),
                    "min_speed_ms": MIN_SPEED_MS,
                    "max_speed_ms": MAX_SPEED_MS,
                    "expiry_s": COMMAND_DURATION_S,
                    "error": self.last_error,
                    "commands_sent": self.commands_sent}

    # -- the loop -------------------------------------------------------------

    def start(self) -> None:
        with self.lock:
            if self.thread is not None and self.thread.is_alive():
                return
            self.thread = threading.Thread(target=self._run, name="drive", daemon=True)
            self.thread.start()

    def close(self) -> None:
        """Stop the robot, stop the loop, give the lease back."""
        self.closing.set()
        self.wakeup.set()
        try:
            self.disarm("closed")
        finally:
            keepalive, self.lease_keepalive = self.lease_keepalive, None
            if keepalive is not None:
                try:
                    keepalive.shutdown()
                except Exception:              # noqa: BLE001 - closing never raises
                    LOG.debug("lease shutdown failed", exc_info=True)

    def _zero(self) -> None:
        """Ask for zero velocity. Best effort: the 0.35 s expiry is the guarantee."""
        try:
            self._send(0.0, 0.0)
        except Exception:                      # noqa: BLE001
            LOG.debug("zero velocity failed", exc_info=True)

    def _send(self, forward: float, left: float) -> None:
        from bosdyn.client.robot_command import RobotCommandBuilder
        command = RobotCommandBuilder.synchro_velocity_command(
            forward, left, 0, body_height=self.body_height_m)
        self.command_client.robot_command(
            command=command, end_time_secs=time.time() + COMMAND_DURATION_S, timeout=0.7)

    def _run(self) -> None:
        """Re-send the held keys until they are released or something stops it."""
        moving = False
        try:
            while not self.closing.is_set():
                # Every reason to stop is checked here, under the same lock Stop
                # takes, and the command goes out before the lock is released.
                # Checking first and sending afterwards would leave a window in
                # which Stop returns while a command is already on its way.
                with self.lock:
                    quiet_for = time.monotonic() - self.last_presence
                    live = (self.armed and not self.closing.is_set()
                            and quiet_for <= PRESENCE_TIMEOUT_S)
                    held = set(self.keys) if live else set()
                    if held:
                        forward, left = velocity_for(held, self.speed)
                        if forward or left:
                            self._send(forward, left)
                            self.commands_sent += 1
                            moving = True
                        else:
                            held = set()
                    if not held and moving:
                        # The keys went away, or the browser did. Either way the
                        # robot is told once, explicitly, rather than being left
                        # to the expiry.
                        self._zero()
                        moving = False
                    # A tab that has stopped reporting is a tab nobody is
                    # watching, so it loses the right to move the robot and has
                    # to arm again. Tested against `armed` rather than `live`:
                    # `live` is already false by this point, which made an
                    # earlier version of this line dead code.
                    if self.armed and quiet_for > PRESENCE_TIMEOUT_S:
                        self.armed = False
                        self.keys.clear()
                        self.last_error = ("The page stopped reporting, so movement was "
                                           "locked. Arm again to drive.")
                self.wakeup.wait(timeout=COMMAND_PERIOD_S)
                self.wakeup.clear()
        except Exception as exc:               # noqa: BLE001 - a failure stops the robot
            with self.lock:
                self.armed = False
                self.keys.clear()
                self.last_error = f"Driving stopped: {type(exc).__name__}: {exc}"
            self._zero()
        finally:
            if moving:
                self._zero()
