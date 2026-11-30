"""Driving Spot from the laptop, kept apart from the recording application.

`thermal/` takes no lease, claims no E-stop and sends no command, and
`tests/test_thermal_live.py` walks its imports and fails if that ever stops
being true. This package is where the opposite lives, so that the test keeps
its meaning rather than being quietly routed around: everything that can move
the robot is here, and nothing in `thermal/` imports it.

The class E-stop is not here either. It stays with the launcher's own window,
running the SDK's `estop_nogui.py`, and this refuses to drive unless that
window is live. An in-app Stop is not an E-stop and nothing here pretends
otherwise.
"""

from .session import (COMMAND_DURATION_S, DEFAULT_SPEED_MS, DRIVE_KEYS, MAX_SPEED_MS,
                      MIN_SPEED_MS, DriveSession, EstopNotHeld, NotStanding,
                      clamp_speed, velocity_for)

__all__ = ["COMMAND_DURATION_S", "DEFAULT_SPEED_MS", "DRIVE_KEYS", "MAX_SPEED_MS",
           "MIN_SPEED_MS", "DriveSession", "EstopNotHeld", "NotStanding",
           "clamp_speed", "velocity_for"]
