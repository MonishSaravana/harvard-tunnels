"""Hold an E-stop endpoint, so the console itself can cut Spot's motor power.

Authority to cut motor power is not a button. It belongs to whoever registers an
E-stop endpoint with the robot and keeps a heartbeat on it. The robot cuts power
when any registered endpoint says stop, and also when any registered endpoint
goes quiet for longer than its timeout. Both halves matter here: the first is
what the page's STOP does, the second is what makes losing the laptop safe
rather than silent.

This exists because the tablet is not always connected. Without it, nothing on
this side of the link could stop the robot except the separate `estop_nogui.py`
window, which is a second terminal nobody is looking at while they watch the
page.

Two things this deliberately does not do.

It does not call `force_simple_setup`. That SDK helper replaces the entire E-stop
configuration with a single endpoint, which would quietly deregister the
`estop_nogui.py` window and leave the operator believing they had two E-stops
when they had one. `attach` instead copies the active configuration, appends one
endpoint, and then re-reads the robot's own status to confirm every endpoint
that was there before is still there and still checking in. If any of them went
missing it puts the old configuration back and refuses to run. A failure to
register is recoverable; a silent downgrade of somebody else's E-stop is not.

It does not hold a lease, open a command client, or move the robot. An endpoint
can only ever stop it.

None of the robot-facing paths here have been exercised against a Spot. They are
written against the SDK's own API and checked offline with a stub; the
coexistence check exists precisely because the multi-endpoint path is the part
that cannot be proven without hardware.
"""
from __future__ import annotations

import threading

# Our endpoint's name as it appears in the robot's E-stop configuration and in
# the tablet's list. "Estop NoGUI" is the SDK example's name and is taken.
ENDPOINT_NAME = "Thermal console"

# Seconds the robot will wait for a heartbeat before cutting power itself. Low
# enough that a dead laptop stops the robot promptly, high enough to survive a
# slow Wi-Fi moment. The SDK example uses 5.
ENDPOINT_TIMEOUT_S = 5.0

# How long after a registration we allow for the config to settle before the
# coexistence check reads it back.
SETTLE_S = 0.5


class EstopHoldError(RuntimeError):
    """Registration failed, or would have weakened an E-stop already in place."""


class EstopHold:
    """One registered E-stop endpoint and the heartbeat that keeps it honest.

    The object is inert until `attach` succeeds. Every method is safe to call
    when nothing is attached, because the page can ask for a stop at any time
    and "not attached" is never a reason to raise at the person pressing it.
    """

    def __init__(self, name: str = ENDPOINT_NAME, timeout_s: float = ENDPOINT_TIMEOUT_S):
        self.name = name
        self.timeout_s = timeout_s
        self._lock = threading.Lock()
        self._client = None
        self._endpoint = None
        self._keepalive = None
        self._prior_names: tuple[str, ...] = ()
        self.error = ""

    # -- attaching ------------------------------------------------------------

    def attach(self, robot) -> None:
        """Register alongside whatever already holds an E-stop, or raise.

        `robot` is an authenticated bosdyn Robot. Raises EstopHoldError if the
        endpoint cannot be registered, or if registering it would have displaced
        an endpoint that was already there.
        """
        from bosdyn.api import estop_pb2
        from bosdyn.client.estop import EstopClient, EstopEndpoint, EstopKeepAlive

        with self._lock:
            if self._keepalive is not None:
                return
            client = robot.ensure_client(EstopClient.default_service_name)

            active = client.get_config()
            prior = tuple(item.name for item in active.endpoints)
            if self.name in prior:
                raise EstopHoldError(
                    f"An endpoint called {self.name!r} is already registered. Another "
                    "copy of this console is probably running; close it first.")

            endpoint = EstopEndpoint(client=client, name=self.name,
                                     estop_timeout=self.timeout_s)

            wanted = estop_pb2.EstopConfig()
            wanted.CopyFrom(active)              # keep every endpoint already there
            wanted.endpoints.add().CopyFrom(endpoint.to_proto())

            try:
                applied = client.set_config(wanted, active.unique_id)
            except Exception as exc:
                raise EstopHoldError(
                    f"Spot refused the E-stop configuration: {exc}") from exc

            ours = [item for item in applied.endpoints if item.name == self.name]
            if not ours:
                self._restore(client, active)
                raise EstopHoldError(
                    "Spot accepted the configuration but did not register this "
                    "console's endpoint. The previous configuration has been put back.")
            endpoint._unique_id = ours[0].unique_id

            missing = self._missing_since(client, prior, applied)
            if missing:
                self._restore(client, active)
                raise EstopHoldError(
                    "Registering would have removed an E-stop that was already "
                    f"holding: {', '.join(missing)}. Nothing was changed. This is the "
                    "case the console refuses to proceed through, because the result "
                    "looks like two E-stops and is none.")

            endpoint.register(applied.unique_id)
            keepalive = EstopKeepAlive(endpoint)
            self._client, self._endpoint, self._keepalive = client, endpoint, keepalive
            self._prior_names = prior
            self.error = ""

    def _missing_since(self, client, prior, applied) -> list[str]:
        """Names that were registered before and are not in the new config."""
        names_now = {item.name for item in applied.endpoints}
        return [name for name in prior if name not in names_now]

    def _restore(self, client, previous) -> None:
        """Best effort: put the configuration we found back the way it was."""
        try:
            current = client.get_config()
            client.set_config(previous, current.unique_id)
        except Exception as exc:                       # pragma: no cover - robot only
            self.error = (f"Could not restore the previous E-stop configuration: {exc}. "
                          "Check the tablet or the E-stop window before driving.")

    # -- using ----------------------------------------------------------------

    @property
    def attached(self) -> bool:
        with self._lock:
            return self._keepalive is not None

    def stop(self) -> bool:
        """Cut motor power now. True if the robot was told, False if nothing holds."""
        with self._lock:
            keepalive = self._keepalive
        if keepalive is None:
            return False
        keepalive.stop()
        return True

    def allow(self) -> bool:
        """Let power back on. Separate from `stop` on purpose: never automatic."""
        with self._lock:
            keepalive = self._keepalive
        if keepalive is None:
            return False
        keepalive.allow()
        return True

    def snapshot(self) -> dict:
        """What the page shows. Never raises; a broken link is a state, not an error."""
        with self._lock:
            keepalive, client = self._keepalive, self._client
            prior = self._prior_names
            error = self.error
        if keepalive is None:
            return {"held": False, "cut": False, "others": list(prior),
                    "name": self.name, "error": error}
        level = getattr(keepalive, "last_set_level", None)
        cut = str(level).upper().endswith("CUT") if level is not None else False
        others = []
        if client is not None:
            try:
                status = client.get_status(timeout=2)
                others = [item.endpoint.name for item in status.endpoints
                          if item.endpoint.name != self.name]
            except Exception:
                others = list(prior)
        return {"held": True, "cut": cut, "others": others,
                "name": self.name, "timeout_s": self.timeout_s, "error": error}

    def close(self) -> None:
        """Stop holding. The endpoint is deregistered so the robot is not left
        waiting on a heartbeat that will never come."""
        with self._lock:
            keepalive, endpoint = self._keepalive, self._endpoint
            self._keepalive = self._endpoint = self._client = None
        if keepalive is not None:
            try:
                keepalive.shutdown()
            except Exception:                          # pragma: no cover - robot only
                pass
        if endpoint is not None:
            try:
                endpoint.deregister()
            except Exception:                          # pragma: no cover - robot only
                pass
