"""The operator console: the recording page, plus driving.

`thermal/console.py` serves a page and records. It may not import this package,
because importing it would reach a lease and a command client at one remove and
the read-only import test over `thermal/` would not see it. So the composition
happens here, in the direction that keeps that test honest: this imports the
recording console, and the recording console knows nothing about this.

The result is still one page and one address. Which one the operator gets
depends on which entry point was started:

    python -m thermal console     records only; cannot move the robot
    python -m drive               records and drives

The first is what the launcher's choice 5 opens and what a classmate running
this on their own laptop should use. The second needs the class E-stop window
open, which the launcher arranges.
"""

from __future__ import annotations

import argparse
import json
import threading
from urllib.parse import urlsplit
import webbrowser

from thermal.console import Console, Handler as RecordingHandler, POLL_HINT_MS, WEB
from .session import DEFAULT_SPEED_MS, DRIVE_KEYS, DriveError, DriveSession

# The page polls this while keys are held, which doubles as the signal that
# somebody is still watching. Shorter than the session's presence timeout, so a
# page that is merely slow is not mistaken for one that has gone away.
PRESENCE_PERIOD_MS = 100


class OperatorConsole(Console):
    """A recording console that can also drive.

    The drive session is built on demand rather than at startup: connecting
    takes a lease, and taking a lease before anybody has asked to drive would
    be rude to whoever is holding the tablet.
    """

    def __init__(self, runs_dir=None, host: str = "192.168.80.3", user: str = "user"):
        super().__init__(runs_dir=runs_dir)
        self.drive_host = host
        self.drive_user = user
        self.drive: DriveSession | None = None
        self.drive_lock = threading.Lock()
        self.drive_error = ""

    # -- connecting -----------------------------------------------------------

    def connect_drive(self) -> DriveSession:
        """Acquire a lease and build the command path, or say why not.

        Everything that can fail here fails before anything is commanded: the
        login, the lease, and the E-stop check inside `arm`.
        """
        with self.drive_lock:
            if self.drive is not None:
                return self.drive
            from bosdyn.client import create_standard_sdk
            from bosdyn.client.estop import EstopClient
            from bosdyn.client.lease import LeaseClient, LeaseKeepAlive
            from bosdyn.client.robot_command import RobotCommandClient
            from bosdyn.client.robot_state import RobotStateClient
            from scope.robot_login import saved_password

            password = saved_password(self.drive_user)
            if password is None:
                raise DriveError(
                    "No saved password. Run the launcher once so it can be stored in "
                    "the Keychain.")
            robot = create_standard_sdk("harvard-tunnels-drive").create_robot(self.drive_host)
            robot.authenticate(self.drive_user, password)
            robot.time_sync.wait_for_sync()
            lease_client = robot.ensure_client(LeaseClient.default_service_name)
            session = DriveSession(
                robot.ensure_client(RobotCommandClient.default_service_name),
                robot.ensure_client(EstopClient.default_service_name),
                robot.ensure_client(RobotStateClient.default_service_name),
                lease_keepalive=LeaseKeepAlive(lease_client, must_acquire=True,
                                               return_at_exit=True))
            self.drive = session
            return session

    def drive_snapshot(self) -> dict:
        with self.drive_lock:
            session = self.drive
        if session is None:
            return {"available": True, "connected": False, "armed": False,
                    "keys": [], "speed_ms": DEFAULT_SPEED_MS,
                    "error": self.drive_error}
        return {"available": True, "connected": True, **session.snapshot()}

    def close(self) -> None:
        with self.drive_lock:
            session, self.drive = self.drive, None
        if session is not None:
            session.close()


class OperatorHandler(RecordingHandler):
    """The recording routes, plus the ones that move the robot."""

    server_version = "ThermalOperator/0.1"

    def do_GET(self):
        path = urlsplit(self.path).path
        if path == "/":
            # The same page, told that driving exists on this entry point.
            if not self._valid_host():
                return self._json(403, {"error": "Invalid host"})
            page = (WEB / "index.html").read_text()
            page = page.replace("__CONSOLE_TOKEN__", self.console.token)
            page = page.replace("__POLL_MS__", str(POLL_HINT_MS))
            page = page.replace('<body data-token', '<body data-drive="1" data-token')
            return self._send(200, "text/html; charset=utf-8", page.encode())
        if path == "/api/drive":
            if self.headers.get("X-Thermal-Token") != self.console.token:
                return self._json(403, {"error": "Invalid local session"})
            return self._json(200, self.console.drive_snapshot())
        return super().do_GET()

    def do_POST(self):
        if (not self._valid_host()
                or self.headers.get("Origin") != f'http://{self.headers.get("Host")}'
                or self.headers.get("X-Thermal-Token") != self.console.token):
            return self._json(403, {"error": "Invalid local session"})
        path = urlsplit(self.path).path
        if not path.startswith("/api/drive"):
            return super().do_POST()
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            return self._json(400, {"error": "Bad request"})
        if length > 64_000:
            return self._json(413, {"error": "Too much"})
        try:
            data = json.loads(self.rfile.read(length) or b"{}")
        except ValueError:
            return self._json(400, {"error": "Bad request"})
        if not isinstance(data, dict):
            return self._json(400, {"error": "Bad request"})

        try:
            if path == "/api/drive/arm":
                self.console.connect_drive().arm()
                return self._json(200, self.console.drive_snapshot())
            if path == "/api/drive/disarm":
                with self.console.drive_lock:
                    session = self.console.drive
                if session is not None:
                    session.disarm(str(data.get("why") or ""))
                return self._json(200, self.console.drive_snapshot())
            if path == "/api/drive/keys":
                keys = data.get("keys")
                if not isinstance(keys, list) or len(keys) > 8:
                    return self._json(400, {"error": "Invalid keys"})
                if {str(k).lower() for k in keys} - set(DRIVE_KEYS):
                    return self._json(400, {"error": "Invalid keys"})
                with self.console.drive_lock:
                    session = self.console.drive
                if session is None:
                    return self._json(409, {"error": "Driving is not connected"})
                session.set_keys(keys, released=bool(data.get("released")))
                return self._json(200, self.console.drive_snapshot())
            if path == "/api/drive/speed":
                with self.console.drive_lock:
                    session = self.console.drive
                if session is None:
                    return self._json(409, {"error": "Driving is not connected"})
                return self._json(200, {"speed_ms": session.set_speed(data.get("speed"))})
        except DriveError as exc:
            return self._json(409, {"error": str(exc)})
        except Exception as exc:               # noqa: BLE001 - never leak a traceback
            return self._json(500, {"error": f"{type(exc).__name__}: {exc}"})
        return self._json(404, {"error": "Not found"})


def make_server(port: int = 0, runs_dir=None, host: str = "192.168.80.3",
                user: str = "user"):
    from http.server import ThreadingHTTPServer
    server = ThreadingHTTPServer(("127.0.0.1", port), OperatorHandler)
    server.console = OperatorConsole(runs_dir=runs_dir, host=host, user=user)
    server.daemon_threads = True
    return server


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m drive",
        description="The operator console: records a thermal run, and drives Spot. "
                    "Driving needs the class E-stop window open; the launcher "
                    "arranges that.")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--host", type=str, default="192.168.80.3")
    parser.add_argument("--user", type=str, default="user")
    parser.add_argument("--runs-dir", type=str, default=None)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args(argv)

    server = make_server(port=args.port, runs_dir=args.runs_dir,
                         host=args.host, user=args.user)
    url = f"http://127.0.0.1:{server.server_port}/"
    print("Operator console. This one can move the robot.")
    print("  The class E-stop is the launcher's window, not this page, and not this")
    print("  terminal. Keep that window open and released.")
    print(f"\n  {url}\n")
    print("  Ctrl-C closes the console, stops the robot and returns the lease.")
    if not args.no_browser:
        threading.Timer(0.3, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        pass
    finally:
        server.console.stop()
        server.console.close()
        server.server_close()
    return 0
