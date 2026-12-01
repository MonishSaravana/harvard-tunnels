"""The console's E-stop hold, against a stub robot.

What is worth pinning here is not that registration works. It is what happens
when it goes wrong in the one way that is dangerous: a configuration change that
removes somebody else's endpoint. The operator cannot see that happen. They see
a page that says the E-stop is held, and the robot has fewer ways to be stopped
than before they opened it.

The stub is deliberately literal about the SDK's shape — get_config returns a
config with endpoints and a unique_id, set_config returns the config the robot
settled on — because the bug this guards against lives in the difference
between what was asked for and what came back.
"""
import sys
import types
import unittest
from unittest import mock

from thermal.estop_hold import EstopHold, EstopHoldError, ENDPOINT_NAME


class FakeEndpointProto:
    def __init__(self, name, unique_id=""):
        self.name = name
        self.unique_id = unique_id

    def CopyFrom(self, other):
        self.name, self.unique_id = other.name, other.unique_id


class FakeEndpointList(list):
    def add(self):
        item = FakeEndpointProto("")
        self.append(item)
        return item


class FakeConfig:
    def __init__(self, names=(), unique_id="config-0"):
        self.endpoints = FakeEndpointList(
            FakeEndpointProto(name, f"id-{name}") for name in names)
        self.unique_id = unique_id

    def CopyFrom(self, other):
        self.endpoints = FakeEndpointList(
            FakeEndpointProto(item.name, item.unique_id) for item in other.endpoints)
        self.unique_id = other.unique_id


class FakeStatusEntry:
    def __init__(self, name):
        self.endpoint = FakeEndpointProto(name)


class FakeStatus:
    def __init__(self, names):
        self.endpoints = [FakeStatusEntry(name) for name in names]


class FakeEstopClient:
    """A robot that keeps whatever configuration it is given, unless told otherwise."""

    default_service_name = "estop"

    def __init__(self, names=(), drops=()):
        self.config = FakeConfig(names)
        self.drops = set(drops)       # names this robot silently refuses to keep
        self.set_calls = []

    def get_config(self, **_):
        return self.config

    def set_config(self, config, target_config_id, **_):
        kept = [item for item in config.endpoints if item.name not in self.drops]
        settled = FakeConfig([item.name for item in kept],
                             unique_id=f"config-{len(self.set_calls) + 1}")
        self.set_calls.append([item.name for item in config.endpoints])
        self.config = settled
        return settled

    def get_status(self, **_):
        return FakeStatus([item.name for item in self.config.endpoints])


class FakeRobot:
    def __init__(self, client):
        self._client = client

    def ensure_client(self, _name):
        return self._client


def install_fake_sdk(client):
    """Put a minimal bosdyn.client.estop and bosdyn.api.estop_pb2 on sys.modules."""
    endpoints = {}

    class FakeEstopEndpoint:
        def __init__(self, client, name, estop_timeout, **_):
            self.client, self.name = client, name
            self.estop_timeout = estop_timeout
            self._unique_id = ""
            self.registered_against = None
            endpoints[name] = self

        def to_proto(self):
            return FakeEndpointProto(self.name, self._unique_id)

        def register(self, target_config_id, **_):
            self.registered_against = target_config_id

        def deregister(self, **_):
            self.registered_against = None

    class FakeKeepAlive:
        def __init__(self, endpoint, **_):
            self.endpoint = endpoint
            self.last_set_level = "ALLOW"
            self.shut = False

        def stop(self):
            self.last_set_level = "ESTOP_LEVEL_CUT"

        def allow(self):
            self.last_set_level = "ESTOP_LEVEL_NONE"

        def shutdown(self):
            self.shut = True

    estop_module = types.ModuleType("bosdyn.client.estop")
    estop_module.EstopClient = type(client)
    estop_module.EstopEndpoint = FakeEstopEndpoint
    estop_module.EstopKeepAlive = FakeKeepAlive

    api_module = types.ModuleType("bosdyn.api.estop_pb2")
    api_module.EstopConfig = FakeConfig
    bosdyn_api = types.ModuleType("bosdyn.api")
    bosdyn_api.estop_pb2 = api_module

    return mock.patch.dict(sys.modules, {
        "bosdyn": types.ModuleType("bosdyn"),
        "bosdyn.api": bosdyn_api,
        "bosdyn.api.estop_pb2": api_module,
        "bosdyn.client": types.ModuleType("bosdyn.client"),
        "bosdyn.client.estop": estop_module,
    })


class HoldTests(unittest.TestCase):

    def test_registers_alongside_an_endpoint_that_is_already_there(self):
        client = FakeEstopClient(names=["Estop NoGUI"])
        hold = EstopHold()
        with install_fake_sdk(client):
            hold.attach(FakeRobot(client))
        self.assertTrue(hold.attached)
        # The configuration it asked for kept the endpoint it found.
        self.assertEqual(client.set_calls, [["Estop NoGUI", ENDPOINT_NAME]])
        snapshot = hold.snapshot()
        self.assertTrue(snapshot["held"])
        self.assertEqual(snapshot["others"], ["Estop NoGUI"])

    def test_refuses_and_restores_when_the_robot_drops_the_other_endpoint(self):
        """The dangerous case: the robot settles on a config missing the other E-stop."""
        client = FakeEstopClient(names=["Estop NoGUI"], drops=["Estop NoGUI"])
        hold = EstopHold()
        with install_fake_sdk(client):
            with self.assertRaises(EstopHoldError) as caught:
                hold.attach(FakeRobot(client))
        self.assertIn("Estop NoGUI", str(caught.exception))
        self.assertIn("looks like two E-stops and is none", str(caught.exception))
        self.assertFalse(hold.attached)
        # And it put back what it found rather than leaving the robot worse off.
        self.assertEqual(client.set_calls[-1], ["Estop NoGUI"])

    def test_refuses_a_second_console_rather_than_registering_twice(self):
        client = FakeEstopClient(names=[ENDPOINT_NAME])
        hold = EstopHold()
        with install_fake_sdk(client):
            with self.assertRaises(EstopHoldError) as caught:
                hold.attach(FakeRobot(client))
        self.assertIn("already registered", str(caught.exception))
        self.assertEqual(client.set_calls, [])

    def test_stop_before_anything_is_held_says_so_instead_of_raising(self):
        """The page can press STOP at any time; it must never see a traceback."""
        hold = EstopHold()
        self.assertFalse(hold.stop())
        self.assertFalse(hold.allow())
        self.assertEqual(hold.snapshot()["held"], False)

    def test_stop_cuts_and_the_snapshot_reports_it(self):
        client = FakeEstopClient(names=[])
        hold = EstopHold()
        with install_fake_sdk(client):
            hold.attach(FakeRobot(client))
            self.assertTrue(hold.stop())
            self.assertTrue(hold.snapshot()["cut"])
            self.assertTrue(hold.allow())
            self.assertFalse(hold.snapshot()["cut"])

    def test_close_deregisters_so_quitting_is_not_a_fault(self):
        client = FakeEstopClient(names=["Estop NoGUI"])
        hold = EstopHold()
        with install_fake_sdk(client):
            hold.attach(FakeRobot(client))
            keepalive = hold._keepalive
            endpoint = hold._endpoint
            hold.close()
        self.assertTrue(keepalive.shut)
        self.assertIsNone(endpoint.registered_against)
        self.assertFalse(hold.attached)


if __name__ == "__main__":
    unittest.main()
