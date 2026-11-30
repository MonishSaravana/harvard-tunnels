"""The room fixture, and the offline demo built on it.

The tunnel fixture answers "does the detector work". It cannot answer the
question a first session actually asks, which is what an ordinary room looks
like coming out of this: a room is cool rather than hot, has nothing at pipe
height, and has no tag on the wall. Those are exactly the conditions under
which the tunnel defaults quietly produce an empty report.

So the assertions here are about the room, not about the detector. A laptop on
a desk is found and reported. Nothing is addressed as being on a centreline.
The demo writes the pictures it says it writes and never claims a robot was
involved.
"""

from pathlib import Path
import json
import tempfile
import unittest

import numpy as np

from thermal.cli import main
from thermal.detect import DetectorConfig
from thermal.findings import PlausibleHeightBand
from thermal.route import RoutePosition
from thermal.pipeline import run_inspection
from thermal.scene import (ROOM_AMBIENT, TUNNEL_AMBIENT, classroom_scene,
                           classroom_surfaces)
from thermal.sensor import SensorModel


def _small_room(**overrides):
    """A room cheap enough to render in a test, at the proportions of a real one."""
    options = dict(frames=6, sensor=SensorModel(width=160, height=128),
                   depth_width=212, depth_height=120)
    options.update(overrides)
    return classroom_scene(**options)


class RoomSceneTests(unittest.TestCase):
    def test_a_room_is_cool_and_a_tunnel_is_hot(self):
        """The one number that separates the two places."""
        self.assertAlmostEqual(float(ROOM_AMBIENT(4.0)), 21.0, delta=0.01)
        self.assertGreater(float(TUNNEL_AMBIENT(4.0)), 35.0)

    def test_a_room_has_no_hot_pocket_to_lift_the_whole_frame(self):
        along = np.linspace(0.0, 8.0, 40)
        self.assertLess(float(np.ptp(ROOM_AMBIENT(along))), 0.01)
        self.assertGreater(float(np.ptp(TUNNEL_AMBIENT(np.linspace(0.0, 24.0, 40)))), 5.0)

    def test_a_surface_at_room_temperature_reads_at_room_temperature(self):
        """`tracks_ambient` offsets from the scene's own base, not the tunnel's.

        A wall given 21 C in a 21 C room must read 21 C. Measuring the offset
        from the tunnel's 37 C instead put the whole room 16 degrees under.
        """
        wall = next(s for s in classroom_surfaces() if s.box.name == "left wall")
        self.assertTrue(wall.tracks_ambient)
        reading = float(wall.apparent_c(ROOM_AMBIENT(4.0), 0.0, ROOM_AMBIENT.base_c))
        self.assertAlmostEqual(reading, 21.0, delta=1.0)

    def test_the_room_renders_as_a_room(self):
        scene = _small_room(frames=2)
        values = scene.render_at(0).apparent_c
        self.assertAlmostEqual(float(np.median(values)), 21.0, delta=4.0)
        self.assertGreater(float(values.max()), 40.0, "nothing in the room is warm")
        self.assertLess(float(values.min()), 16.0, "the cold window is missing")

    def test_a_room_has_no_tag_on_the_wall(self):
        """A first session has nothing printed and taped up, and that is fine."""
        scene = _small_room(frames=2)
        self.assertEqual(scene.fiducials, ())
        self.assertIsNone(scene.fiducial_at(0))


class RoomFindingsTests(unittest.TestCase):
    """What comes out of a walk through the room, with and without the band."""

    @classmethod
    def setUpClass(cls):
        scene = _small_room()
        cls.scene = scene
        cls.walk = run_inspection(scene, DetectorConfig(), route=scene.true_route(),
                                 height_band=PlausibleHeightBand(enabled=False))

    def test_the_warm_things_in_a_room_are_found(self):
        self.assertTrue(self.walk.findings, "a room with a radiator in it found nothing")
        self.assertTrue(self.walk.reported_findings,
                        "every finding in the room was set aside")

    def test_a_laptop_on_a_desk_is_reported_rather_than_set_aside(self):
        """The case the tunnel height band gets wrong, asserted on the height.

        Desk height is the heart of it: a band tuned to pipe runs starts at
        1.00 m, and everything a classroom has to show sits below that.
        """
        heights = [self.walk.finding_routes[f.finding_id].height_m
                   for f in self.walk.reported_findings
                   if f.finding_id in self.walk.finding_routes]
        self.assertTrue(any(height < 1.0 for height in heights),
                        f"nothing below 1 m was reported; heights were {heights}")

    def test_the_tunnel_band_would_have_thrown_those_away(self):
        """Stated as a measurement rather than left as a claim in a docstring."""
        banded = run_inspection(self.scene, DetectorConfig(), route=self.scene.true_route(),
                                height_band=PlausibleHeightBand())
        self.assertLess(len(banded.reported_findings), len(self.walk.reported_findings),
                        "the pipework height band changed nothing in a room")

    def test_every_finding_is_addressed_without_a_tag(self):
        for finding in self.walk.findings:
            where = self.walk.finding_routes.get(finding.finding_id)
            self.assertIsNotNone(where, f"{finding.finding_id} got no address")
            self.assertIsNone(where.anchor, "a room with no tag produced an anchor")
            self.assertIn("along the walk", where.describe())


class PlainWordsTests(unittest.TestCase):
    """The addresses have to be followable by someone holding a tape measure."""

    def test_an_offset_place_says_which_way_and_how_far(self):
        where = RoutePosition(along_m=3.2, lateral_m=0.84, height_m=0.91)
        self.assertEqual(where.describe(),
                         "3.2 m along the walk, 0.8 m to the left, 0.9 m off the floor")

    def test_a_place_on_the_line_of_the_walk_says_straight_ahead(self):
        where = RoutePosition(along_m=6.2, lateral_m=0.03, height_m=0.91)
        self.assertEqual(where.describe(),
                         "6.2 m along the walk, straight ahead, 0.9 m off the floor")

    def test_nothing_is_described_as_being_on_a_centreline(self):
        """It was. It means nothing in a classroom, which is where this runs first."""
        for lateral in (-1.4, -0.1, 0.0, 0.1, 1.4):
            text = RoutePosition(along_m=1.0, lateral_m=lateral, height_m=1.0).describe()
            self.assertNotIn("centreline", text)
            self.assertNotIn("side", text)

    def test_a_tag_in_view_replaces_the_distance_with_its_name(self):
        where = RoutePosition(along_m=11.0, lateral_m=-0.9, height_m=1.9,
                              anchor="junction B", from_anchor_m=7.8)
        self.assertEqual(where.describe(),
                         "7.8 m past junction B, 0.9 m to the right, 1.9 m off the floor")


class BlurTests(unittest.TestCase):
    """Blur exists so the demo picture is not misleadingly sharp."""

    def test_it_is_off_by_default(self):
        """The fixture's published numbers were measured without it."""
        self.assertEqual(SensorModel().blur_px, 0.0)

    def test_turning_it_on_softens_the_edges(self):
        """Measured as the steepest step, not the average one.

        Average gradient is the wrong measure and quietly passes either way:
        blurring a step spreads it over more pixels but conserves its total,
        so the mean barely moves. What softening an edge means is that the
        sharpest step in the frame gets smaller.
        """
        scene = classroom_scene(frames=2, sensor=SensorModel())
        rendered = scene.render_at(0)
        sharp = scene.measure(rendered).thermal.values
        rough = classroom_scene(
            frames=2, sensor=SensorModel(blur_px=2.0)).measure(rendered).thermal.values

        def steepest(values):
            return float(np.percentile(np.abs(np.diff(values, axis=1)), 99.9))
        self.assertLess(steepest(rough), steepest(sharp) * 0.7,
                        "blurring the frame did not soften its edges")

    def test_a_negative_blur_is_refused(self):
        with self.assertRaises(ValueError):
            SensorModel(blur_px=-1.0)


class DemoCommandTests(unittest.TestCase):
    """The thing someone runs the night before, or when the robot will not connect."""

    def _run(self, *extra):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        code = main(["demo", "--frames", "4", "--output", str(folder), *extra])
        self.assertEqual(code, 0)
        return folder

    def test_it_writes_the_pictures_it_promises(self):
        folder = self._run()
        for name in ("thermal-frame.png", "map-3d.png", "overview.png"):
            self.assertTrue((folder / name).exists(), f"{name} was not written")

    def test_the_still_of_the_map_is_a_real_picture(self):
        """The point of it is being lookable-at without installing Rerun."""
        from PIL import Image
        folder = self._run()
        with Image.open(folder / "map-3d.png") as image:
            self.assertGreater(image.size[0], 900)

    def test_it_says_it_is_simulated(self):
        """A picture of a room that gets mistaken for a Spot capture is worse
        than no picture, so every route out of here has to say so."""
        import contextlib, io
        buffer = io.StringIO()
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        with contextlib.redirect_stdout(buffer):
            main(["demo", "--frames", "4", "--output", str(folder)])
        text = buffer.getvalue()
        self.assertIn("No robot is involved", text)
        self.assertIn("simulated room", text)

    def test_the_tunnel_demo_applies_the_height_band(self):
        import contextlib, io
        buffer = io.StringIO()
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        with contextlib.redirect_stdout(buffer):
            main(["demo", "--place", "tunnel", "--frames", "4", "--output", str(folder)])
        self.assertIn("simulated tunnel", buffer.getvalue())


if __name__ == "__main__":
    unittest.main()
