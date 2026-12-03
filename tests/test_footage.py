"""Real geometry with an invented thermal channel, and the seam between them.

Every test here builds its own tiny sequence on disk. None of them touches the
footage in `data/`, which is a 1.2 GB download that is not in this repository
and will not be on the machine running these.

What is worth testing is the seam. The radiometry is invented and arguing with
its constants in a test would only pin the invention in place. What must not
move is which half is measured: that a pose nobody recorded is dropped rather
than guessed, that depth holes are filled for the thermal render and kept in
the frame the mapper reads, that a warm place behind a wall stays behind it,
and that nothing anywhere calls the thermal channel a measurement.
"""

import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scope.data import Intrinsics
from thermal.footage import (FREIBURG2, Footage, FootageSource, HeatSource,
                             Radiometry, _camera_points, _emissivity,
                             _fill_depth, _normals, _upright, Pose,
                             plant_sources, render_apparent)


def _quaternion(R: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation
    return Rotation.from_matrix(R).as_quat()


class SequenceOnDisk:
    """A handful of frames in the TUM layout, enough to exercise the loader."""

    def __init__(self, root: Path, *, frames: int = 4, name: str = "rgbd_dataset_freiburg2_fake",
                 depth_m: float = 2.5, rate_hz: float = 10.0,
                 size: tuple[int, int] = (64, 48)):
        from PIL import Image

        self.root = root / name
        (self.root / "rgb").mkdir(parents=True)
        (self.root / "depth").mkdir(parents=True)
        self.width, self.height = size
        self.intrinsics = Intrinsics(self.width, self.height, 50.0, 50.0, 31.5, 23.5)

        rgb_rows, depth_rows, poses = [], [], []
        for index in range(frames):
            stamp = 1000.0 + index / rate_hz
            colour = np.full((self.height, self.width, 3), 120, np.uint8)
            Image.fromarray(colour).save(self.root / "rgb" / f"{stamp:.4f}.png")
            counts = np.full((self.height, self.width), int(depth_m * 5000), np.uint16)
            Image.fromarray(counts).save(self.root / "depth" / f"{stamp:.4f}.png")
            rgb_rows.append(f"{stamp:.4f} rgb/{stamp:.4f}.png")
            depth_rows.append(f"{stamp:.4f} depth/{stamp:.4f}.png")
            # Camera upright and level: optical Y is world -Z, optical Z is
            # world +Y, so it drives forward along +Y looking ahead.
            R = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])
            q = _quaternion(R)
            poses.append(f"{stamp:.4f} 0 {0.2 * index:.4f} 1.0 "
                         f"{q[0]:.6f} {q[1]:.6f} {q[2]:.6f} {q[3]:.6f}")

        (self.root / "rgb.txt").write_text("# colour\n" + "\n".join(rgb_rows) + "\n")
        (self.root / "depth.txt").write_text("# depth\n" + "\n".join(depth_rows) + "\n")
        (self.root / "groundtruth.txt").write_text(
            "# ground truth\n" + "\n".join(poses) + "\n")

    def drop_pose_block(self, keep: int) -> None:
        """Leave only the first `keep` poses, the way a mocap rig loses markers."""
        lines = (self.root / "groundtruth.txt").read_text().splitlines()
        head = [l for l in lines if l.startswith("#")]
        body = [l for l in lines if not l.startswith("#")]
        (self.root / "groundtruth.txt").write_text("\n".join(head + body[:keep]) + "\n")


class _OnDisk(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)


class LoadingTests(_OnDisk):
    """Reading a sequence, and refusing to invent the parts that are missing."""

    def test_a_sequence_loads_with_poses_paired_to_images(self):
        made = SequenceOnDisk(self.tmp, frames=5)
        footage = Footage.load(made.root)
        self.assertEqual(len(footage), 5)
        self.assertEqual(footage.dropped, 0)
        for shot in footage.shots:
            self.assertEqual(shot.T_world_camera.shape, (4, 4))
            self.assertTrue(np.isfinite(shot.T_world_camera).all())

    def test_a_full_size_sequence_keeps_the_published_calibration(self):
        made = SequenceOnDisk(self.tmp, frames=2, size=(640, 480))
        footage = Footage.load(made.root)
        self.assertEqual(footage.intrinsics, FREIBURG2)
        self.assertFalse(footage.rescaled)

    def test_the_camera_calibration_comes_from_the_directory_name(self):
        made = SequenceOnDisk(self.tmp, name="rgbd_dataset_freiburg3_fake",
                              size=(640, 480))
        self.assertAlmostEqual(Footage.load(made.root).intrinsics.fx, 535.4)

    def test_a_resized_sequence_has_its_calibration_resized_with_it(self):
        """A table calibrated for the full frame projects a resized copy wrong,
        and wrongly in a way nothing downstream can notice."""
        made = SequenceOnDisk(self.tmp, frames=2, size=(320, 240))
        footage = Footage.load(made.root)
        self.assertTrue(footage.rescaled)
        self.assertEqual((footage.intrinsics.width, footage.intrinsics.height),
                         (320, 240))
        self.assertAlmostEqual(footage.intrinsics.fx, FREIBURG2.fx / 2)
        self.assertIn("calibration scaled", footage.describe())

    def test_an_unrecognised_sequence_asks_rather_than_guesses(self):
        made = SequenceOnDisk(self.tmp, name="some_other_camera")
        with self.assertRaises(ValueError) as caught:
            Footage.load(made.root)
        self.assertIn("which Freiburg camera", str(caught.exception))
        # And it loads once told.
        footage = Footage.load(made.root, intrinsics=made.intrinsics)
        self.assertEqual(footage.intrinsics, made.intrinsics)

    def test_a_frame_with_no_pose_is_dropped_and_counted(self):
        """A guessed pose puts a real finding in an invented place."""
        made = SequenceOnDisk(self.tmp, frames=6)
        made.drop_pose_block(keep=2)
        footage = Footage.load(made.root)
        self.assertEqual(len(footage), 2)
        self.assertEqual(footage.dropped, 4)

    def test_a_sequence_with_nothing_usable_raises(self):
        made = SequenceOnDisk(self.tmp, frames=3)
        made.drop_pose_block(keep=0)
        with self.assertRaises(ValueError):
            Footage.load(made.root)

    def test_stride_decimates_the_recording(self):
        made = SequenceOnDisk(self.tmp, frames=8)
        self.assertEqual(len(Footage.load(made.root, stride=4)), 2)

    def test_describe_says_what_was_dropped_and_how_level_it_was(self):
        made = SequenceOnDisk(self.tmp, frames=4)
        made.drop_pose_block(keep=3)
        said = Footage.load(made.root).describe()
        self.assertIn("1 frames dropped", said)
        self.assertIn("level to within", said)


class UprightTests(unittest.TestCase):
    """Height is read off world Z downstream, so the world has to be turned."""

    def test_a_level_camera_puts_world_up_on_z(self):
        # Optical Y (down) points along world -Z already.
        R = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])
        T = np.eye(4)
        T[:3, :3] = R
        lift, tilt = _upright([Pose(0.0, T)])
        self.assertLess(tilt, 1e-6)
        np.testing.assert_allclose(lift @ np.array([0.0, 0.0, 1.0]),
                                   [0.0, 0.0, 1.0], atol=1e-9)

    def test_a_world_with_up_on_y_is_rotated_onto_z(self):
        # Optical Y (down) points along world -Y, so world up is +Y.
        R = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])
        T = np.eye(4)
        T[:3, :3] = R
        lift, _ = _upright([Pose(0.0, T)])
        np.testing.assert_allclose(lift @ np.array([0.0, 1.0, 0.0]),
                                   [0.0, 0.0, 1.0], atol=1e-9)

    def test_a_camera_that_wandered_reports_how_far(self):
        """The evidence for the assumption, not a silent correction."""
        from scipy.spatial.transform import Rotation
        base = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])
        poses = []
        for angle in (-12.0, 0.0, 12.0):
            T = np.eye(4)
            T[:3, :3] = base @ Rotation.from_euler("x", angle, degrees=True).as_matrix()
            poses.append(Pose(0.0, T))
        _, tilt = _upright(poses)
        self.assertGreater(tilt, 10.0)
        self.assertLess(tilt, 14.0)


class DepthTests(unittest.TestCase):
    """Holes belong to the depth sensor, not to the camera being simulated."""

    def test_holes_are_filled_from_the_nearest_measured_pixel(self):
        depth = np.full((20, 20), 3.0)
        depth[5:10, 5:10] = 0.0
        filled, reach = _fill_depth(depth)
        self.assertEqual(int((filled <= 0).sum()), 0)
        np.testing.assert_allclose(filled, 3.0)
        self.assertEqual(float(reach[0, 0]), 0.0)
        self.assertGreater(float(reach[7, 7]), 2.0)

    def test_a_frame_with_no_depth_at_all_does_not_divide_by_nothing(self):
        filled, reach = _fill_depth(np.zeros((8, 8)))
        self.assertTrue((filled > 0).all())
        self.assertTrue((reach > 0).all())

    def test_heat_does_not_follow_depth_that_was_borrowed_from_far_away(self):
        """A tripod leg in front of a warm wall must not inherit the wall.

        The leg is where the depth sensor drops out, so without this the
        thermal render paints whatever is three metres behind it straight onto
        it, and the detector then finds a hot stripe in the shape of a pole.
        """
        rgb, depth, K, T = _wall()
        depth[:, 28:36] = 0.0                     # a pole-shaped dropout
        source = HeatSource("joint", _ahead(T, 0.0, 0.0, 3.0), 0.6, 30.0)
        apparent, _ = render_apparent(rgb, depth, K, T, (source,), Radiometry(), 0.0)
        middle = depth.shape[0] // 2
        on_the_wall = float(apparent[middle, 20])
        in_the_gap = float(apparent[middle, 32])
        self.assertGreater(on_the_wall, 25.0)
        self.assertLess(in_the_gap, on_the_wall - 5.0)

    def test_normals_face_the_camera(self):
        K = Intrinsics(40, 30, 30.0, 30.0, 19.5, 14.5)
        points = _camera_points(np.full((30, 40), 2.0), K)
        normals = _normals(points)
        np.testing.assert_allclose(normals[15, 20], [0.0, 0.0, -1.0], atol=1e-6)


class AppearanceTests(unittest.TestCase):
    """The emissivity guess, which is a guess about a pixel."""

    def test_bright_desaturated_pixels_are_called_metal(self):
        rgb = np.full((4, 4, 3), 120, np.uint8)
        rgb[0, 0] = 240
        rgb[1, 1] = 10
        radiometry = Radiometry()
        e = _emissivity(rgb, radiometry)
        self.assertAlmostEqual(float(e[0, 0]), radiometry.metal_emissivity)
        self.assertAlmostEqual(float(e[1, 1]), radiometry.dark_emissivity)
        self.assertAlmostEqual(float(e[2, 2]), radiometry.default_emissivity)

    def test_a_saturated_bright_pixel_is_not_metal(self):
        rgb = np.zeros((2, 2, 3), np.uint8)
        rgb[:, :] = (240, 40, 40)
        radiometry = Radiometry()
        self.assertAlmostEqual(float(_emissivity(rgb, radiometry)[0, 0]),
                               radiometry.default_emissivity)


# Optical Y (down) onto world -Z, optical Z (forward) onto world +Y: a level
# camera in a Z-up world. The orientation matters more than it looks. Point the
# optical axis along world Z instead and the ambient height gradient turns into
# a range gradient, which quietly swamps every other term in the render.
LEVEL = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])


def _wall(distance_m: float = 3.0, size: tuple[int, int] = (48, 64)):
    """A level camera at the origin facing a flat wall `distance_m` ahead."""
    K = Intrinsics(size[1], size[0], 50.0, 50.0, (size[1] - 1) / 2, (size[0] - 1) / 2)
    depth = np.full(size, distance_m, np.float32)
    rgb = np.full((*size, 3), 120, np.uint8)
    T = np.eye(4)
    T[:3, :3] = LEVEL
    return rgb, depth, K, T


def _ahead(T: np.ndarray, x: float, y: float, z: float) -> np.ndarray:
    """A point given in the camera's optical frame, put into the world."""
    return T[:3, :3] @ np.array([x, y, z]) + T[:3, 3]


class RenderTests(unittest.TestCase):
    """What the invented half does, stated as behaviour rather than constants."""

    def test_a_heat_source_raises_the_surface_it_sits_on(self):
        rgb, depth, K, T = _wall()
        source = HeatSource("joint", _ahead(T, 0.0, 0.0, 3.0), 0.2, 25.0)
        apparent, owner = render_apparent(rgb, depth, K, T, (source,), Radiometry(), 0.0)
        middle = apparent[depth.shape[0] // 2, depth.shape[1] // 2]
        self.assertGreater(middle, apparent[0, 0] + 10.0)
        self.assertGreater(int((owner == 0).sum()), 0)
        self.assertEqual(int((owner > 0).sum()), 0)

    def test_a_source_behind_the_wall_stays_behind_it(self):
        """Occlusion comes free: the heat is sampled where the surface is."""
        rgb, depth, K, T = _wall(distance_m=2.0)
        far = HeatSource("hidden", _ahead(T, 0.0, 0.0, 6.0), 0.2, 40.0)
        apparent, owner = render_apparent(rgb, depth, K, T, (far,), Radiometry(), 0.0)
        # Against the same frame with nothing planted at all. Comparing against
        # a flat field would only measure the ambient height gradient, which is
        # there either way.
        bare, _ = render_apparent(rgb, depth, K, T, (), Radiometry(), 0.0)
        np.testing.assert_allclose(apparent, bare, atol=1e-4)
        self.assertEqual(int((owner >= 0).sum()), 0)

    def test_a_reflective_patch_reads_hot_without_being_hot(self):
        """The phantom the detector has to survive, produced rather than placed."""
        rgb, depth, K, T = _wall()
        rgb[10:20, 10:20] = 245                       # bright, desaturated: "metal"
        source = HeatSource("joint", _ahead(T, 0.3, 0.0, 3.0), 0.5, 30.0)
        radiometry = Radiometry()
        hot = render_apparent(rgb, depth, K, T, (source,), radiometry, 0.0)[0]
        plain = render_apparent(np.full_like(rgb, 120), depth, K, T, (source,),
                                radiometry, 0.0)[0]
        self.assertGreater(float(hot[15, 15]), float(plain[15, 15]) + 0.5)

    def test_distance_pulls_a_surface_toward_ambient(self):
        """Read at the centre pixel, which sits at camera height either way, so
        this is the range term and not the height gradient."""
        radiometry = Radiometry()
        readings = []
        for distance in (1.5, 6.0):
            rgb, depth, K, T = _wall(distance_m=distance)
            source = HeatSource("joint", _ahead(T, 0.0, 0.0, distance), 0.4, 20.0)
            apparent, _ = render_apparent(rgb, depth, K, T, (source,), radiometry, 0.0)
            readings.append(float(apparent[depth.shape[0] // 2, depth.shape[1] // 2]))
        self.assertLess(readings[1], readings[0])

    def test_height_lifts_the_whole_field_not_one_region(self):
        """The error an absolute threshold cannot survive and a difference can."""
        rgb, depth, K, T = _wall()
        radiometry = Radiometry()
        low = render_apparent(rgb, depth, K, T, (), radiometry, 0.0)[0]
        high = render_apparent(rgb, depth, K, T, (), radiometry, -2.0)[0]
        self.assertGreater(float(high.mean()), float(low.mean()) + 1.0)
        self.assertAlmostEqual(float(np.ptp(high)), float(np.ptp(low)), places=3)

    def test_the_truth_mask_names_the_strongest_source(self):
        rgb, depth, K, T = _wall()
        near = HeatSource("near", _ahead(T, -0.4, 0.0, 3.0), 0.2, 30.0)
        far = HeatSource("far", _ahead(T, 0.4, 0.0, 3.0), 0.2, 30.0)
        _, owner = render_apparent(rgb, depth, K, T, (near, far), Radiometry(), 0.0)
        self.assertEqual(set(np.unique(owner).tolist()), {-1, 0, 1})


class SourceTests(_OnDisk):
    """The frames that reach the detector, and what they admit to being."""

    def _source(self, **options) -> FootageSource:
        made = SequenceOnDisk(self.tmp, frames=5)
        footage = Footage.load(made.root, intrinsics=made.intrinsics)
        sources = (HeatSource("joint", footage.shots[0].T_world_camera[:3, 3]
                              + np.array([0.0, 2.0, 0.0]), 0.3, 25.0),)
        return FootageSource(footage, sources, **options)

    def test_every_frame_validates(self):
        for frame in self._source():
            frame.validate()

    def test_the_thermal_channel_never_claims_to_be_measured(self):
        frame = self._source().frame_at(0)
        self.assertEqual(frame.thermal.source, "SIMULATED")

    def test_the_rgbd_channel_names_the_footage_it_came_from(self):
        frame = self._source().frame_at(0)
        self.assertIn("TUM RGB-D", frame.rgbd.source)
        self.assertIn("freiburg2", frame.rgbd.source)

    def test_the_frame_the_mapper_reads_keeps_its_depth_holes(self):
        """Filled depth is for the thermal render only. The map must show the
        places where nothing was measured, not a plausible guess at them."""
        made = SequenceOnDisk(self.tmp, frames=2)
        footage = Footage.load(made.root, intrinsics=made.intrinsics)
        rgb, depth = footage.images(0)
        depth[5:15, 5:15] = 0.0
        footage.images = lambda index, _r=rgb, _d=depth: (_r, _d)
        source = FootageSource(footage, (HeatSource(
            "joint", np.array([0.0, 2.0, 1.0]), 0.3, 20.0),))
        frame = source.frame_at(0)
        self.assertEqual(int((frame.rgbd.depth_m == 0).sum()), 100)
        self.assertTrue(np.isfinite(frame.thermal.values).all())
        self.assertAlmostEqual(frame.truth["depth_measured_fraction"],
                               1 - 100 / depth.size, places=5)

    def test_the_status_says_which_half_is_invented(self):
        status = self._source().status()
        self.assertIn("SIMULATED", status["thermal"])
        self.assertIn("measured", status["geometry"])
        self.assertTrue(any("invented" in warning for warning in status["warnings"]))

    def test_the_sensor_array_must_match_the_footage(self):
        from thermal.sensor import SensorModel
        made = SequenceOnDisk(self.tmp, frames=2)
        footage = Footage.load(made.root, intrinsics=made.intrinsics)
        with self.assertRaises(ValueError):
            FootageSource(footage, (), sensor=SensorModel(width=640, height=512))

    def test_run_stops_at_max_frames_and_reports_each_one(self):
        seen = []
        frames = self._source().run(max_frames=3, on_frame=seen.append)
        self.assertEqual(len(frames), 3)
        self.assertEqual(len(seen), 3)

    def test_frames_caps_the_walk(self):
        self.assertEqual(len(self._source(frames=2)), 2)


class PlantingTests(_OnDisk):
    """Heat goes on surfaces the footage really has, or nowhere."""

    def test_sources_land_on_measured_surfaces(self):
        made = SequenceOnDisk(self.tmp, frames=6, depth_m=3.0)
        footage = Footage.load(made.root, intrinsics=made.intrinsics)
        sources = plant_sources(footage, 3)
        self.assertEqual(len(sources), 3)
        for source in sources:
            nearest = min(np.linalg.norm(source.position_m - shot.T_world_camera[:3, 3])
                          for shot in footage.shots)
            self.assertLess(nearest, 5.0)

    def test_nothing_in_range_is_said_rather_than_placed_anyway(self):
        # 12 m is past the 5 m a source may be planted at, and still inside
        # what a 16-bit depth PNG at 5000 counts per metre can hold.
        made = SequenceOnDisk(self.tmp, frames=3, depth_m=12.0)
        footage = Footage.load(made.root, intrinsics=made.intrinsics)
        with self.assertRaises(ValueError) as caught:
            plant_sources(footage, 2)
        self.assertIn("no frame had a surface", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
