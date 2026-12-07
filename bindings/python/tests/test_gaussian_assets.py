"""Resident Gaussian loaders and Renderer ownership regressions."""

import unittest
from pathlib import Path

import myth


ROOT = Path(__file__).resolve().parents[3]
SPZ_FIXTURES = ROOT / "crates/myth_assets/tests/fixtures/spz_v4_producer_pair"
PLY = SPZ_FIXTURES / "playcanvas_3_1_4_sh3_binary.ply"
SPZ = SPZ_FIXTURES / "playcanvas_3_1_4_sh3_splat_transform_raw_rdf.spz"
SOG = ROOT / "tests/fixtures/sog-v2/playcanvas_3_1_4_minimal.sog"
NPZ = ROOT / "examples/assets/3dgs/point_cloud.npz"


class GaussianAssetTests(unittest.TestCase):
    def test_renderer_loads_resident_gaussian_formats(self):
        with myth.Renderer(render_path=myth.RenderPath.HIGH_FIDELITY) as renderer:
            renderer.init_headless(32, 24)
            scene = renderer.create_scene()

            ply = renderer.load_gaussian_ply(str(PLY))
            self.assertEqual((ply.count, ply.sh_degree), (12, 3))
            self.assertEqual(scene.add_gaussian_asset("PLY", ply).name, "PLY")

            if hasattr(myth.Engine, "load_gaussian_npz"):
                npz = renderer.load_gaussian_npz(str(NPZ))
                self.assertGreater(npz.count, 0)
                self.assertEqual(scene.add_gaussian_asset("NPZ", npz).name, "NPZ")

            if hasattr(myth.Engine, "load_gaussian_spz"):
                spz = renderer.load_gaussian_spz(
                    str(SPZ), untagged_source_frame="splat_transform_raw_rdf"
                )
                self.assertEqual((spz.count, spz.sh_degree), (12, 3))
                self.assertEqual(scene.add_gaussian_asset("SPZ", spz).name, "SPZ")
                with self.assertRaisesRegex(ValueError, "untagged_source_frame"):
                    renderer.load_gaussian_spz(str(SPZ), untagged_source_frame="bad")

            if hasattr(myth.Engine, "load_gaussian_sog"):
                sog = renderer.load_gaussian_sog(str(SOG))
                self.assertEqual((sog.count, sog.sh_degree), (16, 0))
                for actual, expected in zip(sog.aabb_min, [-1.0, 0.0, -2.0]):
                    self.assertAlmostEqual(actual, expected, delta=5e-4)
                self.assertEqual(scene.add_gaussian_asset("SOG", sog).name, "SOG")

    def test_gaussian_asset_stays_with_its_renderer(self):
        with myth.Renderer() as first, myth.Renderer() as second:
            first.init_headless(32, 24)
            first_scene = first.create_scene()
            first_asset = first.load_gaussian_ply(str(PLY))

            second.init_headless(32, 24)
            second_scene = second.create_scene()
            second_asset = second.load_gaussian_ply(str(PLY))

            first_asset.color_space = "lin_rec709_display"
            self.assertEqual(first_asset.color_space, "lin_rec709_display")
            self.assertEqual(second_asset.color_space, "srgb_rec709_display")
            with self.assertRaisesRegex(
                ValueError, "GaussianAsset belongs to a different engine"
            ):
                second_scene.add_gaussian_asset("Wrong renderer", first_asset)
            node = first_scene.add_gaussian_asset("Own renderer", first_asset)
            self.assertEqual(node.name, "Own renderer")

            first.dispose()
            self.assertEqual(second_asset.count, 12)
            with self.assertRaisesRegex(RuntimeError, "Engine is no longer available"):
                _ = first_asset.count
