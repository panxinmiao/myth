"""Integration tests for isolated scenes and Renderer lifetimes."""

import unittest
from pathlib import Path

import myth


SIZE = (32, 24)
MESHOPT_ASSET = Path(__file__).resolve().parents[3] / "examples/assets/cute_girl.glb"


def add_camera(scene, name, fov):
    node = scene.add_camera(myth.PerspectiveCamera(fov=fov))
    node.name = name
    scene.active_camera = node
    return node


class SceneOwnershipTests(unittest.TestCase):
    def test_scene_and_camera_stay_bound_when_the_active_scene_changes(self):
        with myth.Renderer() as renderer:
            renderer.init_headless(*SIZE)
            first = renderer.create_scene()
            first_camera = add_camera(first, "first", 40)
            first_component = first_camera.camera

            second = renderer.create_scene()
            second_camera = add_camera(second, "second", 70)
            first_camera.position = [1, 2, 3]
            self.assertEqual(first.find_node_by_name("first").position, [1, 2, 3])
            self.assertNotEqual(second_camera.position, first_camera.position)
            self.assertEqual(first.active_camera.name, "first")
            self.assertEqual(renderer.active_scene().active_camera.name, "second")
            first_component.fov = 50
            self.assertAlmostEqual(first_camera.camera.fov, 50, places=4)
            self.assertAlmostEqual(second_camera.camera.fov, 70, places=4)

            with self.assertRaisesRegex(ValueError, "different scene"):
                second.active_camera = first_camera
            with self.assertRaisesRegex(ValueError, "different scene"):
                first.attach(first_camera, second_camera)

    def test_renderers_reject_foreign_resources_and_expire_only_their_own_handles(self):
        with myth.Renderer() as first, myth.Renderer() as second:
            first.init_headless(*SIZE)
            first_scene = first.create_scene()
            first_camera = add_camera(first_scene, "first", 40)
            stream = first.create_readback_stream()
            texture = first.create_dynamic_texture("white", 1, 1, b"\xff\xff\xff\xff")
            geometry = myth.BoxGeometry()
            material = myth.UnlitMaterial()
            material.set_map(texture)

            second.init_headless(*SIZE)
            second_scene = second.create_scene()
            second_camera = add_camera(second_scene, "second", 70)
            # Realize both lazy descriptors in the first engine even though the
            # second renderer was initialized most recently.
            node = first_scene.add_mesh(geometry, material)
            self.assertIsNotNone(node.mesh)
            texture.update_data(b"\x00\x00\x00\xff")
            with self.assertRaisesRegex(ValueError, "Geometry belongs to a different engine"):
                second_scene.add_mesh(geometry, myth.UnlitMaterial())
            with self.assertRaisesRegex(ValueError, "Material belongs to a different engine"):
                second_scene.add_mesh(myth.BoxGeometry(), material)
            with self.assertRaisesRegex(ValueError, "Texture belongs to a different engine"):
                second_scene.set_environment_map(texture)
            with self.assertRaisesRegex(ValueError, "Readback stream belongs to a different engine"):
                stream.try_submit(second)

            first.dispose()
            first.init_headless(*SIZE)
            replacement = add_camera(first.create_scene(), "replacement", 55)
            self.assertEqual(replacement.name, "replacement")
            self.assertEqual(second_camera.name, "second")
            with self.assertRaisesRegex(RuntimeError, "Engine is no longer available"):
                _ = first_camera.position
            with self.assertRaisesRegex(RuntimeError, "Engine is no longer available"):
                material.opacity = 0.5

            second.dispose()
            self.assertEqual(replacement.name, "replacement")

    def test_load_meshopt_glb_creates_meshes_in_the_receiving_scene(self):
        with myth.Renderer() as renderer:
            renderer.init_headless(*SIZE)
            first = renderer.create_scene()
            model = renderer.load_gltf(str(MESHOPT_ASSET))
            model.name = "meshopt_model"
            second = renderer.create_scene()

            mesh = first.find_node_by_name("Object_7")
            self.assertIsNotNone(mesh)
            self.assertIsNotNone(mesh.mesh)
            self.assertEqual(first.find_node_by_name("meshopt_model").name, model.name)
            self.assertIsNone(second.find_node_by_name("Object_7"))
