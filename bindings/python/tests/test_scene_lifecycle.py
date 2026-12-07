"""Integration tests for scene activation, deletion, and plain scene nodes."""

import os
from pathlib import Path
import subprocess
import sys
import textwrap
import unittest

import myth


SIZE = (32, 24)
DT = 1 / 60


def add_camera(scene):
    camera = scene.add_camera(myth.PerspectiveCamera(position=[0, 0, 3]))
    scene.active_camera = camera
    return camera


class SceneLifecycleTests(unittest.TestCase):
    def assert_frame_colors(self, renderer, corner, center):
        renderer.frame(DT)
        pixels = renderer.readback_pixels()
        width, height = SIZE
        center_offset = 4 * (width * (height // 2) + width // 2)
        for offset, color in ((0, corner), (center_offset, center)):
            rgb = pixels[offset : offset + 3]
            channel = "RGB".index(color)
            self.assertGreater(rgb[channel], 200, tuple(rgb))
            self.assertLess(max(rgb[:channel] + rgb[channel + 1 :]), 55, tuple(rgb))

    def test_reactivate_and_remove_scenes_with_shared_assets(self):
        with myth.Renderer() as renderer:
            renderer.init_headless(*SIZE)
            geometry = myth.BoxGeometry()
            material = myth.UnlitMaterial(color="#0000ff")

            first = renderer.create_scene()
            first.set_background_color(1, 0, 0)
            first_camera = add_camera(first)
            first.add_mesh(geometry, material)
            self.assert_frame_colors(renderer, "R", "B")

            second = renderer.create_scene()
            second.set_background_color(0, 1, 0)
            add_camera(second)
            second.add_mesh(geometry, material)

            self.assert_frame_colors(renderer, "G", "B")
            renderer.set_active_scene(first)
            self.assert_frame_colors(renderer, "R", "B")

            renderer.remove_scene(second)
            self.assert_frame_colors(renderer, "R", "B")
            renderer.remove_scene(first)
            self.assertIsNone(renderer.active_scene())
            renderer.start_recording()
            with self.assertRaisesRegex(RuntimeError, "no frame was submitted"):
                renderer.render_and_record(DT)
            self.assertEqual(renderer.flush_recording(), [])

            replacement = renderer.create_scene()
            replacement.set_background_color(0, 1, 0)
            add_camera(replacement)
            replacement.add_mesh(geometry, material)
            with self.assertRaises(ReferenceError):
                renderer.set_active_scene(first)
            with self.assertRaises(ReferenceError):
                renderer.remove_scene(first)
            with self.assertRaises(ReferenceError):
                _ = first_camera.position
            self.assert_frame_colors(renderer, "G", "B")

    def test_scenes_cannot_be_activated_or_removed_by_another_renderer(self):
        with myth.Renderer() as first, myth.Renderer() as second:
            first.init_headless(*SIZE)
            first_scene = first.create_scene()
            first_scene.set_background_color(1, 0, 0)
            add_camera(first_scene)

            second.init_headless(*SIZE)
            second_scene = second.create_scene()
            second_scene.set_background_color(0, 1, 0)
            add_camera(second_scene)

            with self.assertRaises(ValueError):
                first.set_active_scene(second_scene)
            with self.assertRaises(ValueError):
                first.remove_scene(second_scene)
            self.assert_frame_colors(first, "R", "R")
            self.assert_frame_colors(second, "G", "G")

    def test_plain_node_transforms_its_subtree_and_removal_invalidates_it(self):
        with myth.Renderer() as renderer:
            renderer.init_headless(*SIZE)
            scene = renderer.create_scene()
            scene.set_background_color(1, 0, 0)
            camera = add_camera(scene)
            scene.active_camera = None
            self.assertIsNone(scene.active_camera)
            scene.active_camera = camera
            group = scene.create_node("group")
            nested = scene.create_node()
            mesh = scene.add_mesh(myth.BoxGeometry(), myth.UnlitMaterial(color="#0000ff"))
            mesh.name = "group-member"
            mesh_component = mesh.mesh
            scene.attach(nested, group)
            scene.attach(mesh, nested)

            self.assert_frame_colors(renderer, "R", "B")
            group.position = [10, 0, 0]
            self.assert_frame_colors(renderer, "R", "R")

            other_scene = renderer.create_scene()
            other_node = other_scene.create_node("other")
            with self.assertRaises(ValueError):
                scene.remove_node(other_node)
            self.assertEqual(other_node.name, "other")
            renderer.set_active_scene(scene)
            scene.attach(camera, nested)
            scene.remove_node(group)

            self.assertIsNone(scene.active_camera)
            self.assertIsNone(scene.find_node_by_name("group"))
            self.assertIsNone(scene.find_node_by_name("group-member"))
            for deleted in (group, nested, mesh, camera):
                with self.assertRaises(ReferenceError):
                    _ = deleted.position
            with self.assertRaises(ReferenceError):
                _ = mesh_component.visible
            with self.assertRaises(ReferenceError):
                scene.remove_node(group)

            add_camera(scene)
            self.assert_frame_colors(renderer, "R", "R")
            scene.active_camera = None
            self.assertIsNone(scene.active_camera)


@unittest.skipIf(
    sys.platform.startswith("linux")
    and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")),
    "windowed App tests require an active display",
)
class AppSceneLifecycleTests(unittest.TestCase):
    def test_app_scenes_can_be_reactivated_and_removed_in_update(self):
        script = textwrap.dedent(
            """\
            import sys

            sys.path.insert(0, sys.argv[1])
            import myth

            class Done(Exception):
                pass

            app = myth.App(title="Myth scene lifecycle regression")
            scenes = []

            @app.init
            def initialize(engine):
                for name in ("first", "second"):
                    scene = engine.create_scene()
                    scene.create_node(name)
                    scenes.append(scene)

            @app.update
            def update(engine, frame):
                first, second = scenes
                assert engine.active_scene().find_node_by_name("second") is not None
                engine.set_active_scene(first)
                assert engine.active_scene().find_node_by_name("first") is not None
                engine.remove_scene(second)
                engine.remove_scene(first)
                assert engine.active_scene() is None
                raise Done()

            try:
                app.run()
            except Done:
                pass
            else:
                raise AssertionError("the update callback did not finish its lifecycle checks")
            """
        )
        module_root = Path(myth.__file__).resolve().parent.parent
        result = subprocess.run(
            [sys.executable, "-c", script, str(module_root)],
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
