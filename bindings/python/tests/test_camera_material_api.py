"""Regressions for public camera descriptor and material interfaces."""

import math
import unittest

import myth


class CameraMaterialApiTests(unittest.TestCase):
    def test_camera_descriptor_edits_are_used_when_attaching(self):
        with myth.Renderer() as renderer:
            renderer.init_headless(32, 24)
            scene = renderer.create_scene()
            msaa = myth.AntiAliasing.msaa(4)

            perspective = myth.PerspectiveCamera(far=7)
            perspective.position = [1, 2, 3]
            perspective.anti_aliasing = msaa
            node = scene.add_camera(perspective)
            self.assertEqual(node.position, [1, 2, 3])
            self.assertEqual(repr(perspective.antialiasing), repr(msaa))
            self.assertEqual(repr(node.camera.antialiasing), repr(msaa))
            self.assertTrue(math.isinf(node.camera.far))

            orthographic = myth.OrthographicCamera()
            orthographic.size = 2.5
            orthographic.near = 0.125
            orthographic.far = 32
            orthographic.position = [4, 5, 6]
            orthographic.antialiasing = msaa
            node = scene.add_camera(orthographic)
            self.assertEqual(node.position, [4, 5, 6])
            self.assertEqual(repr(orthographic.anti_aliasing), repr(msaa))
            self.assertEqual(repr(node.camera.antialiasing), repr(msaa))
            self.assertEqual((node.camera.size, node.camera.near, node.camera.far), (2.5, 0.125, 32))

    def test_texture_methods_accept_documented_call_forms(self):
        with myth.Renderer() as renderer:
            renderer.init_headless(32, 24)
            scene = renderer.create_scene()
            texture = renderer.create_dynamic_texture("test", 1, 1, b"\x80\x80\xff\xff")

            for material in (myth.PhongMaterial(), myth.PhysicalMaterial()):
                scene.add_mesh(myth.BoxGeometry(), material)
                material.set_normal_map(texture)

            shader = myth.ShaderMaterial("test/map", shader_mode="template")
            shader.set_map(tex=texture)
            shader.set_map(texture=texture)
            with self.assertRaises(TypeError):
                shader.set_map(tex=texture, texture=texture)
