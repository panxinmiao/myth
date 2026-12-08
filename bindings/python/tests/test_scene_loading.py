"""Read-only Python rendering of current Scene IO documents and relative assets."""

import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest
import zlib

import myth


SIZE = (32, 24)
RED = (255, 0, 0)
GREEN = (0, 255, 0)
BLUE = (0, 0, 255)


def solid_png(rgb):
    def chunk(kind, data):
        return (
            struct.pack(">I", len(data)) + kind + data
            + struct.pack(">I", zlib.crc32(kind + data))
        )

    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(b"\0" + bytes(rgb)))
        + chunk(b"IEND", b"")
    )


def scene_settings(background):
    color = [v / 255 for v in background] + [1.0]
    return {
        "environment": {
            "texture": None, "intensity": 1.0, "rotation": 0.0,
            "ambient": [0.0, 0.0, 0.0], "base_cube_size": 32, "pmrem_size": 32,
        },
        "background": {"mode": "color", "color": color},
        "background_uniforms": {
            "color_top": color, "color_bottom": color, "rotation": 0.0, "intensity": 1.0,
        },
        "tone_mapping": {
            "mode": "linear", "exposure": 1.0, "gamma": 1.0, "contrast": 1.0,
            "saturation": 1.0, "chromatic_aberration": 0.0, "film_grain": 0.0,
            "lut_texture": None, "lut_contribution": 1.0, "vignette_color": [0.0] * 3,
            "vignette_intensity": 0.0, "vignette_smoothness": 0.5,
        },
        "bloom": {
            "enabled": False, "strength": 0.04, "radius": 0.005,
            "max_mip_levels": 6, "karis_average": True,
        },
        "ssao": {
            "enabled": False, "radius": 0.5, "bias": 0.025, "intensity": 1.0,
            "sample_count": 32, "samples": [[0.0] * 4 for _ in range(64)],
        },
        "ssgi": {
            "enabled": False, "quality": "high", "ray_params": [1.0, 6.0, 0.2, 0.12],
            "reprojection_params": [0.12, 0.85, 0.15, 0.75],
            "lighting_params": [1.0, 0.0, 32.0, 0.35],
            "merge_params": [32.0, 32.0, 0.82, 1.0], "clamp_gamma": 1.25,
            "firefly_luma_limit": 20.0, "max_steps": 16, "checkerboard_enabled": 0,
            "atrous_passes": 3, "atrous_step_size": 1, "thickness_heuristic_enabled": 1,
        },
        "ssr": {
            "enabled": False, "quality": "high", "ray_params": [1.0, 16.0, 0.15, 0.05],
            "reprojection_params": [0.1, 0.86, 0.12, 0.14],
            "fade_params": [0.76, 0.98, -0.04, 0.22],
            "shading_params": [0.7, 0.0, 24.0, 0.3], "variance_gamma": 1.25,
            "firefly_luma_limit": 20.0, "max_steps": 24, "spatial_filter_enabled": 1,
            "spatial_radius": 1, "half_resolution_enabled": 1,
        },
        "ssss_enabled": False,
    }


def scene_node(id_, name, *, translation=(0, 0, 0), **components):
    return {
        "id": id_, "name": name, "visible": True, "children": [], "split_primitive": False,
        "transform": {
            "translation": translation, "rotation": [0, 0, 0, 1], "scale": [1, 1, 1],
        },
        **components,
    }


def write_scene(directory, camera_name, *, background, albedo):
    """Write a minimal v12 document using the current Scene IO JSON schema."""
    directory.mkdir()
    texture_uri = "stage.mythscene.assets/albedo.png"
    if albedo is not None:
        texture_path = directory / texture_uri
        texture_path.parent.mkdir()
        texture_path.write_bytes(solid_png(albedo))

    document = {
        "format": "myth-scene", "version": 12,
        "assets": {
            "box": {"kind": "geometry", "data": {"type": "box", "size": [1, 1, 1]}},
            "albedo": {
                "kind": "texture",
                "data": {
                    "type": "image", "uri": texture_uri,
                    "color_space": "srgb", "mipmaps": False,
                },
            },
            "surface": {
                "kind": "material",
                "data": {
                    "type": "unlit",
                    "data": {
                        "parameters": {"color": [1, 1, 1, 1], "opacity": 1.0},
                        "auto_sync_texture_to_uniforms": True,
                        "textures": {"map": {"asset": "albedo"}},
                    },
                },
            },
        },
        "nodes": [
            scene_node("model", "Textured box", mesh={
                "geometry": "box", "material": "surface", "name": "Box", "visible": True,
                "cast_shadows": False, "receive_shadows": False, "render_order": 0,
            }),
            scene_node("camera", camera_name, translation=(0, 0, 3), camera={
                "name": camera_name, "projection": "perspective", "fov_radians": 0.8,
                "aspect": SIZE[0] / SIZE[1], "near": 0.1, "far": None, "ortho_size": 10,
                "anti_aliasing": {"mode": "none"},
            }),
        ],
        "roots": ["model", "camera"], "active_camera": "camera",
        "settings": scene_settings(background),
    }
    path = directory / "stage.mythscene"
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def snapshot(directory):
    return {
        path.relative_to(directory): (path.read_bytes(), path.stat().st_mtime_ns)
        for path in directory.rglob("*") if path.is_file()
    }


class SceneLoadingTests(unittest.TestCase):
    def assert_frame(self, renderer, *, background, center):
        renderer.frame(1 / 60)
        pixels = renderer.readback_pixels()
        width, height = SIZE
        self.assertEqual(len(pixels), width * height * 4)
        center_offset = 4 * (width * (height // 2) + width // 2)
        for offset, expected in ((0, background), (center_offset, center)):
            self.assertTrue(
                all(abs(a - b) <= 8 for a, b in zip(pixels[offset:offset + 3], expected)),
                (tuple(pixels[offset:offset + 3]), expected),
            )

    def test_read_only_load_resolves_relative_assets_and_preserves_scene_switching(self):
        with TemporaryDirectory() as temp, myth.Renderer() as renderer:
            directory = Path(temp)
            first_path = write_scene(directory / "first", "First lens", background=BLUE, albedo=RED)
            second_path = write_scene(directory / "second", "Second lens", background=RED, albedo=GREEN)
            before = snapshot(directory)
            renderer.init_headless(*SIZE)

            first = renderer.load_scene(str(first_path))
            self.assertEqual(renderer.active_scene().active_camera.name, "First lens")
            self.assertEqual(first.active_camera.position, [0, 0, 3])
            self.assertIsNotNone(first.find_node_by_name("Textured box").mesh)
            self.assert_frame(renderer, background=BLUE, center=RED)

            second = renderer.load_scene(str(second_path))
            self.assertEqual(renderer.active_scene().active_camera.name, "Second lens")
            self.assert_frame(renderer, background=RED, center=GREEN)

            procedural = renderer.create_scene()
            procedural.set_background_color(0, 0, 1)
            procedural.active_camera = procedural.add_camera(
                myth.PerspectiveCamera(position=[0, 0, 3])
            )
            texture = renderer.create_dynamic_texture(
                "procedural-color", 1, 1, bytes((*GREEN, 255))
            )
            geometry = myth.BoxGeometry()
            material = myth.UnlitMaterial()
            material.set_map(texture)
            procedural.add_mesh(geometry, material)
            self.assert_frame(renderer, background=BLUE, center=GREEN)
            with self.assertRaises(ValueError):
                first.add_mesh(geometry, material)
            with self.assertRaises(ValueError):
                first.set_environment_map(texture)

            renderer.set_active_scene(first)
            self.assert_frame(renderer, background=BLUE, center=RED)
            renderer.set_active_scene(second)
            self.assert_frame(renderer, background=RED, center=GREEN)
            renderer.set_active_scene(procedural)
            self.assert_frame(renderer, background=BLUE, center=GREEN)
            self.assertEqual(snapshot(directory), before)

    def test_missing_scene_asset_leaves_the_active_scene_usable(self):
        with TemporaryDirectory() as temp, myth.Renderer() as renderer:
            directory = Path(temp)
            valid = write_scene(directory / "good", "Valid lens", background=BLUE, albedo=RED)
            missing = write_scene(directory / "bad", "Missing asset", background=RED, albedo=None)
            before = snapshot(directory)
            renderer.init_headless(*SIZE)
            renderer.load_scene(str(valid))

            with self.assertRaises(RuntimeError):
                renderer.load_scene(str(missing))
            self.assertEqual(renderer.active_scene().active_camera.name, "Valid lens")
            self.assert_frame(renderer, background=BLUE, center=RED)
            self.assertEqual(snapshot(directory), before)
