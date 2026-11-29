"""GPU readback regressions for Renderer.render_and_record."""

import unittest

import myth


SIZE = (32, 24)
DT = 1 / 60

# A red source becomes blue and a green source becomes red. Witness the
# installed hook in the recorded image as well as the source changing.
ROTATE_RGB = """
@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var linear_sampler: sampler;

@vertex fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let corners = array(vec2f(-1, -1), vec2f(3, -1), vec2f(-1, 3));
    return vec4f(corners[i], 0, 1);
}

@fragment fn fs_main() -> @location(0) vec4<f32> {
    let color = textureSample(source, linear_sampler, vec2f(0.5));
    return vec4f(color.gbr, 1);
}
"""


def add_camera(scene):
    scene.active_camera = scene.add_camera(myth.PerspectiveCamera(fov=45, near=0.1))


class RecordingOutputTests(unittest.TestCase):
    def observed_frames(self, frames, size=SIZE):
        width, height = size
        center = 4 * (width * (height // 2) + width // 2)
        observed = []
        for frame in frames:
            pixels = frame["pixels"]
            self.assertEqual(len(pixels), width * height * 4)
            rgb = pixels[center : center + 3]
            self.assertGreater(max(rgb) - sorted(rgb)[1], 64, tuple(rgb))
            observed.append((frame["frame_index"], "RGB"[rgb.index(max(rgb))]))
        return observed

    def test_missing_camera_leaves_no_recording_frame(self):
        for post_effect in (False, True):
            with self.subTest(post_effect=post_effect), myth.Renderer() as renderer:
                renderer.init_headless(*SIZE)
                if post_effect:
                    renderer.add_fullscreen_post_pass(
                        myth.FullscreenPostPass(
                            "Rotate RGB", "test/recording/rotate_rgb", ROTATE_RGB
                        )
                    )
                scene = renderer.create_scene()
                scene.set_background_color(1, 0, 0)
                add_camera(scene)
                renderer.start_recording()
                self.assertIsNone(renderer.render_and_record(DT))

                # Switching to an empty active scene removes the camera while
                # leaving the same GPU target and recording stream allocated.
                scene = renderer.create_scene()
                self.assertIsNone(scene.active_camera)
                error = None
                try:
                    renderer.render_and_record(DT)
                except RuntimeError as exc:
                    error = exc

                add_camera(scene)
                scene.set_background_color(0, 1, 0)
                self.assertIsNone(renderer.render_and_record(DT))
                a, b = ("B", "R") if post_effect else ("R", "G")
                self.assertEqual(
                    self.observed_frames(renderer.flush_recording()), [(0, a), (1, b)]
                )
                self.assertRegex(str(error), "no frame was submitted")

    def test_resize_rejects_an_incompatible_recording(self):
        with myth.Renderer() as renderer:
            renderer.init_headless(*SIZE)
            scene = renderer.create_scene()
            add_camera(scene)
            scene.set_background_color(1, 0, 0)
            renderer.start_recording()
            renderer.render_and_record(DT)

            # A minimized target keeps its allocation, including the previous pixels.
            renderer.resize(0, 0)
            with self.assertRaisesRegex(RuntimeError, "no frame was submitted"):
                renderer.render_and_record(DT)

            larger = (48, 32)
            renderer.resize(*larger)
            scene.set_background_color(0, 1, 0)
            with self.assertRaisesRegex(RuntimeError, "recording dimensions or format"):
                renderer.render_and_record(DT)
            self.assertEqual(self.observed_frames(renderer.flush_recording()), [(0, "R")])

            renderer.start_recording()
            renderer.render_and_record(DT)
            self.assertEqual(
                self.observed_frames(renderer.flush_recording(), larger), [(0, "G")]
            )

    def test_reinitialized_renderer_records_on_its_new_device(self):
        with myth.Renderer() as renderer:
            renderer.init_headless(*SIZE)
            renderer.start_recording()
            renderer.dispose()
            renderer.init_headless(*SIZE)
            scene = renderer.create_scene()
            add_camera(scene)
            scene.set_background_color(0, 1, 0)
            renderer.start_recording()
            renderer.render_and_record(DT)
            self.assertEqual(self.observed_frames(renderer.flush_recording()), [(0, "G")])


if __name__ == "__main__":
    unittest.main()
