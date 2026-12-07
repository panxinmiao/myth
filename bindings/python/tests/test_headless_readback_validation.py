"""GPU regressions for invalid headless and readback dimensions."""

import unittest

import myth


SIZE = (32, 24)
# Larger than any limit exposed by the actual wgpu device.
OVERSIZE = (2**32 - 1, 24)


def setup_scene(renderer):
    scene = renderer.create_scene()
    scene.set_background_color(1, 0, 0)
    scene.active_camera = scene.add_camera(myth.PerspectiveCamera())
    return scene


class HeadlessReadbackValidationTests(unittest.TestCase):
    def test_invalid_size_does_not_prevent_initialization_or_destroy_output(self):
        with myth.Renderer() as renderer:
            for size in ((0, 24), (32, 0)):
                with self.subTest(size=size):
                    with self.assertRaisesRegex(ValueError, "dimensions must be positive"):
                        renderer.init_headless(*size)

            with self.assertRaisesRegex(RuntimeError, "dimensions must be between"):
                renderer.init_headless(*OVERSIZE)

            renderer.init_headless(*SIZE)
            setup_scene(renderer)
            renderer.frame(1 / 60)
            before = renderer.readback_pixels()
            self.assertEqual(len(before), SIZE[0] * SIZE[1] * 4)

            with self.assertRaisesRegex(ValueError, "dimensions must be between"):
                renderer.resize(*OVERSIZE)

            self.assertEqual(renderer.readback_pixels(), before)

    def test_stream_rejects_smaller_and_larger_targets_and_keeps_pending_frames(self):
        with myth.Renderer() as renderer:
            renderer.init_headless(*SIZE)
            scene = setup_scene(renderer)
            stream = renderer.create_readback_stream(buffer_count=1)
            renderer.frame(1 / 60)
            stream.try_submit(renderer)

            scene.set_background_color(0, 1, 0)
            for size in ((16, 12), (48, 36)):
                with self.subTest(size=size):
                    renderer.resize(*size)
                    renderer.frame(1 / 60)
                    for submit in (stream.try_submit, stream.submit_blocking):
                        with self.assertRaisesRegex(RuntimeError, "source dimensions or format"):
                            submit(renderer)
                    self.assertEqual(stream.frames_submitted, 1)

            frames = stream.flush(renderer)
            self.assertEqual([frame["frame_index"] for frame in frames], [0])
            self.assertEqual(len(frames[0]["pixels"]), SIZE[0] * SIZE[1] * 4)
            self.assertGreater(frames[0]["pixels"][0], frames[0]["pixels"][1])

            replacement = renderer.create_readback_stream()
            replacement.submit_blocking(renderer)
            frames = replacement.flush(renderer)
            self.assertEqual([frame["frame_index"] for frame in frames], [0])
            self.assertEqual(len(frames[0]["pixels"]), 48 * 36 * 4)
            self.assertGreater(frames[0]["pixels"][1], frames[0]["pixels"][0])


if __name__ == "__main__":
    unittest.main()
