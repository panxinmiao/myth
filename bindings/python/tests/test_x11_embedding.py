"""Native X11 regression checks for both Renderer display paths."""

import ctypes
import os
from pathlib import Path
import subprocess
import sys
import unittest


def render_x11_window():
    x11 = ctypes.CDLL("libX11.so.6")
    x11.XInitThreads.argtypes = ()
    x11.XInitThreads.restype = ctypes.c_int
    if not x11.XInitThreads():
        raise RuntimeError("Xlib thread initialization failed")

    import myth

    display_type = ctypes.c_void_p
    window_type = ctypes.c_ulong
    x11.XOpenDisplay.argtypes = (ctypes.c_char_p,)
    x11.XOpenDisplay.restype = display_type
    x11.XDefaultRootWindow.argtypes = (display_type,)
    x11.XDefaultRootWindow.restype = window_type
    x11.XCreateSimpleWindow.argtypes = (
        display_type,
        window_type,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint,
        ctypes.c_uint,
        ctypes.c_uint,
        ctypes.c_ulong,
        ctypes.c_ulong,
    )
    x11.XCreateSimpleWindow.restype = window_type
    x11.XMapWindow.argtypes = (display_type, window_type)
    x11.XSync.argtypes = (display_type, ctypes.c_int)
    x11.XDestroyWindow.argtypes = (display_type, window_type)
    x11.XCloseDisplay.argtypes = (display_type,)

    display = x11.XOpenDisplay(None)
    if not display:
        raise RuntimeError("Could not connect to the X11 test display")
    try:
        width, height = 96, 64
        root = x11.XDefaultRootWindow(display)
        window = x11.XCreateSimpleWindow(display, root, 0, 0, width, height, 0, 0, 0)
        try:
            x11.XMapWindow(display, window)
            x11.XSync(display, 0)

            for options in ({"display_handle": display}, {}):
                with myth.Renderer() as renderer:
                    renderer.init_with_handle(window, width, height, **options)
                    scene = renderer.create_scene()
                    scene.active_camera = scene.add_camera(myth.PerspectiveCamera())
                    renderer.frame(1 / 60)
        finally:
            x11.XDestroyWindow(display, window)
    finally:
        x11.XCloseDisplay(display)


@unittest.skipUnless(sys.platform.startswith("linux"), "X11 embedding requires Linux")
class X11EmbeddingTests(unittest.TestCase):
    def test_invalid_handles_are_rejected_before_opening_a_display(self):
        import myth

        with myth.Renderer() as renderer:
            for invalid_window in (0, -1):
                with self.subTest(window=invalid_window):
                    with self.assertRaisesRegex(ValueError, "X11 Window ID"):
                        renderer.init_with_handle(invalid_window, 96, 64)
            with self.assertRaisesRegex(ValueError, "Xlib Display pointer"):
                renderer.init_with_handle(1, 96, 64, display_handle=0)

    @unittest.skipUnless(os.environ.get("DISPLAY"), "requires an X11 display, such as Xvfb")
    def test_vulkan_renders_with_borrowed_and_owned_displays(self):
        import myth

        module_root = Path(myth.__file__).resolve().parent.parent
        env = dict(os.environ, PYTHONPATH=str(module_root), WGPU_BACKEND="vulkan")
        result = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--native-window"],
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    if sys.argv[1:] == ["--native-window"]:
        render_x11_window()
    else:
        unittest.main()
