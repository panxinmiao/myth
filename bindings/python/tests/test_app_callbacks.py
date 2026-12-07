"""Windowed App callback regressions. Each App runs in a fresh process."""

import os
from pathlib import Path
import subprocess
import sys
import textwrap
import unittest

import myth


CALLBACK_FAILURE = textwrap.dedent(
    """\
    import sys
    import traceback

    sys.path.insert(0, sys.argv[1])
    import myth

    class CallbackError(ValueError):
        pass

    failing_callback = sys.argv[2]
    original = CallbackError(failing_callback)
    app = myth.App(title="Myth callback regression")
    calls = []
    scene = None
    cleaned_up = False

    def fail():
        raise original

    @app.init
    def initialize(engine):
        global scene
        scene = engine.create_scene()
        calls.append("init")
        if failing_callback == "init":
            fail()

    @app.update
    def update(engine, frame):
        calls.append("update")
        fail()

    try:
        app.run()
    except CallbackError as error:
        assert error is original
        assert traceback.extract_tb(error.__traceback__)[-1].name == "fail"
    else:
        raise AssertionError("app.run() returned without the callback exception")
    finally:
        cleaned_up = True

    assert cleaned_up
    assert calls == (["init"] if failing_callback == "init" else ["init", "update"]), calls
    try:
        scene.active_camera
    except RuntimeError:
        pass
    else:
        raise AssertionError("the App engine is still registered after failure")
    """
)


@unittest.skipIf(
    sys.platform.startswith("linux")
    and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")),
    "windowed App tests require an active display",
)
class AppCallbackTests(unittest.TestCase):
    def test_callback_error_returns_to_calling_python_code(self):
        module_root = Path(myth.__file__).resolve().parent.parent
        for phase in ("init", "update"):
            with self.subTest(phase=phase):
                result = subprocess.run(
                    [sys.executable, "-c", CALLBACK_FAILURE, str(module_root), phase],
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


class AppPropertiesTests(unittest.TestCase):
    def test_render_path_setter_accepts_the_same_values_as_construction(self):
        app = myth.App(render_path=myth.RenderPath.HIGH_FIDELITY)
        app.render_path = myth.RenderPath.BASIC
        self.assertEqual(app.render_path, "basic")
        app.render_path = "hdr"
        self.assertEqual(app.render_path, "hdr")
