"""Check the Cocoa handle conversion without opening a platform window."""

import ctypes
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch


class GlfwCocoaHandleTests(unittest.TestCase):
    def test_extract_content_view_from_native_window_pointer(self):
        # A 64-bit pointer also catches accidental truncation to a C int.
        base = 1 << 32 if ctypes.sizeof(ctypes.c_void_p) > 4 else 0
        ns_window, selector, ns_view = (base + offset for offset in (0x10, 0x20, 0x30))
        selections, messages = [], []

        @ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_char_p)
        def register_selector(name):
            selections.append(name)
            return selector

        @ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)
        def send_message(receiver, command):
            messages.append((receiver, command))
            return ns_view

        objc = SimpleNamespace(sel_registerName=register_selector, objc_msgSend=send_message)
        glfw = SimpleNamespace(get_cocoa_window=lambda window: ns_window)
        example = Path(__file__).resolve().parents[1] / "examples" / "glfw_demo.py"
        with patch.dict(sys.modules, {"glfw": glfw, "myth": SimpleNamespace()}):
            get_native_window_handles = runpy.run_path(str(example))["get_native_window_handles"]

        with patch.object(sys, "platform", "darwin"), patch.object(ctypes, "CDLL", return_value=objc):
            self.assertEqual(get_native_window_handles(object()), (ns_view, None))

        self.assertEqual(selections, [b"contentView"])
        self.assertEqual(messages, [(ns_window, selector)])
