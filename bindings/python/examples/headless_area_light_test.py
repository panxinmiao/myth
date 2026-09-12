"""Exercise the installed Python AreaLight API and actual GPU illumination.

From bindings/python after ``maturin develop --release``:
    python examples/headless_area_light_test.py

Requires a supported graphics adapter; no external assets or Python packages.
"""

import math

import myth


def assert_close(actual, expected):
    assert math.isclose(actual, expected, rel_tol=1e-6, abs_tol=1e-6), (
        actual, expected
    )


def assert_unshadowed(light):
    assert light.cast_shadows is False
    try:
        light.cast_shadows = True
    except AttributeError:
        pass
    else:
        raise AssertionError("Area-light shadows must not appear writable")


def test_descriptors():
    descriptor = myth.RectAreaLight()
    assert descriptor.color == [1.0, 1.0, 1.0]
    assert (descriptor.intensity, descriptor.width, descriptor.height, descriptor.range) == (
        1.0, 1.0, 1.0, 10.0
    )
    assert "RectAreaLight" in repr(descriptor)
    assert_unshadowed(descriptor)
    try:
        myth.RectAreaLight(cast_shadows=True)
    except TypeError:
        pass
    else:
        raise AssertionError("Area-light constructor must not offer unsupported shadows")


def test_live_rendering(mode):
    renderer = myth.Renderer(render_path="basic", clustered_shading=mode)
    renderer.init_headless(128, 128)
    try:
        scene = renderer.create_scene()
        scene.set_background_color(0.0, 0.0, 0.0)
        scene.set_ambient_light(0.0, 0.0, 0.0)
        scene.add_mesh(
            myth.BoxGeometry(2, 2, 1),
            myth.PhysicalMaterial(color=[0.7, 0.7, 0.7], roughness=0.6, metalness=0.0),
        )
        camera = scene.add_camera(myth.PerspectiveCamera(fov=45, near=0.1, far=50.0))
        camera.position = [0, 0, 5]
        camera.look_at([0, 0, 0])
        scene.active_camera = camera

        # Existing light kinds must still produce their original typed proxies.
        for descriptor, component_type in [
            (myth.DirectionalLight(intensity=0), myth.DirectionalLightComponent),
            (myth.PointLight(intensity=0), myth.PointLightComponent),
            (myth.SpotLight(intensity=0), myth.SpotLightComponent),
        ]:
            assert isinstance(scene.add_light(descriptor).light, component_type)

        descriptor = myth.RectAreaLight(
            color=[1.0, 0.8, 0.6], intensity=3.0, width=2.0, height=1.5, range=10.0,
        )
        node = scene.add_light(descriptor)
        node.position = [0, 0, 3]
        component = node.light
        assert isinstance(component, myth.RectAreaLightComponent)
        assert_unshadowed(component)

        # Scene creation copies descriptor data; subsequent edits use live proxies.
        descriptor.intensity = 99.0
        assert_close(component.intensity, 3.0)
        for actual, expected in zip(component.color, [1.0, 0.8, 0.6]):
            assert_close(actual, expected)
        for name, expected in [
            ("intensity", 1.5), ("width", 2.5), ("height", 2.0), ("range", 12.0)
        ]:
            setattr(component, name, expected)
            assert_close(getattr(node.light, name), expected)
        component.color = [0.6, 0.8, 1.0]
        for actual, expected in zip(node.light.color, [0.6, 0.8, 1.0]):
            assert_close(actual, expected)

        def center_brightness():
            for _ in range(3):
                renderer.update(1 / 60)
                renderer.render()
            pixels = renderer.readback_pixels()
            assert len(pixels) == 128 * 128 * 4
            channels = [
                pixels[4 * (y * 128 + x) + channel]
                for y in range(56, 72)
                for x in range(56, 72)
                for channel in range(3)
            ]
            return sum(channels) / len(channels)

        lit = center_brightness()
        component.intensity = 0.0
        dark = center_brightness()
        assert lit > dark + 20, (mode, "light must illuminate the box", lit, dark)

        component.intensity = 1.5
        component.width = component.height = 0.25
        small = center_brightness()
        assert small < lit - 10, (mode, "panel size must change energy", lit, small)

        component.width, component.height = 2.5, 2.0
        node.rotate_y(math.pi)
        backside = center_brightness()
        assert abs(backside - dark) <= 1, (mode, "only local -Z emits", backside, dark)
        node.look_at([0, 0, 0])
        assert center_brightness() > dark + 20

        for invalid_range in [0.0, float("nan"), float("inf")]:
            component.range = invalid_range
            invalid = center_brightness()
            assert abs(invalid - dark) <= 1, (mode, invalid_range, invalid, dark)
        component.range = 12.0
        assert center_brightness() > dark + 20

        print(f"{mode}: Python descriptors, live edits, sidedness, size and invalid range passed")
    finally:
        renderer.dispose()

    try:
        _ = component.intensity
    except RuntimeError:
        pass
    else:
        raise AssertionError("A disposed renderer must not leave a usable component")


if __name__ == "__main__":
    test_descriptors()
    test_live_rendering("force_off")
    test_live_rendering("force_on")
    print("Area-light Python smoke test passed.")
