"""Validate installed Python shadow bindings and real PCF/PCSS area shadows.

From bindings/python after ``maturin develop --release``:
    python examples/headless_shadow_test.py

Requires a supported graphics adapter; no assets or third-party Python packages.
"""

import math

import myth


SETTINGS = {
    "filter": myth.ShadowFilter.PCSS,
    "bias": 0.001,
    "normal_bias": 0.015,
    "map_size": 512,
    "cascade_count": 2,
    "cascade_split_lambda": 0.6,
    "max_shadow_distance": 40.0,
    "light_radius": 0.25,
    "angular_radius": 0.008,
    "blocker_samples": 24,
    "filter_samples": 48,
    "max_filter_radius": 24.0,
}


def assert_settings(config, expected):
    assert isinstance(config, myth.ShadowConfig)
    for key, value in expected.items():
        actual = getattr(config, key)
        if isinstance(value, float):
            assert math.isclose(actual, value, rel_tol=1e-6, abs_tol=1e-7), (key, actual, value)
        else:
            assert actual == value, (key, actual, value)


def exercise_snapshot(light, default_map_size):
    """The same value-object contract applies to descriptors and live handles."""
    initial_enabled = light.cast_shadows
    source = myth.ShadowConfig(**SETTINGS)
    light.shadow = source
    source.map_size = 256
    assert_settings(light.shadow, SETTINGS)
    snapshot = light.shadow
    snapshot.filter = myth.ShadowFilter.PCF
    assert light.shadow.filter == myth.ShadowFilter.PCSS
    light.shadow = snapshot
    assert light.shadow.filter == myth.ShadowFilter.PCF
    light.shadow = None
    assert light.shadow.map_size == default_map_size
    assert light.shadow.filter == myth.ShadowFilter.PCF
    assert light.cast_shadows is initial_enabled


def test_descriptors():
    defaults = myth.ShadowConfig()
    assert defaults.filter == myth.ShadowFilter.PCF
    assert (defaults.map_size, defaults.blocker_samples, defaults.filter_samples) == (2048, 16, 32)
    assert "ShadowFilter.PCSS" in repr(myth.ShadowFilter.PCSS)
    assert "ShadowConfig" in repr(defaults)

    for cls in [myth.DirectionalLight, myth.PointLight, myth.SpotLight, myth.RectAreaLight]:
        default_map_size = 512 if cls is myth.RectAreaLight else 2048
        descriptor = cls()
        assert descriptor.cast_shadows is False
        assert descriptor.shadow.map_size == default_map_size
        exercise_snapshot(descriptor, default_map_size)
        source = myth.ShadowConfig(**SETTINGS)
        descriptor = cls(cast_shadows=True, shadow=source)
        source.light_radius = 99
        assert_settings(descriptor.shadow, SETTINGS)
        assert descriptor.cast_shadows is True

    # Every previously accepted positional argument still means the same thing.
    assert myth.DirectionalLight([1, 1, 1], 2.0, True).cast_shadows is True
    assert myth.PointLight([1, 1, 1], 2.0, 10.0, True).cast_shadows is True
    assert myth.SpotLight([1, 1, 1], 2.0, 10.0, 0.3, 0.5, True).cast_shadows is True
    assert myth.RectAreaLight([1, 1, 1], 2.0, 1.5, 2.5, 10.0).cast_shadows is False


def test_live_area_shadows(mode):
    size = 192
    renderer = myth.Renderer(render_path="basic", clustered_shading=mode)
    renderer.init_headless(size, size)
    try:
        scene = renderer.create_scene()
        scene.set_background_color(0.0, 0.0, 0.0)
        scene.set_ambient_light(0.0, 0.0, 0.0)
        matte = myth.PhysicalMaterial(color=[0.75, 0.75, 0.75], roughness=0.8, metalness=0.0)
        receiver = scene.add_mesh(myth.BoxGeometry(8, 6, 0.1), matte)
        receiver.cast_shadows = False
        receiver.receive_shadows = True
        blocker = scene.add_mesh(myth.BoxGeometry(0.8, 0.8, 0.4), matte)
        blocker.position = [-0.3, 0, 1.8]
        blocker.cast_shadows = True
        camera = scene.add_camera(myth.PerspectiveCamera(fov=50, near=0.1, far=30.0))
        camera.position = [0, 0, 8]
        camera.look_at([0, 0, 0])
        scene.active_camera = camera

        # All live light kinds round-trip every setting and restore defaults.
        for cls in [myth.DirectionalLight, myth.PointLight, myth.SpotLight]:
            descriptor = cls(intensity=0, shadow=myth.ShadowConfig(**SETTINGS))
            component = scene.add_light(descriptor).light
            assert_settings(component.shadow, SETTINGS)
            descriptor.shadow = None
            assert_settings(component.shadow, SETTINGS)
            exercise_snapshot(component, 2048)

        panel = scene.add_light(myth.RectAreaLight(
            intensity=8.0, width=1.4, height=0.8, range=20.0,
            shadow=myth.ShadowConfig(map_size=512),
        ))
        panel.position = [-2, 2, 4]
        panel.look_at([0, 0, 0])
        component = panel.light
        exercise_snapshot(component, 512)

        def capture():
            for _ in range(3):
                renderer.update(1 / 60)
                renderer.render()
            pixels = renderer.readback_pixels()
            assert len(pixels) == size * size * 4
            return [sum(pixels[i:i + 3]) / 3 for i in range(0, len(pixels), 4)]

        unshadowed = capture()
        component.cast_shadows = True
        pcf = capture()
        # The projected receiver shadow lies down/right of the visible blocker;
        # this region excludes the blocker itself and tests actual occlusion.
        receiver_region = [y * size + x for y in range(115, 177) for x in range(103, 168)]
        pcf_shadow_pixels = sum(unshadowed[i] - pcf[i] > 10 for i in receiver_region)
        assert pcf_shadow_pixels > 30, (mode, "PCF must shadow the receiver", pcf_shadow_pixels)

        config = component.shadow
        config.filter = myth.ShadowFilter.PCSS
        component.shadow = config
        pcss = capture()
        pcss_shadow_pixels = sum(unshadowed[i] - pcss[i] > 10 for i in receiver_region)
        assert pcss_shadow_pixels > 30, (mode, "PCSS must shadow the receiver", pcss_shadow_pixels)
        softened_pixels = sum(abs(pcf[i] - pcss[i]) > 5 for i in receiver_region)
        assert softened_pixels > 20, (mode, "PCSS must change the penumbra", softened_pixels)

        # Shadow participation toggles must restore the same unshadowed result.
        blocker.cast_shadows = False
        no_caster = capture()
        assert max(abs(a - b) for a, b in zip(unshadowed, no_caster)) <= 1
        blocker.cast_shadows = True
        component.cast_shadows = False
        disabled = capture()
        assert max(abs(a - b) for a, b in zip(unshadowed, disabled)) <= 1
        print(f"{mode}: PCF shadow pixels={pcf_shadow_pixels}, PCSS={pcss_shadow_pixels}, "
              f"softened={softened_pixels}; live config, caster and light toggles passed")
    finally:
        renderer.dispose()

    try:
        _ = component.shadow
    except RuntimeError:
        pass
    else:
        raise AssertionError("Disposed renderer must invalidate the shadow accessor")


if __name__ == "__main__":
    test_descriptors()
    test_live_area_shadows("force_off")
    test_live_area_shadows("force_on")
    print("PCF/PCSS and area-light Python shadow smoke test passed.")
