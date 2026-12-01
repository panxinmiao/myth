"""Render Aperture Study with Myth's 0.4 Python bindings and an offscreen GPU target.

From the repository root:
    python bindings/python/examples/aperture_study.py --view cover --output cover.png
    python bindings/python/examples/aperture_study.py --view macro --output detail.png

All geometry is procedural. The environment is the original Prism Folio studio HDR.
"""

import argparse
import math
from pathlib import Path
import struct
import zlib

import myth
from __asset_utils import get_asset


def make_blade(inner_radius, outer_radius, count, twist, depth, lip):
    """Sweep one curved metal sheet through a fraction of the ring."""
    pitch = math.tau / count

    def point(u, v):
        radius = inner_radius + (outer_radius - inner_radius) * u
        arch = math.sin(math.pi * u)
        offset = v - 0.5
        angle = twist * (1.0 - u) ** 1.4 + pitch * offset * (0.23 + 0.53 * arch**0.6)
        z = depth * arch**0.9 + lip * offset * (0.4 + 0.6 * arch)
        # The rounded cross section catches thin reflections from the softboxes.
        z += lip * 0.42 * (1 - (2 * v - 1) ** 4) * (0.35 + 0.65 * arch)
        return radius * math.cos(angle), radius * math.sin(angle), z

    positions = []
    normals = []
    uvs = []
    indices = []
    rows, columns = 48, 16
    for row in range(rows + 1):
        u = row / rows
        for column in range(columns + 1):
            v = column / columns
            positions.extend(point(u, v))
            uvs.extend((u, v))

            # Cross the two local surface tangents to obtain a smooth unit normal.
            u0 = point(max(0, u - 0.001), v)
            u1 = point(min(1, u + 0.001), v)
            v0 = point(u, v - 0.001)
            v1 = point(u, v + 0.001)
            ux, uy, uz = (b - a for a, b in zip(u0, u1))
            vx, vy, vz = (b - a for a, b in zip(v0, v1))
            normal = (uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx)
            length = math.sqrt(sum(component * component for component in normal))
            normals.extend(component / length for component in normal)

            if row < rows and column < columns:
                start = row * (columns + 1) + column
                below = start + columns + 1
                indices.extend((start, below, below + 1, start, below + 1, start + 1))

    blade = myth.Geometry()
    blade.set_positions(positions)
    blade.set_normals(normals)
    blade.set_uvs(uvs)
    blade.set_indices(indices)
    return blade


def add_sculpture(scene):
    def metal(color, roughness):
        return myth.PhysicalMaterial(
            color=color, metalness=0.9, roughness=roughness, side="double"
        )

    silver = metal("#bbc5cf", 0.2)
    copper = metal("#e69562", 0.25)
    graphite = metal("#566779", 0.32)
    ceramic = myth.PhysicalMaterial(color="#273649", roughness=0.36, metalness=0.52)
    glow = myth.PhysicalMaterial(
        color="#d34614", emissive="#ff631d", emissive_intensity=3.2
    )

    # Each layer has a different radius, blade count, twist and relief.
    layers = [
        (48, 1.00, 3.02,  0.97, 0.47, 0.320, -0.12, silver),
        (38, 0.62, 1.43, -0.70, 0.24, 0.140,  0.04, copper),
        (28, 0.32, 0.76,  0.74, 0.12, 0.075,  0.11, graphite),
    ]
    for count, inner, outer, twist, depth, lip, z, material in layers:
        geometry = make_blade(inner, outer, count, twist, depth, lip)
        for index in range(count):
            node = scene.add_mesh(geometry, material)
            node.rotate_z(index * math.tau / count)
            node.position = [0, 0, z]

    rings = [
        (3.00, 0.036, -0.12, graphite),
        (3.13, 0.065, -0.14, ceramic),
        (3.17, 0.021, -0.08, silver),
        (3.24, 0.012, -0.17, copper),
        (1.10, 0.020,  0.06, graphite),
        (0.65, 0.021,  0.18, glow),
        (0.31, 0.030,  0.19, silver),
        (0.28, 0.015,  0.20, copper),
    ]
    for radius, tube, z, material in rings:
        node = scene.add_mesh(myth.TorusGeometry(radius, tube, 16, 200), material)
        node.rotate_x(math.pi / 2)
        node.position = [0, 0, z]

    hub = scene.add_mesh(myth.SphereGeometry(0.31, 48, 32), graphite)
    hub.scale = [1, 1, 0.5]
    hub.position = [0, 0, 0.16]
    disk = scene.add_mesh(myth.CylinderGeometry(3.24, 0.24, 200), ceramic)
    disk.rotate_x(math.pi / 2)
    disk.position = [0, 0, -0.32]

    major_tick = myth.BoxGeometry(0.009, 0.07, 0.009), copper
    minor_tick = myth.BoxGeometry(0.009, 0.038, 0.009), graphite
    for index in range(160):
        angle = math.tau * index / 160
        geometry, material = major_tick if index % 5 == 0 else minor_tick
        tick = scene.add_mesh(geometry, material)
        tick.rotate_z(angle - math.pi / 2)
        tick.position = [3.09 * math.cos(angle), 3.09 * math.sin(angle), -0.07]

    bolt_geometry = myth.CylinderGeometry(0.045, 0.025, 8)
    socket_geometry = myth.CylinderGeometry(0.019, 0.026, 6)
    for index in range(8):
        angle = math.tau * (index + 0.5) / 8
        x, y = 3.19 * math.cos(angle), 3.19 * math.sin(angle)
        bolt = scene.add_mesh(bolt_geometry, silver)
        bolt.rotate_x(math.pi / 2)
        bolt.position = [x, y, -0.12]
        socket = scene.add_mesh(socket_geometry, ceramic)
        socket.rotate_x(math.pi / 2)
        socket.position = [x, y, -0.118]


VIEWS = {
    # Camera position, look target, and preferred image dimensions.
    "overview": ([2.5, -1.1, 9.0], [0, 0, 0],      (1920, 1080)),
    "macro":    ([4.5, -2.1, 3.5], [0.7, 0, 0.12],  (1920, 1080)),
    "cover":    ([1.75, -1.85, 8.3], [-2.7, 0, 1.55], (2400, 1000)),
}


def render(view, width, height):
    environment_path = get_asset("prism_folio/studio.hdr")
    renderer = myth.Renderer(render_path=myth.RenderPath.HIGH_FIDELITY)
    renderer.init_headless(width, height)
    try:
        scene = renderer.create_scene()
        scene.set_background_color(0.005, 0.008, 0.016)
        scene.set_ambient_light(0.013, 0.017, 0.026)
        scene.set_tone_mapping("agx_punchy", exposure=0.88)
        scene.set_bloom(True, strength=0.04, radius=0.006)
        scene.set_ssao_enabled(True)
        scene.set_ssao_radius(0.18)
        scene.set_ssao_intensity(1.1)
        scene.set_environment_map(renderer.load_hdr_texture(environment_path))
        scene.set_environment_intensity(0.22)

        add_sculpture(scene)
        backdrop = scene.add_mesh(
            myth.BoxGeometry(100, 100, 0.2), myth.UnlitMaterial(color="#04060a")
        )
        backdrop.position = [0, 0, -0.6]

        # Position, RGB, intensity, width and height of the four studio softboxes.
        lights = [
            ([-4, 3, 3.2],  [0.76, 0.90, 1.00], 9, 4.2, 1.60),
            ([3, 2, 0.95],  [1.00, 0.36, 0.12], 9, 3.1, 0.50),
            ([-1, -4, 2.0], [0.27, 0.46, 1.00], 4, 4.3, 1.20),
            ([2, -2, 5.0],  [1.00, 0.85, 0.70], 2, 2.0, 0.25),
        ]
        for position, color, intensity, panel_width, panel_height in lights:
            panel = myth.RectAreaLight(
                color=color, intensity=intensity, width=panel_width,
                height=panel_height, range=30,
            )
            node = scene.add_light(panel)
            node.position = position
            node.look_at([0, 0, 0])

        camera = scene.add_camera(myth.PerspectiveCamera(fov=38, near=0.05, far=60))
        position, target, _ = VIEWS[view]
        camera.position = position
        camera.look_at(target)
        camera.camera.antialiasing = myth.AntiAliasing.msaa_fxaa(4)
        scene.active_camera = camera
        for _ in range(24):
            renderer.frame(1 / 60)
        return renderer.readback_pixels()
    finally:
        renderer.dispose()


def write_png(path, width, height, rgba):
    """Encode the engine's RGBA8 readback using only the standard library."""
    if len(rgba) != width * height * 4:
        raise ValueError("Unexpected byte count for the RGBA8 readback")

    def chunk(tag, data):
        size = struct.pack("!I", len(data))
        checksum = struct.pack("!I", zlib.crc32(tag + data))
        return size + tag + data + checksum

    stride = width * 4
    # PNG filter type zero preserves the engine's four channel values verbatim.
    rows = b"".join(b"\0" + rgba[i : i + stride] for i in range(0, len(rgba), stride))
    header = struct.pack("!2I5B", width, height, 8, 6, 0, 0, 0)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as output:
        output.write(b"\x89PNG\r\n\x1a\n")
        output.write(chunk(b"IHDR", header))
        output.write(chunk(b"IDAT", zlib.compress(rows, 6)))
        output.write(chunk(b"IEND", b""))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--view", choices=VIEWS, default="overview")
    parser.add_argument("--output", type=Path, default=Path("aperture.png"))
    parser.add_argument("--width", type=int, help="Image width in pixels")
    parser.add_argument("--height", type=int, help="Image height in pixels")
    args = parser.parse_args()

    default_width, default_height = VIEWS[args.view][2]
    width = default_width if args.width is None else args.width
    height = default_height if args.height is None else args.height
    if width <= 0 or height <= 0:
        parser.error("Image dimensions must be positive")
    write_png(args.output, width, height, render(args.view, width, height))
    print(f"Saved {args.view} at {width} × {height} to {args.output}")


if __name__ == "__main__":
    main()
