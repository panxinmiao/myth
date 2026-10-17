"""Analyze native/offscreen terrain_ecosystem captures without inferring GPU counters.

Usage: python scripts/analyze-terrain-ecosystem.py <run-directory> [<reference-run>]
Requires numpy and Pillow. Projected grass triangle coverage ignores depth occlusion
and MSAA; it is an overdraw pressure estimate, not measured fragment invocations.
"""
import json
import sys
from pathlib import Path
import numpy as np
from PIL import Image


def projected_grass_coverage(observation, size):
    width, height = size
    eye = np.array([65., 37., 93.])
    target = np.array([65., 2., 31.])
    forward = (target - eye) / np.linalg.norm(target - eye)
    right = np.cross(forward, [0., 1., 0.])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    camera = np.stack([right, up, -forward])
    vertices = np.array([[-.6, 0, 0], [.6, 0, 0], [0, 1.7, 0], [-.3, 0, 0], [.9, 0, 0], [.3, 1.3, 0],
                         [0, 0, -.6], [0, 0, .6], [0, 1.7, 0], [0, 0, -.9], [0, 0, .3], [0, 1.3, -.3]])
    coverage = np.zeros((height, width), dtype=np.uint16)
    tangent = np.tan(np.deg2rad(50) / 2)
    for obj in observation['objects']:
        if obj['kind'] != 'grass':
            continue
        world = np.array(obj['world_matrix']).reshape(4, 4).T
        positions = (np.c_[vertices, np.ones(12)] @ world.T)[:, :3]
        positions = (positions - eye) @ camera.T
        for triangle in positions.reshape(-1, 3, 3):
            if np.any(triangle[:, 2] >= -.1):
                raise ValueError('Near-plane crossing needs clipping; estimate rejected')
            ndc = triangle[:, :2] / (-triangle[:, 2, None] * tangent)
            ndc[:, 0] /= width / height
            screen = (ndc * np.array([1., -1.]) + 1.) * np.array([width, height]) / 2
            lo = np.maximum(np.floor(screen.min(0)).astype(int), 0)
            hi = np.minimum(np.ceil(screen.max(0)).astype(int), [width - 1, height - 1])
            if np.any(lo > hi):
                continue
            x, y = np.meshgrid(np.arange(lo[0], hi[0] + 1) + .5, np.arange(lo[1], hi[1] + 1) + .5)
            edges = []
            for a, b in zip(screen, np.roll(screen, -1, axis=0)):
                edges.append((x - a[0]) * (b[1] - a[1]) - (y - a[1]) * (b[0] - a[0]))
            inside = np.logical_or(np.all(np.array(edges) >= 0, axis=0), np.all(np.array(edges) <= 0, axis=0))
            coverage[lo[1]:hi[1] + 1, lo[0]:hi[0] + 1] += inside
    covered = coverage[coverage > 0]
    return coverage, {'covered_pixels': int(covered.size), 'triangle_pixel_samples': int(coverage.sum()),
                     'mean_layers_on_covered_pixels': float(covered.mean()) if covered.size else 0.,
                     'maximum_layers': int(coverage.max()), 'pixels_with_multiple_layers': int((coverage > 1).sum()),
                     'scope': 'Projected triangle center-sample coverage, before depth tests; not GPU fragment invocations'}


def main():
    directory = Path(sys.argv[1])
    data = json.loads((directory / 'validation.json').read_text(encoding='utf-8'))
    observations = data['observations']
    images = [np.array(Image.open(o['image']).convert('RGBA')) for o in observations]
    coverage, pressure = projected_grass_coverage(observations[0], (images[0].shape[1], images[0].shape[0]))
    heat = np.zeros((*coverage.shape, 3), dtype=np.uint8)
    heat[:, :, 1] = np.minimum(coverage.astype(np.uint32) * 45, 255)
    heat[:, :, 0] = np.minimum(np.maximum(coverage.astype(np.int32) - 1, 0) * 55, 255)
    Image.fromarray(heat).save(directory / 'grass-projected-coverage.png')
    timings = {}
    for o in observations:
        samples = o['timings']
        if data.get('optimized') and data.get('warmup_ms', 0) >= 12000:
            assert len(samples) >= 30, f"Insufficient steady GPU samples: {o['phase']}"
            assert all(s.get('map_errors') == 0 for s in samples), f"GPU readback failed: {o['phase']}"
            assert all(s['lag'] <= 3 for s in samples), f"GPU queue was not bounded: {o['phase']}"
        totals = [s['total_ms'] for s in samples]
        passes = {}
        for sample in samples:
            for p in sample['passes']:
                passes.setdefault(p['name'], []).append(p['ms'])
        timings[o['phase']] = {'samples': len(samples), 'gpu_total_p50_ms': float(np.median(totals)) if totals else None,
                               'gpu_total_p95_ms': float(np.percentile(totals, 95)) if totals else None,
                               'passes_p50_ms': {k: float(np.median(v)) for k, v in passes.items()},
                               'content_prepare_high_water_ms': o['stats']['prepare_high_water_ms']}
    delta = abs(images[6].astype(float) - images[7].astype(float))
    assert delta.mean() < .1, f'Rebase image changed: mean {delta.mean()}'
    reload_delta = abs(images[3].astype(float) - images[5].astype(float))
    assert reload_delta.mean() < .1, f'Reload image changed: mean {reload_delta.mean()}'
    before = { (o['instance'], o['id']): o for o in observations[3]['objects'] }
    after = { (o['instance'], o['id']): o for o in observations[5]['objects'] }
    assert before.keys() == after.keys(), 'Unload/reload changed surviving identity'
    assert len(before) == len(observations[3]['objects']), 'Duplicate visible identity'
    for index in [4, 8]:
        assert observations[index]['linear']['active_gpu_bytes'] == 0
        assert observations[index]['linear']['retired_gpu_bytes'] == 0
    result = {'grass_coverage': pressure, 'timings': timings, 'rebase_rgba_mean': float(delta.mean()),
              'reload_rgba_mean': float(reload_delta.mean()), 'reload_rgba_max': float(reload_delta.max()),
              'rebase_rgba_max': float(delta.max()), 'survivors_preserved': len(before),
              'grass_on_off_rgba_changed_pixels': int(np.any(images[0] != images[1], axis=2).sum())}
    if len(sys.argv) > 2:
        other = json.loads((Path(sys.argv[2]) / 'validation.json').read_text(encoding='utf-8'))
        result['reference_rgba_max'] = [int(abs(image.astype(int) - np.array(Image.open(o['image']).convert('RGBA')).astype(int)).max())
                                         for image, o in zip(images, other['observations'])]
    (directory / 'analysis.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
