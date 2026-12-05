#!/usr/bin/env python3
"""Prepare the official ORCA Bistro exterior for the Myth desktop showcase.

Run with a Python containing Pillow, and Blender 5.2.1 LTS. Download the source
archive from https://developer.nvidia.com/bistro into the ignored staging folder
first. Source DDS RGB packing is documented in the original README: Specular is
occlusion/roughness/metallic, and normals use the DirectX green-channel convention.
The GLB embeds shared PNG images once and retains every source exterior triangle.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import struct
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / '.local-showcase/bistro'
DEFAULT_OUTPUT = ROOT / 'examples/assets/bistro'
OUTPUT = DEFAULT_OUTPUT
RECIPE_VERSION = 2
SOURCE_URL = 'https://developer.nvidia.com/bistro'
SOURCE_PAGE = 'https://developer.nvidia.com/orca/amazon-lumberyard-bistro'
ARCHIVE_SHA256 = '0d50e3c724c6c5da19f8eb99ad3f53e36fec37ffa2df9621f9ccf0603f3934e1'
EXTERIOR_FBX_SHA256 = '471991629c7e35a88338c48f3565390ad19cc5d1d7c7e067fc2a60b4f3b5f195'


def digest(path):
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def srgb(value):
    return value / 12.92 if value <= .04045 else ((value + .055) / 1.055) ** 2.4


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')


def postprocess_lights(lights, camera_position=(-20.1138, 4.1275, 4.9390)):
    """One analytic light per lantern fixture; keep actual string bulbs apart."""
    lanterns = {}
    output = []
    for light in lights:
        obj = light['name'].split(':')[0]
        material = light['source_material']
        if material == 'LanternEmissive' and obj.startswith('Lantern_Wind'):
            lanterns.setdefault(obj, []).append(light)
            continue
        if material == 'Emissive_StreetLight' and 'building' in obj.lower():
            light.update(kind='spot', target=[light['position'][0], light['position'][1]-5, light['position'][2]],
                         inner_cone=.55, outer_cone=1.05, range=9,
                         aim_source='building-mounted lamp: downward night spotlight')
        output.append(light)
    for obj, components in lanterns.items():
        light = dict(components[0])
        light.update(name=obj+':LanternEmissive:combined', kind='point', intensity=65, range=9,
                     position=[sum(item['position'][axis] for item in components)/len(components) for axis in range(3)],
                     cast_shadows=any(item['cast_shadows'] for item in components),
                     source_component_count=sum(item.get('source_component_count', 1) for item in components))
        output.append(light)
    # The source splits a streetlamp's glass and pole into separate meshes with
    # differently named emissive materials. Match only this audited pair, using
    # one-to-one nearest spatial matches; actual string bulbs stay independent.
    canonical = [(index, light) for index, light in enumerate(output) if light['source_material'] == 'Emissive_StreetLight']
    white = [(index, light) for index, light in enumerate(output) if light['source_material'] == 'Paris_StringLights_01_White_Color']
    candidates = sorted((sum((a-b)**2 for a,b in zip(main['position'], alias['position'])), main_index, alias_index)
                        for main_index, main in canonical for alias_index, alias in white
                        if sum((a-b)**2 for a,b in zip(main['position'], alias['position'])) < .5**2)
    matched_main, removed_alias = set(), set()
    for distance_squared, main_index, alias_index in candidates:
        if main_index in matched_main or alias_index in removed_alias:
            continue
        main, alias = output[main_index], output[alias_index]
        main['intensity'] = 65
        main['cast_shadows'] = main['cast_shadows'] or alias['cast_shadows']
        main['source_aliases'] = sorted(set(main.get('source_aliases', []) + [alias['name']]))
        main.setdefault('source_alias_distances_m', {})[alias['name']] = round(math.sqrt(distance_squared), 6)
        matched_main.add(main_index)
        removed_alias.add(alias_index)
    output = [light for index, light in enumerate(output) if index not in removed_alias]
    # Refill the fixed budget from unique physical streetlamps after aliases
    # have been removed. Preserve other explicitly requested fixture candidates.
    shadow_candidates = sorted((light for light in output if light['cast_shadows'] or light['source_material'] == 'Emissive_StreetLight'),
                               key=lambda light: sum((a-b)**2 for a,b in zip(light['position'], camera_position)))[:6]
    for light in output:
        light['cast_shadows'] = light in shadow_candidates
    return output


def texture_stage(source, max_size):
    from PIL import Image, ImageOps, ImageStat
    import numpy as np
    prepared = STAGE / 'textures'
    prepared.mkdir(parents=True, exist_ok=True)
    result = {}
    # Only exterior materials, obtained from the FBX without decoding DDS images.
    inspection = json.loads((STAGE / 'inspection.json').read_text())
    stems = {Path(n['image']).stem for m in inspection['materials']
             for n in m['nodes'] if n.get('image')}
    # Some source emissive materials omit their texture connection in FBX.
    for material in inspection['materials']:
        name = material['name'].replace('.DoubleSided', '')
        if (source / 'Textures' / (name + '_Emissive.dds')).exists():
            stems.add(name + '_Emissive')
    decoded_bytes = 0
    for stem in sorted(stems):
        path = source / 'Textures' / (stem + '.dds')
        with Image.open(path) as original:
            im = original.convert('RGBA')
        kind = 'normal' if stem.endswith('_Normal') else 'orm' if stem.endswith('_Specular') else 'emissive' if stem.endswith('_Emissive') else 'base'
        # A 1k runtime texture budget keeps the complete scene below 2 GiB of
        # decoded GPU images. All source 2k DDS files remain in local staging.
        im.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
        if kind == 'normal':
            r, g, b, a = im.split()
            g = ImageOps.invert(g)
            # Bistro normal DDS files are BC5 two-channel maps. Decoders return
            # a zero blue channel; reconstruct tangent-space positive Z instead
            # of treating zero as a backwards-facing normal.
            if b.getextrema()[1] == 0:
                x = np.asarray(r, dtype=np.float32) / 127.5 - 1
                y = np.asarray(g, dtype=np.float32) / 127.5 - 1
                z = np.sqrt(np.maximum(0, 1-x*x-y*y))
                b = Image.fromarray(np.rint((z*.5+.5)*255).astype(np.uint8))
            im = Image.merge('RGBA', (r, g, b, a))
        extrema = im.getextrema()
        uniform = all(a == b for a, b in extrema)
        alpha_min, alpha_max = extrema[3]
        means = ImageStat.Stat(im).mean
        entry = dict(kind=kind, width=im.width, height=im.height,
                     recipe_version=RECIPE_VERSION, max_texture_size=max_size,
                     alpha_min=alpha_min / 255, alpha_max=alpha_max / 255,
                     mean=[v / 255 for v in means], uniform=uniform)
        if uniform:
            entry['constant'] = [a / 255 for a, _ in extrema]
        else:
            if kind != 'base' or alpha_min == 255:
                im = im.convert('RGB')
            data_path = prepared / (stem + '.png')
            im.save(data_path, compress_level=6)
            entry['path'] = str(data_path)
            entry['sha256'] = digest(data_path)
            decoded_bytes += im.width * im.height * 4
        result[stem] = entry
    write_json(STAGE / 'texture_manifest.json', result)
    print('TEXTURES', len(result), 'decoded with mipmaps MiB', round(decoded_bytes * 4 / 3 / 1024**2), flush=True)
    return result


def blender_worker(args):
    import bpy
    from mathutils import Vector
    bpy.ops.wm.read_factory_settings(use_empty=True)
    source = Path(args.source_dir)
    if digest(STAGE / 'Bistro_v5_2.zip') != ARCHIVE_SHA256:
        raise SystemExit('Official source archive changed; preserve it and review before preparing a new version.')
    bpy.ops.import_scene.fbx(filepath=str(source / 'BistroExterior.fbx'), use_image_search=False)
    if args.inspect_worker:
        inspection = dict(source_fbx_sha256=digest(source / 'BistroExterior.fbx'), materials=[dict(name=m.name, nodes=[dict(image=n.image.filepath if n.type == 'TEX_IMAGE' and n.image else None)
                         for n in m.node_tree.nodes] if m.node_tree else []) for m in bpy.data.materials])
        write_json(STAGE / 'inspection.json', inspection)
        print('INSPECTION_COMPLETE', len(inspection['materials']), flush=True)
        return

    def conv(v):
        return [round(v.x, 6), round(v.z, 6), round(-v.y, 6)]

    camera = next(o for o in bpy.data.objects if o.type == 'CAMERA')
    source_camera = dict(name=camera.name, position=conv(camera.matrix_world.translation),
                         target=conv(camera.matrix_world.translation + camera.matrix_world.to_quaternion() @ Vector((0, 0, -10))),
                         vertical_fov_degrees=math.degrees(camera.data.angle_y), focal_length_mm=camera.data.lens)
    manifest_path = OUTPUT / 'scene_manifest.json'
    previous_manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    lights = []
    for obj in bpy.data.objects:
        if obj.type != 'MESH':
            continue
        mesh = obj.data
        for slot, material in enumerate(mesh.materials):
            if not material:
                continue
            name = material.name.replace('.DoubleSided', '')
            # White street-lamp bulbs are called White_Color in the original,
            # even though only their string-light counterparts say Emissive.
            is_lamp = ('Emissive' in name and name != 'Spotlight_Emissive') or (name == 'Paris_StringLights_01_White_Color' and 'StreetLight' in obj.name) or name in {'MASTER_Light_Bulb', 'Bistro_Sign_Letters'}
            if not is_lamp:
                continue
            indices = set()
            adjacency = {}
            for polygon in mesh.polygons:
                if polygon.material_index != slot:
                    continue
                vertices = list(polygon.vertices)
                indices.update(vertices)
                for a, b in zip(vertices, vertices[1:] + vertices[:1]):
                    adjacency.setdefault(a, set()).add(b)
                    adjacency.setdefault(b, set()).add(a)
            components = []
            while indices:
                component = {indices.pop()}
                todo = list(component)
                while todo:
                    vertex = todo.pop()
                    for neighbor in adjacency.get(vertex, ()):
                        if neighbor in indices:
                            indices.remove(neighbor)
                            component.add(neighbor)
                            todo.append(neighbor)
                components.append(component)
            # Disconnected front/back sign faces should illuminate once.
            centers = []
            for component in components:
                center = sum((obj.matrix_world @ mesh.vertices[i].co for i in component), Vector()) / len(component)
                if any((center - old[0]).length < .3 for old in centers):
                    continue
                face_normal = sum((polygon.normal * polygon.area for polygon in mesh.polygons
                                   if polygon.material_index == slot and polygon.vertices[0] in component), Vector())
                face_normal = obj.matrix_world.to_3x3().inverted().transposed() @ face_normal
                centers.append((center, face_normal))
            for i, (center, face_normal) in enumerate(centers):
                string = 'StringLight_Wind' in obj.name
                sign = 'Shopsign' in name or name == 'Bistro_Sign_Letters'
                color = [1.0, .71, .34]
                if string:
                    color = next((c for key, c in [('Orange', [1, .68, .21]), ('Red', [1, .015, .004]), ('Green', [.015, 1, .004]), ('Blue', [.018, .065, 1]), ('Pink', [1, .005, .7]), ('White', [1, .91, .73])] if key in name), color)
                elif sign:
                    color = [.01, 1, .004] if 'Pharmacy' in name else [1, .012, .004]
                elif 'Spotlight' in name:
                    color = [1, .87, .65]
                intensity = 10 if string else 30 if sign else 95 if 'StreetLight' in obj.name else 65
                light = dict(name=f'{obj.name}:{name}:{i}', kind='point', position=conv(center), color=color,
                                   intensity=intensity, range=5 if string else 9 if sign else 15,
                                   cast_shadows=not string and not sign, source_material=name)
                if name == 'Spotlight_Glass_Emissive':
                    # These are rectangular fixtures under cornices/awnings,
                    # not omnidirectional facade floodlights. Area-weighted
                    # source face normals supply the emission direction.
                    if face_normal.length_squared > 1e-10:
                        direction = face_normal.normalized()
                        light['source_surface_normal'] = conv(direction)
                        if direction.z > 0:
                            direction = -direction
                        if direction.z > -.25:
                            direction.z = -1
                            direction.normalize()
                        light['aim_source'] = 'area-weighted source emissive face normal, downward hemisphere'
                    else:
                        direction = Vector((0, 0, -1))
                        light['aim_source'] = 'downward fallback for cancelling source face normals'
                    light.update(kind='spot', intensity=50, range=8,
                                 target=conv(center+direction*2), inner_cone=.35, outer_cone=.8)
                elif name == 'MASTER_Light_Bulb':
                    light.update(intensity=8, range=4, cast_shadows=False)
                elif name == 'Emissive_StreetLight':
                    light['range'] = 12
                elif name == 'LanternEmissive':
                    light['range'] = 9
                elif name == 'Paris_StringLights_01_White_Color' and 'StreetLight' in obj.name:
                    light['range'] = 12
                lights.append(light)

    # Close sign letters share one local illumination source; each letter keeps
    # its own visible emissive geometry. Cube shadows are limited to six nearby
    # architectural lamps on the reference street.
    merged = []
    for light in lights:
        if light['source_material'] == 'Bistro_Sign_Letters':
            match = next((old for old in merged if old['source_material'] == 'Bistro_Sign_Letters' and
                          sum((a-b)**2 for a,b in zip(old['position'],light['position'])) < 25), None)
            if match:
                match['position'] = [(a+b)/2 for a,b in zip(match['position'],light['position'])]
                continue
            light['range'] = 4
            light['intensity'] = 14
        merged.append(light)
    lights = postprocess_lights(merged, previous_manifest.get('camera', {}).get('position', [-20.1138,4.1275,4.9390]))

    # Use the reference's cafe-facing street direction. This initial camera is
    # explicitly a reconstruction; the original opposite-end camera is retained.
    manifest = dict(schema=1, asset='bistro_exterior.glb', coordinate_system='glTF right-handed Y-up, metres',
                    source_camera=source_camera,
                    camera=previous_manifest.get('camera', dict(position=[-20.1138, 4.1275, 4.9390], target=[-8.5338, 4.3958, -11.3653], vertical_fov_degrees=43.7059,
                                calibration='Four approximate reference-image landmarks: streetlamp top/base, menu board and Vespa; advanced 0.5m to clear source metal trim.')),
                    lights=lights, source=dict(page=SOURCE_PAGE, download=SOURCE_URL, asset='Amazon Lumberyard Bistro v5.2',
                    original_fbx_unit='centimetres; Blender FBX importer applies 0.01', blender_to_gltf='[x,y,z] -> [x,z,-y]',
                    original_sun_excluded=True), triangle_count=sum(len(p.vertices)-2 for o in bpy.data.objects if o.type=='MESH' for p in o.data.polygons))
    write_json(OUTPUT / 'scene_manifest.json', manifest)
    print('MANIFEST', manifest['triangle_count'], 'triangles,', len(lights), 'lights', flush=True)
    if args.manifest_only:
        print('MANIFEST_ONLY_COMPLETE: GLB, textures and HDR left unchanged', flush=True)
        return
    # Export placeholders to avoid decoding hundreds of source DDS images in
    # Blender. The controller writes the documented PBR material JSON directly.
    for obj in list(bpy.data.objects):
        if obj.type in {'LIGHT', 'CAMERA'}:
            bpy.data.objects.remove(obj, do_unlink=True)
    for material in bpy.data.materials:
        if material.node_tree:
            material.node_tree.nodes.clear()
        material.use_nodes = False
    for image in list(bpy.data.images):
        bpy.data.images.remove(image)
    bpy.ops.export_scene.gltf(filepath=str(STAGE / 'geometry.glb'), export_format='GLB',
                              export_materials='EXPORT', export_yup=True, export_normals=True,
                              export_tangents=True, export_cameras=False, export_lights=False,
                              export_animations=False, export_extras=False)
    # Keep a small radiance HDR image for low-intensity night environment light.
    environment = bpy.data.images.load(str(source / 'san_giuseppe_bridge_4k.hdr'), check_existing=True)
    environment.scale(1024, 512)
    environment.file_format = 'HDR'
    environment.filepath_raw = str(OUTPUT / 'environment.hdr')
    environment.save()
    print('BLENDER_COMPLETE', flush=True)


def patch_glb(textures):
    data = (STAGE / 'geometry.glb').read_bytes()
    json_len = struct.unpack_from('<I', data, 12)[0]
    document = json.loads(data[20:20 + json_len])
    binary = bytearray(data[28 + json_len:])
    del data
    images, gltf_textures, dedup = [], [], {}
    material_report = []

    def texture(stem):
        entry = textures.get(stem)
        if not entry or entry['uniform']:
            return None
        key = entry['sha256']
        if key not in dedup:
            blob = Path(entry['path']).read_bytes()
            binary.extend(b'\0' * (-len(binary) % 4))
            view_index = len(document['bufferViews'])
            document['bufferViews'].append(dict(buffer=0, byteOffset=len(binary), byteLength=len(blob)))
            binary.extend(blob)
            images.append(dict(name=stem, bufferView=view_index, mimeType='image/png'))
            gltf_textures.append(dict(source=len(images)-1, sampler=0))
            dedup[key] = len(gltf_textures)-1
        return dict(index=dedup[key])

    for material in document['materials']:
        name = material['name']
        stem = name.replace('.DoubleSided', '')
        base = textures.get(stem + '_BaseColor')
        orm = textures.get(stem + '_Specular')
        pbr = dict(metallicFactor=1.0 if orm else 0.0, roughnessFactor=1.0)
        if base:
            if base['uniform']:
                value = base['constant']
                pbr['baseColorFactor'] = [srgb(v) for v in value[:3]] + [value[3]]
            else:
                pbr['baseColorTexture'] = texture(stem + '_BaseColor')
        if orm:
            if orm['uniform']:
                pbr.update(metallicFactor=orm['constant'][2], roughnessFactor=orm['constant'][1])
            else:
                pbr['metallicRoughnessTexture'] = texture(stem + '_Specular')
                # In the source exterior every ORM red channel is constant
                # zero, the archive's unset AO sentinel, not baked black AO.
                if orm['mean'][0] > .001:
                    material['occlusionTexture'] = texture(stem + '_Specular')
        material['pbrMetallicRoughness'] = pbr
        # Empty-node Blender placeholders default to double-sided. Restore
        # ordinary mesh culling; the source's explicitly two-sided/cutout
        # surfaces below opt back in.
        material.pop('doubleSided', None)
        normal = texture(stem + '_Normal')
        if normal:
            material['normalTexture'] = normal
        cutout = '.DoubleSided' in name or 'MASKED' in name or stem in {'LanternEmissive', 'MASTER_Curtains', 'MASTER_Forge_Metal', 'MASTER_Side_Letters'}
        if cutout:
            material.update(alphaMode='MASK', alphaCutoff=.5, doubleSided=True)
        elif base and base['alpha_min'] < .98 and any(s in name for s in ['Glass', 'Headlight']):
            material.update(alphaMode='BLEND', doubleSided=True)
        emissive_stem = stem + '_Emissive'
        emissive = textures.get(emissive_stem)
        if emissive:
            strength = 10 if 'StringLights' in stem else 6 if 'Shopsign' in stem else 8
            if emissive['uniform']:
                material['emissiveFactor'] = [srgb(v) for v in emissive['constant'][:3]]
            else:
                material['emissiveFactor'] = [1, 1, 1]
                material['emissiveTexture'] = texture(emissive_stem)
            material['extensions'] = dict(KHR_materials_emissive_strength=dict(emissiveStrength=strength))
        elif stem in ['Paris_StringLights_01_White_Color', 'MASTER_Light_Bulb']:
            material['emissiveFactor'] = [1, .84, .55]
            material['extensions'] = dict(KHR_materials_emissive_strength=dict(emissiveStrength=5))
        elif stem == 'Bistro_Sign_Letters':
            material['emissiveFactor'] = [1, .008, .002]
            material['extensions'] = dict(KHR_materials_emissive_strength=dict(emissiveStrength=5))
        # Reference-night art direction: suppress the white sign core and keep
        # the pharmacy cross saturated green through ACES/Bloom.
        if stem == 'Shopsign_Pharmacy_Emissive':
            material['emissiveFactor'] = [.002, 1, .001]
            material['extensions'] = dict(KHR_materials_emissive_strength=dict(emissiveStrength=12))
        elif stem == 'Paris_StringLights_01_Pink_Color_Emissive':
            material['emissiveFactor'] = [1, 0, 1]
            material['extensions'] = dict(KHR_materials_emissive_strength=dict(emissiveStrength=8))
        material_report.append(dict(name=name, alpha_mode=material.get('alphaMode', 'OPAQUE'), normal_green_flipped=bool(normal), emissive=bool(emissive)))
    document.update(images=images, textures=gltf_textures,
                    samplers=[dict(magFilter=9729, minFilter=9987, wrapS=10497, wrapT=10497)])
    document['extensionsUsed'] = sorted(set(document.get('extensionsUsed', []) + ['KHR_materials_emissive_strength']))
    document['asset']['copyright'] = 'Amazon Lumberyard Bistro, ORCA. CC BY 4.0. Converted and night rig reconstructed for Myth.'
    document['buffers'][0]['byteLength'] = len(binary)
    encoded = json.dumps(document, separators=(',', ':')).encode()
    encoded += b' ' * (-len(encoded) % 4)
    binary.extend(b'\0' * (-len(binary) % 4))
    path = OUTPUT / 'bistro_exterior.glb'
    temporary = path.with_suffix('.glb.tmp')
    with temporary.open('wb') as stream:
        stream.write(struct.pack('<III', 0x46546c67, 2, 28+len(encoded)+len(binary)))
        stream.write(struct.pack('<II', len(encoded), 0x4e4f534a)); stream.write(encoded)
        stream.write(struct.pack('<II', len(binary), 0x004e4942)); stream.write(binary)
    temporary.replace(path)
    mesh_triangles = [sum(document['accessors'][p['indices']]['count']//3 for p in mesh['primitives']) for mesh in document['meshes']]
    total_triangles = sum(mesh_triangles[node['mesh']] for node in document['nodes'] if 'mesh' in node)
    imported_triangles = json.loads((OUTPUT / 'scene_manifest.json').read_text())['triangle_count']
    if total_triangles != imported_triangles:
        raise RuntimeError(f'Export changed imported triangle count: {imported_triangles} -> {total_triangles}')
    write_json(OUTPUT / 'conversion_report.json', dict(recipe_version=RECIPE_VERSION, glb_sha256=digest(path), glb_bytes=path.stat().st_size,
               material_count=len(document['materials']), embedded_image_count=len(images), mesh_count=len(document['meshes']),
               source_readme_triangle_count=2832120, blender_import_triangle_count=imported_triangles,
               glb_unique_triangles=sum(mesh_triangles), glb_instanced_triangles=total_triangles,
               triangle_preservation_matches_blender_import=True,
               source_archive_sha256=digest(STAGE / 'Bistro_v5_2.zip'), materials=material_report,
               normal_conversion='BC5 positive Z reconstructed; DirectX -> OpenGL green=255-green; encoded bytes remain linear',
               occlusion_policy='Source exterior ORM red channels are all zero; treat as unset AO rather than black occlusion. Metal/rough G/B preserved.',
               glass_policy='Exterior source base-color alpha is opaque; exterior glazing kept opaque and reflective, MASKED source glass retains source alpha.',
               texture_max_size=max(v['width'] for v in textures.values())))
    print('RUNTIME_GLB', path.stat().st_size, 'bytes;', len(images), 'shared PNG images', flush=True)


def main():
    global OUTPUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--blender', default='blender',
                        help='Blender executable (default: %(default)s from PATH)')
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT,
                        help='Install the prepared Bistro package in this directory (use a bistro subdirectory with the viewer --assets root)')
    parser.add_argument('--max-texture-size', type=int, default=1024)
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--inspect-worker', action='store_true')
    parser.add_argument('--manifest-only', action='store_true', help='Regenerate camera/light metadata without touching GLB, texture or HDR outputs')
    parser.add_argument('--skip-textures', action='store_true', help='Reuse the locally prepared texture manifest')
    parser.add_argument('--source-dir', default=str(STAGE / 'source/Bistro_v5_2'))
    args = parser.parse_args(sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else None)
    OUTPUT = args.output_dir.expanduser().resolve()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if args.worker or args.inspect_worker:
        blender_worker(args)
        return
    source = Path(args.source_dir)
    if digest(STAGE / 'Bistro_v5_2.zip') != ARCHIVE_SHA256:
        raise SystemExit('Official source archive changed; preserve it and review before preparing a new version.')
    if not (source / 'BistroExterior.fbx').exists():
        with zipfile.ZipFile(STAGE / 'Bistro_v5_2.zip') as archive:
            archive.extractall(STAGE / 'source')
    if digest(source / 'BistroExterior.fbx') != EXTERIOR_FBX_SHA256:
        raise SystemExit('Exterior FBX differs from the verified official v5.2 source.')
    # External packages include the small camera and lighting configuration.
    # Preserve any already installed camera or locally edited lighting scheme.
    if OUTPUT != DEFAULT_OUTPUT.resolve():
        for relative in ['scene_manifest.json', 'lighting/scheme-1.json', 'lighting/scheme-2.json']:
            destination = OUTPUT / relative
            if not destination.exists():
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(DEFAULT_OUTPUT / relative, destination)
    if args.manifest_only:
        subprocess.run([args.blender, '-b', '--factory-startup', '--python-exit-code', '2', '--python', str(Path(__file__).resolve()), '--', '--worker', '--manifest-only', '--source-dir', str(source), '--output-dir', str(OUTPUT)], check=True)
        return
    inspection_path = STAGE / 'inspection.json'
    if not inspection_path.exists() or json.loads(inspection_path.read_text()).get('source_fbx_sha256') != digest(source / 'BistroExterior.fbx'):
        subprocess.run([args.blender, '-b', '--factory-startup', '--python-exit-code', '2', '--python', str(Path(__file__).resolve()), '--', '--inspect-worker', '--source-dir', str(source), '--output-dir', str(OUTPUT)], check=True)
    textures = json.loads((STAGE / 'texture_manifest.json').read_text()) if args.skip_textures else texture_stage(source, args.max_texture_size)
    if args.skip_textures and any(v.get('recipe_version') != RECIPE_VERSION or v.get('max_texture_size') != args.max_texture_size for v in textures.values()):
        raise SystemExit('Prepared textures do not match this recipe/max-size; rerun without --skip-textures.')
    subprocess.run([args.blender, '-b', '--factory-startup', '--python-exit-code', '2', '--python', str(Path(__file__).resolve()), '--', '--worker', '--source-dir', str(source), '--output-dir', str(OUTPUT)], check=True)
    patch_glb(textures)
    for name in ['README.txt', 'LICENSE.txt', 'CHANGELOG.txt']:
        shutil.copyfile(source / name, OUTPUT / ('SOURCE_' + name))
    (OUTPUT / 'ATTRIBUTION.md').write_text(
        '# Amazon Lumberyard Bistro\n\nAmazon Lumberyard Bistro, Open Research Content Archive (ORCA), Amazon Lumberyard (2017).\n\n'
        f'- Source: {SOURCE_PAGE}\n- Official download: {SOURCE_URL}\n'
        '- License: Creative Commons Attribution 4.0 International, https://creativecommons.org/licenses/by/4.0/\n'
        f'- Changes: exterior-only FBX to GLB; DDS decoded and resized to {args.max_texture_size}px; BC5 positive Z reconstructed and DirectX normal green channels inverted; '
        'metal/rough packing preserved; unset zero AO treated as neutral; shared textures deduplicated; emissive materials restored; night lamps and reference-facing camera reconstructed.\n'
        '- Environment: san_giuseppe_bridge_4k.hdr from the original archive (HDRI Haven), resized to 1024 x 512 Radiance HDR.\n'
        '- Original README, LICENSE and CHANGELOG are retained beside this file. Raw source archive stays in ignored .local-showcase/bistro.\n', encoding='utf-8')


if __name__ == '__main__':
    main()
