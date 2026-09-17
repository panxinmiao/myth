#!/usr/bin/env python3
"""Read-only inspection of the licensed known-rig character content pack.

Requires Python 3.10+ and no third-party packages. Writes reports under --output;
it never modifies the supplied GLBs. Optionally verifies shipping catalog data.
"""
import argparse
import json, struct, pathlib, hashlib, collections, math
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--source', required=True, type=pathlib.Path, help='Directory containing the five original GLBs')
parser.add_argument('--output', type=pathlib.Path, default=pathlib.Path(__file__).resolve().parents[1] / 'target/motion-audit', help='Generated report directory (default: target/motion-audit)')
parser.add_argument('--check-catalog', type=pathlib.Path, help='Verify file hashes and source clip metadata in this catalog')
args = parser.parse_args()
EXPECTED = ['Mannequin_F.glb', 'UAL1_Standard.glb', 'UAL1_Standard_RM.glb', 'UAL2_Standard.glb', 'UAL2_Standard_RM.glb']
for filename in EXPECTED:
    if not (args.source / filename).is_file():
        parser.error(f'Missing source file: {filename}')
ROOT = args.source.resolve()
OUT = args.output.resolve()
OUT.mkdir(parents=True, exist_ok=True)
CT = {5120: 'b', 5121: 'B', 5122: 'h', 5123: 'H', 5125: 'I', 5126: 'f'}
NC = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4, 'MAT2': 4, 'MAT3': 9, 'MAT4': 16}

class GLB:

    def __init__(self, p):
        self.path = p
        data = p.read_bytes()
        magic, version, length = struct.unpack_from('<4sII', data)
        assert magic == b'glTF' and version == 2 and (length == len(data))
        pos = 12
        self.bin = b''
        while pos < length:
            n, t = struct.unpack_from('<II', data, pos)
            pos += 8
            chunk = data[pos:pos + n]
            pos += n
            if t == 1313821514:
                self.doc = json.loads(chunk)
            elif t == 5130562:
                self.bin = chunk
        self.nodes = self.doc.get('nodes', [])
        self.parents = {c: i for i, node in enumerate(self.nodes) for c in node.get('children', [])}
        self.cache = {}

    def acc(self, i):
        if i in self.cache:
            return self.cache[i]
        a = self.doc['accessors'][i]
        assert 'sparse' not in a
        b = self.doc['bufferViews'][a['bufferView']]
        code = CT[a['componentType']]
        nc = NC[a['type']]
        fmt = '<' + code * nc
        size = struct.calcsize(fmt)
        stride = b.get('byteStride', size)
        start = b.get('byteOffset', 0) + a.get('byteOffset', 0)
        data = [struct.unpack_from(fmt, self.bin, start + j * stride) for j in range(a['count'])]
        self.cache[i] = data
        return data

    def node_name(self, i):
        return self.nodes[i].get('name', f'#{i}')

    def channels(self, an):
        out = {}
        for c in an['channels']:
            s = an['samplers'][c['sampler']]
            ni = c['target'].get('node')
            path = c['target']['path']
            name = self.node_name(ni)
            values = self.acc(s['output'])
            times = self.acc(s['input'])
            out[name, path] = {'node_index': ni, 'times': times, 'values': values, 'interpolation': s.get('interpolation', 'LINEAR')}
        return out

    def summarize(self):
        d = self.doc
        clips = []
        for an in d.get('animations', []):
            channels = self.channels(an)
            ts = [v[0] for c in channels.values() for v in c['times']]
            trans = []
            for (name, path), c in channels.items():
                if path != 'translation':
                    continue
                vs = c['values']
                ranges = [max((v[i] for v in vs)) - min((v[i] for v in vs)) for i in range(3)]
                if max(ranges) > 0.01:
                    trans.append({'node': name, 'range_xyz': ranges, 'start_xyz': vs[0], 'end_xyz': vs[-1], 'delta_xyz': [vs[-1][i] - vs[0][i] for i in range(3)]})
            clips.append({'name': an.get('name'), 'duration': max(ts) - min(ts), 'start': min(ts), 'end': max(ts), 'channel_count': len(channels), 'key_count': sum((len(c['times']) for c in channels.values())), 'target_names': sorted(set((n for n, p in channels))), 'paths': dict(collections.Counter((p for n, p in channels))), 'interpolations': dict(collections.Counter((c['interpolation'] for c in channels.values()))), 'translations': trans})
        positions = []
        for m in d.get('meshes', []):
            for p in m['primitives']:
                if 'POSITION' in p.get('attributes', {}):
                    positions.extend(self.acc(p['attributes']['POSITION']))
        return {'file': self.path.name, 'bytes': self.path.stat().st_size, 'sha256': hashlib.sha256(self.path.read_bytes()).hexdigest(), 'asset': d.get('asset'), 'extras': d.get('extras'), 'extensions_used': d.get('extensionsUsed', []), 'extensions_required': d.get('extensionsRequired', []), 'nodes': [dict(index=i, parent=self.node_name(self.parents[i]) if i in self.parents else None, **node) for i, node in enumerate(self.nodes)], 'skins': [dict(name=s.get('name'), skeleton=s.get('skeleton'), joints=[self.node_name(j) for j in s['joints']], inverse_bind_matrices=self.acc(s['inverseBindMatrices']) if 'inverseBindMatrices' in s else []) for s in d.get('skins', [])], 'meshes': [dict(name=m.get('name'), primitives=[{'attributes': p.get('attributes'), 'material': p.get('material'), 'mode': p.get('mode', 4), 'targets': len(p.get('targets', [])), 'vertex_count': d['accessors'][p['attributes']['POSITION']]['count']} for p in m['primitives']]) for m in d.get('meshes', [])], 'local_mesh_bounds': {'min': [min((v[i] for v in positions)) for i in range(3)], 'max': [max((v[i] for v in positions)) for i in range(3)]} if positions else None, 'materials': d.get('materials', []), 'images': d.get('images', []), 'textures': d.get('textures', []), 'external_uris': [v['uri'] for k in ['buffers', 'images'] for v in d.get(k, []) if 'uri' in v], 'clip_count': len(clips), 'clips': clips}
files = {pathlib.Path(name).stem: GLB(ROOT / name) for name in EXPECTED}
reports = {name: g.summarize() for name, g in files.items()}
for name, r in reports.items():
    (OUT / (name + '.json')).write_text(json.dumps(r, ensure_ascii=False, indent=2), encoding='utf-8')

def compare_nodes(a, b):
    a_by = {n.get('name', f'#{i}'): (i, n) for i, n in enumerate(a.nodes)}
    b_by = {n.get('name', f'#{i}'): (i, n) for i, n in enumerate(b.nodes)}
    common = a_by.keys() & b_by.keys()
    diffs = []
    for name in sorted(common):
        ai, an = a_by[name]
        bi, bn = b_by[name]
        delta = {}
        for prop, default in [('translation', [0, 0, 0]), ('rotation', [0, 0, 0, 1]), ('scale', [1, 1, 1])]:
            av = an.get(prop, default)
            bv = bn.get(prop, default)
            err = max((abs(x - y) for x, y in zip(av, bv)))
            if err > 1e-06:
                delta[prop] = {'a': av, 'b': bv, 'max_abs_error': err}
        pa = a.node_name(a.parents[ai]) if ai in a.parents else None
        pb = b.node_name(b.parents[bi]) if bi in b.parents else None
        if pa != pb:
            delta['parent'] = {'a': pa, 'b': pb}
        if delta:
            diffs.append({'name': name, **delta})
    return {'a': a.path.name, 'b': b.path.name, 'common_count': len(common), 'only_a': sorted(a_by.keys() - b_by.keys()), 'only_b': sorted(b_by.keys() - a_by.keys()), 'node_differences': diffs}
comparisons = []
for source in ['UAL1_Standard', 'UAL2_Standard', 'UAL1_Standard_RM', 'UAL2_Standard_RM']:
    a = files[source]
    b = files['Mannequin_F']
    c = compare_nodes(a, b)
    c['animation_targets_missing_in_model'] = sorted({a.node_name(ch['target']['node']) for an in a.doc.get('animations', []) for ch in an['channels']} - {n.get('name', f'#{i}') for i, n in enumerate(b.nodes)})
    if a.doc.get('skins') and b.doc.get('skins'):
        sa = a.doc['skins'][0]
        sb = b.doc['skins'][0]
        ia = {a.node_name(j): mat for j, mat in zip(sa['joints'], a.acc(sa['inverseBindMatrices']))}
        ib = {b.node_name(j): mat for j, mat in zip(sb['joints'], b.acc(sb['inverseBindMatrices']))}
        c['skin_common_joints'] = len(ia.keys() & ib.keys())
        c['skin_only_a'] = sorted(ia.keys() - ib.keys())
        c['skin_only_b'] = sorted(ib.keys() - ia.keys())
        errors = {name: max((abs(x - y) for x, y in zip(ia[name], ib[name]))) for name in ia.keys() & ib.keys()}
        c['inverse_bind_max_abs_error'] = max(errors.values(), default=0)
        c['inverse_bind_differing_joints'] = {k: v for k, v in errors.items() if v > 1e-06}
    comparisons.append(c)
rm_reports = []
for base in ['UAL1_Standard', 'UAL2_Standard']:
    a = files[base]
    b = files[base + '_RM']
    ans = {x['name']: x for x in a.doc['animations']}
    bns = {x['name']: x for x in b.doc['animations']}
    pairs = []
    for name, an in ans.items():
        bn = bns.get(name) or bns.get(name + '_RM')
        if bn is None:
            continue
        ca = a.channels(an)
        cb = b.channels(bn)
        changes = []
        for key in sorted(ca.keys() & cb.keys()):
            va = ca[key]['values']
            vb = cb[key]['values']
            same_len = len(va) == len(vb)
            err = max((abs(x - y) for xs, ys in zip(va, vb) for x, y in zip(xs, ys)), default=0) if same_len else None
            if not same_len or err > 1e-06 or ca[key]['times'] != cb[key]['times']:
                changes.append({'node': key[0], 'path': key[1], 'keys_a': len(va), 'keys_b': len(vb), 'max_abs_error': err, 'times_equal': ca[key]['times'] == cb[key]['times']})
        pairs.append({'standard': name, 'rm': bn['name'], 'only_standard_channels': list(ca.keys() - cb.keys()), 'only_rm_channels': list(cb.keys() - ca.keys()), 'changed_channels': changes})
    rm_reports.append({'standard': base, 'rm': base + '_RM', 'names_a': list(ans), 'names_b': list(bns), 'pairs': pairs, 'nodes': compare_nodes(a, b)})
(OUT / 'comparisons.json').write_text(json.dumps(comparisons, ensure_ascii=False, indent=2), encoding='utf-8')
(OUT / 'root-motion-comparisons.json').write_text(json.dumps(rm_reports, ensure_ascii=False, indent=2), encoding='utf-8')
for k, r in reports.items():
    print(k, 'nodes', len(r['nodes']), 'meshes', len(r['meshes']), 'skins', len(r['skins']), 'clips', r['clip_count'], 'bounds', r['local_mesh_bounds'], 'asset', r['asset'])
for c in comparisons:
    print('COMPARE', c['a'], 'common', c['common_count'], 'diffs', len(c['node_differences']), 'missing', c['animation_targets_missing_in_model'], 'ibm_error', c.get('inverse_bind_max_abs_error'))
for c in rm_reports:
    print('RM', c['standard'], 'pairs', len(c['pairs']), 'changed', [(p['standard'], len(p['changed_channels'])) for p in c['pairs']])
if args.check_catalog:
    catalog = json.loads(args.check_catalog.read_text(encoding='utf-8'))
    assert catalog['version'] == 1, 'Unsupported catalog version'
    assert len(catalog['files']) == len(EXPECTED), 'Catalog file count mismatch'
    by_file = {report['file']: report for report in reports.values()}
    for entry in catalog['files']:
        report = by_file[entry['file']]
        assert entry['bytes'] == report['bytes'], f'Size mismatch: {entry['file']}'
        assert entry['sha256'] == report['sha256'], f'SHA-256 mismatch: {entry['file']}'
    assert len(catalog['motions']) == 172, 'Expected all 172 source clips'
    assert len({entry['id'] for entry in catalog['motions']}) == 172, 'Duplicate motion IDs'
    seen_clips = set()
    for motion in catalog['motions']:
        report = by_file[motion['file']]
        clip = report['clips'][motion['clip_index']]
        assert motion['source_name'] == clip['name'], f'Clip identity mismatch: {motion['id']}'
        assert abs(motion['duration_seconds'] - clip['duration']) < 1e-05
        assert motion['root_motion'] == motion['file'].endswith('_RM.glb')
        assert not (motion['root_motion'] and motion['default_loop'])
        glb = files[pathlib.Path(motion['file']).stem]
        channels = glb.channels(glb.doc['animations'][motion['clip_index']])
        values = channels['root', 'translation']['values']
        delta = [values[-1][i] - values[0][i] for i in range(3)]
        assert all((abs(x - y) < 1e-05 for x, y in zip(delta, motion['root_displacement'])))
        seen_clips.add((motion['file'], motion['clip_index']))
    assert len(seen_clips) == 172, 'Catalog repeats or omits a source clip'
    assert {entry['id'] for entry in catalog['characters']} == {'mannequin_m', 'mannequin_f'}
    for character in catalog['characters']:
        assert character['profile'] == 'ual_standard_v1'
        bounds = by_file[character['file']]['local_mesh_bounds']
        assert character['bounds'] == [bounds['min'], bounds['max']]
    print('CATALOG CHECK PASSED: five file identities, two characters, all 172 clips')
print(f'Reports: {OUT}')
male = files['UAL1_Standard']
female = files['Mannequin_F']

def mat(t, q, s):
    x, y, z, w = q
    n = (x * x + y * y + z * z + w * w) ** 0.5
    x /= n
    y /= n
    z /= n
    w /= n
    return [[(1 - 2 * (y * y + z * z)) * s[0], 2 * (x * y - z * w) * s[1], 2 * (x * z + y * w) * s[2], t[0]], [2 * (x * y + z * w) * s[0], (1 - 2 * (x * x + z * z)) * s[1], 2 * (y * z - x * w) * s[2], t[1]], [2 * (x * z - y * w) * s[0], 2 * (y * z + x * w) * s[1], (1 - 2 * (x * x + y * y)) * s[2], t[2]], [0, 0, 0, 1]]

def mul(a, b):
    return [[sum((a[i][k] * b[k][j] for k in range(4))) for j in range(4)] for i in range(4)]

def qmul(a, b):
    x, y, z, w = a
    u, v, r, s = b
    return [w * u + x * s + y * r - z * v, w * v - x * r + y * s + z * u, w * r + x * v - y * u + z * s, w * s - x * u - y * v - z * r]

def qinv(q):
    n = sum((x * x for x in q))
    return [-q[0] / n, -q[1] / n, -q[2] / n, q[3] / n]

def pose(g):
    return {g.node_name(i): {'translation': n.get('translation', [0, 0, 0]), 'rotation': n.get('rotation', [0, 0, 0, 1]), 'scale': n.get('scale', [1, 1, 1])} for i, n in enumerate(g.nodes)}

def globals(g, p):
    result = {}

    def calc(i):
        name = g.node_name(i)
        if name in result:
            return result[name]
        v = p[name]
        m = mat(v['translation'], v['rotation'], v['scale'])
        if i in g.parents:
            m = mul(calc(g.parents[i]), m)
        result[name] = m
        return m
    for i in range(len(g.nodes)):
        calc(i)
    return result
mp = pose(male)
fp = pose(female)
source_tpose = male.channels(next((x for x in male.doc['animations'] if x['name'] == 'A_TPose')))
direct = {k: dict(v) for k, v in fp.items()}
adapted = {k: dict(v) for k, v in fp.items()}
for (name, path), ch in source_tpose.items():
    sample = ch['values'][0]
    direct[name][path] = sample
    if path == 'translation':
        adapted[name][path] = [t + v - s for t, v, s in zip(fp[name][path], sample, mp[name][path])]
    elif path == 'scale':
        adapted[name][path] = [t * v / s for t, v, s in zip(fp[name][path], sample, mp[name][path])]
    elif path == 'rotation':
        adapted[name][path] = qmul(qmul(fp[name][path], qinv(mp[name][path])), sample)
restg = globals(female, fp)
directg = globals(female, direct)
adaptg = globals(female, adapted)
positions = {}
for name in ['clavicle_l', 'upperarm_l', 'lowerarm_l', 'hand_l', 'hand_r', 'Head', 'foot_l']:
    p = [[d[name][i][3] for i in range(3)] for d in [restg, directg, adaptg]]
    positions[name] = {'female_rest_world_xyz': p[0], 'direct_tpose_world_xyz': p[1], 'adapted_tpose_world_xyz': p[2], 'direct_rest_distance_m': sum(((x - y) ** 2 for x, y in zip(p[0], p[1]))) ** 0.5, 'adapted_rest_distance_m': sum(((x - y) ** 2 for x, y in zip(p[0], p[2]))) ** 0.5}
allnames = set((n for n, p in source_tpose))
out = {'tpose_source_rest_max_translation_error': max((abs(v - mp[n]['translation'][i]) for (n, p), ch in source_tpose.items() if p == 'translation' for i, v in enumerate(ch['values'][0]))), 'positions': positions, 'male_rigs_exact': all((compare_nodes(male, g)['node_differences'] == [] for k, g in files.items() if k.startswith('UAL'))), 'same_joint_order': all(([g.node_name(i) for i in g.doc['skins'][0]['joints']] == [female.node_name(i) for i in female.doc['skins'][0]['joints']] for k, g in files.items())), 'all_tracks_target_joints': all((set((g.node_name(c['target']['node']) for an in g.doc.get('animations', []) for c in an['channels'])) <= set((g.node_name(i) for i in g.doc['skins'][0]['joints'])) for k, g in files.items())), 'sparse_accessors': sum(('sparse' in v for g in files.values() for v in g.doc.get('accessors', [])))}
(OUT / 'pose-check.json').write_text(json.dumps(out, indent=2), encoding='utf-8')
print('POSE CHECK: left/right wrist rest error', positions['hand_l']['adapted_rest_distance_m'], positions['hand_r']['adapted_rest_distance_m'])
