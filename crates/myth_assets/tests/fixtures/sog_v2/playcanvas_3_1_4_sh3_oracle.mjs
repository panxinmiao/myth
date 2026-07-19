// Regenerates playcanvas_3_1_4_sh3_expected.json with the pinned official
// splat-transform reader. Run from the pinned splat-transform checkout.
import { createHash } from 'node:crypto';
import { execFileSync } from 'node:child_process';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';

const PINNED_REVISION = '6f6adcbcad8f43c4137878143fd7f6788a2e3db0';
const PINNED_VERSION = '3.1.4';

const revisionFull = execFileSync('git', ['rev-parse', 'HEAD'], {
    cwd: process.cwd(),
    encoding: 'utf8'
}).trim();
if (revisionFull !== PINNED_REVISION) {
    throw new Error(`Expected splat-transform revision ${PINNED_REVISION}, found ${revisionFull}`);
}

const splatTransform = await import(pathToFileURL(resolve(process.cwd(), 'dist/index.mjs')).href);
const {
    MemoryReadFileSystem,
    ZipReadFileSystem,
    createChunkDataPool,
    getInputFormat,
    materializeToDataTable,
    readFile,
    revision,
    version
} = splatTransform;
if (version !== PINNED_VERSION) {
    throw new Error(`Expected splat-transform v${PINNED_VERSION}, found v${version}`);
}

const filename = process.argv[2];
if (!filename) {
    throw new Error('Usage: node playcanvas_3_1_4_sh3_oracle.mjs <fixture.sog>');
}

const bytes = new Uint8Array(readFileSync(filename));
const fileSystem = new MemoryReadFileSystem();
fileSystem.set('fixture.sog', bytes);

const metaZip = new ZipReadFileSystem(await fileSystem.createSource('fixture.sog'));
const metaSource = await metaZip.createSource('meta.json');
const meta = JSON.parse(new TextDecoder().decode(await metaSource.read().readAll()));
metaSource.close();
metaZip.close();

const [source] = await readFile({
    filename: 'fixture.sog',
    inputFormat: getInputFormat('fixture.sog'),
    fileSystem
});
const sourceMeta = source.meta;
const table = await materializeToDataTable(source, createChunkDataPool());
await source.close();

const column = (name) => table.getColumnByName(name).data;
const values = Object.fromEntries(table.columnNames.map((name) => [name, column(name)]));
const rowIndices = [0, 3, 7, 11];
const xyz = ['x', 'y', 'z'];
const aabbMin = xyz.map((name) => Math.min(...values[name]));
const aabbMax = xyz.map((name) => Math.max(...values[name]));
const sigmoid = (value) => 1 / (1 + Math.exp(-value));

const samples = rowIndices.map((index) => {
    const quaternion = [0, 1, 2, 3].map((channel) => values[`rot_${channel}`][index]);
    const logScale = [0, 1, 2].map((channel) => values[`scale_${channel}`][index]);
    const opacityLogit = values.opacity[index];
    return {
        index,
        position: xyz.map((name) => values[name][index]),
        quaternion,
        quaternion_norm: Math.hypot(...quaternion),
        log_scale: logScale,
        scale: logScale.map(Math.exp),
        opacity_logit: opacityLogit,
        alpha: sigmoid(opacityLogit),
        sh0: [0, 1, 2].map((channel) => values[`f_dc_${channel}`][index]),
        sh_rest_rgb: Array.from({ length: 15 }, (_, coefficient) => [
            values[`f_rest_${coefficient}`][index],
            values[`f_rest_${15 + coefficient}`][index],
            values[`f_rest_${30 + coefficient}`][index]
        ])
    };
});

const expected = {
    oracle: {
        tool: `splat-transform v${version}`,
        revision: revisionFull,
        reader_reported_revision: revision,
        reader: 'readFile + materializeToDataTable',
        sha256: createHash('sha256').update(bytes).digest('hex').toUpperCase()
    },
    metadata: {
        version: meta.version,
        generator: meta.asset?.generator,
        count: meta.count,
        antialias: meta.antialias ?? false,
        sh_degree: meta.shN?.bands ?? 0,
        sh_palette_count: meta.shN?.count ?? 0,
        sh_codebook_entries: meta.shN?.codebook?.length ?? 0,
        streams: {
            means: meta.means.files,
            scales: meta.scales.files,
            quats: meta.quats.files,
            sh0: meta.sh0.files,
            shN: meta.shN?.files ?? []
        }
    },
    decoded: {
        count: table.numRows,
        sh_degree: sourceMeta.shBands,
        aabb_min: aabbMin,
        aabb_max: aabbMax,
        sample_order: 'SOG storage order after writer Morton ordering',
        samples
    }
};

console.log(JSON.stringify(expected, null, 2));
