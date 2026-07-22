import { readFileSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';

const [toolRootArgument, inputArgument, outputArgument] = process.argv.slice(2);
if (!toolRootArgument || !inputArgument || !outputArgument) {
    throw new Error(
        'usage: node generate_official_rub.mjs <splat-transform-package-root> <input.ply> <output.spz>'
    );
}

const toolRoot = resolve(toolRootArgument);
const inputPath = resolve(inputArgument);
const outputPath = resolve(outputArgument);
const toolPackage = JSON.parse(readFileSync(resolve(toolRoot, 'package.json'), 'utf8'));
const adobePackage = JSON.parse(
    readFileSync(resolve(toolRoot, 'node_modules/@adobe/spz/package.json'), 'utf8')
);
const packageLock = JSON.parse(readFileSync(resolve(toolRoot, 'package-lock.json'), 'utf8'));
const adobeLock = packageLock.packages?.['node_modules/@adobe/spz'];
if (toolPackage.version !== '3.1.4') {
    throw new Error(`expected splat-transform 3.1.4, got ${toolPackage.version}`);
}
if (adobePackage.version !== '0.2.2') {
    throw new Error(`expected @adobe/spz 0.2.2, got ${adobePackage.version}`);
}
const adobeIntegrity =
    'sha512-KUCw5R52rCBnfyvOOIa9nUQGfR6TEcHjYzuWDYRGb1fpkpnkci6VXFqCx/xFJ1yEN7V5gc9YxU2zIY6sEjIbhw==';
if (adobeLock?.integrity !== adobeIntegrity) {
    throw new Error(`expected pinned @adobe/spz integrity, got ${adobeLock?.integrity}`);
}
const { default: createSpzModule } = await import(
    pathToFileURL(resolve(toolRoot, 'node_modules/@adobe/spz/dist/spz.js'))
);

const ply = readFileSync(inputPath);
const endHeader = Buffer.from('end_header\n');
const endHeaderOffset = ply.indexOf(endHeader);
if (endHeaderOffset < 0) {
    throw new Error('PLY has no LF-terminated end_header marker');
}
const dataOffset = endHeaderOffset + endHeader.length;
const header = ply.subarray(0, dataOffset).toString('ascii');
const lines = header.trimEnd().split('\n').map((line) => line.trim());
if (lines[0] !== 'ply' || lines[1] !== 'format binary_little_endian 1.0') {
    throw new Error('fixture generator accepts only binary little-endian PLY 1.0');
}
let count;
const propertyNames = [];
let inVertex = false;
for (const line of lines) {
    const element = /^element (\S+) (\d+)$/.exec(line);
    if (element) {
        inVertex = element[1] === 'vertex';
        if (inVertex) {
            count = Number(element[2]);
        }
        continue;
    }
    if (inVertex && line.startsWith('property ')) {
        const property = /^property float (\S+)$/.exec(line);
        if (!property) {
            throw new Error(`unsupported vertex property declaration: ${line}`);
        }
        propertyNames.push(property[1]);
    }
}
if (count === undefined || propertyNames.length === 0) {
    throw new Error('PLY has no float vertex element');
}
const expectedLength = dataOffset + count * propertyNames.length * 4;
if (ply.length !== expectedLength) {
    throw new Error(`expected ${expectedLength} PLY bytes, got ${ply.length}`);
}

const columns = new Map(propertyNames.map((name) => [name, new Float32Array(count)]));
const view = new DataView(ply.buffer, ply.byteOffset + dataOffset, ply.length - dataOffset);
for (let row = 0; row < count; row += 1) {
    for (let property = 0; property < propertyNames.length; property += 1) {
        columns.get(propertyNames[property])[row] = view.getFloat32(
            (row * propertyNames.length + property) * 4,
            true
        );
    }
}
const column = (name) => {
    const result = columns.get(name);
    if (!result) throw new Error(`PLY is missing required column ${name}`);
    return result;
};

const restColumns = propertyNames
    .filter((name) => /^f_rest_\d+$/.test(name))
    .sort((left, right) => Number(left.slice(7)) - Number(right.slice(7)));
const degreeByRestComponents = new Map([[0, 0], [9, 1], [24, 2], [45, 3]]);
const shDegree = degreeByRestComponents.get(restColumns.length);
if (shDegree === undefined) {
    throw new Error(`unsupported PLY SH component count ${restColumns.length}`);
}

const positions = new Float32Array(count * 3);
const scales = new Float32Array(count * 3);
const rotations = new Float32Array(count * 4);
const alphas = new Float32Array(count);
const colors = new Float32Array(count * 3);
const sh = new Float32Array(count * restColumns.length);
const x = column('x');
const y = column('y');
const z = column('z');
const scale0 = column('scale_0');
const scale1 = column('scale_1');
const scale2 = column('scale_2');
const color0 = column('f_dc_0');
const color1 = column('f_dc_1');
const color2 = column('f_dc_2');
const opacity = column('opacity');
const rot0 = column('rot_0');
const rot1 = column('rot_1');
const rot2 = column('rot_2');
const rot3 = column('rot_3');
const shColumns = restColumns.map((name) => column(name));
const coefficientsPerChannel = restColumns.length / 3;

for (let index = 0; index < count; index += 1) {
    const i3 = index * 3;
    const i4 = index * 4;
    positions.set([x[index], y[index], z[index]], i3);
    scales.set([scale0[index], scale1[index], scale2[index]], i3);
    colors.set([color0[index], color1[index], color2[index]], i3);
    alphas[index] = opacity[index];
    rotations.set([rot1[index], rot2[index], rot3[index], rot0[index]], i4);
    for (let coefficient = 0; coefficient < coefficientsPerChannel; coefficient += 1) {
        const destination = index * restColumns.length + coefficient * 3;
        sh[destination] = shColumns[coefficient][index];
        sh[destination + 1] = shColumns[coefficientsPerChannel + coefficient][index];
        sh[destination + 2] = shColumns[coefficientsPerChannel * 2 + coefficient][index];
    }
}

const spz = await createSpzModule();
const bytes = spz.saveSpzToBuffer(
    {
        numPoints: count,
        shDegree,
        antialiased: false,
        extensions: [],
        positions,
        scales,
        rotations,
        alphas,
        colors,
        sh
    },
    {
        version: 4,
        from: spz.CoordinateSystem.RDF,
        sh1Bits: 5,
        shRestBits: 4
    }
);
writeFileSync(outputPath, bytes);
