// Deterministic SH3 source for the PlayCanvas SOG v2 conformance fixture.
//
// splat-transform's CPU SH k-means uses Math.random() to seed centroids, and
// its ZIP writer records the current local DOS timestamp. Pin both sources of
// entropy so regenerating the fixture at the revision documented in README.md
// is byte-for-byte reproducible in any timezone.
let randomState = 0x5eed1234;
Math.random = () => {
    randomState = (Math.imul(randomState, 1664525) + 1013904223) >>> 0;
    return randomState / 0x100000000;
};

const RealDate = Date;
globalThis.Date = class FixedDate extends RealDate {
    constructor(...args) {
        if (args.length === 0) {
            // The ZIP encoder reads local fields, so construct this in local
            // time rather than parsing a UTC timestamp.
            super(2026, 0, 2, 3, 4, 6);
        } else {
            super(...args);
        }
    }

    static now() {
        return new RealDate(2026, 0, 2, 3, 4, 6).valueOf();
    }
};

const positions = [
    [-2.25, -1.5, 0.75],
    [1.75, -0.75, -2.5],
    [0.125, 2.25, 1.5],
    [3.0, 0.5, -1.25],
    [-1.0, 1.125, 2.75],
    [2.5, -2.0, 0.0],
    [-0.375, 0.25, -3.0],
    [1.0, 3.25, 0.5],
    [-3.5, -0.25, 1.25],
    [0.75, -3.0, 3.5],
    [4.0, 1.75, -0.5],
    [-2.0, 2.5, -1.75]
];

// Deliberately non-normalized and non-identity. The first four rows make each
// quaternion component the largest once, including negative largest values.
const rotations = [
    [2.0, 0.2, -0.1, 0.3],
    [0.1, -3.0, 0.4, 0.2],
    [0.2, 0.1, 4.0, 0.3],
    [0.2, -0.4, 0.1, -5.0],
    [1.5, -0.75, 0.5, 0.25],
    [-0.6, 1.8, 0.3, -0.9],
    [0.45, -0.25, -1.6, 0.8],
    [-0.35, 0.7, 0.2, 1.4],
    [2.2, 0.4, 0.9, -0.2],
    [0.3, -2.4, 1.1, 0.5],
    [-0.2, 0.6, 2.7, -0.4],
    [0.8, -0.3, 0.4, -1.9]
];

const alphas = [0.08, 0.17, 0.29, 0.41, 0.53, 0.64, 0.72, 0.81, 0.88, 0.93, 0.97, 0.995];
const SH_C0 = 0.28209479177387814;
const packColor = (value) => (value - 0.5) / SH_C0;
const packOpacity = (value) => Math.log(value / (1 - value));

class Generator {
    constructor() {
        this.count = positions.length;
        this.columnNames = [
            'x', 'y', 'z',
            'scale_0', 'scale_1', 'scale_2',
            'f_dc_0', 'f_dc_1', 'f_dc_2', 'opacity',
            'rot_0', 'rot_1', 'rot_2', 'rot_3',
            ...Array.from({ length: 45 }, (_, index) => `f_rest_${index}`)
        ];

        this.getRow = (index, row) => {
            [row.x, row.y, row.z] = positions[index];

            row.scale_0 = Math.log(0.035 + index * 0.009);
            row.scale_1 = Math.log(0.052 + ((index * 5) % 11) * 0.011);
            row.scale_2 = Math.log(0.071 + ((index * 7) % 13) * 0.008);

            row.f_dc_0 = packColor(0.12 + ((index * 7) % 17) * 0.045);
            row.f_dc_1 = packColor(0.18 + ((index * 5) % 13) * 0.052);
            row.f_dc_2 = packColor(0.09 + ((index * 11) % 19) * 0.043);
            row.opacity = packOpacity(alphas[index]);

            [row.rot_0, row.rot_1, row.rot_2, row.rot_3] = rotations[index];

            // Channel-major f_rest layout: 15 coefficients each for R, G, B.
            // Values are exact multiples of 1/128 and vary by row, channel and
            // coefficient, exercising the SH palette and shared codebook.
            for (let rest = 0; rest < 45; rest++) {
                const channel = Math.floor(rest / 15);
                const coefficient = rest % 15;
                const numerator = ((index * 29 + channel * 17 + coefficient * 11) % 97) - 48;
                row[`f_rest_${rest}`] = numerator / 128;
            }
        };
    }

    static create() {
        return new Generator();
    }
}

export { Generator };
