// The selected pipeline guarantees `sh_degree == 4`, so no per-splat branch
// is needed. SH0-3 assets compile the base template with this block empty.
result += SH_C4[0] * xy * (xx - yy) * sh_coef(address, 16u)
        + SH_C4[1] * yz * (3.0 * xx - yy) * sh_coef(address, 17u)
        + SH_C4[2] * xy * (7.0 * zz - 1.0) * sh_coef(address, 18u)
        + SH_C4[3] * yz * (7.0 * zz - 3.0) * sh_coef(address, 19u)
        + SH_C4[4] * (zz * (35.0 * zz - 30.0) + 3.0) * sh_coef(address, 20u)
        + SH_C4[5] * xz * (7.0 * zz - 3.0) * sh_coef(address, 21u)
        + SH_C4[6] * (xx - yy) * (7.0 * zz - 1.0) * sh_coef(address, 22u)
        + SH_C4[7] * xz * (xx - 3.0 * yy) * sh_coef(address, 23u)
        + SH_C4[8] * (xx * (xx - 3.0 * yy) - yy * (3.0 * xx - yy)) * sh_coef(address, 24u);
