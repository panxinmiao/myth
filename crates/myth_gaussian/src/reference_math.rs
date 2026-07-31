//! Versioned scalar math for reproducible offline Gaussian content.
//!
//! This module is part of the authoring-content identity contract. It is not a
//! general math facade and is deliberately not the runtime/rendering fast path.
//! Version 1 uses explicitly selected kernels from the exactly pinned `libm`
//! implementation. Any behavior-affecting implementation or dependency change
//! requires a new profile and new suffixed functions.
//!
//! Authoring callers remain responsible for validating their input domain.
//! In particular, NaN payload propagation is not part of this contract.

/// Stable identity of the first cross-target Gaussian reference-math contract.
pub const GAUSSIAN_REFERENCE_MATH_PROFILE_V1: &str = "myth-gaussian-reference-math-v1";

/// Computes `e^value` through the pinned reference kernel.
#[must_use]
pub fn exp_f32_v1(value: f32) -> f32 {
    libm::expf(value)
}

/// Computes `ln(value)` through the pinned reference kernel.
#[must_use]
pub fn ln_f32_v1(value: f32) -> f32 {
    libm::logf(value)
}

/// Computes `ln(1 + value)` through the pinned reference kernel.
#[must_use]
pub fn ln_1p_f64_v1(value: f64) -> f64 {
    libm::log1p(value)
}

/// Computes `e^value - 1` through the pinned reference kernel.
#[must_use]
pub fn exp_m1_f64_v1(value: f64) -> f64 {
    libm::expm1(value)
}

/// Computes the canonical, overflow-safe sigmoid composition.
#[must_use]
pub fn sigmoid_f32_v1(value: f32) -> f32 {
    if value >= 0.0 {
        1.0 / (1.0 + exp_f32_v1(-value))
    } else {
        let exponent = exp_f32_v1(value);
        exponent / (1.0 + exponent)
    }
}

/// Computes `sqrt(value)` through the pinned `f32` reference kernel.
#[must_use]
pub fn sqrt_f32_v1(value: f32) -> f32 {
    libm::generic::sqrt(value)
}

/// Computes `sqrt(value)` through the pinned `f64` reference kernel.
#[must_use]
pub fn sqrt_f64_v1(value: f64) -> f64 {
    libm::generic::sqrt(value)
}

#[cfg(test)]
mod tests {
    use super::{
        GAUSSIAN_REFERENCE_MATH_PROFILE_V1, exp_f32_v1, exp_m1_f64_v1, ln_1p_f64_v1, ln_f32_v1,
        sigmoid_f32_v1, sqrt_f32_v1, sqrt_f64_v1,
    };
    use std::hint::black_box;

    #[test]
    fn exp_and_sigmoid_v1_bits_are_frozen() {
        assert_eq!(
            GAUSSIAN_REFERENCE_MATH_PROFILE_V1,
            "myth-gaussian-reference-math-v1"
        );

        let exp_inputs = [
            0xc2d0_0000, // -104
            0xc2ce_0000, // -103
            0xc2b0_0000, // -88
            0xbf80_0000, // -1
            0x8000_0000, // -0
            0x0000_0000, // +0
            0x3800_0000, // 2^-15
            0x3f00_0000, // 0.5
            0x3f80_0000, // 1
            0x4120_0000, // 10
            0x42b0_0000, // 88
            0x42b2_0000, // 89
        ];
        let actual_exp =
            exp_inputs.map(|bits| exp_f32_v1(black_box(f32::from_bits(bits))).to_bits());
        assert_eq!(
            actual_exp,
            [
                0x0000_0000,
                0x0000_0001,
                0x0041_edc4,
                0x3ebc_5ab2,
                0x3f80_0000,
                0x3f80_0000,
                0x3f80_0100,
                0x3fd3_094c,
                0x402d_f854,
                0x46ac_14ee,
                0x7ef8_82b7,
                0x7f80_0000,
            ]
        );

        let sigmoid_inputs = [
            0xc2c8_0000, // -100
            0xc120_0000, // -10
            0xbf80_0000, // -1
            0x8000_0000, // -0
            0x0000_0000, // +0
            0x3f80_0000, // 1
            0x4120_0000, // 10
            0x42c8_0000, // 100
        ];
        let actual_sigmoid =
            sigmoid_inputs.map(|bits| sigmoid_f32_v1(black_box(f32::from_bits(bits))).to_bits());
        assert_eq!(
            actual_sigmoid,
            [
                0x0000_001b,
                0x383e_6997,
                0x3e89_b2b1,
                0x3f00_0000,
                0x3f00_0000,
                0x3f3b_26a8,
                0x3f7f_fd06,
                0x3f80_0000,
            ]
        );
    }

    #[test]
    fn logarithmic_v1_bits_are_frozen() {
        let ln_inputs = [
            0x0000_0001, // minimum positive subnormal
            0x0080_0000, // minimum positive normal
            0x3f00_0000, // 0.5
            0x3f80_0000, // 1
            0x4000_0000, // 2
            0x7f7f_ffff, // maximum finite
            0x7f80_0000, // +infinity
        ];
        let actual_ln = ln_inputs.map(|bits| ln_f32_v1(black_box(f32::from_bits(bits))).to_bits());
        assert_eq!(
            actual_ln,
            [
                0xc2ce_8ed0,
                0xc2ae_ac50,
                0xbf31_7218,
                0x0000_0000,
                0x3f31_7218,
                0x42b1_7218,
                0x7f80_0000,
            ]
        );

        let ln_1p_inputs = [
            0x0000_0000_0000_0000, // +0
            0x8000_0000_0000_0000, // -0
            0x0000_0000_0000_0001, // minimum positive subnormal
            0x3ca0_0000_0000_0000, // 2^-53
            0x3fe0_0000_0000_0000, // 0.5
            0x3ff0_0000_0000_0000, // 1
            0x47ef_ffff_e000_0000, // f32::MAX promoted to f64
        ];
        let actual_ln_1p =
            ln_1p_inputs.map(|bits| ln_1p_f64_v1(black_box(f64::from_bits(bits))).to_bits());
        assert_eq!(
            actual_ln_1p,
            [
                0x0000_0000_0000_0000,
                0x8000_0000_0000_0000,
                0x0000_0000_0000_0001,
                0x3ca0_0000_0000_0000,
                0x3fd9_f323_ecbf_984c,
                0x3fe6_2e42_fefa_39ef,
                0x4056_2e42_feba_39ef,
            ]
        );

        let exp_m1_inputs = [
            0xc056_2e42_feba_39ef, // -ln(1 + f32::MAX)
            0xbff0_0000_0000_0000, // -1
            0xbca0_0000_0000_0000, // -2^-53
            0x8000_0000_0000_0000, // -0
            0x0000_0000_0000_0000, // +0
            0x3ca0_0000_0000_0000, // 2^-53
            0x3ff0_0000_0000_0000, // 1
            0x4056_2e42_feba_39ef, // +ln(1 + f32::MAX)
        ];
        let actual_exp_m1 =
            exp_m1_inputs.map(|bits| exp_m1_f64_v1(black_box(f64::from_bits(bits))).to_bits());
        assert_eq!(
            actual_exp_m1,
            [
                0xbff0_0000_0000_0000,
                0xbfe4_3a54_e4e9_8864,
                0xbca0_0000_0000_0000,
                0x8000_0000_0000_0000,
                0x0000_0000_0000_0000,
                0x3ca0_0000_0000_0000,
                0x3ffb_7e15_1628_aed2,
                0x47ef_ffff_dfff_fff5,
            ]
        );
    }

    #[test]
    fn sqrt_v1_bits_are_frozen() {
        let f32_inputs = [
            0x0000_0000, // +0
            0x8000_0000, // -0
            0x0000_0001, // minimum subnormal
            0x007f_ffff, // maximum subnormal
            0x0080_0000, // minimum normal
            0x3f00_0000, // 0.5
            0x3f80_0000, // 1
            0x4000_0000, // 2
            0x7f7f_ffff, // maximum finite
            0x7f80_0000, // +infinity
        ];
        let actual_f32 =
            f32_inputs.map(|bits| sqrt_f32_v1(black_box(f32::from_bits(bits))).to_bits());
        assert_eq!(
            actual_f32,
            [
                0x0000_0000,
                0x8000_0000,
                0x1a35_04f3,
                0x1fff_ffff,
                0x2000_0000,
                0x3f35_04f3,
                0x3f80_0000,
                0x3fb5_04f3,
                0x5f7f_ffff,
                0x7f80_0000,
            ]
        );

        let f64_inputs = [
            0x0000_0000_0000_0000, // +0
            0x8000_0000_0000_0000, // -0
            0x0000_0000_0000_0001, // minimum subnormal
            0x000f_ffff_ffff_ffff, // maximum subnormal
            0x0010_0000_0000_0000, // minimum normal
            0x3fe0_0000_0000_0000, // 0.5
            0x3ff0_0000_0000_0000, // 1
            0x4000_0000_0000_0000, // 2
            0x7fef_ffff_ffff_ffff, // maximum finite
            0x7ff0_0000_0000_0000, // +infinity
        ];
        let actual_f64 =
            f64_inputs.map(|bits| sqrt_f64_v1(black_box(f64::from_bits(bits))).to_bits());
        assert_eq!(
            actual_f64,
            [
                0x0000_0000_0000_0000,
                0x8000_0000_0000_0000,
                0x1e60_0000_0000_0000,
                0x1fff_ffff_ffff_ffff,
                0x2000_0000_0000_0000,
                0x3fe6_a09e_667f_3bcd,
                0x3ff0_0000_0000_0000,
                0x3ff6_a09e_667f_3bcd,
                0x5fef_ffff_ffff_ffff,
                0x7ff0_0000_0000_0000,
            ]
        );
    }
}
