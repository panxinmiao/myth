//! Versioned scalar quaternion reconstruction for MGS Page codecs.
//!
//! `myth-packed-v1` and `myth-block-position-q16-v1` share the packed
//! smallest-three representation. `myth-codebook-q16-v1` uses three byte
//! codes and a separate selector. Both paths reconstruct binary32 components,
//! then apply the schema's binary64 squared-norm check.

use std::error::Error;
use std::fmt;

use crate::reference_math::sqrt_f32_v1;

/// Maximum binary64 squared-norm error accepted for a reconstructed MGS
/// quaternion.
pub const GAUSSIAN_STREAM_QUATERNION_NORM_SQUARED_TOLERANCE_V1: f64 = 1.0e-5;

/// Stable category for MGS quaternion reconstruction failures.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GaussianStreamQuaternionErrorCode {
    /// A codebook quaternion selector is outside its canonical range.
    InvalidSelector,
    /// A reconstructed component is not finite.
    NonFinite,
    /// The reconstructed binary32 quaternion is not unit length within the
    /// schema tolerance after promotion to binary64.
    NormSquaredOutOfTolerance,
}

impl GaussianStreamQuaternionErrorCode {
    /// Stable machine-readable spelling.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::InvalidSelector => "invalid-selector",
            Self::NonFinite => "non-finite",
            Self::NormSquaredOutOfTolerance => "norm-squared-out-of-tolerance",
        }
    }
}

/// One structured MGS quaternion reconstruction diagnostic.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GaussianStreamQuaternionError {
    code: GaussianStreamQuaternionErrorCode,
    selector: Option<u8>,
    norm_squared: Option<f64>,
}

impl GaussianStreamQuaternionError {
    const fn invalid_selector(selector: u8) -> Self {
        Self {
            code: GaussianStreamQuaternionErrorCode::InvalidSelector,
            selector: Some(selector),
            norm_squared: None,
        }
    }

    const fn non_finite() -> Self {
        Self {
            code: GaussianStreamQuaternionErrorCode::NonFinite,
            selector: None,
            norm_squared: None,
        }
    }

    const fn norm_squared_out_of_tolerance(norm_squared: f64) -> Self {
        Self {
            code: GaussianStreamQuaternionErrorCode::NormSquaredOutOfTolerance,
            selector: None,
            norm_squared: Some(norm_squared),
        }
    }

    /// Stable machine-readable category.
    #[must_use]
    pub const fn code(self) -> GaussianStreamQuaternionErrorCode {
        self.code
    }

    /// Rejected selector, when the failure is [`InvalidSelector`](GaussianStreamQuaternionErrorCode::InvalidSelector).
    #[must_use]
    pub const fn selector(self) -> Option<u8> {
        self.selector
    }

    /// Reconstructed binary64 squared norm, when available.
    #[must_use]
    pub const fn norm_squared(self) -> Option<f64> {
        self.norm_squared
    }
}

impl fmt::Display for GaussianStreamQuaternionError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match (self.code, self.selector, self.norm_squared) {
            (GaussianStreamQuaternionErrorCode::InvalidSelector, Some(selector), _) => {
                write!(
                    formatter,
                    "codebook-q16 quaternion selector {selector} is outside 0..=3"
                )
            }
            (GaussianStreamQuaternionErrorCode::NonFinite, _, _) => {
                formatter.write_str("reconstructed quaternion contains a non-finite component")
            }
            (
                GaussianStreamQuaternionErrorCode::NormSquaredOutOfTolerance,
                _,
                Some(norm_squared),
            ) => write!(
                formatter,
                "reconstructed quaternion squared norm {norm_squared} differs from one by more \
                 than {GAUSSIAN_STREAM_QUATERNION_NORM_SQUARED_TOLERANCE_V1}"
            ),
            _ => formatter.write_str("invalid reconstructed quaternion"),
        }
    }
}

impl Error for GaussianStreamQuaternionError {}

/// Validates the MGS v1 reconstructed-quaternion contract.
///
/// Components are binary32 values in `(w, x, y, z)` order. The squared norm is
/// evaluated after exact promotion to binary64 and in the operation order
/// fixed by MGS FC §5.10.1.
pub fn validate_gaussian_stream_quaternion_v1(
    quaternion_wxyz: [f32; 4],
) -> Result<(), GaussianStreamQuaternionError> {
    if quaternion_wxyz.iter().any(|value| !value.is_finite()) {
        return Err(GaussianStreamQuaternionError::non_finite());
    }
    let [w, x, y, z] = quaternion_wxyz.map(f64::from);
    let norm_squared = ((w * w + x * x) + y * y) + z * z;
    if !norm_squared.is_finite()
        || (norm_squared - 1.0).abs() > GAUSSIAN_STREAM_QUATERNION_NORM_SQUARED_TOLERANCE_V1
    {
        return Err(GaussianStreamQuaternionError::norm_squared_out_of_tolerance(norm_squared));
    }
    Ok(())
}

fn validate_smallest_three_codes_v1(
    values: [f32; 3],
    omitted: usize,
) -> Result<(), GaussianStreamQuaternionError> {
    let sum_squared = (values[0] * values[0] + values[1] * values[1]) + values[2] * values[2];
    if sum_squared <= 1.0 {
        // The three encoded components are bounded by 1/sqrt(2). For the
        // schema's two encodings, binary32 reconstruction of the omitted
        // component can contribute far less than the 1e-5 binary64
        // squared-norm tolerance. Runtime publication therefore does not
        // need the considerably more expensive reference sqrt merely to
        // decide whether the record is admissible.
        return Ok(());
    }

    // The reference decoder clamps the omitted radicand to zero in this
    // branch. Build that exact final quaternion and apply the normative
    // binary64 operation order so rejection at the upper boundary remains
    // identical to the reference path.
    let mut quaternion = [0.0_f32; 4];
    let mut source = 0_usize;
    for (component, output) in quaternion.iter_mut().enumerate() {
        if component != omitted {
            *output = values[source];
            source += 1;
        }
    }
    validate_gaussian_stream_quaternion_v1(quaternion)
}

/// Validates one packed smallest-three word without materializing its
/// reference-decoded quaternion.
///
/// This is the bounded-cost publication path for runtimes. Tools and
/// conformance implementations that need decoded component bits must use
/// [`decode_gaussian_packed_v1_quaternion`] instead.
pub fn validate_gaussian_packed_v1_quaternion_codes(
    word: u32,
) -> Result<(), GaussianStreamQuaternionError> {
    let omitted = (word >> 30) as usize;
    let mut values = [0.0_f32; 3];
    for (encoded_index, value) in values.iter_mut().enumerate() {
        let encoded = (word >> (encoded_index * 10)) & 0x3ff;
        *value = (encoded as f32 / 1023.0 * 2.0 - 1.0) * std::f32::consts::FRAC_1_SQRT_2;
    }
    validate_smallest_three_codes_v1(values, omitted)
}

/// Validates one codebook-Q16 smallest-three record without materializing its
/// reference-decoded quaternion.
///
/// This preserves the wire acceptance boundary while avoiding one software
/// reference square root per splat during runtime publication.
pub fn validate_gaussian_codebook_q16_v1_quaternion_codes(
    codes: [u8; 3],
    selector: u8,
) -> Result<(), GaussianStreamQuaternionError> {
    if selector > 3 {
        return Err(GaussianStreamQuaternionError::invalid_selector(selector));
    }
    let values = codes.map(|code| (f32::from(code) / 255.0 - 0.5) * std::f32::consts::SQRT_2);
    validate_smallest_three_codes_v1(values, selector as usize)
}

/// Reconstructs and validates one `myth-packed-v1` smallest-three quaternion.
///
/// `myth-block-position-q16-v1` preserves this word bit-for-bit and therefore
/// uses the same decoder.
pub fn decode_gaussian_packed_v1_quaternion(
    word: u32,
) -> Result<[f32; 4], GaussianStreamQuaternionError> {
    let omitted = (word >> 30) as usize;
    let mut quaternion = [0.0_f32; 4];
    let mut encoded_index = 0;
    let mut sum_squared = 0.0_f32;
    for (component, output) in quaternion.iter_mut().enumerate() {
        if component == omitted {
            continue;
        }
        let encoded = (word >> (encoded_index * 10)) & 0x3ff;
        let value = (encoded as f32 / 1023.0 * 2.0 - 1.0) * std::f32::consts::FRAC_1_SQRT_2;
        *output = value;
        sum_squared += value * value;
        encoded_index += 1;
    }
    quaternion[omitted] = sqrt_f32_v1((1.0 - sum_squared).max(0.0));
    validate_gaussian_stream_quaternion_v1(quaternion)?;
    Ok(quaternion)
}

/// Reconstructs and validates one `myth-codebook-q16-v1` smallest-three
/// quaternion.
///
/// `selector` is the canonical record value in `0..=3`, not its GPU byte
/// representation in `252..=255`.
pub fn decode_gaussian_codebook_q16_v1_quaternion(
    codes: [u8; 3],
    selector: u8,
) -> Result<[f32; 4], GaussianStreamQuaternionError> {
    if selector > 3 {
        return Err(GaussianStreamQuaternionError::invalid_selector(selector));
    }
    let values = codes.map(|code| (f32::from(code) / 255.0 - 0.5) * std::f32::consts::SQRT_2);
    let sum_squared = (values[0] * values[0] + values[1] * values[1]) + values[2] * values[2];
    let omitted_value = sqrt_f32_v1((1.0 - sum_squared).max(0.0));
    let mut quaternion = [0.0_f32; 4];
    let mut source = 0_usize;
    for (component, output) in quaternion.iter_mut().enumerate() {
        if component == selector as usize {
            *output = omitted_value;
        } else {
            *output = values[source];
            source += 1;
        }
    }
    validate_gaussian_stream_quaternion_v1(quaternion)?;
    Ok(quaternion)
}

#[cfg(test)]
mod tests {
    use super::{
        GaussianStreamQuaternionErrorCode, decode_gaussian_codebook_q16_v1_quaternion,
        decode_gaussian_packed_v1_quaternion, validate_gaussian_codebook_q16_v1_quaternion_codes,
        validate_gaussian_packed_v1_quaternion_codes, validate_gaussian_stream_quaternion_v1,
    };

    #[test]
    fn smallest_three_reconstruction_accepts_values_inside_the_norm_boundary() {
        assert!(
            validate_gaussian_stream_quaternion_v1([1.0, 0.003, 0.0, 0.0]).is_ok(),
            "a binary64 squared-norm error below 1e-5 must remain valid"
        );
        let packed_identity = (512 << 20) | (512 << 10) | 512;
        assert!(decode_gaussian_packed_v1_quaternion(packed_identity).is_ok());
        assert!(validate_gaussian_packed_v1_quaternion_codes(packed_identity).is_ok());
        assert!(decode_gaussian_codebook_q16_v1_quaternion([128; 3], 0).is_ok());
        assert!(validate_gaussian_codebook_q16_v1_quaternion_codes([128; 3], 0).is_ok());
    }

    #[test]
    fn smallest_three_reconstruction_rejects_values_beyond_the_norm_boundary() {
        let boundary_error =
            validate_gaussian_stream_quaternion_v1([1.0, 0.0032, 0.0, 0.0]).unwrap_err();
        let packed_error = decode_gaussian_packed_v1_quaternion(0).unwrap_err();
        let codebook_error = decode_gaussian_codebook_q16_v1_quaternion([0; 3], 0).unwrap_err();
        let fast_packed_error = validate_gaussian_packed_v1_quaternion_codes(0).unwrap_err();
        let fast_codebook_error =
            validate_gaussian_codebook_q16_v1_quaternion_codes([0; 3], 0).unwrap_err();
        assert_eq!(
            boundary_error.code(),
            GaussianStreamQuaternionErrorCode::NormSquaredOutOfTolerance
        );
        assert_eq!(
            packed_error.code(),
            GaussianStreamQuaternionErrorCode::NormSquaredOutOfTolerance
        );
        assert_eq!(
            codebook_error.code(),
            GaussianStreamQuaternionErrorCode::NormSquaredOutOfTolerance
        );
        assert_eq!(fast_packed_error.code(), packed_error.code());
        assert_eq!(fast_codebook_error.code(), codebook_error.code());
    }
}
