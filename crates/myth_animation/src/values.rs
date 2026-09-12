use glam::{Quat, Vec3, Vec4};
use myth_core::MAX_MORPH_TARGETS;
use smallvec::{SmallVec, smallvec};

/// Trait for types that support keyframe interpolation.
///
/// Implementations must provide linear and cubic Hermite spline interpolation.
/// The trait requires `Clone` for value copying during keyframe sampling.
pub trait Interpolatable: Clone + Sized {
    fn interpolate_linear(start: &Self, end: &Self, t: f32) -> Self;

    fn interpolate_cubic(
        v0: &Self,
        out_tangent0: &Self,
        in_tangent1: &Self,
        v1: &Self,
        t: f32,
        dt: f32,
    ) -> Self;

    fn interpolate_linear_into(start: &Self, end: &Self, t: f32, out: &mut Self) {
        *out = Self::interpolate_linear(start, end, t);
    }

    fn interpolate_cubic_into(
        v0: &Self,
        out_tangent0: &Self,
        in_tangent1: &Self,
        v1: &Self,
        t: f32,
        dt: f32,
        out: &mut Self,
    ) {
        *out = Self::interpolate_cubic(v0, out_tangent0, in_tangent1, v1, t, dt);
    }
}

/// Container for morph target blend weights.
///
/// Uses `SmallVec` to avoid heap allocation for common morph target counts
/// (up to [`MAX_MORPH_TARGETS`] weights stored inline on the stack).
#[repr(C)]
#[derive(Clone, Debug, Default)]
pub struct MorphWeightData {
    pub weights: SmallVec<[f32; MAX_MORPH_TARGETS]>,
}

impl MorphWeightData {
    /// Creates a zero-initialized weight vector of the given length.
    #[must_use]
    pub fn allocate(n: usize) -> Self {
        Self {
            weights: smallvec![0.0; n],
        }
    }

    /// Performs zero-allocation linear interpolation, writing results directly
    /// into a pre-allocated output buffer.
    ///
    /// The number of weights written is `min(start.len, end.len, out_buffer.len)`.
    pub fn interpolate_linear_into(start: &Self, end: &Self, t: f32, out_buffer: &mut [f32]) {
        let len = start
            .weights
            .len()
            .min(end.weights.len())
            .min(out_buffer.len());
        // for i in 0..len {
        for (i, item) in out_buffer.iter_mut().enumerate().take(len) {
            *item = start.weights[i] + (end.weights[i] - start.weights[i]) * t;
        }
    }

    /// Performs zero-allocation cubic Hermite interpolation, writing results
    /// directly into a pre-allocated output buffer.
    pub fn interpolate_cubic_into(
        v0: &Self,
        out_tangent0: &Self,
        in_tangent1: &Self,
        v1: &Self,
        t: f32,
        dt: f32,
        out_buffer: &mut [f32],
    ) {
        let t2 = t * t;
        let t3 = t2 * t;
        let s2 = -2.0 * t3 + 3.0 * t2;
        let s3 = t3 - t2;
        let s0 = 1.0 - s2;
        let s1 = s3 - t2 + t;

        let len = v0.weights.len().min(v1.weights.len()).min(out_buffer.len());
        for (i, item) in out_buffer.iter_mut().enumerate().take(len) {
            let m0 = out_tangent0.weights[i] * dt;
            let m1 = in_tangent1.weights[i] * dt;
            *item = s0 * v0.weights[i] + s1 * m0 + s2 * v1.weights[i] + s3 * m1;
        }
    }
}

impl Interpolatable for MorphWeightData {
    fn interpolate_linear(start: &Self, end: &Self, t: f32) -> Self {
        let len = start.weights.len().max(end.weights.len());
        let mut result = MorphWeightData::allocate(len);
        for i in 0..len {
            let s = if i < start.weights.len() {
                start.weights[i]
            } else {
                0.0
            };
            let e = if i < end.weights.len() {
                end.weights[i]
            } else {
                0.0
            };
            result.weights[i] = s + (e - s) * t;
        }
        result
    }

    fn interpolate_cubic(
        v0: &Self,
        out_tangent0: &Self,
        in_tangent1: &Self,
        v1: &Self,
        t: f32,
        dt: f32,
    ) -> Self {
        let t2 = t * t;
        let t3 = t2 * t;
        let s2 = -2.0 * t3 + 3.0 * t2;
        let s3 = t3 - t2;
        let s0 = 1.0 - s2;
        let s1 = s3 - t2 + t;

        let len = v0.weights.len().max(v1.weights.len());
        let mut result = MorphWeightData::allocate(len);

        for i in 0..len {
            let m0 = out_tangent0.weights[i] * dt;
            let m1 = in_tangent1.weights[i] * dt;
            result.weights[i] = s0 * v0.weights[i] + s1 * m0 + s2 * v1.weights[i] + s3 * m1;
        }
        result
    }

    fn interpolate_linear_into(start: &Self, end: &Self, t: f32, out: &mut Self) {
        let len = start.weights.len().min(end.weights.len());
        out.weights.resize(len, 0.0);
        for i in 0..len {
            out.weights[i] = start.weights[i] + (end.weights[i] - start.weights[i]) * t;
        }
    }

    fn interpolate_cubic_into(
        v0: &Self,
        out_tangent0: &Self,
        in_tangent1: &Self,
        v1: &Self,
        t: f32,
        dt: f32,
        out: &mut Self,
    ) {
        let len = v0.weights.len().min(v1.weights.len());
        out.weights.resize(len, 0.0);

        let t2 = t * t;
        let t3 = t2 * t;
        let s2 = -2.0 * t3 + 3.0 * t2;
        let s3 = t3 - t2;
        let s0 = 1.0 - s2;
        let s1 = s3 - t2 + t;

        for i in 0..len {
            let m0 = out_tangent0.weights[i] * dt;
            let m1 = in_tangent1.weights[i] * dt;
            out.weights[i] = s0 * v0.weights[i] + s1 * m0 + s2 * v1.weights[i] + s3 * m1;
        }
    }
}

impl Interpolatable for f32 {
    fn interpolate_linear(start: &Self, end: &Self, t: f32) -> Self {
        start + (end - start) * t
    }

    fn interpolate_cubic(
        v0: &Self,
        out_tangent0: &Self,
        in_tangent1: &Self,
        v1: &Self,
        t: f32,
        dt: f32,
    ) -> Self {
        let t2 = t * t;
        let t3 = t2 * t;

        let s2 = -2.0 * t3 + 3.0 * t2;
        let s3 = t3 - t2;
        let s0 = 1.0 - s2;
        let s1 = s3 - t2 + t;

        let m0 = out_tangent0 * dt;
        let m1 = in_tangent1 * dt;

        s0 * v0 + s1 * m0 + s2 * v1 + s3 * m1
    }
}

impl Interpolatable for Vec3 {
    fn interpolate_linear(start: &Self, end: &Self, t: f32) -> Self {
        start.lerp(*end, t)
    }

    fn interpolate_cubic(
        v0: &Self,
        out_tangent0: &Self,
        in_tangent1: &Self,
        v1: &Self,
        t: f32,
        dt: f32,
    ) -> Self {
        let t2 = t * t;
        let t3 = t2 * t;

        let s2 = -2.0 * t3 + 3.0 * t2;
        let s3 = t3 - t2;
        let s0 = 1.0 - s2;
        let s1 = s3 - t2 + t;

        let m0 = out_tangent0 * dt;
        let m1 = in_tangent1 * dt;

        v0 * s0 + m0 * s1 + v1 * s2 + m1 * s3
    }
}

impl Interpolatable for Quat {
    fn interpolate_linear(start: &Self, end: &Self, t: f32) -> Self {
        start.slerp(*end, t)
    }

    fn interpolate_cubic(
        v0: &Self,
        out_tangent0: &Self,
        in_tangent1: &Self,
        v1: &Self,
        t: f32,
        dt: f32,
    ) -> Self {
        let t2 = t * t;
        let t3 = t2 * t;

        let s2 = -2.0 * t3 + 3.0 * t2;
        let s3 = t3 - t2;
        let s0 = 1.0 - s2;
        let s1 = s3 - t2 + t;

        let v0_v = Vec4::from(*v0);
        let v1_v = Vec4::from(*v1);
        let m0_v = Vec4::from(*out_tangent0) * dt;
        let m1_v = Vec4::from(*in_tangent1) * dt;

        let result = v0_v * s0 + m0_v * s1 + v1_v * s2 + m1_v * s3;
        let length_squared = result.length_squared();
        if result.is_finite() && length_squared.is_finite() && length_squared > f32::MIN_POSITIVE {
            return Quat::from_vec4(result).normalize();
        }
        // Finite authored tangents can overflow f32 during Hermite evaluation,
        // and antipodal knots can cancel exactly. Avoid propagating an invalid
        // rotation into node matrices, culling, and subsequent animation blends.
        let t = f64::from(t);
        let t2 = t * t;
        let t3 = t2 * t;
        let weights = [
            1.0 + 2.0 * t3 - 3.0 * t2,
            (t3 - 2.0 * t2 + t) * f64::from(dt),
            (t3 - t2) * f64::from(dt),
            -2.0 * t3 + 3.0 * t2,
        ];
        let inputs = [
            v0.to_array(),
            out_tangent0.to_array(),
            in_tangent1.to_array(),
            v1.to_array(),
        ];
        let result: [f64; 4] = std::array::from_fn(|channel| {
            (0..4)
                .map(|index| f64::from(inputs[index][channel]) * weights[index])
                .sum()
        });
        let length = result.iter().map(|value| value * value).sum::<f64>().sqrt();
        if length.is_finite() && length > 0.0 {
            Quat::from_array(result.map(|value| (value / length) as f32))
        } else {
            v0.slerp(*v1, t as f32)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cubic_quaternion_cancellation_and_large_tangents_produce_finite_rotations() {
        let zero = Quat::from_array([0.0; 4]);
        let opposite = Quat::from_array([0.0, 0.0, 0.0, -1.0]);
        let value = Quat::interpolate_cubic(&Quat::IDENTITY, &zero, &zero, &opposite, 0.5, 1.0);
        assert!(value.is_finite() && value.dot(Quat::IDENTITY).abs() > 0.99999);
        let large = Quat::from_array([f32::MAX; 4]);
        let value = Quat::interpolate_cubic(
            &Quat::IDENTITY,
            &large,
            &zero,
            &Quat::IDENTITY,
            0.5,
            f32::MAX,
        );
        assert!(value.is_finite() && (value.length() - 1.0).abs() < 1.0e-6);
        assert!(value.dot(Quat::from_array([0.5; 4])).abs() > 0.99999);
    }

    #[test]
    fn reused_morph_buffer_shrinks_between_independent_targets() {
        let a = MorphWeightData {
            weights: smallvec![0.0, 1.0, 0.5],
        };
        let b = MorphWeightData {
            weights: smallvec![1.0, 0.0, 0.25],
        };
        let short = MorphWeightData {
            weights: smallvec![0.5],
        };
        let mut output = MorphWeightData::default();
        <MorphWeightData as Interpolatable>::interpolate_linear_into(&a, &b, 0.5, &mut output);
        assert_eq!(output.weights.len(), 3);
        <MorphWeightData as Interpolatable>::interpolate_linear_into(
            &short,
            &short,
            0.5,
            &mut output,
        );
        assert_eq!(output.weights.as_slice(), &[0.5]);
        output.weights.resize(8, 1.0);
        let zero = MorphWeightData {
            weights: smallvec![0.0],
        };
        <MorphWeightData as Interpolatable>::interpolate_cubic_into(
            &short,
            &zero,
            &zero,
            &short,
            0.5,
            1.0,
            &mut output,
        );
        assert_eq!(output.weights.as_slice(), &[0.5]);
    }
}
