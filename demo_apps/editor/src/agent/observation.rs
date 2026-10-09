//! Encode the engine's final-LDR readback, cropped to the scene viewport.
//! The renderer excludes surface-only UI overlays from this capture path.

mod diagnostics;

use super::protocol::{MAX_IMAGE_BYTES, ToolReply};
use base64::Engine as _;
use diagnostics::DiagnosticsAccumulator;
use myth::renderer::core::{FrameReadback, FrameReadbackColorSpace, FrameReadbackPixelFormat};
use serde_json::{Value, json};

pub use diagnostics::ViewportDiagnostics;

pub const MAX_IMAGE_EDGE: u32 = 1280;

pub struct EncodedViewport {
    pub image: String,
    pub dimensions: [u32; 2],
    pub diagnostics: ViewportDiagnostics,
}

impl EncodedViewport {
    /// Image and measurements always describe the same captured frame. The
    /// caller rejects stale revisions before publishing this reply.
    #[must_use]
    pub fn into_tool_reply(self, capture: Option<Value>) -> ToolReply {
        ToolReply {
            value: json!({
                "ok": true,
                "capture": capture.unwrap_or(Value::Null),
                "image_dimensions": self.dimensions,
                "image_diagnostics": self.diagnostics,
            }),
            image: Some(self.image),
        }
    }
}

pub fn encode_viewport(frame: FrameReadback, crop: [u32; 4]) -> Result<EncodedViewport, String> {
    let [x, y, width, height] = crop;
    if width == 0
        || height == 0
        || x.checked_add(width).is_none_or(|v| v > frame.width)
        || y.checked_add(height).is_none_or(|v| v > frame.height)
        || u64::from(frame.width)
            .checked_mul(u64::from(frame.height))
            .and_then(|n| n.checked_mul(4))
            != Some(frame.pixels.len() as u64)
    {
        return Err("Viewport capture dimensions are invalid or changed during capture.".into());
    }
    let source = image::RgbaImage::from_raw(frame.width, frame.height, frame.pixels)
        .ok_or("Invalid frame readback pixels")?;
    let mut image = image::imageops::crop_imm(&source, x, y, width, height).to_image();
    drop(source);
    let mut diagnostics = DiagnosticsAccumulator::new(frame.color_space);
    // Work only on the scene crop. Normalize physical surface order and its
    // transfer function before resizing; captures are always opaque.
    for pixel in image.pixels_mut() {
        if frame.pixel_format == FrameReadbackPixelFormat::Bgra8 {
            pixel.0.swap(0, 2);
        }
        diagnostics.observe(pixel.0);
        if frame.color_space == FrameReadbackColorSpace::Linear {
            for value in &mut pixel.0[..3] {
                let linear = f32::from(*value) / 255.0;
                let srgb = if linear <= 0.003_130_8 {
                    linear * 12.92
                } else {
                    1.055 * linear.powf(1.0 / 2.4) - 0.055
                };
                *value = (srgb * 255.0).round().clamp(0.0, 255.0) as u8;
            }
        }
        pixel.0[3] = 255;
    }
    let diagnostics = diagnostics.finish(crop);
    let image = image::DynamicImage::ImageRgba8(image);
    let mut image = if width > MAX_IMAGE_EDGE || height > MAX_IMAGE_EDGE {
        image.resize(
            MAX_IMAGE_EDGE,
            MAX_IMAGE_EDGE,
            image::imageops::FilterType::Triangle,
        )
    } else {
        image
    };
    let dimensions = [image.width(), image.height()];
    let mut png = std::io::Cursor::new(Vec::new());
    image
        .write_to(&mut png, image::ImageFormat::Png)
        .map_err(|error| format!("Could not encode viewport: {error}"))?;
    if let Some(uri) = bounded_data_url("data:image/png;base64,", png.get_ref()) {
        return Ok(EncodedViewport {
            image: uri,
            dimensions,
            diagnostics,
        });
    }
    // Noisy render targets can exceed the transport budget as PNG. Prefer a
    // quality-80 JPEG before reducing the image further. Bound the complete
    // data URL, including base64 expansion and its MIME prefix.
    for _ in 0..8 {
        let rgb = image.to_rgb8();
        let mut jpeg = Vec::new();
        image::codecs::jpeg::JpegEncoder::new_with_quality(&mut jpeg, 80)
            .encode(
                rgb.as_raw(),
                rgb.width(),
                rgb.height(),
                image::ExtendedColorType::Rgb8,
            )
            .map_err(|error| format!("Could not encode viewport: {error}"))?;
        if let Some(uri) = bounded_data_url("data:image/jpeg;base64,", &jpeg) {
            return Ok(EncodedViewport {
                image: uri,
                dimensions: [image.width(), image.height()],
                diagnostics,
            });
        }
        image = image.resize(
            (image.width() / 2).max(1),
            (image.height() / 2).max(1),
            image::imageops::FilterType::Triangle,
        );
    }
    Err("Viewport image exceeds the 4 MiB transport limit.".into())
}

fn bounded_data_url(prefix: &str, bytes: &[u8]) -> Option<String> {
    let size = bytes
        .len()
        .div_ceil(3)
        .checked_mul(4)?
        .checked_add(prefix.len())?;
    (size <= MAX_IMAGE_BYTES).then(|| {
        format!(
            "{prefix}{}",
            base64::engine::general_purpose::STANDARD.encode(bytes)
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn frame() -> FrameReadback {
        FrameReadback {
            width: 2,
            height: 1,
            pixel_format: FrameReadbackPixelFormat::Bgra8,
            color_space: FrameReadbackColorSpace::Srgb,
            pixels: vec![1, 2, 3, 0, 100, 110, 120, 255],
        }
    }
    #[expect(
        clippy::float_cmp,
        reason = "A crop with no dark pixels must report exactly zero dark fraction."
    )]
    #[test]
    fn crop_normalizes_bgra_and_excludes_other_pixels() {
        let EncodedViewport {
            image: uri,
            dimensions,
            diagnostics,
        } = encode_viewport(frame(), [1, 0, 1, 1]).unwrap();
        let bytes = base64::engine::general_purpose::STANDARD
            .decode(uri.split_once(',').unwrap().1)
            .unwrap();
        let png = image::load_from_memory(&bytes).unwrap().to_rgba8();
        assert_eq!(dimensions, [1, 1]);
        assert_eq!(png.get_pixel(0, 0).0, [120, 110, 100, 255]);
        assert_eq!(diagnostics.pixel_count, 1);
        assert_eq!(diagnostics.measured_viewport_pixels, [1, 0, 1, 1]);
        assert_eq!(diagnostics.dark_pixel_fraction, 0.0);
    }
    #[test]
    fn invalid_crop_and_pixel_length_are_rejected() {
        assert!(encode_viewport(frame(), [1, 0, u32::MAX, 1]).is_err());
        assert!(encode_viewport(frame(), [0, 0, 0, 1]).is_err());
        let mut broken = frame();
        broken.pixels.pop();
        assert!(encode_viewport(broken, [0, 0, 1, 1]).is_err());
        let mut overflow = frame();
        overflow.width = u32::MAX;
        overflow.height = u32::MAX;
        assert!(encode_viewport(overflow, [0, 0, 1, 1]).is_err());
    }

    fn decode(uri: &str) -> image::RgbaImage {
        let bytes = base64::engine::general_purpose::STANDARD
            .decode(uri.split_once(',').unwrap().1)
            .unwrap();
        image::load_from_memory(&bytes).unwrap().to_rgba8()
    }

    #[test]
    fn linear_pixels_are_encoded_as_srgb_without_alpha_transparency() {
        let linear = FrameReadback {
            width: 2,
            height: 1,
            pixel_format: FrameReadbackPixelFormat::Rgba8,
            color_space: FrameReadbackColorSpace::Linear,
            pixels: vec![0, 1, 255, 0, 64, 128, 255, 127],
        };
        let EncodedViewport {
            image: uri,
            dimensions,
            diagnostics,
        } = encode_viewport(linear, [0, 0, 2, 1]).unwrap();
        assert_eq!(dimensions, [2, 1]);
        assert!(uri.starts_with("data:image/png;base64,"));
        let image = decode(&uri);
        assert_eq!(image.get_pixel(0, 0).0, [0, 13, 255, 255]);
        assert_eq!(image.get_pixel(1, 0).0, [137, 188, 255, 255]);
        let expected =
            (0.7152 / 255.0 + 0.0722 + 0.2126 * 64.0 / 255.0 + 0.7152 * 128.0 / 255.0 + 0.0722)
                / 2.0;
        assert!((diagnostics.luminance.mean - expected).abs() < 1e-12);
    }

    #[test]
    fn large_viewports_preserve_aspect_ratio_and_never_upscale_small_crops() {
        let frame = FrameReadback {
            width: 2560,
            height: 640,
            pixel_format: FrameReadbackPixelFormat::Rgba8,
            color_space: FrameReadbackColorSpace::Srgb,
            pixels: [12, 34, 56, 255].repeat(2560 * 640),
        };
        let EncodedViewport {
            image: uri,
            dimensions,
            diagnostics,
        } = encode_viewport(frame, [0, 0, 2560, 640]).unwrap();
        assert_eq!(dimensions, [1280, 320]);
        let image = decode(&uri);
        assert_eq!(image.dimensions(), (1280, 320));
        assert_eq!(image.get_pixel(640, 160).0, [12, 34, 56, 255]);
        assert!(uri.len() <= MAX_IMAGE_BYTES);
        assert_eq!(diagnostics.pixel_count, 2560 * 640);
    }

    #[test]
    fn high_entropy_viewport_falls_back_to_a_bounded_jpeg() {
        let mut state = 0x6d2b_79f5_u32;
        let mut pixels = Vec::with_capacity(1280 * 1280 * 4);
        for _ in 0..1280 * 1280 {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            let bytes = state.to_le_bytes();
            pixels.extend_from_slice(&[bytes[0], bytes[1], bytes[2], 255]);
        }
        let frame = FrameReadback {
            width: 1280,
            height: 1280,
            pixel_format: FrameReadbackPixelFormat::Rgba8,
            color_space: FrameReadbackColorSpace::Srgb,
            pixels,
        };
        let EncodedViewport {
            image: uri,
            dimensions,
            diagnostics,
        } = encode_viewport(frame, [0, 0, 1280, 1280]).unwrap();
        assert!(uri.starts_with("data:image/jpeg;base64,"));
        assert!(uri.len() <= MAX_IMAGE_BYTES);
        assert_eq!(dimensions, [1280, 1280]);
        assert_eq!(decode(&uri).dimensions(), (1280, 1280));
        assert_eq!(diagnostics.pixel_count, 1280 * 1280);
        assert_eq!(
            diagnostics.source,
            "final_ldr_viewport_before_resize_and_compression"
        );
    }

    #[test]
    fn tool_reply_preserves_capture_identity_and_separates_diagnostics_from_image() {
        let captured = encode_viewport(frame(), [1, 0, 1, 1]).unwrap();
        let metadata = json!({"base_revision":42,"proposal_id":"candidate-7","runtime_camera_id":"camera-2","animation_inspection":{"sample_id":"sample-3"}});
        let reply = captured.into_tool_reply(Some(metadata.clone()));
        assert_eq!(reply.value["capture"], metadata);
        assert_eq!(reply.value["image_dimensions"], json!([1, 1]));
        assert_eq!(reply.value["image_diagnostics"]["pixel_count"], 1);
        assert_eq!(
            reply.value["image_diagnostics"]["measured_viewport_pixels"],
            json!([1, 0, 1, 1])
        );
        assert!(reply.image.unwrap().starts_with("data:image/png;base64,"));
        // Statistics remain in the bounded text result, never duplicating image data.
        assert!(serde_json::to_vec(&reply.value).unwrap().len() < 8 * 1024);
    }

    #[expect(
        clippy::float_cmp,
        reason = "The equal black and white fixture has exact binary fractions and endpoint percentiles."
    )]
    #[test]
    fn measurements_exclude_outside_crop_and_precede_downsampling() {
        let mut pixels = vec![255, 255, 255, 255];
        for _ in 0..1280 {
            pixels.extend_from_slice(&[0, 0, 0, 255, 255, 255, 255, 255]);
        }
        pixels.extend_from_slice(&[255, 255, 255, 255]);
        let frame = FrameReadback {
            width: 2562,
            height: 1,
            pixel_format: FrameReadbackPixelFormat::Rgba8,
            color_space: FrameReadbackColorSpace::Srgb,
            pixels,
        };
        let capture = encode_viewport(frame, [1, 0, 2560, 1]).unwrap();
        assert_eq!(capture.dimensions, [1280, 1]);
        assert_eq!(capture.diagnostics.pixel_count, 2560);
        assert_eq!(capture.diagnostics.dark_pixel_fraction, 0.5);
        assert_eq!(capture.diagnostics.near_white_pixel_fraction, 0.5);
        assert_eq!(capture.diagnostics.luminance.mean, 0.5);
        assert_eq!(capture.diagnostics.luminance.p50, 0.0);
        assert_eq!(capture.diagnostics.luminance.p95, 1.0);
        // Downsampling blends neighboring dark/light source pixels. Computing
        // statistics from this transport image would lose their distribution.
        let image = decode(&capture.image);
        assert!((1..255).contains(&image.get_pixel(640, 0)[0]));
    }
}
