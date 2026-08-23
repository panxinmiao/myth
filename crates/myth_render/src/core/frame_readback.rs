//! On-demand readback of the next successfully submitted final-LDR frame.
//!
//! Unlike [`super::ReadbackStream`], this path is deliberately single-shot:
//! it records one copy in the renderer's existing frame command buffer and
//! owns no GPU allocation while idle. Windowed rendering first branches the
//! final LDR source into a temporary capture target, so this path does not rely
//! on swap-chain `COPY_SRC` support. Surface-only overlays appended after the
//! Engine final-LDR present boundary are intentionally not part of the frame.

use std::fmt;

/// Opaque identity for one frame-readback request.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FrameReadbackRequestId(u64);

/// Transfer function used by the returned RGB channels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameReadbackColorSpace {
    Linear,
    Srgb,
}

/// Byte order of one tightly packed four-byte readback pixel.
///
/// The Engine intentionally reports the physical surface order instead of
/// spending CPU time normalizing an occasional readback. Consumers can either
/// accept the native order or swizzle while encoding their final image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameReadbackPixelFormat {
    Rgba8,
    Bgra8,
}

/// A tightly packed, top-to-bottom four-byte color frame.
///
/// Alpha is preserved exactly as stored in the submitted color target;
/// consumers that require an opaque image should composite it explicitly.
#[derive(Debug, PartialEq, Eq)]
pub struct FrameReadback {
    pub width: u32,
    pub height: u32,
    pub pixel_format: FrameReadbackPixelFormat,
    pub color_space: FrameReadbackColorSpace,
    pub pixels: Vec<u8>,
}

/// Failure to start or finish a one-shot frame readback.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FrameReadbackError {
    NotInitialized,
    UnsupportedTarget,
    Busy,
    UnknownRequest,
    MapFailed(String),
}

impl fmt::Display for FrameReadbackError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotInitialized => write!(f, "renderer is not initialized"),
            Self::UnsupportedTarget => {
                write!(
                    f,
                    "the current render target does not support RGBA8 frame readback"
                )
            }
            Self::Busy => write!(f, "a frame readback is already pending"),
            Self::UnknownRequest => write!(f, "frame readback request is not active"),
            Self::MapFailed(message) => write!(f, "frame readback mapping failed: {message}"),
        }
    }
}

impl std::error::Error for FrameReadbackError {}

#[derive(Clone, Copy, Debug)]
struct CopyLayout {
    width: u32,
    height: u32,
    unpadded_bytes_per_row: u32,
    padded_bytes_per_row: u32,
    buffer_size: u64,
    pixel_format: FrameReadbackPixelFormat,
    color_space: FrameReadbackColorSpace,
}

impl CopyLayout {
    fn new(
        width: u32,
        height: u32,
        physical_format: wgpu::TextureFormat,
        rendered_view_format: wgpu::TextureFormat,
    ) -> Option<Self> {
        if width == 0 || height == 0 {
            return None;
        }
        let pixel_format = match physical_format {
            wgpu::TextureFormat::Rgba8Unorm | wgpu::TextureFormat::Rgba8UnormSrgb => {
                FrameReadbackPixelFormat::Rgba8
            }
            wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb => {
                FrameReadbackPixelFormat::Bgra8
            }
            _ => return None,
        };
        let unpadded_bytes_per_row = width.checked_mul(4)?;
        let alignment = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_bytes_per_row = unpadded_bytes_per_row
            .checked_add(alignment - 1)?
            .checked_div(alignment)?
            .checked_mul(alignment)?;
        let buffer_size = u64::from(padded_bytes_per_row).checked_mul(u64::from(height))?;
        Some(Self {
            width,
            height,
            unpadded_bytes_per_row,
            padded_bytes_per_row,
            buffer_size,
            pixel_format,
            color_space: if rendered_view_format.is_srgb() {
                FrameReadbackColorSpace::Srgb
            } else {
                FrameReadbackColorSpace::Linear
            },
        })
    }
}

struct Transfer {
    id: FrameReadbackRequestId,
    layout: CopyLayout,
    buffer: wgpu::Buffer,
}

struct Mapping {
    transfer: Transfer,
    receiver: flume::Receiver<Result<(), wgpu::BufferAsyncError>>,
}

enum State {
    Idle,
    Pending(FrameReadbackRequestId),
    Recorded(Transfer),
    Mapping(Mapping),
}

/// Renderer-owned state machine for at most one on-demand frame copy.
pub(crate) struct FrameReadbackQueue {
    next_id: u64,
    state: State,
}

impl Default for FrameReadbackQueue {
    fn default() -> Self {
        Self {
            next_id: 1,
            state: State::Idle,
        }
    }
}

impl FrameReadbackQueue {
    pub(crate) fn request(&mut self) -> Result<FrameReadbackRequestId, FrameReadbackError> {
        if !matches!(self.state, State::Idle) {
            return Err(FrameReadbackError::Busy);
        }
        let id = FrameReadbackRequestId(self.next_id);
        self.next_id = self.next_id.checked_add(1).unwrap_or(1);
        self.state = State::Pending(id);
        Ok(id)
    }

    pub(crate) fn cancel(&mut self, id: FrameReadbackRequestId) -> bool {
        if self.active_id() != Some(id) {
            return false;
        }
        let state = std::mem::replace(&mut self.state, State::Idle);
        if let State::Mapping(mapping) = state {
            // `unmap` terminates the pending map_async operation. The callback
            // may subsequently observe cancellation, but its receiver is
            // intentionally dropped and the logical one-shot slot is already
            // available to a replacement request.
            mapping.transfer.buffer.unmap();
        }
        true
    }

    pub(crate) fn has_pending(&self) -> bool {
        matches!(self.state, State::Pending(_))
    }

    /// Reports whether this request's copy reached GPU submission.
    ///
    /// A failed frame rolls [`State::Recorded`] back to [`State::Pending`], so
    /// callers observing the queue after that frame receive `false` again.
    pub(crate) fn was_submitted(
        &self,
        id: FrameReadbackRequestId,
    ) -> Result<bool, FrameReadbackError> {
        match &self.state {
            State::Pending(active) if *active == id => Ok(false),
            State::Recorded(transfer) if transfer.id == id => Ok(false),
            State::Mapping(mapping) if mapping.transfer.id == id => Ok(true),
            State::Idle | State::Pending(_) | State::Recorded(_) | State::Mapping(_) => {
                Err(FrameReadbackError::UnknownRequest)
            }
        }
    }

    pub(crate) fn record_pending(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        texture: &wgpu::Texture,
        width: u32,
        height: u32,
        physical_format: wgpu::TextureFormat,
        rendered_view_format: wgpu::TextureFormat,
    ) -> bool {
        let State::Pending(id) = self.state else {
            return false;
        };
        let Some(layout) = CopyLayout::new(width, height, physical_format, rendered_view_format)
        else {
            return false;
        };
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("One-shot Frame Readback"),
            size: layout.buffer_size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(layout.padded_bytes_per_row),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        self.state = State::Recorded(Transfer { id, layout, buffer });
        true
    }

    /// Arms mapping only after the frame command buffer reached the queue.
    pub(crate) fn commit_recorded(&mut self) {
        let State::Recorded(transfer) = std::mem::replace(&mut self.state, State::Idle) else {
            return;
        };
        let (sender, receiver) = flume::bounded(1);
        transfer
            .buffer
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                let _ = sender.send(result);
            });
        self.state = State::Mapping(Mapping { transfer, receiver });
    }

    /// Restores a request when the graph did not submit its encoded copy.
    pub(crate) fn rollback_recorded(&mut self) {
        let State::Recorded(transfer) = std::mem::replace(&mut self.state, State::Idle) else {
            return;
        };
        self.state = State::Pending(transfer.id);
    }

    pub(crate) fn try_take(
        &mut self,
        id: FrameReadbackRequestId,
    ) -> Result<Option<FrameReadback>, FrameReadbackError> {
        let State::Mapping(mapping) = &self.state else {
            return match self.active_id() {
                Some(active) if active == id => Ok(None),
                _ => Err(FrameReadbackError::UnknownRequest),
            };
        };
        if mapping.transfer.id != id {
            return Err(FrameReadbackError::UnknownRequest);
        }
        let result = match mapping.receiver.try_recv() {
            Ok(result) => result,
            Err(flume::TryRecvError::Empty) => return Ok(None),
            Err(flume::TryRecvError::Disconnected) => {
                self.state = State::Idle;
                return Err(FrameReadbackError::MapFailed(
                    "mapping callback disconnected".to_owned(),
                ));
            }
        };
        let State::Mapping(mapping) = std::mem::replace(&mut self.state, State::Idle) else {
            unreachable!();
        };
        result.map_err(|error| FrameReadbackError::MapFailed(error.to_string()))?;
        let pixels = extract_rgba(&mapping.transfer);
        mapping.transfer.buffer.unmap();
        Ok(Some(FrameReadback {
            width: mapping.transfer.layout.width,
            height: mapping.transfer.layout.height,
            pixel_format: mapping.transfer.layout.pixel_format,
            color_space: mapping.transfer.layout.color_space,
            pixels,
        }))
    }

    fn active_id(&self) -> Option<FrameReadbackRequestId> {
        match &self.state {
            State::Idle => None,
            State::Pending(id) => Some(*id),
            State::Recorded(transfer) => Some(transfer.id),
            State::Mapping(mapping) => Some(mapping.transfer.id),
        }
    }
}

fn extract_rgba(transfer: &Transfer) -> Vec<u8> {
    let layout = transfer.layout;
    let mapped = transfer.buffer.slice(..).get_mapped_range();
    let pixel_len = usize::try_from(layout.width)
        .ok()
        .and_then(|width| {
            usize::try_from(layout.height)
                .ok()
                .and_then(|height| width.checked_mul(height))
        })
        .and_then(|pixels| pixels.checked_mul(4))
        .expect("validated readback dimensions fit usize");
    let mut pixels = Vec::with_capacity(pixel_len);
    for row in 0..layout.height {
        let start = (row * layout.padded_bytes_per_row) as usize;
        let end = start + layout.unpadded_bytes_per_row as usize;
        let source = &mapped[start..end];
        pixels.extend_from_slice(source);
    }
    pixels
}

pub(crate) fn supports_rgba8_readback(format: wgpu::TextureFormat) -> bool {
    matches!(
        format,
        wgpu::TextureFormat::Rgba8Unorm
            | wgpu::TextureFormat::Rgba8UnormSrgb
            | wgpu::TextureFormat::Bgra8Unorm
            | wgpu::TextureFormat::Bgra8UnormSrgb
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::settings::{RendererInitConfig, RendererSettings};
    use crate::test_support::SharedTestContext;

    #[test]
    fn copy_layout_pads_rows_and_tracks_rendered_transfer_function() {
        let layout = CopyLayout::new(
            65,
            3,
            wgpu::TextureFormat::Bgra8Unorm,
            wgpu::TextureFormat::Bgra8UnormSrgb,
        )
        .unwrap();
        assert_eq!(layout.unpadded_bytes_per_row, 260);
        assert_eq!(layout.padded_bytes_per_row, 512);
        assert_eq!(layout.buffer_size, 1_536);
        assert_eq!(layout.pixel_format, FrameReadbackPixelFormat::Bgra8);
        assert_eq!(layout.color_space, FrameReadbackColorSpace::Srgb);
    }

    #[test]
    fn only_four_byte_rgba_surface_families_are_supported() {
        assert!(supports_rgba8_readback(wgpu::TextureFormat::Rgba8Unorm));
        assert!(supports_rgba8_readback(wgpu::TextureFormat::Bgra8UnormSrgb));
        assert!(!supports_rgba8_readback(wgpu::TextureFormat::Rgba16Float));
        assert!(
            CopyLayout::new(
                0,
                1,
                wgpu::TextureFormat::Rgba8Unorm,
                wgpu::TextureFormat::Rgba8UnormSrgb,
            )
            .is_none()
        );
    }

    #[test]
    fn pending_request_is_single_slot_and_cancellable_without_gpu_work() {
        let mut queue = FrameReadbackQueue::default();
        let request = queue.request().unwrap();
        assert_eq!(queue.was_submitted(request), Ok(false));
        assert_eq!(queue.request(), Err(FrameReadbackError::Busy));
        assert!(queue.has_pending());
        assert!(queue.cancel(request));
        assert!(!queue.has_pending());
        assert_eq!(
            queue.was_submitted(request),
            Err(FrameReadbackError::UnknownRequest)
        );
        assert!(!queue.cancel(request));
        assert_ne!(queue.request().unwrap(), request);
    }

    #[test]
    fn rollback_of_an_unsubmitted_copy_restores_the_pending_request() {
        let context = pollster::block_on(SharedTestContext::new_headless(
            &RendererInitConfig::default(),
            &RendererSettings::default(),
            65,
            3,
            None,
        ))
        .expect("headless GPU context required");
        let texture = context
            .headless_texture
            .as_ref()
            .expect("headless target missing");
        let mut encoder = context
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Unsubmitted Frame Readback Test Encoder"),
            });
        let mut queue = FrameReadbackQueue::default();
        let request = queue.request().unwrap();

        assert!(queue.record_pending(
            &context.device,
            &mut encoder,
            texture,
            65,
            3,
            texture.format(),
            context.surface_view_format,
        ));
        assert_eq!(queue.was_submitted(request), Ok(false));
        drop(encoder);
        queue.rollback_recorded();

        assert!(queue.has_pending());
        assert_eq!(queue.was_submitted(request), Ok(false));
        assert_eq!(queue.try_take(request), Ok(None));

        let mut encoder = context
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Submitted Frame Readback Test Encoder"),
            });
        assert!(queue.record_pending(
            &context.device,
            &mut encoder,
            texture,
            65,
            3,
            texture.format(),
            context.surface_view_format,
        ));
        context.queue.submit([encoder.finish()]);
        queue.commit_recorded();
        assert_eq!(queue.was_submitted(request), Ok(true));
        assert!(queue.cancel(request));
        assert!(!queue.has_pending());
        assert_ne!(queue.request().unwrap(), request);
    }
}
