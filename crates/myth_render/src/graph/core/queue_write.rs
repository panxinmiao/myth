use std::marker::PhantomData;
use std::rc::Rc;

use parking_lot::Mutex;

const STAGING_BELT_CHUNK_SIZE: wgpu::BufferAddress = 1024 * 1024;

/// CPU-to-GPU upload implementation used by an RDG frame attempt.
///
/// `DeferredQueueWrites` is a temporary WebKit compatibility path. Keep the
/// selection centralized here so it can be deleted once the WebKit fix tracked
/// in `docs/architecture/webkit-webgpu-upload-workaround.md` has shipped across
/// Myth's supported Safari baseline.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum RdgQueueWriteBackend {
    #[default]
    UnifiedStagingBelt,
    DeferredQueueWrites,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum RdgQueueWritePhase {
    #[default]
    Idle,
    Recording,
    Finishing,
    Finished,
    QueueWritesFlushed,
    Submitted,
}

struct RdgStagingAllocation {
    buffer: wgpu::Buffer,
    offset: wgpu::BufferAddress,
    view: wgpu::BufferViewMut,
}

enum PendingQueueWrite {
    Buffer {
        destination: wgpu::Buffer,
        destination_offset: wgpu::BufferAddress,
        data: Box<[u8]>,
    },
    Texture {
        destination: wgpu::Texture,
        mip_level: u32,
        origin: wgpu::Origin3d,
        aspect: wgpu::TextureAspect,
        data: Box<[u8]>,
        source_layout: wgpu::TexelCopyBufferLayout,
        size: wgpu::Extent3d,
    },
}

impl PendingQueueWrite {
    fn flush(self, queue: &wgpu::Queue) {
        match self {
            Self::Buffer {
                destination,
                destination_offset,
                data,
            } => queue.write_buffer(&destination, destination_offset, &data),
            Self::Texture {
                destination,
                mip_level,
                origin,
                aspect,
                data,
                source_layout,
                size,
            } => queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &destination,
                    mip_level,
                    origin,
                    aspect,
                },
                &data,
                source_layout,
                size,
            ),
        }
    }
}

/// Attempt-owned CPU-to-GPU writes recorded during live-pass preparation.
///
/// These writes do not enter the Queue's pending-transfer list while an RDG
/// attempt can still fail. The normal backend copies each payload once into a
/// reusable staging belt and encodes it at the front of the graph's unified
/// command encoder. The temporary WebKit backend instead retains ordered CPU
/// payloads until every submission preflight succeeds, then flushes them with
/// `wgpu::Queue::write_*` immediately before the graph command buffer is
/// submitted. Dropping or aborting the graph discards either representation.
///
/// Persistent-cache writes issued through `BufferUploadContext` intentionally
/// remain Queue-owned and execute before this unified command buffer. A single
/// physical resource must not be written through both capabilities in one
/// attempt; their ownership domains are separate and no cross-capability call
/// order is defined.
pub(crate) struct RdgQueueWriteBatch {
    backend: RdgQueueWriteBackend,
    device: Option<wgpu::Device>,
    state: Mutex<RdgQueueWriteState>,
}

#[derive(Default)]
struct RdgQueueWriteState {
    phase: RdgQueueWritePhase,
    belt: Option<wgpu::util::StagingBelt>,
    encoder: Option<wgpu::CommandEncoder>,
    pending_queue_writes: Vec<PendingQueueWrite>,
    retained_trim_requested: bool,
}

impl Default for RdgQueueWriteBatch {
    fn default() -> Self {
        Self::new()
    }
}

impl RdgQueueWriteBatch {
    #[must_use]
    pub(crate) fn new() -> Self {
        Self::with_backend(select_queue_write_backend())
    }

    #[must_use]
    pub(crate) fn with_backend(backend: RdgQueueWriteBackend) -> Self {
        Self {
            backend,
            device: None,
            state: Mutex::new(RdgQueueWriteState {
                phase: RdgQueueWritePhase::Idle,
                belt: None,
                encoder: None,
                pending_queue_writes: Vec::new(),
                retained_trim_requested: false,
            }),
        }
    }

    pub(crate) fn begin(&mut self, device: &wgpu::Device, encoder: wgpu::CommandEncoder) {
        let state = self.state.get_mut();
        assert_eq!(
            state.phase,
            RdgQueueWritePhase::Idle,
            "RDG queue-write batch began before its previous attempt was released"
        );
        assert!(
            state.encoder.is_none(),
            "idle RDG queue-write batch retained a stale encoder"
        );
        assert!(
            state.pending_queue_writes.is_empty(),
            "idle RDG queue-write batch retained stale deferred Queue writes"
        );
        if self.device.as_ref() != Some(device) {
            // GraphStorage normally stays paired with one Renderer Device, but
            // an idle batch has no attempt-local GPU ownership and can safely
            // follow an explicit Device rebuild instead of pinning the old one.
            self.device = Some(device.clone());
            state.belt = match self.backend {
                RdgQueueWriteBackend::UnifiedStagingBelt => Some(wgpu::util::StagingBelt::new(
                    device.clone(),
                    STAGING_BELT_CHUNK_SIZE,
                )),
                RdgQueueWriteBackend::DeferredQueueWrites => None,
            };
        }
        state.encoder = Some(encoder);
        state.phase = RdgQueueWritePhase::Recording;
    }

    fn allocate(
        &self,
        size: wgpu::BufferSize,
        alignment: wgpu::BufferSize,
    ) -> RdgStagingAllocation {
        assert_eq!(
            self.backend,
            RdgQueueWriteBackend::UnifiedStagingBelt,
            "deferred Queue-write backend cannot allocate staging-belt memory"
        );
        let mut state = self.state.lock();
        assert_eq!(
            state.phase,
            RdgQueueWritePhase::Recording,
            "RDG queue write issued outside live-pass preparation"
        );
        let slice = state
            .belt
            .as_mut()
            .expect("recording RDG queue-write batch lost its staging belt")
            .allocate(size, alignment);
        RdgStagingAllocation {
            buffer: slice.buffer().clone(),
            offset: slice.offset(),
            view: slice.get_mapped_range_mut(),
        }
    }

    fn record_immediate_staging(
        &self,
        size: wgpu::BufferSize,
        alignment: wgpu::BufferSize,
        fill: impl FnOnce(&mut wgpu::BufferViewMut),
        encode: impl FnOnce(&wgpu::Buffer, wgpu::BufferAddress, &mut wgpu::CommandEncoder),
    ) {
        assert_eq!(
            self.backend,
            RdgQueueWriteBackend::UnifiedStagingBelt,
            "deferred Queue-write backend cannot record staging-belt copies"
        );
        let mut state = self.state.lock();
        assert_eq!(
            state.phase,
            RdgQueueWritePhase::Recording,
            "RDG queue write issued outside live-pass preparation"
        );
        let RdgQueueWriteState { belt, encoder, .. } = &mut *state;
        let slice = belt
            .as_mut()
            .expect("recording RDG queue-write batch lost its staging belt")
            .allocate(size, alignment);
        let offset = slice.offset();
        let mut view = slice.get_mapped_range_mut();
        fill(&mut view);
        drop(view);
        encode(
            slice.buffer(),
            offset,
            encoder
                .as_mut()
                .expect("RDG queue-write encoder was not initialized"),
        );
    }

    fn record_command(&self, record: impl FnOnce(&mut wgpu::CommandEncoder)) {
        let mut state = self.state.lock();
        assert_eq!(
            state.phase,
            RdgQueueWritePhase::Recording,
            "RDG queue write completed outside live-pass preparation"
        );
        record(
            state
                .encoder
                .as_mut()
                .expect("RDG queue-write encoder was not initialized"),
        );
    }

    fn record_pending_queue_write(&self, write: PendingQueueWrite) {
        assert_eq!(
            self.backend,
            RdgQueueWriteBackend::DeferredQueueWrites,
            "staging-belt backend cannot retain deferred Queue writes"
        );
        let mut state = self.state.lock();
        assert_eq!(
            state.phase,
            RdgQueueWritePhase::Recording,
            "RDG Queue write issued outside live-pass preparation"
        );
        state.pending_queue_writes.push(write);
    }

    fn record_buffer(
        &self,
        destination: &wgpu::Buffer,
        destination_offset: wgpu::BufferAddress,
        data: &[u8],
    ) {
        if data.is_empty() {
            return;
        }
        let size = wgpu::BufferAddress::try_from(data.len())
            .expect("RDG buffer-write payload exceeds the addressable GPU range");
        validate_buffer_copy(destination, destination_offset, size);

        match self.backend {
            RdgQueueWriteBackend::UnifiedStagingBelt => {
                let size =
                    wgpu::BufferSize::new(size).expect("non-empty RDG buffer write lost its size");
                self.record_immediate_staging(
                    size,
                    wgpu::BufferSize::new(wgpu::COPY_BUFFER_ALIGNMENT)
                        .expect("COPY_BUFFER_ALIGNMENT must be non-zero"),
                    |view| view.copy_from_slice(data),
                    |staging, staging_offset, encoder| {
                        encoder.copy_buffer_to_buffer(
                            staging,
                            staging_offset,
                            destination,
                            destination_offset,
                            size.get(),
                        );
                    },
                );
            }
            RdgQueueWriteBackend::DeferredQueueWrites => {
                self.record_pending_queue_write(PendingQueueWrite::Buffer {
                    destination: destination.clone(),
                    destination_offset,
                    data: data.into(),
                });
            }
        }
    }

    fn record_buffer_with<R, F>(
        &self,
        destination: &wgpu::Buffer,
        destination_offset: wgpu::BufferAddress,
        size: wgpu::BufferSize,
        fill: F,
    ) -> Option<R>
    where
        F: for<'staging> FnOnce(wgpu::WriteOnly<'staging, [u8]>) -> R,
    {
        let size = size.get();
        if !buffer_copy_is_valid(destination, destination_offset, size) {
            return None;
        }

        // Do not hold either backend's lock across caller code. Besides allowing
        // re-entrant writes, recording only after `fill` preserves
        // QueueWriteBufferView Drop ordering: nested writes precede this one.
        match self.backend {
            RdgQueueWriteBackend::UnifiedStagingBelt => {
                let size = wgpu::BufferSize::new(size).expect("BufferSize must be non-zero");
                let mut staging = self.allocate(
                    size,
                    wgpu::BufferSize::new(wgpu::COPY_BUFFER_ALIGNMENT)
                        .expect("COPY_BUFFER_ALIGNMENT must be non-zero"),
                );
                let result = fill(staging.view.slice(..));
                drop(staging.view);
                self.record_command(|encoder| {
                    encoder.copy_buffer_to_buffer(
                        &staging.buffer,
                        staging.offset,
                        destination,
                        destination_offset,
                        size.get(),
                    );
                });
                Some(result)
            }
            RdgQueueWriteBackend::DeferredQueueWrites => {
                let mut data = vec![
                    0_u8;
                    usize::try_from(size)
                        .expect("RDG buffer-write payload exceeds usize")
                ];
                let result = fill(wgpu::WriteOnly::from(data.as_mut_slice()));
                self.record_pending_queue_write(PendingQueueWrite::Buffer {
                    destination: destination.clone(),
                    destination_offset,
                    data: data.into_boxed_slice(),
                });
                Some(result)
            }
        }
    }

    fn record_texture(
        &self,
        destination: wgpu::TexelCopyTextureInfo<'_>,
        data: &[u8],
        source_layout: wgpu::TexelCopyBufferLayout,
        size: wgpu::Extent3d,
    ) {
        if size.width == 0 || size.height == 0 || size.depth_or_array_layers == 0 {
            return;
        }
        assert!(
            destination
                .texture
                .usage()
                .contains(wgpu::TextureUsages::COPY_DST),
            "RDG texture-write destination is missing COPY_DST usage"
        );

        let format = destination.texture.format();
        let copy_info = source_layout
            .get_buffer_texture_copy_info(format, destination.aspect, &size)
            .expect("invalid RDG texture-write source layout");
        let required_source_bytes = copy_info
            .offset
            .checked_add(copy_info.bytes_in_copy)
            .expect("RDG texture-write source size overflowed");
        assert!(
            required_source_bytes
                <= u64::try_from(data.len())
                    .expect("RDG texture-write payload exceeds the addressable GPU range"),
            "RDG texture-write payload is shorter than its declared layout"
        );

        if self.backend == RdgQueueWriteBackend::DeferredQueueWrites {
            self.record_pending_queue_write(PendingQueueWrite::Texture {
                destination: destination.texture.clone(),
                mip_level: destination.mip_level,
                origin: destination.origin,
                aspect: destination.aspect,
                data: data.into(),
                source_layout,
                size,
            });
            return;
        }

        let staging_row_bytes = align_up(
            copy_info.row_bytes_dense,
            u64::from(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT),
        );
        let staging_image_bytes = staging_row_bytes
            .checked_mul(copy_info.image_rows_dense)
            .expect("RDG texture-write staging image size overflowed");
        let staging_size = staging_image_bytes
            .checked_mul(copy_info.depth_or_array_layers)
            .expect("RDG texture-write staging allocation overflowed");
        let staging_size = wgpu::BufferSize::new(staging_size)
            .expect("non-empty RDG texture write lost its staging size");
        let source_offset = usize::try_from(copy_info.offset)
            .expect("RDG texture-write source offset exceeds usize");
        let source_row_bytes = usize::try_from(copy_info.row_stride_bytes)
            .expect("RDG texture-write source row pitch exceeds usize");
        let source_image_bytes = usize::try_from(copy_info.image_stride_bytes)
            .expect("RDG texture-write source image pitch exceeds usize");
        let dense_row_bytes = usize::try_from(copy_info.row_bytes_dense)
            .expect("RDG texture-write dense row size exceeds usize");
        let image_rows = usize::try_from(copy_info.image_rows_dense)
            .expect("RDG texture-write image height exceeds usize");
        let layers = usize::try_from(copy_info.depth_or_array_layers)
            .expect("RDG texture-write layer count exceeds usize");
        let staging_row_bytes_usize = usize::try_from(staging_row_bytes)
            .expect("RDG texture-write staging row pitch exceeds usize");
        let staging_image_bytes_usize = usize::try_from(staging_image_bytes)
            .expect("RDG texture-write staging image size exceeds usize");
        self.record_immediate_staging(
            staging_size,
            wgpu::BufferSize::new(u64::from(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT))
                .expect("COPY_BYTES_PER_ROW_ALIGNMENT must be non-zero"),
            |staging_view| {
                let mut staging_bytes = staging_view.slice(..);
                if source_row_bytes == staging_row_bytes_usize {
                    let copied_image_bytes =
                        (image_rows - 1) * staging_row_bytes_usize + dense_row_bytes;
                    for layer in 0..layers {
                        let source_start = source_offset + layer * source_image_bytes;
                        let destination_start = layer * staging_image_bytes_usize;
                        staging_bytes
                            .slice(destination_start..destination_start + copied_image_bytes)
                            .copy_from_slice(
                                &data[source_start..source_start + copied_image_bytes],
                            );
                    }
                } else {
                    for layer in 0..layers {
                        let source_layer_start = source_offset + layer * source_image_bytes;
                        let destination_layer_start = layer * staging_image_bytes_usize;
                        for row in 0..image_rows {
                            let source_start = source_layer_start + row * source_row_bytes;
                            let destination_start =
                                destination_layer_start + row * staging_row_bytes_usize;
                            staging_bytes
                                .slice(destination_start..destination_start + dense_row_bytes)
                                .copy_from_slice(
                                    &data[source_start..source_start + dense_row_bytes],
                                );
                        }
                    }
                }
            },
            |staging, staging_offset, encoder| {
                let layout = wgpu::TexelCopyBufferLayout {
                    offset: staging_offset,
                    bytes_per_row: Some(
                        u32::try_from(staging_row_bytes)
                            .expect("RDG texture-write staging row pitch exceeds u32"),
                    ),
                    rows_per_image: Some(
                        u32::try_from(copy_info.image_rows_dense)
                            .expect("RDG texture-write staging image height exceeds u32"),
                    ),
                };
                encoder.copy_buffer_to_texture(
                    wgpu::TexelCopyBufferInfo {
                        buffer: staging,
                        layout,
                    },
                    destination,
                    size,
                );
            },
        );
    }

    /// Transfers the unified encoder to graph execution. The staging-belt
    /// backend first unmaps every upload; the deferred Queue backend keeps its
    /// payloads CPU-owned until submission preflight. The caller must append
    /// graph commands, finish the encoder, and pass that command buffer
    /// exclusively to `RenderGraph::submit_command_buffer`; submitting it
    /// through the Queue directly would bypass transaction publication and
    /// upload ownership.
    pub(crate) fn take_unified_encoder(&mut self) -> wgpu::CommandEncoder {
        let state = self.state.get_mut();
        match state.phase {
            RdgQueueWritePhase::Recording => {}
            phase => panic!("cannot take RDG unified encoder in phase {phase:?}"),
        }
        state.phase = RdgQueueWritePhase::Finishing;
        if self.backend == RdgQueueWriteBackend::UnifiedStagingBelt
            && let Some(belt) = state.belt.as_mut()
        {
            belt.finish();
        }
        let encoder = state
            .encoder
            .take()
            .expect("recording RDG queue-write batch lost its unified encoder");
        state.phase = RdgQueueWritePhase::Finished;
        encoder
    }

    pub(crate) fn prepare_submission(&mut self) {
        let state = self.state.get_mut();
        match state.phase {
            RdgQueueWritePhase::Idle => state.phase = RdgQueueWritePhase::Finished,
            RdgQueueWritePhase::Finished => {}
            phase => panic!("cannot submit RDG queue-write batch in phase {phase:?}"),
        }
    }

    /// Crosses the deferred Queue-write boundary after all graph preflight has
    /// succeeded. The caller must invoke `Queue::submit` immediately afterward;
    /// no engine-owned fallible work may be inserted between these operations.
    pub(crate) fn flush_pending_queue_writes(&mut self, queue: &wgpu::Queue) {
        let writes = {
            let state = self.state.get_mut();
            assert_eq!(
                state.phase,
                RdgQueueWritePhase::Finished,
                "cannot flush RDG Queue writes before submission preflight"
            );
            state.phase = RdgQueueWritePhase::QueueWritesFlushed;
            std::mem::take(&mut state.pending_queue_writes)
        };
        debug_assert!(
            self.backend == RdgQueueWriteBackend::DeferredQueueWrites || writes.is_empty(),
            "staging-belt backend retained deferred Queue writes"
        );
        for write in writes {
            write.flush(queue);
        }
    }

    pub(crate) fn mark_submitted(&mut self) {
        let state = self.state.get_mut();
        // `prepare_submission` and `flush_pending_queue_writes` established the
        // pre-submit state while the graph was held exclusively. Do not repeat
        // assertions here: after Queue acceptance this transition must be
        // infallible so the exact submission receipt cannot be stranded by an
        // engine-owned post-submit check.
        state.phase = RdgQueueWritePhase::Submitted;
        if let Some(belt) = state.belt.as_mut() {
            belt.recall();
        }
    }

    /// Releases the terminal attempt, retaining only successfully submitted
    /// belt chunks. All pre-submit phases are discarded as an abort.
    pub(crate) fn release_attempt(&mut self) {
        let state = self.state.get_mut();
        state.encoder = None;
        state.pending_queue_writes.clear();
        if state.retained_trim_requested
            || matches!(
                state.phase,
                RdgQueueWritePhase::Recording
                    | RdgQueueWritePhase::Finishing
                    | RdgQueueWritePhase::Finished
                    | RdgQueueWritePhase::QueueWritesFlushed
            )
        {
            // StagingBelt has no cancel or selective-trim operation. Replacing
            // it discards unsubmitted chunks on abort and releases the pooled
            // high-water mark after an explicit memory-pressure request.
            state.belt = match (self.backend, self.device.as_ref()) {
                (RdgQueueWriteBackend::UnifiedStagingBelt, Some(device)) => Some(
                    wgpu::util::StagingBelt::new(device.clone(), STAGING_BELT_CHUNK_SIZE),
                ),
                _ => None,
            };
        }
        state.retained_trim_requested = false;
        state.phase = RdgQueueWritePhase::Idle;
    }

    /// Drops pooled staging chunks at the next safe terminal boundary. An
    /// already-idle batch can release them immediately.
    pub(crate) fn request_retained_trim(&mut self) {
        let state = self.state.get_mut();
        state.retained_trim_requested = true;
        if state.phase == RdgQueueWritePhase::Idle {
            state.belt = match (self.backend, self.device.as_ref()) {
                (RdgQueueWriteBackend::UnifiedStagingBelt, Some(device)) => Some(
                    wgpu::util::StagingBelt::new(device.clone(), STAGING_BELT_CHUNK_SIZE),
                ),
                _ => None,
            };
            state.retained_trim_requested = false;
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
const fn select_queue_write_backend() -> RdgQueueWriteBackend {
    RdgQueueWriteBackend::UnifiedStagingBelt
}

#[cfg(target_arch = "wasm32")]
fn select_queue_write_backend() -> RdgQueueWriteBackend {
    const PARAMETER: &str = "myth_upload_backend";

    let window = web_sys::window();
    let override_value = window
        .as_ref()
        .and_then(|window| window.location().search().ok())
        .and_then(|search| web_sys::UrlSearchParams::new_with_str(&search).ok())
        .and_then(|parameters| parameters.get(PARAMETER));
    if let Some(value) = override_value.as_deref() {
        match value.to_ascii_lowercase().as_str() {
            "queue" => {
                log::info!("RDG web upload backend: deferred Queue writes (forced by {PARAMETER})");
                return RdgQueueWriteBackend::DeferredQueueWrites;
            }
            "staging" => {
                log::info!("RDG web upload backend: unified staging belt (forced by {PARAMETER})");
                return RdgQueueWriteBackend::UnifiedStagingBelt;
            }
            "auto" => {}
            _ => log::warn!(
                "ignoring unsupported {PARAMETER} value '{value}'; expected auto, queue, or staging"
            ),
        }
    }

    let navigator = window.as_ref().map(web_sys::Window::navigator);
    let user_agent = navigator
        .as_ref()
        .and_then(|navigator| navigator.user_agent().ok())
        .unwrap_or_default();
    let platform = navigator
        .as_ref()
        .and_then(|navigator| navigator.platform().ok())
        .unwrap_or_default();
    let max_touch_points = navigator
        .as_ref()
        .map_or(0, web_sys::Navigator::max_touch_points);
    let backend = if is_webkit_runtime(&user_agent, &platform, max_touch_points) {
        RdgQueueWriteBackend::DeferredQueueWrites
    } else {
        RdgQueueWriteBackend::UnifiedStagingBelt
    };
    log::info!(
        "RDG web upload backend: {} (automatic browser compatibility selection)",
        match backend {
            RdgQueueWriteBackend::UnifiedStagingBelt => "unified staging belt",
            RdgQueueWriteBackend::DeferredQueueWrites => "deferred Queue writes",
        }
    );
    backend
}

/// Detects WebKit rather than the Safari product name. Desktop Chromium UAs
/// also contain `AppleWebKit`, while iOS Chromium-branded browsers commonly use
/// the system WebKit engine; those cases intentionally take different branches.
#[cfg(any(test, target_arch = "wasm32"))]
fn is_webkit_runtime(user_agent: &str, platform: &str, max_touch_points: i32) -> bool {
    let user_agent = user_agent.to_ascii_lowercase();
    if !user_agent.contains("applewebkit/") {
        return false;
    }

    let apple_mobile = user_agent.contains("iphone")
        || user_agent.contains("ipad")
        || user_agent.contains("ipod")
        || (user_agent.contains("macintosh")
            && platform.eq_ignore_ascii_case("MacIntel")
            && max_touch_points > 1);
    if apple_mobile {
        return true;
    }

    !["chrome/", "chromium/", "headlesschrome/", "edg/", "opr/"]
        .iter()
        .any(|token| user_agent.contains(token))
}

fn validate_buffer_copy(
    destination: &wgpu::Buffer,
    destination_offset: wgpu::BufferAddress,
    size: wgpu::BufferAddress,
) {
    assert!(
        destination.usage().contains(wgpu::BufferUsages::COPY_DST),
        "RDG buffer-write destination is missing COPY_DST usage"
    );
    assert_eq!(
        destination_offset % wgpu::COPY_BUFFER_ALIGNMENT,
        0,
        "RDG buffer-write destination offset is not COPY_BUFFER_ALIGNMENT aligned"
    );
    assert_eq!(
        size % wgpu::COPY_BUFFER_ALIGNMENT,
        0,
        "RDG buffer-write size is not COPY_BUFFER_ALIGNMENT aligned"
    );
    assert!(
        destination_offset
            .checked_add(size)
            .is_some_and(|end| end <= destination.size()),
        "RDG buffer write exceeds its destination"
    );
}

fn buffer_copy_is_valid(
    destination: &wgpu::Buffer,
    destination_offset: wgpu::BufferAddress,
    size: wgpu::BufferAddress,
) -> bool {
    destination.usage().contains(wgpu::BufferUsages::COPY_DST)
        && destination_offset.is_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT)
        && size.is_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT)
        && destination_offset
            .checked_add(size)
            .is_some_and(|end| end <= destination.size())
}

fn align_up(value: u64, alignment: u64) -> u64 {
    debug_assert!(alignment.is_power_of_two());
    value
        .checked_add(alignment - 1)
        .map(|rounded| rounded & !(alignment - 1))
        .expect("RDG staging alignment overflowed")
}

/// Owner-thread capability for CPU-to-GPU writes during deferred preparation.
///
/// The facade intentionally exposes only writes that become part of the
/// Composer-owned frame submission. It cannot submit or present work, inspect
/// the queue timeline, or reveal the underlying [`wgpu::Queue`]. The
/// zero-sized [`Rc`] marker keeps the capability `!Send + !Sync` on every
/// target, including WASM builds that enable wgpu's fragile Send/Sync shim.
///
/// The write-only slice used by [`Self::with_unmanaged_buffer_write`] cannot
/// outlive the callback. A caller may fill that slice with scoped parallel work
/// when the backend permits it; normal callback return records the staging
/// owner in the current graph attempt, while unwinding drops it without
/// scheduling a write.
///
/// Every buffer and texture copy recorded here is encoded before the graph's
/// pass-execution timeline. RDG-managed buffers must be uploaded through
/// [`super::context::PrepareContext::write_buffer`] or
/// [`super::context::PrepareContext::with_buffer_write`], which validate the
/// logical descriptor before resolving pooled physical memory. The raw buffer
/// methods on this facade are reserved for feature-owned buffers that were not
/// registered in the graph.
///
/// [`crate::core::gpu::BufferUploadContext`] is a separate persistent-cache
/// warming channel whose Queue writes intentionally survive an aborted graph.
/// Do not target the same physical resource through both capabilities in one
/// attempt: cache-warming writes execute before this transaction's upload
/// commands, and no interleaved ordering is defined between them.
///
/// ```compile_fail
/// use myth_render::graph::core::{BufferNodeId, PrepareContext};
///
/// fn bypass_logical_buffer_contract(ctx: &PrepareContext<'_>, id: BufferNodeId) {
///     ctx.queue_writes
///         .write_unmanaged_buffer(ctx.views.get_buffer(id), 0, &[0; 4]);
/// }
/// ```
///
/// ```compile_fail
/// use myth_render::graph::core::RdgQueueWrites;
///
/// fn submit_is_not_a_pass_capability(
///     writes: &RdgQueueWrites<'_>,
///     command_buffer: wgpu::CommandBuffer,
/// ) {
///     writes.submit([command_buffer]);
/// }
/// ```
///
/// ```compile_fail
/// use myth_render::graph::core::RdgQueueWrites;
///
/// fn assert_send<T: Send>() {}
/// assert_send::<RdgQueueWrites<'static>>();
/// ```
///
/// ```compile_fail
/// use myth_render::graph::core::RdgQueueWrites;
///
/// fn assert_sync<T: Sync>() {}
/// assert_sync::<RdgQueueWrites<'static>>();
/// ```
#[repr(transparent)]
pub struct RdgQueueWrites<'a> {
    batch: &'a RdgQueueWriteBatch,
    _owner_thread: PhantomData<Rc<()>>,
}

impl<'a> RdgQueueWrites<'a> {
    #[inline]
    #[must_use]
    pub(crate) const fn new(batch: &'a RdgQueueWriteBatch) -> Self {
        Self {
            batch,
            _owner_thread: PhantomData,
        }
    }

    /// Stages `data` into a feature-owned buffer that is not RDG-managed.
    ///
    /// RDG buffers must use [`super::context::PrepareContext::write_buffer`]
    /// so a pooled backing's usage or padded size cannot extend the logical
    /// resource contract.
    ///
    /// Empty `data` is a no-op.
    ///
    /// # Panics
    ///
    /// For a non-empty write, panics if the destination lacks `COPY_DST`, the
    /// offset or payload size is not `COPY_BUFFER_ALIGNMENT` aligned, or the
    /// destination range is out of bounds (including address overflow).
    #[inline]
    pub fn write_unmanaged_buffer(
        &self,
        buffer: &wgpu::Buffer,
        offset: wgpu::BufferAddress,
        data: &[u8],
    ) {
        self.batch.record_buffer(buffer, offset, data);
    }

    /// Compatibility alias for [`Self::write_unmanaged_buffer`].
    ///
    /// New code should use `PrepareContext::write_buffer` for RDG-managed
    /// resources, or name the unmanaged destination explicitly through
    /// [`Self::write_unmanaged_buffer`].
    #[deprecated(
        note = "use PrepareContext::write_buffer for RDG buffers or write_unmanaged_buffer for raw buffers"
    )]
    #[inline]
    pub fn write_buffer(&self, buffer: &wgpu::Buffer, offset: wgpu::BufferAddress, data: &[u8]) {
        self.write_unmanaged_buffer(buffer, offset, data);
    }

    /// Stages CPU texels for the current graph attempt.
    ///
    /// A transient destination may initialize one independent logical texture.
    /// Because this raw physical API cannot observe graph IDs or SSA versions,
    /// the caller must not use it to encode differently ordered writes to
    /// multiple versions that share one backing.
    /// A zero width, height, or depth/layer count is a no-op.
    ///
    /// # Panics
    ///
    /// For a non-empty write, panics if the destination lacks `COPY_DST`, the
    /// source layout is invalid for its format/aspect/extent, the payload is
    /// shorter than that layout requires, or size/address arithmetic overflows.
    #[inline]
    pub fn write_texture(
        &self,
        texture: wgpu::TexelCopyTextureInfo<'_>,
        data: &[u8],
        data_layout: wgpu::TexelCopyBufferLayout,
        size: wgpu::Extent3d,
    ) {
        self.batch.record_texture(texture, data, data_layout, size);
    }

    /// Fills attempt-owned staging memory for a feature-owned buffer that is
    /// not RDG-managed, without allowing the view to escape the owner thread.
    /// Invalid destination usage, alignment, or range returns `None`, matching
    /// [`wgpu::Queue::write_buffer_with`]. RDG buffers must use
    /// [`super::context::PrepareContext::with_buffer_write`].
    /// Device allocation failures continue to use wgpu's configured
    /// device-error handling.
    #[inline]
    #[must_use]
    pub fn with_unmanaged_buffer_write<R, F>(
        &self,
        buffer: &wgpu::Buffer,
        offset: wgpu::BufferAddress,
        size: wgpu::BufferSize,
        fill: F,
    ) -> Option<R>
    where
        F: for<'staging> FnOnce(wgpu::WriteOnly<'staging, [u8]>) -> R,
    {
        self.batch.record_buffer_with(buffer, offset, size, fill)
    }

    /// Compatibility alias for [`Self::with_unmanaged_buffer_write`].
    #[deprecated(
        note = "use PrepareContext::with_buffer_write for RDG buffers or with_unmanaged_buffer_write for raw buffers"
    )]
    #[inline]
    #[must_use]
    pub fn with_buffer_write<R, F>(
        &self,
        buffer: &wgpu::Buffer,
        offset: wgpu::BufferAddress,
        size: wgpu::BufferSize,
        fill: F,
    ) -> Option<R>
    where
        F: for<'staging> FnOnce(wgpu::WriteOnly<'staging, [u8]>) -> R,
    {
        self.with_unmanaged_buffer_write(buffer, offset, size, fill)
    }
}

#[cfg(test)]
mod tests {
    use super::is_webkit_runtime;

    #[test]
    fn webkit_detection_distinguishes_desktop_and_mobile_engine_families() {
        for (user_agent, platform, max_touch_points, expected) in [
            (
                "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) \
             AppleWebKit/605.1.15 (KHTML, like Gecko) Version/26.5.2 Safari/605.1.15",
                "MacIntel",
                0,
                true,
            ),
            (
                "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) \
             AppleWebKit/605.1.15 (KHTML, like Gecko)",
                "MacIntel",
                0,
                true,
            ),
            (
                "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) \
             AppleWebKit/537.36 (KHTML, like Gecko) Chrome/140.0.0.0 Safari/537.36",
                "MacIntel",
                0,
                false,
            ),
            (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 \
             (KHTML, like Gecko) Chrome/140.0.0.0 Safari/537.36 Edg/140.0.0.0",
                "Win32",
                0,
                false,
            ),
            (
                "Mozilla/5.0 (iPhone; CPU iPhone OS 26_5 like Mac OS X) \
             AppleWebKit/605.1.15 (KHTML, like Gecko) Version/26.5 Mobile/15E148 Safari/604.1",
                "iPhone",
                5,
                true,
            ),
            (
                "Mozilla/5.0 (iPhone; CPU iPhone OS 26_5 like Mac OS X) \
             AppleWebKit/605.1.15 (KHTML, like Gecko) CriOS/140.0 Mobile/15E148 Safari/604.1",
                "iPhone",
                5,
                true,
            ),
            (
                "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15) \
             AppleWebKit/605.1.15 (KHTML, like Gecko) Version/26.5 Mobile/15E148 Safari/604.1",
                "MacIntel",
                5,
                true,
            ),
            (
                "Mozilla/5.0 (Macintosh; Intel Mac OS X 10.15; rv:142.0) \
             Gecko/20100101 Firefox/142.0",
                "MacIntel",
                0,
                false,
            ),
            (
                "Mozilla/5.0 (Linux; Android 16) AppleWebKit/537.36 \
             (KHTML, like Gecko) Chrome/140.0 Mobile Safari/537.36",
                "Linux armv8l",
                5,
                false,
            ),
        ] {
            assert_eq!(
                is_webkit_runtime(user_agent, platform, max_touch_points),
                expected,
                "{user_agent}"
            );
        }
    }
}
