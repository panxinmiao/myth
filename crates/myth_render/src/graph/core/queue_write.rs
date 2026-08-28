use std::marker::PhantomData;
use std::rc::Rc;

use parking_lot::Mutex;

const STAGING_BELT_CHUNK_SIZE: wgpu::BufferAddress = 1024 * 1024;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum RdgQueueWritePhase {
    #[default]
    Idle,
    Recording,
    Finishing,
    Finished,
    Submitted,
}

struct RdgStagingAllocation {
    buffer: wgpu::Buffer,
    offset: wgpu::BufferAddress,
    view: wgpu::BufferViewMut,
}

/// Attempt-owned CPU-to-GPU writes recorded during live-pass preparation.
///
/// Unlike `wgpu::Queue::write_*`, these writes do not enter the Queue's
/// pending-transfer list while an RDG attempt can still fail. Each payload is
/// copied once into a reusable staging belt and encoded at the front of the
/// graph's unified command encoder. The encoder is handed back to execute only
/// after preparation succeeds, and its command buffer reaches the Queue only
/// after every submission preflight succeeds. Dropping or aborting the graph
/// discards the encoder and replaces the belt before unsubmitted chunks can
/// escape into a later attempt; successful submissions recall chunks for reuse.
///
/// Persistent-cache writes issued through `BufferUploadContext` intentionally
/// remain Queue-owned and execute before this unified command buffer. A single
/// physical resource must not be written through both capabilities in one
/// attempt; their ownership domains are separate and no cross-capability call
/// order is defined.
pub(crate) struct RdgQueueWriteBatch {
    device: Option<wgpu::Device>,
    state: Mutex<RdgQueueWriteState>,
}

#[derive(Default)]
struct RdgQueueWriteState {
    phase: RdgQueueWritePhase,
    belt: Option<wgpu::util::StagingBelt>,
    encoder: Option<wgpu::CommandEncoder>,
    retained_trim_requested: bool,
}

impl Default for RdgQueueWriteBatch {
    fn default() -> Self {
        Self::new()
    }
}

impl RdgQueueWriteBatch {
    #[must_use]
    pub(crate) const fn new() -> Self {
        Self {
            device: None,
            state: Mutex::new(RdgQueueWriteState {
                phase: RdgQueueWritePhase::Idle,
                belt: None,
                encoder: None,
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
        if self.device.as_ref() != Some(device) {
            // GraphStorage normally stays paired with one Renderer Device, but
            // an idle batch has no attempt-local GPU ownership and can safely
            // follow an explicit Device rebuild instead of pinning the old one.
            self.device = Some(device.clone());
            state.belt = Some(wgpu::util::StagingBelt::new(
                device.clone(),
                STAGING_BELT_CHUNK_SIZE,
            ));
        }
        state.encoder = Some(encoder);
        state.phase = RdgQueueWritePhase::Recording;
    }

    fn allocate(
        &self,
        size: wgpu::BufferSize,
        alignment: wgpu::BufferSize,
    ) -> RdgStagingAllocation {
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

        let size = wgpu::BufferSize::new(size).expect("non-empty RDG buffer write lost its size");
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

        // Do not hold the belt lock across caller code. Besides allowing
        // re-entrant writes, recording the copy only after `fill` preserves
        // QueueWriteBufferView Drop ordering: nested writes precede this one.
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

    /// Transfers the unified encoder to graph execution after unmapping every
    /// staged upload. The caller must append graph commands, finish it, and
    /// pass that command buffer exclusively to `RenderGraph::submit_command_buffer`;
    /// submitting it through the Queue directly would bypass transaction
    /// publication and staging-belt ownership.
    pub(crate) fn take_unified_encoder(&mut self) -> wgpu::CommandEncoder {
        let state = self.state.get_mut();
        match state.phase {
            RdgQueueWritePhase::Recording => {}
            phase => panic!("cannot take RDG unified encoder in phase {phase:?}"),
        }
        state.phase = RdgQueueWritePhase::Finishing;
        if let Some(belt) = state.belt.as_mut() {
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

    pub(crate) fn mark_submitted(&mut self) {
        let state = self.state.get_mut();
        // `prepare_submission` established `Finished` before the irreversible
        // Queue boundary while the graph was held exclusively. Do not repeat
        // that assertion here: after Queue acceptance this transition must be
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
        if state.retained_trim_requested
            || matches!(
                state.phase,
                RdgQueueWritePhase::Recording
                    | RdgQueueWritePhase::Finishing
                    | RdgQueueWritePhase::Finished
            )
        {
            // StagingBelt has no cancel or selective-trim operation. Replacing
            // it discards unsubmitted chunks on abort and releases the pooled
            // high-water mark after an explicit memory-pressure request.
            state.belt = self.device.as_ref().map(|device| {
                wgpu::util::StagingBelt::new(device.clone(), STAGING_BELT_CHUNK_SIZE)
            });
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
            state.belt = self.device.as_ref().map(|device| {
                wgpu::util::StagingBelt::new(device.clone(), STAGING_BELT_CHUNK_SIZE)
            });
            state.retained_trim_requested = false;
        }
    }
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
