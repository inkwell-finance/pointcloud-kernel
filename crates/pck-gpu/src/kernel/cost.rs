//! Per-frame command tally: a [`Cost`] value owned by one `render` call and passed by reference
//! to the encoding functions, which record through its thin wrappers over the wgpu calls.
//! Passes that are encoded through their plain public entry points use a scratch `Cost`
//! whose tally is discarded.

use std::cell::Cell;

use super::FrameCommandCounts;

/// Counters of the commands recorded through its methods.
#[derive(Debug, Default)]
pub struct Cost {
    passes: Cell<u32>,
    dispatches: Cell<u32>,
    bind_group_sets: Cell<u32>,
    pipeline_sets: Cell<u32>,
    buffer_writes: Cell<u32>,
    clears_and_copies: Cell<u32>,
    bind_groups_created: Cell<u32>,
}

fn bump(cell: &Cell<u32>) {
    cell.set(cell.get().saturating_add(1));
}

impl Cost {
    /// A zeroed tally.
    pub fn new() -> Self {
        Self::default()
    }

    /// The counts so far.
    pub fn snapshot(&self) -> FrameCommandCounts {
        FrameCommandCounts {
            passes: self.passes.get(),
            dispatches: self.dispatches.get(),
            bind_group_sets: self.bind_group_sets.get(),
            pipeline_sets: self.pipeline_sets.get(),
            buffer_writes: self.buffer_writes.get(),
            clears_and_copies: self.clears_and_copies.get(),
            bind_groups_created: self.bind_groups_created.get(),
        }
    }

    /// Begins a labelled compute pass.
    pub fn begin_pass<'e>(
        &self,
        encoder: &'e mut wgpu::CommandEncoder,
        label: &str,
    ) -> wgpu::ComputePass<'e> {
        bump(&self.passes);
        encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some(label),
            timestamp_writes: None,
        })
    }

    /// `set_pipeline`.
    pub fn set_pipeline(&self, pass: &mut wgpu::ComputePass<'_>, pipeline: &wgpu::ComputePipeline) {
        bump(&self.pipeline_sets);
        pass.set_pipeline(pipeline);
    }

    /// `set_bind_group`.
    pub fn set_bind_group(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        index: u32,
        group: &wgpu::BindGroup,
        offsets: &[u32],
    ) {
        bump(&self.bind_group_sets);
        pass.set_bind_group(index, group, offsets);
    }

    /// `dispatch_workgroups`.
    pub fn dispatch(&self, pass: &mut wgpu::ComputePass<'_>, x: u32, y: u32, z: u32) {
        bump(&self.dispatches);
        pass.dispatch_workgroups(x, y, z);
    }

    /// `dispatch_workgroups_indirect`.
    pub fn dispatch_indirect(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        buffer: &wgpu::Buffer,
        offset: u64,
    ) {
        bump(&self.dispatches);
        pass.dispatch_workgroups_indirect(buffer, offset);
    }

    /// Dispatches one 8x8 thread per pixel of a `width x height` image.
    pub fn dispatch_pixels(&self, pass: &mut wgpu::ComputePass<'_>, width: u32, height: u32) {
        self.dispatch(pass, width.div_ceil(8), height.div_ceil(8), 1);
    }

    /// `queue.write_buffer`.
    pub fn write_buffer(
        &self,
        queue: &wgpu::Queue,
        buffer: &wgpu::Buffer,
        offset: u64,
        data: &[u8],
    ) {
        bump(&self.buffer_writes);
        queue.write_buffer(buffer, offset, data);
    }

    /// `encoder.clear_buffer` over the whole buffer.
    pub fn clear_buffer(&self, encoder: &mut wgpu::CommandEncoder, buffer: &wgpu::Buffer) {
        bump(&self.clears_and_copies);
        encoder.clear_buffer(buffer, 0, None);
    }

    /// Tallies one copy or query resolve recorded directly on the encoder.
    pub fn note_copy(&self) {
        bump(&self.clears_and_copies);
    }

    /// Tallies one `queue.write_buffer` issued elsewhere (the scene's globals upload).
    pub fn note_write(&self) {
        bump(&self.buffer_writes);
    }

    /// Tallies one bind group created on the frame path (a cache miss).
    pub fn note_bind_group(&self) {
        bump(&self.bind_groups_created);
    }
}
