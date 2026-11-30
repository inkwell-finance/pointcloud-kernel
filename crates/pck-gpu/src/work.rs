//! Work buffers: the sample-budget scratch, work items, counters and indirect arguments that
//! connect the budget passes to the raster passes (ARCHITECTURE sections 7.4 and 7.5).
//!
//! The budget shaders read the capacities from the globals uniform: the caller keeps
//! `globals.budget.x = instance_capacity()`, `globals.budget.y = block_capacity()` and
//! `globals.caps.x = item_capacity()` (or a smaller usable item count) in sync with this struct.

use pck_core::abi::{
    GpuGroupParams, BUDGET_BLOCK, COUNTER_GROUP_COUNT, COUNTER_WORDS, MAX_GROUPS, STAT_ISSUED,
    STAT_ITEMS, STAT_OVERFLOW, STAT_PROXY, STAT_REQUESTED, STAT_SCALE_BITS, STAT_VALID,
    STAT_VISIBLE,
};

use crate::context::{GpuContext, TrackedBuffer};
use crate::error::GpuError;
use crate::kernel::cost::Cost;
use crate::shader::ShaderComposer;

/// Bytes of one work item.
const ITEM_BYTES: u64 = 16;
/// Bytes of one group's indirect dispatch arguments.
const INDIRECT_STRIDE: u64 = 12;
/// Dynamic-offset stride of the group parameters (the portable uniform offset alignment).
const GROUP_STRIDE: u64 = 256;
/// Bytes of one `GroupParams` binding.
const GROUP_BINDING: u64 = 16;
/// Guard words placed directly after the item array of the items buffer.
pub const WORK_GUARD_WORDS: usize = 64;
/// Value every guard word holds until something writes past the item capacity.
pub const GUARD_WORD: u32 = 0xC0DE_FACE;

/// Counters read back from the GPU after the budget and raster passes.
#[derive(Clone, Debug, PartialEq)]
pub struct WorkStats {
    /// Total samples wanted before scaling (sum of all requests).
    pub requested: f32,
    /// Samples issued: `floor` of the scaled, error-diffused total.
    pub issued: u32,
    /// Work items written (after clamping to the item capacity).
    pub items: u32,
    /// Work items dropped because the item capacity was exhausted.
    pub overflow: u32,
    /// Samples that produced a valid point (raster capture pass only).
    pub valid: u32,
    /// Issued samples that sample the node proxy.
    pub proxy: u32,
    /// The scale applied to every request: `min(1, budget * (1 - 2^-12) / requested)`.
    pub scale: f32,
    /// Visible pixels counted by the resolve pass.
    pub visible: u32,
    /// Work items per group (clamped), `MAX_GROUPS` entries.
    pub group_counts: Vec<u32>,
    /// First work-item index of every group, `MAX_GROUPS` entries.
    pub group_bases: Vec<u32>,
}

/// Work items, counters, the budget scratch, indirect arguments and per-group parameters.
pub struct WorkBuffers {
    items: TrackedBuffer,
    counters: TrackedBuffer,
    budget: TrackedBuffer,
    indirect: TrackedBuffer,
    group_params: TrackedBuffer,
    item_capacity: u32,
    instance_capacity: u32,
    budget_layout: wgpu::BindGroupLayout,
    raster_layout: wgpu::BindGroupLayout,
    group_layout: wgpu::BindGroupLayout,
    budget_group: wgpu::BindGroup,
    raster_group: wgpu::BindGroup,
    group_group: wgpu::BindGroup,
}

fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn entry(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}

fn block_count(instances: u32) -> u32 {
    instances.div_ceil(BUDGET_BLOCK)
}

fn budget_bytes(instances: u32) -> u64 {
    (2 * u64::from(instances) + 3 * u64::from(block_count(instances))) * 4
}

fn storage_usage() -> wgpu::BufferUsages {
    wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC
}

impl WorkBuffers {
    /// Allocates buffers for `item_capacity` work items and `instance_capacity` node instances.
    pub fn new(
        ctx: &GpuContext,
        item_capacity: u32,
        instance_capacity: u32,
    ) -> Result<Self, GpuError> {
        let items = ctx.create_buffer(
            "work items",
            u64::from(item_capacity) * ITEM_BYTES + (WORK_GUARD_WORDS * 4) as u64,
            storage_usage(),
        )?;
        ctx.queue.write_buffer(
            &items,
            u64::from(item_capacity) * ITEM_BYTES,
            bytemuck::cast_slice(&[GUARD_WORD; WORK_GUARD_WORDS]),
        );
        let counters = ctx.create_buffer(
            "work counters",
            u64::from(COUNTER_WORDS) * 4,
            storage_usage(),
        )?;
        let budget = ctx.create_buffer(
            "work budget",
            budget_bytes(instance_capacity),
            storage_usage(),
        )?;
        let indirect = ctx.create_buffer(
            "work indirect",
            u64::from(MAX_GROUPS) * INDIRECT_STRIDE,
            storage_usage() | wgpu::BufferUsages::INDIRECT,
        )?;
        let group_params = ctx.create_buffer(
            "work group params",
            u64::from(MAX_GROUPS) * GROUP_STRIDE,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        )?;
        let mut bytes = vec![0u8; (u64::from(MAX_GROUPS) * GROUP_STRIDE) as usize];
        for (g, chunk) in (0..MAX_GROUPS).zip(bytes.chunks_exact_mut(GROUP_STRIDE as usize)) {
            let params = GpuGroupParams {
                group: g,
                ..bytemuck::Zeroable::zeroed()
            };
            chunk[..GROUP_BINDING as usize].copy_from_slice(bytemuck::bytes_of(&params));
        }
        ctx.queue.write_buffer(&group_params, 0, &bytes);

        let budget_layout = ctx
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("work budget layout"),
                entries: &[
                    storage_entry(0, false),
                    storage_entry(1, false),
                    storage_entry(2, false),
                    storage_entry(3, false),
                ],
            });
        let raster_layout = ctx
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("work raster layout"),
                entries: &[storage_entry(0, true), storage_entry(1, false)],
            });
        let group_layout = ctx
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("work group layout"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: wgpu::BufferSize::new(GROUP_BINDING),
                    },
                    count: None,
                }],
            });
        let raster_group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("work raster"),
            layout: &raster_layout,
            entries: &[entry(0, &items), entry(1, &counters)],
        });
        let group_group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("work group"),
            layout: &group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &group_params,
                    offset: 0,
                    size: wgpu::BufferSize::new(GROUP_BINDING),
                }),
            }],
        });
        let budget_group =
            Self::make_budget_group(ctx, &budget_layout, &items, &counters, &budget, &indirect);
        Ok(Self {
            items,
            counters,
            budget,
            indirect,
            group_params,
            item_capacity,
            instance_capacity,
            budget_layout,
            raster_layout,
            group_layout,
            budget_group,
            raster_group,
            group_group,
        })
    }

    fn make_budget_group(
        ctx: &GpuContext,
        layout: &wgpu::BindGroupLayout,
        items: &wgpu::Buffer,
        counters: &wgpu::Buffer,
        budget: &wgpu::Buffer,
        indirect: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("work budget"),
            layout,
            entries: &[
                entry(0, items),
                entry(1, counters),
                entry(2, budget),
                entry(3, indirect),
            ],
        })
    }

    /// Registers the WGSL modules `work_budget`, `work_raster` and `group`.
    pub fn register_modules(composer: &mut ShaderComposer) {
        composer.add_module("work_budget", include_str!("shaders/work_budget.wgsl"));
        composer.add_module("work_raster", include_str!("shaders/work_raster.wgsl"));
        composer.add_module("group", include_str!("shaders/group.wgsl"));
    }

    /// Work items the items buffer holds; keep `globals.caps.x` at most this.
    pub fn item_capacity(&self) -> u32 {
        self.item_capacity
    }

    /// Node instances the budget scratch holds; keep `globals.budget.x` equal to this.
    pub fn instance_capacity(&self) -> u32 {
        self.instance_capacity
    }

    /// Blocks of `BUDGET_BLOCK` instances; keep `globals.budget.y` equal to this.
    pub fn block_capacity(&self) -> u32 {
        block_count(self.instance_capacity)
    }

    /// Grows the budget scratch to hold `instances` node instances (rounded up to a multiple
    /// of `BUDGET_BLOCK`). Contents are not preserved. Returns true when the buffer was
    /// reallocated; the caller must then update `globals.budget.x/.y` to the new capacities
    /// (the budget bind group is already rebuilt).
    pub fn ensure_instances(&mut self, ctx: &GpuContext, instances: u32) -> Result<bool, GpuError> {
        if instances <= self.instance_capacity {
            return Ok(false);
        }
        let rounded = instances
            .checked_next_multiple_of(BUDGET_BLOCK)
            .ok_or_else(|| GpuError::InvalidInput("instance count too large".to_string()))?;
        let budget = ctx.create_buffer("work budget", budget_bytes(rounded), storage_usage())?;
        self.budget_group = Self::make_budget_group(
            ctx,
            &self.budget_layout,
            &self.items,
            &self.counters,
            &budget,
            &self.indirect,
        );
        self.budget = budget;
        self.instance_capacity = rounded;
        Ok(true)
    }

    /// Group 1 layout of the budget passes (items, counters, budget, indirect; all read-write).
    pub fn budget_layout(&self) -> &wgpu::BindGroupLayout {
        &self.budget_layout
    }

    /// Group 1 bind group of the budget passes.
    pub fn budget_bind_group(&self) -> &wgpu::BindGroup {
        &self.budget_group
    }

    /// Group 1 layout of the raster passes (items read-only, counters read-write).
    pub fn raster_layout(&self) -> &wgpu::BindGroupLayout {
        &self.raster_layout
    }

    /// Group 1 bind group of the raster passes.
    pub fn raster_bind_group(&self) -> &wgpu::BindGroup {
        &self.raster_group
    }

    /// Group 3 layout: one `GroupParams` with a dynamic offset.
    pub fn group_layout(&self) -> &wgpu::BindGroupLayout {
        &self.group_layout
    }

    /// Group 3 bind group; bind it with `[WorkBuffers::group_offset(g)]`.
    pub fn group_bind_group(&self) -> &wgpu::BindGroup {
        &self.group_group
    }

    /// Dynamic offset in bytes of group `group`'s parameters.
    pub fn group_offset(group: u32) -> u32 {
        group * GROUP_STRIDE as u32
    }

    /// The indirect dispatch arguments, `MAX_GROUPS` triples of `u32`.
    pub fn indirect_buffer(&self) -> &wgpu::Buffer {
        &self.indirect
    }

    /// Byte offset of group `group`'s dispatch arguments in the indirect buffer.
    pub fn indirect_offset(group: u32) -> u64 {
        u64::from(group) * INDIRECT_STRIDE
    }

    /// The work items buffer.
    pub fn items_buffer(&self) -> &wgpu::Buffer {
        &self.items
    }

    /// The counters buffer (`STAT_*`, `COUNTER_*` words).
    pub fn counters_buffer(&self) -> &wgpu::Buffer {
        &self.counters
    }

    /// The per-group uniform buffer (`MAX_GROUPS` entries of `GroupParams`, 256 bytes apart).
    pub fn group_params_buffer(&self) -> &wgpu::Buffer {
        &self.group_params
    }

    /// The budget scratch buffer.
    pub fn budget_buffer(&self) -> &wgpu::Buffer {
        &self.budget
    }

    /// Zeroes the counters; encode at the start of every frame.
    pub fn clear(&self, encoder: &mut wgpu::CommandEncoder) {
        self.clear_counted(encoder, &Cost::new());
    }

    /// Like [`WorkBuffers::clear`], tallying the command in `cost`.
    pub fn clear_counted(&self, encoder: &mut wgpu::CommandEncoder, cost: &Cost) {
        cost.clear_buffer(encoder, &self.counters);
    }

    /// Blocking readback of the guard words that follow the item array; every word equals
    /// [`GUARD_WORD`] unless a shader wrote past the item capacity.
    pub fn read_guard(&self, ctx: &GpuContext) -> Result<Vec<u32>, GpuError> {
        let offset = u64::from(self.item_capacity) * ITEM_BYTES;
        let bytes = ctx.read_buffer(&self.items, offset, (WORK_GUARD_WORDS * 4) as u64)?;
        Ok(bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }

    /// Blocking readback of the counters.
    pub fn read_stats(&self, ctx: &GpuContext) -> Result<WorkStats, GpuError> {
        let bytes = ctx.read_buffer(&self.counters, 0, u64::from(COUNTER_WORDS) * 4)?;
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let word = |i: u32| words.get(i as usize).copied().unwrap_or(0);
        let range = |first: u32| -> Vec<u32> { (0..MAX_GROUPS).map(|g| word(first + g)).collect() };
        Ok(WorkStats {
            requested: f32::from_bits(word(STAT_REQUESTED)),
            issued: word(STAT_ISSUED),
            items: word(STAT_ITEMS),
            overflow: word(STAT_OVERFLOW),
            valid: word(STAT_VALID),
            proxy: word(STAT_PROXY),
            scale: f32::from_bits(word(STAT_SCALE_BITS)),
            visible: word(STAT_VISIBLE),
            group_counts: range(COUNTER_GROUP_COUNT),
            group_bases: range(pck_core::abi::COUNTER_GROUP_BASE),
        })
    }
}
