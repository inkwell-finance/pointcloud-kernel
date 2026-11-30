//! Raster targets: visibility, accumulation, energy buffers and the resolved colour and
//! depth textures (ARCHITECTURE sections 7.4 and 7.6).

use crate::context::{GpuContext, TrackedBuffer, TrackedTexture};
use crate::error::GpuError;
use crate::kernel::cost::Cost;
use crate::shader::ShaderComposer;

const TARGETS_WGSL: &str = include_str!("shaders/targets.wgsl");
const STORAGE_COPY: wgpu::BufferUsages = wgpu::BufferUsages::STORAGE
    .union(wgpu::BufferUsages::COPY_DST)
    .union(wgpu::BufferUsages::COPY_SRC);
const TEX_USAGE: wgpu::TextureUsages = wgpu::TextureUsages::STORAGE_BINDING
    .union(wgpu::TextureUsages::TEXTURE_BINDING)
    .union(wgpu::TextureUsages::COPY_SRC)
    .union(wgpu::TextureUsages::COPY_DST);

/// Converts IEEE half-float bits to `f32` (subnormals, infinities and NaN included).
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exp = u32::from((bits >> 10) & 0x1F);
    let man = u32::from(bits & 0x3FF);
    let out = match (exp, man) {
        (0, 0) => sign,
        (0, m) => {
            // Subnormal: normalise the mantissa.
            let shift = m.leading_zeros() - 21;
            let m = (m << shift) & 0x3FF;
            let e = 127 - 15 + 1 - shift;
            sign | (e << 23) | (m << 13)
        }
        (0x1F, 0) => sign | 0x7F80_0000,
        (0x1F, m) => sign | 0x7F80_0000 | (m << 13),
        (e, m) => sign | ((e + 127 - 15) << 23) | (m << 13),
    };
    f32::from_bits(out)
}

fn word(bytes: &[u8], index: usize) -> u32 {
    let o = index * 4;
    u32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]])
}

const DUMMY_BYTES: u64 = 20;

/// Flags reporting which lazy target buffers were newly allocated by [`Targets::ensure_for`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TargetsEnsure {
    /// True if `acc` was allocated during this call.
    pub acc_allocated: bool,
    /// True if `energy` was allocated during this call.
    pub energy_allocated: bool,
    /// True if `ref_depth` was allocated during this call.
    pub ref_depth_allocated: bool,
}

/// Per-pixel raster targets and resolve outputs.
pub struct Targets {
    width: u32,
    height: u32,
    int64: bool,
    vis: TrackedBuffer,
    acc: Option<TrackedBuffer>,
    energy: Option<TrackedBuffer>,
    ref_depth: Option<TrackedBuffer>,
    dummy: TrackedBuffer,
    color: TrackedTexture,
    depth: TrackedTexture,
    color_view: wgpu::TextureView,
    depth_view: wgpu::TextureView,
    layout: wgpu::BindGroupLayout,
    bind_group: wgpu::BindGroup,
    generation: u64,
}

struct Resources {
    vis: TrackedBuffer,
    color: TrackedTexture,
    depth: TrackedTexture,
    color_view: wgpu::TextureView,
    depth_view: wgpu::TextureView,
    bind_group: wgpu::BindGroup,
}

fn texture(
    ctx: &GpuContext,
    label: &str,
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
) -> Result<TrackedTexture, GpuError> {
    ctx.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: TEX_USAGE,
        view_formats: &[],
    })
}

fn make_bind_group(
    ctx: &GpuContext,
    layout: &wgpu::BindGroupLayout,
    vis: &TrackedBuffer,
    acc: Option<&TrackedBuffer>,
    energy: Option<&TrackedBuffer>,
    dummy: &TrackedBuffer,
) -> wgpu::BindGroup {
    ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("targets raster"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: vis.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: acc.unwrap_or(dummy).as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: energy.unwrap_or(dummy).as_entire_binding(),
            },
        ],
    })
}

fn build(
    ctx: &GpuContext,
    layout: &wgpu::BindGroupLayout,
    dummy: &TrackedBuffer,
    width: u32,
    height: u32,
    int64: bool,
) -> Result<Resources, GpuError> {
    if width == 0 || height == 0 {
        return Err(GpuError::InvalidInput(
            "target size must be non-zero".to_string(),
        ));
    }
    let pixels = u64::from(width) * u64::from(height);
    let vis_bytes = if int64 { 8 } else { 4 };
    let vis = ctx.create_buffer("targets vis", pixels * vis_bytes, STORAGE_COPY)?;
    let color = texture(
        ctx,
        "targets color",
        width,
        height,
        wgpu::TextureFormat::Rgba16Float,
    )?;
    let depth = texture(
        ctx,
        "targets depth",
        width,
        height,
        wgpu::TextureFormat::R32Float,
    )?;
    let color_view = color.create_view(&wgpu::TextureViewDescriptor::default());
    let depth_view = depth.create_view(&wgpu::TextureViewDescriptor::default());
    let bind_group = make_bind_group(ctx, layout, &vis, None, None, dummy);
    Ok(Resources {
        vis,
        color,
        depth,
        color_view,
        depth_view,
        bind_group,
    })
}

fn layout_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: false },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

impl Targets {
    /// Allocates targets of `width` x `height` pixels; `acc`, `energy` and `ref_depth` are
    /// deferred until [`Targets::ensure_for`] or [`Targets::ensure_all`].
    pub fn new(ctx: &GpuContext, width: u32, height: u32) -> Result<Self, GpuError> {
        let int64 = ctx.caps.int64_atomics;
        let layout = ctx
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("targets raster layout"),
                entries: &[layout_entry(0), layout_entry(1), layout_entry(2)],
            });
        let dummy = ctx.create_buffer("targets dummy", DUMMY_BYTES, STORAGE_COPY)?;
        let r = build(ctx, &layout, &dummy, width, height, int64)?;
        Ok(Self {
            width,
            height,
            int64,
            vis: r.vis,
            acc: None,
            energy: None,
            ref_depth: None,
            dummy,
            color: r.color,
            depth: r.depth,
            color_view: r.color_view,
            depth_view: r.depth_view,
            layout,
            bind_group: r.bind_group,
            generation: 1,
        })
    }

    /// Reallocates eager targets at the new size and drops lazy buffers (`None` until ensured).
    pub fn resize(&mut self, ctx: &GpuContext, width: u32, height: u32) -> Result<(), GpuError> {
        let r = build(ctx, &self.layout, &self.dummy, width, height, self.int64)?;
        self.width = width;
        self.height = height;
        self.vis = r.vis;
        self.acc = None;
        self.energy = None;
        self.ref_depth = None;
        self.color = r.color;
        self.depth = r.depth;
        self.color_view = r.color_view;
        self.depth_view = r.depth_view;
        self.bind_group = r.bind_group;
        self.generation = self.generation.wrapping_add(1);
        Ok(())
    }

    /// Monotonic generation counter, incremented on [`Targets::resize`] and lazy allocations.
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// Whether the accumulation buffer (`acc`) is currently allocated.
    pub fn has_acc(&self) -> bool {
        self.acc.is_some()
    }

    /// Whether the additive energy buffer (`energy`) is currently allocated.
    pub fn has_energy(&self) -> bool {
        self.energy.is_some()
    }

    /// Whether the progressive HQ reference depth buffer (`ref_depth`) is currently allocated.
    pub fn has_ref_depth(&self) -> bool {
        self.ref_depth.is_some()
    }

    /// Ensures the requested lazy buffers exist; returns which ones were newly allocated.
    pub fn ensure_for(
        &mut self,
        ctx: &GpuContext,
        need_acc: bool,
        need_energy: bool,
        need_ref_depth: bool,
    ) -> Result<TargetsEnsure, GpuError> {
        let pixels = u64::from(self.width) * u64::from(self.height);
        let new_acc = if need_acc && self.acc.is_none() {
            Some(ctx.create_buffer("targets acc", pixels * 20, STORAGE_COPY)?)
        } else {
            None
        };
        let new_energy = if need_energy && self.energy.is_none() {
            Some(ctx.create_buffer("targets energy", pixels * 16, STORAGE_COPY)?)
        } else {
            None
        };
        let new_ref_depth = if need_ref_depth && self.ref_depth.is_none() {
            Some(ctx.create_buffer("targets ref_depth", pixels * 4, STORAGE_COPY)?)
        } else {
            None
        };
        let out = TargetsEnsure {
            acc_allocated: new_acc.is_some(),
            energy_allocated: new_energy.is_some(),
            ref_depth_allocated: new_ref_depth.is_some(),
        };
        let new_bind_group = if out.acc_allocated || out.energy_allocated {
            Some(make_bind_group(
                ctx,
                &self.layout,
                &self.vis,
                new_acc.as_ref().or(self.acc.as_ref()),
                new_energy.as_ref().or(self.energy.as_ref()),
                &self.dummy,
            ))
        } else {
            None
        };
        if let Some(acc) = new_acc {
            self.acc = Some(acc);
        }
        if let Some(energy) = new_energy {
            self.energy = Some(energy);
        }
        if let Some(ref_depth) = new_ref_depth {
            self.ref_depth = Some(ref_depth);
        }
        if let Some(bind_group) = new_bind_group {
            self.bind_group = bind_group;
        }
        if out.acc_allocated || out.energy_allocated || out.ref_depth_allocated {
            self.generation = self.generation.wrapping_add(1);
        }
        Ok(out)
    }

    /// Ensures the accumulation buffer (`acc`) is allocated.
    pub fn ensure_acc(&mut self, ctx: &GpuContext) -> Result<(), GpuError> {
        self.ensure_for(ctx, true, false, false)?;
        Ok(())
    }

    /// Ensures the additive energy buffer (`energy`) is allocated.
    pub fn ensure_energy(&mut self, ctx: &GpuContext) -> Result<(), GpuError> {
        self.ensure_for(ctx, false, true, false)?;
        Ok(())
    }

    /// Ensures the progressive HQ reference depth buffer (`ref_depth`) is allocated.
    pub fn ensure_ref_depth(&mut self, ctx: &GpuContext) -> Result<(), GpuError> {
        self.ensure_for(ctx, false, false, true)?;
        Ok(())
    }

    /// Ensures all lazy target buffers (`acc`, `energy`, `ref_depth`) are allocated.
    pub fn ensure_all(&mut self, ctx: &GpuContext) -> Result<(), GpuError> {
        self.ensure_for(ctx, true, true, true)?;
        Ok(())
    }

    /// Width in pixels.
    pub fn width(&self) -> u32 {
        self.width
    }

    /// Height in pixels.
    pub fn height(&self) -> u32 {
        self.height
    }

    /// Whether `vis` holds 64-bit entries.
    pub fn int64(&self) -> bool {
        self.int64
    }

    /// Adds the `targets` module and the `INT64` define when 64-bit atomics are used.
    pub fn register_modules(&self, composer: &mut ShaderComposer) {
        composer.add_module("targets", TARGETS_WGSL);
        if self.int64 {
            composer.define("INT64");
        } else {
            composer.undefine("INT64");
        }
    }

    /// Group 2 layout of the raster passes.
    pub fn raster_layout(&self) -> &wgpu::BindGroupLayout {
        &self.layout
    }

    /// Group 2 bind group of the raster passes.
    pub fn raster_bind_group(&self) -> &wgpu::BindGroup {
        &self.bind_group
    }

    /// Zeroes `vis` and any allocated `acc`, `energy` and `ref_depth`, or only `energy` when
    /// `keep_accumulation` is set.
    pub fn clear(&self, encoder: &mut wgpu::CommandEncoder, keep_accumulation: bool) {
        self.clear_counted(encoder, keep_accumulation, &Cost::new());
    }

    /// Like [`Targets::clear`], tallying the commands in `cost`.
    pub fn clear_counted(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        keep_accumulation: bool,
        cost: &Cost,
    ) {
        self.clear_active_counted(encoder, keep_accumulation, true, true, true, cost);
    }

    /// Clears only the target buffers needed for the current frame.
    pub fn clear_active_counted(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        keep_accumulation: bool,
        need_acc: bool,
        need_energy: bool,
        need_ref_depth: bool,
        cost: &Cost,
    ) {
        if need_energy {
            if let Some(energy) = &self.energy {
                cost.clear_buffer(encoder, energy);
            }
        }
        if !keep_accumulation {
            cost.clear_buffer(encoder, &self.vis);
            if need_acc {
                if let Some(acc) = &self.acc {
                    cost.clear_buffer(encoder, acc);
                }
            }
            if need_ref_depth {
                if let Some(ref_depth) = &self.ref_depth {
                    cost.clear_buffer(encoder, ref_depth);
                }
            }
        }
    }

    /// The visibility buffer.
    pub fn vis_buffer(&self) -> &wgpu::Buffer {
        &self.vis
    }

    /// The accumulation buffer (5 words per pixel), or the shared dummy buffer when unallocated.
    pub fn acc_buffer(&self) -> &wgpu::Buffer {
        self.acc.as_deref().unwrap_or(&self.dummy)
    }

    /// The additive energy buffer (4 words per pixel), or the shared dummy buffer when unallocated.
    pub fn energy_buffer(&self) -> &wgpu::Buffer {
        self.energy.as_deref().unwrap_or(&self.dummy)
    }

    /// The reference depth key buffer used by progressive HQ, or the shared dummy buffer when
    /// unallocated.
    pub fn ref_depth_buffer(&self) -> &wgpu::Buffer {
        self.ref_depth.as_deref().unwrap_or(&self.dummy)
    }

    /// The shared 20-byte placeholder storage buffer bound when lazy buffers are unallocated.
    pub fn dummy_buffer(&self) -> &wgpu::Buffer {
        &self.dummy
    }

    /// Resolved colour view (`rgba16float`, linear).
    pub fn color_view(&self) -> &wgpu::TextureView {
        &self.color_view
    }

    /// Resolved depth view (`r32float`, view depth, 0 = empty).
    pub fn depth_view(&self) -> &wgpu::TextureView {
        &self.depth_view
    }

    /// Resolved colour texture.
    pub fn color_texture(&self) -> &wgpu::Texture {
        &self.color
    }

    /// Resolved depth texture.
    pub fn depth_texture(&self) -> &wgpu::Texture {
        &self.depth
    }

    fn pixels(&self) -> usize {
        self.width as usize * self.height as usize
    }

    /// Per-pixel depth key (`~bitcast<u32>(depth)`, 0 = empty).
    pub fn read_inv(&self, ctx: &GpuContext) -> Result<Vec<u32>, GpuError> {
        let n = self.pixels();
        let bytes = ctx.read_buffer(&self.vis, 0, self.vis.size())?;
        let stride = if self.int64 { 2 } else { 1 };
        let off = stride - 1;
        Ok((0..n).map(|i| word(&bytes, i * stride + off)).collect())
    }

    /// Per-pixel depth key of a high-quality frame with the facing bit (least significant bit)
    /// cleared, so the key decodes as `bitcast<f32>(!key)` without a one-ulp flicker between
    /// front- and back-facing nearest samples. `read_inv` returns the raw keys (FAST keys have
    /// no facing bit).
    pub fn read_inv_hq(&self, ctx: &GpuContext) -> Result<Vec<u32>, GpuError> {
        Ok(self
            .read_inv(ctx)?
            .into_iter()
            .map(|k| k & 0xFFFF_FFFE)
            .collect())
    }

    /// Per-pixel FAST payload (packed linear RGB9E5).
    pub fn read_payload(&self, ctx: &GpuContext) -> Result<Vec<u32>, GpuError> {
        let n = self.pixels();
        if self.int64 {
            let bytes = ctx.read_buffer(&self.vis, 0, n as u64 * 8)?;
            Ok((0..n).map(|i| word(&bytes, 2 * i)).collect())
        } else {
            let Some(acc) = &self.acc else {
                return Ok(vec![0; n]);
            };
            let bytes = ctx.read_buffer(acc, 0, n as u64 * 20)?;
            Ok((0..n).map(|i| word(&bytes, 5 * i)).collect())
        }
    }

    /// Resolved linear colour, row-major, decoded from `rgba16float`.
    pub fn read_color(&self, ctx: &GpuContext) -> Result<Vec<[f32; 4]>, GpuError> {
        let bytes = ctx.read_texture(&self.color, 8, self.width, self.height)?;
        Ok(bytes
            .chunks_exact(8)
            .map(|t| {
                let h = |i: usize| f16_to_f32(u16::from_le_bytes([t[2 * i], t[2 * i + 1]]));
                [h(0), h(1), h(2), h(3)]
            })
            .collect())
    }

    /// Resolved view depth, row-major (0 = empty).
    pub fn read_depth(&self, ctx: &GpuContext) -> Result<Vec<f32>, GpuError> {
        let bytes = ctx.read_texture(&self.depth, 4, self.width, self.height)?;
        Ok(bytes
            .chunks_exact(4)
            .map(|t| f32::from_bits(u32::from_le_bytes([t[0], t[1], t[2], t[3]])))
            .collect())
    }
}
