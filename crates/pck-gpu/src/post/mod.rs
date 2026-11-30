//! Post-processing chain (ARCHITECTURE section 7.7): ordered compute passes over the resolved
//! colour and depth, then the built-in sRGB output encode.

pub mod accumulate;
pub mod bloom;
pub mod coverage;
pub mod edl;
pub mod energy;
pub mod hole_fill;
pub mod tonemap;
pub mod wgsl_pass;

mod io;
mod pass;
mod surfaces;
mod util;
use surfaces::Surfaces;
pub(crate) use util::{
    build_pipeline, storage_entry, storage_texture_entry, texture_entry, uniform_entry,
};
use util::{f16_to_f32, read_texture};

use crate::context::{GpuContext, TrackedBuffer};
use crate::error::GpuError;
use crate::kernel::cost::Cost;
use crate::shader::ShaderComposer;

const COLOR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R32Float;
const OUTPUT_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

pub use io::PostIo;
pub use pass::{PostFrame, PostPass, PostTargets};

/// An ordered list of post passes followed by the output encode.
pub struct PostChain {
    passes: Vec<Box<dyn PostPass>>,
    surfaces: Surfaces,
    out_layout: wgpu::BindGroupLayout,
    out_pipeline: wgpu::ComputePipeline,
    out_cache: Vec<([wgpu::TextureView; 4], wgpu::BindGroup)>,
    background_buf: TrackedBuffer,
    background: [f32; 3],
    background_written: Option<([f32; 3], u32)>,
    last_color: Option<usize>,
    last_depth: Option<usize>,
    last_wrote_linear: bool,
    last_wrote_depth: bool,
    width: u32,
    height: u32,
}

impl PostChain {
    /// An empty chain (only the output encode).
    pub fn new(
        ctx: &GpuContext,
        composer: &ShaderComposer,
        width: u32,
        height: u32,
    ) -> Result<Self, GpuError> {
        let surfaces = Surfaces::new(ctx, width, height)?;
        let out_layout = ctx
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("post output"),
                entries: &[
                    texture_entry(0),
                    texture_entry(1),
                    uniform_entry(2),
                    storage_texture_entry(3, OUTPUT_FORMAT),
                    storage_texture_entry(4, COLOR_FORMAT),
                    storage_texture_entry(5, DEPTH_FORMAT),
                ],
            });
        let out_pipeline = build_pipeline(
            ctx,
            composer,
            "post_output",
            "post_output",
            include_str!("../shaders/post_output.wgsl"),
            &[&out_layout],
        )?;
        let background_buf = ctx.create_buffer(
            "post background",
            16,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        )?;
        Ok(Self {
            passes: Vec::new(),
            surfaces,
            out_layout,
            out_pipeline,
            out_cache: Vec::new(),
            background_buf,
            background: [0.0; 3],
            background_written: None,
            last_color: None,
            last_depth: None,
            last_wrote_linear: false,
            last_wrote_depth: false,
            width,
            height,
        })
    }

    /// The standard chain: hole_fill, coverage, edl, accumulate (disabled), energy, bloom
    /// (disabled), tonemap.
    pub fn standard(
        ctx: &GpuContext,
        composer: &ShaderComposer,
        width: u32,
        height: u32,
    ) -> Result<Self, GpuError> {
        let mut registered = composer.clone();
        PostIo::register_modules(&mut registered);
        let composer = &registered;
        let mut chain = Self::new(ctx, composer, width, height)?;
        chain.push(Box::new(hole_fill::HoleFillPass::new(
            ctx, composer, width, height,
        )?));
        chain.push(Box::new(coverage::CoveragePass::new(
            ctx, composer, width, height,
        )?));
        chain.push(Box::new(edl::EdlPass::new(ctx, composer, width, height)?));
        let mut accumulate = accumulate::AccumulatePass::new(ctx, composer, width, height)?;
        accumulate.set_enabled(false);
        chain.push(Box::new(accumulate));
        chain.push(Box::new(energy::EnergyPass::new(
            ctx, composer, width, height,
        )?));
        let mut bloom = bloom::BloomPass::new(ctx, composer, width, height)?;
        bloom.set_enabled(false);
        chain.push(Box::new(bloom));
        chain.push(Box::new(tonemap::TonemapPass::new(
            ctx, composer, width, height,
        )?));
        Ok(chain)
    }

    /// Appends a pass.
    pub fn push(&mut self, pass: Box<dyn PostPass>) {
        self.passes.push(pass);
    }

    fn position(&self, name: &str) -> Option<usize> {
        self.passes.iter().position(|p| p.name() == name)
    }

    fn insert_at(
        &mut self,
        name: &str,
        pass: Box<dyn PostPass>,
        offset: usize,
    ) -> Result<(), GpuError> {
        let at = self
            .position(name)
            .ok_or_else(|| GpuError::InvalidInput(format!("no post pass named `{name}`")))?;
        if self.position(pass.name()).is_some() {
            return Err(GpuError::InvalidInput(format!(
                "a post pass named `{}` already exists",
                pass.name()
            )));
        }
        self.passes.insert(at + offset, pass);
        Ok(())
    }

    /// Inserts `pass` before the pass called `name`.
    pub fn insert_before(&mut self, name: &str, pass: Box<dyn PostPass>) -> Result<(), GpuError> {
        self.insert_at(name, pass, 0)
    }

    /// Inserts `pass` after the pass called `name`.
    pub fn insert_after(&mut self, name: &str, pass: Box<dyn PostPass>) -> Result<(), GpuError> {
        self.insert_at(name, pass, 1)
    }

    /// Removes and returns the pass called `name`.
    pub fn remove(&mut self, name: &str) -> Option<Box<dyn PostPass>> {
        let at = self.position(name)?;
        Some(self.passes.remove(at))
    }

    /// Pass names in execution order.
    pub fn names(&self) -> Vec<String> {
        self.passes.iter().map(|p| p.name().to_string()).collect()
    }

    /// The pass called `name`.
    pub fn pass_mut(&mut self, name: &str) -> Option<&mut dyn PostPass> {
        let at = self.position(name)?;
        Some(self.passes[at].as_mut())
    }

    /// The pass called `name` downcast to `T`.
    pub fn typed_mut<T: PostPass + 'static>(&mut self, name: &str) -> Option<&mut T> {
        self.pass_mut(name)?.as_any_mut().downcast_mut::<T>()
    }

    /// Enables or disables a pass; false when it is absent.
    pub fn set_enabled(&mut self, name: &str, on: bool) -> bool {
        match self.pass_mut(name) {
            Some(pass) => {
                pass.set_enabled(on);
                true
            }
            None => false,
        }
    }

    /// Background colour (linear) shown where there is no geometry.
    pub fn set_background(&mut self, linear_rgb: [f32; 3]) {
        self.background = linear_rgb;
        if let Some(coverage) = self.typed_mut::<coverage::CoveragePass>("coverage") {
            coverage.set_background(linear_rgb);
        }
    }

    /// Recreates the eager output texture, drops lazy intermediates, and resizes every pass.
    pub fn resize(&mut self, ctx: &GpuContext, width: u32, height: u32) -> Result<(), GpuError> {
        self.surfaces.resize(ctx, width, height)?;
        self.out_cache.clear();
        self.last_color = None;
        self.last_depth = None;
        self.last_wrote_linear = false;
        self.last_wrote_depth = false;
        self.width = width;
        self.height = height;
        for pass in &mut self.passes {
            pass.resize(ctx, width, height)?;
        }
        Ok(())
    }

    /// The output-encode bind group for the given source views, created on first use.
    fn output_group(
        cache: &mut Vec<([wgpu::TextureView; 4], wgpu::BindGroup)>,
        layout: &wgpu::BindGroupLayout,
        background: &wgpu::Buffer,
        ctx: &GpuContext,
        s: &Surfaces,
        src: [&wgpu::TextureView; 2],
        cost: &Cost,
    ) -> wgpu::BindGroup {
        let out_linear = s.linear_view();
        let out_depth = s.depth_out_view();
        if let Some((_, group)) = cache.iter().find(|(k, _)| {
            k[0] == *src[0] && k[1] == *src[1] && k[2] == *out_linear && k[3] == *out_depth
        }) {
            return group.clone();
        }
        cost.note_bind_group();
        let group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("post output"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(src[0]),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(src[1]),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: background.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&s.output.view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(out_linear),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(out_depth),
                },
            ],
        });
        if cache.len() >= 8 {
            cache.clear();
        }
        cache.push((
            [
                src[0].clone(),
                src[1].clone(),
                out_linear.clone(),
                out_depth.clone(),
            ],
            group.clone(),
        ));
        group
    }

    /// Runs the enabled passes over the resolved targets, then the output encode. Consecutive
    /// passes that support it share one compute pass; the output encode joins the last one.
    pub fn encode(
        &mut self,
        frame: &PostFrame<'_>,
        resolved_color: &wgpu::TextureView,
        resolved_depth: &wgpu::TextureView,
        encoder: &mut wgpu::CommandEncoder,
    ) -> Result<(), GpuError> {
        self.encode_counted(frame, resolved_color, resolved_depth, encoder, &Cost::new())
    }

    /// Like [`PostChain::encode`], tallying the recorded commands in `cost`.
    pub fn encode_counted(
        &mut self,
        frame: &PostFrame<'_>,
        resolved_color: &wgpu::TextureView,
        resolved_depth: &wgpu::TextureView,
        encoder: &mut wgpu::CommandEncoder,
        cost: &Cost,
    ) -> Result<(), GpuError> {
        self.encode_kernel_counted(
            frame,
            resolved_color,
            resolved_depth,
            encoder,
            cost,
            false,
            false,
            true,
        )
    }

    /// Kernel-internal encode allowing no-op `coverage`/`energy` passes to be skipped without
    /// altering user-configured pass flags, and skipping passthrough `linear`/`depth_out` stores
    /// when `Kernel` can read directly from `Targets`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_kernel_counted(
        &mut self,
        frame: &PostFrame<'_>,
        resolved_color: &wgpu::TextureView,
        resolved_depth: &wgpu::TextureView,
        encoder: &mut wgpu::CommandEncoder,
        cost: &Cost,
        skip_coverage: bool,
        skip_energy: bool,
        store_passthrough: bool,
    ) -> Result<(), GpuError> {
        let should_run = |p: &dyn PostPass| -> bool {
            p.enabled()
                && !(skip_coverage && p.name() == "coverage")
                && !(skip_energy && p.name() == "energy")
        };
        let any_color = self.passes.iter().any(|p| should_run(p.as_ref()));
        let any_depth = self
            .passes
            .iter()
            .any(|p| should_run(p.as_ref()) && p.writes_depth());
        let write_linear = store_passthrough && !any_color;
        let write_depth = store_passthrough && !any_depth;
        if write_linear {
            self.surfaces.ensure_linear(frame.ctx)?;
        }
        if write_depth {
            self.surfaces.ensure_depth_out(frame.ctx)?;
        }
        let flags = u32::from(write_linear) | (u32::from(write_depth) << 1);
        if self.background_written != Some((self.background, flags)) {
            let [r, g, b] = self.background;
            cost.write_buffer(
                &frame.ctx.queue,
                &self.background_buf,
                0,
                bytemuck::cast_slice(&[r, g, b, flags as f32]),
            );
            self.background_written = Some((self.background, flags));
        }
        let s = &mut self.surfaces;
        let passes = &mut self.passes;
        let n = passes.len();
        let mut i = 0;
        let mut cur_c: Option<usize> = None;
        let mut cur_d: Option<usize> = None;
        loop {
            let mut finished = false;
            {
                let mut pass = cost.begin_pass(encoder, "post");
                while i < n {
                    let p = &mut passes[i];
                    if !should_run(p.as_ref()) {
                        i += 1;
                        continue;
                    }
                    if !p.supports_in_pass() {
                        break;
                    }
                    let dst_c = cur_c.map_or(0, |k| 1 - k);
                    let dst_d = cur_d.map_or(0, |k| 1 - k);
                    let writes_depth = p.writes_depth();
                    s.ensure_color(frame.ctx, dst_c)?;
                    if writes_depth {
                        s.ensure_depth(frame.ctx, dst_d)?;
                    }
                    let io = PostTargets {
                        src_color: cur_c.map_or(resolved_color, |k| s.color_view(k)),
                        src_depth: cur_d.map_or(resolved_depth, |k| s.depth_view(k)),
                        dst_color: s.color_view(dst_c),
                        dst_depth: if writes_depth {
                            s.depth_view(dst_d)
                        } else {
                            &s.dummy_depth.view
                        },
                    };
                    p.encode_in_pass(frame, &io, &mut pass, cost)?;
                    cur_c = Some(dst_c);
                    if writes_depth {
                        cur_d = Some(dst_d);
                    }
                    i += 1;
                }
                if i == n {
                    let group = Self::output_group(
                        &mut self.out_cache,
                        &self.out_layout,
                        &self.background_buf,
                        frame.ctx,
                        s,
                        [
                            cur_c.map_or(resolved_color, |k| s.color_view(k)),
                            cur_d.map_or(resolved_depth, |k| s.depth_view(k)),
                        ],
                        cost,
                    );
                    cost.set_pipeline(&mut pass, &self.out_pipeline);
                    cost.set_bind_group(&mut pass, 0, &group, &[]);
                    cost.dispatch_pixels(&mut pass, self.width, self.height);
                    finished = true;
                }
            }
            if finished {
                self.last_color = cur_c;
                self.last_depth = cur_d;
                self.last_wrote_linear = write_linear;
                self.last_wrote_depth = write_depth;
                return Ok(());
            }
            let p = &mut passes[i];
            let dst_c = cur_c.map_or(0, |k| 1 - k);
            let dst_d = cur_d.map_or(0, |k| 1 - k);
            let writes_depth = p.writes_depth();
            s.ensure_color(frame.ctx, dst_c)?;
            if writes_depth {
                s.ensure_depth(frame.ctx, dst_d)?;
            }
            let io = PostTargets {
                src_color: cur_c.map_or(resolved_color, |k| s.color_view(k)),
                src_depth: cur_d.map_or(resolved_depth, |k| s.depth_view(k)),
                dst_color: s.color_view(dst_c),
                dst_depth: if writes_depth {
                    s.depth_view(dst_d)
                } else {
                    &s.dummy_depth.view
                },
            };
            p.encode(frame, &io, encoder)?;
            cur_c = Some(dst_c);
            if writes_depth {
                cur_d = Some(dst_d);
            }
            i += 1;
        }
    }

    fn last_color_texture(&self) -> Option<&wgpu::Texture> {
        self.last_color
            .and_then(|k| self.surfaces.color_texture(k))
            .or_else(|| {
                self.last_wrote_linear
                    .then(|| self.surfaces.linear_texture())
                    .flatten()
            })
    }

    fn last_depth_texture(&self) -> Option<&wgpu::Texture> {
        self.last_depth
            .and_then(|k| self.surfaces.depth_texture(k))
            .or_else(|| {
                self.last_wrote_depth
                    .then(|| self.surfaces.depth_out_texture())
                    .flatten()
            })
    }

    pub(crate) fn has_last_color(&self) -> bool {
        self.last_color_texture().is_some()
    }

    pub(crate) fn has_last_depth(&self) -> bool {
        self.last_depth_texture().is_some()
    }

    /// The `rgba8unorm` output texture.
    pub fn output_texture(&self) -> &wgpu::Texture {
        &self.surfaces.output.texture
    }

    /// View of the output texture.
    pub fn output_view(&self) -> &wgpu::TextureView {
        &self.surfaces.output.view
    }

    /// Tight RGBA8 rows of the output.
    pub fn read_output(&self, ctx: &GpuContext) -> Result<Vec<u8>, GpuError> {
        read_texture(
            ctx,
            &self.surfaces.output.texture,
            4,
            self.width,
            self.height,
        )
    }

    /// The linear colour that entered the output encode in the last `encode`.
    pub fn read_linear(&self, ctx: &GpuContext) -> Result<Vec<[f32; 4]>, GpuError> {
        let texture = self.last_color_texture().ok_or_else(|| {
            GpuError::InvalidInput(
                "no linear colour available (post chain has not produced linear output)"
                    .to_string(),
            )
        })?;
        let bytes = read_texture(ctx, texture, 8, self.width, self.height)?;
        Ok(bytes
            .chunks_exact(8)
            .map(|texel| {
                let mut px = [0.0f32; 4];
                for (v, half) in px.iter_mut().zip(texel.chunks_exact(2)) {
                    *v = f16_to_f32(u16::from_le_bytes([half[0], half[1]]));
                }
                px
            })
            .collect())
    }

    /// Depth after the last depth-writing pass of the last `encode`.
    pub fn read_depth(&self, ctx: &GpuContext) -> Result<Vec<f32>, GpuError> {
        let texture = self.last_depth_texture().ok_or_else(|| {
            GpuError::InvalidInput(
                "no post depth available (post chain has not produced depth output)".to_string(),
            )
        })?;
        let bytes = read_texture(ctx, texture, 4, self.width, self.height)?;
        Ok(bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect())
    }
}
