//! Texture surfaces owned by [`super::PostChain`].

use wgpu::TextureUsages as U;

use super::{COLOR_FORMAT, DEPTH_FORMAT, OUTPUT_FORMAT};
use crate::context::{GpuContext, TrackedTexture};
use crate::error::GpuError;

/// A texture together with its default view.
pub(super) struct Surface {
    pub(super) texture: TrackedTexture,
    pub(super) view: wgpu::TextureView,
}

pub(super) fn surface(
    ctx: &GpuContext,
    label: &str,
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
    usage: wgpu::TextureUsages,
) -> Result<Surface, GpuError> {
    if width == 0 || height == 0 {
        return Err(GpuError::InvalidInput(format!(
            "post target size {width}x{height} must be non-zero"
        )));
    }
    let texture = ctx.create_texture(&wgpu::TextureDescriptor {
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
        usage,
        view_formats: &[],
    })?;
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    Ok(Surface { texture, view })
}

const PING_USAGE: U = U::STORAGE_BINDING
    .union(U::TEXTURE_BINDING)
    .union(U::COPY_SRC);
const SINK_USAGE: U = U::STORAGE_BINDING
    .union(U::TEXTURE_BINDING)
    .union(U::COPY_SRC);
const DUMMY_USAGE: U = U::STORAGE_BINDING.union(U::TEXTURE_BINDING);

/// All textures owned by a chain; intermediate ping-pong and readback surfaces are allocated
/// lazily on first use.
pub(super) struct Surfaces {
    width: u32,
    height: u32,
    color: [Option<Surface>; 2],
    depth: [Option<Surface>; 2],
    pub(super) output: Surface,
    linear: Option<Surface>,
    depth_out: Option<Surface>,
    pub(super) dummy_color: Surface,
    pub(super) dummy_depth: Surface,
}

impl Surfaces {
    pub(super) fn new(ctx: &GpuContext, w: u32, h: u32) -> Result<Self, GpuError> {
        let output = surface(ctx, "post output", w, h, OUTPUT_FORMAT, SINK_USAGE)?;
        let dummy_color = surface(ctx, "post dummy color", 1, 1, COLOR_FORMAT, DUMMY_USAGE)?;
        let dummy_depth = surface(ctx, "post dummy depth", 1, 1, DEPTH_FORMAT, DUMMY_USAGE)?;
        Ok(Self {
            width: w,
            height: h,
            color: [None, None],
            depth: [None, None],
            output,
            linear: None,
            depth_out: None,
            dummy_color,
            dummy_depth,
        })
    }

    pub(super) fn resize(&mut self, ctx: &GpuContext, w: u32, h: u32) -> Result<(), GpuError> {
        let output = surface(ctx, "post output", w, h, OUTPUT_FORMAT, SINK_USAGE)?;
        self.width = w;
        self.height = h;
        self.output = output;
        self.color = [None, None];
        self.depth = [None, None];
        self.linear = None;
        self.depth_out = None;
        Ok(())
    }

    pub(super) fn ensure_color(&mut self, ctx: &GpuContext, slot: usize) -> Result<(), GpuError> {
        if self.color.get(slot).is_some_and(Option::is_none) {
            let label = if slot == 0 {
                "post color 0"
            } else {
                "post color 1"
            };
            self.color[slot] = Some(surface(
                ctx,
                label,
                self.width,
                self.height,
                COLOR_FORMAT,
                PING_USAGE,
            )?);
        }
        Ok(())
    }

    pub(super) fn ensure_depth(&mut self, ctx: &GpuContext, slot: usize) -> Result<(), GpuError> {
        if self.depth.get(slot).is_some_and(Option::is_none) {
            let label = if slot == 0 {
                "post depth 0"
            } else {
                "post depth 1"
            };
            self.depth[slot] = Some(surface(
                ctx,
                label,
                self.width,
                self.height,
                DEPTH_FORMAT,
                PING_USAGE,
            )?);
        }
        Ok(())
    }

    pub(super) fn ensure_linear(&mut self, ctx: &GpuContext) -> Result<(), GpuError> {
        if self.linear.is_none() {
            self.linear = Some(surface(
                ctx,
                "post linear",
                self.width,
                self.height,
                COLOR_FORMAT,
                SINK_USAGE,
            )?);
        }
        Ok(())
    }

    pub(super) fn ensure_depth_out(&mut self, ctx: &GpuContext) -> Result<(), GpuError> {
        if self.depth_out.is_none() {
            self.depth_out = Some(surface(
                ctx,
                "post depth out",
                self.width,
                self.height,
                DEPTH_FORMAT,
                SINK_USAGE,
            )?);
        }
        Ok(())
    }

    pub(super) fn color_view(&self, slot: usize) -> &wgpu::TextureView {
        self.color
            .get(slot)
            .and_then(Option::as_ref)
            .map_or(&self.dummy_color.view, |s| &s.view)
    }

    pub(super) fn depth_view(&self, slot: usize) -> &wgpu::TextureView {
        self.depth
            .get(slot)
            .and_then(Option::as_ref)
            .map_or(&self.dummy_depth.view, |s| &s.view)
    }

    pub(super) fn linear_view(&self) -> &wgpu::TextureView {
        self.linear
            .as_ref()
            .map_or(&self.dummy_color.view, |s| &s.view)
    }

    pub(super) fn depth_out_view(&self) -> &wgpu::TextureView {
        self.depth_out
            .as_ref()
            .map_or(&self.dummy_depth.view, |s| &s.view)
    }

    pub(super) fn color_texture(&self, slot: usize) -> Option<&wgpu::Texture> {
        self.color
            .get(slot)
            .and_then(Option::as_ref)
            .map(|s| &*s.texture)
    }

    pub(super) fn depth_texture(&self, slot: usize) -> Option<&wgpu::Texture> {
        self.depth
            .get(slot)
            .and_then(Option::as_ref)
            .map(|s| &*s.texture)
    }

    pub(super) fn linear_texture(&self) -> Option<&wgpu::Texture> {
        self.linear.as_ref().map(|s| &*s.texture)
    }

    pub(super) fn depth_out_texture(&self) -> Option<&wgpu::Texture> {
        self.depth_out.as_ref().map(|s| &*s.texture)
    }
}
