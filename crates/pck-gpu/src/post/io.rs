//! The standard per-pixel bind group of the post passes, cached by the resources it references.

use super::{
    storage_texture_entry, texture_entry, uniform_entry, PostFrame, PostTargets, COLOR_FORMAT,
    DEPTH_FORMAT,
};
use crate::context::GpuContext;
use crate::kernel::cost::Cost;
use crate::shader::ShaderComposer;

/// The resources a cached [`PostIo`] bind group was built from.
struct IoKey {
    globals: wgpu::Buffer,
    views: [wgpu::TextureView; 4],
}

impl IoKey {
    fn new(frame: &PostFrame<'_>, io: &PostTargets<'_>) -> Self {
        Self {
            globals: frame.globals.clone(),
            views: [
                io.src_color.clone(),
                io.src_depth.clone(),
                io.dst_color.clone(),
                io.dst_depth.clone(),
            ],
        }
    }

    fn matches(&self, frame: &PostFrame<'_>, io: &PostTargets<'_>) -> bool {
        self.globals == *frame.globals
            && self.views[0] == *io.src_color
            && self.views[1] == *io.src_depth
            && self.views[2] == *io.dst_color
            && self.views[3] == *io.dst_depth
    }
}

/// Most cached bind groups kept per pass before the cache is flushed (stale entries only
/// appear after a resize).
const CACHE_LIMIT: usize = 16;

/// The standard per-pixel bind group (module `post_io`, group 0). Bind groups are cached by
/// the resources they reference, so a steady-state frame creates none.
pub struct PostIo {
    layout: wgpu::BindGroupLayout,
    cache: std::sync::Mutex<Vec<(IoKey, wgpu::BindGroup)>>,
}

impl PostIo {
    /// Creates the layout.
    pub fn new(ctx: &GpuContext) -> Self {
        let layout = ctx
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("post_io"),
                entries: &[
                    uniform_entry(0),
                    texture_entry(1),
                    texture_entry(2),
                    storage_texture_entry(3, COLOR_FORMAT),
                    storage_texture_entry(4, DEPTH_FORMAT),
                ],
            });
        Self {
            layout,
            cache: std::sync::Mutex::new(Vec::new()),
        }
    }

    /// The group 0 layout.
    pub fn layout(&self) -> &wgpu::BindGroupLayout {
        &self.layout
    }

    /// The bind group of one pass invocation, cached per set of resources.
    pub fn bind(&self, frame: &PostFrame<'_>, io: &PostTargets<'_>) -> wgpu::BindGroup {
        self.bind_counted(frame, io, &Cost::new())
    }

    /// Like [`PostIo::bind`], tallying a created bind group in `cost`.
    pub fn bind_counted(
        &self,
        frame: &PostFrame<'_>,
        io: &PostTargets<'_>,
        cost: &Cost,
    ) -> wgpu::BindGroup {
        let mut cache = self
            .cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some((_, group)) = cache.iter().find(|(k, _)| k.matches(frame, io)) {
            return group.clone();
        }
        cost.note_bind_group();
        let group = frame
            .ctx
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("post_io"),
                layout: &self.layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: frame.globals.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(io.src_color),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(io.src_depth),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(io.dst_color),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::TextureView(io.dst_depth),
                    },
                ],
            });
        if cache.len() >= CACHE_LIMIT {
            cache.clear();
        }
        cache.push((IoKey::new(frame, io), group.clone()));
        group
    }

    /// Adds module `post_io` to `composer` (include `abi` first).
    pub fn register_modules(composer: &mut ShaderComposer) {
        composer.add_module("post_io", include_str!("../shaders/post_io.wgsl"));
    }
}
