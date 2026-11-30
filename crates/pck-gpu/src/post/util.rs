//! Layout, pipeline, dispatch and readback helpers shared by the post passes.

use super::PostIo;
use crate::context::GpuContext;
use crate::error::GpuError;
use crate::shader::ShaderComposer;

/// Layout entry for a sampled (`textureLoad`) float texture.
pub(crate) fn texture_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: false },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

/// Layout entry for a write-only storage texture.
pub(crate) fn storage_texture_entry(
    binding: u32,
    format: wgpu::TextureFormat,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::StorageTexture {
            access: wgpu::StorageTextureAccess::WriteOnly,
            format,
            view_dimension: wgpu::TextureViewDimension::D2,
        },
        count: None,
    }
}

/// Layout entry for a uniform buffer.
pub(crate) fn uniform_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

/// Layout entry for a storage buffer.
pub(crate) fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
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

/// Compiles module `root` (source `source`, entry `main`) into a compute pipeline; any shader
/// or pipeline validation failure is a [`GpuError::Shader`] named `name`.
pub(crate) fn build_pipeline(
    ctx: &GpuContext,
    composer: &ShaderComposer,
    name: &str,
    root: &str,
    source: &str,
    layouts: &[&wgpu::BindGroupLayout],
) -> Result<wgpu::ComputePipeline, GpuError> {
    let mut composer = composer.clone();
    PostIo::register_modules(&mut composer);
    composer.add_module(root, source);
    let module = composer.create_module(ctx, name, root)?;
    let layouts: Vec<Option<&wgpu::BindGroupLayout>> = layouts.iter().map(|l| Some(*l)).collect();
    let pipeline_layout = ctx
        .device
        .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(name),
            bind_group_layouts: &layouts,
            immediate_size: 0,
        });
    let scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
    let pipeline = ctx
        .device
        .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(name),
            layout: Some(&pipeline_layout),
            module: &module,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: ctx.pipeline_cache(),
        });
    match pollster::block_on(scope.pop()) {
        Some(error) => Err(GpuError::Shader {
            name: name.to_string(),
            message: error.to_string(),
        }),
        None => Ok(pipeline),
    }
}

/// Copies a texture into a buffer (rows padded to 256 bytes) and returns tight rows.
pub(super) fn read_texture(
    ctx: &GpuContext,
    texture: &wgpu::Texture,
    texel_bytes: u32,
    width: u32,
    height: u32,
) -> Result<Vec<u8>, GpuError> {
    ctx.read_texture(texture, texel_bytes, width, height)
}

/// IEEE half to single precision.
pub(super) fn f16_to_f32(h: u16) -> f32 {
    let sign = u32::from(h >> 15) << 31;
    let exp = i32::from((h >> 10) & 0x1f);
    let mut man = u32::from(h & 0x3ff);
    let bits = match exp {
        0 if man == 0 => sign,
        0 => {
            let mut e = 1i32;
            while man & 0x400 == 0 {
                man <<= 1;
                e -= 1;
            }
            sign | (((e + 112) as u32) << 23) | ((man & 0x3ff) << 13)
        }
        31 => sign | (0xff << 23) | (man << 13),
        _ => sign | (((exp + 112) as u32) << 23) | (man << 13),
    };
    f32::from_bits(bits)
}
