// Standard per-pixel bind group of every post pass (group 0). Include "abi" first.
@group(0) @binding(0) var<uniform> globals: Globals;
@group(0) @binding(1) var src_color: texture_2d<f32>;
@group(0) @binding(2) var src_depth: texture_2d<f32>;
@group(0) @binding(3) var dst_color: texture_storage_2d<rgba16float, write>;
@group(0) @binding(4) var dst_depth: texture_storage_2d<r32float, write>;
