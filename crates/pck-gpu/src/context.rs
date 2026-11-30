//! Device setup, capabilities and the GPU memory ledger.
//!
//! Every buffer and texture created through [`GpuContext`] is registered in a
//! [`MemoryLedger`]; the returned wrappers subtract their size when dropped, and an
//! allocation that would exceed the configured budget is refused before the device is touched.

use std::collections::HashMap;
use std::ops::Deref;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use crate::error::GpuError;

/// Storage buffers per shader stage the heaviest pipeline binds: the raster pass uses the scene
/// group (objects, atoms, fragments, four prim pages, words = 8), work group items and counters
/// (2) and the targets (3).
const MIN_STORAGE_BUFFERS: u32 = 13;

/// Size of the staging buffer one readback streams through (4 MiB: large enough to keep
/// copies efficient, small enough that big captures need only this much budget headroom).
pub const STAGING_CHUNK_BYTES: u64 = 4 << 20;

/// Options for creating a [`GpuContext`].
#[derive(Clone, Debug, Default)]
pub struct ContextOptions {
    /// Do not enable 64-bit shader atomics even when the adapter has them.
    pub force_no_int64: bool,
    /// Do not enable subgroup operations even when the adapter supports them.
    pub force_no_subgroups: bool,
    /// Upper bound on live GPU bytes created through the context.
    pub memory_budget_bytes: Option<u64>,
    /// Backends to use; defaults to Vulkan and DX12.
    pub backends: Option<wgpu::Backends>,
    /// Accept CPU / software adapters.
    pub allow_software: bool,
    /// Optional pipeline cache shared across compute pipeline creations.
    pub pipeline_cache: Option<Arc<wgpu::PipelineCache>>,
}

/// What the device actually provides.
#[derive(Clone, Debug)]
pub struct GpuCaps {
    /// 64-bit atomic min/max was enabled on the device.
    pub int64_atomics: bool,
    /// Subgroup operations were enabled on the device.
    pub subgroups: bool,
    /// Timestamp queries were enabled on the device.
    pub timestamp_query: bool,
    /// Pipeline binary caching (`Features::PIPELINE_CACHE`) was enabled on the device.
    pub pipeline_cache: bool,
    /// Largest single buffer in bytes.
    pub max_buffer_size: u64,
    /// Largest storage buffer binding in bytes.
    pub max_storage_binding: u64,
    /// Adapter name.
    pub adapter_name: String,
    /// Backend name (for example `Vulkan`).
    pub backend: String,
    /// Device type name (for example `DiscreteGpu`).
    pub device_type: String,
}

#[derive(Debug, Default)]
struct LedgerInner {
    live: u64,
    peak: u64,
    next_id: u64,
    allocs: HashMap<u64, (String, u64)>,
}

/// Tracks live GPU bytes by label against an optional budget. Cheap to clone.
#[derive(Clone, Debug)]
pub struct MemoryLedger {
    inner: Arc<Mutex<LedgerInner>>,
    budget: Option<u64>,
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

impl MemoryLedger {
    fn new(budget: Option<u64>) -> Self {
        Self {
            inner: Arc::new(Mutex::new(LedgerInner::default())),
            budget,
        }
    }

    /// Bytes currently live.
    pub fn live_bytes(&self) -> u64 {
        lock(&self.inner).live
    }

    /// Highest `live_bytes` since creation or the last [`MemoryLedger::reset_peak`].
    pub fn peak_bytes(&self) -> u64 {
        lock(&self.inner).peak
    }

    /// The configured budget, if any.
    pub fn budget(&self) -> Option<u64> {
        self.budget
    }

    /// Sets the peak back to the current live byte count.
    pub fn reset_peak(&self) {
        let mut g = lock(&self.inner);
        g.peak = g.live;
    }

    /// Live allocations as `(label, bytes)`, sorted by label then size.
    pub fn report(&self) -> Vec<(String, u64)> {
        let g = lock(&self.inner);
        let mut v: Vec<(String, u64)> = g.allocs.values().cloned().collect();
        v.sort();
        v
    }

    /// Registers an allocation, refusing it when it would exceed the budget.
    fn acquire(&self, label: &str, bytes: u64) -> Result<u64, GpuError> {
        let mut g = lock(&self.inner);
        if let Some(budget) = self.budget {
            if g.live.saturating_add(bytes) > budget {
                return Err(GpuError::Budget {
                    requested: bytes,
                    live: g.live,
                    budget,
                });
            }
        }
        let id = g.next_id;
        g.next_id += 1;
        g.live += bytes;
        g.peak = g.peak.max(g.live);
        g.allocs.insert(id, (label.to_owned(), bytes));
        Ok(id)
    }

    fn release(&self, id: u64) {
        let mut g = lock(&self.inner);
        if let Some((_, bytes)) = g.allocs.remove(&id) {
            g.live = g.live.saturating_sub(bytes);
        }
    }
}

/// A buffer whose size is accounted in the ledger until dropped.
#[derive(Debug)]
pub struct TrackedBuffer {
    buffer: wgpu::Buffer,
    size: u64,
    id: u64,
    ledger: MemoryLedger,
}

impl TrackedBuffer {
    /// Size in bytes.
    pub fn size(&self) -> u64 {
        self.size
    }
}

impl Deref for TrackedBuffer {
    type Target = wgpu::Buffer;
    fn deref(&self) -> &wgpu::Buffer {
        &self.buffer
    }
}

impl Drop for TrackedBuffer {
    fn drop(&mut self) {
        self.ledger.release(self.id);
    }
}

/// A texture whose size is accounted in the ledger until dropped.
#[derive(Debug)]
pub struct TrackedTexture {
    texture: wgpu::Texture,
    size: u64,
    id: u64,
    ledger: MemoryLedger,
}

impl TrackedTexture {
    /// Size in bytes (format block size times extent over the whole mip chain).
    pub fn size(&self) -> u64 {
        self.size
    }
}

impl Deref for TrackedTexture {
    type Target = wgpu::Texture;
    fn deref(&self) -> &wgpu::Texture {
        &self.texture
    }
}

impl Drop for TrackedTexture {
    fn drop(&mut self) {
        self.ledger.release(self.id);
    }
}

/// Device, queue, capabilities and memory ledger.
pub struct GpuContext {
    /// The wgpu instance.
    pub instance: wgpu::Instance,
    /// The selected adapter.
    pub adapter: wgpu::Adapter,
    /// The logical device.
    pub device: wgpu::Device,
    /// The device queue.
    pub queue: wgpu::Queue,
    /// Capabilities that were actually enabled.
    pub caps: GpuCaps,
    /// Memory accounting for buffers and textures made through this context.
    pub ledger: MemoryLedger,
    pipeline_cache: Option<Arc<wgpu::PipelineCache>>,
    device_error: Arc<Mutex<Option<String>>>,
}

fn texture_bytes(desc: &wgpu::TextureDescriptor<'_>) -> u64 {
    let (bw, bh) = desc.format.block_dimensions();
    let block = desc
        .format
        .block_copy_size(None)
        .or_else(|| {
            desc.format
                .block_copy_size(Some(wgpu::TextureAspect::DepthOnly))
        })
        .unwrap_or(8);
    let samples = u64::from(desc.sample_count.max(1));
    (0..desc.mip_level_count.max(1))
        .filter_map(|level| desc.mip_level_size(level))
        .map(|e| {
            let bx = u64::from(e.width.div_ceil(bw));
            let by = u64::from(e.height.div_ceil(bh));
            bx * by * u64::from(e.depth_or_array_layers) * u64::from(block) * samples
        })
        .sum()
}

impl GpuContext {
    /// Creates an instance, picks a high-performance hardware adapter and opens a device.
    ///
    /// Without an explicit `opts.backends` this tries Vulkan first and falls back to DX12 only
    /// when Vulkan has no usable adapter: enumerating both backends in one instance costs
    /// seconds per context on Windows.
    pub async fn new(opts: &ContextOptions) -> Result<Self, GpuError> {
        let instance = |backends: wgpu::Backends| {
            let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
            desc.backends = backends;
            // Backend validation layers (Vulkan SDK, D3D12 debug layer) are not needed:
            // wgpu-core validates every call itself.
            desc.flags = wgpu::InstanceFlags::empty();
            wgpu::Instance::new(desc)
        };
        if let Some(backends) = opts.backends {
            return Self::from_instance(instance(backends), None, opts).await;
        }
        match Self::from_instance(instance(wgpu::Backends::VULKAN), None, opts).await {
            Err(GpuError::NoAdapter) => {
                Self::from_instance(instance(wgpu::Backends::DX12), None, opts).await
            }
            other => other,
        }
    }

    /// Blocking variant of [`GpuContext::new`].
    pub fn new_blocking(opts: &ContextOptions) -> Result<Self, GpuError> {
        pollster::block_on(Self::new(opts))
    }

    /// Opens a device on an existing instance, optionally compatible with a surface.
    pub async fn from_instance(
        instance: wgpu::Instance,
        compatible_surface: Option<&wgpu::Surface<'_>>,
        opts: &ContextOptions,
    ) -> Result<Self, GpuError> {
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                force_fallback_adapter: false,
                compatible_surface,
                ..Default::default()
            })
            .await
            .map_err(|_| GpuError::NoAdapter)?;
        let info = adapter.get_info();
        if info.device_type == wgpu::DeviceType::Cpu && !opts.allow_software {
            return Err(GpuError::NoAdapter);
        }
        let limits = adapter.limits();
        if limits.max_storage_buffers_per_shader_stage < MIN_STORAGE_BUFFERS {
            return Err(GpuError::Unsupported(format!(
                "max_storage_buffers_per_shader_stage is {}, need at least {MIN_STORAGE_BUFFERS}",
                limits.max_storage_buffers_per_shader_stage
            )));
        }
        let have = adapter.features();
        let int64 = wgpu::Features::SHADER_INT64 | wgpu::Features::SHADER_INT64_ATOMIC_MIN_MAX;
        let mut features = wgpu::Features::empty();
        let int64_atomics = !opts.force_no_int64 && have.contains(int64);
        if int64_atomics {
            features |= int64;
        }
        let subgroups = !opts.force_no_subgroups && have.contains(wgpu::Features::SUBGROUP);
        if subgroups {
            features |= wgpu::Features::SUBGROUP;
        }
        let timestamp_query = have.contains(wgpu::Features::TIMESTAMP_QUERY);
        if timestamp_query {
            features |= wgpu::Features::TIMESTAMP_QUERY;
            if have.contains(wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS) {
                features |= wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS;
            }
        }
        let pipeline_cache = have.contains(wgpu::Features::PIPELINE_CACHE);
        if pipeline_cache {
            features |= wgpu::Features::PIPELINE_CACHE;
        }
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("pck-device"),
                required_features: features,
                required_limits: limits.clone(),
                ..Default::default()
            })
            .await
            .map_err(|e| GpuError::RequestDevice(e.to_string()))?;
        let device_error = Arc::new(Mutex::new(None));
        let slot = Arc::clone(&device_error);
        device.on_uncaptured_error(Arc::new(move |e: wgpu::Error| {
            *lock(&slot) = Some(e.to_string());
        }));
        let caps = GpuCaps {
            int64_atomics,
            subgroups,
            timestamp_query,
            pipeline_cache,
            max_buffer_size: limits.max_buffer_size,
            max_storage_binding: limits.max_storage_buffer_binding_size,
            adapter_name: info.name.clone(),
            backend: format!("{:?}", info.backend),
            device_type: format!("{:?}", info.device_type),
        };
        Ok(Self {
            instance,
            adapter,
            device,
            queue,
            caps,
            ledger: MemoryLedger::new(opts.memory_budget_bytes),
            pipeline_cache: opts.pipeline_cache.clone(),
            device_error,
        })
    }

    /// Optional shared pipeline cache configured in [`ContextOptions`].
    pub fn pipeline_cache(&self) -> Option<&wgpu::PipelineCache> {
        self.pipeline_cache.as_deref()
    }

    /// Cloned `Arc` handle to the optional pipeline cache, for background compilers.
    pub(crate) fn pipeline_cache_arc(&self) -> Option<Arc<wgpu::PipelineCache>> {
        self.pipeline_cache.clone()
    }

    /// Takes the last uncaptured device error message, if any.
    pub fn take_device_error(&self) -> Option<String> {
        lock(&self.device_error).take()
    }

    /// Creates a ledger-tracked buffer; size is rounded up to a multiple of 4 (at least 4).
    pub fn create_buffer(
        &self,
        label: &str,
        size: u64,
        usage: wgpu::BufferUsages,
    ) -> Result<TrackedBuffer, GpuError> {
        let size = size.max(1).div_ceil(4) * 4;
        if size > self.caps.max_buffer_size {
            return Err(GpuError::TooLarge {
                what: "buffer",
                bytes: size,
                limit: self.caps.max_buffer_size,
            });
        }
        let id = self.ledger.acquire(label, size)?;
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size,
            usage,
            mapped_at_creation: false,
        });
        Ok(TrackedBuffer {
            buffer,
            size,
            id,
            ledger: self.ledger.clone(),
        })
    }

    /// Creates a ledger-tracked texture.
    pub fn create_texture(
        &self,
        desc: &wgpu::TextureDescriptor<'_>,
    ) -> Result<TrackedTexture, GpuError> {
        let size = texture_bytes(desc);
        let label = desc.label.unwrap_or("texture");
        let id = self.ledger.acquire(label, size)?;
        let texture = self.device.create_texture(desc);
        Ok(TrackedTexture {
            texture,
            size,
            id,
            ledger: self.ledger.clone(),
        })
    }

    /// Blocking readback of `size` bytes at `offset` (offset and the source's `COPY_SRC`
    /// usage are required; offset must be a multiple of 4).
    pub fn read_buffer(
        &self,
        buffer: &wgpu::Buffer,
        offset: u64,
        size: u64,
    ) -> Result<Vec<u8>, GpuError> {
        if !offset.is_multiple_of(4) {
            return Err(GpuError::InvalidInput(format!(
                "read offset {offset} is not a multiple of 4"
            )));
        }
        let end = offset
            .checked_add(size)
            .filter(|&e| e <= buffer.size())
            .ok_or_else(|| {
                GpuError::InvalidInput(format!(
                    "read range {offset}+{size} exceeds buffer size {}",
                    buffer.size()
                ))
            })?;
        if size == 0 {
            return Ok(Vec::new());
        }
        debug_assert!(end <= buffer.size());
        let padded = (size.div_ceil(4) * 4).min(buffer.size() - offset);
        let n = usize::try_from(size).map_err(|e| GpuError::Readback(e.to_string()))?;
        let chunk = padded.min(STAGING_CHUNK_BYTES);
        // Staging is a ledger-tracked buffer (budget checked before allocation); large reads
        // stream through this one bounded buffer.
        let staging = self.create_buffer(
            "staging.readback",
            chunk,
            wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        )?;
        let mut out = Vec::with_capacity(n);
        let mut done = 0u64;
        while done < padded {
            let len = (padded - done).min(chunk);
            let mut enc = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("pck-readback"),
                });
            enc.copy_buffer_to_buffer(buffer, offset + done, &staging, 0, len);
            self.queue.submit(std::iter::once(enc.finish()));
            let (tx, rx) = std::sync::mpsc::channel();
            staging
                .slice(..len)
                .map_async(wgpu::MapMode::Read, move |r| {
                    let _ = tx.send(r);
                });
            self.device
                .poll(wgpu::PollType::wait_indefinitely())
                .map_err(|e| GpuError::Readback(e.to_string()))?;
            rx.recv()
                .map_err(|e| GpuError::Readback(e.to_string()))?
                .map_err(|e| GpuError::Readback(e.to_string()))?;
            let view = staging
                .slice(..len)
                .get_mapped_range()
                .map_err(|e| GpuError::Readback(e.to_string()))?;
            out.extend_from_slice(&view);
            drop(view);
            staging.unmap();
            done += len;
        }
        out.truncate(n);
        Ok(out)
    }

    /// Blocking readback of a 2D texture's mip 0 into tightly packed rows (`width * texel_bytes`).
    ///
    /// Streams in row-strips through a single ledger-tracked `MAP_READ | COPY_DST` staging buffer
    /// capped at [`STAGING_CHUNK_BYTES`] (or one padded row if a single row exceeds it).
    pub fn read_texture(
        &self,
        texture: &wgpu::Texture,
        texel_bytes: u32,
        width: u32,
        height: u32,
    ) -> Result<Vec<u8>, GpuError> {
        if width == 0 || height == 0 || texel_bytes == 0 {
            return Ok(Vec::new());
        }
        let row = width.checked_mul(texel_bytes).ok_or_else(|| {
            GpuError::InvalidInput(format!(
                "texture row byte size overflows: {width} * {texel_bytes}"
            ))
        })?;
        let padded = row
            .checked_next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT)
            .ok_or_else(|| {
                GpuError::InvalidInput(format!("padded texture row size overflows: {row}"))
            })?;
        let chunk_rows = u32::try_from((STAGING_CHUNK_BYTES / u64::from(padded)).max(1))
            .unwrap_or(u32::MAX)
            .min(height);
        let chunk_bytes = u64::from(padded) * u64::from(chunk_rows);
        let staging = self.create_buffer(
            "staging.readback",
            chunk_bytes,
            wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        )?;
        let total = usize::try_from(u64::from(row) * u64::from(height))
            .map_err(|e| GpuError::Readback(e.to_string()))?;
        let mut out = Vec::with_capacity(total);
        let mut y = 0u32;
        while y < height {
            let rows = (height - y).min(chunk_rows);
            let used = u64::from(padded) * u64::from(rows);
            let mut enc = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("pck-read-texture"),
                });
            enc.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo {
                    texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d { x: 0, y, z: 0 },
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyBufferInfo {
                    buffer: &staging,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(padded),
                        rows_per_image: Some(rows),
                    },
                },
                wgpu::Extent3d {
                    width,
                    height: rows,
                    depth_or_array_layers: 1,
                },
            );
            self.queue.submit(std::iter::once(enc.finish()));
            let (tx, rx) = std::sync::mpsc::channel();
            staging
                .slice(..used)
                .map_async(wgpu::MapMode::Read, move |r| {
                    let _ = tx.send(r);
                });
            self.device
                .poll(wgpu::PollType::wait_indefinitely())
                .map_err(|e| GpuError::Readback(e.to_string()))?;
            rx.recv()
                .map_err(|e| GpuError::Readback(e.to_string()))?
                .map_err(|e| GpuError::Readback(e.to_string()))?;
            let view = staging
                .slice(..used)
                .get_mapped_range()
                .map_err(|e| GpuError::Readback(e.to_string()))?;
            for line in view.chunks_exact(padded as usize) {
                out.extend_from_slice(&line[..row as usize]);
            }
            drop(view);
            staging.unmap();
            y += rows;
        }
        Ok(out)
    }
}
