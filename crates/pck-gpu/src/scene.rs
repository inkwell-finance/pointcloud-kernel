//! Scene buffers: the shared storage that shaders read (ARCHITECTURE section 7.4).
//!
//! Atlases are appended into shared prim, fragment and atom buffers; their bytes are
//! uploaded unmodified (shaders add the bases). Uploads can be spread over frames with
//! [`SceneBuffers::pump_uploads`], which never blocks.

use std::mem::size_of;
use std::sync::Arc;

use pck_core::abi::{GpuAtom, GpuFragment, GpuGlobals, GpuObject, GpuPrim, PRIM_PAGE_PRIMS};
use pck_core::atlas::Atlas;

use crate::context::{GpuContext, TrackedBuffer};
use crate::error::GpuError;

const PRIM_BYTES: u64 = size_of::<GpuPrim>() as u64;
const FRAG_BYTES: u64 = size_of::<GpuFragment>() as u64;
const ATOM_BYTES: u64 = size_of::<GpuAtom>() as u64;
const OBJECT_BYTES: u64 = size_of::<GpuObject>() as u64;
const WORD_BYTES: u64 = 4;
const CHUNK_BYTES: u64 = 4 << 20;

/// Where one atlas lives inside the shared scene buffers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AtlasHandle {
    /// First prim of the atlas in the shared prim buffer.
    pub prim_base: u32,
    /// First fragment in the shared fragment buffer.
    pub frag_base: u32,
    /// First atom in the shared atom buffer.
    pub atom_base: u32,
    /// `P` where the atlas has `2^P` leaf atoms.
    pub atoms_log2: u32,
    /// Number of prims.
    pub prim_count: u32,
    /// Number of fragments.
    pub frag_count: u32,
    /// Number of atoms.
    pub atom_count: u32,
}

impl AtlasHandle {
    /// `(prim_base, frag_base, atom_base, atoms_log2)` for `GpuObject::atlas_a/atlas_b`.
    pub fn as_abi(&self) -> [u32; 4] {
        [
            self.prim_base,
            self.frag_base,
            self.atom_base,
            self.atoms_log2,
        ]
    }
}

/// Element counts of the scene buffers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SceneCapacity {
    /// Prims.
    pub prims: u64,
    /// Fragments.
    pub fragments: u64,
    /// Atoms.
    pub atoms: u64,
    /// `u32` words of the shared word heap.
    pub words: u64,
    /// Objects.
    pub objects: u64,
}

impl SceneCapacity {
    const ZERO: Self = Self {
        prims: 0,
        fragments: 0,
        atoms: 0,
        words: 0,
        objects: 0,
    };
}

impl Default for SceneCapacity {
    fn default() -> Self {
        Self {
            prims: 1 << 16,
            fragments: 1 << 16,
            atoms: 1 << 14,
            words: 1 << 16,
            objects: 256,
        }
    }
}

mod pages;
mod upload;
pub use upload::AtlasUpload;

/// One growable storage buffer holding `used` of `cap` elements.
struct Region {
    buf: TrackedBuffer,
    cap: u64,
    used: u64,
    elem: u64,
    label: &'static str,
}

fn len64(n: usize) -> u64 {
    u64::try_from(n).unwrap_or(u64::MAX)
}

impl Region {
    const USAGE: wgpu::BufferUsages = wgpu::BufferUsages::STORAGE
        .union(wgpu::BufferUsages::COPY_DST)
        .union(wgpu::BufferUsages::COPY_SRC);

    fn limit_elems(ctx: &GpuContext, elem: u64) -> u64 {
        (ctx.caps.max_storage_binding / elem).min(u64::from(u32::MAX))
    }

    fn new(ctx: &GpuContext, label: &'static str, elem: u64, cap: u64) -> Result<Self, GpuError> {
        let cap = cap.max(1);
        if cap > Self::limit_elems(ctx, elem) {
            return Err(GpuError::TooLarge {
                what: label,
                bytes: cap.saturating_mul(elem),
                limit: ctx.caps.max_storage_binding,
            });
        }
        Ok(Self {
            buf: ctx.create_buffer(label, cap * elem, Self::USAGE)?,
            cap,
            used: 0,
            elem,
            label,
        })
    }

    /// Grows to hold at least `needed` elements; returns whether the buffer was replaced.
    fn ensure(&mut self, ctx: &GpuContext, needed: u64) -> Result<bool, GpuError> {
        if needed <= self.cap {
            return Ok(false);
        }
        let limit = Self::limit_elems(ctx, self.elem);
        if needed > limit {
            return Err(GpuError::TooLarge {
                what: self.label,
                bytes: needed.saturating_mul(self.elem),
                limit: ctx.caps.max_storage_binding,
            });
        }
        let new_cap = needed.max((self.cap * 3 / 2).min(limit));
        let new_buf = ctx.create_buffer(self.label, new_cap * self.elem, Self::USAGE)?;
        if self.used > 0 {
            let mut enc = ctx
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("pck-scene-grow"),
                });
            enc.copy_buffer_to_buffer(&self.buf, 0, &new_buf, 0, self.used * self.elem);
            ctx.queue.submit(std::iter::once(enc.finish()));
        }
        self.buf = new_buf;
        self.cap = new_cap;
        Ok(true)
    }
}

/// Borrowed views of the scene buffers, for readback and tests.
pub struct SceneBufferRefs<'a> {
    /// Uniform `Globals`.
    pub globals: &'a wgpu::Buffer,
    /// Objects.
    pub objects: &'a wgpu::Buffer,
    /// Atoms of all atlases.
    pub atoms: &'a wgpu::Buffer,
    /// Fragments of all atlases.
    pub fragments: &'a wgpu::Buffer,
    /// Allocated prim page buffers in order; global prim `i` is slot `i % page_prims` of
    /// page `i / page_prims`.
    pub prim_pages: Vec<&'a wgpu::Buffer>,
    /// Prims per page.
    pub page_prims: u64,
    /// Shared word heap.
    pub words: &'a wgpu::Buffer,
}

/// The shared scene storage and its bind group (group 0 of ARCHITECTURE section 7.4).
pub struct SceneBuffers {
    globals: TrackedBuffer,
    objects: Region,
    atoms: Region,
    fragments: Region,
    prims: pages::PrimPages,
    words: Region,
    layout: wgpu::BindGroupLayout,
    bind_group: wgpu::BindGroup,
    generation: u64,
    dirty: bool,
    pending: upload::UploadQueue,
    stamp: u32,
}

fn layout_entry(binding: u32, uniform: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE | wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Buffer {
            ty: if uniform {
                wgpu::BufferBindingType::Uniform
            } else {
                wgpu::BufferBindingType::Storage { read_only: true }
            },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

impl SceneBuffers {
    /// Scene buffers with the default capacity.
    pub fn new(ctx: &GpuContext) -> Result<Self, GpuError> {
        Self::with_capacity(ctx, SceneCapacity::default())
    }

    /// Scene buffers with the given initial element capacities.
    pub fn with_capacity(ctx: &GpuContext, cap: SceneCapacity) -> Result<Self, GpuError> {
        Self::with_page_prims(ctx, cap, u64::from(PRIM_PAGE_PRIMS))
    }

    /// Like [`SceneBuffers::with_capacity`] with a custom prim page size (a power of two of at
    /// most `PRIM_PAGE_PRIMS`); tests use small pages to exercise paging cheaply. The page shift
    /// reaches shaders through `globals.budget.w`, which `set_globals` stamps.
    pub fn with_page_prims(
        ctx: &GpuContext,
        cap: SceneCapacity,
        page_prims: u64,
    ) -> Result<Self, GpuError> {
        let globals = ctx.create_buffer(
            "scene.globals",
            size_of::<GpuGlobals>() as u64,
            wgpu::BufferUsages::UNIFORM
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
        )?;
        let objects = Region::new(ctx, "scene.objects", OBJECT_BYTES, cap.objects)?;
        let atoms = Region::new(ctx, "scene.atoms", ATOM_BYTES, cap.atoms)?;
        let fragments = Region::new(ctx, "scene.fragments", FRAG_BYTES, cap.fragments)?;
        let prims = pages::PrimPages::new(ctx, page_prims, cap.prims)?;
        let words = Region::new(ctx, "scene.words", WORD_BYTES, cap.words)?;
        let entries: Vec<wgpu::BindGroupLayoutEntry> =
            (0..9).map(|b| layout_entry(b, b == 0)).collect();
        let layout = ctx
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("pck-scene-layout"),
                entries: &entries,
            });
        let bind_group = Self::make_bind_group(
            ctx,
            &layout,
            &globals,
            [&objects, &atoms, &fragments, &words],
            &prims,
        );
        let stamp = if page_prims == u64::from(PRIM_PAGE_PRIMS) {
            0
        } else {
            prims.shift()
        };
        let scene = Self {
            globals,
            objects,
            atoms,
            fragments,
            prims,
            words,
            layout,
            bind_group,
            generation: 1,
            dirty: false,
            pending: upload::UploadQueue::default(),
            stamp,
        };
        scene.set_globals(ctx, &GpuGlobals::default());
        Ok(scene)
    }

    /// `regions` is objects, atoms, fragments, words.
    fn make_bind_group(
        ctx: &GpuContext,
        layout: &wgpu::BindGroupLayout,
        globals: &TrackedBuffer,
        regions: [&Region; 4],
        prims: &pages::PrimPages,
    ) -> wgpu::BindGroup {
        let [objects, atoms, fragments, words] = regions;
        let bufs: [&wgpu::Buffer; 9] = [
            globals,
            &objects.buf,
            &atoms.buf,
            &fragments.buf,
            prims.bound(0),
            &words.buf,
            prims.bound(1),
            prims.bound(2),
            prims.bound(3),
        ];
        let entries: Vec<wgpu::BindGroupEntry<'_>> = (0..9u32)
            .zip(bufs)
            .map(|(binding, b)| wgpu::BindGroupEntry {
                binding,
                resource: b.as_entire_binding(),
            })
            .collect();
        ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pck-scene-bind-group"),
            layout,
            entries: &entries,
        })
    }

    fn refresh(&mut self, ctx: &GpuContext) {
        if self.dirty {
            self.bind_group = Self::make_bind_group(
                ctx,
                &self.layout,
                &self.globals,
                [&self.objects, &self.atoms, &self.fragments, &self.words],
                &self.prims,
            );
            self.generation += 1;
            self.dirty = false;
        }
    }

    /// Bind group layout: binding 0 uniform `Globals`, 1..=3 read-only storage objects, atoms,
    /// fragments; 4, 6, 7, 8 prim pages 0..3; 5 words.
    pub fn layout(&self) -> &wgpu::BindGroupLayout {
        &self.layout
    }

    /// Bind group over the current buffers; rebuilt whenever a buffer was reallocated.
    pub fn bind_group(&self) -> &wgpu::BindGroup {
        &self.bind_group
    }

    /// Increments on every bind-group rebuild.
    pub fn generation(&self) -> u64 {
        self.generation
    }

    fn grow_all(&mut self, ctx: &GpuContext, cap: SceneCapacity) -> Result<(), GpuError> {
        self.dirty |= self.prims.ensure(ctx, cap.prims)?;
        self.dirty |= self.fragments.ensure(ctx, cap.fragments)?;
        self.dirty |= self.atoms.ensure(ctx, cap.atoms)?;
        self.dirty |= self.words.ensure(ctx, cap.words)?;
        self.dirty |= self.objects.ensure(ctx, cap.objects)?;
        Ok(())
    }

    fn ensure_all(&mut self, ctx: &GpuContext, cap: SceneCapacity) -> Result<(), GpuError> {
        let result = self.grow_all(ctx, cap);
        self.refresh(ctx);
        result
    }

    /// Grows the buffers to at least these element counts now.
    pub fn reserve(&mut self, ctx: &GpuContext, cap: SceneCapacity) -> Result<(), GpuError> {
        self.ensure_all(ctx, cap)
    }

    /// Reserves ranges for `atlas` (growing if needed) and queues its upload.
    pub fn begin_atlas(
        &mut self,
        ctx: &GpuContext,
        atlas: Arc<Atlas>,
    ) -> Result<AtlasUpload, GpuError> {
        let (np, nf, na) = (
            len64(atlas.prims.len()),
            len64(atlas.fragments.len()),
            len64(atlas.atoms.len()),
        );
        let cap = SceneCapacity {
            prims: self.prims.used + np,
            fragments: self.fragments.used + nf,
            atoms: self.atoms.used + na,
            ..SceneCapacity::ZERO
        };
        self.ensure_all(ctx, cap)?;
        let to32 = |v: u64| u32::try_from(v).unwrap_or(u32::MAX);
        let handle = AtlasHandle {
            prim_base: to32(self.prims.used),
            frag_base: to32(self.fragments.used),
            atom_base: to32(self.atoms.used),
            atoms_log2: atlas.atoms_log2,
            prim_count: to32(np),
            frag_count: to32(nf),
            atom_count: to32(na),
        };
        self.prims.used += np;
        self.fragments.used += nf;
        self.atoms.used += na;
        Ok(self.pending.push(atlas, handle))
    }

    /// Writes up to `byte_budget` bytes (rounded up to one element) of pending atlases in
    /// FIFO order, in chunks of at most 4 MiB. Never blocks; returns bytes written.
    pub fn pump_uploads(&mut self, ctx: &GpuContext, byte_budget: u64) -> u64 {
        let t = upload::Targets {
            prims: &self.prims,
            fragments: &self.fragments.buf,
            atoms: &self.atoms.buf,
        };
        self.pending.pump(ctx, byte_budget, &t)
    }

    /// True once the upload has been fully written.
    pub fn upload_complete(&self, upload: &AtlasUpload) -> bool {
        upload.is_complete()
    }

    /// Reserves and uploads `atlas` completely (blocking convenience).
    pub fn add_atlas(&mut self, ctx: &GpuContext, atlas: &Atlas) -> Result<AtlasHandle, GpuError> {
        let upload = self.begin_atlas(ctx, Arc::new(atlas.clone()))?;
        while !upload.is_complete() {
            if self.pump_uploads(ctx, CHUNK_BYTES) == 0 {
                break;
            }
        }
        Ok(upload.handle())
    }

    /// Appends `words` to the word heap and returns their base index.
    pub fn add_words(&mut self, ctx: &GpuContext, words: &[u32]) -> Result<u32, GpuError> {
        let base = self.words.used;
        let need = base + len64(words.len());
        let cap = SceneCapacity {
            words: need,
            ..SceneCapacity::ZERO
        };
        self.ensure_all(ctx, cap)?;
        if !words.is_empty() {
            ctx.queue.write_buffer(
                &self.words.buf,
                base * WORD_BYTES,
                bytemuck::cast_slice(words),
            );
        }
        self.words.used = need;
        u32::try_from(base).map_err(|_| GpuError::InvalidInput("word base exceeds u32".to_owned()))
    }

    /// Overwrites words at `base`; the range must lie inside previously added words.
    pub fn update_words(
        &mut self,
        ctx: &GpuContext,
        base: u32,
        words: &[u32],
    ) -> Result<(), GpuError> {
        let end = u64::from(base) + len64(words.len());
        if end > self.words.used {
            return Err(GpuError::InvalidInput(format!(
                "update_words range {base}..{end} exceeds {} used words",
                self.words.used
            )));
        }
        if !words.is_empty() {
            ctx.queue.write_buffer(
                &self.words.buf,
                u64::from(base) * WORD_BYTES,
                bytemuck::cast_slice(words),
            );
        }
        Ok(())
    }

    /// Replaces all objects with one `write_buffer`; an empty slice sets the count to 0.
    pub fn set_objects(&mut self, ctx: &GpuContext, objects: &[GpuObject]) -> Result<(), GpuError> {
        let n = len64(objects.len());
        let cap = SceneCapacity {
            objects: n,
            ..SceneCapacity::ZERO
        };
        self.ensure_all(ctx, cap)?;
        if n > 0 {
            ctx.queue
                .write_buffer(&self.objects.buf, 0, bytemuck::cast_slice(objects));
        }
        self.objects.used = n;
        Ok(())
    }

    /// Writes the per-frame globals uniform.
    pub fn set_globals(&self, ctx: &GpuContext, globals: &GpuGlobals) {
        let mut g = *globals;
        g.counts[3] &= !pck_core::abi::GLOBAL_FP_OPAQUE_ZERO;
        if self.stamp != 0 {
            g.budget[3] = self.stamp;
        }
        ctx.queue
            .write_buffer(&self.globals, 0, bytemuck::bytes_of(&g));
    }

    /// Number of objects currently set.
    pub fn object_count(&self) -> u32 {
        u32::try_from(self.objects.used).unwrap_or(u32::MAX)
    }

    /// Elements in use.
    pub fn used(&self) -> SceneCapacity {
        SceneCapacity {
            prims: self.prims.used,
            fragments: self.fragments.used,
            atoms: self.atoms.used,
            words: self.words.used,
            objects: self.objects.used,
        }
    }

    /// Elements allocated.
    pub fn capacity(&self) -> SceneCapacity {
        SceneCapacity {
            prims: self.prims.capacity(),
            fragments: self.fragments.cap,
            atoms: self.atoms.cap,
            words: self.words.cap,
            objects: self.objects.cap,
        }
    }

    /// Borrowed buffers for readback and tests.
    pub fn buffers(&self) -> SceneBufferRefs<'_> {
        SceneBufferRefs {
            globals: &self.globals,
            objects: &self.objects.buf,
            atoms: &self.atoms.buf,
            fragments: &self.fragments.buf,
            prim_pages: self.prims.buffers(),
            page_prims: self.prims.page_prims(),
            words: &self.words.buf,
        }
    }

    /// Blocking readback of `count` prims starting at global prim index `first`, across pages.
    pub fn read_prims(
        &self,
        ctx: &GpuContext,
        first: u32,
        count: u32,
    ) -> Result<Vec<u8>, GpuError> {
        self.prims.read(ctx, u64::from(first), u64::from(count))
    }
}
