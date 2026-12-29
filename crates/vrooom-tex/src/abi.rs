// Copyright 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     https://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! Descriptor table, image/sampler binding descriptors, and quad/wave texture sampling ABIs.

pub const MAX_DESCRIPTOR_SETS: usize = 8;
pub const MAX_BINDINGS_PER_SET: usize = 16;
/// Dynamic uniform+storage buffers per set: the advertised
/// `maxDescriptorSet{Uniform,Storage}BuffersDynamic` limits (16 + 16). Distinct from
/// `MAX_BINDINGS_PER_SET`, which is only the inline descriptor-slot count.
pub const MAX_DYNAMIC_BUFFERS_PER_SET: usize = 32;
pub const MAX_PUSH_CONSTANT_BYTES: usize = 256;
pub const MAX_WAVE_LANES: usize = 64;
pub const MAX_MIP_LEVELS: usize = 16;
pub const MAX_SAMPLE_SITES: usize = 32;

/// Page shift / size / mask for 2-level paged extended descriptor tables (`256` slots/page).
/// - Buffers: `256 × 16 B = 4 KiB` per page
/// - Images: `256 × 128 B = 32 KiB` per page
/// - Samplers: `256 × 64 B = 16 KiB` per page
pub const DESC_PAGE_SHIFT: usize = 8;
pub const DESC_PAGE_SIZE: usize = 1 << DESC_PAGE_SHIFT;
pub const DESC_PAGE_MASK: usize = DESC_PAGE_SIZE - 1;

/// Sentinel `DescriptorImageBinding.view_type` for `VkBufferView` texel buffers
/// (`VkImageViewType` uses 0..=6).
pub const VIEW_TYPE_BUFFER: u8 = 7;

/// Resolved storage/uniform buffer binding inside a `DescriptorTable`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct DescriptorBufferBinding {
    pub ptr: *mut u8,
    pub size: u64,
}

impl DescriptorBufferBinding {
    pub const fn const_default() -> Self {
        Self {
            ptr: core::ptr::null_mut(),
            size: 0,
        }
    }
}

unsafe impl Send for DescriptorBufferBinding {}
unsafe impl Sync for DescriptorBufferBinding {}

/// Specialized per-format raw texel decode accessor (`*const u8 -> [f32; 4]`).
/// Indexed via `DescriptorImageBinding::fmt_codec_id` into the static `CODEC_TABLE`.
pub type TexelReadFn = unsafe fn(*const u8) -> [f32; 4];

/// Specialized per-format raw texel encode accessor (`*mut u8, [f32; 4]`).
/// Indexed via `DescriptorImageBinding::fmt_codec_id` into the static `CODEC_TABLE`.
pub type TexelWriteFn = unsafe fn(*mut u8, [f32; 4]);

/// `DescriptorImageBinding::layout_kind` values.
pub const IMG_LAYOUT_LINEAR: u8 = 0;
pub const IMG_LAYOUT_ETC2_EAC: u8 = 1;
pub const IMG_LAYOUT_ASTC_LDR: u8 = 2;
pub const IMG_LAYOUT_YCBCR_MULTIPLANE: u8 = 3;
pub const IMG_LAYOUT_YCBCR_PACKED422: u8 = 4;
pub const IMG_LAYOUT_BC: u8 = 5;

/// Bit 7 of `DescriptorImageBinding::chroma_flags`: marks a read-only uncached external texture
/// (`VM_IO` / `Normal-NC` / VRAM `dma-buf` / MTK GEM AHB) that should sample through the shared
/// 64 KiB 2D texture tile cache (`SharedCachePool`).
pub const IMG_CHROMA_UNCACHED_RO: u8 = 0x80;

/// Cache-Line-1 auxiliary payload for mipmapped images (`mip_count > 1`, `samples == 1`,
/// non-multiplane YCbCr). Relative mip 0 always has byte offset 0 (folded into `ptr`/`size`);
/// relative mips `1..16` are 64-byte-aligned offsets stored as `byte_offset >> 6` (covering up
/// to 256 GiB per array layer).
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct ImageMipsAux {
    pub mip_offsets_div64: [u32; MAX_MIP_LEVELS - 1],
    pub _pad: u32,
}

/// Cache-Line-1 auxiliary payload for multisampled images (`samples > 1`, always `mip_count == 1`).
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct ImageMsaaAux {
    pub sample_stride: u64,
    pub _pad: [u64; 7],
}

/// Cache-Line-1 auxiliary payload for multi-plane YCbCr images (`layout_kind == IMG_LAYOUT_YCBCR_MULTIPLANE`,
/// always `mip_count == 1` and `samples == 1`). Plane 0 uses the Cache-Line-0 `ptr`/`size`/`layer_stride`/
/// `mip0_stride`/`plane0_pixel_stride` fields; planes 1 and 2 live here.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct ImageYcbcrAux {
    pub plane_ptrs: [*mut u8; 2],
    pub plane_sizes: [u64; 2],
    pub plane_layer_strides: [u64; 2],
    pub plane_strides: [u32; 2],
    /// Pixel byte strides for planes 1 and 2 (`[Cb/UV, Cr]`); `0` uses format default.
    pub plane_pixel_strides: [u8; 2],
    pub _pad: [u8; 6],
}

/// Mutually exclusive 64-byte Cache Line 1 of [`DescriptorImageBinding`].
#[repr(C)]
#[derive(Copy, Clone)]
pub union ImageAuxData {
    pub raw: [u64; 8],
    pub mips: ImageMipsAux,
    pub msaa: ImageMsaaAux,
    pub ycbcr: ImageYcbcrAux,
}

/// Resolved sampled/storage image or texel buffer view descriptor inside a `DescriptorTable`
/// (128 bytes, pure POD, zero raw function pointers, zero cold-table heap pointers).
///
/// Layout invariants:
/// - **Cache Line 0 (bytes `0..64`)**: hot metadata touched by single-mip 2D textures, MSAA,
///   storage images, and texel buffers. `base_mip` is pre-folded into `ptr`/`size`/`width`/
///   `height`/`depth`/`mip0_stride` by `ImageState::to_descriptor_binding`, so relative mip 0
///   always has byte offset `0` and row pitch `mip0_stride`.
/// - **Cache Line 1 (bytes `64..128`)**: tagged union [`ImageAuxData`], mutually exclusive per
///   Vulkan spec (`mip_count > 1`, `samples > 1`, or `layout_kind == IMG_LAYOUT_YCBCR_MULTIPLANE`).
/// - All-zeros is a valid null descriptor (`ptr.is_null()`).
#[repr(C, align(16))]
#[derive(Copy, Clone)]
pub struct DescriptorImageBinding {
    // --- Cache Line 0 (64 bytes) ---
    pub ptr: *mut u8,
    pub size: u64,
    pub layer_stride: u64,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub format: u32,
    /// Row byte stride for relative mip 0 (preserves custom linear/AHB/swapchain/DRM pitches
    /// and texel buffer byte size). Relative mips `>= 1` use deterministic 64-byte-aligned pitch.
    pub mip0_stride: u32,
    pub base_layer: u16,
    pub layer_count: u16,
    /// View-relative base mip (`0` when folded into `ptr`/`width`/`height`/`depth`/`mip0_stride`).
    pub base_mip: u8,
    pub mip_count: u8,
    pub view_type: u8,
    /// Sample count (`1`, `2`, or `4`) for multisampled images (`sampler2DMS` / `image2DMS`).
    pub samples: u8,
    /// Bytes per pixel (linear) or bytes per compressed block (1..=16).
    pub bpp: u8,
    /// Compressed block width/height (`1` for uncompressed) and layout tag.
    pub block_w: u8,
    pub block_h: u8,
    pub layout_kind: u8,
    /// `VkComponentSwizzle` per channel `[r, g, b, a]` (0 = IDENTITY).
    pub swizzle: [u8; 4],
    /// `VkImageAspectFlags` (bits `0..7`: COLOR/DEPTH/STENCIL/METADATA/PLANE_0..2).
    pub aspect_mask: u8,
    /// Multi-plane YCbCr flags: bit 0 = subsampled X, bit 1 = subsampled Y, bits 2..4 = plane_count,
    /// bit 7 = `IMG_CHROMA_UNCACHED_RO`.
    pub chroma_flags: u8,
    /// Plane 0 pixel byte stride (`0` uses format `bpp`).
    pub plane0_pixel_stride: u8,
    /// Static `CODEC_TABLE` index (`0` = resolve lazily from `(format, aspect_mask)`,
    /// `1` = unsupported, `2..` = pre-resolved const-generic texel read/write codec).
    pub fmt_codec_id: u8,
    // --- Cache Line 1 (64 bytes) ---
    pub aux: ImageAuxData,
}

impl DescriptorImageBinding {
    /// All-zero null image descriptor (`ptr == null`), suitable for static `EMPTY_IMG_PAGE`.
    pub const fn const_null() -> Self {
        Self {
            ptr: core::ptr::null_mut(),
            size: 0,
            layer_stride: 0,
            width: 0,
            height: 0,
            depth: 0,
            format: 0,
            mip0_stride: 0,
            base_layer: 0,
            layer_count: 0,
            base_mip: 0,
            mip_count: 0,
            view_type: 0,
            samples: 0,
            bpp: 0,
            block_w: 0,
            block_h: 0,
            layout_kind: IMG_LAYOUT_LINEAR,
            swizzle: [0; 4],
            aspect_mask: 0,
            chroma_flags: 0,
            plane0_pixel_stride: 0,
            fmt_codec_id: 0,
            aux: ImageAuxData { raw: [0; 8] },
        }
    }

    /// Byte offset of relative mip `rel_mip` (`0..mip_count`) within an array layer.
    /// Relative mip `0` is always at offset `0` (any view `base_mip` or explicit DRM offset is
    /// pre-folded into `ptr`/`size`).
    #[inline(always)]
    pub const fn mip_offset(&self, rel_mip: u32) -> u64 {
        if rel_mip == 0
            || self.mip_count <= 1
            || self.samples > 1
            || self.layout_kind == IMG_LAYOUT_YCBCR_MULTIPLANE
        {
            0
        } else {
            let idx = (rel_mip - 1) as usize;
            if idx < MAX_MIP_LEVELS - 1 {
                // SAFETY: `aux` is pure POD and we verified the mip-chain variant is active.
                (unsafe { self.aux.mips.mip_offsets_div64[idx] } as u64) << 6
            } else {
                0
            }
        }
    }

    /// Store the 64-byte-aligned byte offset of relative mip `rel_mip` (`1..MAX_MIP_LEVELS`).
    #[inline(always)]
    pub fn set_mip_offset(&mut self, rel_mip: u32, byte_off: u64) {
        if rel_mip == 0 {
            debug_assert_eq!(byte_off, 0, "relative mip 0 offset must be folded into ptr");
            return;
        }
        let idx = (rel_mip - 1) as usize;
        if idx < MAX_MIP_LEVELS - 1 {
            debug_assert_eq!(
                byte_off & 63,
                0,
                "mip offset for rel_mip >= 1 must be 64-byte aligned"
            );
            // SAFETY: writing POD u32 inside union `aux.mips`.
            unsafe {
                self.aux.mips.mip_offsets_div64[idx] = (byte_off >> 6).min(u32::MAX as u64) as u32;
            }
        }
    }

    /// Row byte stride of relative mip `rel_mip`.
    /// Relative mip `0` returns `self.mip0_stride` directly; relative mips `>= 1` compute the
    /// canonical 64-byte-aligned stride matching `ImageState::new`.
    #[inline(always)]
    pub const fn mip_stride(&self, rel_mip: u32) -> u32 {
        if rel_mip == 0 {
            self.mip0_stride
        } else {
            let mw = if rel_mip >= 32 {
                1
            } else {
                let s = self.width >> rel_mip;
                if s == 0 {
                    1
                } else {
                    s
                }
            };
            let bw = if self.block_w == 0 {
                1u32
            } else {
                self.block_w as u32
            };
            let bx = mw.div_ceil(bw) as u64;
            let bpp = if self.bpp == 0 { 1u64 } else { self.bpp as u64 };
            let s64 = (bx.saturating_mul(bpp).saturating_add(63)) & !63;
            let s64 = if s64 < 64 { 64 } else { s64 };
            if s64 > u32::MAX as u64 {
                u32::MAX
            } else {
                s64 as u32
            }
        }
    }

    /// Byte stride between adjacent MSAA sample planes (`0` when `samples <= 1`).
    #[inline(always)]
    pub const fn sample_stride(&self) -> u64 {
        if self.samples > 1 {
            // SAFETY: `aux` is pure POD and `samples > 1` selects the MSAA variant.
            unsafe { self.aux.msaa.sample_stride }
        } else {
            0
        }
    }

    /// Set the MSAA sample plane stride (only valid when `samples > 1`).
    #[inline(always)]
    pub fn set_sample_stride(&mut self, stride: u64) {
        self.aux = ImageAuxData {
            msaa: ImageMsaaAux {
                sample_stride: stride,
                _pad: [0; 7],
            },
        };
    }

    /// Extra plane base pointer (`idx = 0` -> plane 1, `idx = 1` -> plane 2) for multi-plane YCbCr.
    #[inline(always)]
    pub const fn plane_ptr(&self, idx: usize) -> *mut u8 {
        if self.layout_kind == IMG_LAYOUT_YCBCR_MULTIPLANE && idx < 2 {
            unsafe { self.aux.ycbcr.plane_ptrs[idx] }
        } else {
            core::ptr::null_mut()
        }
    }

    /// Extra plane byte capacity (`idx = 0` -> plane 1, `idx = 1` -> plane 2) for multi-plane YCbCr.
    #[inline(always)]
    pub const fn plane_size(&self, idx: usize) -> u64 {
        if self.layout_kind == IMG_LAYOUT_YCBCR_MULTIPLANE && idx < 2 {
            unsafe { self.aux.ycbcr.plane_sizes[idx] }
        } else {
            0
        }
    }

    /// Extra plane layer byte stride (`idx = 0` -> plane 1, `idx = 1` -> plane 2).
    #[inline(always)]
    pub const fn plane_layer_stride(&self, idx: usize) -> u64 {
        if self.layout_kind == IMG_LAYOUT_YCBCR_MULTIPLANE && idx < 2 {
            unsafe { self.aux.ycbcr.plane_layer_strides[idx] }
        } else {
            0
        }
    }

    /// Extra plane row byte stride (`idx = 0` -> plane 1, `idx = 1` -> plane 2).
    #[inline(always)]
    pub const fn plane_stride(&self, idx: usize) -> u32 {
        if self.layout_kind == IMG_LAYOUT_YCBCR_MULTIPLANE && idx < 2 {
            unsafe { self.aux.ycbcr.plane_strides[idx] }
        } else {
            0
        }
    }

    /// Per-plane pixel byte stride (`plane = 0` -> Y/plane 0, `1` -> Cb/UV, `2` -> Cr).
    #[inline(always)]
    pub const fn plane_pixel_stride(&self, plane: usize) -> u8 {
        match plane {
            0 => self.plane0_pixel_stride,
            1 | 2 if self.layout_kind == IMG_LAYOUT_YCBCR_MULTIPLANE => unsafe {
                self.aux.ycbcr.plane_pixel_strides[plane - 1]
            },
            _ => 0,
        }
    }

    /// Populate Cache Line 1 with multi-plane YCbCr plane descriptors (and `plane0_pixel_stride`).
    #[inline(always)]
    pub fn set_ycbcr_planes(
        &mut self,
        plane_ptrs: [*mut u8; 2],
        plane_sizes: [u64; 2],
        plane_layer_strides: [u64; 2],
        plane_strides: [u32; 2],
        plane_pixel_strides: [u8; 3],
    ) {
        self.plane0_pixel_stride = plane_pixel_strides[0];
        self.aux = ImageAuxData {
            ycbcr: ImageYcbcrAux {
                plane_ptrs,
                plane_sizes,
                plane_layer_strides,
                plane_strides,
                plane_pixel_strides: [plane_pixel_strides[1], plane_pixel_strides[2]],
                _pad: [0; 6],
            },
        };
    }

    /// Null out extra plane `idx` (`0` = plane 1, `1` = plane 2) when freeing backing memory.
    #[inline(always)]
    pub fn scrub_ycbcr_plane(&mut self, idx: usize) {
        if self.layout_kind == IMG_LAYOUT_YCBCR_MULTIPLANE && idx < 2 {
            unsafe {
                self.aux.ycbcr.plane_ptrs[idx] = core::ptr::null_mut();
                self.aux.ycbcr.plane_sizes[idx] = 0;
            }
        }
    }
}

impl core::fmt::Debug for DescriptorImageBinding {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("DescriptorImageBinding")
            .field("ptr", &self.ptr)
            .field("size", &self.size)
            .field("width", &self.width)
            .field("height", &self.height)
            .field("depth", &self.depth)
            .field("format", &self.format)
            .field("mip0_stride", &self.mip0_stride)
            .field("base_layer", &self.base_layer)
            .field("layer_count", &self.layer_count)
            .field("base_mip", &self.base_mip)
            .field("mip_count", &self.mip_count)
            .field("view_type", &self.view_type)
            .field("samples", &self.samples)
            .field("bpp", &self.bpp)
            .field("layout_kind", &self.layout_kind)
            .field("fmt_codec_id", &self.fmt_codec_id)
            .finish()
    }
}

impl Default for DescriptorImageBinding {
    fn default() -> Self {
        Self {
            ptr: core::ptr::null_mut(),
            size: 0,
            layer_stride: 0,
            width: 0,
            height: 0,
            depth: 1,
            format: 0,
            mip0_stride: 0,
            base_layer: 0,
            layer_count: 1,
            base_mip: 0,
            mip_count: 1,
            view_type: 1, // VK_IMAGE_VIEW_TYPE_2D
            samples: 1,
            bpp: 4,
            block_w: 1,
            block_h: 1,
            layout_kind: IMG_LAYOUT_LINEAR,
            swizzle: [0; 4],
            aspect_mask: 0,
            chroma_flags: 0,
            plane0_pixel_stride: 0,
            fmt_codec_id: 0,
            aux: ImageAuxData { raw: [0; 8] },
        }
    }
}

unsafe impl Send for DescriptorImageBinding {}
unsafe impl Sync for DescriptorImageBinding {}

/// Resolved `VkSampler` parameters inside a `DescriptorTable` (64 bytes, 1 cache line, pure POD,
/// zero pointers).
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug)]
pub struct DescriptorSamplerBinding {
    pub mip_lod_bias: f32,
    pub min_lod: f32,
    pub max_lod: f32,
    pub max_anisotropy: f32,
    /// Raw 32-bit components from `VkSamplerCustomBorderColorCreateInfoEXT::customBorderColor`.
    pub custom_border: [u32; 4],
    pub border_color: u32,
    pub mag_filter: u8,
    pub min_filter: u8,
    pub mipmap_mode: u8,
    pub address_u: u8,
    pub address_v: u8,
    pub address_w: u8,
    pub unnormalized: u8,
    pub compare_enable: u8,
    pub compare_op: u8,
    pub anisotropy_enable: u8,
    /// `VkSamplerYcbcrConversion` parameters (`ycbcr_enable == 0` when unused).
    pub ycbcr_enable: u8,
    pub ycbcr_model: u8,
    pub ycbcr_range: u8,
    pub ycbcr_x_chroma_offset: u8,
    pub ycbcr_y_chroma_offset: u8,
    pub ycbcr_chroma_filter: u8,
    pub ycbcr_force_explicit: u8,
    /// Non-zero when `VkSamplerBorderColorComponentMappingCreateInfoEXT` was provided.
    pub border_swizzle_enable: u8,
    pub _pad0: [u8; 2],
    pub ycbcr_components: [u8; 4],
    /// Component mapping from `VkSamplerBorderColorComponentMappingCreateInfoEXT`.
    pub border_swizzle: [u8; 4],
}

impl DescriptorSamplerBinding {
    pub const fn const_default() -> Self {
        Self {
            mip_lod_bias: 0.0,
            min_lod: 0.0,
            max_lod: 1000.0,
            max_anisotropy: 1.0,
            custom_border: [0; 4],
            border_color: 0,
            mag_filter: 0,
            min_filter: 0,
            mipmap_mode: 0,
            address_u: 0,
            address_v: 0,
            address_w: 0,
            unnormalized: 0,
            compare_enable: 0,
            compare_op: 0,
            anisotropy_enable: 0,
            ycbcr_enable: 0,
            ycbcr_model: 0,
            ycbcr_range: 0,
            ycbcr_x_chroma_offset: 0,
            ycbcr_y_chroma_offset: 0,
            ycbcr_chroma_filter: 0,
            ycbcr_force_explicit: 0,
            border_swizzle_enable: 0,
            _pad0: [0; 2],
            ycbcr_components: [0; 4],
            border_swizzle: [0; 4],
        }
    }
}

impl Default for DescriptorSamplerBinding {
    fn default() -> Self {
        Self::const_default()
    }
}

const _: () = {
    assert!(core::mem::size_of::<DescriptorBufferBinding>() == 16);
    assert!(core::mem::size_of::<ImageMipsAux>() == 64);
    assert!(core::mem::size_of::<ImageMsaaAux>() == 64);
    assert!(core::mem::size_of::<ImageYcbcrAux>() == 64);
    assert!(core::mem::size_of::<ImageAuxData>() == 64);
    assert!(core::mem::size_of::<DescriptorImageBinding>() == 128);
    assert!(core::mem::align_of::<DescriptorImageBinding>() == 16);
    assert!(core::mem::offset_of!(DescriptorImageBinding, aux) == 64);
    assert!(core::mem::size_of::<DescriptorSamplerBinding>() == 64);
    assert!(core::mem::align_of::<DescriptorSamplerBinding>() == 16);
};

/// 64-lane (entire 8×8 wave) SoA texture request and in-place response buffer.
///
/// Callers populate `data[0..4]` with input coordinates for active 2×2 quad strips:
/// - `data[0][0..64]`: `u` (or cube `rx`)
/// - `data[1][0..64]`: `v` (or cube `ry`, or `layer` for `1DArray`)
/// - `data[2][0..64]`: `w` / `layer` / cube `rz` (when `ARRAYED | DIM_3D | DIM_CUBE`)
/// - `data[3][0..64]`: per-lane `lod` / `bias` / `dref` (when per-lane extra is present)
///
/// The single-argument wave sampler overwrites `data[0..4]` in place with SoA `[R, G, B, A]` f32.
#[repr(C, align(16))]
pub struct TexWaveRequest {
    pub img: *const DescriptorImageBinding,
    pub samp: *const DescriptorSamplerBinding,
    pub lane_count: u32,
    pub flags: u32,
    pub lod_offset: f32,
    pub active_quad_mask: u16,
    pub _pad0: u16,
    pub _pad: [u32; 8],
    pub data: [[f32; MAX_WAVE_LANES]; 4],
}

const _: () = {
    assert!(core::mem::align_of::<TexWaveRequest>() == 16);
    assert!(core::mem::offset_of!(TexWaveRequest, data) == 64);
    assert!(core::mem::size_of::<TexWaveRequest>() == 64 + MAX_WAVE_LANES * 4 * 4);
};

/// Single-argument ABI for wave-batched texture sampling (`rdi = req`).
pub type WaveSampleFn = unsafe extern "C" fn(req: *mut TexWaveRequest);

/// Uniform ABI for every compiled specialized 4-lane (2×2 quad) texture sampler helper.
pub type SpecializedSampleFn = unsafe extern "C" fn(
    desc: *const DescriptorTable,
    img_sb: u32,
    samp_sb: u32,
    u4: *const f32,
    v4: *const f32,
    extra4: *const f32,
    flags: u32,
    out_rgba4: *mut f32,
);

/// Default fallback matching `SpecializedSampleFn` (used for uninitialized slots or
/// complex/exotic mip+dref+sRGB formats until lowered inline).
pub unsafe extern "C" fn fallback_specialized_sample(
    desc: *const DescriptorTable,
    img_sb: u32,
    samp_sb: u32,
    u4: *const f32,
    v4: *const f32,
    extra4: *const f32,
    flags: u32,
    out_rgba4: *mut f32,
) {
    crate::texture::vrooom_sample_2d_quad(desc, img_sb, samp_sb, u4, v4, extra4, flags, out_rgba4);
}

/// `Sync`-safe transparent pointer wrapper for static empty page directories.
#[repr(transparent)]
pub struct SyncPtr<T>(pub *const T);
unsafe impl<T> Sync for SyncPtr<T> {}

/// Shared immutable 256-slot empty buffer page (4 KiB, all-zero `.bss`) for branchless
/// 2-level paged descriptor lookup on unwritten pages.
pub static EMPTY_BUF_PAGE: [DescriptorBufferBinding; DESC_PAGE_SIZE] =
    [DescriptorBufferBinding::const_default(); DESC_PAGE_SIZE];
/// Shared immutable 256-slot empty image page (32 KiB, all-zero `.bss`) for branchless
/// 2-level paged descriptor lookup on unwritten pages.
pub static EMPTY_IMG_PAGE: [DescriptorImageBinding; DESC_PAGE_SIZE] =
    [DescriptorImageBinding::const_null(); DESC_PAGE_SIZE];
/// Shared immutable 256-slot default sampler page (16 KiB) for branchless 2-level paged
/// descriptor lookup on unwritten pages.
pub static EMPTY_SAMP_PAGE: [DescriptorSamplerBinding; DESC_PAGE_SIZE] =
    [DescriptorSamplerBinding::const_default(); DESC_PAGE_SIZE];

/// Single-entry dummy directories pointing to [`EMPTY_BUF_PAGE`] / [`EMPTY_IMG_PAGE`] /
/// [`EMPTY_SAMP_PAGE`] so Cranelift JIT can execute branchless `select(has_ext, dir, empty_dir)`
/// without null-pointer dereference traps.
pub static EMPTY_BUF_DIR: [SyncPtr<DescriptorBufferBinding>; 1] =
    [SyncPtr(EMPTY_BUF_PAGE.as_ptr())];
pub static EMPTY_IMG_DIR: [SyncPtr<DescriptorImageBinding>; 1] = [SyncPtr(EMPTY_IMG_PAGE.as_ptr())];
pub static EMPTY_SAMP_DIR: [SyncPtr<DescriptorSamplerBinding>; 1] =
    [SyncPtr(EMPTY_SAMP_PAGE.as_ptr())];

#[inline(always)]
pub fn empty_buf_dir_ptr() -> *const *const DescriptorBufferBinding {
    EMPTY_BUF_DIR.as_ptr() as *const *const DescriptorBufferBinding
}

#[inline(always)]
pub fn empty_img_dir_ptr() -> *const *const DescriptorImageBinding {
    EMPTY_IMG_DIR.as_ptr() as *const *const DescriptorImageBinding
}

#[inline(always)]
pub fn empty_samp_dir_ptr() -> *const *const DescriptorSamplerBinding {
    EMPTY_SAMP_DIR.as_ptr() as *const *const DescriptorSamplerBinding
}

/// Out-of-line 2-level paged extended descriptor tables for descriptor sets exceeding
/// `MAX_BINDINGS_PER_SET` slots (`VK_EXT_descriptor_indexing`, runtime / variable arrays).
///
/// When `*_dir` is null, the inline `[...; MAX_BINDINGS_PER_SET]` array on [`DescriptorTable`]
/// is used directly with zero extra indirection. When non-null, every entry in
/// `0..ceil(*_len / DESC_PAGE_SIZE)` is guaranteed non-null (unallocated pages point to
/// `EMPTY_*_PAGE`), enabling 100% branchless, LICM-hoistable JIT lookup.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct DescriptorSetExt {
    pub buffers_dir: *const *const DescriptorBufferBinding,
    /// Optional O(1) dynamic-offset override for Page 0 (`slots 0..256`).
    /// When non-null, buffer lookups with `page == 0` read from `buffers_page0` instead of
    /// `buffers_dir[0]`, avoiding cloning multi-megabyte buffer arrays on dynamic-offset binds.
    pub buffers_page0: *const DescriptorBufferBinding,
    pub images_dir: *const *const DescriptorImageBinding,
    pub samplers_dir: *const *const DescriptorSamplerBinding,
    pub buffers_len: u32,
    pub images_len: u32,
    pub samplers_len: u32,
    pub _pad: u32,
}

impl Default for DescriptorSetExt {
    fn default() -> Self {
        Self {
            buffers_dir: core::ptr::null(),
            buffers_page0: core::ptr::null(),
            images_dir: core::ptr::null(),
            samplers_dir: core::ptr::null(),
            buffers_len: 0,
            images_len: 0,
            samplers_len: 0,
            _pad: 0,
        }
    }
}

unsafe impl Send for DescriptorSetExt {}
unsafe impl Sync for DescriptorSetExt {}

/// `VK_EXT_descriptor_buffer` byte sizes and offset alignment (pure POD, shared with Phase 1 ABI).
pub const DB_OFFSET_ALIGNMENT: u64 = 16;
pub const DB_DESC_SIZE_AS: usize = 8;
pub const DB_DESC_SIZE_BUFFER: usize = 16;
pub const DB_DESC_SIZE_SAMPLER: usize = 64;
pub const DB_DESC_SIZE_IMAGE: usize = 128;
pub const DB_DESC_SIZE_COMBINED: usize = 192;

/// Bound descriptor buffer set range (`vkCmdSetDescriptorBufferOffsetsEXT`) for one set slot.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct DescriptorBufferSetBinding {
    pub base_ptr: *const u8,
    pub range_bytes: u64,
}

impl Default for DescriptorBufferSetBinding {
    fn default() -> Self {
        Self {
            base_ptr: core::ptr::null(),
            range_bytes: 0,
        }
    }
}

unsafe impl Send for DescriptorBufferSetBinding {}
unsafe impl Sync for DescriptorBufferSetBinding {}

/// Immutable snapshot of bound descriptor buffers, images, samplers, and pre-resolved
/// specialized texture sampler function pointers passed to shader waves.
#[repr(C, align(64))]
#[derive(Copy, Clone)]
pub struct DescriptorTable {
    pub buffers: [[DescriptorBufferBinding; MAX_BINDINGS_PER_SET]; MAX_DESCRIPTOR_SETS],
    pub images: [[DescriptorImageBinding; MAX_BINDINGS_PER_SET]; MAX_DESCRIPTOR_SETS],
    pub samplers: [[DescriptorSamplerBinding; MAX_BINDINGS_PER_SET]; MAX_DESCRIPTOR_SETS],
    /// Direct per-quad function pointers (`SpecializedSampleFn`) resolved once per draw/dispatch.
    pub site_fns: [usize; MAX_SAMPLE_SITES],
    /// Direct wave-batched single-arg function pointers (`WaveSampleFn`) resolved once per draw.
    pub site_wave_fns: [usize; MAX_SAMPLE_SITES],
    /// Optional out-of-line 2-level paged extended descriptor tables for large sets.
    pub set_ext: [DescriptorSetExt; MAX_DESCRIPTOR_SETS],
    /// `VK_EXT_descriptor_buffer` per-set `(base_ptr, range_bytes)` bindings.
    pub db_sets: [DescriptorBufferSetBinding; MAX_DESCRIPTOR_SETS],
    /// `VK_EXT_descriptor_buffer` driver-owned immutable/embedded sampler arrays per set.
    pub db_embedded_samplers: [*const DescriptorSamplerBinding; MAX_DESCRIPTOR_SETS],
    pub db_embedded_sampler_lens: [u32; MAX_DESCRIPTOR_SETS],
}

impl DescriptorTable {
    /// Resolve buffer binding `(set, binding)` honoring 2-level paged `set_ext` and Page-0
    /// dynamic-offset overrides.
    #[inline(always)]
    pub fn lookup_buffer(&self, set: usize, binding: usize) -> Option<&DescriptorBufferBinding> {
        if set >= MAX_DESCRIPTOR_SETS {
            return None;
        }
        let ext = &self.set_ext[set];
        if ext.buffers_dir.is_null() {
            self.buffers[set].get(binding)
        } else if binding < ext.buffers_len as usize {
            let page_idx = binding >> DESC_PAGE_SHIFT;
            let slot = binding & DESC_PAGE_MASK;
            let page_ptr = if page_idx == 0 && !ext.buffers_page0.is_null() {
                ext.buffers_page0
            } else {
                // SAFETY: `page_idx < ceil(buffers_len / DESC_PAGE_SIZE)` and every dir entry is valid.
                unsafe { *ext.buffers_dir.add(page_idx) }
            };
            Some(unsafe { &*page_ptr.add(slot) })
        } else {
            None
        }
    }

    /// Resolve image binding `(set, binding)` honoring 2-level paged `set_ext`.
    #[inline(always)]
    pub fn lookup_image(&self, set: usize, binding: usize) -> Option<&DescriptorImageBinding> {
        if set >= MAX_DESCRIPTOR_SETS {
            return None;
        }
        let ext = &self.set_ext[set];
        if ext.images_dir.is_null() {
            self.images[set].get(binding)
        } else if binding < ext.images_len as usize {
            let page_idx = binding >> DESC_PAGE_SHIFT;
            let slot = binding & DESC_PAGE_MASK;
            let page_ptr = unsafe { *ext.images_dir.add(page_idx) };
            Some(unsafe { &*page_ptr.add(slot) })
        } else {
            None
        }
    }

    /// Resolve sampler binding `(set, binding)` honoring 2-level paged `set_ext`.
    #[inline(always)]
    pub fn lookup_sampler(&self, set: usize, binding: usize) -> Option<&DescriptorSamplerBinding> {
        if set >= MAX_DESCRIPTOR_SETS {
            return None;
        }
        let ext = &self.set_ext[set];
        if ext.samplers_dir.is_null() {
            self.samplers[set].get(binding)
        } else if binding < ext.samplers_len as usize {
            let page_idx = binding >> DESC_PAGE_SHIFT;
            let slot = binding & DESC_PAGE_MASK;
            let page_ptr = unsafe { *ext.samplers_dir.add(page_idx) };
            Some(unsafe { &*page_ptr.add(slot) })
        } else {
            None
        }
    }
}

impl Default for DescriptorTable {
    fn default() -> Self {
        Self {
            buffers: [[DescriptorBufferBinding::default(); MAX_BINDINGS_PER_SET];
                MAX_DESCRIPTOR_SETS],
            images: [[DescriptorImageBinding::default(); MAX_BINDINGS_PER_SET];
                MAX_DESCRIPTOR_SETS],
            samplers: [[DescriptorSamplerBinding::default(); MAX_BINDINGS_PER_SET];
                MAX_DESCRIPTOR_SETS],
            site_fns: [fallback_specialized_sample as *const () as usize; MAX_SAMPLE_SITES],
            site_wave_fns: [crate::texture::vrooom_sample_wave_fallback as *const () as usize;
                MAX_SAMPLE_SITES],
            set_ext: [DescriptorSetExt::default(); MAX_DESCRIPTOR_SETS],
            db_sets: [DescriptorBufferSetBinding::default(); MAX_DESCRIPTOR_SETS],
            db_embedded_samplers: [core::ptr::null(); MAX_DESCRIPTOR_SETS],
            db_embedded_sampler_lens: [0; MAX_DESCRIPTOR_SETS],
        }
    }
}

unsafe impl Send for DescriptorTable {}
unsafe impl Sync for DescriptorTable {}
