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

//! Vulkan graphics object states (`ImageState`, `RenderPassState`, `GraphicsPipelineState`,
//! `GraphicsDrawState`, geometry/transfer batch parameters).

use super::*;

/// 64-byte aligned fixed-size float scratch array (zero heap alloc).
#[repr(C, align(64))]
pub struct AlignedF32<const N: usize>(pub [f32; N]);

/// 64-byte aligned fixed-size i32 scratch array (zero heap alloc).
#[repr(C, align(64))]
pub struct AlignedI32<const N: usize>(pub [i32; N]);

/// 64-byte aligned fixed-size u32 scratch array (zero heap alloc).
#[repr(C, align(64))]
pub struct AlignedU32<const N: usize>(pub [u32; N]);

/// Maximum simultaneous viewports / scissors (`limits.maxViewports`).
pub const MAX_VIEWPORTS: usize = 16;

// ============================================================================
// Vulkan Graphics Object States
// ============================================================================

#[derive(Copy, Clone)]
pub struct ImageState {
    pub image_type: sys::VkImageType,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub mip_levels: u32,
    pub array_layers: u32,
    pub samples: u32,
    pub sample_stride: u64,
    pub format: sys::VkFormat,
    pub bpp: u32,
    pub block_w: u8,
    pub block_h: u8,
    pub layout_kind: u8,
    pub plane_count: u8,
    pub chroma_div_x: u8,
    pub chroma_div_y: u8,
    pub is_disjoint: bool,
    pub layer_stride: u64,
    pub mip_offsets: [u64; MAX_MIP_LEVELS],
    pub mip_strides: [u32; MAX_MIP_LEVELS],
    pub alloc_size: u64,
    #[allow(dead_code)]
    pub usage: sys::VkImageUsageFlags,
    pub protected: bool,
    pub bound_ptr: *mut u8,
    pub bound_size: u64,
    pub plane_bpps: [u8; 3],
    pub plane_strides: [u32; 3],
    pub plane_pixel_strides: [u32; 3],
    pub plane_layer_strides: [u64; 3],
    pub plane_offsets: [u64; 3],
    pub plane_alloc_sizes: [u64; 3],
    pub plane_ptrs: [*mut u8; 3],
    pub plane_sizes: [u64; 3],
    /// Per-plane bound `VkDeviceMemory` handles for disjoint multi-plane DMA-BUF sync.
    pub plane_mems: [Option<GenHandle>; 3],
    /// Non-zero Android external format ID from `VkExternalFormatANDROID` (e.g. `Y8Cb8Cr8_420`).
    pub external_format: u64,
    /// Owned `DeviceMemoryState` slot for `VK_ANDROID_native_buffer` swapchain images, freed on `vkDestroyImage`.
    pub native_buffer_mem: Option<GenHandle>,
    /// Underlying `dma-buf` FD (borrowed from bound `DeviceMemoryState`) for non-coherent ARM64 cache sync.
    /// Backing `VkDeviceMemory` handle (generation-checked so dma-buf sync never touches a
    /// stale or recycled FD after `vkFreeMemory`).
    pub bound_mem: Option<GenHandle>,
    /// True when backed by an uncached external surface (`AHardwareBuffer`, `VK_ANDROID_native_buffer`,
    /// or imported `dma-buf`) whose mmap is `VM_IO` / `Normal-NC` and benefits from the 64 KiB RO texture cache.
    pub is_uncached_external: bool,
}

unsafe impl Send for ImageState {}
unsafe impl Sync for ImageState {}

/// Texel or compressed-block size in bytes for `fmt` (used for both `ImageState` layout and
/// `vkCreateImageView` format-compatibility validation).
#[inline]
pub fn vk_format_block_bytes(fmt: sys::VkFormat) -> u32 {
    let fmt_u32 = fmt as u32;
    if etc2::is_etc2_eac_format(fmt_u32) {
        etc2::etc2_eac_block_bytes(fmt_u32)
    } else if astc::astc_ldr_info(fmt_u32).is_some() {
        16
    } else if bc::is_bc_format(fmt_u32) {
        bc::bc_block_bytes(fmt_u32)
    } else if ycbcr::is_supported_ycbcr_format(fmt_u32) {
        4
    } else {
        depth_stencil_bpp(fmt)
            .or_else(|| format_info(fmt).map(|f| f.block_size.max(1) as u32))
            .unwrap_or(4)
    }
}

/// Returns `(block_w, block_h, layout_kind, block_bytes)` for `fmt`.
/// Single source of truth for both `ImageState` layout and `vkCreateImageView`
/// format-compatibility validation.
#[inline]
pub fn vk_format_layout_and_block(fmt: sys::VkFormat) -> (u8, u8, u8, u32) {
    let fmt_u32 = fmt as u32;
    let is_p010 = fmt == sys::VK_FORMAT_G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16;
    if is_p010
        || (ycbcr::is_supported_ycbcr_format(fmt_u32) && ycbcr::ycbcr_plane_count(fmt_u32) > 1)
    {
        (1, 1, IMG_LAYOUT_YCBCR_MULTIPLANE, 4)
    } else if etc2::is_etc2_eac_format(fmt_u32) {
        (
            4,
            4,
            IMG_LAYOUT_ETC2_EAC,
            etc2::etc2_eac_block_bytes(fmt_u32),
        )
    } else if let Some((bw, bh, _)) = astc::astc_ldr_info(fmt_u32) {
        (bw as u8, bh as u8, IMG_LAYOUT_ASTC_LDR, 16)
    } else if bc::is_bc_format(fmt_u32) {
        (4, 4, IMG_LAYOUT_BC, bc::bc_block_bytes(fmt_u32))
    } else if ycbcr::is_supported_ycbcr_format(fmt_u32) {
        (2, 1, IMG_LAYOUT_YCBCR_PACKED422, 4)
    } else {
        (1, 1, IMG_LAYOUT_LINEAR, vk_format_block_bytes(fmt))
    }
}

impl ImageState {
    #[inline]
    pub fn mip_dim(base: u32, mip: u32) -> u32 {
        (base >> mip).max(1)
    }

    #[inline]
    pub fn plane_index_from_aspect(aspect_mask: u32) -> Option<usize> {
        if (aspect_mask & sys::VK_IMAGE_ASPECT_PLANE_0_BIT) != 0 {
            Some(0)
        } else if (aspect_mask & sys::VK_IMAGE_ASPECT_PLANE_1_BIT) != 0 {
            Some(1)
        } else if (aspect_mask & sys::VK_IMAGE_ASPECT_PLANE_2_BIT) != 0 {
            Some(2)
        } else {
            None
        }
    }

    /// Maps either a Vulkan YCbCr plane aspect (`PLANE_{0,1,2}_BIT`) or a DRM format modifier
    /// memory-plane aspect (`MEMORY_PLANE_{0,1,2}_BIT_EXT`) to plane index `0..=2`.
    /// Used by subresource layout, memory requirements, and disjoint bind entrypoints.
    #[inline]
    pub fn memory_plane_index_from_aspect(aspect_mask: u32) -> Option<usize> {
        if let Some(p) = Self::plane_index_from_aspect(aspect_mask) {
            return Some(p);
        }
        if (aspect_mask & sys::VK_IMAGE_ASPECT_MEMORY_PLANE_0_BIT_EXT) != 0 {
            Some(0)
        } else if (aspect_mask & sys::VK_IMAGE_ASPECT_MEMORY_PLANE_1_BIT_EXT) != 0 {
            Some(1)
        } else if (aspect_mask & sys::VK_IMAGE_ASPECT_MEMORY_PLANE_2_BIT_EXT) != 0 {
            Some(2)
        } else {
            None
        }
    }

    /// Collects all unique bound `VkDeviceMemory` handles (primary, native buffer, and disjoint
    /// per-plane bindings) so `DMA_BUF_IOCTL_SYNC` covers every plane without duplicate ioctls.
    #[cfg_attr(not(target_os = "android"), allow(dead_code))]
    pub fn unique_bound_mems(&self) -> [Option<GenHandle>; 5] {
        let mut out = [None; 5];
        let mut len = 0usize;
        let candidates = [
            self.bound_mem,
            self.native_buffer_mem,
            self.plane_mems[0],
            self.plane_mems[1],
            self.plane_mems[2],
        ];
        for cand in candidates.into_iter().flatten() {
            if !out[..len].contains(&Some(cand)) {
                out[len] = Some(cand);
                len += 1;
            }
        }
        out
    }

    #[inline]
    pub fn plane_dims(&self, plane: usize) -> (u32, u32) {
        if plane == 0 {
            (self.width, self.height)
        } else {
            (
                self.width.div_ceil(self.chroma_div_x.max(1) as u32),
                self.height.div_ceil(self.chroma_div_y.max(1) as u32),
            )
        }
    }

    pub fn new(info: &sys::VkImageCreateInfo) -> Self {
        let width = info.extent.width.max(1);
        let height = info.extent.height.max(1);
        let depth = info.extent.depth.max(1);
        let mip_levels = info.mipLevels.clamp(1, MAX_MIP_LEVELS as u32);
        let array_layers = info.arrayLayers.max(1);
        let samples = info.samples.max(1);
        let fmt_u32 = info.format as u32;
        let is_disjoint = (info.flags & sys::VK_IMAGE_CREATE_DISJOINT_BIT) != 0;

        let mut mip_offsets = [0u64; MAX_MIP_LEVELS];
        let mut mip_strides = [0u32; MAX_MIP_LEVELS];
        let mut plane_bpps = [0u8; 3];
        let mut plane_strides = [0u32; 3];
        let mut plane_pixel_strides = [0u32; 3];
        let mut plane_layer_strides = [0u64; 3];
        let mut plane_offsets = [0u64; 3];
        let mut plane_alloc_sizes = [0u64; 3];

        // Multi-plane YCbCr formats (2 or 3 planes, mipLevels == 1), including P010.
        let is_p010 = info.format == sys::VK_FORMAT_G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16;
        if is_p010
            || (ycbcr::is_supported_ycbcr_format(fmt_u32) && ycbcr::ycbcr_plane_count(fmt_u32) > 1)
        {
            let plane_count = if is_p010 {
                2
            } else {
                ycbcr::ycbcr_plane_count(fmt_u32)
            };
            let (div_x, div_y) = if is_p010 {
                (2u8, 2u8)
            } else {
                ycbcr::ycbcr_chroma_div(fmt_u32)
            };
            let mut cur_off = 0u64;
            for p in 0..plane_count as usize {
                let (pw, ph) = if p == 0 {
                    (width, height)
                } else {
                    (width.div_ceil(div_x as u32), height.div_ceil(div_y as u32))
                };
                let pbpp: u32 = if is_p010 {
                    if p == 0 {
                        2
                    } else {
                        4
                    }
                } else if p == 1 && plane_count == 2 {
                    2
                } else {
                    1
                };
                let pstride64 =
                    (((pw as u64).saturating_mul(pbpp as u64).saturating_add(63)) & !63).max(64);
                let pstride = pstride64.min(u32::MAX as u64) as u32;
                let player_stride =
                    ((pstride64.saturating_mul(ph as u64).saturating_add(63)) & !63).max(64);
                let palloc = player_stride.saturating_mul(array_layers as u64);
                plane_bpps[p] = pbpp as u8;
                plane_strides[p] = pstride;
                plane_pixel_strides[p] = pbpp;
                plane_layer_strides[p] = player_stride;
                plane_offsets[p] = if is_disjoint { 0 } else { cur_off };
                plane_alloc_sizes[p] = palloc;
                cur_off = (cur_off.saturating_add(palloc).saturating_add(63)) & !63;
            }
            mip_strides[0] = plane_strides[0];
            return Self {
                image_type: info.imageType,
                width,
                height,
                depth,
                mip_levels: 1,
                array_layers,
                samples: 1,
                sample_stride: 0,
                format: info.format,
                bpp: if is_p010 { 2 } else { 1 },
                block_w: 1,
                block_h: 1,
                layout_kind: IMG_LAYOUT_YCBCR_MULTIPLANE,
                plane_count,
                chroma_div_x: div_x,
                chroma_div_y: div_y,
                is_disjoint,
                layer_stride: plane_layer_strides[0],
                mip_offsets,
                mip_strides,
                alloc_size: cur_off.max(64),
                usage: info.usage,
                protected: (info.flags & sys::VK_IMAGE_CREATE_PROTECTED_BIT) != 0,
                bound_ptr: core::ptr::null_mut(),
                bound_size: 0,
                plane_bpps,
                plane_strides,
                plane_pixel_strides,
                plane_layer_strides,
                plane_offsets,
                plane_alloc_sizes,
                plane_ptrs: [core::ptr::null_mut(); 3],
                plane_sizes: [0; 3],
                plane_mems: [None; 3],
                external_format: 0,
                native_buffer_mem: None,
                bound_mem: None,
                is_uncached_external: false,
            };
        }

        let (block_w, block_h, layout_kind, bpp, chroma_div_x, chroma_div_y) =
            if etc2::is_etc2_eac_format(fmt_u32) {
                (
                    4u8,
                    4u8,
                    IMG_LAYOUT_ETC2_EAC,
                    etc2::etc2_eac_block_bytes(fmt_u32),
                    1u8,
                    1u8,
                )
            } else if let Some((bw, bh, _)) = astc::astc_ldr_info(fmt_u32) {
                (bw as u8, bh as u8, IMG_LAYOUT_ASTC_LDR, 16u32, 1u8, 1u8)
            } else if bc::is_bc_format(fmt_u32) {
                (
                    4u8,
                    4u8,
                    IMG_LAYOUT_BC,
                    bc::bc_block_bytes(fmt_u32),
                    1u8,
                    1u8,
                )
            } else if ycbcr::is_supported_ycbcr_format(fmt_u32) {
                // Packed 422 (G8B8G8R8 / B8G8R8G8): 4 bytes per 2x1 texel block.
                (2u8, 1u8, IMG_LAYOUT_YCBCR_PACKED422, 4u32, 2u8, 1u8)
            } else {
                let bpp = vk_format_block_bytes(info.format);
                (1u8, 1u8, IMG_LAYOUT_LINEAR, bpp, 1u8, 1u8)
            };

        let bw = block_w as u32;
        let bh = block_h as u32;
        let mut cur_off = 0u64;
        for m in 0..mip_levels as usize {
            let mw = Self::mip_dim(width, m as u32);
            let mh = Self::mip_dim(height, m as u32);
            let md = Self::mip_dim(depth, m as u32);
            let bx = mw.div_ceil(bw) as u64;
            let by = mh.div_ceil(bh) as u64;
            let stride64 = ((bx.saturating_mul(bpp as u64).saturating_add(63)) & !63).max(64);
            let stride = stride64.min(u32::MAX as u64) as u32;
            mip_offsets[m] = cur_off;
            mip_strides[m] = stride;
            let level_bytes = stride64.saturating_mul(by).saturating_mul(md as u64);
            cur_off = (cur_off.saturating_add(level_bytes).saturating_add(63)) & !63;
        }
        let plane_bytes = cur_off.max(64);
        let (sample_stride, layer_stride) = if samples > 1 {
            (plane_bytes, plane_bytes.saturating_mul(samples as u64))
        } else {
            (0, plane_bytes)
        };
        let alloc_size = layer_stride.saturating_mul(array_layers as u64);
        Self {
            image_type: info.imageType,
            width,
            height,
            depth,
            mip_levels,
            array_layers,
            samples,
            sample_stride,
            format: info.format,
            bpp,
            block_w,
            block_h,
            layout_kind,
            plane_count: 1,
            chroma_div_x,
            chroma_div_y,
            is_disjoint,
            layer_stride,
            mip_offsets,
            mip_strides,
            alloc_size,
            usage: info.usage,
            protected: (info.flags & sys::VK_IMAGE_CREATE_PROTECTED_BIT) != 0,
            bound_ptr: core::ptr::null_mut(),
            bound_size: 0,
            plane_bpps,
            plane_strides,
            plane_pixel_strides,
            plane_layer_strides,
            plane_offsets,
            plane_alloc_sizes,
            plane_ptrs: [core::ptr::null_mut(); 3],
            plane_sizes: [0; 3],
            plane_mems: [None; 3],
            external_format: 0,
            native_buffer_mem: None,
            bound_mem: None,
            is_uncached_external: false,
        }
    }

    pub fn new_swapchain(
        width: u32,
        height: u32,
        format: sys::VkFormat,
        stride: u32,
        ptr: *mut u8,
        size: u64,
        usage: sys::VkImageUsageFlags,
    ) -> Self {
        let mut mip_offsets = [0u64; MAX_MIP_LEVELS];
        let bpp = format_info(format)
            .map(|f| f.block_size.max(1) as u32)
            .unwrap_or(4);
        let mut mip_strides = [0u32; MAX_MIP_LEVELS];
        mip_offsets[0] = 0;
        mip_strides[0] = stride;
        Self {
            image_type: sys::VK_IMAGE_TYPE_2D,
            width,
            height,
            depth: 1,
            mip_levels: 1,
            array_layers: 1,
            samples: 1,
            sample_stride: 0,
            format,
            bpp,
            block_w: 1,
            block_h: 1,
            layout_kind: IMG_LAYOUT_LINEAR,
            plane_count: 1,
            chroma_div_x: 1,
            chroma_div_y: 1,
            is_disjoint: false,
            layer_stride: size,
            mip_offsets,
            mip_strides,
            alloc_size: size,
            usage,
            protected: false,
            bound_ptr: ptr,
            bound_size: size,
            plane_bpps: [0; 3],
            plane_strides: [0; 3],
            plane_pixel_strides: [0; 3],
            plane_layer_strides: [0; 3],
            plane_offsets: [0; 3],
            plane_alloc_sizes: [0; 3],
            plane_ptrs: [core::ptr::null_mut(); 3],
            plane_sizes: [0; 3],
            plane_mems: [None; 3],
            external_format: 0,
            native_buffer_mem: None,
            bound_mem: None,
            is_uncached_external: false,
        }
    }

    pub fn subresource_layout_for(
        &self,
        mip: u32,
        layer: u32,
        aspect_mask: u32,
    ) -> sys::VkSubresourceLayout {
        let m = mip.min(self.mip_levels.saturating_sub(1));
        let l = layer.min(self.array_layers.saturating_sub(1));
        if self.plane_count > 1 {
            let p = Self::memory_plane_index_from_aspect(aspect_mask)
                .unwrap_or(0)
                .min((self.plane_count - 1) as usize);
            let (_, ph) = self.plane_dims(p);
            let stride = self.plane_strides[p] as u64;
            let base = self.plane_offsets[p];
            let off = base.saturating_add((l as u64).saturating_mul(self.plane_layer_strides[p]));
            let sz = stride.saturating_mul(ph as u64);
            return sys::VkSubresourceLayout {
                offset: off,
                size: sz,
                rowPitch: stride,
                arrayPitch: self.plane_layer_strides[p],
                depthPitch: sz,
            };
        }
        let stride = self.mip_stride(m) as u64;
        let mh = Self::mip_dim(self.height, m);
        let by = mh.div_ceil(self.block_h.max(1) as u32) as u64;
        let md = Self::mip_dim(self.depth, m) as u64;
        let depth_pitch = stride.saturating_mul(by);
        sys::VkSubresourceLayout {
            offset: self.subresource_offset(m, l),
            size: depth_pitch.saturating_mul(md),
            rowPitch: stride,
            arrayPitch: self.layer_stride,
            depthPitch: depth_pitch,
        }
    }

    #[inline]
    pub fn subresource_offset(&self, mip: u32, layer: u32) -> u64 {
        let m = (mip as usize).min(MAX_MIP_LEVELS - 1);
        (layer as u64)
            .saturating_mul(self.layer_stride)
            .saturating_add(self.mip_offsets[m])
    }

    #[inline]
    pub fn mip_stride(&self, mip: u32) -> u32 {
        self.mip_strides[(mip as usize).min(MAX_MIP_LEVELS - 1)]
    }

    /// True when viewing a block-compressed image (ASTC/ETC2/EAC) through an uncompressed
    /// texel-compatible format (`VK_IMAGE_CREATE_BLOCK_TEXEL_VIEW_COMPATIBLE_BIT`), where
    /// each texel of the view maps 1:1 to a compressed block in memory.
    #[inline]
    pub fn is_block_texel_view(&self, view_format: sys::VkFormat) -> bool {
        let fmt = if view_format != sys::VK_FORMAT_UNDEFINED {
            view_format
        } else {
            self.format
        } as u32;
        (self.layout_kind == IMG_LAYOUT_ASTC_LDR
            || self.layout_kind == IMG_LAYOUT_ETC2_EAC
            || self.layout_kind == IMG_LAYOUT_BC)
            && !etc2::is_etc2_eac_format(fmt)
            && !astc::is_astc_ldr_format(fmt)
            && !bc::is_bc_format(fmt)
    }

    #[allow(clippy::wrong_self_convention)]
    pub fn to_descriptor_binding(&self, view: &ImageViewState) -> DescriptorImageBinding {
        let fmt = if view.format != sys::VK_FORMAT_UNDEFINED {
            view.format
        } else {
            self.format
        };
        let fmt_u32 = fmt as u32;

        // Single-plane view of a multi-plane YCbCr image (e.g. R8/R8G8 storage or sampled view).
        if self.plane_count > 1 {
            if let Some(p) = Self::plane_index_from_aspect(view.aspect_mask) {
                let p = p.min((self.plane_count - 1) as usize);
                let (pw, ph) = self.plane_dims(p);
                let base_layer = view.base_layer.min(self.array_layers.saturating_sub(1));
                let rem_layers = self.array_layers.saturating_sub(base_layer).max(1);
                let layer_count = if view.layer_count == u32::MAX || view.layer_count == 0 {
                    rem_layers
                } else {
                    view.layer_count.min(rem_layers)
                };
                let aspect_u8 = view.aspect_mask as u8;
                return DescriptorImageBinding {
                    ptr: self.plane_ptrs[p],
                    size: self.plane_sizes[p],
                    layer_stride: self.plane_layer_strides[p],
                    width: pw,
                    height: ph,
                    depth: 1,
                    format: fmt_u32,
                    mip0_stride: self.plane_strides[p],
                    base_layer: base_layer.min(u16::MAX as u32) as u16,
                    layer_count: layer_count.min(u16::MAX as u32) as u16,
                    base_mip: 0,
                    mip_count: 1,
                    view_type: view.view_type as u8,
                    samples: 1,
                    bpp: self.plane_bpps[p].max(1),
                    block_w: 1,
                    block_h: 1,
                    layout_kind: IMG_LAYOUT_LINEAR,
                    swizzle: view.swizzle,
                    aspect_mask: aspect_u8,
                    chroma_flags: 0,
                    plane0_pixel_stride: self.plane_pixel_strides[p].min(255) as u8,
                    fmt_codec_id: resolve_fmt_codec_id(fmt_u32, view.aspect_mask),
                    ..Default::default()
                };
            }
        }

        let base_mip = view.base_mip.min(self.mip_levels.saturating_sub(1));
        let is_2d_view_of_3d = self.depth > 1 && view.view_type != sys::VK_IMAGE_VIEW_TYPE_3D;
        let rem_mips = self.mip_levels.saturating_sub(base_mip).max(1);
        let mip_count = if is_2d_view_of_3d {
            1
        } else if view.mip_count == u32::MAX || view.mip_count == 0 {
            rem_mips
        } else {
            view.mip_count.min(rem_mips)
        };
        let (base_layer, layer_count, layer_stride, depth) = if is_2d_view_of_3d {
            let mh = Self::mip_dim(self.height, base_mip);
            let by = mh.div_ceil(self.block_h.max(1) as u32);
            let md = Self::mip_dim(self.depth, base_mip);
            let base_z = view.base_layer.min(md.saturating_sub(1));
            let rem_z = md.saturating_sub(base_z).max(1);
            let cnt = if view.view_type == sys::VK_IMAGE_VIEW_TYPE_2D {
                1
            } else if view.layer_count == u32::MAX || view.layer_count == 0 {
                rem_z
            } else {
                view.layer_count.min(rem_z)
            };
            let slice_stride =
                (self.mip_strides[base_mip as usize] as u64).saturating_mul(by as u64);
            (base_z, cnt, slice_stride, 1)
        } else {
            let base_layer = view.base_layer.min(self.array_layers.saturating_sub(1));
            let rem_layers = self.array_layers.saturating_sub(base_layer).max(1);
            let layer_count = if view.layer_count == u32::MAX || view.layer_count == 0 {
                rem_layers
            } else {
                view.layer_count.min(rem_layers)
            };
            (base_layer, layer_count, self.layer_stride, self.depth)
        };
        let (raw_ptr, raw_size) = if self.plane_count > 1 {
            (self.plane_ptrs[0], self.plane_sizes[0])
        } else {
            (self.bound_ptr, self.bound_size)
        };
        // Fold view `base_mip` (and any explicit DRM plane-0 offset) directly into `ptr`/`size`/
        // `width`/`height`/`depth`/`mip0_stride` so relative mip 0 always has byte offset 0.
        let base_off = self.mip_offsets[base_mip as usize];
        let (ptr, size) = if raw_ptr.is_null() {
            (core::ptr::null_mut(), 0)
        } else if base_off == 0 {
            (raw_ptr, raw_size)
        } else if base_off < raw_size {
            (
                unsafe { raw_ptr.add(base_off as usize) },
                raw_size - base_off,
            )
        } else {
            (core::ptr::null_mut(), 0)
        };
        let is_block_texel = self.is_block_texel_view(fmt);
        let mw = Self::mip_dim(self.width, base_mip);
        let mh = Self::mip_dim(self.height, base_mip);
        let md = if is_2d_view_of_3d {
            1
        } else {
            Self::mip_dim(depth, base_mip)
        };
        let (
            bind_width,
            bind_height,
            bind_depth,
            bind_mip_count,
            bind_block_w,
            bind_block_h,
            bind_layout_kind,
        ) = if is_block_texel {
            let bx = mw.div_ceil(self.block_w.max(1) as u32);
            let by = mh.div_ceil(self.block_h.max(1) as u32);
            (bx, by, md, 1u8, 1u8, 1u8, IMG_LAYOUT_LINEAR)
        } else {
            (
                mw,
                mh,
                md,
                mip_count.min(MAX_MIP_LEVELS as u32) as u8,
                self.block_w,
                self.block_h,
                self.layout_kind,
            )
        };
        let bind_mip0_stride = self.mip_strides[base_mip as usize];
        let uncached_ro = self.is_uncached_external
            && bind_layout_kind == IMG_LAYOUT_LINEAR
            && self.plane_count <= 1
            && self.samples <= 1
            && SharedCachePool::is_tex_cache_enabled();
        let chroma_flags = u8::from(self.chroma_div_x > 1)
            | (u8::from(self.chroma_div_y > 1) << 1)
            | ((self.plane_count & 3) << 2)
            | if uncached_ro {
                IMG_CHROMA_UNCACHED_RO
            } else {
                0
            };
        let aspect_u8 = view.aspect_mask as u8;
        let mut desc = DescriptorImageBinding {
            ptr,
            size,
            layer_stride,
            width: bind_width,
            height: bind_height,
            depth: bind_depth,
            format: fmt_u32,
            mip0_stride: bind_mip0_stride,
            base_layer: base_layer.min(u16::MAX as u32) as u16,
            layer_count: layer_count.min(u16::MAX as u32) as u16,
            base_mip: 0,
            mip_count: bind_mip_count,
            view_type: view.view_type as u8,
            samples: self.samples.min(255) as u8,
            bpp: self.bpp.min(255) as u8,
            block_w: bind_block_w,
            block_h: bind_block_h,
            layout_kind: bind_layout_kind,
            swizzle: view.swizzle,
            aspect_mask: aspect_u8,
            chroma_flags,
            plane0_pixel_stride: self.plane_pixel_strides[0].min(255) as u8,
            fmt_codec_id: resolve_fmt_codec_id(fmt_u32, view.aspect_mask),
            ..Default::default()
        };
        if bind_layout_kind == IMG_LAYOUT_YCBCR_MULTIPLANE {
            desc.set_ycbcr_planes(
                [self.plane_ptrs[1], self.plane_ptrs[2]],
                [self.plane_sizes[1], self.plane_sizes[2]],
                [self.plane_layer_strides[1], self.plane_layer_strides[2]],
                [self.plane_strides[1], self.plane_strides[2]],
                [
                    self.plane_pixel_strides[0].min(255) as u8,
                    self.plane_pixel_strides[1].min(255) as u8,
                    self.plane_pixel_strides[2].min(255) as u8,
                ],
            );
        } else if self.samples > 1 {
            desc.set_sample_stride(self.sample_stride);
        } else if bind_mip_count > 1 {
            for m in 1..(bind_mip_count as usize).min(MAX_MIP_LEVELS) {
                let abs_m = (base_mip as usize + m).min(MAX_MIP_LEVELS - 1);
                let rel_off = self.mip_offsets[abs_m].saturating_sub(base_off);
                desc.set_mip_offset(m as u32, rel_off);
            }
        }
        desc
    }
}

#[derive(Copy, Clone)]
pub struct ImageViewState {
    pub image: GenHandle,
    pub format: sys::VkFormat,
    pub view_type: sys::VkImageViewType,
    pub base_mip: u32,
    pub mip_count: u32,
    pub base_layer: u32,
    pub layer_count: u32,
    pub aspect_mask: u32,
    pub swizzle: [u8; 4],
    /// Precomputed descriptor payload populated at `vkCreateImageView` time (when the underlying
    /// image is already memory-bound per Vulkan spec), avoiding `images` lock and ~400-insn
    /// `ImageState::to_descriptor_binding` recomputation on every `vkUpdateDescriptorSets`.
    pub cached_desc_binding: Option<DescriptorImageBinding>,
}

#[derive(Copy, Clone)]
pub struct BufferViewState {
    pub buffer: GenHandle,
    pub format: sys::VkFormat,
    pub offset: u64,
    pub range: u64,
    pub bpp: u32,
    /// Precomputed descriptor payload populated at `vkCreateBufferView` time.
    pub cached_desc_binding: Option<DescriptorImageBinding>,
}

impl BufferViewState {
    /// Construct a pure-POD texel-buffer `DescriptorImageBinding` directly from a
    /// `VkDescriptorAddressInfoEXT` (zero heap allocation, used by `vkGetDescriptorEXT`).
    pub fn descriptor_from_address(
        address: u64,
        range: u64,
        format: sys::VkFormat,
    ) -> DescriptorImageBinding {
        if address == 0 || range == 0 || range == u64::MAX {
            return DescriptorImageBinding::default();
        }
        let bpp = format_info(format)
            .map(|f| f.block_size.max(1) as u32)
            .unwrap_or(4);
        let elem_count = (range / (bpp as u64)).min(u32::MAX as u64) as u32;
        let fmt_u32 = format as u32;
        DescriptorImageBinding {
            ptr: address as *mut u8,
            size: range,
            layer_stride: range,
            width: elem_count,
            height: 1,
            depth: 1,
            format: fmt_u32,
            mip0_stride: range.min(u32::MAX as u64) as u32,
            base_layer: 0,
            layer_count: 1,
            base_mip: 0,
            mip_count: 1,
            view_type: VIEW_TYPE_BUFFER,
            samples: 1,
            bpp: bpp.min(255) as u8,
            block_w: 1,
            block_h: 1,
            layout_kind: IMG_LAYOUT_LINEAR,
            swizzle: [0; 4],
            aspect_mask: 0,
            chroma_flags: 0,
            plane0_pixel_stride: 0,
            fmt_codec_id: resolve_fmt_codec_id(fmt_u32, 0),
            ..Default::default()
        }
    }

    #[allow(clippy::wrong_self_convention)]
    pub fn to_descriptor_binding(&self, buf: &BufferState) -> DescriptorImageBinding {
        if buf.bound_ptr.is_null() || self.offset > buf.bound_size {
            return DescriptorImageBinding::default();
        }
        let avail = buf.bound_size - self.offset;
        let bytes = if self.range == u64::MAX {
            avail
        } else {
            self.range.min(avail)
        };
        let bpp = self.bpp.max(1);
        let elem_count = (bytes / (bpp as u64)).min(u32::MAX as u64) as u32;
        let fmt_u32 = self.format as u32;
        DescriptorImageBinding {
            ptr: unsafe { buf.bound_ptr.add(self.offset as usize) },
            size: bytes,
            layer_stride: bytes,
            width: elem_count,
            height: 1,
            depth: 1,
            format: fmt_u32,
            mip0_stride: bytes.min(u32::MAX as u64) as u32,
            base_layer: 0,
            layer_count: 1,
            base_mip: 0,
            mip_count: 1,
            view_type: VIEW_TYPE_BUFFER,
            samples: 1,
            bpp: bpp.min(255) as u8,
            block_w: 1,
            block_h: 1,
            layout_kind: IMG_LAYOUT_LINEAR,
            swizzle: [0; 4],
            aspect_mask: 0,
            chroma_flags: 0,
            plane0_pixel_stride: 0,
            fmt_codec_id: resolve_fmt_codec_id(fmt_u32, 0),
            ..Default::default()
        }
    }
}

pub const MAX_COLOR_ATTACHMENTS: usize = 8;
pub const MAX_SUBPASSES: usize = 32;

#[derive(Copy, Clone)]
pub struct SubpassState {
    pub color_count: usize,
    pub color_attachment_indices: [u32; MAX_COLOR_ATTACHMENTS],
    pub resolve_attachment_indices: [u32; MAX_COLOR_ATTACHMENTS],
    pub input_count: usize,
    pub input_attachment_indices: [u32; MAX_COLOR_ATTACHMENTS],
    pub depth_attachment_index: Option<u32>,
    pub depth_resolve_attachment_index: Option<u32>,
    pub depth_resolve_mode: sys::VkResolveModeFlagBits,
    pub stencil_resolve_mode: sys::VkResolveModeFlagBits,
    pub view_mask: u32,
}

impl Default for SubpassState {
    fn default() -> Self {
        Self {
            color_count: 0,
            color_attachment_indices: [sys::VK_ATTACHMENT_UNUSED as u32; MAX_COLOR_ATTACHMENTS],
            resolve_attachment_indices: [sys::VK_ATTACHMENT_UNUSED as u32; MAX_COLOR_ATTACHMENTS],
            input_count: 0,
            input_attachment_indices: [sys::VK_ATTACHMENT_UNUSED as u32; MAX_COLOR_ATTACHMENTS],
            depth_attachment_index: None,
            depth_resolve_attachment_index: None,
            depth_resolve_mode: sys::VK_RESOLVE_MODE_NONE,
            stencil_resolve_mode: sys::VK_RESOLVE_MODE_NONE,
            view_mask: 0,
        }
    }
}

#[derive(Clone, Default)]
pub struct RenderPassState {
    pub attachment_count: usize,
    pub attachment_formats: Vec<(sys::VkFormat, sys::VkSampleCountFlagBits)>,
    pub attachment_load_ops: Vec<sys::VkAttachmentLoadOp>,
    pub attachment_store_ops: Vec<sys::VkAttachmentStoreOp>,
    pub attachment_stencil_load_ops: Vec<sys::VkAttachmentLoadOp>,
    pub attachment_stencil_store_ops: Vec<sys::VkAttachmentStoreOp>,
    pub attachment_is_depth_stencil: Vec<bool>,
    pub attachment_used: Vec<bool>,
    pub subpass_count: usize,
    pub subpasses: Vec<SubpassState>,
}

impl RenderPassState {
    pub fn recompute_used_attachments(&mut self) {
        self.attachment_used.clear();
        self.attachment_used.resize(self.attachment_count, false);
        let mark = |used: &mut [bool], idx: u32| {
            if idx != sys::VK_ATTACHMENT_UNUSED as u32 && (idx as usize) < used.len() {
                used[idx as usize] = true;
            }
        };
        for sp in &self.subpasses[..self.subpass_count.min(self.subpasses.len())] {
            for loc in 0..sp.color_count.min(MAX_COLOR_ATTACHMENTS) {
                mark(&mut self.attachment_used, sp.color_attachment_indices[loc]);
                mark(
                    &mut self.attachment_used,
                    sp.resolve_attachment_indices[loc],
                );
            }
            for loc in 0..sp.input_count.min(MAX_COLOR_ATTACHMENTS) {
                mark(&mut self.attachment_used, sp.input_attachment_indices[loc]);
            }
            if let Some(d) = sp.depth_attachment_index {
                mark(&mut self.attachment_used, d);
            }
            if let Some(dr) = sp.depth_resolve_attachment_index {
                mark(&mut self.attachment_used, dr);
            }
        }
    }
}

#[derive(Clone, Default)]
pub struct FramebufferState {
    pub width: u32,
    pub height: u32,
    pub layers: u32,
    pub attachment_count: usize,
    pub attachments: Vec<GenHandle>,
}

#[derive(Copy, Clone, Debug)]
pub struct VertexBindingDesc {
    #[allow(dead_code)]
    pub binding: u32,
    pub stride: u32,
    pub input_rate: sys::VkVertexInputRate,
    pub divisor: u32,
}

#[derive(Copy, Clone, Debug)]
pub struct VertexAttrDesc {
    pub location: u32,
    pub binding: u32,
    pub format: sys::VkFormat,
    pub offset: u32,
}

pub const DYN_VIEWPORT: u64 = 1 << 0;
pub const DYN_SCISSOR: u64 = 1 << 1;
pub const DYN_LINE_WIDTH: u64 = 1 << 2;
pub const DYN_DEPTH_BIAS: u64 = 1 << 3;
pub const DYN_BLEND_CONSTANTS: u64 = 1 << 4;
pub const DYN_STENCIL_COMPARE_MASK: u64 = 1 << 5;
pub const DYN_STENCIL_WRITE_MASK: u64 = 1 << 6;
pub const DYN_STENCIL_REFERENCE: u64 = 1 << 7;
pub const DYN_CULL_MODE: u64 = 1 << 8;
pub const DYN_FRONT_FACE: u64 = 1 << 9;
pub const DYN_PRIMITIVE_TOPOLOGY: u64 = 1 << 10;
pub const DYN_DEPTH_TEST_ENABLE: u64 = 1 << 11;
pub const DYN_DEPTH_WRITE_ENABLE: u64 = 1 << 12;
pub const DYN_DEPTH_COMPARE_OP: u64 = 1 << 13;
pub const DYN_STENCIL_TEST_ENABLE: u64 = 1 << 14;
pub const DYN_STENCIL_OP: u64 = 1 << 15;
pub const DYN_RASTERIZER_DISCARD_ENABLE: u64 = 1 << 16;
pub const DYN_DEPTH_BIAS_ENABLE: u64 = 1 << 17;
pub const DYN_PRIMITIVE_RESTART_ENABLE: u64 = 1 << 18;
pub const DYN_SAMPLE_LOCATIONS_EXT: u64 = 1 << 19;
pub const DYN_VERTEX_INPUT_BINDING_STRIDE: u64 = 1 << 20;
pub const DYN_DEPTH_BOUNDS_TEST_ENABLE: u64 = 1 << 21;
pub const DYN_DEPTH_BOUNDS: u64 = 1 << 22;
pub const DYN_LOGIC_OP_EXT: u64 = 1 << 23;
pub const DYN_PATCH_CONTROL_POINTS_EXT: u64 = 1 << 24;
pub const DYN_VERTEX_INPUT_EXT: u64 = 1 << 25;
pub const DYN_LINE_STIPPLE: u64 = 1 << 26;
pub const DYN_LINE_STIPPLE_ENABLE_EXT: u64 = 1 << 27;
pub const DYN_VIEWPORT_WITH_COUNT: u64 = 1 << 28;
pub const DYN_SCISSOR_WITH_COUNT: u64 = 1 << 29;
pub const DYN_DEPTH_CLAMP_ENABLE_EXT: u64 = 1 << 30;
pub const DYN_POLYGON_MODE_EXT: u64 = 1 << 31;
pub const DYN_COLOR_WRITE_MASK_EXT: u64 = 1 << 32;
pub const DYN_SAMPLE_MASK_EXT: u64 = 1 << 33;
pub const DYN_ALPHA_TO_COVERAGE_ENABLE_EXT: u64 = 1 << 34;
pub const DYN_ALPHA_TO_ONE_ENABLE_EXT: u64 = 1 << 35;
pub const DYN_COLOR_WRITE_ENABLE_EXT: u64 = 1 << 36;
pub const DYN_LOGIC_OP_ENABLE_EXT: u64 = 1 << 37;
pub const DYN_COLOR_BLEND_ENABLE_EXT: u64 = 1 << 38;
pub const DYN_COLOR_BLEND_EQUATION_EXT: u64 = 1 << 39;
/// With all of these dynamic, `pAttachments` is ignored and may dangle.
pub const DYN_BLEND_ATTACHMENT_STATE: u64 =
    DYN_COLOR_BLEND_ENABLE_EXT | DYN_COLOR_BLEND_EQUATION_EXT | DYN_COLOR_WRITE_MASK_EXT;

#[derive(Clone)]
pub struct RawStageDesc {
    pub words: Vec<u32>,
    pub entry_name: String,
    pub spec_overrides: Vec<(u32, u64)>,
}

/// Linkable partial graphics pipeline state for `VK_KHR_pipeline_library` /
/// `VK_EXT_graphics_pipeline_library`. Stores any combination of the 4 orthogonal
/// GPL subsets so final linking is an O(1) struct merge (true fast linking).
#[derive(Clone)]
pub struct GraphicsPipelineLibraryPart {
    pub flags: sys::VkGraphicsPipelineLibraryFlagsEXT,
    /// Content key of this library, folded into the key of pipelines that link it.
    pub cache_key: u64,
    pub binding_remap: Vec<(u32, u32, u32)>,
    /// True when created with `VK_PIPELINE_CREATE_DESCRIPTOR_BUFFER_BIT_EXT`.
    pub is_descriptor_buffer: bool,
    pub db_layout: Option<Arc<vrooom_jit::DbPipelineLayoutDesc>>,
    pub db_immutable_samplers:
        [Option<Arc<[vrooom_jit::DescriptorSamplerBinding]>>; vrooom_jit::MAX_DESCRIPTOR_SETS],
    // Pre-rasterization shaders subset
    pub vs: Option<Arc<CompiledVertexShader>>,
    pub vs_raw: Option<RawStageDesc>,
    pub gs: Option<Arc<CompiledGeometryShader>>,
    pub gs_raw: Option<RawStageDesc>,
    pub cull_mode: CullMode,
    pub front_face: FrontFace,
    pub polygon_mode: sys::VkPolygonMode,
    pub rasterizer_discard_enable: bool,
    pub depth_clamp_enable: bool,
    pub negative_one_to_one: bool,
    pub depth_bias_enable: bool,
    pub depth_bias_constant: f32,
    pub depth_bias_clamp: f32,
    pub depth_bias_slope: f32,
    pub line_width: f32,
    pub line_rasterization_mode: u32,
    pub stippled_line_enable: bool,
    pub line_stipple_factor: u32,
    pub line_stipple_pattern: u16,
    pub provoking_vertex_last: bool,
    pub rasterization_stream: u32,
    pub pre_raster_view_index_from_device_index: bool,
    pub static_viewports: [Option<Viewport>; MAX_VIEWPORTS],
    pub static_viewport_count: u8,
    pub static_scissors: [Option<PixelRect>; MAX_VIEWPORTS],
    pub static_scissor_count: u8,
    // Vertex input interface subset
    pub vertex_bindings: [Option<VertexBindingDesc>; 16],
    pub vertex_attrs: [Option<VertexAttrDesc>; 16],
    pub vertex_attr_count: usize,
    pub topology: sys::VkPrimitiveTopology,
    pub primitive_restart_enable: bool,
    // Fragment shader subset
    pub fs: Option<Arc<CompiledFragmentShader>>,
    pub fs_raw: Option<RawStageDesc>,
    pub depth_test_enable: bool,
    pub depth_write_enable: bool,
    pub depth_compare_op: sys::VkCompareOp,
    pub depth_bounds_test_enable: bool,
    pub min_depth_bounds: f32,
    pub max_depth_bounds: f32,
    pub stencil_test_enable: bool,
    pub stencil_front: StencilFaceState,
    pub stencil_back: StencilFaceState,
    pub has_fs_multisample: bool,
    pub fs_rasterization_samples: u32,
    pub fs_sample_shading_enable: bool,
    pub fs_min_sample_shading: f32,
    pub fs_sample_mask: u32,
    pub fs_sample_locations_enable: bool,
    pub fs_static_sample_locations: Option<SampleLocations>,
    pub frag_view_index_from_device_index: bool,
    // Fragment output interface subset
    pub color_blend_count: usize,
    /// Bit `i` set: static `pColorWriteEnables[i]` is `VK_FALSE`.
    pub color_write_disable: u8,
    pub blends: [ColorBlendState; MAX_COLOR_ATTACHMENTS],
    pub color_attachment_locations: Option<[u32; MAX_COLOR_ATTACHMENTS]>,
    pub logic_op_enable: bool,
    pub logic_op: sys::VkLogicOp,
    pub static_blend_constants: Option<[f32; 4]>,
    pub rasterization_samples: u32,
    pub sample_shading_enable: bool,
    pub min_sample_shading: f32,
    pub sample_mask: u32,
    pub alpha_to_coverage_enable: bool,
    pub alpha_to_one_enable: bool,
    pub sample_locations_enable: bool,
    pub static_sample_locations: Option<SampleLocations>,
    // Accumulated dynamic state mask across included subsets
    pub dynamic_state_mask: u64,
}

impl Default for GraphicsPipelineLibraryPart {
    fn default() -> Self {
        Self {
            flags: 0,
            cache_key: 0,
            binding_remap: Vec::new(),
            is_descriptor_buffer: false,
            db_layout: None,
            db_immutable_samplers: core::array::from_fn(|_| None),
            vs: None,
            vs_raw: None,
            gs: None,
            gs_raw: None,
            cull_mode: CullMode::None,
            front_face: FrontFace::CounterClockwise,
            polygon_mode: sys::VK_POLYGON_MODE_FILL,
            rasterizer_discard_enable: false,
            depth_clamp_enable: false,
            negative_one_to_one: false,
            depth_bias_enable: false,
            depth_bias_constant: 0.0,
            depth_bias_clamp: 0.0,
            depth_bias_slope: 0.0,
            line_width: 1.0,
            line_rasterization_mode: sys::VK_LINE_RASTERIZATION_MODE_DEFAULT as u32,
            stippled_line_enable: false,
            line_stipple_factor: 1,
            line_stipple_pattern: 0xFFFF,
            provoking_vertex_last: false,
            rasterization_stream: 0,
            pre_raster_view_index_from_device_index: false,
            static_viewports: [None; MAX_VIEWPORTS],
            static_viewport_count: 1,
            static_scissors: [None; MAX_VIEWPORTS],
            static_scissor_count: 1,
            vertex_bindings: [None; 16],
            vertex_attrs: [None; 16],
            vertex_attr_count: 0,
            topology: sys::VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
            primitive_restart_enable: false,
            fs: None,
            fs_raw: None,
            depth_test_enable: false,
            depth_write_enable: false,
            depth_compare_op: sys::VK_COMPARE_OP_ALWAYS,
            depth_bounds_test_enable: false,
            min_depth_bounds: 0.0,
            max_depth_bounds: 1.0,
            stencil_test_enable: false,
            stencil_front: StencilFaceState::default(),
            stencil_back: StencilFaceState::default(),
            has_fs_multisample: false,
            fs_rasterization_samples: 1,
            fs_sample_shading_enable: false,
            fs_min_sample_shading: 1.0,
            fs_sample_mask: u32::MAX,
            fs_sample_locations_enable: false,
            fs_static_sample_locations: None,
            frag_view_index_from_device_index: false,
            color_blend_count: 0,
            color_write_disable: 0,
            blends: [ColorBlendState::default(); MAX_COLOR_ATTACHMENTS],
            color_attachment_locations: None,
            logic_op_enable: false,
            logic_op: sys::VK_LOGIC_OP_COPY,
            static_blend_constants: None,
            rasterization_samples: 1,
            sample_shading_enable: false,
            min_sample_shading: 1.0,
            sample_mask: u32::MAX,
            alpha_to_coverage_enable: false,
            alpha_to_one_enable: false,
            sample_locations_enable: false,
            static_sample_locations: None,
            dynamic_state_mask: 0,
        }
    }
}

impl GraphicsPipelineLibraryPart {
    pub fn merge_from(&mut self, other: &Self) {
        self.flags |= other.flags;
        self.dynamic_state_mask |= other.dynamic_state_mask;
        for &entry in &other.binding_remap {
            if !self.binding_remap.contains(&entry) {
                self.binding_remap.push(entry);
            }
        }
        if other.is_descriptor_buffer {
            self.is_descriptor_buffer = true;
        }
        if let Some(ref odl) = other.db_layout {
            let dst = Arc::make_mut(
                self.db_layout
                    .get_or_insert_with(|| Arc::new(vrooom_jit::DbPipelineLayoutDesc::default())),
            );
            for (s, src_opt) in odl.sets.iter().enumerate() {
                if src_opt.is_some() && dst.sets[s].is_none() {
                    dst.sets[s] = src_opt.clone();
                }
            }
        }
        for s in 0..vrooom_jit::MAX_DESCRIPTOR_SETS {
            if other.db_immutable_samplers[s].is_some() && self.db_immutable_samplers[s].is_none() {
                self.db_immutable_samplers[s] = other.db_immutable_samplers[s].clone();
            }
        }
        if (other.flags & sys::VK_GRAPHICS_PIPELINE_LIBRARY_VERTEX_INPUT_INTERFACE_BIT_EXT) != 0 {
            self.vertex_bindings = other.vertex_bindings;
            self.vertex_attrs = other.vertex_attrs;
            self.vertex_attr_count = other.vertex_attr_count;
            self.topology = other.topology;
            self.primitive_restart_enable = other.primitive_restart_enable;
        }
        if (other.flags & sys::VK_GRAPHICS_PIPELINE_LIBRARY_PRE_RASTERIZATION_SHADERS_BIT_EXT) != 0
        {
            if other.vs.is_some() {
                self.vs = other.vs.clone();
            }
            if other.vs_raw.is_some() {
                self.vs_raw = other.vs_raw.clone();
            }
            if other.gs.is_some() {
                self.gs = other.gs.clone();
            }
            if other.gs_raw.is_some() {
                self.gs_raw = other.gs_raw.clone();
            }
            self.cull_mode = other.cull_mode;
            self.front_face = other.front_face;
            self.polygon_mode = other.polygon_mode;
            self.rasterizer_discard_enable = other.rasterizer_discard_enable;
            self.depth_clamp_enable = other.depth_clamp_enable;
            self.negative_one_to_one = other.negative_one_to_one;
            self.depth_bias_enable = other.depth_bias_enable;
            self.depth_bias_constant = other.depth_bias_constant;
            self.depth_bias_clamp = other.depth_bias_clamp;
            self.depth_bias_slope = other.depth_bias_slope;
            self.line_width = other.line_width;
            self.line_rasterization_mode = other.line_rasterization_mode;
            self.stippled_line_enable = other.stippled_line_enable;
            self.line_stipple_factor = other.line_stipple_factor;
            self.line_stipple_pattern = other.line_stipple_pattern;
            self.provoking_vertex_last = other.provoking_vertex_last;
            self.rasterization_stream = other.rasterization_stream;
            self.pre_raster_view_index_from_device_index =
                other.pre_raster_view_index_from_device_index;
            self.static_viewports = other.static_viewports;
            self.static_viewport_count = other.static_viewport_count;
            self.static_scissors = other.static_scissors;
            self.static_scissor_count = other.static_scissor_count;
        }
        if (other.flags & sys::VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_SHADER_BIT_EXT) != 0 {
            if other.fs.is_some() {
                self.fs = other.fs.clone();
            }
            if other.fs_raw.is_some() {
                self.fs_raw = other.fs_raw.clone();
            }
            self.depth_test_enable = other.depth_test_enable;
            self.depth_write_enable = other.depth_write_enable;
            self.depth_compare_op = other.depth_compare_op;
            self.depth_bounds_test_enable = other.depth_bounds_test_enable;
            self.min_depth_bounds = other.min_depth_bounds;
            self.max_depth_bounds = other.max_depth_bounds;
            self.stencil_test_enable = other.stencil_test_enable;
            self.stencil_front = other.stencil_front;
            self.stencil_back = other.stencil_back;
            self.frag_view_index_from_device_index = other.frag_view_index_from_device_index;
            if other.color_attachment_locations.is_some() {
                self.color_attachment_locations = other.color_attachment_locations;
            }
            if other.has_fs_multisample {
                self.has_fs_multisample = true;
                self.fs_rasterization_samples = other.fs_rasterization_samples;
                self.fs_sample_shading_enable = other.fs_sample_shading_enable;
                self.fs_min_sample_shading = other.fs_min_sample_shading;
                self.fs_sample_mask = other.fs_sample_mask;
                self.fs_sample_locations_enable = other.fs_sample_locations_enable;
                self.fs_static_sample_locations = other.fs_static_sample_locations;
            }
        }
        if (other.flags & sys::VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_OUTPUT_INTERFACE_BIT_EXT) != 0
        {
            self.color_blend_count = other.color_blend_count;
            self.blends = other.blends;
            self.color_write_disable = other.color_write_disable;
            if other.color_attachment_locations.is_some() {
                self.color_attachment_locations = other.color_attachment_locations;
            }
            self.logic_op_enable = other.logic_op_enable;
            self.logic_op = other.logic_op;
            self.static_blend_constants = other.static_blend_constants;
            self.rasterization_samples = other.rasterization_samples;
            self.sample_shading_enable = other.sample_shading_enable;
            self.min_sample_shading = other.min_sample_shading;
            self.sample_mask = other.sample_mask;
            self.alpha_to_coverage_enable = other.alpha_to_coverage_enable;
            self.alpha_to_one_enable = other.alpha_to_one_enable;
            self.sample_locations_enable = other.sample_locations_enable;
            self.static_sample_locations = other.static_sample_locations;
        }
    }
}

#[derive(Clone)]
pub struct GraphicsPipelineState {
    pub vs: Arc<CompiledVertexShader>,
    pub gs: Option<Arc<CompiledGeometryShader>>,
    pub fs: Option<Arc<CompiledFragmentShader>>,
    pub vertex_bindings: [Option<VertexBindingDesc>; 16],
    pub vertex_attrs: [Option<VertexAttrDesc>; 16],
    pub vertex_attr_count: usize,
    pub cull_mode: CullMode,
    pub front_face: FrontFace,
    pub polygon_mode: sys::VkPolygonMode,
    pub topology: sys::VkPrimitiveTopology,
    pub primitive_restart_enable: bool,
    pub rasterizer_discard_enable: bool,
    pub depth_clamp_enable: bool,
    pub negative_one_to_one: bool,
    pub depth_bias_enable: bool,
    pub depth_bias_constant: f32,
    pub depth_bias_clamp: f32,
    pub depth_bias_slope: f32,
    pub line_width: f32,
    pub line_rasterization_mode: u32,
    pub stippled_line_enable: bool,
    pub line_stipple_factor: u32,
    pub line_stipple_pattern: u16,
    pub provoking_vertex_last: bool,
    pub rasterization_stream: u32,
    pub pre_raster_view_index_from_device_index: bool,
    pub frag_view_index_from_device_index: bool,
    pub dynamic_state_mask: u64,
    pub static_viewports: [Option<Viewport>; MAX_VIEWPORTS],
    pub static_viewport_count: u8,
    pub static_scissors: [Option<PixelRect>; MAX_VIEWPORTS],
    pub static_scissor_count: u8,
    pub depth_test_enable: bool,
    pub depth_write_enable: bool,
    pub depth_compare_op: sys::VkCompareOp,
    pub depth_bounds_test_enable: bool,
    pub min_depth_bounds: f32,
    pub max_depth_bounds: f32,
    pub stencil_test_enable: bool,
    pub stencil_front: StencilFaceState,
    pub stencil_back: StencilFaceState,
    #[allow(dead_code)]
    pub color_blend_count: usize,
    /// Bit `i` set: static `pColorWriteEnables[i]` is `VK_FALSE`.
    pub color_write_disable: u8,
    pub blends: [ColorBlendState; MAX_COLOR_ATTACHMENTS],
    pub color_attachment_locations: Option<[u32; MAX_COLOR_ATTACHMENTS]>,
    pub logic_op_enable: bool,
    pub logic_op: sys::VkLogicOp,
    pub static_blend_constants: Option<[f32; 4]>,
    pub rasterization_samples: u32,
    pub sample_shading_enable: bool,
    pub min_sample_shading: f32,
    pub sample_mask: u32,
    pub alpha_to_coverage_enable: bool,
    pub alpha_to_one_enable: bool,
    pub sample_locations_enable: bool,
    pub static_sample_locations: Option<SampleLocations>,
    pub is_descriptor_buffer: bool,
    pub db_immutable_samplers:
        [Option<Arc<[vrooom_jit::DescriptorSamplerBinding]>>; vrooom_jit::MAX_DESCRIPTOR_SETS],
}

// ============================================================================
// Active Render Targets & Fixed-Size Draw State Snapshots
// ============================================================================

/// Heap-backed extended descriptor arrays for descriptor sets with `> MAX_BINDINGS_PER_SET`
/// slots (`VK_EXT_descriptor_indexing`, variable/runtime descriptor arrays, update-after-bind).
/// One 256-slot page inside a 2-level paged extended descriptor table.
#[derive(Clone)]
pub struct DescPage<T: Copy> {
    pub slots: [T; DESC_PAGE_SIZE],
    /// Conservative half-open virtual-address envelope `[va_min, va_max)` covering every
    /// non-null pointer written on this page (`va_min == u64::MAX && va_max == 0` when empty),
    /// enabling O(1) page skipping in hardened `scrub_freed_memory_range` and compute dirty
    /// attachment invalidation.
    pub va_min: u64,
    pub va_max: u64,
    /// True if any image slot on this page has a writable texel codec (fast skip for compute
    /// storage-image dirty invalidation on read-only sampled texture heaps).
    pub has_writable: bool,
}

impl<T: Copy> DescPage<T> {
    #[inline]
    pub fn new(fill: T) -> Self {
        Self {
            slots: [fill; DESC_PAGE_SIZE],
            va_min: u64::MAX,
            va_max: 0,
            has_writable: false,
        }
    }

    #[inline(always)]
    pub fn note_va(&mut self, lo: u64, hi: u64) {
        if lo < hi {
            if lo < self.va_min {
                self.va_min = lo;
            }
            if hi > self.va_max {
                self.va_max = hi;
            }
        }
    }

    #[inline(always)]
    pub fn overlaps_va(&self, lo: u64, hi: u64) -> bool {
        self.va_min < hi && self.va_max > lo
    }
}

/// Sparse 2-level paged copy-on-write descriptor array (`256` slots/page).
///
/// Unwritten pages stay `None` and point to the static `EMPTY_*_PAGE` in `dir_ptrs`,
/// so a 500,000-slot bindless set with 100 live textures uses ~32 KiB instead of 180 MB,
/// and CoW updates while a draw is in flight clone ONLY the modified 4–32 KiB page.
pub struct PagedDescTable<T: Copy> {
    pub pages: Vec<Option<Arc<DescPage<T>>>>,
    /// Flat page-pointer directory mirrored 1:1 with `pages` (`None` -> `empty_page`).
    /// Passed directly to `DescriptorSetExt::{buffers,images,samplers}_dir`.
    pub dir_ptrs: Vec<*const T>,
    /// Logical high-water slot count (`<= pages.len() * DESC_PAGE_SIZE`).
    pub len: u32,
    empty_page: *const T,
    default_val: T,
}

unsafe impl<T: Copy + Send> Send for PagedDescTable<T> {}
unsafe impl<T: Copy + Sync> Sync for PagedDescTable<T> {}

impl<T: Copy> Clone for PagedDescTable<T> {
    fn clone(&self) -> Self {
        Self {
            pages: self.pages.clone(),
            dir_ptrs: self.dir_ptrs.clone(),
            len: self.len,
            empty_page: self.empty_page,
            default_val: self.default_val,
        }
    }
}

impl<T: Copy> PagedDescTable<T> {
    #[inline]
    pub fn new(empty_page: *const T, default_val: T) -> Self {
        Self {
            pages: Vec::new(),
            dir_ptrs: Vec::new(),
            len: 0,
            empty_page,
            default_val,
        }
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline(always)]
    pub fn dir_ptr(&self) -> *const *const T {
        if self.len == 0 {
            core::ptr::null()
        } else {
            self.dir_ptrs.as_ptr()
        }
    }

    #[inline(always)]
    pub fn get(&self, slot: usize) -> Option<&T> {
        if slot >= self.len as usize {
            return None;
        }
        let p = slot >> DESC_PAGE_SHIFT;
        let o = slot & DESC_PAGE_MASK;
        self.pages
            .get(p)
            .and_then(|opt| opt.as_ref())
            .map(|page| &page.slots[o])
    }

    #[inline(always)]
    pub fn page0_slice(&self) -> &[T; DESC_PAGE_SIZE] {
        if let Some(Some(ref p0)) = self.pages.first() {
            &p0.slots
        } else {
            // SAFETY: `self.empty_page` points to a `'static [T; DESC_PAGE_SIZE]`.
            unsafe { &*(self.empty_page as *const [T; DESC_PAGE_SIZE]) }
        }
    }

    /// Ensure `pages`, `dir_ptrs`, and `len` cover `max_slot_inclusive`.
    #[inline]
    pub fn ensure_capacity_for(&mut self, max_slot_inclusive: usize) -> bool {
        let need_pages = (max_slot_inclusive >> DESC_PAGE_SHIFT) + 1;
        if need_pages > self.pages.len() {
            let add = need_pages - self.pages.len();
            if self.pages.try_reserve(add).is_err() || self.dir_ptrs.try_reserve(add).is_err() {
                return false;
            }
            self.pages.resize(need_pages, None);
            self.dir_ptrs.resize(need_pages, self.empty_page);
        }
        let new_len = (max_slot_inclusive + 1).min(u32::MAX as usize) as u32;
        if new_len > self.len {
            self.len = new_len;
        }
        true
    }

    /// Allocate/CoW-clone page `page_idx` and refresh `dir_ptrs[page_idx]`.
    #[inline]
    pub fn page_mut(&mut self, page_idx: usize) -> Option<&mut DescPage<T>> {
        if page_idx >= self.pages.len() {
            let need_pages = page_idx + 1;
            let add = need_pages - self.pages.len();
            if self.pages.try_reserve(add).is_err() || self.dir_ptrs.try_reserve(add).is_err() {
                return None;
            }
            self.pages.resize(need_pages, None);
            self.dir_ptrs.resize(need_pages, self.empty_page);
        }
        let fill = self.default_val;
        let page_arc = self.pages[page_idx].get_or_insert_with(|| Arc::new(DescPage::new(fill)));
        let page_mut = Arc::make_mut(page_arc);
        self.dir_ptrs[page_idx] = page_mut.slots.as_ptr();
        Some(page_mut)
    }

    /// CoW-clone page `page_idx` ONLY if it is already allocated, refreshing `dir_ptrs[page_idx]`.
    #[inline]
    pub fn page_mut_if_allocated(&mut self, page_idx: usize) -> Option<&mut DescPage<T>> {
        let page_arc = self.pages.get_mut(page_idx)?.as_mut()?;
        let page_mut = Arc::make_mut(page_arc);
        self.dir_ptrs[page_idx] = page_mut.slots.as_ptr();
        Some(page_mut)
    }
}

/// Record non-null buffer virtual-address bounds into `page`.
#[inline(always)]
pub fn note_buffer_va(page: &mut DescPage<DescriptorBufferBinding>, b: &DescriptorBufferBinding) {
    if !b.ptr.is_null() {
        let lo = b.ptr as u64;
        page.note_va(lo, lo.saturating_add(b.size.max(1)));
    }
}

/// Record non-null image primary & extra-plane virtual-address bounds + writability into `page`.
#[inline(always)]
pub fn note_image_va(page: &mut DescPage<DescriptorImageBinding>, im: &DescriptorImageBinding) {
    if !im.ptr.is_null() {
        let lo = im.ptr as u64;
        page.note_va(lo, lo.saturating_add(im.size.max(1)));
        if !page.has_writable && has_write_texel(im) {
            page.has_writable = true;
        }
    }
    if im.layout_kind == IMG_LAYOUT_YCBCR_MULTIPLANE {
        for p in 0..2 {
            let pp = im.plane_ptr(p);
            if !pp.is_null() {
                let lo = pp as u64;
                page.note_va(lo, lo.saturating_add(im.plane_size(p).max(1)));
            }
        }
    }
}

/// Out-of-line 2-level paged copy-on-write storage for extended descriptor sets.
/// Held via `Arc` on `DescriptorSetState` and snapshotted into `GraphicsDrawState` /
/// `ComputeDispatchState` so `UPDATE_UNUSED_WHILE_PENDING` is 100% data-race-free.
#[derive(Clone)]
pub struct DescriptorSetExtStorage {
    pub buffers: PagedDescTable<DescriptorBufferBinding>,
    pub images: PagedDescTable<DescriptorImageBinding>,
    pub samplers: PagedDescTable<DescriptorSamplerBinding>,
    /// `(avail_size, whole_size)` metadata for Page-0 buffer slots (`0..DESC_PAGE_SIZE`),
    /// where all `*_DYNAMIC` buffers live via Pass 1b layout placement. Lazily allocated.
    pub page0_dyn_meta: Option<Box<[(u64, bool); DESC_PAGE_SIZE]>>,
    /// Sparse per-page 256-bit immutable-sampler bitmaps (`None` when the set has zero
    /// immutable samplers).
    pub immutable_sampler_pages: Option<Arc<Vec<Option<[u64; 4]>>>>,
}

impl Default for DescriptorSetExtStorage {
    fn default() -> Self {
        Self {
            buffers: PagedDescTable::new(
                EMPTY_BUF_PAGE.as_ptr(),
                DescriptorBufferBinding::default(),
            ),
            images: PagedDescTable::new(EMPTY_IMG_PAGE.as_ptr(), DescriptorImageBinding::default()),
            samplers: PagedDescTable::new(
                EMPTY_SAMP_PAGE.as_ptr(),
                DescriptorSamplerBinding::default(),
            ),
            page0_dyn_meta: None,
            immutable_sampler_pages: None,
        }
    }
}

impl DescriptorSetExtStorage {
    #[inline(always)]
    pub fn has_immutable_sampler(&self, slot: usize) -> bool {
        let Some(ref pages) = self.immutable_sampler_pages else {
            return false;
        };
        let p = slot >> DESC_PAGE_SHIFT;
        let o = slot & DESC_PAGE_MASK;
        pages
            .get(p)
            .and_then(|opt| opt.as_ref())
            .is_some_and(|bits| (bits[o >> 6] & (1u64 << (o & 63))) != 0)
    }

    #[inline]
    pub fn set_immutable_sampler(&mut self, slot: usize) -> bool {
        let p = slot >> DESC_PAGE_SHIFT;
        let o = slot & DESC_PAGE_MASK;
        let pages_arc = self
            .immutable_sampler_pages
            .get_or_insert_with(|| Arc::new(Vec::new()));
        let pages = Arc::make_mut(pages_arc);
        if p >= pages.len() {
            let add = (p + 1) - pages.len();
            if pages.try_reserve(add).is_err() {
                return false;
            }
            pages.resize(p + 1, None);
        }
        let bits = pages[p].get_or_insert([0u64; 4]);
        bits[o >> 6] |= 1u64 << (o & 63);
        true
    }

    #[inline(always)]
    pub fn page0_dyn_meta(&self, slot: usize) -> (u64, bool) {
        if slot < DESC_PAGE_SIZE {
            if let Some(ref meta) = self.page0_dyn_meta {
                return meta[slot];
            }
        }
        (0, false)
    }

    #[inline]
    pub fn set_page0_dyn_meta(&mut self, slot: usize, avail: u64, whole: bool) {
        if slot < DESC_PAGE_SIZE {
            if avail == 0 && !whole && self.page0_dyn_meta.is_none() {
                return;
            }
            let meta = self
                .page0_dyn_meta
                .get_or_insert_with(|| Box::new([(0u64, false); DESC_PAGE_SIZE]));
            meta[slot] = (avail, whole);
        }
    }
}

pub struct GraphicsDrawState {
    pub pipeline: Option<Arc<GraphicsPipelineState>>,
    pub descriptors: DescriptorTable,
    pub push_constants: [u8; MAX_PUSH_CONSTANT_BYTES],
    pub push_constants_size: u32,
    pub color_targets: [ActiveAttachment; MAX_COLOR_ATTACHMENTS],
    pub color_blends: [ColorBlendState; MAX_COLOR_ATTACHMENTS],
    pub color_target_count: usize,
    pub depth_target: ActiveAttachment,
    pub blend_constants: [f32; 4],
    pub line_stipple_enable: bool,
    pub line_stipple_factor: u32,
    pub line_stipple_pattern: u16,
    /// Effective enable (static or dynamic); tile workers must not read the pipeline value.
    pub logic_op_enable: bool,
    pub logic_op: sys::VkLogicOp,
    pub depth_test_enable: bool,
    pub depth_write_enable: bool,
    pub depth_compare_op: sys::VkCompareOp,
    pub depth_bounds: DepthBounds,
    pub stencil_test_enable: bool,
    pub stencil_front: StencilFaceState,
    pub stencil_back: StencilFaceState,
    /// Optional active occlusion query sample counter (atomic `fetch_add` on passing pixels).
    pub occlusion_query_counter: *const AtomicU64,
    /// Retains the backing `QueryPoolState` while tile workers reference `occlusion_query_counter`.
    pub occlusion_query_pool: Option<Arc<crate::device::QueryPoolState>>,
    /// Optional active pipeline-statistics fragment-shader invocation counter.
    pub fs_invocations_counter: *const AtomicU64,
    /// Retains the backing `QueryPoolState` while tile workers reference `fs_invocations_counter`.
    pub fs_invocations_pool: Option<Arc<crate::device::QueryPoolState>>,
    /// Active multiview `ViewIndex` (`0` when non-multiview).
    pub view_index: u32,
    /// Pre-resolved `const`-generic wave-level Early-Z, Depth/Stencil, and Color RT accessors.
    pub early_z_fn: Option<EarlyZWaveFn>,
    pub ds_wave_fn: Option<DsWaveFn>,
    pub rt_wave_fns: [Option<RtWaveFn>; MAX_COLOR_ATTACHMENTS],
    pub rt_tile_fns: [Option<RtTileFn>; MAX_COLOR_ATTACHMENTS],
    pub color_cache_plans: [ColorCachePlan; MAX_COLOR_ATTACHMENTS],
    pub depth_cache_disabled: bool,
    pub clip_rect: PixelRect,
    pub clip_rects: [PixelRect; MAX_VIEWPORTS],
    pub viewport_count: u8,
    pub wave_width: u32,
    /// Disables the 2D Hi-Z table for layered framebuffers (`layers > 1`).
    pub disable_hiz: bool,
    pub rasterization_samples: u32,
    pub sample_locations: SampleLocations,
    pub sample_locations_custom: bool,
    pub sample_shading_enable: bool,
    pub min_sample_shading: f32,
    pub sample_mask: u32,
    pub alpha_to_coverage_enable: bool,
    pub alpha_to_one_enable: bool,
    /// Replicate single-sample packed pixels (`s0 -> s1..s3`) on tile flush when backing MSAA memory may be stored/sampled.
    pub color0_replicate_packed: bool,
    pub depth_replicate_packed: bool,
    /// Disables the 2D `MsaaPackedTable` for layered framebuffers (`layers > 1`).
    pub disable_packed_table: bool,
    /// True when at least one active color target is tracked in `GraphicsArena::subpass_dirty`.
    pub track_subpass_dirty: bool,
    /// True when the active depth/stencil target is tracked in `GraphicsArena::stencil_dirty`
    /// AND this draw's pipeline may modify stencil (`stencil_test_enable` with non-zero write mask).
    pub track_stencil_dirty: bool,
    /// True when ALL input attachments of the active subpass are tracked in `subpass_dirty`,
    /// allowing `sample_id_only_for_subpass_load` MSAA shaders to coalesce clean 8×8 tiles to 1×!
    pub subpass_inputs_use_dirty_mask: bool,
    pub populated_buf_masks: [u16; vrooom_jit::MAX_DESCRIPTOR_SETS],
    pub populated_img_masks: [u16; vrooom_jit::MAX_DESCRIPTOR_SETS],
    pub populated_samp_masks: [u16; vrooom_jit::MAX_DESCRIPTOR_SETS],
    pub ext_desc_refs: [Option<Arc<DescriptorSetExtStorage>>; vrooom_jit::MAX_DESCRIPTOR_SETS],
    /// O(1) Page-0 dynamic-offset overlay (`256 × 16 B = 4 KiB`) per extended set with active
    /// dynamic buffer offsets (all `*_DYNAMIC` buffers live on Page 0).
    pub ext_dyn_page0:
        [Option<Box<[DescriptorBufferBinding; DESC_PAGE_SIZE]>>; vrooom_jit::MAX_DESCRIPTOR_SETS],
    pub inline_ubo_refs: [Option<Arc<[u8; crate::device::MAX_INLINE_UBO_SLAB_BYTES]>>;
        vrooom_jit::MAX_DESCRIPTOR_SETS],
    pub db_embedded_refs:
        [Option<Arc<[vrooom_jit::DescriptorSamplerBinding]>>; vrooom_jit::MAX_DESCRIPTOR_SETS],
}

unsafe impl Send for GraphicsDrawState {}
unsafe impl Sync for GraphicsDrawState {}

impl GraphicsDrawState {
    /// Release retained descriptor `Arc`s and clear populated inline/extended/DB descriptor
    /// bindings at a quiescent CP point so idle-GPU `vkUpdateDescriptorSets` sees
    /// `Arc::strong_count == 1` and reused slots never carry dangling pointers.
    #[inline]
    pub fn clear_desc_refs(&mut self) {
        // Keep `ext_dyn_page0` POD scratch buffers warm across submits to avoid 4 KiB heap churn.
        crate::device::clear_populated_traditional_descriptors(
            &mut self.descriptors,
            &mut self.populated_buf_masks,
            &mut self.populated_img_masks,
            &mut self.populated_samp_masks,
            &mut self.ext_desc_refs,
            &mut self.inline_ubo_refs,
        );
        crate::device::clear_db_descriptors(&mut self.descriptors, &mut self.db_embedded_refs);
    }
}

impl Default for GraphicsDrawState {
    fn default() -> Self {
        Self {
            pipeline: None,
            descriptors: DescriptorTable::default(),
            push_constants: [0u8; MAX_PUSH_CONSTANT_BYTES],
            push_constants_size: 0,
            color_targets: [ActiveAttachment::default(); MAX_COLOR_ATTACHMENTS],
            color_blends: [ColorBlendState::default(); MAX_COLOR_ATTACHMENTS],
            color_target_count: 0,
            depth_target: ActiveAttachment::default(),
            blend_constants: [0.0; 4],
            line_stipple_enable: false,
            line_stipple_factor: 1,
            line_stipple_pattern: 0xFFFF,
            logic_op_enable: false,
            logic_op: sys::VK_LOGIC_OP_COPY,
            depth_test_enable: false,
            depth_write_enable: false,
            depth_compare_op: sys::VK_COMPARE_OP_LESS,
            depth_bounds: DepthBounds::DISABLED,
            stencil_test_enable: false,
            stencil_front: StencilFaceState::default(),
            stencil_back: StencilFaceState::default(),
            occlusion_query_counter: core::ptr::null(),
            occlusion_query_pool: None,
            fs_invocations_counter: core::ptr::null(),
            fs_invocations_pool: None,
            view_index: 0,
            early_z_fn: None,
            ds_wave_fn: None,
            rt_wave_fns: [None; MAX_COLOR_ATTACHMENTS],
            rt_tile_fns: [None; MAX_COLOR_ATTACHMENTS],
            color_cache_plans: [ColorCachePlan::UNCACHED; MAX_COLOR_ATTACHMENTS],
            depth_cache_disabled: false,
            clip_rect: PixelRect::default(),
            clip_rects: [PixelRect::default(); MAX_VIEWPORTS],
            viewport_count: 1,
            wave_width: 16,
            disable_hiz: false,
            rasterization_samples: 1,
            sample_locations: SampleLocations::SINGLE_CENTER,
            sample_locations_custom: false,
            sample_shading_enable: false,
            min_sample_shading: 0.0,
            sample_mask: u32::MAX,
            alpha_to_coverage_enable: false,
            alpha_to_one_enable: false,
            color0_replicate_packed: true,
            depth_replicate_packed: true,
            disable_packed_table: false,
            track_subpass_dirty: false,
            track_stencil_dirty: false,
            subpass_inputs_use_dirty_mask: false,
            populated_buf_masks: [0; vrooom_jit::MAX_DESCRIPTOR_SETS],
            populated_img_masks: [0; vrooom_jit::MAX_DESCRIPTOR_SETS],
            populated_samp_masks: [0; vrooom_jit::MAX_DESCRIPTOR_SETS],
            ext_desc_refs: core::array::from_fn(|_| None),
            ext_dyn_page0: core::array::from_fn(|_| None),
            inline_ubo_refs: core::array::from_fn(|_| None),
            db_embedded_refs: core::array::from_fn(|_| None),
        }
    }
}

/// Parameters for one parallel multi-threaded Geometry (VS + Clip + Setup) macro-chunk.
#[derive(Copy, Clone)]
pub struct GeomBatchParams {
    pub state_slot: usize,
    pub desc_ptr_for_vs: *const DescriptorTable,
    pub vbs: [ResolvedVertexBuffer; 16],
    pub vertex_bindings: [Option<VertexBindingDesc>; 16],
    pub vertex_attrs: [Option<VertexAttrDesc>; 16],
    pub vertex_attr_count: usize,
    pub ib_ptr: *const u8,
    pub ib_size: u64,
    pub ib_type: u32,
    pub indexed: bool,
    pub is_strip: bool,
    pub prim_restart: bool,
    pub first_elem: u32,
    pub base_vertex: i32,
    pub first_instance: u32,
    pub inst_offset: u32,
    pub draw_index: u32,
    pub instanced_mode: bool,
    pub verts_per_inst: u32,
    pub tris_per_inst: u32,
    pub chunk_tri_base: u32,
    pub chunk_tri_count: u32,
    pub shard_tris: u32,
    pub num_shards: u32,
    pub viewport: Viewport,
    pub clip_rect: PixelRect,
    pub cull_mode: CullMode,
    pub front_face: FrontFace,
    pub active_varyings: usize,
    pub depth_clamp: bool,
    pub depth_bias_enable: bool,
    pub depth_bias_constant: f32,
    pub depth_bias_slope: f32,
    pub depth_bias_clamp: f32,
    pub depth_res_r: f32,
    pub provoking_vertex_last: bool,
    pub kill_after_vs: bool,
    pub kill_after_setup: bool,
}

unsafe impl Send for GeomBatchParams {}
unsafe impl Sync for GeomBatchParams {}

impl Default for GeomBatchParams {
    fn default() -> Self {
        Self {
            state_slot: 0,
            desc_ptr_for_vs: core::ptr::null(),
            vbs: [ResolvedVertexBuffer::default(); 16],
            vertex_bindings: [None; 16],
            vertex_attrs: [None; 16],
            vertex_attr_count: 0,
            ib_ptr: core::ptr::null(),
            ib_size: 0,
            ib_type: 0,
            indexed: false,
            is_strip: false,
            prim_restart: false,
            first_elem: 0,
            base_vertex: 0,
            first_instance: 0,
            inst_offset: 0,
            draw_index: 0,
            instanced_mode: false,
            verts_per_inst: 0,
            tris_per_inst: 0,
            chunk_tri_base: 0,
            chunk_tri_count: 0,
            shard_tris: 1,
            num_shards: 0,
            viewport: Viewport::new(1, 1),
            clip_rect: PixelRect::default(),
            cull_mode: CullMode::None,
            front_face: FrontFace::CounterClockwise,
            active_varyings: 0,
            depth_clamp: false,
            depth_bias_enable: false,
            depth_bias_constant: 0.0,
            depth_bias_slope: 0.0,
            depth_bias_clamp: 0.0,
            depth_res_r: 0.0,
            provoking_vertex_last: false,
            kill_after_vs: false,
            kill_after_setup: false,
        }
    }
}

/// Compact 8-byte pre-binned triangle entry emitted directly by parallel geometry shards
/// into modulo-32 super-tile buckets (`bucket = st_idx & 31`), eliminating the ~1.8 KiB/tri
/// intermediate `TriangleSetup` copy on the CP thread.
#[repr(C)]
#[derive(Copy, Clone, Default)]
pub struct BinEmit {
    pub st_idx: u16,
    pub _pad: u16,
    pub tri_idx: u32,
}

/// Lock-free work-stealing 2-phase parallel Geometry + Super-Tile Binning batch hosted inside
/// `GraphicsArena`. Synchronized via `(active_gen, active_helpers, remaining_shards, remaining_bin_buckets)`.
pub struct ParallelGeomBatch {
    pub params: UnsafeCell<GeomBatchParams>,
    pub active_gen: CachePadded<AtomicU32>,
    pub active_helpers: CachePadded<AtomicU32>,
    pub next_shard: CachePadded<AtomicU32>,
    pub remaining_shards: CachePadded<AtomicU32>,
    pub next_bin_bucket: CachePadded<AtomicU32>,
    pub remaining_bin_buckets: CachePadded<AtomicU32>,
    pub next_gen_counter: CachePadded<AtomicU32>,
    /// Per-shard, per-bucket (`st_idx & 31`) compact `(st_idx, tri_idx)` lists populated in Phase A
    /// and merged in strict shard order `0..num_shards` by disjoint bucket workers in Phase B.
    pub shard_buckets: Box<[UnsafeCell<[Vec<BinEmit>; NUM_BIN_BUCKETS]>; MAX_GEOM_SHARDS]>,
    pub shard_bucket_masks: Box<[CachePadded<AtomicU32>; MAX_GEOM_SHARDS]>,
    /// Persistent per-bucket staging `open_blocks` (`NUM_BIN_BUCKETS × BUCKET_STS` = 64 KiB total),
    /// reset in O(dirty_count) at the end of Phase B to avoid stack memset overhead per draw.
    pub bucket_open_blocks:
        Box<[UnsafeCell<[u32; MAX_SUPER_TILES / NUM_BIN_BUCKETS]>; NUM_BIN_BUCKETS]>,
    /// Per-shard `(verts, clip_out, cull_empty, surv)` counters.
    pub stats: Box<[CachePadded<UnsafeCell<[u64; 4]>>; MAX_GEOM_SHARDS]>,
}

unsafe impl Send for ParallelGeomBatch {}
unsafe impl Sync for ParallelGeomBatch {}

impl ParallelGeomBatch {
    pub fn new() -> Self {
        let mut buckets: Vec<UnsafeCell<[Vec<BinEmit>; NUM_BIN_BUCKETS]>> =
            Vec::with_capacity(MAX_GEOM_SHARDS);
        let mut masks: Vec<CachePadded<AtomicU32>> = Vec::with_capacity(MAX_GEOM_SHARDS);
        let mut stats: Vec<CachePadded<UnsafeCell<[u64; 4]>>> = Vec::with_capacity(MAX_GEOM_SHARDS);
        for _ in 0..MAX_GEOM_SHARDS {
            buckets.push(UnsafeCell::new(core::array::from_fn(|_| {
                Vec::<BinEmit>::new()
            })));
            masks.push(CachePadded(AtomicU32::new(0)));
            stats.push(CachePadded(UnsafeCell::new([0u64; 4])));
        }
        let mut open_v: Vec<UnsafeCell<[u32; MAX_SUPER_TILES / NUM_BIN_BUCKETS]>> =
            Vec::with_capacity(NUM_BIN_BUCKETS);
        for _ in 0..NUM_BIN_BUCKETS {
            open_v.push(UnsafeCell::new(
                [NONE_IDX; MAX_SUPER_TILES / NUM_BIN_BUCKETS],
            ));
        }
        let buckets_raw = Box::into_raw(buckets.into_boxed_slice())
            as *mut [UnsafeCell<[Vec<BinEmit>; NUM_BIN_BUCKETS]>; MAX_GEOM_SHARDS];
        let masks_raw = Box::into_raw(masks.into_boxed_slice())
            as *mut [CachePadded<AtomicU32>; MAX_GEOM_SHARDS];
        let open_raw = Box::into_raw(open_v.into_boxed_slice())
            as *mut [UnsafeCell<[u32; MAX_SUPER_TILES / NUM_BIN_BUCKETS]>; NUM_BIN_BUCKETS];
        let stats_raw = Box::into_raw(stats.into_boxed_slice())
            as *mut [CachePadded<UnsafeCell<[u64; 4]>>; MAX_GEOM_SHARDS];
        Self {
            params: UnsafeCell::new(GeomBatchParams::default()),
            active_gen: CachePadded(AtomicU32::new(0)),
            active_helpers: CachePadded(AtomicU32::new(0)),
            next_shard: CachePadded(AtomicU32::new(0)),
            remaining_shards: CachePadded(AtomicU32::new(0)),
            next_bin_bucket: CachePadded(AtomicU32::new(0)),
            remaining_bin_buckets: CachePadded(AtomicU32::new(0)),
            next_gen_counter: CachePadded(AtomicU32::new(1)),
            shard_buckets: unsafe { Box::from_raw(buckets_raw) },
            shard_bucket_masks: unsafe { Box::from_raw(masks_raw) },
            bucket_open_blocks: unsafe { Box::from_raw(open_raw) },
            stats: unsafe { Box::from_raw(stats_raw) },
        }
    }
}

pub(super) const GEOM_CACHE_CAP: usize = 2048;
pub(super) const GEOM_CACHE_MASK: usize = GEOM_CACHE_CAP - 1;

pub(super) struct GeomWorkerScratch {
    pub(super) vertex_indices: Box<AlignedI32<64>>,
    pub(super) fetch_indices: [i64; 64],
    pub(super) in_attrs: Box<AlignedF32<{ MAX_VARYING_SCALARS * 64 }>>,
    pub(super) out_pos: Box<AlignedF32<{ 4 * 64 }>>,
    pub(super) out_attrs: Box<AlignedF32<{ MAX_VARYING_SCALARS * 64 }>>,
    pub(super) out_point_size: Box<AlignedF32<64>>,
    pub(super) out_clip_dist: Box<AlignedF32<{ 8 * 64 }>>,
    pub(super) out_cull_dist: Box<AlignedF32<{ 8 * 64 }>>,
    // Per-worker 2048-entry direct-mapped PostTransformCache for indexed TRIANGLE_LIST shards
    pub(super) vc_pos: Box<[[f32; 4]; GEOM_CACHE_CAP]>,
    pub(super) vc_outcode: Box<[u8; GEOM_CACHE_CAP]>,
    /// Screen-space `(fx, fy, z, 1/w)`, valid only where `vc_outcode` is 0.
    pub(super) vc_screen: Box<[(Fixed24_8, Fixed24_8, f32, f32); GEOM_CACHE_CAP]>,
    pub(super) vc_varyings: Box<[[f32; MAX_VARYING_SCALARS]; GEOM_CACHE_CAP]>,
    pub(super) vc_tag_vidx: Box<[i64; GEOM_CACHE_CAP]>,
    pub(super) vc_tag_gen: Box<[u32; GEOM_CACHE_CAP]>,
    pub(super) vc_pin_gen: Box<[u32; GEOM_CACHE_CAP]>,
    pub(super) vc_gen: u32,
    pub(super) vc_pin: u32,
    pub(super) pre_wave: Box<PretransformedWave>,
}

impl GeomWorkerScratch {
    pub(super) fn new() -> Self {
        Self {
            vertex_indices: Box::new(AlignedI32([0; 64])),
            fetch_indices: [0; 64],
            in_attrs: Box::new(AlignedF32([0.0; MAX_VARYING_SCALARS * 64])),
            out_pos: Box::new(AlignedF32([0.0; 4 * 64])),
            out_attrs: Box::new(AlignedF32([0.0; MAX_VARYING_SCALARS * 64])),
            out_point_size: Box::new(AlignedF32([1.0; 64])),
            out_clip_dist: Box::new(AlignedF32([0.0; 8 * 64])),
            out_cull_dist: Box::new(AlignedF32([0.0; 8 * 64])),
            vc_pos: vec![[0.0; 4]; GEOM_CACHE_CAP]
                .into_boxed_slice()
                .try_into()
                .unwrap(),
            vc_outcode: vec![0u8; GEOM_CACHE_CAP]
                .into_boxed_slice()
                .try_into()
                .unwrap(),
            vc_screen: vec![(Fixed24_8(0), Fixed24_8(0), 0.0, 0.0); GEOM_CACHE_CAP]
                .into_boxed_slice()
                .try_into()
                .unwrap(),
            vc_varyings: vec![[0.0; MAX_VARYING_SCALARS]; GEOM_CACHE_CAP]
                .into_boxed_slice()
                .try_into()
                .unwrap(),
            vc_tag_vidx: vec![0i64; GEOM_CACHE_CAP]
                .into_boxed_slice()
                .try_into()
                .unwrap(),
            vc_tag_gen: vec![0u32; GEOM_CACHE_CAP]
                .into_boxed_slice()
                .try_into()
                .unwrap(),
            vc_pin_gen: vec![0u32; GEOM_CACHE_CAP]
                .into_boxed_slice()
                .try_into()
                .unwrap(),
            vc_gen: 1,
            vc_pin: 1,
            pre_wave: Box::new(PretransformedWave::default()),
        }
    }

    #[inline]
    pub(super) fn begin_shard_cache(&mut self) -> u32 {
        self.vc_gen = self.vc_gen.wrapping_add(1);
        if self.vc_gen == 0 {
            self.vc_tag_gen.fill(0);
            self.vc_gen = 1;
        }
        self.vc_gen
    }

    #[inline]
    pub(super) fn next_pin(&mut self) -> u32 {
        self.vc_pin = self.vc_pin.wrapping_add(1);
        if self.vc_pin == 0 {
            self.vc_pin_gen.fill(0);
            self.vc_pin = 1;
        }
        self.vc_pin
    }
}

thread_local! {
    pub(super) static GEOM_SCRATCH: RefCell<Option<Box<GeomWorkerScratch>>> = const { RefCell::new(None) };
}

/// Parallel band-decomposed transfer/resolve workload dispatched onto `PipelineStage::Transfer`.
#[derive(Copy, Clone)]
pub enum TransferTask {
    None,
    ResolveColor {
        src: ActiveAttachment,
        dst: ActiveAttachment,
        area: PixelRect,
        use_fc: bool,
        use_pt: bool,
    },
    ResolveImageRegion {
        src_ptr: *const u8,
        src_stride: usize,
        src_sample_stride: usize,
        src_samples: u32,
        src_format: sys::VkFormat,
        src_bpp: usize,
        src_x0: usize,
        src_y0: usize,
        dst_ptr: *mut u8,
        dst_stride: usize,
        dst_format: sys::VkFormat,
        dst_bpp: usize,
        dst_x0: usize,
        dst_y0: usize,
        width: usize,
        height: usize,
    },
    ResolveDepthStencil {
        src: ActiveAttachment,
        dst: ActiveAttachment,
        area: PixelRect,
        depth_mode: sys::VkResolveModeFlagBits,
        stencil_mode: sys::VkResolveModeFlagBits,
        use_fc: bool,
    },
    ClearColor {
        att: ActiveAttachment,
        area: PixelRect,
        rgba: [f32; 4],
    },
    ClearColorDirtyTiles {
        att: ActiveAttachment,
        area: PixelRect,
        rgba: [f32; 4],
    },
    ClearStencilDirtyTiles {
        att: ActiveAttachment,
        area: PixelRect,
        stencil: u32,
    },
    ResolveFastClear {
        is_depth: bool,
        area: PixelRect,
    },
    ClearDepthStencil {
        att: ActiveAttachment,
        area: PixelRect,
        clear_depth: bool,
        depth: f32,
        clear_stencil: bool,
        stencil: u32,
    },
    FlushScreenTileCaches {
        opts: ScreenCacheFlushOpts,
    },
}

unsafe impl Send for TransferTask {}
unsafe impl Sync for TransferTask {}

/// Lock-free work-stealing horizontal-band parallel Transfer/Resolve batch hosted inside
/// `GraphicsArena`. Synchronized via `(active_gen, active_helpers, next_band, remaining_bands)`.
pub struct ParallelTransferBatch {
    pub task: UnsafeCell<TransferTask>,
    pub band_rows: UnsafeCell<i32>,
    pub num_bands: UnsafeCell<u32>,
    pub flush_st_indices: ZeroedArray<UnsafeCell<u16>, MAX_SUPER_TILES>,
    pub flush_count: UnsafeCell<u32>,
    pub flush_chunk_size: UnsafeCell<u32>,
    pub active_gen: CachePadded<AtomicU32>,
    pub active_helpers: CachePadded<AtomicU32>,
    pub next_band: CachePadded<AtomicU32>,
    pub remaining_bands: CachePadded<AtomicU32>,
    pub next_gen_counter: CachePadded<AtomicU32>,
}

unsafe impl Send for ParallelTransferBatch {}
unsafe impl Sync for ParallelTransferBatch {}

impl ParallelTransferBatch {
    pub fn new() -> Self {
        Self {
            task: UnsafeCell::new(TransferTask::None),
            band_rows: UnsafeCell::new(16),
            num_bands: UnsafeCell::new(0),
            flush_st_indices: unsafe { box_zeroed_array::<UnsafeCell<u16>, MAX_SUPER_TILES>() },
            flush_count: UnsafeCell::new(0),
            flush_chunk_size: UnsafeCell::new(1),
            active_gen: CachePadded(AtomicU32::new(0)),
            active_helpers: CachePadded(AtomicU32::new(0)),
            next_band: CachePadded(AtomicU32::new(0)),
            remaining_bands: CachePadded(AtomicU32::new(0)),
            next_gen_counter: CachePadded(AtomicU32::new(1)),
        }
    }
}
