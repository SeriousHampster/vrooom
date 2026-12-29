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

//! Spec-driven Vulkan 1.4 C-ABI bindings, ICD v7 dispatch, handle encoding,
//! command opcodes, and format metadata for VROOOM.

#[cfg(not(target_pointer_width = "64"))]
compile_error!("VROOOM requires a 64-bit target (non-dispatchable Vulkan handles are 64-bit).");

pub mod color_math;
pub mod generated;

pub use color_math::{
    f16_to_f32_bits, f32_to_f16_bits, f32_to_f16_rtz_bits, linear_to_srgb_u8, srgb_u8_to_linear,
    SRGB_TO_LINEAR_TABLE,
};
pub use generated::{cmd_opcodes, dispatch, extensions, formats, handles, sys};

use core::ffi::{c_char, c_void};

/// Pack a Vulkan API version (matches `VK_MAKE_API_VERSION`).
#[inline]
pub const fn vk_make_api_version(variant: u32, major: u32, minor: u32, patch: u32) -> u32 {
    (variant << 29) | (major << 22) | (minor << 12) | patch
}

#[inline]
pub const fn vk_api_version_major(version: u32) -> u32 {
    (version >> 22) & 0x7f
}

#[inline]
pub const fn vk_api_version_minor(version: u32) -> u32 {
    (version >> 12) & 0x3ff
}

#[inline]
pub const fn vk_api_version_patch(version: u32) -> u32 {
    version & 0xfff
}

pub const VK_API_VERSION_1_0: u32 = vk_make_api_version(0, 1, 0, 0);
pub const VK_API_VERSION_1_1: u32 = vk_make_api_version(0, 1, 1, 0);
pub const VK_API_VERSION_1_2: u32 = vk_make_api_version(0, 1, 2, 0);
pub const VK_API_VERSION_1_3: u32 = vk_make_api_version(0, 1, 3, 0);
pub const VK_API_VERSION_1_4: u32 = vk_make_api_version(0, 1, 4, 0);

/// Required first field of every Vulkan dispatchable object (`VkInstance`,
/// `VkPhysicalDevice`, `VkDevice`, `VkQueue`, `VkCommandBuffer`).
///
/// The Vulkan Loader checks for `ICD_LOADER_MAGIC` (`0x01CDC0DE`) and overwrites
/// this word with its own dispatch-table pointer.
#[repr(C)]
pub struct DispatchableHeader {
    pub loader_data: sys::VK_LOADER_DATA,
}

impl DispatchableHeader {
    #[inline]
    pub const fn new() -> Self {
        Self {
            loader_data: sys::VK_LOADER_DATA {
                loaderMagic: sys::ICD_LOADER_MAGIC as usize,
            },
        }
    }

    #[inline]
    pub fn has_loader_magic(&self) -> bool {
        let magic = unsafe { self.loader_data.loaderMagic };
        (magic & 0xffff_ffff) == (sys::ICD_LOADER_MAGIC as usize)
    }
}

impl Default for DispatchableHeader {
    fn default() -> Self {
        Self::new()
    }
}

/// 64-bit generational handle for non-dispatchable Vulkan objects.
///
/// Bit layout (never zero for valid handles, keeping `0 == VK_NULL_HANDLE`):
/// - bits 63..40 (24 bits): non-zero generation counter
/// - bits 39..32 ( 8 bits): `HandleKind` tag
/// - bits 31..0  (32 bits): slot index in fixed-size pool
#[repr(transparent)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct GenHandle(pub u64);

impl GenHandle {
    pub const NULL: Self = Self(0);

    #[inline]
    pub const fn pack(kind: handles::HandleKind, slot: u32, generation: u32) -> Self {
        let gen24 = (generation & 0x00ff_ffff) as u64;
        let gen24 = if gen24 == 0 { 1 } else { gen24 };
        let tag = (kind as u8) as u64;
        Self((gen24 << 40) | (tag << 32) | (slot as u64))
    }

    #[inline]
    pub const fn is_null(self) -> bool {
        self.0 == 0
    }

    #[inline]
    pub const fn slot(self) -> u32 {
        (self.0 & 0xffff_ffff) as u32
    }

    #[inline]
    pub const fn kind_raw(self) -> u8 {
        ((self.0 >> 32) & 0xff) as u8
    }

    #[inline]
    pub const fn generation(self) -> u32 {
        ((self.0 >> 40) & 0x00ff_ffff) as u32
    }

    #[inline]
    pub const fn matches_kind(self, kind: handles::HandleKind) -> bool {
        !self.is_null() && self.kind_raw() == (kind as u8)
    }

    /// Convert this 64-bit generational handle into a Vulkan C handle pointer (`*mut Vk*_T`).
    #[inline]
    pub fn into_raw_handle<T>(self) -> *mut T {
        self.0 as usize as *mut T
    }

    /// Recover a 64-bit generational handle from a Vulkan C handle pointer (`*mut Vk*_T`).
    #[inline]
    pub fn from_raw_handle<T>(ptr: *mut T) -> Self {
        Self(ptr as usize as u64)
    }
}

/// Copy a Rust UTF-8 string into a fixed-size Vulkan C string buffer with NUL termination.
pub fn write_vk_string(dst: &mut [c_char], src: &str) {
    dst.fill(0);
    if dst.is_empty() {
        return;
    }
    let bytes = src.as_bytes();
    let len = bytes.len().min(dst.len() - 1);
    for (d, &b) in dst.iter_mut().zip(bytes.iter()).take(len) {
        *d = b as c_char;
    }
    dst[len] = 0;
}

/// Maximum number of `pNext` nodes walked before terminating (prevents infinite loops on
/// cyclic `pNext` chains).
pub const MAX_PNEXT_CHAIN_DEPTH: usize = 256;

/// Walk a read-only `pNext` chain invoking `visitor` for every `VkBaseInStructure`.
///
/// Stops after [`MAX_PNEXT_CHAIN_DEPTH`] hops or on unaligned pointers to guard against
/// cyclic or corrupted `pNext` chains.
///
/// # Safety
/// Every node reachable from `p_next` must be a valid Vulkan struct beginning with
/// `VkBaseInStructure`.
pub unsafe fn walk_pnext(
    mut p_next: *const c_void,
    mut visitor: impl FnMut(*const sys::VkBaseInStructure),
) {
    let align = core::mem::align_of::<sys::VkBaseInStructure>();
    let mut hops = 0usize;
    while !p_next.is_null() && hops < MAX_PNEXT_CHAIN_DEPTH {
        if !(p_next as usize).is_multiple_of(align) {
            break;
        }
        let node = p_next as *const sys::VkBaseInStructure;
        visitor(node);
        p_next = (*node).pNext as *const c_void;
        hops += 1;
    }
}

/// Walk a mutable `pNext` chain invoking `visitor` for every `VkBaseOutStructure`.
///
/// Stops after [`MAX_PNEXT_CHAIN_DEPTH`] hops or on unaligned pointers to guard against
/// cyclic or corrupted `pNext` chains.
///
/// # Safety
/// Every node reachable from `p_next` must be a valid writable Vulkan struct beginning
/// with `VkBaseOutStructure`.
pub unsafe fn walk_pnext_mut(
    mut p_next: *mut c_void,
    mut visitor: impl FnMut(*mut sys::VkBaseOutStructure),
) {
    let align = core::mem::align_of::<sys::VkBaseOutStructure>();
    let mut hops = 0usize;
    while !p_next.is_null() && hops < MAX_PNEXT_CHAIN_DEPTH {
        if !(p_next as usize).is_multiple_of(align) {
            break;
        }
        let node = p_next as *mut sys::VkBaseOutStructure;
        let next = (*node).pNext as *mut c_void;
        visitor(node);
        p_next = next;
        hops += 1;
    }
}

/// Safely construct an immutable slice from raw FFI `(ptr, len)` after verifying non-null,
/// alignment, and `len * size_of::<T>() <= isize::MAX` (preventing immediate Rust UB).
///
/// # Safety
/// If `len > 0`, `ptr` must point to `len` initialized `T` values valid for `'a`.
#[inline]
pub unsafe fn checked_raw_slice<'a, T>(ptr: *const T, len: usize) -> Option<&'a [T]> {
    if len == 0 {
        return Some(&[]);
    }
    if ptr.is_null() || !(ptr as usize).is_multiple_of(core::mem::align_of::<T>()) {
        return None;
    }
    let byte_len = len.checked_mul(core::mem::size_of::<T>())?;
    if byte_len > isize::MAX as usize {
        return None;
    }
    Some(core::slice::from_raw_parts(ptr, len))
}

/// Safely construct a mutable slice from raw FFI `(ptr, len)` after verifying non-null,
/// alignment, and `len * size_of::<T>() <= isize::MAX` (preventing immediate Rust UB).
///
/// # Safety
/// If `len > 0`, `ptr` must point to `len` uniquely accessible initialized `T` values valid for `'a`.
#[inline]
pub unsafe fn checked_raw_slice_mut<'a, T>(ptr: *mut T, len: usize) -> Option<&'a mut [T]> {
    if len == 0 {
        return Some(&mut []);
    }
    if ptr.is_null() || !(ptr as usize).is_multiple_of(core::mem::align_of::<T>()) {
        return None;
    }
    let byte_len = len.checked_mul(core::mem::size_of::<T>())?;
    if byte_len > isize::MAX as usize {
        return None;
    }
    Some(core::slice::from_raw_parts_mut(ptr, len))
}

/// Storage bytes per pixel for depth/stencil formats in VROOOM's in-memory layout
/// (4 B aligned for `D16S8`/`D24S8`/`D32F`, 8 B aligned for `D32FS8`).
/// Single source of truth shared across `vrooom-rop`, `vrooom-tex`, and `vrooom-icd`.
#[inline]
pub const fn depth_stencil_bpp(fmt: sys::VkFormat) -> Option<u32> {
    match fmt {
        sys::VK_FORMAT_S8_UINT => Some(1),
        sys::VK_FORMAT_D16_UNORM => Some(2),
        sys::VK_FORMAT_D16_UNORM_S8_UINT
        | sys::VK_FORMAT_X8_D24_UNORM_PACK32
        | sys::VK_FORMAT_D24_UNORM_S8_UINT
        | sys::VK_FORMAT_D32_SFLOAT => Some(4),
        sys::VK_FORMAT_D32_SFLOAT_S8_UINT => Some(8),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gen_handle_roundtrip() {
        let h = GenHandle::pack(handles::HandleKind::Buffer, 42, 7);
        assert!(!h.is_null());
        assert!(h.matches_kind(handles::HandleKind::Buffer));
        assert!(!h.matches_kind(handles::HandleKind::Image));
        assert_eq!(h.slot(), 42);
        assert_eq!(h.generation(), 7);
    }

    #[test]
    fn dispatchable_header_magic() {
        let hdr = DispatchableHeader::new();
        assert!(hdr.has_loader_magic());
        assert_eq!(
            core::mem::size_of::<DispatchableHeader>(),
            core::mem::size_of::<*mut c_void>()
        );
    }

    #[test]
    fn generated_format_metadata() {
        let rgba8 = formats::format_info(sys::VK_FORMAT_R8G8B8A8_UNORM).expect("RGBA8 present");
        assert_eq!(rgba8.block_size, 4);
        assert_eq!(rgba8.component_count, 4);
        assert!(!rgba8.is_srgb);
        assert!(!rgba8.is_compressed);

        let d32 = formats::format_info(sys::VK_FORMAT_D32_SFLOAT).expect("D32F present");
        assert!(d32.is_depth);
        assert!(!d32.is_stencil);
    }

    #[test]
    fn generated_cmd_opcodes() {
        let draw = cmd_opcodes::CmdOpcode::Draw;
        assert_eq!(draw.meta().vk_name, "vkCmdDraw");
        assert_ne!(draw.meta().queues & cmd_opcodes::QUEUE_GRAPHICS, 0);
        assert_eq!(cmd_opcodes::CmdOpcode::from_u16(draw as u16), Some(draw));
    }
}
