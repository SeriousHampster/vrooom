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

//! VROOOM fixed-size binary command token stream, recorder, and direct-threaded
//! limited-tail-call command buffer executor.

use core::mem::size_of;
use vrooom_vk::cmd_opcodes::CmdOpcode;

/// Default fixed chunk size for command buffer token storage (128 KiB; fits max 64 KiB UpdateBuffer).
pub const TOKEN_CHUNK_BYTES: usize = 128 * 1024;

/// Opaque type-erased command handler function pointer baked directly into each `TokenHeader`
/// at command buffer recording time (zero `CmdOpcode::from_u16` or `match` dispatch on replay).
#[repr(transparent)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct CmdFnPtr(pub *const ());

unsafe impl Sync for CmdFnPtr {}
unsafe impl Send for CmdFnPtr {}

impl CmdFnPtr {
    pub const NULL: Self = Self(core::ptr::null());
}

/// 16-byte aligned header preceding every command token in a `TokenChunk`.
/// Stores the direct handler function pointer (`handler`) resolved from a static
/// `[CmdFnPtr; CmdOpcode::COUNT]` table at recording time, plus the original `opcode`,
/// `flags`, and aligned `byte_len` (including header).
#[repr(C, align(8))]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct TokenHeader {
    pub handler: CmdFnPtr,
    pub opcode: u16,
    pub flags: u16,
    pub byte_len: u32,
}

impl TokenHeader {
    #[inline]
    pub fn opcode_enum(&self) -> Option<CmdOpcode> {
        CmdOpcode::from_u16(self.opcode)
    }
}

/// 64-byte-aligned 128 KiB command token slab so every 8-byte-aligned `TokenHeader` and
/// POD payload inside a slab satisfies Rust/CPU alignment invariants (eliminating align-1 UB).
#[repr(align(64))]
struct AlignedTokenSlab([u8; TOKEN_CHUNK_BYTES]);

/// Pre-allocated chained fixed-size command token slabs belonging to a `VkCommandPool`.
/// Starts with a single 128 KiB slab (zero alloc on typical CBs and on CB reuse after `reset`),
/// transparently chaining additional 128 KiB slabs for huge command buffers (e.g. `record_many_draws`).
///
/// Every slab is always terminated immediately after its last written token by a 16-byte
/// `end_sentinel` `TokenHeader` so direct-threaded execution runs with zero per-token
/// bounds checks and remains 100% immutable across repeated command buffer replays.
#[repr(align(64))]
pub struct TokenChunk {
    slabs: Vec<Box<AlignedTokenSlab>>,
    slab_used: Vec<usize>,
    slab_tokens: Vec<usize>,
    active_slab: usize,
    dispatch_table: Option<&'static [CmdFnPtr; CmdOpcode::COUNT]>,
    end_sentinel: CmdFnPtr,
    /// Latched true if any `push_pod*` failed due to slab OOM or oversized payload;
    /// inspected in `vkEndCommandBuffer` to return `VK_ERROR_OUT_OF_HOST_MEMORY`.
    pub oom_or_overflow: bool,
}

impl TokenChunk {
    const USABLE_SLAB_BYTES: usize = TOKEN_CHUNK_BYTES - size_of::<TokenHeader>();

    fn try_alloc_slab() -> Option<Box<AlignedTokenSlab>> {
        let layout = std::alloc::Layout::new::<AlignedTokenSlab>();
        let ptr = unsafe { std::alloc::alloc_zeroed(layout) as *mut AlignedTokenSlab };
        if ptr.is_null() {
            None
        } else {
            Some(unsafe { Box::from_raw(ptr) })
        }
    }

    fn alloc_slab() -> Box<AlignedTokenSlab> {
        let layout = std::alloc::Layout::new::<AlignedTokenSlab>();
        Self::try_alloc_slab().unwrap_or_else(|| std::alloc::handle_alloc_error(layout))
    }

    #[inline(always)]
    fn write_sentinel(&mut self, slab: usize, off: usize) {
        let hdr = TokenHeader {
            handler: self.end_sentinel,
            opcode: 0,
            flags: 0,
            byte_len: 0,
        };
        unsafe {
            core::ptr::write(
                self.slabs[slab].0.as_mut_ptr().add(off) as *mut TokenHeader,
                hdr,
            );
        }
    }

    /// Deep-copy all active recorded slabs (including trailing end sentinels) into an independent
    /// immutable snapshot so secondary command buffers cannot UAF if reset/freed before submission.
    pub fn try_clone_active(&self) -> Option<Self> {
        let count = (self.active_slab + 1).min(self.slabs.len());
        let mut slabs = Vec::with_capacity(count);
        let mut slab_used = Vec::with_capacity(count);
        let mut slab_tokens = Vec::with_capacity(count);
        for s in 0..count {
            let mut dst = Self::try_alloc_slab()?;
            let used = self.slab_used[s].min(Self::USABLE_SLAB_BYTES);
            let copy_len = used + size_of::<TokenHeader>();
            dst.0[..copy_len].copy_from_slice(&self.slabs[s].0[..copy_len]);
            slabs.push(dst);
            slab_used.push(used);
            slab_tokens.push(self.slab_tokens[s]);
        }
        Some(Self {
            slabs,
            slab_used,
            slab_tokens,
            active_slab: count.saturating_sub(1),
            dispatch_table: self.dispatch_table,
            end_sentinel: self.end_sentinel,
            oom_or_overflow: self.oom_or_overflow,
        })
    }

    pub fn new_boxed() -> Self {
        let mut s = Self {
            slabs: vec![Self::alloc_slab()],
            slab_used: vec![0],
            slab_tokens: vec![0],
            active_slab: 0,
            dispatch_table: None,
            end_sentinel: CmdFnPtr::NULL,
            oom_or_overflow: false,
        };
        s.write_sentinel(0, 0);
        s
    }

    /// Create a `TokenChunk` configured for direct-threaded execution: every recorded token
    /// bakes `table[opcode as usize]` into `TokenHeader::handler`, and every slab is terminated
    /// by `end_sentinel`.
    pub fn new_with_dispatch(
        table: &'static [CmdFnPtr; CmdOpcode::COUNT],
        end_sentinel: CmdFnPtr,
    ) -> Self {
        Self::try_new_with_dispatch(table, end_sentinel).expect("TokenChunk initial slab OOM")
    }

    /// Fallible constructor returning `None` on host OOM (routed to `VK_ERROR_OUT_OF_HOST_MEMORY`).
    pub fn try_new_with_dispatch(
        table: &'static [CmdFnPtr; CmdOpcode::COUNT],
        end_sentinel: CmdFnPtr,
    ) -> Option<Self> {
        let slab = Self::try_alloc_slab()?;
        let mut s = Self {
            slabs: vec![slab],
            slab_used: vec![0],
            slab_tokens: vec![0],
            active_slab: 0,
            dispatch_table: Some(table),
            end_sentinel,
            oom_or_overflow: false,
        };
        s.write_sentinel(0, 0);
        Some(s)
    }

    #[inline]
    pub fn reset(&mut self) {
        self.slab_used.fill(0);
        self.slab_tokens.fill(0);
        self.active_slab = 0;
        self.oom_or_overflow = false;
        self.write_sentinel(0, 0);
    }

    #[inline]
    pub fn used_bytes(&self) -> usize {
        self.slab_used[..=self.active_slab].iter().sum()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.active_slab == 0 && self.slab_used[0] == 0
    }

    #[inline]
    pub fn remaining_bytes(&self) -> usize {
        Self::USABLE_SLAB_BYTES.saturating_sub(self.slab_used[self.active_slab])
    }

    #[inline]
    pub fn has_dispatch_table(&self) -> bool {
        self.dispatch_table.is_some()
    }

    #[inline]
    pub fn slab_ptr(&self, idx: usize) -> *const u8 {
        self.slabs[idx].0.as_ptr()
    }

    #[inline]
    pub fn slab_token_count(&self, idx: usize) -> usize {
        self.slab_tokens[idx]
    }

    fn ensure_space(&mut self, total: usize) -> bool {
        if total > Self::USABLE_SLAB_BYTES {
            self.oom_or_overflow = true;
            return false;
        }
        if total <= self.remaining_bytes() {
            return true;
        }
        // Current slab already ends with `end_sentinel` at `slab_used[active_slab]`.
        let next_slab = self.active_slab + 1;
        if next_slab >= self.slabs.len() {
            let Some(new_slab) = Self::try_alloc_slab() else {
                self.oom_or_overflow = true;
                return false;
            };
            if self.slabs.try_reserve(1).is_err()
                || self.slab_used.try_reserve(1).is_err()
                || self.slab_tokens.try_reserve(1).is_err()
            {
                self.oom_or_overflow = true;
                return false;
            }
            self.slabs.push(new_slab);
            self.slab_used.push(0);
            self.slab_tokens.push(0);
        } else {
            self.slab_used[next_slab] = 0;
            self.slab_tokens[next_slab] = 0;
        }
        self.active_slab = next_slab;
        self.write_sentinel(next_slab, 0);
        true
    }

    /// Append a command token with an inline `Copy` POD payload.
    pub fn push_pod<T: Copy>(&mut self, opcode: CmdOpcode, flags: u16, payload: &T) -> bool {
        let payload_len = size_of::<T>();
        let Some(raw_total) = size_of::<TokenHeader>().checked_add(payload_len) else {
            self.oom_or_overflow = true;
            return false;
        };
        let total = align_up_8(raw_total);
        if !self.ensure_space(total) {
            return false;
        }
        let handler = match self.dispatch_table {
            Some(t) => t[opcode as usize],
            None => CmdFnPtr::NULL,
        };
        let header = TokenHeader {
            handler,
            opcode: opcode as u16,
            flags,
            byte_len: total as u32,
        };
        let slab = self.active_slab;
        let used = self.slab_used[slab];
        let dst = &mut self.slabs[slab].0[used..used + total];
        unsafe {
            core::ptr::copy_nonoverlapping(
                (&header as *const TokenHeader) as *const u8,
                dst.as_mut_ptr(),
                size_of::<TokenHeader>(),
            );
            if payload_len > 0 {
                core::ptr::copy_nonoverlapping(
                    (payload as *const T) as *const u8,
                    dst.as_mut_ptr().add(size_of::<TokenHeader>()),
                    payload_len,
                );
            }
        }
        let next_used = used + total;
        self.slab_used[slab] = next_used;
        self.slab_tokens[slab] += 1;
        self.write_sentinel(slab, next_used);
        true
    }

    /// Append a command token with an inline `Copy` POD payload followed by raw trailing bytes.
    pub fn push_pod_with_bytes<T: Copy>(
        &mut self,
        opcode: CmdOpcode,
        flags: u16,
        payload: &T,
        extra: &[u8],
    ) -> bool {
        let payload_len = size_of::<T>();
        let Some(raw_total) = size_of::<TokenHeader>()
            .checked_add(payload_len)
            .and_then(|v| v.checked_add(extra.len()))
        else {
            self.oom_or_overflow = true;
            return false;
        };
        let total = align_up_8(raw_total);
        if !self.ensure_space(total) {
            return false;
        }
        let handler = match self.dispatch_table {
            Some(t) => t[opcode as usize],
            None => CmdFnPtr::NULL,
        };
        let header = TokenHeader {
            handler,
            opcode: opcode as u16,
            flags,
            byte_len: total as u32,
        };
        let slab = self.active_slab;
        let used = self.slab_used[slab];
        let dst = &mut self.slabs[slab].0[used..used + total];
        unsafe {
            core::ptr::copy_nonoverlapping(
                (&header as *const TokenHeader) as *const u8,
                dst.as_mut_ptr(),
                size_of::<TokenHeader>(),
            );
            if payload_len > 0 {
                core::ptr::copy_nonoverlapping(
                    (payload as *const T) as *const u8,
                    dst.as_mut_ptr().add(size_of::<TokenHeader>()),
                    payload_len,
                );
            }
            if !extra.is_empty() {
                core::ptr::copy_nonoverlapping(
                    extra.as_ptr(),
                    dst.as_mut_ptr().add(size_of::<TokenHeader>() + payload_len),
                    extra.len(),
                );
            }
        }
        let next_used = used + total;
        self.slab_used[slab] = next_used;
        self.slab_tokens[slab] += 1;
        self.write_sentinel(slab, next_used);
        true
    }

    pub fn cursor(&self) -> TokenCursor<'_> {
        TokenCursor {
            data: &self.slabs[0].0[..self.slab_used[0]],
            offset: 0,
        }
    }

    #[inline]
    pub fn active_slab_count(&self) -> usize {
        self.active_slab + 1
    }

    #[inline]
    pub fn slab_cursor(&self, idx: usize) -> TokenCursor<'_> {
        TokenCursor {
            data: &self.slabs[idx].0[..self.slab_used[idx]],
            offset: 0,
        }
    }
}

#[inline]
const fn align_up_8(n: usize) -> usize {
    (n + 7) & !7
}

#[derive(Copy, Clone, Debug)]
pub struct TokenPacket<'a> {
    pub header: TokenHeader,
    pub payload: &'a [u8],
}

impl<'a> TokenPacket<'a> {
    /// Read a `Copy` POD payload from this token packet.
    ///
    /// # Safety
    /// Caller must ensure `T` matches the payload type written for `self.header.opcode`.
    pub unsafe fn read_pod<T: Copy>(&self) -> Option<T> {
        if self.payload.len() < size_of::<T>() {
            return None;
        }
        Some(core::ptr::read_unaligned(self.payload.as_ptr() as *const T))
    }
}

pub struct TokenCursor<'a> {
    data: &'a [u8],
    offset: usize,
}

impl<'a> Iterator for TokenCursor<'a> {
    type Item = TokenPacket<'a>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.offset + size_of::<TokenHeader>() > self.data.len() {
            return None;
        }
        let header = unsafe {
            core::ptr::read_unaligned(self.data.as_ptr().add(self.offset) as *const TokenHeader)
        };
        let len = header.byte_len as usize;
        if len < size_of::<TokenHeader>() || self.offset + len > self.data.len() {
            self.offset = self.data.len();
            return None;
        }
        let payload = &self.data[self.offset + size_of::<TokenHeader>()..self.offset + len];
        self.offset += len;
        Some(TokenPacket { header, payload })
    }
}

// Representative inline POD payloads for core draw/dispatch tokens.

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct CmdBindPipelinePayload {
    pub bind_point: u32,
    pub pipeline_handle: u64,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct CmdDrawPayload {
    pub vertex_count: u32,
    pub instance_count: u32,
    pub first_vertex: u32,
    pub first_instance: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct CmdDispatchPayload {
    pub group_count_x: u32,
    pub group_count_y: u32,
    pub group_count_z: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct CmdDispatchBasePayload {
    pub base_group_x: u32,
    pub base_group_y: u32,
    pub base_group_z: u32,
    pub group_count_x: u32,
    pub group_count_y: u32,
    pub group_count_z: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct CmdBindDescriptorSetsPayload {
    pub bind_point: u32,
    pub first_set: u32,
    pub set_count: u32,
    pub dynamic_offset_count: u32,
    pub sets: [u64; 8],
    pub dynamic_offsets: [u32; 32],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct CmdBindDescriptorBuffersPayload {
    pub count: u32,
    pub _pad: u32,
    pub addrs: [u64; 8],
    pub usages: [u32; 8],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct CmdSetDescriptorBufferOffsetsPayload {
    pub bind_point: u32,
    pub first_set: u32,
    pub set_count: u32,
    pub _pad: u32,
    pub buffer_indices: [u32; 8],
    pub offsets: [u64; 8],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct CmdBindDescriptorBufferEmbeddedSamplersPayload {
    pub bind_point: u32,
    pub set: u32,
    pub layout_ptr: u64,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct CmdPushConstantsPayload {
    pub stage_flags: u32,
    pub offset: u32,
    pub size: u32,
    pub data: [u8; 256],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct CmdPipelineBarrierPayload {
    pub src_stage_mask: u64,
    pub dst_stage_mask: u64,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct CmdCopyBufferPayload {
    pub src_buffer: u64,
    pub dst_buffer: u64,
    pub src_offset: u64,
    pub dst_offset: u64,
    pub size: u64,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct CmdFillBufferPayload {
    pub dst_buffer: u64,
    pub dst_offset: u64,
    pub size: u64,
    pub data: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct CmdBeginRenderPassPayload {
    pub render_pass: u64,
    pub framebuffer: u64,
    pub render_area: [i32; 4],
    pub clear_value_count: u32,
    pub has_subpass_sample_locations: u32,
    /// Raw 16-byte `VkClearValue` entries indexed by render-pass attachment index (`0..16`).
    pub clear_values: [[u32; 4]; 16],
    /// Bitmask of subpasses `0..8` carrying `VkSubpassSampleLocationsEXT` overrides.
    pub subpass_sample_loc_mask: u32,
    /// `VK_KHR_imageless_framebuffer`: non-zero count of `VkRenderPassAttachmentBeginInfo::pAttachments`.
    pub override_attachment_count: u32,
    /// Override `VkImageView` handles for imageless framebuffers.
    pub override_attachments: [u64; 16],
    /// Sample count (`1` or `4`) per subpass override.
    pub subpass_sample_locs_count: [u8; 8],
    /// Programmable `(x, y)` sample coordinates per subpass (`[subpass][sample][x,y]`).
    pub subpass_sample_locs: [[[f32; 2]; 4]; 8],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct CmdBeginRenderingPayload {
    pub color_image_views: [u64; 8],
    pub color_resolve_views: [u64; 8],
    pub color_resolve_modes: [u32; 8],
    pub color_store_ops: [u32; 8],
    pub depth_image_view: u64,
    pub depth_resolve_view: u64,
    pub stencil_resolve_view: u64,
    pub depth_resolve_mode: u32,
    pub stencil_resolve_mode: u32,
    pub depth_store_op: u32,
    pub stencil_store_op: u32,
    pub render_area: [i32; 4],
    pub color_count: u32,
    pub color_load_ops: [u32; 8],
    pub depth_load_op: u32,
    pub stencil_load_op: u32,
    pub clear_stencil: u32,
    pub clear_colors: [[f32; 4]; 8],
    pub clear_depth: f32,
    pub has_depth: u32,
    pub has_stencil: u32,
    pub layer_count: u32,
    pub rendering_flags: u32,
    pub view_mask: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct CmdSetViewportPayload {
    pub index: u32,
    /// Non-zero when issued by `vkCmdSetViewportWithCount`: sets dynamic viewport count.
    pub with_count: u32,
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
    pub min_depth: f32,
    pub max_depth: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct CmdSetScissorPayload {
    pub index: u32,
    /// Non-zero when issued by `vkCmdSetScissorWithCount`: sets dynamic scissor count.
    pub with_count: u32,
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct CmdBindVertexBuffersPayload {
    pub first_binding: u32,
    pub binding_count: u32,
    pub buffers: [u64; 16],
    pub offsets: [u64; 16],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct CmdBindVertexBuffers2Payload {
    pub first_binding: u32,
    pub binding_count: u32,
    pub has_sizes: u32,
    pub has_strides: u32,
    pub buffers: [u64; 16],
    pub offsets: [u64; 16],
    pub sizes: [u64; 16],
    pub strides: [u64; 16],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct DynVertexBinding {
    pub binding: u32,
    pub stride: u32,
    pub input_rate: u32,
    pub divisor: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct DynVertexAttr {
    pub location: u32,
    pub binding: u32,
    pub format: u32,
    pub offset: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct CmdSetVertexInputPayload {
    pub binding_count: u32,
    pub attr_count: u32,
    pub bindings: [DynVertexBinding; 16],
    pub attrs: [DynVertexAttr; 16],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct CmdSetDepthBoundsPayload {
    pub min_depth_bounds: f32,
    pub max_depth_bounds: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct CmdSetLineStipplePayload {
    pub factor: u32,
    pub pattern: u16,
    pub _pad: u16,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct CmdSetRenderingAttachmentLocationsPayload {
    pub has_locations: u32,
    pub count: u32,
    pub locations: [u32; 8],
}

/// `vkCmdSetColorWriteMaskEXT`: `masks[..attachment_count]` apply from
/// `first_attachment`; the recorder clamps the range to the array.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct CmdSetColorWriteMaskPayload {
    pub first_attachment: u32,
    pub attachment_count: u32,
    pub masks: [u8; 8],
}

/// `vkCmdSetColorWriteEnableEXT`: replaces the disable bits of the first
/// `attachment_count` attachments; the recorder clamps the count to 8.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct CmdSetColorWriteEnablePayload {
    pub attachment_count: u32,
    pub disable_mask: u32,
}

/// `vkCmdSetColorBlend{Enable,Equation}EXT`, ranged like [`CmdSetColorWriteMaskPayload`].
/// An equation is `[src, dst, op]` for color, then the same for alpha.
#[repr(C)]
#[derive(Copy, Clone)]
pub struct CmdSetColorBlendPayload<T> {
    pub first_attachment: u32,
    pub attachment_count: u32,
    pub values: [T; 8],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct CmdPushDescriptorSetHeader {
    pub bind_point: u32,
    pub set: u32,
    /// Pointer to `DescriptorSetLayoutState` pinned by `VrooomCommandBuffer::kept_push_layouts`
    /// (and propagated into `kept_secondaries`), or `0` if none.
    pub layout_ptr: u64,
    pub layout_id: u64,
    /// `CpShared::mem_free_epoch` observed at record time (used under `--features hardened`
    /// to revalidate recorded device pointers if memory was freed before CP execution).
    pub record_mem_free_epoch: u64,
    pub entry_count: u32,
    pub _pad: u32,
}

pub const PUSH_WRITE_BUFFER: u8 = 0;
pub const PUSH_WRITE_IMAGE: u8 = 1;
pub const PUSH_WRITE_SAMPLER: u8 = 2;
pub const PUSH_WRITE_INLINE_UBO: u8 = 3;
pub const PUSH_WRITE_ACCEL_STRUCT: u8 = 4;
pub const PUSH_WRITE_COMBINED_IMAGE_SAMPLER: u8 = 5;

pub const PUSH_FLAG_HAS_IMAGE: u8 = 1 << 0;
pub const PUSH_FLAG_HAS_SAMPLER: u8 = 1 << 1;

/// 16-byte aligned record header preceding each record-time resolved push-descriptor write
/// inside a `CmdOpcode::PushDescriptorSet` payload stream. Followed by `byte_len` bytes of
/// payload padded to an 8-byte boundary.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct PushWriteRecordHeader {
    pub kind: u8,
    pub flags: u8,
    pub _pad: u16,
    pub dst_binding: u32,
    pub dst_array_elem: u32,
    pub byte_len: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct PushBufferPayload {
    pub ptr: u64,
    pub size: u64,
    pub avail: u64,
    pub whole: u8,
    pub _pad: [u8; 7],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct PushAccelPayload {
    pub ptr: u64,
    pub size: u64,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct CmdBindIndexBufferPayload {
    pub buffer: u64,
    pub offset: u64,
    pub size: u64,
    pub index_type: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct CmdDrawIndexedPayload {
    pub index_count: u32,
    pub instance_count: u32,
    pub first_index: u32,
    pub vertex_offset: i32,
    pub first_instance: u32,
    pub _pad: u32,
}

/// `VkPhysicalDeviceMultiDrawPropertiesEXT::maxMultiDrawCount`: what the driver reports, and
/// the most draws it records for one `vkCmdDrawMulti*EXT`.
pub const MAX_MULTI_DRAW_COUNT: u32 = 2048;

/// Largest number of `VK_EXT_multi_draw` entries carried by one token.
pub const MULTI_DRAW_TOKEN_MAX: u32 = 1024;

/// Header of a `DrawMulti*EXT` token, followed by `draw_count` [`CmdMultiDrawEntry`].
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct CmdDrawMultiPayload {
    pub instance_count: u32,
    pub first_instance: u32,
    pub first_draw_index: u32,
    pub draw_count: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct CmdMultiDrawEntry {
    pub first: u32,
    pub count: u32,
    pub vertex_offset: i32,
}

impl CmdDrawMultiPayload {
    /// Decode the entries that follow this header, each with its `DrawIndex`. The token length
    /// is padded to 8 bytes, so the count comes from the header, clamped to the bytes present.
    pub fn entries(self, tail: &[u8]) -> impl Iterator<Item = (u32, CmdMultiDrawEntry)> + '_ {
        let (entries, _) = tail.as_chunks::<{ size_of::<CmdMultiDrawEntry>() }>();
        let entries = entries.iter().take(self.draw_count as usize);
        entries.enumerate().map(move |(i, bytes)| {
            // SAFETY: `bytes` holds exactly one entry, and every bit pattern is valid for it.
            let entry = unsafe { bytes.as_ptr().cast::<CmdMultiDrawEntry>().read_unaligned() };
            (self.first_draw_index.wrapping_add(i as u32), entry)
        })
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct CmdDrawIndirectPayload {
    pub buffer: u64,
    pub offset: u64,
    pub draw_count: u32,
    pub stride: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct CmdDrawIndirectCountPayload {
    pub buffer: u64,
    pub offset: u64,
    pub count_buffer: u64,
    pub count_buffer_offset: u64,
    pub max_draw_count: u32,
    pub stride: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct CmdDispatchIndirectPayload {
    pub buffer: u64,
    pub offset: u64,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct CmdCopyImageToBufferPayload {
    pub src_image: u64,
    pub dst_buffer: u64,
    pub buffer_offset: u64,
    pub buffer_row_length: u32,
    pub buffer_image_height: u32,
    pub image_offset: [i32; 3],
    pub image_extent: [u32; 3],
    pub mip_level: u32,
    pub base_array_layer: u32,
    pub layer_count: u32,
    pub aspect_mask: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct CmdCopyBufferToImagePayload {
    pub src_buffer: u64,
    pub dst_image: u64,
    pub buffer_offset: u64,
    pub buffer_row_length: u32,
    pub buffer_image_height: u32,
    pub image_offset: [i32; 3],
    pub image_extent: [u32; 3],
    pub mip_level: u32,
    pub base_array_layer: u32,
    pub layer_count: u32,
    pub aspect_mask: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct CmdCopyImagePayload {
    pub src_image: u64,
    pub dst_image: u64,
    pub src_mip_level: u32,
    pub src_base_layer: u32,
    pub dst_mip_level: u32,
    pub dst_base_layer: u32,
    pub layer_count: u32,
    pub dst_layer_count: u32,
    pub src_offset: [i32; 3],
    pub dst_offset: [i32; 3],
    pub extent: [u32; 3],
    pub src_aspect_mask: u16,
    pub dst_aspect_mask: u16,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct CmdBlitImagePayload {
    pub src_image: u64,
    pub dst_image: u64,
    pub src_mip_level: u32,
    pub src_base_layer: u32,
    pub dst_mip_level: u32,
    pub dst_base_layer: u32,
    pub layer_count: u32,
    pub filter: u32,
    pub aspect_mask: u32,
    pub src_offsets: [[i32; 3]; 2],
    pub dst_offsets: [[i32; 3]; 2],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct CmdResolveImagePayload {
    pub src_image: u64,
    pub dst_image: u64,
    pub src_mip_level: u32,
    pub src_base_layer: u32,
    pub dst_mip_level: u32,
    pub dst_base_layer: u32,
    pub layer_count: u32,
    pub dst_layer_count: u32,
    pub src_offset: [i32; 3],
    pub dst_offset: [i32; 3],
    pub extent: [u32; 3],
    pub aspect_mask: u32,
    pub resolve_mode: u32,
    pub stencil_resolve_mode: u32,
    pub resolve_flags: u32,
    pub _pad3: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct CmdSetSampleLocationsPayload {
    pub samples_per_pixel: u32,
    pub _pad: u32,
    pub coords: [[f32; 2]; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct CmdUpdateBufferHeader {
    pub dst_buffer: u64,
    pub dst_offset: u64,
    pub data_size: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct CmdClearColorImagePayload {
    pub image: u64,
    pub color: [f32; 4],
    pub base_mip_level: u32,
    pub level_count: u32,
    pub base_array_layer: u32,
    pub layer_count: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct CmdClearDepthStencilImagePayload {
    pub image: u64,
    pub depth: f32,
    pub stencil: u32,
    pub aspect_mask: u32,
    pub base_mip_level: u32,
    pub level_count: u32,
    pub base_array_layer: u32,
    pub layer_count: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ClearAttachmentEntry {
    pub aspect_mask: u32,
    pub color_attachment: u32,
    pub clear_color: [f32; 4],
    pub clear_depth: f32,
    pub clear_stencil: u32,
}

impl Default for ClearAttachmentEntry {
    fn default() -> Self {
        Self {
            aspect_mask: 0,
            color_attachment: 0,
            clear_color: [0.0; 4],
            clear_depth: 1.0,
            clear_stencil: 0,
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct CmdClearAttachmentsPayload {
    pub attachment_count: u32,
    pub rect_count: u32,
    pub attachments: [ClearAttachmentEntry; 9],
    pub rects: [[i32; 4]; 16],
    /// `[base_array_layer, layer_count]` per clear rect.
    pub rect_layers: [[u32; 2]; 16],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct CmdSetDepthBiasPayload {
    pub constant_factor: f32,
    pub clamp: f32,
    pub slope_factor: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct CmdSetStencilFaceValPayload {
    pub face_mask: u32,
    pub value: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct CmdSetStencilOpPayload {
    pub face_mask: u32,
    pub fail_op: u32,
    pub pass_op: u32,
    pub depth_fail_op: u32,
    pub compare_op: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct CmdQueryPayload {
    pub query_pool: u64,
    pub first_query: u32,
    pub query_count: u32,
    pub flags: u32,
    pub index: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct CmdCopyQueryPoolResultsPayload {
    pub query_pool: u64,
    pub dst_buffer: u64,
    pub dst_offset: u64,
    pub stride: u64,
    pub first_query: u32,
    pub query_count: u32,
    pub flags: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct CmdEventPayload {
    pub event: u64,
    pub stage_mask: u64,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct CmdWaitEventsPayload {
    pub event_count: u32,
    pub _pad: u32,
    pub events: [u64; 16],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct CmdExecuteCommandsPayload {
    pub count: u32,
    pub _pad: u32,
    pub cbs: [u64; 32],
}

// ---- VK_KHR_device_address_commands payloads ----

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct CmdBindIndexBuffer3Payload {
    pub address: u64,
    pub size: u64,
    pub index_type: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct CmdBindVertexBuffers3Payload {
    pub first_binding: u32,
    pub binding_count: u32,
    pub set_stride_mask: u32,
    pub _pad: u32,
    pub addresses: [u64; 16],
    pub sizes: [u64; 16],
    pub strides: [u64; 16],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct CmdDrawIndirect2Payload {
    pub address: u64,
    pub size: u64,
    pub stride: u64,
    pub draw_count: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct CmdDrawIndirectCount2Payload {
    pub address: u64,
    pub size: u64,
    pub stride: u64,
    pub count_address: u64,
    pub count_size: u64,
    pub max_draw_count: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct CmdDispatchIndirect2Payload {
    pub address: u64,
    pub size: u64,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct CmdCopyMemoryPayload {
    pub src_address: u64,
    pub dst_address: u64,
    pub size: u64,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct CmdCopyMemoryImagePayload {
    pub image: u64,
    pub address: u64,
    pub address_size: u64,
    pub row_length: u32,
    pub image_height: u32,
    pub image_offset: [i32; 3],
    pub image_extent: [u32; 3],
    pub mip_level: u32,
    pub base_array_layer: u32,
    pub layer_count: u32,
    pub aspect_mask: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct CmdUpdateMemoryHeader {
    pub dst_address: u64,
    pub dst_size: u64,
    pub data_size: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct CmdFillMemoryPayload {
    pub dst_address: u64,
    pub size: u64,
    pub data: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct CmdCopyQueryPoolResultsToMemoryPayload {
    pub query_pool: u64,
    pub dst_address: u64,
    pub dst_size: u64,
    pub stride: u64,
    pub first_query: u32,
    pub query_count: u32,
    pub flags: u32,
    pub _pad: u32,
}

// ---- VK_EXT_transform_feedback payloads ----

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct CmdBindTransformFeedbackBuffersPayload {
    pub first_binding: u32,
    pub binding_count: u32,
    pub is_addr: u32,
    pub _pad: u32,
    pub buffers_or_addrs: [u64; 4],
    pub offsets: [u64; 4],
    pub sizes: [u64; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct CmdTransformFeedbackCounterPayload {
    pub first_counter: u32,
    pub counter_count: u32,
    pub is_addr: u32,
    pub _pad: u32,
    pub buffers_or_addrs: [u64; 4],
    pub offsets: [u64; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct CmdDrawIndirectByteCountPayload {
    pub instance_count: u32,
    pub first_instance: u32,
    pub counter_offset: u32,
    pub vertex_stride: u32,
    pub buffer_or_addr: u64,
    pub buffer_offset: u64,
    pub is_addr: u32,
    pub _pad: u32,
}

/// Pointer to a command-buffer-owned heap `AsCmdJob` for `VK_KHR_acceleration_structure` commands.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct CmdAsJobPayload {
    pub job_ptr: u64,
}

/// Fixed-size POD payload for `vkCmdBeginDebugUtilsLabelEXT` / `vkCmdInsertDebugUtilsLabelEXT`.
/// Stores up to 120 UTF-8 bytes of `pLabelName` plus RGBA color (144 bytes total, zero heap alloc).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct CmdDebugUtilsLabelPayload {
    pub color: [f32; 4],
    pub name_len: u32,
    pub _pad: u32,
    pub name: [u8; 120],
}

impl CmdDebugUtilsLabelPayload {
    #[inline]
    pub fn from_name_and_color(name: &str, color: [f32; 4]) -> Self {
        let mut buf = [0u8; 120];
        let mut n = name.len().min(buf.len());
        while n > 0 && !name.is_char_boundary(n) {
            n -= 1;
        }
        buf[..n].copy_from_slice(&name.as_bytes()[..n]);
        Self {
            color,
            name_len: n as u32,
            _pad: 0,
            name: buf,
        }
    }

    #[inline]
    pub fn name_str(&self) -> &str {
        let n = (self.name_len as usize).min(self.name.len());
        core::str::from_utf8(&self.name[..n]).unwrap_or("")
    }
}

/// Sink implemented by the per-device Command Processor token interpreter.
pub trait TokenSink {
    fn on_token(&mut self, opcode: CmdOpcode, packet: TokenPacket<'_>);
}

pub fn interpret_chunk(chunk: &TokenChunk, sink: &mut impl TokenSink) -> usize {
    let mut count = 0usize;
    for s in 0..chunk.active_slab_count() {
        for pkt in chunk.slab_cursor(s) {
            if let Some(op) = pkt.header.opcode_enum() {
                sink.on_token(op, pkt);
                count += 1;
            }
        }
    }
    count
}

#[cfg(test)]
mod tests {
    use super::*;

    struct CountSink {
        draws: u32,
        dispatches: u32,
        binds: u32,
    }

    impl TokenSink for CountSink {
        fn on_token(&mut self, opcode: CmdOpcode, packet: TokenPacket<'_>) {
            match opcode {
                CmdOpcode::BindPipeline => {
                    let p: CmdBindPipelinePayload = unsafe { packet.read_pod().unwrap() };
                    assert_eq!(p.pipeline_handle, 0x1234);
                    self.binds += 1;
                }
                CmdOpcode::Draw => {
                    let p: CmdDrawPayload = unsafe { packet.read_pod().unwrap() };
                    assert_eq!(p.vertex_count, 3);
                    self.draws += 1;
                }
                CmdOpcode::Dispatch => {
                    let p: CmdDispatchPayload = unsafe { packet.read_pod().unwrap() };
                    assert_eq!(p.group_count_x, 8);
                    self.dispatches += 1;
                }
                _ => {}
            }
        }
    }

    #[test]
    fn record_and_interpret_tokens_zero_alloc() {
        let mut chunk = TokenChunk::new_boxed();
        assert!(chunk.push_pod(
            CmdOpcode::BindPipeline,
            0,
            &CmdBindPipelinePayload {
                bind_point: 0,
                pipeline_handle: 0x1234,
            }
        ));
        assert!(chunk.push_pod(
            CmdOpcode::Draw,
            0,
            &CmdDrawPayload {
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            }
        ));
        assert!(chunk.push_pod(
            CmdOpcode::Dispatch,
            0,
            &CmdDispatchPayload {
                group_count_x: 8,
                group_count_y: 1,
                group_count_z: 1,
            }
        ));

        let mut sink = CountSink {
            draws: 0,
            dispatches: 0,
            binds: 0,
        };
        let n = interpret_chunk(&chunk, &mut sink);
        assert_eq!(n, 3);
        assert_eq!((sink.binds, sink.draws, sink.dispatches), (1, 1, 1));
    }

    #[test]
    fn chained_token_chunk_overflow_and_reset_reuse() {
        let mut chunk = TokenChunk::new_boxed();
        // Each Draw packet is 8-byte header + 16-byte payload = 24 bytes.
        // 8,000 packets = 192,000 bytes > 131,072 (128 KiB), spanning 2 chained slabs.
        let count = 8_000u32;
        for _ in 0..count {
            assert!(chunk.push_pod(
                CmdOpcode::Draw,
                0,
                &CmdDrawPayload {
                    vertex_count: 3,
                    instance_count: 1,
                    first_vertex: 0,
                    first_instance: 0,
                }
            ));
        }
        assert!(chunk.slabs.len() > 1, "overflow must allocate chained slab");
        let mut sink = CountSink {
            draws: 0,
            dispatches: 0,
            binds: 0,
        };
        assert_eq!(interpret_chunk(&chunk, &mut sink), count as usize);
        assert_eq!(sink.draws, count);

        // reset() must retain chained slab capacity and re-record cleanly.
        chunk.reset();
        assert!(chunk.slabs.len() > 1, "reset must retain chained slab");
        for _ in 0..count {
            assert!(chunk.push_pod(
                CmdOpcode::Dispatch,
                0,
                &CmdDispatchPayload {
                    group_count_x: 8,
                    group_count_y: 1,
                    group_count_z: 1,
                }
            ));
        }
        let mut sink2 = CountSink {
            draws: 0,
            dispatches: 0,
            binds: 0,
        };
        assert_eq!(interpret_chunk(&chunk, &mut sink2), count as usize);
        assert_eq!(sink2.dispatches, count);
        assert_eq!(sink2.draws, 0);
    }

    #[test]
    fn direct_threaded_limited_tail_call_replay_and_overflow() {
        type TestFn = unsafe fn(&mut CountSink, *const u8, u32) -> *const u8;
        const BUDGET: u32 = 16;

        #[inline(always)]
        unsafe fn tail(sink: &mut CountSink, next_pc: *const u8, budget: u32) -> *const u8 {
            if budget > 0 {
                let hdr = &*(next_pc as *const TokenHeader);
                let f: TestFn = core::mem::transmute(hdr.handler.0);
                return f(sink, next_pc, budget - 1);
            }
            next_pc
        }

        unsafe fn h_end(_sink: &mut CountSink, _pc: *const u8, _budget: u32) -> *const u8 {
            core::ptr::null()
        }
        unsafe fn h_nop(sink: &mut CountSink, pc: *const u8, budget: u32) -> *const u8 {
            let hdr = &*(pc as *const TokenHeader);
            tail(sink, pc.add(hdr.byte_len as usize), budget)
        }
        unsafe fn h_bind(sink: &mut CountSink, pc: *const u8, budget: u32) -> *const u8 {
            let hdr = &*(pc as *const TokenHeader);
            let p = core::ptr::read_unaligned(
                pc.add(size_of::<TokenHeader>()) as *const CmdBindPipelinePayload
            );
            assert_eq!(p.pipeline_handle, 0xABCD);
            sink.binds += 1;
            tail(sink, pc.add(hdr.byte_len as usize), budget)
        }
        unsafe fn h_draw(sink: &mut CountSink, pc: *const u8, budget: u32) -> *const u8 {
            let hdr = &*(pc as *const TokenHeader);
            let p = core::ptr::read_unaligned(
                pc.add(size_of::<TokenHeader>()) as *const CmdDrawPayload
            );
            assert_eq!(p.vertex_count, 6);
            sink.draws += 1;
            tail(sink, pc.add(hdr.byte_len as usize), budget)
        }

        const fn make_table() -> [CmdFnPtr; CmdOpcode::COUNT] {
            let mut t = [CmdFnPtr(h_nop as *const ()); CmdOpcode::COUNT];
            t[CmdOpcode::BindPipeline as usize] = CmdFnPtr(h_bind as *const ());
            t[CmdOpcode::Draw as usize] = CmdFnPtr(h_draw as *const ());
            t
        }
        static TABLE: [CmdFnPtr; CmdOpcode::COUNT] = make_table();
        const END: CmdFnPtr = CmdFnPtr(h_end as *const ());

        let run_threaded = |chunk: &TokenChunk, sink: &mut CountSink| -> usize {
            let mut n = 0usize;
            for s in 0..chunk.active_slab_count() {
                let mut pc = chunk.slab_ptr(s);
                while !pc.is_null() {
                    let hdr = unsafe { &*(pc as *const TokenHeader) };
                    let f: TestFn = unsafe { core::mem::transmute(hdr.handler.0) };
                    pc = unsafe { f(sink, pc, BUDGET) };
                }
                n += chunk.slab_token_count(s);
            }
            n
        };

        // 10,000 tokens (5,000 bind+draw pairs): exercises both multi-slab chaining AND
        // budget-bounded tail-call trampoline bounces (625 bounces -> zero stack growth).
        let mut chunk = TokenChunk::new_with_dispatch(&TABLE, END);
        let pairs = 5_000u32;
        for _ in 0..pairs {
            assert!(chunk.push_pod(
                CmdOpcode::BindPipeline,
                0,
                &CmdBindPipelinePayload {
                    bind_point: 0,
                    pipeline_handle: 0xABCD,
                }
            ));
            assert!(chunk.push_pod(
                CmdOpcode::Draw,
                0,
                &CmdDrawPayload {
                    vertex_count: 6,
                    instance_count: 1,
                    first_vertex: 0,
                    first_instance: 0,
                }
            ));
        }
        assert!(chunk.slabs.len() > 1, "expected multi-slab threaded stream");

        // Replay the exact same immutable TokenChunk 10 times (simulating reusable game CBs).
        for rep in 0..10 {
            let mut sink = CountSink {
                draws: 0,
                dispatches: 0,
                binds: 0,
            };
            let executed = run_threaded(&chunk, &mut sink);
            assert_eq!(executed, (pairs * 2) as usize, "replay {rep}");
            assert_eq!(sink.binds, pairs, "replay {rep}");
            assert_eq!(sink.draws, pairs, "replay {rep}");
        }

        // Empty chunk after reset() must hit end_sentinel immediately with 0 tokens.
        chunk.reset();
        let mut sink_empty = CountSink {
            draws: 0,
            dispatches: 0,
            binds: 0,
        };
        assert_eq!(run_threaded(&chunk, &mut sink_empty), 0);
        assert_eq!((sink_empty.binds, sink_empty.draws), (0, 0));
    }

    #[test]
    fn token_chunk_64_byte_alignment_and_oom_flag() {
        let mut chunk = TokenChunk::new_boxed();
        assert!(!chunk.oom_or_overflow);
        assert_eq!(
            chunk.slabs[0].0.as_ptr() as usize % 64,
            0,
            "TokenChunk slab must be 64-byte aligned for packet alignment"
        );
        for _ in 0..16 {
            assert!(chunk.push_pod(
                CmdOpcode::Draw,
                0,
                &CmdDrawPayload {
                    vertex_count: 3,
                    instance_count: 1,
                    first_vertex: 0,
                    first_instance: 0,
                }
            ));
        }
        assert!(!chunk.oom_or_overflow);
        chunk.reset();
        assert!(!chunk.oom_or_overflow);
    }

    fn multi_draw_tail(count: u32) -> Vec<u8> {
        (0..count)
            .flat_map(|i| [i + 10, i + 20, i + 30])
            .flat_map(u32::to_ne_bytes)
            .collect()
    }

    fn multi_draw_header(first_draw_index: u32, draw_count: u32) -> CmdDrawMultiPayload {
        CmdDrawMultiPayload {
            instance_count: 1,
            first_instance: 0,
            first_draw_index,
            draw_count,
        }
    }

    #[test]
    fn multi_draw_entries_stop_at_the_count_and_at_the_bytes_present() {
        let mut tail = multi_draw_tail(3);
        tail.extend([0xff; 4]); // Token padding.
        let entry = |i: u32| CmdMultiDrawEntry {
            first: i + 10,
            count: i + 20,
            vertex_offset: i as i32 + 30,
        };
        let all = [(5, entry(0)), (6, entry(1)), (7, entry(2))];
        for (draw_count, expected) in [(0, 0), (2, 2), (3, 3), (4, 3), (u32::MAX, 3)] {
            let got: Vec<_> = multi_draw_header(5, draw_count).entries(&tail).collect();
            assert_eq!(got, all[..expected], "draw_count {draw_count}");
        }
    }

    /// `(first_draw_index..).zip(entries)` overflows here in builds with overflow checks.
    #[test]
    fn multi_draw_entries_reach_the_last_draw_index() {
        let tail = multi_draw_tail(3);
        for (first, expected) in [
            (u32::MAX - 2, [u32::MAX - 2, u32::MAX - 1, u32::MAX]),
            (u32::MAX, [u32::MAX, 0, 1]),
        ] {
            let got: Vec<u32> = multi_draw_header(first, 3)
                .entries(&tail)
                .map(|(draw_index, _)| draw_index)
                .collect();
            assert_eq!(got, expected);
        }
    }
}
