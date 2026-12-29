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

//! Shader modules, samplers, descriptor set layouts/pools/sets/updates, and update templates.

use crate::device::{
    descriptor_type_kind_mask, SlotCopySnapshot, DESC_KIND_ALL, DESC_KIND_BUF, DESC_KIND_IMG,
    DESC_KIND_INLINE, DESC_KIND_SAMP,
};
use crate::*;

/// Descriptor-set slot tables are capped at 1M slots per resource plane (buffers, images,
/// samplers) in layout creation and set allocation, so untrusted `u32::MAX` descriptor counts
/// cannot hang loops or abort via multi-GiB allocation. Layout support past the
/// `maxPerSetDescriptors` guarantee follows the same bound.
const MAX_DESC_SET_SLOTS: u64 = 1_048_576;

/// What a list of bindings asks `create_descriptor_set_layout` to record.
#[derive(Copy, Clone, Default)]
struct LayoutDemand {
    /// Count toward `maxPerSetDescriptors`; an inline uniform block counts once.
    descriptors: u64,
    buf_slots: u64,
    img_slots: u64,
    samp_slots: u64,
    dynamic: u64,
    inline_blocks: u64,
    /// Slab bytes used, with every block rounded up to the 16-byte block alignment.
    inline_bytes: u64,
    /// Largest single inline block requested.
    inline_max_block: u64,
}

/// Resolve the resource-plane `kind_mask` (`DESC_KIND_*`) for binding index `binding_idx`
/// in `pBindings`, honoring `VkMutableDescriptorTypeCreateInfoEXT` for
/// `VK_DESCRIPTOR_TYPE_MUTABLE_EXT`. Returns `None` if an invalid `pDescriptorTypes` pointer
/// is supplied for a non-zero `descriptorTypeCount`.
unsafe fn resolve_binding_kind_mask(
    ty: sys::VkDescriptorType,
    binding_idx: usize,
    mutable_lists: Option<&[sys::VkMutableDescriptorTypeListEXT]>,
) -> Option<u8> {
    if ty != sys::VK_DESCRIPTOR_TYPE_MUTABLE_EXT {
        return Some(descriptor_type_kind_mask(ty));
    }
    let Some(list) = mutable_lists.and_then(|ls| ls.get(binding_idx)) else {
        return Some(DESC_KIND_ALL);
    };
    if list.descriptorTypeCount == 0 {
        return Some(DESC_KIND_ALL);
    }
    let types = checked_raw_slice(list.pDescriptorTypes, list.descriptorTypeCount as usize)?;
    let mut mask = 0u8;
    for &dt in types {
        mask |= descriptor_type_kind_mask(dt) & DESC_KIND_ALL;
    }
    Some(if mask == 0 { DESC_KIND_ALL } else { mask })
}

#[inline]
const fn db_single_descriptor_size(ty: sys::VkDescriptorType) -> u32 {
    match ty {
        sys::VK_DESCRIPTOR_TYPE_SAMPLER => vrooom_jit::DB_DESC_SIZE_SAMPLER as u32,
        sys::VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER => vrooom_jit::DB_DESC_SIZE_COMBINED as u32,
        sys::VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE
        | sys::VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
        | sys::VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT
        | sys::VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER
        | sys::VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER => vrooom_jit::DB_DESC_SIZE_IMAGE as u32,
        sys::VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER
        | sys::VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
        | sys::VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC
        | sys::VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC => vrooom_jit::DB_DESC_SIZE_BUFFER as u32,
        sys::VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR => vrooom_jit::DB_DESC_SIZE_AS as u32,
        sys::VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK => 0,
        _ => vrooom_jit::DB_DESC_SIZE_IMAGE as u32,
    }
}

/// Resolve the per-element byte stride for a `VK_EXT_descriptor_buffer` layout binding.
unsafe fn resolve_db_binding_stride(
    ty: sys::VkDescriptorType,
    binding_idx: usize,
    mutable_lists: Option<&[sys::VkMutableDescriptorTypeListEXT]>,
) -> u32 {
    if ty != sys::VK_DESCRIPTOR_TYPE_MUTABLE_EXT {
        return db_single_descriptor_size(ty);
    }
    let Some(list) = mutable_lists.and_then(|ls| ls.get(binding_idx)) else {
        return vrooom_jit::DB_DESC_SIZE_COMBINED as u32;
    };
    if list.descriptorTypeCount == 0 {
        return vrooom_jit::DB_DESC_SIZE_COMBINED as u32;
    }
    let Some(types) = checked_raw_slice(list.pDescriptorTypes, list.descriptorTypeCount as usize)
    else {
        return vrooom_jit::DB_DESC_SIZE_COMBINED as u32;
    };
    let mut max_sz = 0u32;
    for &dt in types {
        max_sz = max_sz.max(db_single_descriptor_size(dt));
    }
    if max_sz == 0 {
        vrooom_jit::DB_DESC_SIZE_COMBINED as u32
    } else {
        max_sz
    }
}

impl LayoutDemand {
    fn add(&mut self, ty: sys::VkDescriptorType, count: u32) {
        self.add_with_kind(ty, count, descriptor_type_kind_mask(ty));
    }

    fn add_with_kind(&mut self, ty: sys::VkDescriptorType, count: u32, kind: u8) {
        let count = count as u64;
        let slots = if ty == sys::VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK {
            let blocks = count.min(1);
            self.inline_blocks = self.inline_blocks.saturating_add(blocks);
            self.inline_bytes = self.inline_bytes.saturating_add((count + 15) & !15);
            self.inline_max_block = self.inline_max_block.max(count);
            self.buf_slots = self.buf_slots.saturating_add(blocks);
            blocks
        } else {
            if ty == sys::VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC
                || ty == sys::VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC
            {
                self.dynamic = self.dynamic.saturating_add(count);
            }
            let mut base = 0u64;
            if (kind & DESC_KIND_BUF) != 0 {
                base = base.max(self.buf_slots);
            }
            if (kind & DESC_KIND_IMG) != 0 {
                base = base.max(self.img_slots);
            }
            if (kind & DESC_KIND_SAMP) != 0 {
                base = base.max(self.samp_slots);
            }
            let end = base.saturating_add(count);
            if (kind & DESC_KIND_BUF) != 0 {
                self.buf_slots = end;
            }
            if (kind & DESC_KIND_IMG) != 0 {
                self.img_slots = end;
            }
            if (kind & DESC_KIND_SAMP) != 0 {
                self.samp_slots = end;
            }
            count
        };
        self.descriptors = self.descriptors.saturating_add(slots);
    }

    #[inline]
    fn remaining_slots_for_kind(&self, ty: sys::VkDescriptorType, kind: u8) -> u64 {
        if ty == sys::VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK || (kind & DESC_KIND_INLINE) != 0 {
            return MAX_DESC_SET_SLOTS.saturating_sub(self.buf_slots);
        }
        let mut used = 0u64;
        if (kind & DESC_KIND_BUF) != 0 {
            used = used.max(self.buf_slots);
        }
        if (kind & DESC_KIND_IMG) != 0 {
            used = used.max(self.img_slots);
        }
        if (kind & DESC_KIND_SAMP) != 0 {
            used = used.max(self.samp_slots);
        }
        MAX_DESC_SET_SLOTS.saturating_sub(used)
    }

    /// Whether every inline block fits the bounded per-set slab, mask and block limit.
    fn inline_fits(&self) -> bool {
        self.inline_blocks <= MAX_BINDINGS_PER_SET as u64
            && self.inline_bytes <= MAX_INLINE_UBO_SLAB_BYTES as u64
            && self.inline_max_block <= MAX_INLINE_UNIFORM_BLOCK_SIZE as u64
    }

    /// Whether the layout state can record all of it without truncating anything.
    fn representable(&self) -> bool {
        let dynamic_slots = DescriptorSetLayoutState::default().dynamic_bindings.len();
        self.buf_slots <= MAX_DESC_SET_SLOTS
            && self.img_slots <= MAX_DESC_SET_SLOTS
            && self.samp_slots <= MAX_DESC_SET_SLOTS
            && self.dynamic <= dynamic_slots as u64
            && self.inline_fits()
    }

    fn supported(&self) -> bool {
        self.inline_fits()
            && (self.descriptors <= MAX_PER_SET_DESCRIPTORS as u64 || self.representable())
    }
}

impl VrooomDriver {
    // ------------------------------------------------------------------------
    // Shader Modules, Descriptors & Compute / Graphics Pipelines (Cranelift JIT!)
    // ------------------------------------------------------------------------

    pub(crate) unsafe fn create_shader_module(
        device: sys::VkDevice,
        p_create_info: *const sys::VkShaderModuleCreateInfo,
        _p_allocator: *const sys::VkAllocationCallbacks,
        p_shader_module: *mut sys::VkShaderModule,
    ) -> sys::VkResult {
        if device.is_null() || p_create_info.is_null() || p_shader_module.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let info = &*p_create_info;
        if info.pCode.is_null() || info.codeSize < 20 || !info.codeSize.is_multiple_of(4) {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let Some(raw_bytes) = checked_raw_slice(info.pCode as *const u8, info.codeSize) else {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        };
        let word_count = info.codeSize / 4;
        let mut words = Vec::new();
        if words.try_reserve_exact(word_count).is_err() {
            return sys::VK_ERROR_OUT_OF_HOST_MEMORY;
        }
        for chunk in raw_bytes.as_chunks::<4>().0 {
            words.push(u32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        if SpirvModuleView::parse(&words).is_err() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        let mut guard = dev.pools.shader_modules.lock().unpoisoned();
        let Some((slot, gen)) = guard.insert(ShaderModuleState::new(words)) else {
            return sys::VK_ERROR_OUT_OF_HOST_MEMORY;
        };
        *p_shader_module = GenHandle::pack(HandleKind::ShaderModule, slot, gen).into_raw_handle();
        sys::VK_SUCCESS
    }

    pub(crate) unsafe fn destroy_shader_module(
        device: sys::VkDevice,
        shader_module: sys::VkShaderModule,
        _p_allocator: *const sys::VkAllocationCallbacks,
    ) {
        if device.is_null() || shader_module.is_null() {
            return;
        }
        let dev = &*(device as *const VrooomDevice);
        let h = GenHandle::from_raw_handle(shader_module);
        dev.pools
            .remove_object_name(sys::VK_OBJECT_TYPE_SHADER_MODULE, h.0);
        if h.matches_kind(HandleKind::ShaderModule) {
            dev.pools
                .shader_modules
                .lock()
                .unpoisoned()
                .remove(h.slot(), h.generation());
        }
    }

    pub(crate) unsafe fn create_sampler(
        device: sys::VkDevice,
        p_create_info: *const sys::VkSamplerCreateInfo,
        _p_allocator: *const sys::VkAllocationCallbacks,
        p_sampler: *mut sys::VkSampler,
    ) -> sys::VkResult {
        if device.is_null() || p_create_info.is_null() || p_sampler.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        let ci = &*p_create_info;
        let mut custom_border = [0u32; 4];
        let mut ycbcr_enable = 0u8;
        let mut ycbcr_model = 0u8;
        let mut ycbcr_range = 0u8;
        let mut ycbcr_x_chroma_offset = 0u8;
        let mut ycbcr_y_chroma_offset = 0u8;
        let mut ycbcr_chroma_filter = 0u8;
        let mut ycbcr_force_explicit = 0u8;
        let mut ycbcr_components = [0u8; 4];
        let mut border_swizzle_enable = 0u8;
        let mut border_swizzle = [0u8; 4];
        walk_pnext(ci.pNext, |node| {
            if (*node).sType == sys::VK_STRUCTURE_TYPE_SAMPLER_CUSTOM_BORDER_COLOR_CREATE_INFO_EXT {
                let cb = &*(node as *const sys::VkSamplerCustomBorderColorCreateInfoEXT);
                custom_border = cb.customBorderColor.uint32;
            } else if (*node).sType
                == sys::VK_STRUCTURE_TYPE_SAMPLER_BORDER_COLOR_COMPONENT_MAPPING_CREATE_INFO_EXT
            {
                let bm = &*(node as *const sys::VkSamplerBorderColorComponentMappingCreateInfoEXT);
                border_swizzle_enable = 1;
                border_swizzle = [
                    bm.components.r as u8,
                    bm.components.g as u8,
                    bm.components.b as u8,
                    bm.components.a as u8,
                ];
            } else if (*node).sType == sys::VK_STRUCTURE_TYPE_SAMPLER_YCBCR_CONVERSION_INFO {
                let yi = &*(node as *const sys::VkSamplerYcbcrConversionInfo);
                if !yi.conversion.is_null() {
                    let yh = GenHandle::from_raw_handle(yi.conversion);
                    if yh.matches_kind(HandleKind::SamplerYcbcrConversion) {
                        let yguard = dev.pools.ycbcr_conversions.lock().unpoisoned();
                        if let Some(conv) = yguard.get(yh.slot(), yh.generation()) {
                            ycbcr_enable = 1;
                            ycbcr_model = conv.ycbcr_model as u8;
                            ycbcr_range = conv.ycbcr_range as u8;
                            ycbcr_x_chroma_offset = conv.x_chroma_offset as u8;
                            ycbcr_y_chroma_offset = conv.y_chroma_offset as u8;
                            ycbcr_chroma_filter = conv.chroma_filter as u8;
                            ycbcr_force_explicit = u8::from(conv.force_explicit_reconstruction);
                            ycbcr_components = [
                                conv.components.r as u8,
                                conv.components.g as u8,
                                conv.components.b as u8,
                                conv.components.a as u8,
                            ];
                        }
                    }
                }
            }
        });
        let min_lod = if ci.minLod.is_finite() {
            ci.minLod
        } else {
            0.0
        };
        let max_lod = if ci.maxLod.is_finite() {
            ci.maxLod.max(min_lod)
        } else {
            1000.0f32.max(min_lod)
        };
        let mip_lod_bias = if ci.mipLodBias.is_finite() {
            ci.mipLodBias
        } else {
            0.0
        };
        let max_anisotropy = if ci.maxAnisotropy.is_finite() {
            ci.maxAnisotropy.clamp(1.0, 16.0)
        } else {
            1.0
        };
        let state = SamplerState(DescriptorSamplerBinding {
            mag_filter: ci.magFilter as u8,
            min_filter: ci.minFilter as u8,
            mipmap_mode: ci.mipmapMode as u8,
            address_u: ci.addressModeU as u8,
            address_v: ci.addressModeV as u8,
            address_w: ci.addressModeW as u8,
            border_color: ci.borderColor as u32,
            unnormalized: u8::from(ci.unnormalizedCoordinates != 0),
            compare_enable: u8::from(ci.compareEnable != 0),
            compare_op: ci.compareOp as u8,
            mip_lod_bias,
            min_lod,
            max_lod,
            anisotropy_enable: u8::from(ci.anisotropyEnable != 0),
            max_anisotropy,
            ycbcr_enable,
            ycbcr_model,
            ycbcr_range,
            ycbcr_x_chroma_offset,
            ycbcr_y_chroma_offset,
            ycbcr_chroma_filter,
            ycbcr_force_explicit,
            border_swizzle_enable,
            _pad0: [0; 2],
            ycbcr_components,
            border_swizzle,
            custom_border,
        });
        let mut guard = dev.pools.samplers.lock().unpoisoned();
        let Some((slot, gen)) = guard.insert(state) else {
            return sys::VK_ERROR_TOO_MANY_OBJECTS;
        };
        *p_sampler = GenHandle::pack(HandleKind::Sampler, slot, gen).into_raw_handle();
        sys::VK_SUCCESS
    }

    pub(crate) unsafe fn destroy_sampler(
        device: sys::VkDevice,
        sampler: sys::VkSampler,
        _p_allocator: *const sys::VkAllocationCallbacks,
    ) {
        if device.is_null() || sampler.is_null() {
            return;
        }
        let dev = &*(device as *const VrooomDevice);
        let h = GenHandle::from_raw_handle(sampler);
        dev.pools
            .remove_object_name(sys::VK_OBJECT_TYPE_SAMPLER, h.0);
        if h.matches_kind(HandleKind::Sampler) {
            #[cfg(feature = "hardened")]
            {
                let detached = dev
                    .pools
                    .samplers
                    .lock()
                    .unpoisoned()
                    .detach(h.slot(), h.generation());
                dev.pools.descriptor_epoch.fetch_add(1, Ordering::Release);
                if detached {
                    dev.cp_shared.wait_cp_idle();
                    dev.pools.drain_hardened_host_readers();
                    let _removed = dev
                        .pools
                        .samplers
                        .lock()
                        .unpoisoned()
                        .finish_detached_remove(h.slot());
                }
            }
            #[cfg(not(feature = "hardened"))]
            {
                let _removed = dev
                    .pools
                    .samplers
                    .lock()
                    .unpoisoned()
                    .remove(h.slot(), h.generation());
                dev.pools.descriptor_epoch.fetch_add(1, Ordering::Release);
            }
        }
    }

    pub(crate) unsafe fn create_descriptor_set_layout(
        device: sys::VkDevice,
        p_create_info: *const sys::VkDescriptorSetLayoutCreateInfo,
        _p_allocator: *const sys::VkAllocationCallbacks,
        p_set_layout: *mut sys::VkDescriptorSetLayout,
    ) -> sys::VkResult {
        if device.is_null() || p_create_info.is_null() || p_set_layout.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        let info = &*p_create_info;
        let dsl_id = dev.pools.next_dsl_id.fetch_add(1, Ordering::Relaxed);
        let mut state = DescriptorSetLayoutState {
            id: dsl_id,
            flags: info.flags,
            binding_count: info.bindingCount,
            ..Default::default()
        };
        let is_db_layout = (info.flags
            & (sys::VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT
                | sys::VK_DESCRIPTOR_SET_LAYOUT_CREATE_EMBEDDED_IMMUTABLE_SAMPLERS_BIT_EXT))
            != 0
            && (info.flags & sys::VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT) == 0;
        let is_embedded_samplers = (info.flags
            & sys::VK_DESCRIPTOR_SET_LAYOUT_CREATE_EMBEDDED_IMMUTABLE_SAMPLERS_BIT_EXT)
            != 0;
        let mut binding_flags_ptr: *const sys::VkDescriptorBindingFlags = core::ptr::null();
        let mut binding_flags_cnt: usize = 0;
        let mut mutable_lists_ptr: *const sys::VkMutableDescriptorTypeListEXT = core::ptr::null();
        let mut mutable_lists_cnt: usize = 0;
        walk_pnext(info.pNext, |node| {
            if (*node).sType
                == sys::VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO
            {
                let bf = &*(node as *const sys::VkDescriptorSetLayoutBindingFlagsCreateInfo);
                if !bf.pBindingFlags.is_null() && bf.bindingCount > 0 {
                    binding_flags_ptr = bf.pBindingFlags;
                    binding_flags_cnt = bf.bindingCount as usize;
                }
            } else if (*node).sType
                == sys::VK_STRUCTURE_TYPE_MUTABLE_DESCRIPTOR_TYPE_CREATE_INFO_EXT
            {
                let mc = &*(node as *const sys::VkMutableDescriptorTypeCreateInfoEXT);
                if !mc.pMutableDescriptorTypeLists.is_null()
                    && mc.mutableDescriptorTypeListCount > 0
                {
                    mutable_lists_ptr = mc.pMutableDescriptorTypeLists;
                    mutable_lists_cnt = mc.mutableDescriptorTypeListCount as usize;
                }
            }
        });

        let mut dyn_list: Vec<u32> = Vec::new();
        if is_db_layout {
            let align = vrooom_jit::DB_OFFSET_ALIGNMENT;
            let mut db_bindings: Vec<vrooom_jit::DbBindingDesc> = Vec::new();
            let mut db_emb: Vec<DescriptorSamplerBinding> = Vec::new();
            let mut cur_off = 0u64;
            if !info.pBindings.is_null() && info.bindingCount > 0 {
                let Some(bindings_slice) =
                    checked_raw_slice(info.pBindings, info.bindingCount as usize)
                else {
                    return sys::VK_ERROR_OUT_OF_HOST_MEMORY;
                };
                let mutable_lists = checked_raw_slice(mutable_lists_ptr, mutable_lists_cnt);
                let Some(mut sorted_db) = try_vec_with_capacity::<(
                    sys::VkDescriptorSetLayoutBinding,
                    u32,
                )>(bindings_slice.len()) else {
                    return sys::VK_ERROR_OUT_OF_HOST_MEMORY;
                };
                for (i, &b) in bindings_slice.iter().enumerate() {
                    if b.descriptorType == sys::VK_DESCRIPTOR_TYPE_MUTABLE_EXT {
                        state.has_mutable_bindings = true;
                    }
                    let stride = resolve_db_binding_stride(b.descriptorType, i, mutable_lists);
                    sorted_db.push((b, stride));
                }
                sorted_db.sort_by_key(|(b, _)| b.binding);
                if db_bindings.try_reserve(sorted_db.len()).is_err() {
                    return sys::VK_ERROR_OUT_OF_HOST_MEMORY;
                }
                let samplers_guard = dev.pools.samplers.lock().unpoisoned();
                for &(b, stride) in &sorted_db {
                    let is_inline =
                        b.descriptorType == sys::VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK;
                    let is_combined =
                        b.descriptorType == sys::VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
                    let is_accel =
                        b.descriptorType == sys::VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
                    let has_imm = !b.pImmutableSamplers.is_null()
                        && b.descriptorCount > 0
                        && (b.descriptorType == sys::VK_DESCRIPTOR_TYPE_SAMPLER || is_combined);
                    let imm_base = if has_imm { db_emb.len() as u32 } else { 0 };
                    if has_imm {
                        let cnt = b.descriptorCount as usize;
                        if db_emb
                            .len()
                            .checked_add(cnt)
                            .is_none_or(|tot| tot > MAX_DESC_SET_SLOTS as usize)
                        {
                            return sys::VK_ERROR_OUT_OF_HOST_MEMORY;
                        }
                        let Some(imm_slice) = checked_raw_slice(b.pImmutableSamplers, cnt) else {
                            return sys::VK_ERROR_OUT_OF_HOST_MEMORY;
                        };
                        if db_emb.try_reserve(cnt).is_err() {
                            return sys::VK_ERROR_OUT_OF_HOST_MEMORY;
                        }
                        for &raw_s in imm_slice {
                            let sh = GenHandle::from_raw_handle(raw_s);
                            let sb = if sh.matches_kind(HandleKind::Sampler) {
                                samplers_guard
                                    .get(sh.slot(), sh.generation())
                                    .map(|s| s.0)
                                    .unwrap_or_default()
                            } else {
                                DescriptorSamplerBinding::default()
                            };
                            db_emb.push(sb);
                        }
                        state.has_immutable_samplers = true;
                    }
                    if is_embedded_samplers {
                        db_bindings.push(vrooom_jit::DbBindingDesc {
                            vk_binding: b.binding,
                            byte_offset: 0,
                            stride: 0,
                            count: b.descriptorCount,
                            is_inline_ubo: false,
                            is_combined: false,
                            is_accel_struct: false,
                            has_imm_samplers: has_imm,
                            imm_sampler_base: imm_base,
                        });
                        continue;
                    }
                    let Some(aligned_off) =
                        cur_off.checked_add(align - 1).map(|v| v & !(align - 1))
                    else {
                        return sys::VK_ERROR_OUT_OF_HOST_MEMORY;
                    };
                    cur_off = aligned_off;
                    let span = if is_inline {
                        b.descriptorCount as u64
                    } else {
                        let Some(s) = (b.descriptorCount as u64).checked_mul(stride as u64) else {
                            return sys::VK_ERROR_OUT_OF_HOST_MEMORY;
                        };
                        s
                    };
                    let Some(next_off) = cur_off.checked_add(span) else {
                        return sys::VK_ERROR_OUT_OF_HOST_MEMORY;
                    };
                    if next_off > u32::MAX as u64 {
                        return sys::VK_ERROR_OUT_OF_HOST_MEMORY;
                    }
                    db_bindings.push(vrooom_jit::DbBindingDesc {
                        vk_binding: b.binding,
                        byte_offset: cur_off,
                        stride: if is_inline { 0 } else { stride },
                        count: b.descriptorCount,
                        is_inline_ubo: is_inline,
                        is_combined,
                        is_accel_struct: is_accel,
                        has_imm_samplers: has_imm,
                        imm_sampler_base: imm_base,
                    });
                    cur_off = next_off;
                }
            }
            state.db_size = if is_embedded_samplers {
                0
            } else {
                let Some(aligned_sz) = cur_off.checked_add(align - 1).map(|v| v & !(align - 1))
                else {
                    return sys::VK_ERROR_OUT_OF_HOST_MEMORY;
                };
                if aligned_sz > u32::MAX as u64 {
                    return sys::VK_ERROR_OUT_OF_HOST_MEMORY;
                }
                aligned_sz
            };
            state.db_bindings = Some(Arc::new(db_bindings));
            if !db_emb.is_empty() {
                state.db_embedded_samplers = Some(Arc::from(db_emb));
            }
        } else if !info.pBindings.is_null() && info.bindingCount > 0 {
            let Some(bindings_slice) =
                checked_raw_slice(info.pBindings, info.bindingCount as usize)
            else {
                return sys::VK_ERROR_OUT_OF_HOST_MEMORY;
            };
            let flags_slice = checked_raw_slice(
                binding_flags_ptr,
                binding_flags_cnt.min(bindings_slice.len()),
            )
            .unwrap_or(&[]);
            let mutable_lists = checked_raw_slice(mutable_lists_ptr, mutable_lists_cnt);
            let Some(mut sorted_bindings) = try_vec_with_capacity::<(
                sys::VkDescriptorSetLayoutBinding,
                sys::VkDescriptorBindingFlags,
                u8,
            )>(bindings_slice.len()) else {
                return sys::VK_ERROR_OUT_OF_HOST_MEMORY;
            };
            for (i, &b) in bindings_slice.iter().enumerate() {
                let fl = flags_slice.get(i).copied().unwrap_or(0);
                if b.descriptorType == sys::VK_DESCRIPTOR_TYPE_MUTABLE_EXT {
                    state.has_mutable_bindings = true;
                }
                let kind = resolve_binding_kind_mask(b.descriptorType, i, mutable_lists)
                    .unwrap_or(DESC_KIND_ALL);
                sorted_bindings.push((b, fl, kind));
            }
            sorted_bindings.sort_by_key(|(b, _, _)| b.binding);

            // Inline storage is a bounded per-set slab. Refuse layouts whose inline blocks
            // cannot all be recorded instead of silently dropping blocks past the slab/mask.
            let mut inline_demand = LayoutDemand::default();
            for &(b, fl, _) in &sorted_bindings {
                if b.descriptorType == sys::VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK {
                    let is_var =
                        (fl & sys::VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT) != 0;
                    let requested = if is_var && b.descriptorCount == 0 {
                        4
                    } else {
                        b.descriptorCount
                    };
                    inline_demand.add(b.descriptorType, requested);
                }
            }
            if !inline_demand.inline_fits() {
                return sys::VK_ERROR_OUT_OF_HOST_MEMORY;
            }

            let mut used_mask: u16 = 0;
            let mut needs_remap = state.has_mutable_bindings;
            let mut total_slots_u64: u64 = 0;
            let mut has_var_binding = false;
            for &(b, fl, _) in &sorted_bindings {
                let is_inline = b.descriptorType == sys::VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK;
                let is_var = (fl & sys::VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT) != 0;
                if is_var {
                    has_var_binding = true;
                }
                let slot_count = if is_inline {
                    if b.descriptorCount > 0 || is_var {
                        1u32
                    } else {
                        0u32
                    }
                } else {
                    b.descriptorCount
                };
                total_slots_u64 = total_slots_u64.saturating_add(slot_count as u64);
                if slot_count == 0 {
                    continue;
                }
                if !needs_remap {
                    if (b.binding as u64).saturating_add(slot_count as u64)
                        > MAX_BINDINGS_PER_SET as u64
                    {
                        needs_remap = true;
                    } else {
                        for e in 0..slot_count {
                            let bit = 1u16 << (b.binding + e);
                            if (used_mask & bit) != 0 {
                                needs_remap = true;
                                break;
                            }
                            used_mask |= bit;
                        }
                    }
                }
            }

            let use_ext = total_slots_u64 > MAX_BINDINGS_PER_SET as u64
                || sorted_bindings.len() > MAX_BINDINGS_PER_SET
                || has_var_binding;
            if use_ext {
                let Some(mut ext_bindings) =
                    try_vec_with_capacity::<(u32, u32, u32, u8)>(sorted_bindings.len())
                else {
                    return sys::VK_ERROR_OUT_OF_HOST_MEMORY;
                };
                let mut ext_imm: Vec<(u32, DescriptorSamplerBinding)> = Vec::new();
                let mut next_buf: usize = 0;
                let mut next_img: usize = 0;
                let mut next_samp: usize = 0;
                let mut next_inline_off: usize = 0;
                let Some(mut dense_bases) = try_vec_with_capacity::<usize>(sorted_bindings.len())
                else {
                    return sys::VK_ERROR_OUT_OF_HOST_MEMORY;
                };
                let Some(mut dense_counts) = try_vec_with_capacity::<usize>(sorted_bindings.len())
                else {
                    return sys::VK_ERROR_OUT_OF_HOST_MEMORY;
                };
                dense_bases.resize(sorted_bindings.len(), 0);
                dense_counts.resize(sorted_bindings.len(), 0);
                let cap_limit = MAX_DESC_SET_SLOTS as usize;
                // Pass 1: assign buffer slots for inline uniform blocks first (`0..16`) so they
                // always fit inside `inline_mask: u16`.
                for (idx_i, &(b, fl, _)) in sorted_bindings.iter().enumerate() {
                    let is_inline =
                        b.descriptorType == sys::VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK;
                    let is_var =
                        (fl & sys::VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT) != 0;
                    if is_inline && (b.descriptorCount > 0 || is_var) {
                        dense_bases[idx_i] = next_buf;
                        dense_counts[idx_i] = 1;
                        next_buf = next_buf.saturating_add(1).min(cap_limit);
                    }
                }
                // Pass 1b: assign buffer slots for `*_DYNAMIC` buffers immediately after inline
                // blocks (`< 48 < DESC_PAGE_SIZE`) so dynamic offsets ALWAYS touch only Page 0!
                for (idx_i, &(b, _, _)) in sorted_bindings.iter().enumerate() {
                    let is_dyn = b.descriptorType == sys::VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC
                        || b.descriptorType == sys::VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC;
                    if is_dyn {
                        dense_bases[idx_i] = next_buf;
                        let capped =
                            (b.descriptorCount as usize).min(cap_limit.saturating_sub(next_buf));
                        dense_counts[idx_i] = capped;
                        next_buf = next_buf.saturating_add(capped);
                    }
                }
                // Pass 2: assign split per-type dense slots (`buf`, `img`, `samp`, aligned across
                // all resource planes in `kind` for combined/mutable bindings) in ascending
                // `vk_binding` order.
                for (idx_i, &(b, _, kind)) in sorted_bindings.iter().enumerate() {
                    let is_inline =
                        b.descriptorType == sys::VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK;
                    let is_dyn = b.descriptorType == sys::VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC
                        || b.descriptorType == sys::VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC;
                    if is_inline || is_dyn {
                        continue;
                    }
                    let mut base = 0usize;
                    if (kind & DESC_KIND_BUF) != 0 {
                        base = base.max(next_buf);
                    }
                    if (kind & DESC_KIND_IMG) != 0 {
                        base = base.max(next_img);
                    }
                    if (kind & DESC_KIND_SAMP) != 0 {
                        base = base.max(next_samp);
                    }
                    dense_bases[idx_i] = base;
                    let capped = (b.descriptorCount as usize).min(cap_limit.saturating_sub(base));
                    dense_counts[idx_i] = capped;
                    let end = base.saturating_add(capped);
                    if (kind & DESC_KIND_BUF) != 0 {
                        next_buf = end;
                    }
                    if (kind & DESC_KIND_IMG) != 0 {
                        next_img = end;
                    }
                    if (kind & DESC_KIND_SAMP) != 0 {
                        next_samp = end;
                    }
                }
                let samplers_guard = dev.pools.samplers.lock().unpoisoned();
                for (idx_i, &(b, fl, kind)) in sorted_bindings.iter().enumerate() {
                    let is_inline =
                        b.descriptorType == sys::VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK;
                    let is_var =
                        (fl & sys::VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT) != 0;
                    let base_slot = dense_bases[idx_i];
                    let slot_count = dense_counts[idx_i];
                    if is_var {
                        state.has_variable_count = true;
                        state.variable_binding = b.binding;
                        state.variable_base_slot = base_slot as u32;
                        state.variable_kind = kind;
                        state.variable_is_inline = is_inline;
                    }
                    if slot_count > 0 || is_var {
                        ext_bindings.push((b.binding, base_slot as u32, slot_count as u32, kind));
                    }
                    if is_inline {
                        if (b.descriptorCount > 0 || is_var) && base_slot < MAX_BINDINGS_PER_SET {
                            state.inline_declared_mask |= 1u16 << base_slot;
                            let sz = (b.descriptorCount as usize).min(MAX_INLINE_UBO_SLAB_BYTES);
                            let aligned_off = (next_inline_off + 15) & !15;
                            if aligned_off.saturating_add(sz) <= MAX_INLINE_UBO_SLAB_BYTES {
                                state.inline_offsets[base_slot] = aligned_off as u16;
                                state.inline_sizes[base_slot] = sz as u16;
                                if sz > 0 {
                                    state.inline_mask |= 1u16 << base_slot;
                                }
                                next_inline_off = aligned_off + sz;
                            }
                        }
                        continue;
                    }
                    let is_dyn = b.descriptorType == sys::VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC
                        || b.descriptorType == sys::VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC;
                    if is_dyn {
                        let rem = MAX_DYNAMIC_BUFFERS_PER_SET.saturating_sub(dyn_list.len());
                        let take = slot_count.min(rem);
                        if dyn_list.try_reserve(take).is_err() {
                            return sys::VK_ERROR_OUT_OF_HOST_MEMORY;
                        }
                        for e in 0..take {
                            dyn_list.push((base_slot.saturating_add(e)) as u32);
                        }
                    }
                    if !b.pImmutableSamplers.is_null()
                        && (b.descriptorType == sys::VK_DESCRIPTOR_TYPE_SAMPLER
                            || b.descriptorType == sys::VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER)
                    {
                        if let Some(imm_slice) = checked_raw_slice(b.pImmutableSamplers, slot_count)
                        {
                            for (e, &raw_s) in imm_slice.iter().enumerate() {
                                let idx = base_slot.saturating_add(e);
                                let sh = GenHandle::from_raw_handle(raw_s);
                                if sh.matches_kind(HandleKind::Sampler) {
                                    if let Some(s) = samplers_guard.get(sh.slot(), sh.generation())
                                    {
                                        if idx < MAX_BINDINGS_PER_SET {
                                            state.immutable_samplers[idx] = Some(s.0);
                                            state.has_immutable_samplers = true;
                                        }
                                        if ext_imm.try_reserve(1).is_err() {
                                            return sys::VK_ERROR_OUT_OF_HOST_MEMORY;
                                        }
                                        ext_imm.push((idx as u32, s.0));
                                    }
                                }
                            }
                        }
                    }
                }
                state.total_buf_slots = next_buf.min(u32::MAX as usize) as u32;
                state.total_img_slots = next_img.min(u32::MAX as usize) as u32;
                state.total_samp_slots = next_samp.min(u32::MAX as usize) as u32;
                state.ext_bindings = Some(Arc::new(ext_bindings));
                if !ext_imm.is_empty() {
                    state.ext_immutable_samplers = Some(Arc::new(ext_imm));
                }
            } else {
                let mut next_dense: usize = 0;
                let mut next_inline_off: usize = 0;
                let samplers_guard = dev.pools.samplers.lock().unpoisoned();
                for &(b, _, kind) in &sorted_bindings {
                    let is_inline =
                        b.descriptorType == sys::VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK;
                    let slot_count = if is_inline {
                        if b.descriptorCount > 0 {
                            1usize
                        } else {
                            0usize
                        }
                    } else {
                        b.descriptorCount as usize
                    };
                    let base_slot = if needs_remap {
                        if slot_count == 0 {
                            continue;
                        }
                        let base = next_dense;
                        if (state.sparse_count as usize) < MAX_BINDINGS_PER_SET
                            && base < MAX_BINDINGS_PER_SET
                        {
                            let clamped_cnt = slot_count.min(MAX_BINDINGS_PER_SET - base) as u8;
                            state.sparse_bindings[state.sparse_count as usize] =
                                (b.binding, base as u8, clamped_cnt, kind);
                            state.sparse_count += 1;
                        }
                        next_dense = next_dense.saturating_add(slot_count);
                        base
                    } else {
                        b.binding as usize
                    };

                    if is_inline && b.descriptorCount > 0 && base_slot < MAX_BINDINGS_PER_SET {
                        state.inline_declared_mask |= 1u16 << base_slot;
                        let sz = (b.descriptorCount as usize).min(MAX_INLINE_UBO_SLAB_BYTES);
                        let aligned_off = (next_inline_off + 15) & !15;
                        if aligned_off.saturating_add(sz) <= MAX_INLINE_UBO_SLAB_BYTES {
                            state.inline_offsets[base_slot] = aligned_off as u16;
                            state.inline_sizes[base_slot] = sz as u16;
                            state.inline_mask |= 1u16 << base_slot;
                            next_inline_off = aligned_off + sz;
                        }
                        continue;
                    }

                    let is_dyn = b.descriptorType == sys::VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC
                        || b.descriptorType == sys::VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC;
                    if is_dyn {
                        for e in 0..slot_count {
                            let idx = base_slot.saturating_add(e);
                            if idx < MAX_BINDINGS_PER_SET {
                                dyn_list.push(idx as u32);
                            }
                        }
                    }
                    if !b.pImmutableSamplers.is_null()
                        && (b.descriptorType == sys::VK_DESCRIPTOR_TYPE_SAMPLER
                            || b.descriptorType == sys::VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER)
                    {
                        let n = slot_count.min(MAX_BINDINGS_PER_SET.saturating_sub(base_slot));
                        if let Some(imm_slice) = checked_raw_slice(b.pImmutableSamplers, n) {
                            for (e, &raw_s) in imm_slice.iter().enumerate() {
                                let idx = base_slot + e;
                                let sh = GenHandle::from_raw_handle(raw_s);
                                if sh.matches_kind(HandleKind::Sampler) {
                                    if let Some(s) = samplers_guard.get(sh.slot(), sh.generation())
                                    {
                                        state.immutable_samplers[idx] = Some(s.0);
                                        state.has_immutable_samplers = true;
                                    }
                                }
                            }
                        }
                    }
                }
                state.total_buf_slots = MAX_BINDINGS_PER_SET as u32;
                state.total_img_slots = MAX_BINDINGS_PER_SET as u32;
                state.total_samp_slots = MAX_BINDINGS_PER_SET as u32;
            }
        }
        state.dynamic_count = dyn_list.len().min(MAX_DYNAMIC_BUFFERS_PER_SET);
        for (i, &b) in dyn_list.iter().take(state.dynamic_count).enumerate() {
            state.dynamic_bindings[i] = b;
        }

        let mut guard = dev.pools.desc_set_layouts.lock().unpoisoned();
        let Some((slot, gen)) = guard.insert(state) else {
            return sys::VK_ERROR_OUT_OF_HOST_MEMORY;
        };
        *p_set_layout =
            GenHandle::pack(HandleKind::DescriptorSetLayout, slot, gen).into_raw_handle();
        sys::VK_SUCCESS
    }

    pub(crate) unsafe fn get_descriptor_set_layout_support(
        _device: sys::VkDevice,
        p_create_info: *const sys::VkDescriptorSetLayoutCreateInfo,
        p_support: *mut sys::VkDescriptorSetLayoutSupport,
    ) {
        if p_create_info.is_null() || p_support.is_null() {
            return;
        }
        let info = &*p_create_info;
        let mut binding_flags_ptr: *const sys::VkDescriptorBindingFlags = core::ptr::null();
        let mut binding_flags_cnt: usize = 0;
        let mut mutable_lists_ptr: *const sys::VkMutableDescriptorTypeListEXT = core::ptr::null();
        let mut mutable_lists_cnt: usize = 0;
        walk_pnext(info.pNext, |node| {
            if (*node).sType
                == sys::VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO
            {
                let bf = &*(node as *const sys::VkDescriptorSetLayoutBindingFlagsCreateInfo);
                if !bf.pBindingFlags.is_null() && bf.bindingCount > 0 {
                    binding_flags_ptr = bf.pBindingFlags;
                    binding_flags_cnt = bf.bindingCount as usize;
                }
            } else if (*node).sType
                == sys::VK_STRUCTURE_TYPE_MUTABLE_DESCRIPTOR_TYPE_CREATE_INFO_EXT
            {
                let mc = &*(node as *const sys::VkMutableDescriptorTypeCreateInfoEXT);
                if !mc.pMutableDescriptorTypeLists.is_null()
                    && mc.mutableDescriptorTypeListCount > 0
                {
                    mutable_lists_ptr = mc.pMutableDescriptorTypeLists;
                    mutable_lists_cnt = mc.mutableDescriptorTypeListCount as usize;
                }
            }
        });

        // Validate FFI arrays before reading them; only flags/mutable lists for
        // actual bindings are ever read. An invalid array is answered as unsupported
        // rather than dereferenced.
        let bindings = checked_raw_slice(info.pBindings, info.bindingCount as usize);
        let flags = checked_raw_slice(
            binding_flags_ptr,
            binding_flags_cnt.min(info.bindingCount as usize),
        );
        let mutable_lists = if mutable_lists_cnt > 0 {
            checked_raw_slice(
                mutable_lists_ptr,
                mutable_lists_cnt.min(info.bindingCount as usize),
            )
        } else {
            Some(&[][..])
        };
        let mut others = LayoutDemand::default();
        let mut variable: Option<(sys::VkDescriptorSetLayoutBinding, u8)> = None;
        let valid_arrays = match (bindings, flags, mutable_lists) {
            (Some(bindings), Some(flags), Some(mutable_lists)) => {
                let mut ok = true;
                for (i, b) in bindings.iter().enumerate() {
                    let Some(kind) =
                        resolve_binding_kind_mask(b.descriptorType, i, Some(mutable_lists))
                    else {
                        ok = false;
                        break;
                    };
                    let fl = flags.get(i).copied().unwrap_or(0);
                    if (fl & sys::VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT) != 0 {
                        // Only the last flagged binding is variable-sized;
                        // any earlier flagged binding counts as ordinary.
                        if let Some((prev, prev_kind)) = variable.replace((*b, kind)) {
                            others.add_with_kind(
                                prev.descriptorType,
                                prev.descriptorCount,
                                prev_kind,
                            );
                        }
                    } else {
                        others.add_with_kind(b.descriptorType, b.descriptorCount, kind);
                    }
                }
                ok
            }
            _ => false,
        };

        let mut all = others;
        let mut max_var_count: u32 = 0;
        if let Some((var, var_kind)) = variable {
            let is_inline = var.descriptorType == sys::VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK;
            // Support is decided for the requested size; a size of zero stands for one
            // descriptor, or four bytes of an inline uniform block.
            let requested = match var.descriptorCount {
                0 if is_inline => 4,
                0 => 1,
                n => n,
            };
            all.add_with_kind(var.descriptorType, requested, var_kind);
            // The largest count for which this query still answers VK_TRUE:
            // the guaranteed room, or the recordable capacity past it,
            // whichever is larger.
            max_var_count = if !others.inline_fits() {
                0
            } else if is_inline {
                // Inline storage is bounded by the slab, mask and advertised block size
                // even inside the maxPerSetDescriptors guarantee.
                let capacity = if others.inline_blocks < MAX_BINDINGS_PER_SET as u64
                    && (others.descriptors < MAX_PER_SET_DESCRIPTORS as u64
                        || (others.representable() && others.buf_slots < MAX_DESC_SET_SLOTS))
                {
                    let rem =
                        (MAX_INLINE_UBO_SLAB_BYTES as u64).saturating_sub(others.inline_bytes);
                    rem.min(MAX_INLINE_UNIFORM_BLOCK_SIZE as u64) & !3
                } else {
                    0
                };
                capacity as u32
            } else {
                let guaranteed =
                    (MAX_PER_SET_DESCRIPTORS as u64).saturating_sub(others.descriptors);
                let capacity = if others.representable() {
                    others.remaining_slots_for_kind(var.descriptorType, var_kind)
                } else {
                    0
                };
                guaranteed.max(capacity) as u32
            };
        }

        let is_db_layout = (info.flags
            & (sys::VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT
                | sys::VK_DESCRIPTOR_SET_LAYOUT_CREATE_EMBEDDED_IMMUTABLE_SAMPLERS_BIT_EXT))
            != 0
            && (info.flags & sys::VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT) == 0;
        let is_embedded_samplers = (info.flags
            & sys::VK_DESCRIPTOR_SET_LAYOUT_CREATE_EMBEDDED_IMMUTABLE_SAMPLERS_BIT_EXT)
            != 0;
        if is_db_layout {
            let mut db_supported = valid_arrays;
            let mut db_max_var = 0u32;
            if let (Some(bindings), Some(flags), Some(mutable_lists)) =
                (bindings, flags, mutable_lists)
            {
                let align = vrooom_jit::DB_OFFSET_ALIGNMENT;
                let max_range = u32::MAX as u64;
                const MAX_EMBEDDED_IMM_SAMPLERS: u64 = 4096;
                let mut total_bytes = 0u64;
                let mut total_emb_samplers = 0u64;
                let mut var_binding: Option<(sys::VkDescriptorSetLayoutBinding, u32)> = None;
                for (i, &b) in bindings.iter().enumerate() {
                    let fl = flags.get(i).copied().unwrap_or(0);
                    let stride =
                        resolve_db_binding_stride(b.descriptorType, i, Some(mutable_lists));
                    let is_var =
                        (fl & sys::VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT) != 0;
                    if is_var {
                        if let Some((prev, prev_stride)) = var_binding.replace((b, stride)) {
                            if is_embedded_samplers {
                                total_emb_samplers =
                                    total_emb_samplers.saturating_add(prev.descriptorCount as u64);
                            } else {
                                total_bytes = total_bytes.saturating_add(align - 1) & !(align - 1);
                                let sz = if prev.descriptorType
                                    == sys::VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK
                                {
                                    prev.descriptorCount as u64
                                } else {
                                    (prev.descriptorCount as u64).saturating_mul(prev_stride as u64)
                                };
                                total_bytes = total_bytes.saturating_add(sz);
                            }
                        }
                    } else if is_embedded_samplers {
                        total_emb_samplers =
                            total_emb_samplers.saturating_add(b.descriptorCount as u64);
                    } else {
                        total_bytes = total_bytes.saturating_add(align - 1) & !(align - 1);
                        let sz = if b.descriptorType == sys::VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK
                        {
                            if b.descriptorCount > MAX_INLINE_UNIFORM_BLOCK_SIZE {
                                db_supported = false;
                            }
                            b.descriptorCount as u64
                        } else {
                            (b.descriptorCount as u64).saturating_mul(stride as u64)
                        };
                        total_bytes = total_bytes.saturating_add(sz);
                    }
                }
                if let Some((var, var_stride)) = var_binding {
                    let is_inline =
                        var.descriptorType == sys::VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK;
                    let req = match var.descriptorCount {
                        0 if is_inline => 4,
                        0 => 1,
                        n => n,
                    };
                    if !is_embedded_samplers {
                        total_bytes = total_bytes.saturating_add(align - 1) & !(align - 1);
                        let rem = max_range.saturating_sub(total_bytes);
                        if is_inline {
                            if req > MAX_INLINE_UNIFORM_BLOCK_SIZE || (req as u64) > rem {
                                db_supported = false;
                            }
                            db_max_var =
                                (rem.min(MAX_INLINE_UNIFORM_BLOCK_SIZE as u64) & !3) as u32;
                        } else if var_stride > 0 {
                            let req_bytes = (req as u64).saturating_mul(var_stride as u64);
                            if req_bytes > rem {
                                db_supported = false;
                            }
                            db_max_var = (rem / var_stride as u64).min(u32::MAX as u64) as u32;
                        }
                    } else {
                        let rem = MAX_EMBEDDED_IMM_SAMPLERS.saturating_sub(total_emb_samplers);
                        if (req as u64) > rem {
                            db_supported = false;
                        }
                        db_max_var = rem as u32;
                    }
                } else if is_embedded_samplers {
                    if total_emb_samplers > MAX_EMBEDDED_IMM_SAMPLERS {
                        db_supported = false;
                    }
                } else {
                    total_bytes = total_bytes.saturating_add(align - 1) & !(align - 1);
                    if total_bytes > max_range {
                        db_supported = false;
                    }
                }
            }
            (*p_support).supported = if db_supported {
                sys::VK_TRUE
            } else {
                sys::VK_FALSE
            };
            walk_pnext_mut((*p_support).pNext, |node| {
                if (*node).sType
                    == sys::VK_STRUCTURE_TYPE_DESCRIPTOR_SET_VARIABLE_DESCRIPTOR_COUNT_LAYOUT_SUPPORT
                {
                    let vs = &mut *(node
                        as *mut sys::VkDescriptorSetVariableDescriptorCountLayoutSupport);
                    vs.maxVariableDescriptorCount = db_max_var;
                }
            });
            return;
        }

        (*p_support).supported = if valid_arrays && all.supported() {
            sys::VK_TRUE
        } else {
            sys::VK_FALSE
        };
        walk_pnext_mut((*p_support).pNext, |node| {
            if (*node).sType
                == sys::VK_STRUCTURE_TYPE_DESCRIPTOR_SET_VARIABLE_DESCRIPTOR_COUNT_LAYOUT_SUPPORT
            {
                let vs =
                    &mut *(node as *mut sys::VkDescriptorSetVariableDescriptorCountLayoutSupport);
                vs.maxVariableDescriptorCount = max_var_count;
            }
        });
    }

    pub(crate) unsafe fn destroy_descriptor_set_layout(
        device: sys::VkDevice,
        descriptor_set_layout: sys::VkDescriptorSetLayout,
        _p_allocator: *const sys::VkAllocationCallbacks,
    ) {
        if device.is_null() || descriptor_set_layout.is_null() {
            return;
        }
        let dev = &*(device as *const VrooomDevice);
        let h = GenHandle::from_raw_handle(descriptor_set_layout);
        dev.pools
            .remove_object_name(sys::VK_OBJECT_TYPE_DESCRIPTOR_SET_LAYOUT, h.0);
        if h.matches_kind(HandleKind::DescriptorSetLayout) {
            dev.pools
                .desc_set_layouts
                .lock()
                .unpoisoned()
                .remove(h.slot(), h.generation());
        }
    }

    pub(crate) unsafe fn create_pipeline_layout(
        device: sys::VkDevice,
        p_create_info: *const sys::VkPipelineLayoutCreateInfo,
        _p_allocator: *const sys::VkAllocationCallbacks,
        p_pipeline_layout: *mut sys::VkPipelineLayout,
    ) -> sys::VkResult {
        if device.is_null() || p_create_info.is_null() || p_pipeline_layout.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        let info = &*p_create_info;
        let mut binding_remap: Vec<(u32, u32, u32)> = Vec::new();
        let mut set_layouts: [Option<Arc<DescriptorSetLayoutState>>; MAX_DESCRIPTOR_SETS] =
            core::array::from_fn(|_| None);
        if let Some(layout_slice) =
            checked_raw_slice(info.pSetLayouts, info.setLayoutCount as usize)
        {
            let dsls = dev.pools.desc_set_layouts.lock().unpoisoned();
            for (set_idx, &raw_dsl) in layout_slice.iter().enumerate() {
                let lh = GenHandle::from_raw_handle(raw_dsl);
                if !lh.matches_kind(HandleKind::DescriptorSetLayout) {
                    continue;
                }
                if let Some(dsl) = dsls.get(lh.slot(), lh.generation()) {
                    if set_idx < MAX_DESCRIPTOR_SETS {
                        set_layouts[set_idx] = Some(Arc::new(dsl.clone()));
                    }
                    let is_db_set = (dsl.flags
                        & (sys::VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT
                            | sys::VK_DESCRIPTOR_SET_LAYOUT_CREATE_EMBEDDED_IMMUTABLE_SAMPLERS_BIT_EXT))
                        != 0
                        && (dsl.flags & sys::VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT)
                            == 0;
                    if is_db_set {
                        continue;
                    }
                    if let Some(ref ext_b) = dsl.ext_bindings {
                        for &(vk_b, dense_b, _, _) in ext_b.iter() {
                            if vk_b != dense_b {
                                binding_remap.push((set_idx as u32, vk_b, dense_b));
                            }
                        }
                    } else if dsl.sparse_count > 0 {
                        for k in 0..dsl.sparse_count as usize {
                            let (vk_b, dense_b, _, _) = dsl.sparse_bindings[k];
                            binding_remap.push((set_idx as u32, vk_b, dense_b as u32));
                        }
                    }
                }
            }
        }
        let mut guard = dev.pools.pipeline_layouts.lock().unpoisoned();
        let Some((slot, gen)) = guard.insert(PipelineLayoutState {
            set_layout_count: info.setLayoutCount,
            set_layouts,
            binding_remap,
        }) else {
            return sys::VK_ERROR_OUT_OF_HOST_MEMORY;
        };
        *p_pipeline_layout =
            GenHandle::pack(HandleKind::PipelineLayout, slot, gen).into_raw_handle();
        sys::VK_SUCCESS
    }

    pub(crate) unsafe fn destroy_pipeline_layout(
        device: sys::VkDevice,
        pipeline_layout: sys::VkPipelineLayout,
        _p_allocator: *const sys::VkAllocationCallbacks,
    ) {
        if device.is_null() || pipeline_layout.is_null() {
            return;
        }
        let dev = &*(device as *const VrooomDevice);
        let h = GenHandle::from_raw_handle(pipeline_layout);
        dev.pools
            .remove_object_name(sys::VK_OBJECT_TYPE_PIPELINE_LAYOUT, h.0);
        if h.matches_kind(HandleKind::PipelineLayout) {
            dev.pools
                .pipeline_layouts
                .lock()
                .unpoisoned()
                .remove(h.slot(), h.generation());
        }
    }

    pub(crate) unsafe fn create_descriptor_pool(
        device: sys::VkDevice,
        p_create_info: *const sys::VkDescriptorPoolCreateInfo,
        _p_allocator: *const sys::VkAllocationCallbacks,
        p_descriptor_pool: *mut sys::VkDescriptorPool,
    ) -> sys::VkResult {
        if device.is_null() || p_create_info.is_null() || p_descriptor_pool.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        let info = &*p_create_info;
        let mut guard = dev.pools.desc_pools.lock().unpoisoned();
        let Some((slot, gen)) = guard.insert(DescriptorPoolState {
            max_sets: info.maxSets,
            allocated_sets: Vec::new(),
            allocated_index: HashMap::new(),
        }) else {
            return sys::VK_ERROR_OUT_OF_HOST_MEMORY;
        };
        *p_descriptor_pool =
            GenHandle::pack(HandleKind::DescriptorPool, slot, gen).into_raw_handle();
        sys::VK_SUCCESS
    }

    pub(crate) unsafe fn destroy_descriptor_pool(
        device: sys::VkDevice,
        descriptor_pool: sys::VkDescriptorPool,
        _p_allocator: *const sys::VkAllocationCallbacks,
    ) {
        if device.is_null() || descriptor_pool.is_null() {
            return;
        }
        let dev = &*(device as *const VrooomDevice);
        let h = GenHandle::from_raw_handle(descriptor_pool);
        dev.pools
            .remove_object_name(sys::VK_OBJECT_TYPE_DESCRIPTOR_POOL, h.0);
        if h.matches_kind(HandleKind::DescriptorPool) {
            let removed = dev
                .pools
                .desc_pools
                .lock()
                .unpoisoned()
                .remove(h.slot(), h.generation());
            if let Some(pool) = removed {
                if !pool.allocated_sets.is_empty() {
                    #[cfg(feature = "hardened")]
                    {
                        let mut allocated = pool.allocated_sets;
                        {
                            let mut sets = dev.pools.desc_sets.lock().unpoisoned();
                            allocated.retain(|sh| {
                                dev.pools
                                    .remove_object_name(sys::VK_OBJECT_TYPE_DESCRIPTOR_SET, sh.0);
                                sets.detach(sh.slot(), sh.generation())
                            });
                            dev.pools.bump_desc_sets_epoch_locked();
                        }
                        if !allocated.is_empty() {
                            dev.cp_shared.wait_cp_idle();
                            dev.pools.drain_hardened_host_readers();
                            let mut sets = dev.pools.desc_sets.lock().unpoisoned();
                            for sh in allocated {
                                sets.finish_detached_recycle(
                                    sh.slot(),
                                    DescriptorSetSlot::reset_for_reuse,
                                );
                            }
                        }
                    }
                    #[cfg(not(feature = "hardened"))]
                    {
                        let mut sets = dev.pools.desc_sets.lock().unpoisoned();
                        for sh in pool.allocated_sets {
                            dev.pools
                                .remove_object_name(sys::VK_OBJECT_TYPE_DESCRIPTOR_SET, sh.0);
                            sets.remove_recycle(
                                sh.slot(),
                                sh.generation(),
                                DescriptorSetSlot::reset_for_reuse,
                            );
                        }
                        dev.pools.bump_desc_sets_epoch_locked();
                    }
                }
            }
        }
    }

    pub(crate) unsafe fn reset_descriptor_pool(
        device: sys::VkDevice,
        descriptor_pool: sys::VkDescriptorPool,
        _flags: sys::VkDescriptorPoolResetFlags,
    ) -> sys::VkResult {
        if device.is_null() || descriptor_pool.is_null() {
            return sys::VK_SUCCESS;
        }
        let dev = &*(device as *const VrooomDevice);
        let h = GenHandle::from_raw_handle(descriptor_pool);
        if h.matches_kind(HandleKind::DescriptorPool) {
            #[cfg(feature = "hardened")]
            {
                let mut sets_to_free = {
                    let mut pools = dev.pools.desc_pools.lock().unpoisoned();
                    pools
                        .get_mut(h.slot(), h.generation())
                        .map(DescriptorPoolState::take_all_sets)
                        .unwrap_or_default()
                };
                if !sets_to_free.is_empty() {
                    {
                        let mut sets = dev.pools.desc_sets.lock().unpoisoned();
                        sets_to_free.retain(|sh| {
                            dev.pools
                                .remove_object_name(sys::VK_OBJECT_TYPE_DESCRIPTOR_SET, sh.0);
                            sets.detach(sh.slot(), sh.generation())
                        });
                        dev.pools.bump_desc_sets_epoch_locked();
                    }
                    if !sets_to_free.is_empty() {
                        dev.cp_shared.wait_cp_idle();
                        dev.pools.drain_hardened_host_readers();
                        let mut sets = dev.pools.desc_sets.lock().unpoisoned();
                        for sh in sets_to_free {
                            sets.finish_detached_recycle(
                                sh.slot(),
                                DescriptorSetSlot::reset_for_reuse,
                            );
                        }
                    }
                }
            }
            #[cfg(not(feature = "hardened"))]
            {
                let mut pools = dev.pools.desc_pools.lock().unpoisoned();
                if let Some(pool) = pools.get_mut(h.slot(), h.generation()) {
                    if !pool.allocated_sets.is_empty() {
                        let mut sets = dev.pools.desc_sets.lock().unpoisoned();
                        for sh in pool.take_all_sets() {
                            dev.pools
                                .remove_object_name(sys::VK_OBJECT_TYPE_DESCRIPTOR_SET, sh.0);
                            sets.remove_recycle(
                                sh.slot(),
                                sh.generation(),
                                DescriptorSetSlot::reset_for_reuse,
                            );
                        }
                        dev.pools.bump_desc_sets_epoch_locked();
                    }
                }
            }
        }
        sys::VK_SUCCESS
    }

    pub(crate) unsafe fn allocate_descriptor_sets(
        device: sys::VkDevice,
        p_allocate_info: *const sys::VkDescriptorSetAllocateInfo,
        p_descriptor_sets: *mut sys::VkDescriptorSet,
    ) -> sys::VkResult {
        if device.is_null() || p_allocate_info.is_null() || p_descriptor_sets.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        let info = &*p_allocate_info;
        let count = info.descriptorSetCount as usize;
        if count == 0 {
            return sys::VK_SUCCESS;
        }
        let pool_h = GenHandle::from_raw_handle(info.descriptorPool);
        let layouts = dev.pools.desc_set_layouts.lock().unpoisoned();
        let mut pools = dev.pools.desc_pools.lock().unpoisoned();
        let mut sets = dev.pools.desc_sets.lock().unpoisoned();
        let mut var_counts_ptr: *const u32 = core::ptr::null();
        let mut var_counts_len: usize = 0;
        if !info.pNext.is_null() {
            walk_pnext(info.pNext, |node| {
                if (*node).sType
                    == sys::VK_STRUCTURE_TYPE_DESCRIPTOR_SET_VARIABLE_DESCRIPTOR_COUNT_ALLOCATE_INFO
                {
                    let vi =
                        &*(node as *const sys::VkDescriptorSetVariableDescriptorCountAllocateInfo);
                    if !vi.pDescriptorCounts.is_null() && vi.descriptorSetCount > 0 {
                        var_counts_ptr = vi.pDescriptorCounts;
                        var_counts_len = vi.descriptorSetCount as usize;
                    }
                }
            });
        }

        let mut pool_opt = if pool_h.matches_kind(HandleKind::DescriptorPool) {
            pools.get_mut(pool_h.slot(), pool_h.generation())
        } else {
            None
        };
        if let Some(ref pool) = pool_opt {
            if pool.allocated_sets.len().saturating_add(count) > pool.max_sets as usize {
                stats::STATS.desc_sets_fail.fetch_add(1, Ordering::Relaxed);
                return sys::VK_ERROR_OUT_OF_POOL_MEMORY;
            }
        }
        let prev_pool_len = pool_opt.as_ref().map_or(0, |p| p.allocated_sets.len());
        let mut fallback_handles: Vec<GenHandle> = Vec::new();
        if pool_opt.is_none() && count > 1 && fallback_handles.try_reserve(count).is_err() {
            return sys::VK_ERROR_OUT_OF_HOST_MEMORY;
        }

        for i in 0..count {
            let lh = if !info.pSetLayouts.is_null() {
                GenHandle::from_raw_handle(*info.pSetLayouts.add(i))
            } else {
                GenHandle::NULL
            };
            let layout_opt = if !lh.is_null() {
                layouts.get(lh.slot(), lh.generation())
            } else {
                None
            };
            let var_count_opt = if let Some(layout) = layout_opt {
                if layout.has_variable_count && i < var_counts_len {
                    Some(*var_counts_ptr.add(i))
                } else if layout.has_variable_count {
                    Some(0)
                } else {
                    None
                }
            } else {
                None
            };

            let Some((slot, gen)) = sets.alloc_reused(DescriptorSetSlot::default, |ds_slot| {
                let mut ds = ds_slot.inner.write().unpoisoned();
                ds.layout = lh;
                if let Some(layout) = layout_opt {
                    ds.dynamic_count = layout.dynamic_count as u8;
                    if layout.dynamic_count > 0 {
                        ds.dynamic_bindings = layout.dynamic_bindings;
                    }
                    ds.sparse_count = layout.sparse_count;
                    if layout.sparse_count > 0 {
                        ds.sparse_bindings = layout.sparse_bindings;
                    }
                    ds.has_mutable_bindings = layout.has_mutable_bindings;
                    ds.inline_mask = layout.inline_mask;
                    ds.inline_declared_mask = layout.inline_declared_mask;
                    if layout.inline_declared_mask != 0 {
                        ds.inline_offsets = layout.inline_offsets;
                        ds.inline_sizes = layout.inline_sizes;
                    }

                    let (actual_buf_slots, actual_img_slots, actual_samp_slots) =
                        if let Some(var_cnt) = var_count_opt {
                            if layout.variable_is_inline {
                                let b_slot = layout.variable_base_slot as usize;
                                if b_slot < MAX_BINDINGS_PER_SET {
                                    let off = ds.inline_offsets[b_slot] as usize;
                                    let max_rem = MAX_INLINE_UBO_SLAB_BYTES.saturating_sub(off);
                                    let cap = max_rem
                                        .min(MAX_INLINE_UNIFORM_BLOCK_SIZE as usize)
                                        .min(layout.inline_sizes[b_slot] as usize);
                                    let sz = (var_cnt as usize).min(cap);
                                    ds.inline_sizes[b_slot] = sz as u16;
                                    if sz > 0 {
                                        ds.inline_mask |= 1u16 << b_slot;
                                    } else {
                                        ds.inline_mask &= !(1u16 << b_slot);
                                    }
                                }
                                ds.ext_bindings = layout.ext_bindings.clone();
                                (
                                    layout.total_buf_slots,
                                    layout.total_img_slots,
                                    layout.total_samp_slots,
                                )
                            } else {
                                let capped_var = var_cnt.min(
                                    (MAX_DESC_SET_SLOTS as u32)
                                        .saturating_sub(layout.variable_base_slot),
                                );
                                if let Some(ref ext_b) = layout.ext_bindings {
                                    let mut adj = (**ext_b).clone();
                                    for entry in &mut adj {
                                        if entry.0 == layout.variable_binding {
                                            entry.2 = capped_var;
                                        }
                                    }
                                    ds.ext_bindings = Some(Arc::new(adj));
                                }
                                let var_end = layout.variable_base_slot.saturating_add(capped_var);
                                let vk = layout.variable_kind;
                                (
                                    if (vk & DESC_KIND_BUF) != 0 {
                                        var_end
                                    } else {
                                        layout.total_buf_slots
                                    },
                                    if (vk & DESC_KIND_IMG) != 0 {
                                        var_end
                                    } else {
                                        layout.total_img_slots
                                    },
                                    if (vk & DESC_KIND_SAMP) != 0 {
                                        var_end
                                    } else {
                                        layout.total_samp_slots
                                    },
                                )
                            }
                        } else {
                            if layout.ext_bindings.is_some() {
                                ds.ext_bindings = layout.ext_bindings.clone();
                            }
                            (
                                layout.total_buf_slots,
                                layout.total_img_slots,
                                layout.total_samp_slots,
                            )
                        };

                    ds.total_buf_slots = actual_buf_slots;
                    ds.total_img_slots = actual_img_slots;
                    ds.total_samp_slots = actual_samp_slots;
                    if (actual_buf_slots as usize) > MAX_BINDINGS_PER_SET
                        || (actual_img_slots as usize) > MAX_BINDINGS_PER_SET
                        || (actual_samp_slots as usize) > MAX_BINDINGS_PER_SET
                    {
                        ds.ext = Some(Arc::new(DescriptorSetExtStorage::default()));
                    }
                    let samp_cap = ds.slot_capacity_for_kind(DESC_KIND_SAMP);
                    if let Some(ref ext_imm) = layout.ext_immutable_samplers {
                        for &(s_idx, imm) in ext_imm.iter() {
                            if (s_idx as usize) < samp_cap {
                                ds.write_immutable_sampler(s_idx as usize, imm);
                            }
                        }
                    } else if layout.has_immutable_samplers {
                        for b in 0..MAX_BINDINGS_PER_SET {
                            if let Some(imm) = layout.immutable_samplers[b] {
                                ds.write_immutable_sampler(b, imm);
                            }
                        }
                    }
                    if ds.inline_mask != 0 {
                        ds.init_inline_ubo();
                    }
                }
            }) else {
                // Roll back any sets allocated earlier in this call per Vulkan spec,
                // using fixed stack chunks so OOM rollback performs zero heap allocations.
                #[cfg(feature = "hardened")]
                {
                    let mut chunk = [0u32; 64];
                    let mut chunk_len = 0usize;
                    let flush_chunk = |slots: &mut [u32; 64], len: &mut usize| {
                        if *len == 0 {
                            return;
                        }
                        dev.cp_shared.wait_cp_idle();
                        dev.pools.drain_hardened_host_readers();
                        let mut sets_g = dev.pools.desc_sets.lock().unpoisoned();
                        for &slot in &slots[..*len] {
                            sets_g
                                .finish_detached_recycle(slot, DescriptorSetSlot::reset_for_reuse);
                        }
                        *len = 0;
                    };
                    if let Some(ref mut pool) = pool_opt {
                        let mut cursor = pool.allocated_sets.len();
                        drop(sets);
                        drop(pools);
                        drop(layouts);
                        while cursor > prev_pool_len {
                            {
                                let mut pools_g = dev.pools.desc_pools.lock().unpoisoned();
                                let mut sets_g = dev.pools.desc_sets.lock().unpoisoned();
                                if let Some(pool_g) =
                                    pools_g.get_mut(pool_h.slot(), pool_h.generation())
                                {
                                    while pool_g.allocated_sets.len() > prev_pool_len
                                        && chunk_len < chunk.len()
                                    {
                                        if let Some(prev) = pool_g.pop_set() {
                                            if sets_g.detach(prev.slot(), prev.generation()) {
                                                chunk[chunk_len] = prev.slot();
                                                chunk_len += 1;
                                            }
                                        }
                                    }
                                    cursor = pool_g.allocated_sets.len();
                                } else {
                                    break;
                                }
                            }
                            flush_chunk(&mut chunk, &mut chunk_len);
                        }
                    } else {
                        let mut idx = 0usize;
                        let total = fallback_handles.len();
                        drop(sets);
                        drop(pools);
                        drop(layouts);
                        while idx < total {
                            {
                                let mut sets_g = dev.pools.desc_sets.lock().unpoisoned();
                                while idx < total && chunk_len < chunk.len() {
                                    let prev = fallback_handles[idx];
                                    idx += 1;
                                    if sets_g.detach(prev.slot(), prev.generation()) {
                                        chunk[chunk_len] = prev.slot();
                                        chunk_len += 1;
                                    }
                                }
                            }
                            flush_chunk(&mut chunk, &mut chunk_len);
                        }
                    }
                }
                #[cfg(not(feature = "hardened"))]
                {
                    if let Some(ref mut pool) = pool_opt {
                        while pool.allocated_sets.len() > prev_pool_len {
                            if let Some(prev) = pool.pop_set() {
                                sets.remove_recycle(
                                    prev.slot(),
                                    prev.generation(),
                                    DescriptorSetSlot::reset_for_reuse,
                                );
                            }
                        }
                    } else {
                        for prev in fallback_handles {
                            sets.remove_recycle(
                                prev.slot(),
                                prev.generation(),
                                DescriptorSetSlot::reset_for_reuse,
                            );
                        }
                    }
                }
                stats::STATS.desc_sets_fail.fetch_add(1, Ordering::Relaxed);
                stats::STATS.pool_errors.fetch_add(1, Ordering::Relaxed);
                stats::log_anomaly("pool", "desc_sets pool exhausted!");
                return sys::VK_ERROR_OUT_OF_POOL_MEMORY;
            };
            let sh = GenHandle::pack(HandleKind::DescriptorSet, slot, gen);
            if let Some(ref mut pool) = pool_opt {
                pool.push_set(sh);
            } else if count > 1 {
                fallback_handles.push(sh);
            }
            stats::STATS.desc_sets_alloc.fetch_add(1, Ordering::Relaxed);
            *p_descriptor_sets.add(i) = sh.into_raw_handle();
        }
        sys::VK_SUCCESS
    }

    pub(crate) unsafe fn free_descriptor_sets(
        device: sys::VkDevice,
        descriptor_pool: sys::VkDescriptorPool,
        descriptor_set_count: u32,
        p_descriptor_sets: *const sys::VkDescriptorSet,
    ) -> sys::VkResult {
        if device.is_null() || p_descriptor_sets.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        let pool_h = GenHandle::from_raw_handle(descriptor_pool);
        #[cfg(feature = "hardened")]
        {
            const CHUNK: usize = 64;
            let total = descriptor_set_count as usize;
            let mut offset = 0usize;
            while offset < total {
                let end = (offset + CHUNK).min(total);
                let mut detached = [0u32; CHUNK];
                let mut n_detached = 0usize;
                {
                    let mut pools = dev.pools.desc_pools.lock().unpoisoned();
                    let mut sets = dev.pools.desc_sets.lock().unpoisoned();
                    let mut pool_opt = if pool_h.matches_kind(HandleKind::DescriptorPool) {
                        pools.get_mut(pool_h.slot(), pool_h.generation())
                    } else {
                        None
                    };
                    for i in offset..end {
                        let h = GenHandle::from_raw_handle(*p_descriptor_sets.add(i));
                        dev.pools
                            .remove_object_name(sys::VK_OBJECT_TYPE_DESCRIPTOR_SET, h.0);
                        if h.matches_kind(HandleKind::DescriptorSet) {
                            if sets.detach(h.slot(), h.generation()) {
                                detached[n_detached] = h.slot();
                                n_detached += 1;
                            }
                            if let Some(ref mut pool) = pool_opt {
                                pool.remove_set(h);
                            }
                        }
                    }
                    dev.pools.bump_desc_sets_epoch_locked();
                }
                if n_detached > 0 {
                    dev.cp_shared.wait_cp_idle();
                    dev.pools.drain_hardened_host_readers();
                    let mut sets = dev.pools.desc_sets.lock().unpoisoned();
                    for &slot in &detached[..n_detached] {
                        sets.finish_detached_recycle(slot, DescriptorSetSlot::reset_for_reuse);
                    }
                }
                offset = end;
            }
        }
        #[cfg(not(feature = "hardened"))]
        {
            let mut pools = dev.pools.desc_pools.lock().unpoisoned();
            let mut sets = dev.pools.desc_sets.lock().unpoisoned();
            let mut pool_opt = if pool_h.matches_kind(HandleKind::DescriptorPool) {
                pools.get_mut(pool_h.slot(), pool_h.generation())
            } else {
                None
            };
            for i in 0..descriptor_set_count as usize {
                let h = GenHandle::from_raw_handle(*p_descriptor_sets.add(i));
                dev.pools
                    .remove_object_name(sys::VK_OBJECT_TYPE_DESCRIPTOR_SET, h.0);
                if h.matches_kind(HandleKind::DescriptorSet) {
                    sets.remove_recycle(
                        h.slot(),
                        h.generation(),
                        DescriptorSetSlot::reset_for_reuse,
                    );
                    if let Some(ref mut pool) = pool_opt {
                        pool.remove_set(h);
                    }
                }
            }
            if descriptor_set_count > 0 {
                dev.pools.bump_desc_sets_epoch_locked();
            }
        }
        sys::VK_SUCCESS
    }

    pub(crate) unsafe fn update_descriptor_sets(
        device: sys::VkDevice,
        descriptor_write_count: u32,
        p_descriptor_writes: *const sys::VkWriteDescriptorSet,
        descriptor_copy_count: u32,
        p_descriptor_copies: *const sys::VkCopyDescriptorSet,
    ) {
        if device.is_null() {
            return;
        }
        let writes =
            checked_raw_slice(p_descriptor_writes, descriptor_write_count as usize).unwrap_or(&[]);
        let copies =
            checked_raw_slice(p_descriptor_copies, descriptor_copy_count as usize).unwrap_or(&[]);
        if writes.is_empty() && copies.is_empty() {
            return;
        }
        let dev = &*(device as *const VrooomDevice);
        let pools = &dev.pools;
        #[cfg(feature = "hardened")]
        let _host_slab_guard = pools.hardened_host_read_lock.read().unpoisoned();

        // Lock-free updates using ConcurrentSlab: per Vulkan §14.2.5, host access to
        // `pDescriptorWrites[i].dstSet` and `pDescriptorCopies[i].dstSet` is externally
        // synchronized, and referenced buffers/views/samplers remain valid and immutable
        // for the duration of the call.
        for w in writes {
            let set_h = GenHandle::from_raw_handle(w.dstSet);
            if !set_h.matches_kind(HandleKind::DescriptorSet) {
                continue;
            }
            let Some(ds_slot) = pools
                .desc_sets
                .get_ref_lockfree(set_h.slot(), set_h.generation())
            else {
                continue;
            };
            let mut ds = ds_slot.inner.write().unpoisoned();
            let fast_linear = ds.ext.is_none()
                && ds.ext_bindings.is_none()
                && ds.sparse_count == 0
                && !ds.has_mutable_bindings;
            let cnt = w.descriptorCount as usize;
            match w.descriptorType {
                sys::VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER
                | sys::VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
                | sys::VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC
                | sys::VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC => {
                    let Some(buf_infos) = checked_raw_slice(w.pBufferInfo, cnt) else {
                        continue;
                    };
                    if fast_linear {
                        let base =
                            (w.dstBinding as usize).saturating_add(w.dstArrayElement as usize);
                        let end = base.saturating_add(cnt).min(MAX_BINDINGS_PER_SET);
                        for idx in base..end {
                            let bi = &buf_infos[idx - base];
                            if bi.buffer.is_null() {
                                ds.buffers[idx] = DescriptorBufferBinding::default();
                                ds.buffer_avail_sizes[idx] = 0;
                                ds.buffer_whole_size[idx] = false;
                                ds.buffers_mask &= !(1u16 << idx);
                                continue;
                            }
                            let buf_h = GenHandle::from_raw_handle(bi.buffer);
                            let mut wrote = false;
                            if buf_h.matches_kind(HandleKind::Buffer) {
                                if let Some(buf) = pools
                                    .buffers
                                    .get_ref_lockfree(buf_h.slot(), buf_h.generation())
                                {
                                    if !buf.bound_ptr.is_null() && bi.offset <= buf.bound_size {
                                        let avail = buf.bound_size - bi.offset;
                                        let whole = bi.range == u64::MAX;
                                        let range = if whole { avail } else { bi.range.min(avail) };
                                        ds.buffers[idx] = DescriptorBufferBinding {
                                            ptr: buf.bound_ptr.add(bi.offset as usize),
                                            size: range,
                                        };
                                        ds.buffer_avail_sizes[idx] = avail;
                                        ds.buffer_whole_size[idx] = whole;
                                        ds.buffers_mask |= 1u16 << idx;
                                        wrote = true;
                                    }
                                }
                            }
                            if !wrote {
                                ds.buffers[idx] = DescriptorBufferBinding::default();
                                ds.buffer_avail_sizes[idx] = 0;
                                ds.buffer_whole_size[idx] = false;
                                ds.buffers_mask &= !(1u16 << idx);
                            }
                        }
                    } else {
                        let mut spans: Vec<(usize, usize, usize, u8)> = Vec::new();
                        ds.for_each_binding_span(
                            w.dstBinding,
                            w.dstArrayElement,
                            cnt,
                            |elem_off, dst_base, run_len, kind| {
                                spans.push((elem_off, dst_base, run_len, kind));
                            },
                        );
                        let cap = ds.slot_capacity_for_kind(DESC_KIND_BUF);
                        for (elem_off, dst_base, run_len, span_kind) in spans {
                            if dst_base >= cap {
                                stats::STATS.binding_oob.fetch_add(1, Ordering::Relaxed);
                                break;
                            }
                            let eff_len = run_len.min(cap - dst_base);
                            ds.write_buffer_run(dst_base, eff_len, |rel| {
                                let bi = &buf_infos[elem_off + rel];
                                if !bi.buffer.is_null() {
                                    let buf_h = GenHandle::from_raw_handle(bi.buffer);
                                    if buf_h.matches_kind(HandleKind::Buffer) {
                                        if let Some(buf) = pools
                                            .buffers
                                            .get_ref_lockfree(buf_h.slot(), buf_h.generation())
                                        {
                                            if !buf.bound_ptr.is_null()
                                                && bi.offset <= buf.bound_size
                                            {
                                                let avail = buf.bound_size - bi.offset;
                                                let whole = bi.range == u64::MAX;
                                                let range =
                                                    if whole { avail } else { bi.range.min(avail) };
                                                return (
                                                    DescriptorBufferBinding {
                                                        ptr: buf.bound_ptr.add(bi.offset as usize),
                                                        size: range,
                                                    },
                                                    avail,
                                                    whole,
                                                );
                                            }
                                        }
                                    }
                                }
                                (DescriptorBufferBinding::default(), 0, false)
                            });
                            ds.clear_planes_run(dst_base, eff_len, span_kind & !DESC_KIND_BUF);
                        }
                    }
                }
                sys::VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER
                | sys::VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE
                | sys::VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
                | sys::VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT
                | sys::VK_DESCRIPTOR_TYPE_SAMPLER => {
                    let Some(img_infos) = checked_raw_slice(w.pImageInfo, cnt) else {
                        continue;
                    };
                    let wants_img = w.descriptorType != sys::VK_DESCRIPTOR_TYPE_SAMPLER;
                    let wants_samp = w.descriptorType == sys::VK_DESCRIPTOR_TYPE_SAMPLER
                        || w.descriptorType == sys::VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
                    if fast_linear {
                        let base =
                            (w.dstBinding as usize).saturating_add(w.dstArrayElement as usize);
                        let end = base.saturating_add(cnt).min(MAX_BINDINGS_PER_SET);
                        for idx in base..end {
                            let ii = &img_infos[idx - base];
                            if wants_img {
                                let mut wrote_img = false;
                                if !ii.imageView.is_null() {
                                    let vh = GenHandle::from_raw_handle(ii.imageView);
                                    if vh.matches_kind(HandleKind::ImageView) {
                                        if let Some(view) = pools
                                            .image_views
                                            .get_ref_lockfree(vh.slot(), vh.generation())
                                        {
                                            if let Some(ref binding) = view.cached_desc_binding {
                                                ds.images[idx] = *binding;
                                                if !binding.ptr.is_null() {
                                                    ds.images_mask |= 1u16 << idx;
                                                } else {
                                                    ds.images_mask &= !(1u16 << idx);
                                                }
                                                wrote_img = true;
                                            } else {
                                                let imgs = pools.images.lock().unpoisoned();
                                                if let Some(img) = imgs
                                                    .get(view.image.slot(), view.image.generation())
                                                {
                                                    let b = img.to_descriptor_binding(view);
                                                    ds.images[idx] = b;
                                                    if !b.ptr.is_null() {
                                                        ds.images_mask |= 1u16 << idx;
                                                    } else {
                                                        ds.images_mask &= !(1u16 << idx);
                                                    }
                                                    wrote_img = true;
                                                }
                                            }
                                        }
                                    }
                                }
                                if !wrote_img {
                                    ds.images[idx] = DescriptorImageBinding::default();
                                    ds.images_mask &= !(1u16 << idx);
                                }
                            }
                            if wants_samp && !ds.has_immutable_sampler[idx] {
                                let mut wrote_samp = false;
                                if !ii.sampler.is_null() {
                                    let sh = GenHandle::from_raw_handle(ii.sampler);
                                    if sh.matches_kind(HandleKind::Sampler) {
                                        if let Some(samp) = pools
                                            .samplers
                                            .get_ref_lockfree(sh.slot(), sh.generation())
                                        {
                                            ds.samplers[idx] = samp.0;
                                            ds.samplers_mask |= 1u16 << idx;
                                            wrote_samp = true;
                                        }
                                    }
                                }
                                if !wrote_samp {
                                    ds.samplers[idx] = DescriptorSamplerBinding::default();
                                    ds.samplers_mask &= !(1u16 << idx);
                                }
                            }
                        }
                    } else {
                        let mut spans: Vec<(usize, usize, usize, u8)> = Vec::new();
                        ds.for_each_binding_span(
                            w.dstBinding,
                            w.dstArrayElement,
                            cnt,
                            |elem_off, dst_base, run_len, kind| {
                                spans.push((elem_off, dst_base, run_len, kind));
                            },
                        );
                        let img_cap = ds.slot_capacity_for_kind(DESC_KIND_IMG);
                        let samp_cap = ds.slot_capacity_for_kind(DESC_KIND_SAMP);
                        let written_kind = (if wants_img { DESC_KIND_IMG } else { 0 })
                            | (if wants_samp { DESC_KIND_SAMP } else { 0 });
                        for (elem_off, dst_base, run_len, span_kind) in spans {
                            let mut cleared_len = 0usize;
                            if wants_img {
                                if dst_base >= img_cap {
                                    stats::STATS.binding_oob.fetch_add(1, Ordering::Relaxed);
                                    break;
                                }
                                let eff_len = run_len.min(img_cap - dst_base);
                                cleared_len = cleared_len.max(eff_len);
                                ds.write_image_run(dst_base, eff_len, |rel| {
                                    let ii = &img_infos[elem_off + rel];
                                    if !ii.imageView.is_null() {
                                        let vh = GenHandle::from_raw_handle(ii.imageView);
                                        if vh.matches_kind(HandleKind::ImageView) {
                                            if let Some(view) = pools
                                                .image_views
                                                .get_ref_lockfree(vh.slot(), vh.generation())
                                            {
                                                if let Some(binding) = view.cached_desc_binding {
                                                    return binding;
                                                }
                                                let imgs = pools.images.lock().unpoisoned();
                                                if let Some(img) = imgs
                                                    .get(view.image.slot(), view.image.generation())
                                                {
                                                    return img.to_descriptor_binding(view);
                                                }
                                            }
                                        }
                                    }
                                    DescriptorImageBinding::default()
                                });
                            }
                            if wants_samp {
                                if dst_base >= samp_cap {
                                    stats::STATS.binding_oob.fetch_add(1, Ordering::Relaxed);
                                    break;
                                }
                                let eff_len = run_len.min(samp_cap - dst_base);
                                cleared_len = cleared_len.max(eff_len);
                                ds.write_sampler_run(dst_base, eff_len, |rel| {
                                    let ii = &img_infos[elem_off + rel];
                                    if !ii.sampler.is_null() {
                                        let sh = GenHandle::from_raw_handle(ii.sampler);
                                        if sh.matches_kind(HandleKind::Sampler) {
                                            if let Some(samp) = pools
                                                .samplers
                                                .get_ref_lockfree(sh.slot(), sh.generation())
                                            {
                                                return Some(samp.0);
                                            }
                                        }
                                    }
                                    None
                                });
                            }
                            ds.clear_planes_run(dst_base, cleared_len, span_kind & !written_kind);
                        }
                    }
                }
                sys::VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER
                | sys::VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER => {
                    let Some(bv_slice) = checked_raw_slice(w.pTexelBufferView, cnt) else {
                        continue;
                    };
                    let mut spans: Vec<(usize, usize, usize, u8)> = Vec::new();
                    ds.for_each_binding_span(
                        w.dstBinding,
                        w.dstArrayElement,
                        cnt,
                        |elem_off, dst_base, run_len, kind| {
                            spans.push((elem_off, dst_base, run_len, kind));
                        },
                    );
                    let cap = ds.slot_capacity_for_kind(DESC_KIND_IMG);
                    for (elem_off, dst_base, run_len, span_kind) in spans {
                        if dst_base >= cap {
                            break;
                        }
                        let eff_len = run_len.min(cap - dst_base);
                        ds.write_image_run(dst_base, eff_len, |rel| {
                            let bv_raw = bv_slice[elem_off + rel];
                            if !bv_raw.is_null() {
                                let bvh = GenHandle::from_raw_handle(bv_raw);
                                if bvh.matches_kind(HandleKind::BufferView) {
                                    if let Some(bv) = pools
                                        .buffer_views
                                        .get_ref_lockfree(bvh.slot(), bvh.generation())
                                    {
                                        if let Some(binding) = bv.cached_desc_binding {
                                            return binding;
                                        }
                                        if let Some(buf) = pools.buffers.get_ref_lockfree(
                                            bv.buffer.slot(),
                                            bv.buffer.generation(),
                                        ) {
                                            return bv.to_descriptor_binding(buf);
                                        }
                                    }
                                }
                            }
                            DescriptorImageBinding::default()
                        });
                        ds.clear_planes_run(dst_base, eff_len, span_kind & !DESC_KIND_IMG);
                    }
                }
                sys::VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK => {
                    let mut inline_ptr: *const u8 = core::ptr::null();
                    let mut inline_size: usize = 0;
                    walk_pnext(w.pNext, |node| {
                        if (*node).sType
                            == sys::VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_INLINE_UNIFORM_BLOCK
                        {
                            let ib = &*(node as *const sys::VkWriteDescriptorSetInlineUniformBlock);
                            inline_ptr = ib.pData as *const u8;
                            inline_size = ib.dataSize as usize;
                        }
                    });
                    if inline_size > 0 {
                        let binding_idx = ds.map_binding(w.dstBinding, 0);
                        let copy_len = inline_size.min(cnt).min(MAX_INLINE_UBO_SLAB_BYTES);
                        if let Some(src) = checked_raw_slice(inline_ptr, copy_len) {
                            ds.write_inline_ubo(binding_idx, w.dstArrayElement as usize, src);
                        }
                    }
                }
                sys::VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR => {
                    let mut as_ptr_arr: *const sys::VkAccelerationStructureKHR = core::ptr::null();
                    let mut as_count: usize = 0;
                    walk_pnext(w.pNext, |node| {
                        if (*node).sType
                            == sys::VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR
                        {
                            let aw = &*(node
                                as *const sys::VkWriteDescriptorSetAccelerationStructureKHR);
                            as_ptr_arr = aw.pAccelerationStructures;
                            as_count = aw.accelerationStructureCount as usize;
                        }
                    });
                    let n = as_count.min(cnt);
                    if let Some(as_slice) = checked_raw_slice(as_ptr_arr, n) {
                        let accel_structs = pools.accel_structs.lock().unpoisoned();
                        let cap = ds.slot_capacity_for_kind(DESC_KIND_BUF);
                        for (d, &raw_as) in as_slice.iter().enumerate() {
                            let (binding_idx, slot_kind) = ds.map_binding_with_kind(
                                w.dstBinding,
                                w.dstArrayElement.saturating_add(d as u32),
                            );
                            if binding_idx >= cap {
                                break;
                            }
                            if raw_as.is_null() {
                                ds.write_buffer(
                                    binding_idx,
                                    DescriptorBufferBinding::default(),
                                    0,
                                    false,
                                );
                            } else {
                                let ash = GenHandle::from_raw_handle(raw_as);
                                if ash.matches_kind(HandleKind::AccelerationStructureKHR) {
                                    if let Some(a) = accel_structs.get(ash.slot(), ash.generation())
                                    {
                                        let (a_ptr, a_size) =
                                            resolve_as_ptr_size_lockfree(pools, a);
                                        ds.write_buffer(
                                            binding_idx,
                                            DescriptorBufferBinding {
                                                ptr: a_ptr,
                                                size: a_size,
                                            },
                                            a_size,
                                            false,
                                        );
                                    } else {
                                        ds.write_buffer(
                                            binding_idx,
                                            DescriptorBufferBinding::default(),
                                            0,
                                            false,
                                        );
                                    }
                                } else {
                                    ds.write_buffer(
                                        binding_idx,
                                        DescriptorBufferBinding::default(),
                                        0,
                                        false,
                                    );
                                }
                            }
                            ds.clear_planes_run(binding_idx, 1, slot_kind & !DESC_KIND_BUF);
                        }
                    }
                }
                _ => {}
            }
            drop(ds);
            ds_slot.bump_version();
        }

        #[inline]
        fn apply_desc_copy(
            src_ref: &DescriptorSetState,
            dst: &mut DescriptorSetState,
            c: &sys::VkCopyDescriptorSet,
        ) {
            #[inline]
            fn declared_inline(ds: &DescriptorSetState, slot: usize) -> bool {
                slot < MAX_BINDINGS_PER_SET && (ds.inline_declared_mask & (1u16 << slot)) != 0
            }
            let fast_linear = src_ref.ext.is_none()
                && dst.ext.is_none()
                && src_ref.ext_bindings.is_none()
                && dst.ext_bindings.is_none()
                && src_ref.sparse_count == 0
                && dst.sparse_count == 0
                && src_ref.inline_mask == 0
                && dst.inline_mask == 0
                && src_ref.inline_declared_mask == 0
                && dst.inline_declared_mask == 0
                && !src_ref.has_mutable_bindings
                && !dst.has_mutable_bindings;
            if fast_linear {
                let s_base = (c.srcBinding as usize).saturating_add(c.srcArrayElement as usize);
                let d_base = (c.dstBinding as usize).saturating_add(c.dstArrayElement as usize);
                let n = (c.descriptorCount as usize)
                    .min(MAX_BINDINGS_PER_SET.saturating_sub(s_base))
                    .min(MAX_BINDINGS_PER_SET.saturating_sub(d_base));
                for d in 0..n {
                    dst.copy_slot_from_kind(d_base + d, src_ref, s_base + d, DESC_KIND_ALL);
                }
                return;
            }
            let (s0, s0_kind) = src_ref.map_binding_with_kind(c.srcBinding, 0);
            let (d0, d0_kind) = dst.map_binding_with_kind(c.dstBinding, 0);
            let s_inline = (s0_kind & DESC_KIND_INLINE) != 0 || declared_inline(src_ref, s0);
            let d_inline = (d0_kind & DESC_KIND_INLINE) != 0 || declared_inline(dst, d0);
            if s_inline || d_inline {
                // Inline uniform block contents are owned bytes, not a raw buffer pointer.
                if !(s_inline && d_inline) {
                    return;
                }
                let s_bit = 1u16 << s0;
                let d_bit = 1u16 << d0;
                if (src_ref.inline_mask & s_bit) == 0 || (dst.inline_mask & d_bit) == 0 {
                    return;
                }
                let d_base = dst.inline_offsets[d0] as usize;
                let d_sz = dst.inline_sizes[d0] as usize;
                let d_off = c.dstArrayElement as usize;
                if d_off >= d_sz || d_base.saturating_add(d_sz) > MAX_INLINE_UBO_SLAB_BYTES {
                    return;
                }
                let s_base = src_ref.inline_offsets[s0] as usize;
                let s_off = c.srcArrayElement as usize;
                let s_sz = src_ref.inline_sizes[s0] as usize;
                if s_off >= s_sz || s_base.saturating_add(s_sz) > MAX_INLINE_UBO_SLAB_BYTES {
                    return;
                }
                let copy_len = (c.descriptorCount as usize)
                    .min(d_sz - d_off)
                    .min(s_sz - s_off);
                if copy_len == 0 {
                    return;
                }
                if let Some(ref src_slab) = src_ref.inline_ubo {
                    let start = s_base + s_off;
                    dst.write_inline_ubo(d0, d_off, &src_slab[start..start + copy_len]);
                } else {
                    let zeros = [0u8; MAX_INLINE_UBO_SLAB_BYTES];
                    dst.write_inline_ubo(d0, d_off, &zeros[..copy_len]);
                }
                return;
            }
            for d in 0..c.descriptorCount as usize {
                let (s_idx, s_kind) = src_ref.map_binding_with_kind(
                    c.srcBinding,
                    c.srcArrayElement.saturating_add(d as u32),
                );
                let (d_idx, d_kind) = dst.map_binding_with_kind(
                    c.dstBinding,
                    c.dstArrayElement.saturating_add(d as u32),
                );
                let eff_kind = (s_kind & d_kind) & DESC_KIND_ALL;
                if eff_kind == 0 {
                    if s_kind == 0 || d_kind == 0 {
                        break;
                    }
                    continue;
                }
                let src_cap = src_ref.slot_capacity_for_kind(eff_kind);
                let dst_cap = dst.slot_capacity_for_kind(eff_kind);
                if s_idx >= src_cap || d_idx >= dst_cap {
                    break;
                }
                if (s_kind & DESC_KIND_INLINE) != 0
                    || (d_kind & DESC_KIND_INLINE) != 0
                    || ((eff_kind & DESC_KIND_BUF) != 0
                        && (declared_inline(src_ref, s_idx) || declared_inline(dst, d_idx)))
                {
                    continue;
                }
                dst.copy_slot_from_kind(d_idx, src_ref, s_idx, eff_kind);
                let stale_kind = (d_kind & DESC_KIND_ALL) & !eff_kind;
                if stale_kind != 0 {
                    dst.clear_planes_run(d_idx, 1, stale_kind);
                }
            }
        }

        for c in copies {
            let src_h = GenHandle::from_raw_handle(c.srcSet);
            let dst_h = GenHandle::from_raw_handle(c.dstSet);
            if !src_h.matches_kind(HandleKind::DescriptorSet)
                || !dst_h.matches_kind(HandleKind::DescriptorSet)
            {
                continue;
            }
            if src_h.slot() != dst_h.slot() {
                if let (Some(src_slot), Some(dst_slot)) = (
                    pools
                        .desc_sets
                        .get_ref_lockfree(src_h.slot(), src_h.generation()),
                    pools
                        .desc_sets
                        .get_ref_lockfree(dst_h.slot(), dst_h.generation()),
                ) {
                    // Deterministic slot-index lock order prevents AB-BA deadlocks.
                    if src_h.slot() < dst_h.slot() {
                        let src_ref = src_slot.inner.read().unpoisoned();
                        let mut dst_mut = dst_slot.inner.write().unpoisoned();
                        apply_desc_copy(&src_ref, &mut dst_mut, c);
                    } else {
                        let mut dst_mut = dst_slot.inner.write().unpoisoned();
                        let src_ref = src_slot.inner.read().unpoisoned();
                        apply_desc_copy(&src_ref, &mut dst_mut, c);
                    }
                    dst_slot.bump_version();
                }
            } else if let Some(dst_slot) = pools
                .desc_sets
                .get_ref_lockfree(dst_h.slot(), dst_h.generation())
            {
                // Self-copy without cloning the entire set (avoids 180+ MB CoW clones on
                // bindless sets when copying a handful of slots within the same set).
                let mut dst_mut = dst_slot.inner.write().unpoisoned();
                let (d0, d0_kind) = dst_mut.map_binding_with_kind(c.dstBinding, 0);
                let (s0, s0_kind) = dst_mut.map_binding_with_kind(c.srcBinding, 0);
                let dst_is_inline = (d0_kind & DESC_KIND_INLINE) != 0
                    || (d0 < MAX_BINDINGS_PER_SET
                        && (dst_mut.inline_declared_mask & (1u16 << d0)) != 0);
                let src_is_inline = (s0_kind & DESC_KIND_INLINE) != 0
                    || (s0 < MAX_BINDINGS_PER_SET
                        && (dst_mut.inline_declared_mask & (1u16 << s0)) != 0);
                if dst_is_inline || src_is_inline {
                    if dst_is_inline
                        && src_is_inline
                        && (dst_mut.inline_mask & (1u16 << d0)) != 0
                        && (dst_mut.inline_mask & (1u16 << s0)) != 0
                    {
                        dst_mut.copy_inline_ubo_within(
                            s0,
                            c.srcArrayElement as usize,
                            d0,
                            c.dstArrayElement as usize,
                            c.descriptorCount as usize,
                        );
                    }
                } else {
                    let n = (c.descriptorCount as usize).min(MAX_DESC_SET_SLOTS as usize);
                    let mut pairs: Vec<(usize, u8, u8, SlotCopySnapshot)> = Vec::new();
                    if pairs.try_reserve(n.min(4096)).is_ok() {
                        for d in 0..n {
                            let (s_idx, s_kind) = dst_mut.map_binding_with_kind(
                                c.srcBinding,
                                c.srcArrayElement.saturating_add(d as u32),
                            );
                            let (d_idx, d_kind) = dst_mut.map_binding_with_kind(
                                c.dstBinding,
                                c.dstArrayElement.saturating_add(d as u32),
                            );
                            let eff_kind = (s_kind & d_kind) & DESC_KIND_ALL;
                            if eff_kind == 0 {
                                if s_kind == 0 || d_kind == 0 {
                                    break;
                                }
                                continue;
                            }
                            let cap = dst_mut.slot_capacity_for_kind(eff_kind);
                            if s_idx >= cap || d_idx >= cap {
                                break;
                            }
                            if (s_kind & DESC_KIND_INLINE) != 0
                                || (d_kind & DESC_KIND_INLINE) != 0
                                || ((eff_kind & DESC_KIND_BUF) != 0
                                    && ((s_idx < MAX_BINDINGS_PER_SET
                                        && (dst_mut.inline_declared_mask & (1u16 << s_idx)) != 0)
                                        || (d_idx < MAX_BINDINGS_PER_SET
                                            && (dst_mut.inline_declared_mask & (1u16 << d_idx))
                                                != 0)))
                            {
                                continue;
                            }
                            if pairs.try_reserve(1).is_err() {
                                break;
                            }
                            let stale_kind = (d_kind & DESC_KIND_ALL) & !eff_kind;
                            pairs.push((
                                d_idx,
                                eff_kind,
                                stale_kind,
                                dst_mut.read_slot_snapshot_kind(s_idx, eff_kind),
                            ));
                        }
                        for (d_idx, eff_kind, stale_kind, snap) in &pairs {
                            dst_mut.write_slot_snapshot_kind(*d_idx, snap, *eff_kind);
                            if *stale_kind != 0 {
                                dst_mut.clear_planes_run(*d_idx, 1, *stale_kind);
                            }
                        }
                    }
                }
                drop(dst_mut);
                dst_slot.bump_version();
            }
        }
    }

    pub(crate) unsafe fn create_descriptor_update_template(
        device: sys::VkDevice,
        p_create_info: *const sys::VkDescriptorUpdateTemplateCreateInfo,
        _p_allocator: *const sys::VkAllocationCallbacks,
        p_descriptor_update_template: *mut sys::VkDescriptorUpdateTemplate,
    ) -> sys::VkResult {
        if device.is_null() || p_create_info.is_null() || p_descriptor_update_template.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        let ci = &*p_create_info;
        let Some(mut entries_vec) = try_vec_with_capacity(ci.descriptorUpdateEntryCount as usize)
        else {
            return sys::VK_ERROR_OUT_OF_HOST_MEMORY;
        };
        if !ci.pDescriptorUpdateEntries.is_null() {
            for i in 0..ci.descriptorUpdateEntryCount as usize {
                entries_vec.push(*ci.pDescriptorUpdateEntries.add(i));
            }
        }
        let pipeline_layout = GenHandle::from_raw_handle(ci.pipelineLayout);
        let push_dsl = if pipeline_layout.matches_kind(HandleKind::PipelineLayout)
            && (ci.set as usize) < MAX_DESCRIPTOR_SETS
        {
            let pls = dev.pools.pipeline_layouts.lock().unpoisoned();
            pls.get(pipeline_layout.slot(), pipeline_layout.generation())
                .and_then(|pl| pl.set_layouts[ci.set as usize].clone())
        } else {
            None
        };
        let mut guard = dev.pools.desc_update_templates.lock().unpoisoned();
        let Some((slot, gen)) = guard.insert(DescriptorUpdateTemplateState {
            entries: Arc::from(entries_vec),
            template_type: ci.templateType,
            pipeline_bind_point: ci.pipelineBindPoint,
            pipeline_layout,
            set: ci.set,
            push_dsl,
        }) else {
            return sys::VK_ERROR_OUT_OF_HOST_MEMORY;
        };
        *p_descriptor_update_template =
            GenHandle::pack(HandleKind::DescriptorUpdateTemplate, slot, gen).into_raw_handle();
        sys::VK_SUCCESS
    }

    pub(crate) unsafe fn destroy_descriptor_update_template(
        device: sys::VkDevice,
        descriptor_update_template: sys::VkDescriptorUpdateTemplate,
        _p_allocator: *const sys::VkAllocationCallbacks,
    ) {
        if device.is_null() || descriptor_update_template.is_null() {
            return;
        }
        let dev = &*(device as *const VrooomDevice);
        let h = GenHandle::from_raw_handle(descriptor_update_template);
        dev.pools
            .remove_object_name(sys::VK_OBJECT_TYPE_DESCRIPTOR_UPDATE_TEMPLATE, h.0);
        if h.matches_kind(HandleKind::DescriptorUpdateTemplate) {
            #[cfg(feature = "hardened")]
            {
                let detached = dev
                    .pools
                    .desc_update_templates
                    .lock()
                    .unpoisoned()
                    .detach(h.slot(), h.generation());
                if detached {
                    dev.cp_shared.wait_cp_idle();
                    dev.pools.drain_hardened_host_readers();
                    let _removed = dev
                        .pools
                        .desc_update_templates
                        .lock()
                        .unpoisoned()
                        .finish_detached_remove(h.slot());
                }
            }
            #[cfg(not(feature = "hardened"))]
            {
                let _removed = dev
                    .pools
                    .desc_update_templates
                    .lock()
                    .unpoisoned()
                    .remove(h.slot(), h.generation());
            }
        }
    }

    pub(crate) unsafe fn update_descriptor_set_with_template(
        device: sys::VkDevice,
        descriptor_set: sys::VkDescriptorSet,
        descriptor_update_template: sys::VkDescriptorUpdateTemplate,
        p_data: *const c_void,
    ) {
        if device.is_null()
            || descriptor_set.is_null()
            || descriptor_update_template.is_null()
            || p_data.is_null()
        {
            return;
        }
        let dev = &*(device as *const VrooomDevice);
        let pools = &dev.pools;
        #[cfg(feature = "hardened")]
        let _host_slab_guard = pools.hardened_host_read_lock.read().unpoisoned();
        let Some(tpl_h) = typed_handle(
            descriptor_update_template,
            HandleKind::DescriptorUpdateTemplate,
        ) else {
            return;
        };
        let Some(tpl) = pools
            .desc_update_templates
            .get_ref_lockfree(tpl_h.slot(), tpl_h.generation())
        else {
            return;
        };
        let entries = &*tpl.entries;
        if entries.is_empty() {
            return;
        }
        let Some(set_h) = typed_handle(descriptor_set, HandleKind::DescriptorSet) else {
            return;
        };
        let Some(ds_slot) = pools
            .desc_sets
            .get_ref_lockfree(set_h.slot(), set_h.generation())
        else {
            return;
        };
        let mut ds = ds_slot.inner.write().unpoisoned();
        let data_bytes = p_data as *const u8;
        let fast_linear = ds.ext.is_none()
            && ds.ext_bindings.is_none()
            && ds.sparse_count == 0
            && !ds.has_mutable_bindings;
        let buf_cap = ds.slot_capacity_for_kind(DESC_KIND_BUF);
        let img_cap = ds.slot_capacity_for_kind(DESC_KIND_IMG);
        let samp_cap = ds.slot_capacity_for_kind(DESC_KIND_SAMP);
        for entry in entries {
            let base = data_bytes.add(entry.offset);
            let cnt = entry.descriptorCount as usize;
            match entry.descriptorType {
                sys::VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER
                | sys::VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
                | sys::VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC
                | sys::VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC => {
                    if fast_linear {
                        let base_idx = (entry.dstBinding as usize)
                            .saturating_add(entry.dstArrayElement as usize);
                        let end = base_idx.saturating_add(cnt).min(MAX_BINDINGS_PER_SET);
                        for idx in base_idx..end {
                            let d = idx - base_idx;
                            let Some(step) = d.checked_mul(entry.stride) else {
                                break;
                            };
                            let bi = &*(base.add(step) as *const sys::VkDescriptorBufferInfo);
                            let mut wrote = false;
                            if !bi.buffer.is_null() {
                                if let Some(buf_h) = typed_handle(bi.buffer, HandleKind::Buffer) {
                                    if let Some(buf) = pools
                                        .buffers
                                        .get_ref_lockfree(buf_h.slot(), buf_h.generation())
                                    {
                                        if !buf.bound_ptr.is_null() && bi.offset <= buf.bound_size {
                                            let avail = buf.bound_size - bi.offset;
                                            let whole = bi.range == u64::MAX;
                                            let range =
                                                if whole { avail } else { bi.range.min(avail) };
                                            ds.buffers[idx] = DescriptorBufferBinding {
                                                ptr: buf.bound_ptr.add(bi.offset as usize),
                                                size: range,
                                            };
                                            ds.buffer_avail_sizes[idx] = avail;
                                            ds.buffer_whole_size[idx] = whole;
                                            ds.buffers_mask |= 1u16 << idx;
                                            wrote = true;
                                        }
                                    }
                                }
                            }
                            if !wrote {
                                ds.buffers[idx] = DescriptorBufferBinding::default();
                                ds.buffer_avail_sizes[idx] = 0;
                                ds.buffer_whole_size[idx] = false;
                                ds.buffers_mask &= !(1u16 << idx);
                            }
                        }
                    } else {
                        for d in 0..cnt {
                            let (binding_idx, slot_kind) = ds.map_binding_with_kind(
                                entry.dstBinding,
                                entry.dstArrayElement.saturating_add(d as u32),
                            );
                            if binding_idx >= buf_cap {
                                break;
                            }
                            let Some(step) = d.checked_mul(entry.stride) else {
                                break;
                            };
                            let bi = &*(base.add(step) as *const sys::VkDescriptorBufferInfo);
                            let mut wrote = false;
                            if !bi.buffer.is_null() {
                                if let Some(buf_h) = typed_handle(bi.buffer, HandleKind::Buffer) {
                                    if let Some(buf) = pools
                                        .buffers
                                        .get_ref_lockfree(buf_h.slot(), buf_h.generation())
                                    {
                                        if !buf.bound_ptr.is_null() && bi.offset <= buf.bound_size {
                                            let avail = buf.bound_size - bi.offset;
                                            let whole = bi.range == u64::MAX;
                                            let range =
                                                if whole { avail } else { bi.range.min(avail) };
                                            ds.write_buffer(
                                                binding_idx,
                                                DescriptorBufferBinding {
                                                    ptr: buf.bound_ptr.add(bi.offset as usize),
                                                    size: range,
                                                },
                                                avail,
                                                whole,
                                            );
                                            wrote = true;
                                        }
                                    }
                                }
                            }
                            if !wrote {
                                ds.write_buffer(
                                    binding_idx,
                                    DescriptorBufferBinding::default(),
                                    0,
                                    false,
                                );
                            }
                            ds.clear_planes_run(binding_idx, 1, slot_kind & !DESC_KIND_BUF);
                        }
                    }
                }
                sys::VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER
                | sys::VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE
                | sys::VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
                | sys::VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT
                | sys::VK_DESCRIPTOR_TYPE_SAMPLER => {
                    let wants_img = entry.descriptorType != sys::VK_DESCRIPTOR_TYPE_SAMPLER;
                    let wants_samp = entry.descriptorType == sys::VK_DESCRIPTOR_TYPE_SAMPLER
                        || entry.descriptorType == sys::VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
                    if fast_linear {
                        let base_idx = (entry.dstBinding as usize)
                            .saturating_add(entry.dstArrayElement as usize);
                        let end = base_idx.saturating_add(cnt).min(MAX_BINDINGS_PER_SET);
                        for idx in base_idx..end {
                            let d = idx - base_idx;
                            let Some(step) = d.checked_mul(entry.stride) else {
                                break;
                            };
                            let ii = &*(base.add(step) as *const sys::VkDescriptorImageInfo);
                            if wants_img {
                                let mut wrote_img = false;
                                if !ii.imageView.is_null() {
                                    if let Some(vh) =
                                        typed_handle(ii.imageView, HandleKind::ImageView)
                                    {
                                        if let Some(view) = pools
                                            .image_views
                                            .get_ref_lockfree(vh.slot(), vh.generation())
                                        {
                                            if let Some(ref binding) = view.cached_desc_binding {
                                                ds.images[idx] = *binding;
                                                if !binding.ptr.is_null() {
                                                    ds.images_mask |= 1u16 << idx;
                                                } else {
                                                    ds.images_mask &= !(1u16 << idx);
                                                }
                                                wrote_img = true;
                                            } else {
                                                let imgs = pools.images.lock().unpoisoned();
                                                if let Some(img) = imgs
                                                    .get(view.image.slot(), view.image.generation())
                                                {
                                                    let b = img.to_descriptor_binding(view);
                                                    ds.images[idx] = b;
                                                    if !b.ptr.is_null() {
                                                        ds.images_mask |= 1u16 << idx;
                                                    } else {
                                                        ds.images_mask &= !(1u16 << idx);
                                                    }
                                                    wrote_img = true;
                                                }
                                            }
                                        }
                                    }
                                }
                                if !wrote_img {
                                    ds.images[idx] = DescriptorImageBinding::default();
                                    ds.images_mask &= !(1u16 << idx);
                                }
                            }
                            if wants_samp && !ds.has_immutable_sampler[idx] {
                                let mut wrote_samp = false;
                                if !ii.sampler.is_null() {
                                    if let Some(sh) = typed_handle(ii.sampler, HandleKind::Sampler)
                                    {
                                        if let Some(samp) = pools
                                            .samplers
                                            .get_ref_lockfree(sh.slot(), sh.generation())
                                        {
                                            ds.samplers[idx] = samp.0;
                                            ds.samplers_mask |= 1u16 << idx;
                                            wrote_samp = true;
                                        }
                                    }
                                }
                                if !wrote_samp {
                                    ds.samplers[idx] = DescriptorSamplerBinding::default();
                                    ds.samplers_mask &= !(1u16 << idx);
                                }
                            }
                        }
                    } else {
                        let e_cap = if wants_img && wants_samp {
                            img_cap.min(samp_cap)
                        } else if wants_img {
                            img_cap
                        } else {
                            samp_cap
                        };
                        let written_kind = (if wants_img { DESC_KIND_IMG } else { 0 })
                            | (if wants_samp { DESC_KIND_SAMP } else { 0 });
                        for d in 0..cnt {
                            let (binding_idx, slot_kind) = ds.map_binding_with_kind(
                                entry.dstBinding,
                                entry.dstArrayElement.saturating_add(d as u32),
                            );
                            if binding_idx >= e_cap {
                                break;
                            }
                            let Some(step) = d.checked_mul(entry.stride) else {
                                break;
                            };
                            let ii = &*(base.add(step) as *const sys::VkDescriptorImageInfo);
                            if wants_img {
                                let mut wrote_img = false;
                                if !ii.imageView.is_null() {
                                    if let Some(vh) =
                                        typed_handle(ii.imageView, HandleKind::ImageView)
                                    {
                                        if let Some(view) = pools
                                            .image_views
                                            .get_ref_lockfree(vh.slot(), vh.generation())
                                        {
                                            if let Some(ref binding) = view.cached_desc_binding {
                                                ds.write_image_ref(binding_idx, binding);
                                                wrote_img = true;
                                            } else {
                                                let imgs = pools.images.lock().unpoisoned();
                                                if let Some(img) = imgs
                                                    .get(view.image.slot(), view.image.generation())
                                                {
                                                    let b = img.to_descriptor_binding(view);
                                                    ds.write_image_ref(binding_idx, &b);
                                                    wrote_img = true;
                                                }
                                            }
                                        }
                                    }
                                }
                                if !wrote_img {
                                    ds.write_image_ref(
                                        binding_idx,
                                        &DescriptorImageBinding::default(),
                                    );
                                }
                            }
                            if wants_samp {
                                let mut wrote_samp = false;
                                if !ii.sampler.is_null() {
                                    if let Some(sh) = typed_handle(ii.sampler, HandleKind::Sampler)
                                    {
                                        if let Some(samp) = pools
                                            .samplers
                                            .get_ref_lockfree(sh.slot(), sh.generation())
                                        {
                                            ds.write_sampler_ref(binding_idx, &samp.0);
                                            wrote_samp = true;
                                        }
                                    }
                                }
                                if !wrote_samp {
                                    ds.clear_sampler(binding_idx);
                                }
                            }
                            ds.clear_planes_run(binding_idx, 1, slot_kind & !written_kind);
                        }
                    }
                }
                sys::VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER
                | sys::VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER => {
                    for d in 0..cnt {
                        let (binding_idx, slot_kind) = if fast_linear {
                            (
                                (entry.dstBinding as usize)
                                    .saturating_add(entry.dstArrayElement as usize)
                                    .saturating_add(d),
                                DESC_KIND_IMG,
                            )
                        } else {
                            ds.map_binding_with_kind(
                                entry.dstBinding,
                                entry.dstArrayElement.saturating_add(d as u32),
                            )
                        };
                        if binding_idx >= img_cap {
                            break;
                        }
                        let Some(step) = d.checked_mul(entry.stride) else {
                            break;
                        };
                        let bv_raw = *(base.add(step) as *const sys::VkBufferView);
                        let mut wrote_bv = false;
                        if !bv_raw.is_null() {
                            if let Some(bvh) = typed_handle(bv_raw, HandleKind::BufferView) {
                                if let Some(bv) = pools
                                    .buffer_views
                                    .get_ref_lockfree(bvh.slot(), bvh.generation())
                                {
                                    if let Some(ref binding) = bv.cached_desc_binding {
                                        ds.write_image_ref(binding_idx, binding);
                                        wrote_bv = true;
                                    } else if let Some(buf) = pools
                                        .buffers
                                        .get_ref_lockfree(bv.buffer.slot(), bv.buffer.generation())
                                    {
                                        let b = bv.to_descriptor_binding(buf);
                                        ds.write_image_ref(binding_idx, &b);
                                        wrote_bv = true;
                                    }
                                }
                            }
                        }
                        if !wrote_bv {
                            ds.write_image_ref(binding_idx, &DescriptorImageBinding::default());
                        }
                        ds.clear_planes_run(binding_idx, 1, slot_kind & !DESC_KIND_IMG);
                    }
                }
                sys::VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK => {
                    let binding_idx = ds.map_binding(entry.dstBinding, 0);
                    let copy_len = cnt.min(MAX_INLINE_UBO_SLAB_BYTES);
                    if let Some(src) = checked_raw_slice(base, copy_len) {
                        ds.write_inline_ubo(binding_idx, entry.dstArrayElement as usize, src);
                    }
                }
                sys::VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR => {
                    let accel_structs = pools.accel_structs.lock().unpoisoned();
                    for d in 0..cnt {
                        let (binding_idx, slot_kind) = ds.map_binding_with_kind(
                            entry.dstBinding,
                            entry.dstArrayElement.saturating_add(d as u32),
                        );
                        if binding_idx >= buf_cap {
                            break;
                        }
                        let Some(step) = d.checked_mul(entry.stride) else {
                            break;
                        };
                        let raw_as = *(base.add(step) as *const sys::VkAccelerationStructureKHR);
                        if raw_as.is_null() {
                            ds.write_buffer(
                                binding_idx,
                                DescriptorBufferBinding::default(),
                                0,
                                false,
                            );
                        } else if let Some(ash) =
                            typed_handle(raw_as, HandleKind::AccelerationStructureKHR)
                        {
                            if let Some(a) = accel_structs.get(ash.slot(), ash.generation()) {
                                let (a_ptr, a_size) = resolve_as_ptr_size_lockfree(pools, a);
                                ds.write_buffer(
                                    binding_idx,
                                    DescriptorBufferBinding {
                                        ptr: a_ptr,
                                        size: a_size,
                                    },
                                    a_size,
                                    false,
                                );
                            } else {
                                ds.write_buffer(
                                    binding_idx,
                                    DescriptorBufferBinding::default(),
                                    0,
                                    false,
                                );
                            }
                        } else {
                            ds.write_buffer(
                                binding_idx,
                                DescriptorBufferBinding::default(),
                                0,
                                false,
                            );
                        }
                        ds.clear_planes_run(binding_idx, 1, slot_kind & !DESC_KIND_BUF);
                    }
                }
                _ => {}
            }
        }
        drop(ds);
        ds_slot.bump_version();
    }

    // ------------------------------------------------------------------------
    // `VK_EXT_descriptor_buffer` Layout Queries & Pure-POD Descriptor Encoding
    // ------------------------------------------------------------------------

    pub(crate) unsafe fn get_descriptor_set_layout_size_ext(
        device: sys::VkDevice,
        layout: sys::VkDescriptorSetLayout,
        p_layout_size_in_bytes: *mut sys::VkDeviceSize,
    ) {
        if device.is_null() || layout.is_null() || p_layout_size_in_bytes.is_null() {
            return;
        }
        let dev = &*(device as *const VrooomDevice);
        let h = GenHandle::from_raw_handle(layout);
        if !h.matches_kind(HandleKind::DescriptorSetLayout) {
            *p_layout_size_in_bytes = 0;
            return;
        }
        let dsls = dev.pools.desc_set_layouts.lock().unpoisoned();
        *p_layout_size_in_bytes = dsls
            .get(h.slot(), h.generation())
            .map(|dsl| dsl.db_size)
            .unwrap_or(0);
    }

    pub(crate) unsafe fn get_descriptor_set_layout_binding_offset_ext(
        device: sys::VkDevice,
        layout: sys::VkDescriptorSetLayout,
        binding: u32,
        p_offset: *mut sys::VkDeviceSize,
    ) {
        if device.is_null() || layout.is_null() || p_offset.is_null() {
            return;
        }
        let dev = &*(device as *const VrooomDevice);
        let h = GenHandle::from_raw_handle(layout);
        if !h.matches_kind(HandleKind::DescriptorSetLayout) {
            *p_offset = 0;
            return;
        }
        let dsls = dev.pools.desc_set_layouts.lock().unpoisoned();
        *p_offset = dsls
            .get(h.slot(), h.generation())
            .and_then(|dsl| dsl.db_bindings.as_ref())
            .and_then(|bs| {
                bs.binary_search_by_key(&binding, |b| b.vk_binding)
                    .ok()
                    .map(|i| bs[i].byte_offset)
            })
            .unwrap_or(0);
    }

    pub(crate) unsafe fn get_descriptor_ext(
        device: sys::VkDevice,
        p_descriptor_info: *const sys::VkDescriptorGetInfoEXT,
        data_size: usize,
        p_descriptor: *mut c_void,
    ) {
        if device.is_null()
            || p_descriptor_info.is_null()
            || p_descriptor.is_null()
            || data_size == 0
        {
            return;
        }
        let dst = p_descriptor as *mut u8;
        core::ptr::write_bytes(dst, 0, data_size);
        let dev = &*(device as *const VrooomDevice);
        let info = &*p_descriptor_info;

        let resolve_img = |iv_handle: sys::VkImageView| -> Option<DescriptorImageBinding> {
            if iv_handle.is_null() {
                return None;
            }
            #[cfg(feature = "hardened")]
            let _host_r = dev.pools.hardened_host_read_lock.read().unpoisoned();
            let vh = GenHandle::from_raw_handle(iv_handle);
            if !vh.matches_kind(HandleKind::ImageView) {
                return None;
            }
            let view = dev
                .pools
                .image_views
                .get_ref_lockfree(vh.slot(), vh.generation())?;
            let b = if let Some(binding) = view.cached_desc_binding {
                binding
            } else {
                let imgs = dev.pools.images.lock().unpoisoned();
                imgs.get(view.image.slot(), view.image.generation())
                    .map(|img| img.to_descriptor_binding(view))?
            };
            if b.ptr.is_null() {
                None
            } else {
                Some(b)
            }
        };

        let resolve_samp = |s_handle: sys::VkSampler| -> Option<DescriptorSamplerBinding> {
            if s_handle.is_null() {
                return None;
            }
            #[cfg(feature = "hardened")]
            let _host_r = dev.pools.hardened_host_read_lock.read().unpoisoned();
            let sh = GenHandle::from_raw_handle(s_handle);
            if !sh.matches_kind(HandleKind::Sampler) {
                return None;
            }
            dev.pools
                .samplers
                .get_ref_lockfree(sh.slot(), sh.generation())
                .map(|s| s.0)
        };

        let write_pod = |off: usize, bytes: &[u8]| {
            if off < data_size {
                let n = bytes.len().min(data_size - off);
                core::ptr::copy_nonoverlapping(bytes.as_ptr(), dst.add(off), n);
            }
        };

        match info.type_ {
            sys::VK_DESCRIPTOR_TYPE_SAMPLER => {
                if !info.data.pSampler.is_null() {
                    if let Some(sb) = resolve_samp(*info.data.pSampler) {
                        let src = core::slice::from_raw_parts(
                            (&sb as *const DescriptorSamplerBinding) as *const u8,
                            core::mem::size_of::<DescriptorSamplerBinding>(),
                        );
                        write_pod(0, src);
                    }
                }
            }
            sys::VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER => {
                if !info.data.pCombinedImageSampler.is_null() {
                    let ii = &*info.data.pCombinedImageSampler;
                    if let Some(ib) = resolve_img(ii.imageView) {
                        let img_src = core::slice::from_raw_parts(
                            (&ib as *const DescriptorImageBinding) as *const u8,
                            core::mem::size_of::<DescriptorImageBinding>(),
                        );
                        write_pod(0, img_src);
                    }
                    if let Some(sb) = resolve_samp(ii.sampler) {
                        let samp_src = core::slice::from_raw_parts(
                            (&sb as *const DescriptorSamplerBinding) as *const u8,
                            core::mem::size_of::<DescriptorSamplerBinding>(),
                        );
                        write_pod(vrooom_jit::DB_DESC_SIZE_IMAGE as usize, samp_src);
                    }
                }
            }
            sys::VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE => {
                if !info.data.pSampledImage.is_null() {
                    let ii = &*info.data.pSampledImage;
                    if let Some(ib) = resolve_img(ii.imageView) {
                        let src = core::slice::from_raw_parts(
                            (&ib as *const DescriptorImageBinding) as *const u8,
                            core::mem::size_of::<DescriptorImageBinding>(),
                        );
                        write_pod(0, src);
                    }
                }
            }
            sys::VK_DESCRIPTOR_TYPE_STORAGE_IMAGE => {
                if !info.data.pStorageImage.is_null() {
                    let ii = &*info.data.pStorageImage;
                    if let Some(ib) = resolve_img(ii.imageView) {
                        let src = core::slice::from_raw_parts(
                            (&ib as *const DescriptorImageBinding) as *const u8,
                            core::mem::size_of::<DescriptorImageBinding>(),
                        );
                        write_pod(0, src);
                    }
                }
            }
            sys::VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT => {
                if !info.data.pInputAttachmentImage.is_null() {
                    let ii = &*info.data.pInputAttachmentImage;
                    if let Some(ib) = resolve_img(ii.imageView) {
                        let src = core::slice::from_raw_parts(
                            (&ib as *const DescriptorImageBinding) as *const u8,
                            core::mem::size_of::<DescriptorImageBinding>(),
                        );
                        write_pod(0, src);
                    }
                }
            }
            sys::VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER => {
                if !info.data.pUniformTexelBuffer.is_null() {
                    let ai = &*info.data.pUniformTexelBuffer;
                    if ai.address != 0 && ai.range != 0 && ai.range != u64::MAX {
                        let ib = BufferViewState::descriptor_from_address(
                            ai.address, ai.range, ai.format,
                        );
                        if !ib.ptr.is_null() {
                            let src = core::slice::from_raw_parts(
                                (&ib as *const DescriptorImageBinding) as *const u8,
                                core::mem::size_of::<DescriptorImageBinding>(),
                            );
                            write_pod(0, src);
                        }
                    }
                }
            }
            sys::VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER => {
                if !info.data.pStorageTexelBuffer.is_null() {
                    let ai = &*info.data.pStorageTexelBuffer;
                    if ai.address != 0 && ai.range != 0 && ai.range != u64::MAX {
                        let ib = BufferViewState::descriptor_from_address(
                            ai.address, ai.range, ai.format,
                        );
                        if !ib.ptr.is_null() {
                            let src = core::slice::from_raw_parts(
                                (&ib as *const DescriptorImageBinding) as *const u8,
                                core::mem::size_of::<DescriptorImageBinding>(),
                            );
                            write_pod(0, src);
                        }
                    }
                }
            }
            sys::VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER => {
                if !info.data.pUniformBuffer.is_null() {
                    let ai = &*info.data.pUniformBuffer;
                    if ai.address != 0 && ai.range != 0 && ai.range != u64::MAX {
                        let bb = DescriptorBufferBinding {
                            ptr: ai.address as *mut u8,
                            size: ai.range,
                        };
                        let src = core::slice::from_raw_parts(
                            (&bb as *const DescriptorBufferBinding) as *const u8,
                            core::mem::size_of::<DescriptorBufferBinding>(),
                        );
                        write_pod(0, src);
                    }
                }
            }
            sys::VK_DESCRIPTOR_TYPE_STORAGE_BUFFER => {
                if !info.data.pStorageBuffer.is_null() {
                    let ai = &*info.data.pStorageBuffer;
                    if ai.address != 0 && ai.range != 0 && ai.range != u64::MAX {
                        let bb = DescriptorBufferBinding {
                            ptr: ai.address as *mut u8,
                            size: ai.range,
                        };
                        let src = core::slice::from_raw_parts(
                            (&bb as *const DescriptorBufferBinding) as *const u8,
                            core::mem::size_of::<DescriptorBufferBinding>(),
                        );
                        write_pod(0, src);
                    }
                }
            }
            sys::VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR => {
                let addr = info.data.accelerationStructure;
                write_pod(0, &addr.to_ne_bytes());
            }
            _ => {}
        }
    }

    pub(crate) unsafe fn get_buffer_opaque_capture_descriptor_data_ext(
        _device: sys::VkDevice,
        _p_info: *const sys::VkBufferCaptureDescriptorDataInfoEXT,
        _p_data: *mut c_void,
    ) -> sys::VkResult {
        sys::VK_ERROR_FEATURE_NOT_PRESENT
    }

    pub(crate) unsafe fn get_image_opaque_capture_descriptor_data_ext(
        _device: sys::VkDevice,
        _p_info: *const sys::VkImageCaptureDescriptorDataInfoEXT,
        _p_data: *mut c_void,
    ) -> sys::VkResult {
        sys::VK_ERROR_FEATURE_NOT_PRESENT
    }

    pub(crate) unsafe fn get_image_view_opaque_capture_descriptor_data_ext(
        _device: sys::VkDevice,
        _p_info: *const sys::VkImageViewCaptureDescriptorDataInfoEXT,
        _p_data: *mut c_void,
    ) -> sys::VkResult {
        sys::VK_ERROR_FEATURE_NOT_PRESENT
    }

    pub(crate) unsafe fn get_sampler_opaque_capture_descriptor_data_ext(
        _device: sys::VkDevice,
        _p_info: *const sys::VkSamplerCaptureDescriptorDataInfoEXT,
        _p_data: *mut c_void,
    ) -> sys::VkResult {
        sys::VK_ERROR_FEATURE_NOT_PRESENT
    }

    pub(crate) unsafe fn get_acceleration_structure_opaque_capture_descriptor_data_ext(
        _device: sys::VkDevice,
        _p_info: *const sys::VkAccelerationStructureCaptureDescriptorDataInfoEXT,
        _p_data: *mut c_void,
    ) -> sys::VkResult {
        sys::VK_ERROR_FEATURE_NOT_PRESENT
    }
}

#[cfg(test)]
mod descriptor_layout_support_tests {
    use super::*;

    type Bindings<'a> = &'a [(sys::VkDescriptorType, u32)];

    const SAMPLER: sys::VkDescriptorType = sys::VK_DESCRIPTOR_TYPE_SAMPLER;
    const COMBINED: sys::VkDescriptorType = sys::VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    const SAMPLED: sys::VkDescriptorType = sys::VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    const STORAGE_IMG: sys::VkDescriptorType = sys::VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    const UNIFORM_TEXEL: sys::VkDescriptorType = sys::VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER;
    const STORAGE_TEXEL: sys::VkDescriptorType = sys::VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER;
    const UNIFORM: sys::VkDescriptorType = sys::VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    const STORAGE: sys::VkDescriptorType = sys::VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    const UNIFORM_DYN: sys::VkDescriptorType = sys::VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
    const STORAGE_DYN: sys::VkDescriptorType = sys::VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC;
    const INPUT: sys::VkDescriptorType = sys::VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT;
    const INLINE: sys::VkDescriptorType = sys::VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK;

    /// Advertised `maxPerSetDescriptors`.
    const GUARANTEED: u32 = 1024;

    /// Slot-table cap in layout creation and set allocation. Spelled out here
    /// so the tests also run against the unmodified entry point.
    const SLOT_CAP: u32 = 1_048_576;

    fn dynamic_slots() -> u32 {
        DescriptorSetLayoutState::default().dynamic_bindings.len() as u32
    }

    /// Calls `f` with a create info for `list`; `variable` makes the last binding variable-sized.
    fn with_create_info<R>(
        list: Bindings,
        variable: bool,
        f: impl FnOnce(&sys::VkDescriptorSetLayoutCreateInfo) -> R,
    ) -> R {
        let bindings: Vec<sys::VkDescriptorSetLayoutBinding> = list
            .iter()
            .enumerate()
            .map(|(i, &(ty, count))| {
                let mut b: sys::VkDescriptorSetLayoutBinding = unsafe { core::mem::zeroed() };
                b.binding = i as u32;
                b.descriptorType = ty;
                b.descriptorCount = count;
                b
            })
            .collect();
        let mut flags: Vec<sys::VkDescriptorBindingFlags> = vec![0; bindings.len()];
        if variable {
            *flags.last_mut().unwrap() = sys::VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT;
        }
        let mut bf: sys::VkDescriptorSetLayoutBindingFlagsCreateInfo =
            unsafe { core::mem::zeroed() };
        bf.sType = sys::VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO;
        bf.bindingCount = flags.len() as u32;
        bf.pBindingFlags = flags.as_ptr();
        let mut ci: sys::VkDescriptorSetLayoutCreateInfo = unsafe { core::mem::zeroed() };
        ci.sType = sys::VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        ci.pNext = core::ptr::from_ref(&bf).cast();
        ci.bindingCount = bindings.len() as u32;
        ci.pBindings = bindings.as_ptr();
        f(&ci)
    }

    /// `(supported, maxVariableDescriptorCount)` from the real entry point.
    fn query(list: Bindings, variable: bool) -> (bool, u32) {
        with_create_info(list, variable, |ci| {
            let mut var: sys::VkDescriptorSetVariableDescriptorCountLayoutSupport =
                unsafe { core::mem::zeroed() };
            var.sType =
                sys::VK_STRUCTURE_TYPE_DESCRIPTOR_SET_VARIABLE_DESCRIPTOR_COUNT_LAYOUT_SUPPORT;
            var.maxVariableDescriptorCount = 0xDEAD_BEEF;
            let mut support: sys::VkDescriptorSetLayoutSupport = unsafe { core::mem::zeroed() };
            support.sType = sys::VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_SUPPORT;
            support.pNext = core::ptr::from_mut(&mut var).cast();
            unsafe {
                VrooomDriver::get_descriptor_set_layout_support(
                    core::ptr::null_mut(),
                    ci,
                    &mut support,
                );
            }
            (
                support.supported == sys::VK_TRUE,
                var.maxVariableDescriptorCount,
            )
        })
    }

    fn supported(list: Bindings) -> bool {
        query(list, false).0
    }

    #[test]
    fn within_guarantee_is_always_supported() {
        assert!(supported(&[(SAMPLER, 513)]));
        assert!(supported(&[(UNIFORM_DYN, 17)]));
        assert!(supported(&[
            (SAMPLER, 100),
            (SAMPLED, 200),
            (STORAGE, 200),
            (UNIFORM, 200),
            (STORAGE_IMG, 200),
            (INPUT, 100),
            (UNIFORM_DYN, 24),
        ]));
        // The guarantee holds even where create cannot record every descriptor.
        assert!(supported(&[(STORAGE_DYN, dynamic_slots() + 1)]));
        // Inline storage is bounded by the inline slab/mask, not maxPerSetDescriptors.
        assert!(!supported(&[(INLINE, 4); 17]));
        assert!(!supported(&[(INLINE, 256); 5]));
    }

    #[test]
    fn per_stage_and_per_set_type_limits_do_not_gate_support() {
        assert!(supported(&[(SAMPLED, 1025)]));
        assert!(supported(&[(SAMPLER, 600), (SAMPLED, 600)]));
        assert!(supported(&[(STORAGE_IMG, 100_000)]));
        assert!(supported(&[(INPUT, 2000)]));
    }

    #[test]
    fn guarantee_ends_at_advertised_max_per_set_descriptors() {
        let mut pd = VrooomPhysicalDevice {
            header: DispatchableHeader::new(),
            instance: core::ptr::null_mut(),
            wave_width: WaveWidth::from_env(),
            device_type: sys::VK_PHYSICAL_DEVICE_TYPE_CPU,
        };
        let mut props: sys::VkPhysicalDeviceProperties2 = unsafe { core::mem::zeroed() };
        let mut mp: sys::VkPhysicalDeviceMaintenance3Properties = unsafe { core::mem::zeroed() };
        props.sType = sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        mp.sType = sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES;
        props.pNext = core::ptr::from_mut(&mut mp).cast();
        unsafe {
            VrooomDriver::get_physical_device_properties2(
                core::ptr::from_mut(&mut pd).cast(),
                &mut props,
            );
        }
        let n = mp.maxPerSetDescriptors;
        let dynamic = dynamic_slots() + 1;
        assert!(supported(&[(SAMPLED, n - dynamic), (UNIFORM_DYN, dynamic)]));
        assert!(!supported(&[
            (SAMPLED, n - dynamic + 1),
            (UNIFORM_DYN, dynamic)
        ]));
    }

    #[test]
    fn dense_total_is_bounded_by_the_slot_table() {
        let cap = SLOT_CAP;
        assert!(supported(&[(STORAGE, cap)]));
        assert!(supported(&[(STORAGE, cap - 1), (SAMPLED, 1)]));
        assert!(!supported(&[(STORAGE, cap + 1)]));
        assert!(!supported(&[(STORAGE, u32::MAX)]));
        assert!(!supported(&[(STORAGE, u32::MAX), (SAMPLED, 1)]));
        assert!(!supported(&[
            (STORAGE, u32::MAX),
            (SAMPLED, u32::MAX),
            (UNIFORM, u32::MAX)
        ]));
    }

    #[test]
    fn dynamic_descriptors_are_bounded_by_the_slot_table_beyond_the_guarantee() {
        let cap = dynamic_slots();
        assert!(supported(&[(SAMPLED, GUARANTEED), (UNIFORM_DYN, cap)]));
        assert!(!supported(&[(SAMPLED, GUARANTEED), (UNIFORM_DYN, cap + 1)]));
        assert!(!supported(&[(SAMPLED, GUARANTEED), (STORAGE_DYN, cap + 1)]));
        // Both dynamic types share the table.
        assert!(!supported(&[
            (SAMPLED, GUARANTEED),
            (UNIFORM_DYN, cap / 2 + 1),
            (STORAGE_DYN, cap / 2),
        ]));
    }

    fn behind_filler(blocks: &[u32]) -> bool {
        let mut list = vec![(SAMPLED, GUARANTEED)];
        list.extend(blocks.iter().map(|&bytes| (INLINE, bytes)));
        supported(&list)
    }

    #[test]
    fn inline_blocks_are_bounded_by_the_mask_beyond_the_guarantee() {
        assert!(behind_filler(&[4; 16]));
        assert!(!behind_filler(&[4; 17]));
    }

    #[test]
    fn inline_bytes_are_bounded_by_the_slab_beyond_the_guarantee() {
        assert!(behind_filler(&[256; 4]));
        assert!(!behind_filler(&[256; 5]));
        // 1016 bytes of data, but blocks start on 16-byte boundaries.
        assert!(!behind_filler(&[256, 256, 256, 244, 4]));
        assert!(behind_filler(&[256, 256, 256, 240, 4]));
    }

    #[test]
    fn variable_max_covers_every_request_within_the_guarantee() {
        for (ty, n) in [
            (SAMPLER, 600),
            (COMBINED, 600),
            (SAMPLED, 600),
            (UNIFORM_TEXEL, 600),
            (STORAGE_IMG, 300),
            (STORAGE_TEXEL, 300),
            (UNIFORM, 300),
            (STORAGE, 300),
            (INPUT, 9),
        ] {
            let (ok, max) = query(&[(ty, n)], true);
            assert!(ok);
            assert!(max >= n, "type {ty}: max {max} below requested {n}");
        }
    }

    #[test]
    fn variable_max_is_the_dense_slot_capacity() {
        // Same-plane bindings share the 1M-slot per-type cap.
        let others = [(SAMPLED, 1); 3];
        let with = |n| [others[0], others[1], others[2], (SAMPLED, n)];
        let max = SLOT_CAP - 3;
        assert_eq!(query(&with(1), true), (true, max));
        assert_eq!(query(&with(max), true), (true, max));
        assert!(!query(&with(max + 1), true).0);

        // Cross-plane bindings have independent 1M-slot spaces (buffers vs images vs samplers).
        let cross = |n| [(UNIFORM, 1), (UNIFORM, 1), (UNIFORM, 1), (SAMPLED, n)];
        assert_eq!(query(&cross(1), true), (true, SLOT_CAP));
        assert_eq!(query(&cross(SLOT_CAP), true), (true, SLOT_CAP));
        assert!(!query(&cross(SLOT_CAP + 1), true).0);
        assert!(supported(&[
            (STORAGE, 500_000),
            (SAMPLED, 500_000),
            (SAMPLER, 500_000),
        ]));
    }

    #[test]
    fn variable_max_stays_in_the_guaranteed_room_when_others_overflow() {
        let dynamic = dynamic_slots() + 1;
        let with = |n| [(UNIFORM_DYN, dynamic), (SAMPLER, n)];
        let room = GUARANTEED - dynamic;
        assert_eq!(query(&with(100), true), (true, room));
        assert_eq!(query(&with(room), true), (true, room));
        assert!(!query(&with(room + 1), true).0);
    }

    fn variable_image_after_inline_blocks(blocks: usize, bytes: u32) -> (bool, u32) {
        let mut list = vec![(INLINE, bytes); blocks];
        list.push((SAMPLED, 1));
        query(&list, true)
    }

    #[test]
    fn variable_image_max_respects_fixed_inline_slab_limit() {
        // Inline blocks live in buffer slot space, so image variable capacity stays SLOT_CAP
        // while inline slab overflow still rejects the layout.
        assert_eq!(variable_image_after_inline_blocks(4, 256), (true, SLOT_CAP));
        assert_eq!(variable_image_after_inline_blocks(5, 256), (false, 0));
    }

    #[test]
    fn variable_image_max_respects_fixed_inline_block_size() {
        assert_eq!(variable_image_after_inline_blocks(1, 256), (true, SLOT_CAP));
        assert_eq!(variable_image_after_inline_blocks(1, 512), (false, 0));
    }

    #[test]
    fn variable_image_max_respects_fixed_inline_mask_limit() {
        assert_eq!(variable_image_after_inline_blocks(16, 4), (true, SLOT_CAP));
        assert_eq!(variable_image_after_inline_blocks(17, 4), (false, 0));
    }

    #[test]
    fn zero_sized_variable_binding_counts_as_one_descriptor_or_four_bytes() {
        assert!(supported(&[(STORAGE, SLOT_CAP - 1), (STORAGE, 0)]));
        // The zero counts as one, so a full same-plane slot table plus a zero-sized
        // variable binding is past the cap.
        assert_eq!(
            query(&[(STORAGE, SLOT_CAP), (STORAGE, 0)], true),
            (false, 0)
        );
        assert_eq!(
            query(&[(STORAGE, u32::MAX), (SAMPLED, 0)], true),
            (false, 0)
        );
        let full = [
            (SAMPLED, GUARANTEED),
            (INLINE, 256),
            (INLINE, 256),
            (INLINE, 256),
            (INLINE, 256),
            (INLINE, 0),
        ];
        assert!(supported(&full));
        assert_eq!(query(&full, true), (false, 0));
    }

    #[test]
    fn inline_variable_max_is_the_remaining_slab() {
        assert_eq!(query(&[(INLINE, 4)], true), (true, 256));
        // Past the guarantee, the maximum is the slab left by the other blocks.
        let past_guarantee = [
            (SAMPLED, GUARANTEED),
            (INLINE, 256),
            (INLINE, 256),
            (INLINE, 256),
            (INLINE, 128),
            (INLINE, 4),
        ];
        assert_eq!(query(&past_guarantee, true), (true, 128));
        let mut requested_max = past_guarantee;
        requested_max[5].1 = 128;
        assert_eq!(query(&requested_max, true), (true, 128));
        let mut requested_over = past_guarantee;
        requested_over[5].1 = 132;
        assert_eq!(query(&requested_over, true), (false, 128));
    }

    #[test]
    fn inline_variable_max_respects_slab_even_within_descriptor_guarantee() {
        assert_eq!(
            query(
                &[
                    (INLINE, 256),
                    (INLINE, 256),
                    (INLINE, 256),
                    (INLINE, 256),
                    (INLINE, 4)
                ],
                true
            ),
            (false, 0)
        );
        assert_eq!(
            query(
                &[
                    (INLINE, 256),
                    (INLINE, 256),
                    (INLINE, 256),
                    (INLINE, 128),
                    (INLINE, 256)
                ],
                true
            ),
            (false, 128)
        );
        assert_eq!(
            query(
                &[
                    (INLINE, 256),
                    (INLINE, 256),
                    (INLINE, 256),
                    (INLINE, 256),
                    (INLINE, 0)
                ],
                true
            ),
            (false, 0)
        );
        // Boundary: four fixed blocks already occupy the whole slab.
        let mut list = vec![(SAMPLED, GUARANTEED - 5)];
        list.extend([(INLINE, 256); 4]);
        list.push((INLINE, 4));
        assert_eq!(query(&list, true), (false, 0));
        list[0].1 += 1;
        assert_eq!(query(&list, true), (false, 0));
    }

    #[test]
    fn inline_variable_max_is_zero_past_the_guarantee_when_others_overflow() {
        // Slab room alone does not make the variable block supportable when
        // another bound is already full past the guarantee.
        assert_eq!(query(&[(STORAGE, SLOT_CAP), (INLINE, 4)], true), (false, 0));
        assert_eq!(
            query(&[(STORAGE, SLOT_CAP - 1), (INLINE, 256)], true),
            (true, 256)
        );
        let mut blocks = vec![(SAMPLED, GUARANTEED)];
        blocks.extend([(INLINE, 4); 16]);
        blocks.push((INLINE, 4));
        assert_eq!(query(&blocks, true), (false, 0));
        let mut blocks = vec![(SAMPLED, GUARANTEED)];
        blocks.extend([(INLINE, 4); 15]);
        blocks.push((INLINE, 4));
        assert_eq!(query(&blocks, true), (true, 256));
        assert_eq!(
            query(
                &[
                    (SAMPLED, GUARANTEED),
                    (UNIFORM_DYN, dynamic_slots() + 1),
                    (INLINE, 4)
                ],
                true
            ),
            (false, 0)
        );
        assert_eq!(
            query(
                &[
                    (SAMPLED, GUARANTEED),
                    (UNIFORM_DYN, dynamic_slots()),
                    (INLINE, 4)
                ],
                true
            ),
            (true, 256)
        );
        assert_eq!(
            query(
                &[
                    (SAMPLED, GUARANTEED),
                    (INLINE, 256),
                    (INLINE, 256),
                    (INLINE, 256),
                    (INLINE, 256),
                    (INLINE, 4)
                ],
                true
            ),
            (false, 0)
        );
    }

    #[test]
    fn variable_answer_is_stable_across_requested_counts() {
        for ty in [
            SAMPLER,
            COMBINED,
            SAMPLED,
            STORAGE_IMG,
            UNIFORM_TEXEL,
            STORAGE_TEXEL,
            UNIFORM,
            STORAGE,
            INPUT,
            INLINE,
        ] {
            for extra in [0, 3] {
                let with = |n| {
                    let mut list = vec![(UNIFORM, 1); extra];
                    list.push((ty, n));
                    query(&list, true)
                };
                let one = if ty == INLINE { 4 } else { 1 };
                let (ok, max) = with(one);
                assert!(ok);
                assert_eq!(with(0), (true, max), "type {ty}");
                assert_eq!(with(max), (true, max), "type {ty}");
                if ty == INLINE {
                    assert!(max <= 256 && max % 4 == 0);
                }
            }
        }
    }

    #[test]
    fn no_variable_binding_reports_zero() {
        assert_eq!(query(&[(SAMPLED, 8)], false), (true, 0));
        assert_eq!(query(&[], false), (true, 0));
    }

    #[test]
    fn invalid_binding_arrays_are_unsupported() {
        // Null or misaligned binding/flag arrays are answered VK_FALSE
        // with a zero maximum instead of being dereferenced.
        fn query_raw(ci: &sys::VkDescriptorSetLayoutCreateInfo) -> (bool, u32) {
            let mut var: sys::VkDescriptorSetVariableDescriptorCountLayoutSupport =
                unsafe { core::mem::zeroed() };
            var.sType =
                sys::VK_STRUCTURE_TYPE_DESCRIPTOR_SET_VARIABLE_DESCRIPTOR_COUNT_LAYOUT_SUPPORT;
            var.maxVariableDescriptorCount = 0xDEAD_BEEF;
            let mut support: sys::VkDescriptorSetLayoutSupport = unsafe { core::mem::zeroed() };
            support.sType = sys::VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_SUPPORT;
            support.pNext = core::ptr::from_mut(&mut var).cast();
            unsafe {
                VrooomDriver::get_descriptor_set_layout_support(
                    core::ptr::null_mut(),
                    ci,
                    &mut support,
                );
            }
            (
                support.supported == sys::VK_TRUE,
                var.maxVariableDescriptorCount,
            )
        }

        let mut ci: sys::VkDescriptorSetLayoutCreateInfo = unsafe { core::mem::zeroed() };
        ci.sType = sys::VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        ci.bindingCount = 1;
        assert_eq!(query_raw(&ci), (false, 0));

        let backing = vec![0u8; core::mem::size_of::<sys::VkDescriptorSetLayoutBinding>() + 1];
        ci.pBindings = unsafe { backing.as_ptr().add(1) }.cast();
        assert_eq!(query_raw(&ci), (false, 0));

        with_create_info(&[(INLINE, 4)], true, |ci| {
            let mut ci = *ci;
            let flag_backing = vec![0u8; core::mem::size_of::<sys::VkDescriptorBindingFlags>() + 1];
            let mut bf: sys::VkDescriptorSetLayoutBindingFlagsCreateInfo =
                unsafe { core::mem::zeroed() };
            bf.sType = sys::VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO;
            bf.bindingCount = 1;
            bf.pBindingFlags = unsafe { flag_backing.as_ptr().add(1) }.cast();
            ci.pNext = core::ptr::from_ref(&bf).cast();
            assert_eq!(query_raw(&ci), (false, 0));
        });
    }

    struct Device {
        instance: sys::VkInstance,
        device: sys::VkDevice,
    }

    impl Device {
        fn new() -> Self {
            let mut instance: sys::VkInstance = core::ptr::null_mut();
            let mut ici: sys::VkInstanceCreateInfo = unsafe { core::mem::zeroed() };
            ici.sType = sys::VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
            assert_eq!(
                unsafe { VrooomDriver::create_instance(&ici, core::ptr::null(), &mut instance) },
                sys::VK_SUCCESS
            );
            let mut count = 1u32;
            let mut pdev: sys::VkPhysicalDevice = core::ptr::null_mut();
            assert_eq!(
                unsafe {
                    VrooomDriver::enumerate_physical_devices(instance, &mut count, &mut pdev)
                },
                sys::VK_SUCCESS
            );
            let priority = 1.0f32;
            let mut qci: sys::VkDeviceQueueCreateInfo = unsafe { core::mem::zeroed() };
            qci.sType = sys::VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
            qci.queueCount = 1;
            qci.pQueuePriorities = &priority;
            let mut dci: sys::VkDeviceCreateInfo = unsafe { core::mem::zeroed() };
            dci.sType = sys::VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
            dci.queueCreateInfoCount = 1;
            dci.pQueueCreateInfos = &qci;
            let mut device: sys::VkDevice = core::ptr::null_mut();
            assert_eq!(
                unsafe { VrooomDriver::create_device(pdev, &dci, core::ptr::null(), &mut device) },
                sys::VK_SUCCESS
            );
            Self { instance, device }
        }

        /// Calls the real layout creation entry point, returning its result verbatim.
        fn layout_result(
            &self,
            list: Bindings,
            variable: bool,
        ) -> (sys::VkResult, sys::VkDescriptorSetLayout) {
            let mut layout: sys::VkDescriptorSetLayout = core::ptr::null_mut();
            let res = with_create_info(list, variable, |ci| unsafe {
                VrooomDriver::create_descriptor_set_layout(
                    self.device,
                    ci,
                    core::ptr::null(),
                    &mut layout,
                )
            });
            (res, layout)
        }

        /// Creates a layout and returns its handle with a copy of the recorded state.
        fn layout(
            &self,
            list: Bindings,
            variable: bool,
        ) -> (sys::VkDescriptorSetLayout, DescriptorSetLayoutState) {
            let (res, layout) = self.layout_result(list, variable);
            assert_eq!(res, sys::VK_SUCCESS);
            let dev = unsafe { &*(self.device as *const VrooomDevice) };
            let h = GenHandle::from_raw_handle(layout);
            let guard = dev.pools.desc_set_layouts.lock().unpoisoned();
            let state = guard.get(h.slot(), h.generation()).unwrap().clone();
            (layout, state)
        }

        /// Allocates one set and returns a copy of its state.
        fn set(
            &self,
            layout: sys::VkDescriptorSetLayout,
            variable_count: Option<u32>,
        ) -> DescriptorSetState {
            let (_, set) = self.allocate_set(layout, variable_count);
            self.set_state(set)
        }

        fn allocate_set(
            &self,
            layout: sys::VkDescriptorSetLayout,
            variable_count: Option<u32>,
        ) -> (sys::VkDescriptorPool, sys::VkDescriptorSet) {
            let mut pci: sys::VkDescriptorPoolCreateInfo = unsafe { core::mem::zeroed() };
            pci.sType = sys::VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
            pci.maxSets = 1;
            let mut pool: sys::VkDescriptorPool = core::ptr::null_mut();
            assert_eq!(
                unsafe {
                    VrooomDriver::create_descriptor_pool(
                        self.device,
                        &pci,
                        core::ptr::null(),
                        &mut pool,
                    )
                },
                sys::VK_SUCCESS
            );
            let count = variable_count.unwrap_or(0);
            let mut vc: sys::VkDescriptorSetVariableDescriptorCountAllocateInfo =
                unsafe { core::mem::zeroed() };
            vc.sType =
                sys::VK_STRUCTURE_TYPE_DESCRIPTOR_SET_VARIABLE_DESCRIPTOR_COUNT_ALLOCATE_INFO;
            vc.descriptorSetCount = 1;
            vc.pDescriptorCounts = &count;
            let mut ai: sys::VkDescriptorSetAllocateInfo = unsafe { core::mem::zeroed() };
            ai.sType = sys::VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
            if variable_count.is_some() {
                ai.pNext = core::ptr::from_ref(&vc).cast();
            }
            ai.descriptorPool = pool;
            ai.descriptorSetCount = 1;
            ai.pSetLayouts = &layout;
            let mut set: sys::VkDescriptorSet = core::ptr::null_mut();
            assert_eq!(
                unsafe { VrooomDriver::allocate_descriptor_sets(self.device, &ai, &mut set) },
                sys::VK_SUCCESS
            );
            (pool, set)
        }

        fn write_inline(&self, set: sys::VkDescriptorSet, bytes: [u8; 4]) {
            let mut data: sys::VkWriteDescriptorSetInlineUniformBlock =
                unsafe { core::mem::zeroed() };
            data.sType = sys::VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_INLINE_UNIFORM_BLOCK;
            data.dataSize = 4;
            data.pData = bytes.as_ptr().cast();
            let mut write: sys::VkWriteDescriptorSet = unsafe { core::mem::zeroed() };
            write.sType = sys::VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            write.pNext = core::ptr::from_ref(&data).cast();
            write.dstSet = set;
            write.descriptorType = INLINE;
            write.descriptorCount = 4;
            unsafe {
                VrooomDriver::update_descriptor_sets(self.device, 1, &write, 0, core::ptr::null())
            };
        }

        fn copy_four_bytes(&self, src: sys::VkDescriptorSet, dst: sys::VkDescriptorSet) {
            let mut copy: sys::VkCopyDescriptorSet = unsafe { core::mem::zeroed() };
            copy.sType = sys::VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET;
            copy.srcSet = src;
            copy.dstSet = dst;
            copy.descriptorCount = 4;
            unsafe {
                VrooomDriver::update_descriptor_sets(self.device, 0, core::ptr::null(), 1, &copy)
            };
        }

        fn set_state(&self, set: sys::VkDescriptorSet) -> DescriptorSetState {
            let dev = unsafe { &*(self.device as *const VrooomDevice) };
            let h = GenHandle::from_raw_handle(set);
            let guard = dev.pools.desc_sets.lock().unpoisoned();
            let slot = guard.get(h.slot(), h.generation()).unwrap();
            let state = slot.inner.read().unpoisoned().clone();
            state
        }
    }

    impl Drop for Device {
        fn drop(&mut self) {
            unsafe {
                VrooomDriver::destroy_device(self.device, core::ptr::null());
                VrooomDriver::destroy_instance(self.instance, core::ptr::null());
            }
        }
    }

    #[test]
    fn create_records_every_descriptor_of_supported_layouts() {
        let dev = Device::new();

        let list = [(SAMPLED, GUARANTEED + 1)];
        assert!(supported(&list));
        let (layout, state) = dev.layout(&list, false);
        assert_eq!(state.total_img_slots, GUARANTEED + 1);
        let set = dev.set(layout, None);
        assert_eq!(
            set.slot_capacity_for_kind(DESC_KIND_IMG),
            GUARANTEED as usize + 1
        );
        assert_eq!(set.map_binding(0, GUARANTEED), GUARANTEED as usize);

        let cap = dynamic_slots();
        let list = [(SAMPLED, GUARANTEED), (UNIFORM_DYN, cap)];
        assert!(supported(&list));
        let (_, state) = dev.layout(&list, false);
        assert_eq!(state.total_img_slots, GUARANTEED);
        assert_eq!(state.total_buf_slots, cap);
        assert_eq!(state.dynamic_count, cap as usize);
        // Pass 1b places all dynamic buffers on Page 0 (`0..48 < 256`).
        assert_eq!(state.dynamic_bindings[cap as usize - 1], cap - 1);

        let mut list = vec![(SAMPLED, GUARANTEED)];
        list.extend([(INLINE, 256); 4]);
        assert!(supported(&list));
        let (_, state) = dev.layout(&list, false);
        assert_eq!(state.inline_mask.count_ones(), 4);
        assert_eq!(state.inline_sizes[..4], [256; 4]);
    }

    #[test]
    fn create_records_the_reported_variable_max() {
        let dev = Device::new();
        let mut list = [(UNIFORM, 1), (UNIFORM, 1), (UNIFORM, 1), (SAMPLED, 1)];
        let (ok, max) = query(&list, true);
        assert!(ok);
        assert_eq!(max, SLOT_CAP);
        list[3].1 = max;
        let (layout, state) = dev.layout(&list, true);
        assert_eq!(state.total_buf_slots, 3);
        assert_eq!(state.total_img_slots, max);
        let set = dev.set(layout, Some(max));
        assert_eq!(set.total_img_slots, max);
        assert_eq!(set.map_binding(3, max - 1), (max - 1) as usize);
    }

    #[test]
    fn create_drops_what_support_rejects() {
        let dev = Device::new();

        let (_, state) = dev.layout(&[(STORAGE, u32::MAX), (SAMPLED, u32::MAX)], false);
        assert_eq!(state.total_buf_slots, SLOT_CAP);
        assert_eq!(state.total_img_slots, SLOT_CAP);

        let cap = dynamic_slots();
        let (_, state) = dev.layout(&[(SAMPLED, GUARANTEED), (UNIFORM_DYN, cap + 1)], false);
        assert_eq!(state.dynamic_count, cap as usize);

        let mut list = vec![(SAMPLED, GUARANTEED)];
        list.extend([(INLINE, 256); 5]);
        let (res, layout) = dev.layout_result(&list, false);
        assert_eq!(res, sys::VK_ERROR_OUT_OF_HOST_MEMORY);
        assert!(layout.is_null());

        let mut list = vec![(SAMPLED, GUARANTEED)];
        list.extend([(INLINE, 4); 17]);
        let (res, layout) = dev.layout_result(&list, false);
        assert_eq!(res, sys::VK_ERROR_OUT_OF_HOST_MEMORY);
        assert!(layout.is_null());
    }

    #[test]
    fn create_sampler_parses_border_color_component_mapping_and_layered_api_list() {
        let dev = Device::new();

        // 1. Default sampler without pNext keeps border_swizzle_enable = 0.
        let mut sci: sys::VkSamplerCreateInfo = unsafe { core::mem::zeroed() };
        sci.sType = sys::VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        sci.borderColor = sys::VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK;
        let mut samp_default: sys::VkSampler = core::ptr::null_mut();
        assert_eq!(
            unsafe {
                VrooomDriver::create_sampler(dev.device, &sci, core::ptr::null(), &mut samp_default)
            },
            sys::VK_SUCCESS
        );
        {
            let d = unsafe { &*(dev.device as *const VrooomDevice) };
            let h = GenHandle::from_raw_handle(samp_default);
            let s = *d
                .pools
                .samplers
                .lock()
                .unpoisoned()
                .get(h.slot(), h.generation())
                .unwrap();
            assert_eq!(s.0.border_swizzle_enable, 0);
        }

        // 2. Chained VkSamplerBorderColorComponentMappingCreateInfoEXT records swizzle mapping.
        let mut bm: sys::VkSamplerBorderColorComponentMappingCreateInfoEXT =
            unsafe { core::mem::zeroed() };
        bm.sType = sys::VK_STRUCTURE_TYPE_SAMPLER_BORDER_COLOR_COMPONENT_MAPPING_CREATE_INFO_EXT;
        bm.components = sys::VkComponentMapping {
            r: sys::VK_COMPONENT_SWIZZLE_A,
            g: sys::VK_COMPONENT_SWIZZLE_B,
            b: sys::VK_COMPONENT_SWIZZLE_G,
            a: sys::VK_COMPONENT_SWIZZLE_R,
        };
        bm.srgb = sys::VK_FALSE;
        sci.pNext = core::ptr::from_ref(&bm).cast();
        let mut samp_swz: sys::VkSampler = core::ptr::null_mut();
        assert_eq!(
            unsafe {
                VrooomDriver::create_sampler(dev.device, &sci, core::ptr::null(), &mut samp_swz)
            },
            sys::VK_SUCCESS
        );
        {
            let d = unsafe { &*(dev.device as *const VrooomDevice) };
            let h = GenHandle::from_raw_handle(samp_swz);
            let s = *d
                .pools
                .samplers
                .lock()
                .unpoisoned()
                .get(h.slot(), h.generation())
                .unwrap();
            assert_eq!(s.0.border_swizzle_enable, 1);
            assert_eq!(
                s.0.border_swizzle,
                [
                    sys::VK_COMPONENT_SWIZZLE_A as u8,
                    sys::VK_COMPONENT_SWIZZLE_B as u8,
                    sys::VK_COMPONENT_SWIZZLE_G as u8,
                    sys::VK_COMPONENT_SWIZZLE_R as u8,
                ]
            );
        }
        unsafe {
            VrooomDriver::destroy_sampler(dev.device, samp_swz, core::ptr::null());
            VrooomDriver::destroy_sampler(dev.device, samp_default, core::ptr::null());
        }

        // 3. VK_KHR_maintenance7 VkPhysicalDeviceLayeredApiPropertiesListKHR must set
        //    layeredApiCount = 0 while preserving caller's pLayeredApis pointer.
        let mut pd_cnt = 1u32;
        let mut pd: sys::VkPhysicalDevice = core::ptr::null_mut();
        assert_eq!(
            unsafe { VrooomDriver::enumerate_physical_devices(dev.instance, &mut pd_cnt, &mut pd) },
            sys::VK_SUCCESS
        );
        let sentinel_ptr = 0x1234usize as *mut sys::VkPhysicalDeviceLayeredApiPropertiesKHR;
        let mut layered: sys::VkPhysicalDeviceLayeredApiPropertiesListKHR =
            unsafe { core::mem::zeroed() };
        layered.sType = sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LAYERED_API_PROPERTIES_LIST_KHR;
        layered.layeredApiCount = u32::MAX;
        layered.pLayeredApis = sentinel_ptr;
        let mut props2: sys::VkPhysicalDeviceProperties2 = unsafe { core::mem::zeroed() };
        props2.sType = sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        props2.pNext = core::ptr::from_mut(&mut layered).cast();
        unsafe {
            VrooomDriver::get_physical_device_properties2(pd, &mut props2);
        }
        assert_eq!(layered.layeredApiCount, 0);
        assert_eq!(layered.pLayeredApis, sentinel_ptr);
    }

    #[test]
    fn inline_variable_max_includes_the_descriptor_guarantee() {
        assert_eq!(
            query(&[(STORAGE_DYN, dynamic_slots() + 1), (INLINE, 4)], true),
            (true, 256)
        );
    }

    #[test]
    fn copied_inline_bytes_survive_source_pool_reset() {
        let dev = Device::new();
        let (layout, _) = dev.layout(&[(INLINE, 4)], false);
        let (pool, src) = dev.allocate_set(layout, None);
        let (_, dst) = dev.allocate_set(layout, None);
        dev.write_inline(src, [1, 2, 3, 4]);
        dev.copy_four_bytes(src, dst);
        let src_ptr = dev.set_state(src).buffers[0].ptr;
        assert_ne!(dev.set_state(dst).buffers[0].ptr, src_ptr);
        assert_eq!(
            unsafe { VrooomDriver::reset_descriptor_pool(dev.device, pool, 0) },
            sys::VK_SUCCESS
        );
        let state = dev.set_state(dst);
        let slab = state.inline_ubo.as_ref().unwrap();
        assert_eq!(&slab[..4], &[1, 2, 3, 4]);
        assert_eq!(state.buffers[0].ptr.cast_const(), slab.as_ptr());
    }

    #[test]
    fn mismatched_inline_copies_preserve_both_destinations() {
        let dev = Device::new();
        let (_, inline) = dev.allocate_set(dev.layout(&[(INLINE, 4)], false).0, None);
        let (_, ordinary) = dev.allocate_set(dev.layout(&[(UNIFORM, 4)], false).0, None);
        dev.write_inline(inline, [1, 2, 3, 4]);
        dev.copy_four_bytes(ordinary, inline);
        dev.copy_four_bytes(inline, ordinary);
        assert_eq!(
            &dev.set_state(inline).inline_ubo.unwrap()[..4],
            &[1, 2, 3, 4]
        );
        assert_eq!(dev.set_state(ordinary).buffers_mask, 0);
    }

    #[test]
    fn inactive_inline_source_is_skipped_but_active_unwritten_source_clears_bytes() {
        let dev = Device::new();
        let (layout, _) = dev.layout(&[(INLINE, 4)], true);
        let (_, dst) = dev.allocate_set(layout, Some(4));
        let (_, inactive) = dev.allocate_set(layout, Some(0));
        let (_, unwritten) = dev.allocate_set(layout, Some(4));
        dev.write_inline(dst, [1, 2, 3, 4]);
        dev.copy_four_bytes(inactive, dst);
        assert_eq!(&dev.set_state(dst).inline_ubo.unwrap()[..4], &[1, 2, 3, 4]);
        dev.copy_four_bytes(unwritten, dst);
        assert_eq!(&dev.set_state(dst).inline_ubo.unwrap()[..4], &[0; 4]);
    }

    #[test]
    fn zero_count_layout_refreshes_inline_metadata_on_reuse() {
        let dev = Device::new();
        // Slot 1 must be cleared even though the next layout only writes slot 0.
        let (pool, _) = dev.allocate_set(dev.layout(&[(INLINE, 16), (INLINE, 16)], false).0, None);
        assert_eq!(
            unsafe { VrooomDriver::reset_descriptor_pool(dev.device, pool, 0) },
            sys::VK_SUCCESS
        );
        let (layout, recorded) = dev.layout(&[(INLINE, 0)], true);
        let set = dev.set(layout, None);
        assert_eq!(set.inline_declared_mask, 1);
        assert_eq!(set.inline_offsets, recorded.inline_offsets);
        assert_eq!(set.inline_sizes, recorded.inline_sizes);
    }

    #[test]
    fn inline_layouts_are_recorded_or_rejected() {
        let dev = Device::new();
        // Five 256-byte blocks exceed the 1024-byte slab and must be refused.
        let five = [(INLINE, 256); 5];
        assert!(!supported(&five));
        let (res, layout) = dev.layout_result(&five, false);
        assert_eq!(res, sys::VK_ERROR_OUT_OF_HOST_MEMORY);
        assert!(layout.is_null());
        // A packed layout that fits the slab is recorded in full, including the
        // fifth block that a raw copy path used to lose from inline_mask.
        let packed = [
            (INLINE, 256),
            (INLINE, 256),
            (INLINE, 256),
            (INLINE, 240),
            (INLINE, 4),
        ];
        assert!(supported(&packed));
        let (layout, state) = dev.layout(&packed, false);
        assert_eq!(state.inline_mask, 0x1f);
        assert_eq!(state.inline_declared_mask, 0x1f);
        let set = dev.set(layout, None);
        assert_eq!(set.inline_mask, 0x1f);
        assert_eq!(set.inline_declared_mask, 0x1f);
    }

    #[test]
    fn variable_inline_allocation_respects_declared_and_max_bounds() {
        let dev = Device::new();
        // Zero declared count must never expand when a caller passes a non-zero variable count.
        let (zero_layout, _) = dev.layout(&[(INLINE, 0)], true);
        let zero_set = dev.set(zero_layout, Some(64));
        assert_eq!(zero_set.inline_sizes[0], 0);
        assert_eq!(zero_set.inline_mask & 1, 0);

        // Variable allocation above the declared layout count clamps to the declared count.
        let (small_layout, _) = dev.layout(&[(INLINE, 32)], true);
        let small_set = dev.set(small_layout, Some(128));
        assert_eq!(small_set.inline_sizes[0], 32);
        assert_eq!(small_set.inline_mask & 1, 1);

        // A trailing variable inline block past a full 1024-byte slab is rejected at layout time.
        let (res, rejected) = dev.layout_result(
            &[
                (INLINE, 256),
                (INLINE, 256),
                (INLINE, 256),
                (INLINE, 256),
                (INLINE, 0),
            ],
            true,
        );
        assert_eq!(res, sys::VK_ERROR_OUT_OF_HOST_MEMORY);
        assert!(rejected.is_null());

        // When 16 bytes remain in the 1024-byte slab, a 0-byte variable inline block stays
        // disabled and a 16-byte variable inline block clamps to 16 bytes at offset 1008.
        let (zero_tail_layout, _) = dev.layout(
            &[
                (INLINE, 256),
                (INLINE, 256),
                (INLINE, 256),
                (INLINE, 240),
                (INLINE, 0),
            ],
            true,
        );
        let zero_tail_set = dev.set(zero_tail_layout, Some(64));
        assert_eq!(zero_tail_set.inline_sizes[4], 0);
        assert_eq!(zero_tail_set.inline_mask, 0x0f);

        let (fit_tail_layout, _) = dev.layout(
            &[
                (INLINE, 256),
                (INLINE, 256),
                (INLINE, 256),
                (INLINE, 240),
                (INLINE, 16),
            ],
            true,
        );
        let fit_tail_set = dev.set(fit_tail_layout, Some(64));
        assert_eq!(fit_tail_set.inline_offsets[4], 1008);
        assert_eq!(fit_tail_set.inline_sizes[4], 16);
        assert_eq!(fit_tail_set.inline_mask, 0x1f);
    }

    #[test]
    fn phase0_pool_max_sets_enforced_and_ext_inline_mirror_and_self_copy() {
        use core::ptr::{null, null_mut};
        let dev = Device::new();
        let raw_dev = unsafe { &*(dev.device as *const VrooomDevice) };
        // 1. Pool `maxSets` enforcement + O(1) free/reallocate.
        let (layout, _) = dev.layout(&[(sys::VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1)], false);
        let pool_ci = sys::VkDescriptorPoolCreateInfo {
            sType: sys::VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            flags: sys::VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT,
            maxSets: 2,
            ..unsafe { core::mem::zeroed() }
        };
        let mut pool = null_mut();
        assert_eq!(
            unsafe {
                VrooomDriver::create_descriptor_pool(dev.device, &pool_ci, null(), &mut pool)
            },
            sys::VK_SUCCESS
        );
        let layouts3 = [layout, layout, layout];
        let mut out3 = [null_mut(); 3];
        let ai3 = sys::VkDescriptorSetAllocateInfo {
            sType: sys::VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            descriptorPool: pool,
            descriptorSetCount: 3,
            pSetLayouts: layouts3.as_ptr(),
            ..unsafe { core::mem::zeroed() }
        };
        assert_eq!(
            unsafe { VrooomDriver::allocate_descriptor_sets(dev.device, &ai3, out3.as_mut_ptr()) },
            sys::VK_ERROR_OUT_OF_POOL_MEMORY
        );
        let ai2 = sys::VkDescriptorSetAllocateInfo {
            descriptorSetCount: 2,
            ..ai3
        };
        let mut out2 = [null_mut(); 2];
        assert_eq!(
            unsafe { VrooomDriver::allocate_descriptor_sets(dev.device, &ai2, out2.as_mut_ptr()) },
            sys::VK_SUCCESS
        );
        let ai1 = sys::VkDescriptorSetAllocateInfo {
            descriptorSetCount: 1,
            ..ai3
        };
        let mut extra = null_mut();
        assert_eq!(
            unsafe { VrooomDriver::allocate_descriptor_sets(dev.device, &ai1, &mut extra) },
            sys::VK_ERROR_OUT_OF_POOL_MEMORY
        );
        assert_eq!(
            unsafe { VrooomDriver::free_descriptor_sets(dev.device, pool, 1, &out2[0]) },
            sys::VK_SUCCESS
        );
        assert_eq!(
            unsafe { VrooomDriver::allocate_descriptor_sets(dev.device, &ai1, &mut extra) },
            sys::VK_SUCCESS
        );

        // 2. Extended (>16) set containing an inline UBO at binding 0 must mirror the inline
        //    buffer binding into `ext.buffers[0]`, and self-copying 1 slot must mutate `ext`
        //    in-place without cloning the entire set.
        let (ext_layout, _) = dev.layout(
            &[(INLINE, 16), (sys::VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 20)],
            false,
        );
        let (_, ext_set) = dev.allocate_set(ext_layout, None);
        dev.write_inline(ext_set, [0xAA, 0xBB, 0xCC, 0xDD]);
        let (inline_ptr, ext_arc_ptr) = {
            let h = GenHandle::from_raw_handle(ext_set);
            let slot = unsafe {
                raw_dev
                    .pools
                    .desc_sets
                    .get_ref_lockfree(h.slot(), h.generation())
                    .unwrap()
            };
            let guard = slot.inner.read().unpoisoned();
            let ext = guard.ext.as_ref().expect("extended set");
            let ext_b0 = ext.buffers.get(0).expect("inline UBO mirrored on page 0");
            assert_eq!(
                ext_b0.ptr, guard.buffers[0].ptr,
                "inline UBO in extended set must mirror into ext.buffers page 0 slot 0"
            );
            assert_eq!(ext_b0.size, 16);
            (guard.buffers[0].ptr, Arc::as_ptr(ext))
        };
        assert!(!inline_ptr.is_null());

        // Self-copy within `ext_set`: copy inline bytes 0..4 -> 4..8 and slot 1 -> slot 2.
        let copies = [
            sys::VkCopyDescriptorSet {
                sType: sys::VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET,
                srcSet: ext_set,
                srcBinding: 0,
                srcArrayElement: 0,
                dstSet: ext_set,
                dstBinding: 0,
                dstArrayElement: 4,
                descriptorCount: 4,
                ..unsafe { core::mem::zeroed() }
            },
            sys::VkCopyDescriptorSet {
                sType: sys::VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET,
                srcSet: ext_set,
                srcBinding: 1,
                srcArrayElement: 0,
                dstSet: ext_set,
                dstBinding: 1,
                dstArrayElement: 1,
                descriptorCount: 1,
                ..unsafe { core::mem::zeroed() }
            },
        ];
        unsafe {
            VrooomDriver::update_descriptor_sets(
                dev.device,
                0,
                null(),
                copies.len() as u32,
                copies.as_ptr(),
            );
        }
        {
            let h = GenHandle::from_raw_handle(ext_set);
            let slot = unsafe {
                raw_dev
                    .pools
                    .desc_sets
                    .get_ref_lockfree(h.slot(), h.generation())
                    .unwrap()
            };
            let guard = slot.inner.read().unpoisoned();
            let ubo = guard.inline_ubo.as_ref().unwrap();
            assert_eq!(
                &ubo[0..8],
                &[0xAA, 0xBB, 0xCC, 0xDD, 0xAA, 0xBB, 0xCC, 0xDD]
            );
            assert_eq!(
                Arc::as_ptr(guard.ext.as_ref().unwrap()),
                ext_arc_ptr,
                "self-copy on idle extended set must not deep-clone Arc<DescriptorSetExtStorage>"
            );
        }
    }

    #[test]
    fn phase1_paged_cow_sparse_ram_split_copy_and_slab_images() {
        use core::ptr::null;
        let dev = Device::new();
        let raw_dev = unsafe { &*(dev.device as *const VrooomDevice) };

        // 1. 500K sampled images + 500K storage buffers + 500K samplers + 1 dynamic UBO
        //    must all fit in split per-type slot spaces, placing the dynamic UBO on Page 0.
        let (layout, dsl) = dev.layout(
            &[
                (SAMPLED, 500_000),
                (STORAGE, 500_000),
                (SAMPLER, 500_000),
                (UNIFORM_DYN, 1),
            ],
            false,
        );
        assert_eq!(dsl.total_img_slots, 500_000);
        assert_eq!(dsl.total_buf_slots, 500_001);
        assert_eq!(dsl.total_samp_slots, 500_000);
        assert_eq!(dsl.dynamic_count, 1);
        assert_eq!(
            dsl.dynamic_bindings[0], 0,
            "dynamic buffer must live on Page 0"
        );

        let (_, set_a) = dev.allocate_set(layout, None);
        let (_, set_b) = dev.allocate_set(layout, None);
        let mut fake_buf_mem = [0x11u8; 256];
        let mut fake_img_mem = [0x22u8; 256];
        let buf_desc = DescriptorBufferBinding {
            ptr: fake_buf_mem.as_mut_ptr(),
            size: fake_buf_mem.len() as u64,
        };
        let img_desc = DescriptorImageBinding {
            ptr: fake_img_mem.as_mut_ptr(),
            size: fake_img_mem.len() as u64,
            width: 8,
            height: 8,
            bpp: 4,
            mip0_stride: 32,
            ..Default::default()
        };

        // Write sparse high slots (499,999) + slot 0 on both planes and verify ONLY touched
        // pages allocate, and CoW while a snapshot is held clones ONLY the modified page.
        let ha = GenHandle::from_raw_handle(set_a);
        let hb = GenHandle::from_raw_handle(set_b);
        let snap_ext = {
            let slot_a = unsafe {
                raw_dev
                    .pools
                    .desc_sets
                    .get_ref_lockfree(ha.slot(), ha.generation())
                    .unwrap()
            };
            let mut ds = slot_a.inner.write().unpoisoned();
            ds.write_buffer(0, buf_desc, 256, false);
            ds.write_buffer(500_000, buf_desc, 256, false);
            ds.write_image_ref(0, &img_desc);
            ds.write_image_ref(499_999, &img_desc);
            let ext = ds.ext.as_ref().unwrap();
            assert_eq!(ext.buffers.pages.iter().flatten().count(), 2);
            assert_eq!(ext.images.pages.iter().flatten().count(), 2);
            Arc::clone(ext)
        };
        let p0_ptr_before = Arc::as_ptr(snap_ext.images.pages[0].as_ref().unwrap());
        let p_hi_idx = 499_999 >> vrooom_jit::DESC_PAGE_SHIFT;
        let p_hi_ptr_before = Arc::as_ptr(snap_ext.images.pages[p_hi_idx].as_ref().unwrap());
        {
            let slot_a = unsafe {
                raw_dev
                    .pools
                    .desc_sets
                    .get_ref_lockfree(ha.slot(), ha.generation())
                    .unwrap()
            };
            let mut ds = slot_a.inner.write().unpoisoned();
            let mut img2 = img_desc;
            img2.width = 16;
            ds.write_image_ref(499_999, &img2);
            let ext = ds.ext.as_ref().unwrap();
            // Page 0 remained shared (not cloned!), while ONLY the modified high page cloned!
            assert_eq!(
                Arc::as_ptr(ext.images.pages[0].as_ref().unwrap()),
                p0_ptr_before
            );
            assert_ne!(
                Arc::as_ptr(ext.images.pages[p_hi_idx].as_ref().unwrap()),
                p_hi_ptr_before
            );
            assert_eq!(snap_ext.images.get(499_999).unwrap().width, 8);
            assert_eq!(ext.images.get(499_999).unwrap().width, 16);
        }
        drop(snap_ext);

        // 2. Split per-type `vkCopyDescriptorSet` isolation:
        //    Binding 0 (`SAMPLED`, img_slot 0) and Binding 3 (`UNIFORM_DYN`, buf_slot 0) share
        //    slot index 0! Pre-populate set_b with an image at binding 0, then copy binding 3
        //    (buffer) from set_a -> set_b: set_b's image at slot 0 MUST NOT be clobbered!
        {
            let slot_b = unsafe {
                raw_dev
                    .pools
                    .desc_sets
                    .get_ref_lockfree(hb.slot(), hb.generation())
                    .unwrap()
            };
            let mut ds_b = slot_b.inner.write().unpoisoned();
            ds_b.write_image_ref(0, &img_desc);
        }
        let copy_buf_only = sys::VkCopyDescriptorSet {
            sType: sys::VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET,
            srcSet: set_a,
            srcBinding: 3, // UNIFORM_DYN (buf_slot 0)
            srcArrayElement: 0,
            dstSet: set_b,
            dstBinding: 3,
            dstArrayElement: 0,
            descriptorCount: 1,
            ..unsafe { core::mem::zeroed() }
        };
        unsafe {
            VrooomDriver::update_descriptor_sets(dev.device, 0, null(), 1, &copy_buf_only);
        }
        {
            let slot_b = unsafe {
                raw_dev
                    .pools
                    .desc_sets
                    .get_ref_lockfree(hb.slot(), hb.generation())
                    .unwrap()
            };
            let ds_b = slot_b.inner.read().unpoisoned();
            let ext_b = ds_b.ext.as_ref().unwrap();
            assert_eq!(ext_b.buffers.get(0).unwrap().ptr, buf_desc.ptr);
            assert_eq!(
                ext_b.images.get(0).unwrap().ptr,
                img_desc.ptr,
                "copying a buffer at dense slot 0 must not clobber the image at dense slot 0"
            );
        }

        // 3. `DevicePools::images` ConcurrentSlab scales past the old 8,192 SlotPool cap.
        let mut img_handles = Vec::with_capacity(9_000);
        let ici = sys::VkImageCreateInfo {
            sType: sys::VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
            imageType: sys::VK_IMAGE_TYPE_2D,
            format: sys::VK_FORMAT_R8G8B8A8_UNORM,
            extent: sys::VkExtent3D {
                width: 4,
                height: 4,
                depth: 1,
            },
            mipLevels: 1,
            arrayLayers: 1,
            samples: sys::VK_SAMPLE_COUNT_1_BIT,
            tiling: sys::VK_IMAGE_TILING_OPTIMAL,
            usage: sys::VK_IMAGE_USAGE_SAMPLED_BIT,
            ..unsafe { core::mem::zeroed() }
        };
        for _ in 0..9_000 {
            let mut h = core::ptr::null_mut();
            let res = unsafe { VrooomDriver::create_image(dev.device, &ici, null(), &mut h) };
            assert_eq!(res, sys::VK_SUCCESS);
            img_handles.push(h);
        }
        assert_eq!(raw_dev.pools.images.lock().unpoisoned().live_count(), 9_000);
        for h in img_handles {
            unsafe { VrooomDriver::destroy_image(dev.device, h, null()) };
        }
    }

    #[test]
    fn mutable_descriptor_type_layout_mutation_copy_and_host_only_pool() {
        use core::ptr::{null, null_mut};
        let dev = Device::new();
        let raw_dev = unsafe { &*(dev.device as *const VrooomDevice) };

        let mut_types = [
            sys::VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
            sys::VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
            sys::VK_DESCRIPTOR_TYPE_SAMPLER,
        ];
        let mut_lists = [
            sys::VkMutableDescriptorTypeListEXT {
                descriptorTypeCount: mut_types.len() as u32,
                pDescriptorTypes: mut_types.as_ptr(),
            },
            sys::VkMutableDescriptorTypeListEXT {
                descriptorTypeCount: 0,
                pDescriptorTypes: null(),
            },
        ];
        let mut_ci = sys::VkMutableDescriptorTypeCreateInfoEXT {
            sType: sys::VK_STRUCTURE_TYPE_MUTABLE_DESCRIPTOR_TYPE_CREATE_INFO_EXT,
            pNext: null(),
            mutableDescriptorTypeListCount: mut_lists.len() as u32,
            pMutableDescriptorTypeLists: mut_lists.as_ptr(),
        };
        let bindings = [
            sys::VkDescriptorSetLayoutBinding {
                binding: 0,
                descriptorType: sys::VK_DESCRIPTOR_TYPE_MUTABLE_EXT,
                descriptorCount: 4,
                stageFlags: sys::VK_SHADER_STAGE_ALL,
                pImmutableSamplers: null(),
            },
            sys::VkDescriptorSetLayoutBinding {
                binding: 1,
                descriptorType: sys::VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                descriptorCount: 1,
                stageFlags: sys::VK_SHADER_STAGE_ALL,
                pImmutableSamplers: null(),
            },
        ];
        let dsl_ci = sys::VkDescriptorSetLayoutCreateInfo {
            sType: sys::VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            pNext: (&mut_ci as *const sys::VkMutableDescriptorTypeCreateInfoEXT).cast(),
            flags: sys::VK_DESCRIPTOR_SET_LAYOUT_CREATE_HOST_ONLY_POOL_BIT_EXT,
            bindingCount: bindings.len() as u32,
            pBindings: bindings.as_ptr(),
        };

        // 1. Layout support reports VK_TRUE for HOST_ONLY_POOL_BIT_EXT + MUTABLE_EXT.
        let mut sup = sys::VkDescriptorSetLayoutSupport {
            sType: sys::VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_SUPPORT,
            pNext: null_mut(),
            supported: 0,
        };
        unsafe { VrooomDriver::get_descriptor_set_layout_support(dev.device, &dsl_ci, &mut sup) };
        assert_eq!(sup.supported, sys::VK_TRUE);

        let mut dsl: sys::VkDescriptorSetLayout = null_mut();
        assert_eq!(
            unsafe {
                VrooomDriver::create_descriptor_set_layout(dev.device, &dsl_ci, null(), &mut dsl)
            },
            sys::VK_SUCCESS
        );

        let pool_sizes = [sys::VkDescriptorPoolSize {
            type_: sys::VK_DESCRIPTOR_TYPE_MUTABLE_EXT,
            descriptorCount: 8,
        }];
        let pool_ci = sys::VkDescriptorPoolCreateInfo {
            sType: sys::VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            pNext: (&mut_ci as *const sys::VkMutableDescriptorTypeCreateInfoEXT).cast(),
            flags: sys::VK_DESCRIPTOR_POOL_CREATE_HOST_ONLY_BIT_EXT,
            maxSets: 2,
            poolSizeCount: pool_sizes.len() as u32,
            pPoolSizes: pool_sizes.as_ptr(),
        };
        let mut pool: sys::VkDescriptorPool = null_mut();
        assert_eq!(
            unsafe {
                VrooomDriver::create_descriptor_pool(dev.device, &pool_ci, null(), &mut pool)
            },
            sys::VK_SUCCESS
        );
        let dsls = [dsl, dsl];
        let alloc_ci = sys::VkDescriptorSetAllocateInfo {
            sType: sys::VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            pNext: null(),
            descriptorPool: pool,
            descriptorSetCount: 2,
            pSetLayouts: dsls.as_ptr(),
        };
        let mut sets = [null_mut(); 2];
        assert_eq!(
            unsafe {
                VrooomDriver::allocate_descriptor_sets(dev.device, &alloc_ci, sets.as_mut_ptr())
            },
            sys::VK_SUCCESS
        );

        // Create a real buffer + memory and sampler to mutate slot 0 across types.
        let mut buf: sys::VkBuffer = null_mut();
        let bci = sys::VkBufferCreateInfo {
            sType: sys::VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            size: 256,
            usage: sys::VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
            ..unsafe { core::mem::zeroed() }
        };
        assert_eq!(
            unsafe { VrooomDriver::create_buffer(dev.device, &bci, null(), &mut buf) },
            sys::VK_SUCCESS
        );
        let mut mem: sys::VkDeviceMemory = null_mut();
        let mai = sys::VkMemoryAllocateInfo {
            sType: sys::VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            allocationSize: 4096,
            memoryTypeIndex: 0,
            ..unsafe { core::mem::zeroed() }
        };
        assert_eq!(
            unsafe { VrooomDriver::allocate_memory(dev.device, &mai, null(), &mut mem) },
            sys::VK_SUCCESS
        );
        assert_eq!(
            unsafe { VrooomDriver::bind_buffer_memory(dev.device, buf, mem, 0) },
            sys::VK_SUCCESS
        );
        let mut samp: sys::VkSampler = null_mut();
        let sci = sys::VkSamplerCreateInfo {
            sType: sys::VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
            magFilter: sys::VK_FILTER_LINEAR,
            minFilter: sys::VK_FILTER_LINEAR,
            ..unsafe { core::mem::zeroed() }
        };
        assert_eq!(
            unsafe { VrooomDriver::create_sampler(dev.device, &sci, null(), &mut samp) },
            sys::VK_SUCCESS
        );

        // 2. Write UNIFORM_BUFFER to mutable binding 0[0], then mutate it to SAMPLER -> buffer cleared!
        let bi = sys::VkDescriptorBufferInfo {
            buffer: buf,
            offset: 0,
            range: 256,
        };
        let w_buf = sys::VkWriteDescriptorSet {
            sType: sys::VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            dstSet: sets[0],
            dstBinding: 0,
            dstArrayElement: 0,
            descriptorCount: 1,
            descriptorType: sys::VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
            pBufferInfo: &bi,
            ..unsafe { core::mem::zeroed() }
        };
        unsafe { VrooomDriver::update_descriptor_sets(dev.device, 1, &w_buf, 0, null()) };

        let h0 = GenHandle::from_raw_handle(sets[0]);
        {
            let slot0 = unsafe {
                raw_dev
                    .pools
                    .desc_sets
                    .get_ref_lockfree(h0.slot(), h0.generation())
                    .unwrap()
            };
            let ds0 = slot0.inner.read().unpoisoned();
            assert_ne!(ds0.buffers_mask & 1, 0);
            assert_eq!(ds0.samplers_mask & 1, 0);
        }

        let ii = sys::VkDescriptorImageInfo {
            sampler: samp,
            imageView: null_mut(),
            imageLayout: 0,
        };
        let w_samp = sys::VkWriteDescriptorSet {
            sType: sys::VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            dstSet: sets[0],
            dstBinding: 0,
            dstArrayElement: 0,
            descriptorCount: 1,
            descriptorType: sys::VK_DESCRIPTOR_TYPE_SAMPLER,
            pImageInfo: &ii,
            ..unsafe { core::mem::zeroed() }
        };
        unsafe { VrooomDriver::update_descriptor_sets(dev.device, 1, &w_samp, 0, null()) };
        {
            let slot0 = unsafe {
                raw_dev
                    .pools
                    .desc_sets
                    .get_ref_lockfree(h0.slot(), h0.generation())
                    .unwrap()
            };
            let ds0 = slot0.inner.read().unpoisoned();
            assert_eq!(
                ds0.buffers_mask & 1,
                0,
                "mutating slot to SAMPLER must clear stale BUF plane"
            );
            assert_ne!(ds0.samplers_mask & 1, 0);
        }

        // 3. Write binding 1 (non-mutable UNIFORM_BUFFER) on sets[1] and copy to mutable sets[0]
        // binding 0[0] -> must copy buffer AND clear stale SAMPLER plane on sets[0]!
        let w_b1 = sys::VkWriteDescriptorSet {
            sType: sys::VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            dstSet: sets[1],
            dstBinding: 1,
            dstArrayElement: 0,
            descriptorCount: 1,
            descriptorType: sys::VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
            pBufferInfo: &bi,
            ..unsafe { core::mem::zeroed() }
        };
        let copy_to_mut = sys::VkCopyDescriptorSet {
            sType: sys::VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET,
            srcSet: sets[1],
            srcBinding: 1,
            srcArrayElement: 0,
            dstSet: sets[0],
            dstBinding: 0,
            dstArrayElement: 0,
            descriptorCount: 1,
            ..unsafe { core::mem::zeroed() }
        };
        unsafe {
            VrooomDriver::update_descriptor_sets(dev.device, 1, &w_b1, 0, null());
            VrooomDriver::update_descriptor_sets(dev.device, 0, null(), 1, &copy_to_mut);
        }
        {
            let slot0 = unsafe {
                raw_dev
                    .pools
                    .desc_sets
                    .get_ref_lockfree(h0.slot(), h0.generation())
                    .unwrap()
            };
            let ds0 = slot0.inner.read().unpoisoned();
            assert_ne!(ds0.buffers_mask & 1, 0);
            assert_eq!(
                ds0.samplers_mask & 1,
                0,
                "copying concrete UNIFORM_BUFFER into mutable slot must clear stale SAMPLER plane"
            );
        }

        unsafe {
            VrooomDriver::destroy_sampler(dev.device, samp, null());
            VrooomDriver::destroy_buffer(dev.device, buf, null());
            VrooomDriver::free_memory(dev.device, mem, null());
            VrooomDriver::destroy_descriptor_pool(dev.device, pool, null());
            VrooomDriver::destroy_descriptor_set_layout(dev.device, dsl, null());
        }
    }

    #[test]
    fn descriptor_buffer_layout_sizes_offsets_support_and_get_descriptor() {
        use core::ptr::{null, null_mut};
        let dev = Device::new();

        // 1. Layout size, binding offsets (sorted + 16 B aligned), mutable max-stride,
        //    embedded immutable samplers (0 B), and support query.
        let mut_types = [
            sys::VK_DESCRIPTOR_TYPE_SAMPLER,
            sys::VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            sys::VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
        ];
        let mut_lists = [
            sys::VkMutableDescriptorTypeListEXT {
                descriptorTypeCount: 0,
                pDescriptorTypes: null(),
            },
            sys::VkMutableDescriptorTypeListEXT {
                descriptorTypeCount: mut_types.len() as u32,
                pDescriptorTypes: mut_types.as_ptr(),
            },
        ];
        let mut_ci = sys::VkMutableDescriptorTypeCreateInfoEXT {
            sType: sys::VK_STRUCTURE_TYPE_MUTABLE_DESCRIPTOR_TYPE_CREATE_INFO_EXT,
            pNext: null(),
            mutableDescriptorTypeListCount: mut_lists.len() as u32,
            pMutableDescriptorTypeLists: mut_lists.as_ptr(),
        };
        let bindings = [
            sys::VkDescriptorSetLayoutBinding {
                binding: 5,
                descriptorType: sys::VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK,
                descriptorCount: 20, // not 16-aligned; next binding aligns to 16
                stageFlags: sys::VK_SHADER_STAGE_ALL,
                pImmutableSamplers: null(),
            },
            sys::VkDescriptorSetLayoutBinding {
                binding: 1,
                descriptorType: sys::VK_DESCRIPTOR_TYPE_MUTABLE_EXT,
                descriptorCount: 2, // 2 * 192 = 384 B
                stageFlags: sys::VK_SHADER_STAGE_ALL,
                pImmutableSamplers: null(),
            },
            sys::VkDescriptorSetLayoutBinding {
                binding: 7,
                descriptorType: sys::VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
                descriptorCount: 1, // 8 B
                stageFlags: sys::VK_SHADER_STAGE_ALL,
                pImmutableSamplers: null(),
            },
            sys::VkDescriptorSetLayoutBinding {
                binding: 0,
                descriptorType: sys::VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                descriptorCount: 1, // 16 B
                stageFlags: sys::VK_SHADER_STAGE_ALL,
                pImmutableSamplers: null(),
            },
        ];
        let dsl_ci = sys::VkDescriptorSetLayoutCreateInfo {
            sType: sys::VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            pNext: (&mut_ci as *const sys::VkMutableDescriptorTypeCreateInfoEXT).cast(),
            flags: sys::VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT,
            bindingCount: bindings.len() as u32,
            pBindings: bindings.as_ptr(),
        };

        let mut sup = sys::VkDescriptorSetLayoutSupport {
            sType: sys::VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_SUPPORT,
            pNext: null_mut(),
            supported: 0,
        };
        unsafe { VrooomDriver::get_descriptor_set_layout_support(dev.device, &dsl_ci, &mut sup) };
        assert_eq!(sup.supported, sys::VK_TRUE);

        let mut dsl: sys::VkDescriptorSetLayout = null_mut();
        assert_eq!(
            unsafe {
                VrooomDriver::create_descriptor_set_layout(dev.device, &dsl_ci, null(), &mut dsl)
            },
            sys::VK_SUCCESS
        );

        let mut sz = 0u64;
        let (mut off0, mut off1, mut off5, mut off7) = (u64::MAX, u64::MAX, u64::MAX, u64::MAX);
        unsafe {
            VrooomDriver::get_descriptor_set_layout_size_ext(dev.device, dsl, &mut sz);
            VrooomDriver::get_descriptor_set_layout_binding_offset_ext(
                dev.device, dsl, 0, &mut off0,
            );
            VrooomDriver::get_descriptor_set_layout_binding_offset_ext(
                dev.device, dsl, 1, &mut off1,
            );
            VrooomDriver::get_descriptor_set_layout_binding_offset_ext(
                dev.device, dsl, 5, &mut off5,
            );
            VrooomDriver::get_descriptor_set_layout_binding_offset_ext(
                dev.device, dsl, 7, &mut off7,
            );
        }
        assert_eq!(off0, 0);
        assert_eq!(off1, 16);
        assert_eq!(off5, 16 + 2 * 192);
        assert_eq!(off7, ((off5 + 20) + 15) & !15);
        assert_eq!(sz, ((off7 + 8) + 15) & !15);

        // Embedded immutable sampler layout must report size 0 and binding offset 0.
        let mut samp: sys::VkSampler = null_mut();
        let sci = sys::VkSamplerCreateInfo {
            sType: sys::VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
            magFilter: sys::VK_FILTER_LINEAR,
            minFilter: sys::VK_FILTER_LINEAR,
            addressModeU: sys::VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
            addressModeV: sys::VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
            ..unsafe { core::mem::zeroed() }
        };
        assert_eq!(
            unsafe { VrooomDriver::create_sampler(dev.device, &sci, null(), &mut samp) },
            sys::VK_SUCCESS
        );
        let emb_b = sys::VkDescriptorSetLayoutBinding {
            binding: 3,
            descriptorType: sys::VK_DESCRIPTOR_TYPE_SAMPLER,
            descriptorCount: 1,
            stageFlags: sys::VK_SHADER_STAGE_ALL,
            pImmutableSamplers: &samp,
        };
        let emb_ci = sys::VkDescriptorSetLayoutCreateInfo {
            sType: sys::VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            pNext: null(),
            flags: sys::VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT
                | sys::VK_DESCRIPTOR_SET_LAYOUT_CREATE_EMBEDDED_IMMUTABLE_SAMPLERS_BIT_EXT,
            bindingCount: 1,
            pBindings: &emb_b,
        };
        let mut emb_dsl: sys::VkDescriptorSetLayout = null_mut();
        assert_eq!(
            unsafe {
                VrooomDriver::create_descriptor_set_layout(
                    dev.device,
                    &emb_ci,
                    null(),
                    &mut emb_dsl,
                )
            },
            sys::VK_SUCCESS
        );
        let (mut emb_sz, mut emb_off) = (u64::MAX, u64::MAX);
        unsafe {
            VrooomDriver::get_descriptor_set_layout_size_ext(dev.device, emb_dsl, &mut emb_sz);
            VrooomDriver::get_descriptor_set_layout_binding_offset_ext(
                dev.device,
                emb_dsl,
                3,
                &mut emb_off,
            );
        }
        assert_eq!(emb_sz, 0);
        assert_eq!(emb_off, 0);

        // 2. vkGetDescriptorEXT round-trips (unaligned dst, null descriptors, texel buffer BDA).
        let mut unaligned = [0xAAu8; 257];
        let dst_ptr = unsafe { unaligned.as_mut_ptr().add(1).cast::<core::ffi::c_void>() };
        let gdi_samp = sys::VkDescriptorGetInfoEXT {
            sType: sys::VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT,
            pNext: null(),
            type_: sys::VK_DESCRIPTOR_TYPE_SAMPLER,
            data: sys::VkDescriptorDataEXT { pSampler: &samp },
        };
        unsafe {
            VrooomDriver::get_descriptor_ext(
                dev.device,
                &gdi_samp,
                vrooom_jit::DB_DESC_SIZE_SAMPLER,
                dst_ptr,
            );
        }
        let s_out: DescriptorSamplerBinding = unsafe { core::ptr::read_unaligned(dst_ptr.cast()) };
        assert_eq!(s_out.mag_filter, sys::VK_FILTER_LINEAR as u8);
        assert_eq!(
            s_out.address_u,
            sys::VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE as u8
        );

        // NULL uniform buffer -> zero-filled 16 B.
        let gdi_null_ubo = sys::VkDescriptorGetInfoEXT {
            sType: sys::VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT,
            pNext: null(),
            type_: sys::VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
            data: sys::VkDescriptorDataEXT {
                pUniformBuffer: null(),
            },
        };
        unsafe {
            VrooomDriver::get_descriptor_ext(
                dev.device,
                &gdi_null_ubo,
                vrooom_jit::DB_DESC_SIZE_BUFFER,
                dst_ptr,
            );
        }
        assert_eq!(&unaligned[1..17], &[0u8; 16]);

        // Uniform texel buffer directly from BDA (zero heap allocation).
        let mut raw_texels = [0x1122_3344u32; 8];
        let addr_info = sys::VkDescriptorAddressInfoEXT {
            sType: sys::VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT,
            pNext: null_mut(),
            address: raw_texels.as_mut_ptr() as u64,
            range: 32,
            format: sys::VK_FORMAT_R8G8B8A8_UNORM,
        };
        let gdi_utb = sys::VkDescriptorGetInfoEXT {
            sType: sys::VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT,
            pNext: null(),
            type_: sys::VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
            data: sys::VkDescriptorDataEXT {
                pUniformTexelBuffer: &addr_info,
            },
        };
        unsafe {
            VrooomDriver::get_descriptor_ext(
                dev.device,
                &gdi_utb,
                vrooom_jit::DB_DESC_SIZE_IMAGE,
                dst_ptr,
            );
        }
        let tb_out: DescriptorImageBinding = unsafe { core::ptr::read_unaligned(dst_ptr.cast()) };
        assert_eq!(tb_out.ptr as u64, raw_texels.as_ptr() as u64);
        assert_eq!(tb_out.size, 32);
        assert_eq!(tb_out.width, 8);
        assert_eq!(tb_out.format, sys::VK_FORMAT_R8G8B8A8_UNORM as u32);

        // 3. Opaque capture descriptor data queries return VK_ERROR_FEATURE_NOT_PRESENT.
        assert_eq!(
            unsafe {
                VrooomDriver::get_buffer_opaque_capture_descriptor_data_ext(
                    dev.device,
                    null(),
                    null_mut(),
                )
            },
            sys::VK_ERROR_FEATURE_NOT_PRESENT
        );
        assert_eq!(
            unsafe {
                VrooomDriver::get_image_opaque_capture_descriptor_data_ext(
                    dev.device,
                    null(),
                    null_mut(),
                )
            },
            sys::VK_ERROR_FEATURE_NOT_PRESENT
        );
        assert_eq!(
            unsafe {
                VrooomDriver::get_image_view_opaque_capture_descriptor_data_ext(
                    dev.device,
                    null(),
                    null_mut(),
                )
            },
            sys::VK_ERROR_FEATURE_NOT_PRESENT
        );
        assert_eq!(
            unsafe {
                VrooomDriver::get_sampler_opaque_capture_descriptor_data_ext(
                    dev.device,
                    null(),
                    null_mut(),
                )
            },
            sys::VK_ERROR_FEATURE_NOT_PRESENT
        );
        assert_eq!(
            unsafe {
                VrooomDriver::get_acceleration_structure_opaque_capture_descriptor_data_ext(
                    dev.device,
                    null(),
                    null_mut(),
                )
            },
            sys::VK_ERROR_FEATURE_NOT_PRESENT
        );

        unsafe {
            VrooomDriver::destroy_descriptor_set_layout(dev.device, emb_dsl, null());
            VrooomDriver::destroy_descriptor_set_layout(dev.device, dsl, null());
            VrooomDriver::destroy_sampler(dev.device, samp, null());
        }
    }

    #[test]
    fn descriptor_buffer_e2e_compute_embedded_push_and_pipeline_binary() {
        use core::ptr::{null, null_mut};
        let dev = Device::new();

        // Build SPIR-V compute shader:
        //   set 0, binding 0: SSBO out[] (descriptor buffer)
        //   set 0, binding 1: inline UBO { u32 k; } (descriptor buffer)
        //   set 1, binding 0: bufferless push descriptor SSBO in[]
        //   out[lane] = in[lane] + k
        let enc = |op: u16, ops: &[u32]| -> Vec<u32> {
            let mut v = Vec::with_capacity(1 + ops.len());
            v.push((((1 + ops.len()) as u32) << 16) | (op as u32));
            v.extend_from_slice(ops);
            v
        };
        let mut spv = vec![0x0723_0203u32, 0x0001_0500, 0, 64, 0];
        spv.extend(enc(17, &[1])); // OpCapability Shader
        spv.extend(enc(14, &[0, 1])); // OpMemoryModel Logical GLSL450
        spv.extend(enc(15, &[5, 40, 0x6E69_616D, 0, 23])); // OpEntryPoint GLCompute %40 "main" %23
        spv.extend(enc(16, &[40, 17, 4, 1, 1])); // OpExecutionMode LocalSize 4 1 1
        spv.extend(enc(71, &[10, 6, 4])); // ArrayStride 4
        spv.extend(enc(71, &[11, 2])); // Block
        spv.extend(enc(72, &[11, 0, 35, 0])); // Offset 0
        spv.extend(enc(71, &[12, 2])); // Block
        spv.extend(enc(72, &[12, 0, 35, 0])); // Offset 0
        spv.extend(enc(71, &[20, 34, 0])); // set 0
        spv.extend(enc(71, &[20, 33, 0])); // binding 0
        spv.extend(enc(71, &[21, 34, 0])); // set 0
        spv.extend(enc(71, &[21, 33, 1])); // binding 1
        spv.extend(enc(71, &[22, 34, 1])); // set 1 (push descriptor!)
        spv.extend(enc(71, &[22, 33, 0])); // binding 0
        spv.extend(enc(71, &[23, 11, 29])); // BuiltIn LocalInvocationIndex

        spv.extend(enc(19, &[1])); // TypeVoid
        spv.extend(enc(33, &[2, 1])); // TypeFunction
        spv.extend(enc(21, &[3, 32, 0])); // TypeInt 32 0
        spv.extend(enc(43, &[3, 4, 0])); // Constant 0u
        spv.extend(enc(29, &[10, 3])); // TypeRuntimeArray u32
        spv.extend(enc(30, &[11, 10])); // TypeStruct { u32[] }
        spv.extend(enc(30, &[12, 3])); // TypeStruct { u32 }
        spv.extend(enc(32, &[13, 12, 11])); // ptr StorageBuffer SSBO
        spv.extend(enc(32, &[14, 12, 3])); // ptr StorageBuffer u32
        spv.extend(enc(32, &[15, 2, 12])); // ptr Uniform InlineUbo
        spv.extend(enc(32, &[16, 2, 3])); // ptr Uniform u32
        spv.extend(enc(32, &[17, 1, 3])); // ptr Input u32

        spv.extend(enc(59, &[13, 20, 12])); // out SSBO
        spv.extend(enc(59, &[15, 21, 2])); // inline UBO
        spv.extend(enc(59, &[13, 22, 12])); // push SSBO
        spv.extend(enc(59, &[17, 23, 1])); // lane

        spv.extend(enc(54, &[1, 40, 0, 2])); // Function
        spv.extend(enc(248, &[41])); // Label
        spv.extend(enc(61, &[3, 42, 23])); // lane
        spv.extend(enc(65, &[14, 43, 22, 4, 42])); // &in[lane]
        spv.extend(enc(61, &[3, 44, 43])); // in[lane]
        spv.extend(enc(65, &[16, 45, 21, 4])); // &inline.k
        spv.extend(enc(61, &[3, 46, 45])); // k
        spv.extend(enc(128, &[3, 47, 44, 46])); // in[lane] + k
        spv.extend(enc(65, &[14, 48, 20, 4, 42])); // &out[lane]
        spv.extend(enc(62, &[48, 47])); // out[lane] = in[lane] + k
        spv.extend(enc(253, &[])); // Return
        spv.extend(enc(56, &[])); // FunctionEnd

        let mut sm: sys::VkShaderModule = null_mut();
        let sm_ci = sys::VkShaderModuleCreateInfo {
            sType: sys::VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
            pNext: null(),
            flags: 0,
            codeSize: spv.len() * 4,
            pCode: spv.as_ptr(),
        };
        assert_eq!(
            unsafe { VrooomDriver::create_shader_module(dev.device, &sm_ci, null(), &mut sm) },
            sys::VK_SUCCESS
        );

        let b_set0 = [
            sys::VkDescriptorSetLayoutBinding {
                binding: 0,
                descriptorType: sys::VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                descriptorCount: 1,
                stageFlags: sys::VK_SHADER_STAGE_COMPUTE_BIT,
                pImmutableSamplers: null(),
            },
            sys::VkDescriptorSetLayoutBinding {
                binding: 1,
                descriptorType: sys::VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK,
                descriptorCount: 16,
                stageFlags: sys::VK_SHADER_STAGE_COMPUTE_BIT,
                pImmutableSamplers: null(),
            },
        ];
        let dsl0_ci = sys::VkDescriptorSetLayoutCreateInfo {
            sType: sys::VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            pNext: null(),
            flags: sys::VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT,
            bindingCount: b_set0.len() as u32,
            pBindings: b_set0.as_ptr(),
        };
        let b_set1 = [sys::VkDescriptorSetLayoutBinding {
            binding: 0,
            descriptorType: sys::VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            descriptorCount: 1,
            stageFlags: sys::VK_SHADER_STAGE_COMPUTE_BIT,
            pImmutableSamplers: null(),
        }];
        let dsl1_ci = sys::VkDescriptorSetLayoutCreateInfo {
            sType: sys::VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            pNext: null(),
            flags: sys::VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT
                | sys::VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT,
            bindingCount: 1,
            pBindings: b_set1.as_ptr(),
        };
        let (mut dsl0, mut dsl1) = (null_mut(), null_mut());
        assert_eq!(
            unsafe {
                VrooomDriver::create_descriptor_set_layout(dev.device, &dsl0_ci, null(), &mut dsl0)
            },
            sys::VK_SUCCESS
        );
        assert_eq!(
            unsafe {
                VrooomDriver::create_descriptor_set_layout(dev.device, &dsl1_ci, null(), &mut dsl1)
            },
            sys::VK_SUCCESS
        );
        let dsls = [dsl0, dsl1];
        let pl_ci = sys::VkPipelineLayoutCreateInfo {
            sType: sys::VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            pNext: null(),
            flags: 0,
            setLayoutCount: dsls.len() as u32,
            pSetLayouts: dsls.as_ptr(),
            pushConstantRangeCount: 0,
            pPushConstantRanges: null(),
        };
        let mut pl: sys::VkPipelineLayout = null_mut();
        assert_eq!(
            unsafe { VrooomDriver::create_pipeline_layout(dev.device, &pl_ci, null(), &mut pl) },
            sys::VK_SUCCESS
        );

        let entry_name = b"main\0";
        let flags2 = sys::VkPipelineCreateFlags2CreateInfo {
            sType: sys::VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO,
            pNext: null(),
            flags: sys::VK_PIPELINE_CREATE_2_DESCRIPTOR_BUFFER_BIT_EXT
                | sys::VK_PIPELINE_CREATE_2_CAPTURE_DATA_BIT_KHR,
        };
        let cp_ci = sys::VkComputePipelineCreateInfo {
            sType: sys::VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            pNext: (&flags2 as *const sys::VkPipelineCreateFlags2CreateInfo).cast(),
            flags: 0,
            stage: sys::VkPipelineShaderStageCreateInfo {
                sType: sys::VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                pNext: null(),
                flags: 0,
                stage: sys::VK_SHADER_STAGE_COMPUTE_BIT,
                module: sm,
                pName: entry_name.as_ptr().cast(),
                pSpecializationInfo: null(),
            },
            layout: pl,
            basePipelineHandle: null_mut(),
            basePipelineIndex: -1,
        };
        let mut pipe: sys::VkPipeline = null_mut();
        assert_eq!(
            unsafe {
                VrooomDriver::create_compute_pipelines(
                    dev.device,
                    null_mut(),
                    1,
                    &cp_ci,
                    null(),
                    &mut pipe,
                )
            },
            sys::VK_SUCCESS
        );

        // Round-trip via VK_KHR_pipeline_binary and run the restored binary pipeline!
        let bin_ci = sys::VkPipelineBinaryCreateInfoKHR {
            sType: sys::VK_STRUCTURE_TYPE_PIPELINE_BINARY_CREATE_INFO_KHR,
            pNext: null(),
            pKeysAndDataInfo: null(),
            pipeline: pipe,
            pPipelineCreateInfo: null(),
        };
        let mut bin_handles = sys::VkPipelineBinaryHandlesInfoKHR {
            sType: sys::VK_STRUCTURE_TYPE_PIPELINE_BINARY_HANDLES_INFO_KHR,
            pNext: null(),
            pipelineBinaryCount: 0,
            pPipelineBinaries: null_mut(),
        };
        assert_eq!(
            unsafe {
                VrooomDriver::create_pipeline_binaries_khr(
                    dev.device,
                    &bin_ci,
                    null(),
                    &mut bin_handles,
                )
            },
            sys::VK_SUCCESS
        );
        assert_eq!(bin_handles.pipelineBinaryCount, 1);
        let mut pbin: sys::VkPipelineBinaryKHR = null_mut();
        bin_handles.pPipelineBinaries = &mut pbin;
        assert_eq!(
            unsafe {
                VrooomDriver::create_pipeline_binaries_khr(
                    dev.device,
                    &bin_ci,
                    null(),
                    &mut bin_handles,
                )
            },
            sys::VK_SUCCESS
        );
        let bin_info = sys::VkPipelineBinaryInfoKHR {
            sType: sys::VK_STRUCTURE_TYPE_PIPELINE_BINARY_INFO_KHR,
            pNext: null(),
            binaryCount: 1,
            pPipelineBinaries: &pbin,
        };
        let cp_bin_ci = sys::VkComputePipelineCreateInfo {
            pNext: (&bin_info as *const sys::VkPipelineBinaryInfoKHR).cast(),
            flags: sys::VK_PIPELINE_CREATE_DESCRIPTOR_BUFFER_BIT_EXT,
            ..cp_ci
        };
        let mut pipe_from_bin: sys::VkPipeline = null_mut();
        assert_eq!(
            unsafe {
                VrooomDriver::create_compute_pipelines(
                    dev.device,
                    null_mut(),
                    1,
                    &cp_bin_ci,
                    null(),
                    &mut pipe_from_bin,
                )
            },
            sys::VK_SUCCESS
        );

        // Allocate descriptor buffer + input/output buffers backed by one VkDeviceMemory.
        let mut mem: sys::VkDeviceMemory = null_mut();
        let mai = sys::VkMemoryAllocateInfo {
            sType: sys::VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            allocationSize: 4096,
            memoryTypeIndex: 0,
            ..unsafe { core::mem::zeroed() }
        };
        assert_eq!(
            unsafe { VrooomDriver::allocate_memory(dev.device, &mai, null(), &mut mem) },
            sys::VK_SUCCESS
        );
        let mut mapped: *mut core::ffi::c_void = null_mut();
        assert_eq!(
            unsafe { VrooomDriver::map_memory(dev.device, mem, 0, 4096, 0, &mut mapped) },
            sys::VK_SUCCESS
        );

        let mk_buf = |size: u64, usage: u32, off: u64| -> sys::VkBuffer {
            let bci = sys::VkBufferCreateInfo {
                sType: sys::VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                size,
                usage,
                ..unsafe { core::mem::zeroed() }
            };
            let mut b = null_mut();
            assert_eq!(
                unsafe { VrooomDriver::create_buffer(dev.device, &bci, null(), &mut b) },
                sys::VK_SUCCESS
            );
            assert_eq!(
                unsafe { VrooomDriver::bind_buffer_memory(dev.device, b, mem, off) },
                sys::VK_SUCCESS
            );
            b
        };
        let db_buf = mk_buf(
            512,
            sys::VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT
                | sys::VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
            0,
        );
        let in_buf = mk_buf(
            256,
            sys::VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
                | sys::VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
            512,
        );
        let out_buf = mk_buf(
            256,
            sys::VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
                | sys::VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
            1024,
        );

        let get_bda = |b: sys::VkBuffer| -> u64 {
            let ai = sys::VkBufferDeviceAddressInfo {
                sType: sys::VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
                pNext: null(),
                buffer: b,
            };
            unsafe { VrooomDriver::get_buffer_device_address(dev.device, &ai) }
        };
        let db_bda = get_bda(db_buf);
        let out_bda = get_bda(out_buf);
        let (mut off_out, mut off_inline) = (0u64, 0u64);
        unsafe {
            VrooomDriver::get_descriptor_set_layout_binding_offset_ext(
                dev.device,
                dsl0,
                0,
                &mut off_out,
            );
            VrooomDriver::get_descriptor_set_layout_binding_offset_ext(
                dev.device,
                dsl0,
                1,
                &mut off_inline,
            );
        }

        // Write SSBO descriptor into descriptor buffer at offset +64 (tests non-zero set offset!).
        let set_offset = 64u64;
        let out_addr_info = sys::VkDescriptorAddressInfoEXT {
            sType: sys::VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT,
            pNext: null_mut(),
            address: out_bda,
            range: 16,
            format: sys::VK_FORMAT_UNDEFINED,
        };
        let gdi_ssbo = sys::VkDescriptorGetInfoEXT {
            sType: sys::VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT,
            pNext: null(),
            type_: sys::VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            data: sys::VkDescriptorDataEXT {
                pStorageBuffer: &out_addr_info,
            },
        };
        unsafe {
            let base = mapped as *mut u8;
            VrooomDriver::get_descriptor_ext(
                dev.device,
                &gdi_ssbo,
                vrooom_jit::DB_DESC_SIZE_BUFFER,
                base.add((set_offset + off_out) as usize).cast(),
            );
            // Inline UBO k = 500
            core::ptr::copy_nonoverlapping(
                500u32.to_le_bytes().as_ptr(),
                base.add((set_offset + off_inline) as usize),
                4,
            );
            // Input buffer = [1, 2, 3, 4], output buffer = [0; 4]
            let in_slice = core::slice::from_raw_parts_mut(base.add(512).cast::<u32>(), 4);
            in_slice.copy_from_slice(&[1, 2, 3, 4]);
            let out_slice = core::slice::from_raw_parts_mut(base.add(1024).cast::<u32>(), 4);
            out_slice.copy_from_slice(&[0, 0, 0, 0]);
        }

        // Record & execute using *2EXT maintenance6 commands + bufferless push descriptor!
        let mut queue: sys::VkQueue = null_mut();
        unsafe { VrooomDriver::get_device_queue(dev.device, 0, 0, &mut queue) };
        let mut cp: sys::VkCommandPool = null_mut();
        let cp_pool_ci = sys::VkCommandPoolCreateInfo {
            sType: sys::VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            ..unsafe { core::mem::zeroed() }
        };
        assert_eq!(
            unsafe { VrooomDriver::create_command_pool(dev.device, &cp_pool_ci, null(), &mut cp) },
            sys::VK_SUCCESS
        );
        let mut cb: sys::VkCommandBuffer = null_mut();
        let cb_ai = sys::VkCommandBufferAllocateInfo {
            sType: sys::VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            commandPool: cp,
            level: sys::VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            commandBufferCount: 1,
            ..unsafe { core::mem::zeroed() }
        };
        assert_eq!(
            unsafe { VrooomDriver::allocate_command_buffers(dev.device, &cb_ai, &mut cb) },
            sys::VK_SUCCESS
        );
        let cbbi = sys::VkCommandBufferBeginInfo {
            sType: sys::VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            ..unsafe { core::mem::zeroed() }
        };
        assert_eq!(
            unsafe { VrooomDriver::begin_command_buffer(cb, &cbbi) },
            sys::VK_SUCCESS
        );

        let db_bind = sys::VkDescriptorBufferBindingInfoEXT {
            sType: sys::VK_STRUCTURE_TYPE_DESCRIPTOR_BUFFER_BINDING_INFO_EXT,
            pNext: null_mut(),
            address: db_bda,
            usage: sys::VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT,
        };
        let buf_idx = 0u32;
        let off_info = sys::VkSetDescriptorBufferOffsetsInfoEXT {
            sType: sys::VK_STRUCTURE_TYPE_SET_DESCRIPTOR_BUFFER_OFFSETS_INFO_EXT,
            pNext: null(),
            stageFlags: sys::VK_SHADER_STAGE_COMPUTE_BIT,
            layout: pl,
            firstSet: 0,
            setCount: 1,
            pBufferIndices: &buf_idx,
            pOffsets: &set_offset,
        };
        let push_bi = sys::VkDescriptorBufferInfo {
            buffer: in_buf,
            offset: 0,
            range: 16,
        };
        let push_w = sys::VkWriteDescriptorSet {
            sType: sys::VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            dstBinding: 0,
            dstArrayElement: 0,
            descriptorCount: 1,
            descriptorType: sys::VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            pBufferInfo: &push_bi,
            ..unsafe { core::mem::zeroed() }
        };

        unsafe {
            VrooomDriver::cmd_bind_pipeline(cb, sys::VK_PIPELINE_BIND_POINT_COMPUTE, pipe_from_bin);
            VrooomDriver::cmd_bind_descriptor_buffers_ext(cb, 1, &db_bind);
            VrooomDriver::cmd_set_descriptor_buffer_offsets2_ext(cb, &off_info);
            VrooomDriver::cmd_push_descriptor_set(
                cb,
                sys::VK_PIPELINE_BIND_POINT_COMPUTE,
                pl,
                1,
                1,
                &push_w,
            );
            VrooomDriver::cmd_dispatch(cb, 1, 1, 1);
            assert_eq!(VrooomDriver::end_command_buffer(cb), sys::VK_SUCCESS);
        }

        let si = sys::VkSubmitInfo {
            sType: sys::VK_STRUCTURE_TYPE_SUBMIT_INFO,
            commandBufferCount: 1,
            pCommandBuffers: &cb,
            ..unsafe { core::mem::zeroed() }
        };
        assert_eq!(
            unsafe { VrooomDriver::queue_submit(queue, 1, &si, null_mut()) },
            sys::VK_SUCCESS
        );
        assert_eq!(
            unsafe { VrooomDriver::device_wait_idle(dev.device) },
            sys::VK_SUCCESS
        );

        let got = unsafe {
            core::slice::from_raw_parts((mapped as *const u8).add(1024).cast::<u32>(), 4)
        };
        assert_eq!(
            got,
            &[501, 502, 503, 504],
            "pipeline-binary restored DB compute pipeline with *2EXT + inline UBO + bufferless push descriptor"
        );

        unsafe {
            VrooomDriver::destroy_command_pool(dev.device, cp, null());
            VrooomDriver::destroy_pipeline(dev.device, pipe_from_bin, null());
            VrooomDriver::destroy_pipeline(dev.device, pipe, null());
            VrooomDriver::destroy_pipeline_binary_khr(dev.device, pbin, null());
            VrooomDriver::destroy_pipeline_layout(dev.device, pl, null());
            VrooomDriver::destroy_descriptor_set_layout(dev.device, dsl1, null());
            VrooomDriver::destroy_descriptor_set_layout(dev.device, dsl0, null());
            VrooomDriver::destroy_shader_module(dev.device, sm, null());
            VrooomDriver::destroy_buffer(dev.device, out_buf, null());
            VrooomDriver::destroy_buffer(dev.device, in_buf, null());
            VrooomDriver::destroy_buffer(dev.device, db_buf, null());
            VrooomDriver::unmap_memory(dev.device, mem);
            VrooomDriver::free_memory(dev.device, mem, null());
        }
    }

    #[test]
    fn descriptor_buffer_proc_addr_gating_vulkan_14_and_maintenance6() {
        use core::ptr::{null, null_mut};

        let make_dev = |api_version: u32, exts: &[&[u8]]| -> (sys::VkInstance, sys::VkDevice) {
            let app = sys::VkApplicationInfo {
                sType: sys::VK_STRUCTURE_TYPE_APPLICATION_INFO,
                apiVersion: api_version,
                ..unsafe { core::mem::zeroed() }
            };
            let ici = sys::VkInstanceCreateInfo {
                sType: sys::VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
                pApplicationInfo: &app,
                ..unsafe { core::mem::zeroed() }
            };
            let mut inst = null_mut();
            assert_eq!(
                unsafe { VrooomDriver::create_instance(&ici, null(), &mut inst) },
                sys::VK_SUCCESS
            );
            let mut cnt = 1u32;
            let mut pdev = null_mut();
            assert_eq!(
                unsafe { VrooomDriver::enumerate_physical_devices(inst, &mut cnt, &mut pdev) },
                sys::VK_SUCCESS
            );
            let prio = 1.0f32;
            let qci = sys::VkDeviceQueueCreateInfo {
                sType: sys::VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
                queueCount: 1,
                pQueuePriorities: &prio,
                ..unsafe { core::mem::zeroed() }
            };
            let ext_ptrs: Vec<*const core::ffi::c_char> =
                exts.iter().map(|s| s.as_ptr().cast()).collect();
            let dci = sys::VkDeviceCreateInfo {
                sType: sys::VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
                queueCreateInfoCount: 1,
                pQueueCreateInfos: &qci,
                enabledExtensionCount: ext_ptrs.len() as u32,
                ppEnabledExtensionNames: ext_ptrs.as_ptr(),
                ..unsafe { core::mem::zeroed() }
            };
            let mut dev = null_mut();
            assert_eq!(
                unsafe { VrooomDriver::create_device(pdev, &dci, null(), &mut dev) },
                sys::VK_SUCCESS
            );
            (inst, dev)
        };

        let core_12: [&[u8]; 12] = [
            b"vkGetDescriptorSetLayoutSizeEXT\0",
            b"vkGetDescriptorSetLayoutBindingOffsetEXT\0",
            b"vkGetDescriptorEXT\0",
            b"vkCmdBindDescriptorBuffersEXT\0",
            b"vkCmdSetDescriptorBufferOffsetsEXT\0",
            b"vkCmdBindDescriptorBufferEmbeddedSamplersEXT\0",
            b"vkGetBufferOpaqueCaptureDescriptorDataEXT\0",
            b"vkGetImageOpaqueCaptureDescriptorDataEXT\0",
            b"vkGetImageViewOpaqueCaptureDescriptorDataEXT\0",
            b"vkGetSamplerOpaqueCaptureDescriptorDataEXT\0",
            b"vkCmdSetDescriptorBufferOffsets2EXT\0",
            b"vkCmdBindDescriptorBufferEmbeddedSamplers2EXT\0",
        ];
        let as_cmd: &[u8] = b"vkGetAccelerationStructureOpaqueCaptureDescriptorDataEXT\0";

        // 1. Vulkan 1.4 + VK_EXT_descriptor_buffer (without redundant VK_KHR_maintenance6 or AS):
        //    All 12 core DB commands including *2EXT MUST resolve; AS capture data requires AS ext.
        let (inst14, dev14) = make_dev(
            vrooom_vk::vk_make_api_version(0, 1, 4, 0),
            &[b"VK_EXT_descriptor_buffer\0"],
        );
        for name in core_12 {
            let pfn = unsafe { VrooomDriver::get_device_proc_addr(dev14, name.as_ptr().cast()) };
            assert!(
                pfn.is_some(),
                "1.4 + VK_EXT_descriptor_buffer must expose {}",
                core::str::from_utf8(&name[..name.len() - 1]).unwrap()
            );
        }
        assert!(
            unsafe { VrooomDriver::get_device_proc_addr(dev14, as_cmd.as_ptr().cast()) }.is_none(),
            "AS capture descriptor proc must require VK_KHR_acceleration_structure"
        );
        unsafe {
            VrooomDriver::destroy_device(dev14, null());
            VrooomDriver::destroy_instance(inst14, null());
        }

        // 1b. With VK_KHR_acceleration_structure enabled, the 13th proc resolves too.
        let (inst_as, dev_as) = make_dev(
            vrooom_vk::vk_make_api_version(0, 1, 4, 0),
            &[
                b"VK_EXT_descriptor_buffer\0",
                b"VK_KHR_acceleration_structure\0",
            ],
        );
        assert!(
            unsafe { VrooomDriver::get_device_proc_addr(dev_as, as_cmd.as_ptr().cast()) }.is_some(),
            "1.4 + VK_EXT_descriptor_buffer + VK_KHR_acceleration_structure must expose AS proc"
        );
        unsafe {
            VrooomDriver::destroy_device(dev_as, null());
            VrooomDriver::destroy_instance(inst_as, null());
        }

        // 2. Vulkan 1.3 + VK_KHR_maintenance6 ONLY (without VK_EXT_descriptor_buffer):
        //    *2EXT commands MUST return None!
        let (inst13, dev13) = make_dev(
            vrooom_vk::vk_make_api_version(0, 1, 3, 0),
            &[b"VK_KHR_maintenance6\0"],
        );
        for name in [
            b"vkCmdSetDescriptorBufferOffsets2EXT\0".as_slice(),
            b"vkCmdBindDescriptorBufferEmbeddedSamplers2EXT\0".as_slice(),
        ] {
            let pfn = unsafe { VrooomDriver::get_device_proc_addr(dev13, name.as_ptr().cast()) };
            assert!(
                pfn.is_none(),
                "VK_KHR_maintenance6 without VK_EXT_descriptor_buffer must not expose {}",
                core::str::from_utf8(&name[..name.len() - 1]).unwrap()
            );
        }
        unsafe {
            VrooomDriver::destroy_device(dev13, null());
            VrooomDriver::destroy_instance(inst13, null());
        }
    }

    #[test]
    fn descriptor_buffer_null_bytes_nan_sampler_and_embedded_limit() {
        use core::ptr::{null, null_mut};
        let dev = Device::new();

        // 1. Byte-identical null descriptors for NULL struct ptr vs VK_NULL_HANDLE / addr==0.
        let mut a = [0xAAu8; 192];
        let mut b = [0x55u8; 192];
        let null_ii = sys::VkDescriptorImageInfo {
            sampler: null_mut(),
            imageView: null_mut(),
            imageLayout: 0,
        };
        let gdi_null_ptr = sys::VkDescriptorGetInfoEXT {
            sType: sys::VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT,
            pNext: null(),
            type_: sys::VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            data: sys::VkDescriptorDataEXT {
                pCombinedImageSampler: null(),
            },
        };
        let gdi_null_handles = sys::VkDescriptorGetInfoEXT {
            sType: sys::VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT,
            pNext: null(),
            type_: sys::VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            data: sys::VkDescriptorDataEXT {
                pCombinedImageSampler: &null_ii,
            },
        };
        unsafe {
            VrooomDriver::get_descriptor_ext(dev.device, &gdi_null_ptr, 192, a.as_mut_ptr().cast());
            VrooomDriver::get_descriptor_ext(
                dev.device,
                &gdi_null_handles,
                192,
                b.as_mut_ptr().cast(),
            );
        }
        assert_eq!(a, [0u8; 192]);
        assert_eq!(a, b);

        // 2. NaN sampler LODs / anisotropy are sanitized at vkCreateSampler time.
        let sci_nan = sys::VkSamplerCreateInfo {
            sType: sys::VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
            mipLodBias: f32::NAN,
            minLod: f32::NAN,
            maxLod: f32::NAN,
            maxAnisotropy: f32::NAN,
            ..unsafe { core::mem::zeroed() }
        };
        let mut samp = null_mut();
        assert_eq!(
            unsafe { VrooomDriver::create_sampler(dev.device, &sci_nan, null(), &mut samp) },
            sys::VK_SUCCESS
        );
        let mut s_bytes = [0u8; 64];
        let gdi_s = sys::VkDescriptorGetInfoEXT {
            sType: sys::VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT,
            pNext: null(),
            type_: sys::VK_DESCRIPTOR_TYPE_SAMPLER,
            data: sys::VkDescriptorDataEXT { pSampler: &samp },
        };
        unsafe {
            VrooomDriver::get_descriptor_ext(dev.device, &gdi_s, 64, s_bytes.as_mut_ptr().cast());
        }
        let sb: DescriptorSamplerBinding =
            unsafe { core::ptr::read_unaligned(s_bytes.as_ptr().cast()) };
        assert!(sb.mip_lod_bias.is_finite());
        assert!(sb.min_lod.is_finite());
        assert!(sb.max_lod.is_finite() && sb.max_lod >= sb.min_lod);
        assert!(sb.max_anisotropy.is_finite() && (1.0..=16.0).contains(&sb.max_anisotropy));
        unsafe { VrooomDriver::destroy_sampler(dev.device, samp, null()) };

        // 3. Embedded immutable sampler layout support respects maxEmbeddedImmutableSamplers (4096).
        let emb_b = sys::VkDescriptorSetLayoutBinding {
            binding: 0,
            descriptorType: sys::VK_DESCRIPTOR_TYPE_SAMPLER,
            descriptorCount: 5000,
            stageFlags: sys::VK_SHADER_STAGE_ALL,
            pImmutableSamplers: null(),
        };
        let emb_ci = sys::VkDescriptorSetLayoutCreateInfo {
            sType: sys::VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            pNext: null(),
            flags: sys::VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT
                | sys::VK_DESCRIPTOR_SET_LAYOUT_CREATE_EMBEDDED_IMMUTABLE_SAMPLERS_BIT_EXT,
            bindingCount: 1,
            pBindings: &emb_b,
        };
        let mut sup = sys::VkDescriptorSetLayoutSupport {
            sType: sys::VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_SUPPORT,
            pNext: null_mut(),
            supported: sys::VK_TRUE,
        };
        unsafe { VrooomDriver::get_descriptor_set_layout_support(dev.device, &emb_ci, &mut sup) };
        assert_eq!(sup.supported, sys::VK_FALSE);
    }

    #[test]
    fn state_ring_descriptor_clearing_and_bind_db_invalidation() {
        use core::ptr::{null, null_mut};
        use vrooom_jit::{
            DescriptorBufferBinding, DescriptorBufferSetBinding, DescriptorImageBinding,
            DescriptorSamplerBinding, DescriptorSetExt,
        };

        // 1. Direct state-slot clearing removes inline bindings, masks, set_ext, and DB fields.
        let ext_arc = Arc::new(crate::graphics::DescriptorSetExtStorage::default());
        let inline_arc = Arc::new([0u8; crate::device::MAX_INLINE_UBO_SLAB_BYTES]);
        let emb_arc: Arc<[DescriptorSamplerBinding]> =
            Arc::from(vec![DescriptorSamplerBinding::default()]);
        let dummy_ptr = 0x1000usize as *mut u8;

        let mut gfx = crate::graphics::GraphicsDrawState::default();
        gfx.descriptors.buffers[0][2] = DescriptorBufferBinding {
            ptr: dummy_ptr,
            size: 64,
        };
        gfx.descriptors.images[1][3] = DescriptorImageBinding {
            ptr: dummy_ptr,
            size: 128,
            ..Default::default()
        };
        gfx.descriptors.samplers[2][4] = DescriptorSamplerBinding {
            mag_filter: 1,
            ..Default::default()
        };
        gfx.populated_buf_masks[0] = 1 << 2;
        gfx.populated_img_masks[1] = 1 << 3;
        gfx.populated_samp_masks[2] = 1 << 4;
        gfx.descriptors.set_ext[0] = DescriptorSetExt {
            buffers_len: 16,
            ..Default::default()
        };
        gfx.descriptors.db_sets[0] = DescriptorBufferSetBinding {
            base_ptr: dummy_ptr as *const u8,
            range_bytes: 256,
        };
        gfx.descriptors.db_embedded_samplers[1] = emb_arc.as_ptr();
        gfx.descriptors.db_embedded_sampler_lens[1] = 1;
        gfx.ext_desc_refs[0] = Some(Arc::clone(&ext_arc));
        gfx.inline_ubo_refs[0] = Some(Arc::clone(&inline_arc));
        gfx.db_embedded_refs[1] = Some(Arc::clone(&emb_arc));

        gfx.clear_desc_refs();
        assert_eq!(gfx.populated_buf_masks, [0; MAX_DESCRIPTOR_SETS]);
        assert_eq!(gfx.populated_img_masks, [0; MAX_DESCRIPTOR_SETS]);
        assert_eq!(gfx.populated_samp_masks, [0; MAX_DESCRIPTOR_SETS]);
        assert!(gfx.descriptors.buffers[0][2].ptr.is_null());
        assert!(gfx.descriptors.images[1][3].ptr.is_null());
        assert_eq!(gfx.descriptors.samplers[2][4].mag_filter, 0);
        assert_eq!(gfx.descriptors.set_ext[0].buffers_len, 0);
        assert!(gfx.descriptors.db_sets[0].base_ptr.is_null());
        assert_eq!(gfx.descriptors.db_sets[0].range_bytes, 0);
        assert!(gfx.descriptors.db_embedded_samplers[1].is_null());
        assert_eq!(gfx.descriptors.db_embedded_sampler_lens[1], 0);
        assert_eq!(Arc::strong_count(&ext_arc), 1);
        assert_eq!(Arc::strong_count(&inline_arc), 1);
        assert_eq!(Arc::strong_count(&emb_arc), 1);

        let mut comp = crate::device::ComputeDispatchState::default();
        comp.descriptors.buffers[0][1] = DescriptorBufferBinding {
            ptr: dummy_ptr,
            size: 64,
        };
        comp.populated_buf_masks[0] = 1 << 1;
        comp.descriptors.set_ext[0] = DescriptorSetExt {
            images_len: 8,
            ..Default::default()
        };
        comp.descriptors.db_sets[0] = DescriptorBufferSetBinding {
            base_ptr: dummy_ptr as *const u8,
            range_bytes: 256,
        };
        comp.descriptors.db_embedded_samplers[0] = emb_arc.as_ptr();
        comp.descriptors.db_embedded_sampler_lens[0] = 1;
        comp.ext_desc_refs[0] = Some(Arc::clone(&ext_arc));
        comp.inline_ubo_refs[0] = Some(Arc::clone(&inline_arc));
        comp.db_embedded_refs[0] = Some(Arc::clone(&emb_arc));

        comp.clear_desc_refs();
        assert_eq!(comp.populated_buf_masks, [0; MAX_DESCRIPTOR_SETS]);
        assert!(comp.descriptors.buffers[0][1].ptr.is_null());
        assert_eq!(comp.descriptors.set_ext[0].images_len, 0);
        assert!(comp.descriptors.db_sets[0].base_ptr.is_null());
        assert!(comp.descriptors.db_embedded_samplers[0].is_null());
        assert_eq!(Arc::strong_count(&ext_arc), 1);
        assert_eq!(Arc::strong_count(&inline_arc), 1);
        assert_eq!(Arc::strong_count(&emb_arc), 1);

        // 2. End-to-end compute StateRing wrap: traditional set 1 -> DB pipeline with unpushed
        //    PUSH_DESCRIPTOR_BIT set 1 must not leak stale set 1 descriptors, and
        //    vkCmdBindDescriptorBuffersEXT must invalidate previously bound DB set offsets.
        let dev = Device::new();
        let enc = |op: u16, ops: &[u32]| -> Vec<u32> {
            let mut v = Vec::with_capacity(1 + ops.len());
            v.push((((1 + ops.len()) as u32) << 16) | (op as u32));
            v.extend_from_slice(ops);
            v
        };
        // out[lane] = in[lane] + 100 (set 0 binding 0 = out, set 1 binding 0 = in)
        let mut spv = vec![0x0723_0203u32, 0x0001_0500, 0, 64, 0];
        spv.extend(enc(17, &[1])); // OpCapability Shader
        spv.extend(enc(14, &[0, 1])); // OpMemoryModel Logical GLSL450
        spv.extend(enc(15, &[5, 40, 0x6E69_616D, 0, 23])); // OpEntryPoint GLCompute %40 "main" %23
        spv.extend(enc(16, &[40, 17, 4, 1, 1])); // LocalSize 4 1 1
        spv.extend(enc(71, &[10, 6, 4])); // ArrayStride 4
        spv.extend(enc(71, &[11, 2])); // Block
        spv.extend(enc(72, &[11, 0, 35, 0])); // Offset 0
        spv.extend(enc(71, &[20, 34, 0])); // set 0
        spv.extend(enc(71, &[20, 33, 0])); // binding 0
        spv.extend(enc(71, &[22, 34, 1])); // set 1
        spv.extend(enc(71, &[22, 33, 0])); // binding 0
        spv.extend(enc(71, &[23, 11, 29])); // BuiltIn LocalInvocationIndex

        spv.extend(enc(19, &[1])); // TypeVoid
        spv.extend(enc(33, &[2, 1])); // TypeFunction
        spv.extend(enc(21, &[3, 32, 0])); // TypeInt 32 0
        spv.extend(enc(43, &[3, 4, 0])); // Constant 0u
        spv.extend(enc(43, &[3, 5, 100])); // Constant 100u
        spv.extend(enc(29, &[10, 3])); // TypeRuntimeArray u32
        spv.extend(enc(30, &[11, 10])); // TypeStruct { u32[] }
        spv.extend(enc(32, &[13, 12, 11])); // ptr StorageBuffer SSBO
        spv.extend(enc(32, &[14, 12, 3])); // ptr StorageBuffer u32
        spv.extend(enc(32, &[17, 1, 3])); // ptr Input u32

        spv.extend(enc(59, &[13, 20, 12])); // out SSBO
        spv.extend(enc(59, &[13, 22, 12])); // in SSBO
        spv.extend(enc(59, &[17, 23, 1])); // lane

        spv.extend(enc(54, &[1, 40, 0, 2])); // Function
        spv.extend(enc(248, &[41])); // Label
        spv.extend(enc(61, &[3, 42, 23])); // lane
        spv.extend(enc(65, &[14, 43, 22, 4, 42])); // &in[lane]
        spv.extend(enc(61, &[3, 44, 43])); // in[lane]
        spv.extend(enc(128, &[3, 45, 44, 5])); // in[lane] + 100
        spv.extend(enc(65, &[14, 46, 20, 4, 42])); // &out[lane]
        spv.extend(enc(62, &[46, 45])); // out[lane] = in[lane] + 100
        spv.extend(enc(253, &[])); // Return
        spv.extend(enc(56, &[])); // FunctionEnd

        let mut sm: sys::VkShaderModule = null_mut();
        let sm_ci = sys::VkShaderModuleCreateInfo {
            sType: sys::VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
            pNext: null(),
            flags: 0,
            codeSize: spv.len() * 4,
            pCode: spv.as_ptr(),
        };
        assert_eq!(
            unsafe { VrooomDriver::create_shader_module(dev.device, &sm_ci, null(), &mut sm) },
            sys::VK_SUCCESS
        );

        let ssbo_b = sys::VkDescriptorSetLayoutBinding {
            binding: 0,
            descriptorType: sys::VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            descriptorCount: 1,
            stageFlags: sys::VK_SHADER_STAGE_COMPUTE_BIT,
            pImmutableSamplers: null(),
        };
        let mk_dsl = |flags: u32| {
            let mut dsl = null_mut();
            let ci = sys::VkDescriptorSetLayoutCreateInfo {
                sType: sys::VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                pNext: null(),
                flags,
                bindingCount: 1,
                pBindings: &ssbo_b,
            };
            assert_eq!(
                unsafe {
                    VrooomDriver::create_descriptor_set_layout(dev.device, &ci, null(), &mut dsl)
                },
                sys::VK_SUCCESS
            );
            dsl
        };
        let trad_dsl0 = mk_dsl(0);
        let trad_dsl1 = mk_dsl(0);
        let db_dsl0 = mk_dsl(sys::VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT);
        let push_dsl1 = mk_dsl(sys::VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT);

        let mk_pl = |dsls: [sys::VkDescriptorSetLayout; 2]| {
            let mut pl = null_mut();
            let ci = sys::VkPipelineLayoutCreateInfo {
                sType: sys::VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
                pNext: null(),
                flags: 0,
                setLayoutCount: 2,
                pSetLayouts: dsls.as_ptr(),
                pushConstantRangeCount: 0,
                pPushConstantRanges: null(),
            };
            assert_eq!(
                unsafe { VrooomDriver::create_pipeline_layout(dev.device, &ci, null(), &mut pl) },
                sys::VK_SUCCESS
            );
            pl
        };
        let trad_pl = mk_pl([trad_dsl0, trad_dsl1]);
        let db_pl = mk_pl([db_dsl0, push_dsl1]);

        let entry = b"main\0";
        let mk_pipe = |pl: sys::VkPipelineLayout, flags: u32| {
            let mut pipe = null_mut();
            let ci = sys::VkComputePipelineCreateInfo {
                sType: sys::VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
                pNext: null(),
                flags,
                stage: sys::VkPipelineShaderStageCreateInfo {
                    sType: sys::VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                    pNext: null(),
                    flags: 0,
                    stage: sys::VK_SHADER_STAGE_COMPUTE_BIT,
                    module: sm,
                    pName: entry.as_ptr().cast(),
                    pSpecializationInfo: null(),
                },
                layout: pl,
                basePipelineHandle: null_mut(),
                basePipelineIndex: -1,
            };
            assert_eq!(
                unsafe {
                    VrooomDriver::create_compute_pipelines(
                        dev.device,
                        null_mut(),
                        1,
                        &ci,
                        null(),
                        &mut pipe,
                    )
                },
                sys::VK_SUCCESS
            );
            pipe
        };
        let trad_pipe = mk_pipe(trad_pl, 0);
        let db_pipe = mk_pipe(db_pl, sys::VK_PIPELINE_CREATE_DESCRIPTOR_BUFFER_BIT_EXT);

        let mk_buf = |size: u64, usage: u32| {
            let mut buf = null_mut();
            let bci = sys::VkBufferCreateInfo {
                sType: sys::VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                pNext: null(),
                flags: 0,
                size,
                usage,
                sharingMode: sys::VK_SHARING_MODE_EXCLUSIVE,
                queueFamilyIndexCount: 0,
                pQueueFamilyIndices: null(),
            };
            assert_eq!(
                unsafe { VrooomDriver::create_buffer(dev.device, &bci, null(), &mut buf) },
                sys::VK_SUCCESS
            );
            let mut mem = null_mut();
            let mai = sys::VkMemoryAllocateInfo {
                sType: sys::VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                pNext: null(),
                allocationSize: size.max(4096),
                memoryTypeIndex: 0,
            };
            assert_eq!(
                unsafe { VrooomDriver::allocate_memory(dev.device, &mai, null(), &mut mem) },
                sys::VK_SUCCESS
            );
            assert_eq!(
                unsafe { VrooomDriver::bind_buffer_memory(dev.device, buf, mem, 0) },
                sys::VK_SUCCESS
            );
            let mut ptr = null_mut();
            assert_eq!(
                unsafe { VrooomDriver::map_memory(dev.device, mem, 0, size, 0, &mut ptr) },
                sys::VK_SUCCESS
            );
            let bdai = sys::VkBufferDeviceAddressInfo {
                sType: sys::VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
                pNext: null(),
                buffer: buf,
            };
            let addr = unsafe { VrooomDriver::get_buffer_device_address(dev.device, &bdai) };
            (buf, mem, ptr as *mut u8, addr)
        };
        let ssbo_usage = sys::VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
            | sys::VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
        let (in_buf, in_mem, in_ptr, _) = mk_buf(64, ssbo_usage);
        let (out_buf, out_mem, out_ptr, out_addr) = mk_buf(64, ssbo_usage);
        let db_usage = sys::VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT
            | sys::VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
        let (db_buf_a, db_mem_a, db_ptr_a, db_addr_a) = mk_buf(256, db_usage);
        let (db_buf_b, db_mem_b, _db_ptr_b, db_addr_b) = mk_buf(256, db_usage);

        unsafe {
            core::slice::from_raw_parts_mut(in_ptr as *mut u32, 4)
                .copy_from_slice(&[0x1111, 0x2222, 0x3333, 0x4444]);
            core::slice::from_raw_parts_mut(out_ptr as *mut u32, 4).fill(0);
        }

        // Write `out_buf` descriptor into `db_buf_a` at set 0 binding 0.
        let mut b0_off = 0u64;
        unsafe {
            VrooomDriver::get_descriptor_set_layout_binding_offset_ext(
                dev.device,
                db_dsl0,
                0,
                &mut b0_off,
            );
            let dai = sys::VkDescriptorAddressInfoEXT {
                sType: sys::VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT,
                pNext: null_mut(),
                address: out_addr,
                range: 64,
                format: 0,
            };
            let gdi = sys::VkDescriptorGetInfoEXT {
                sType: sys::VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT,
                pNext: null(),
                type_: sys::VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                data: sys::VkDescriptorDataEXT {
                    pStorageBuffer: &dai,
                },
            };
            VrooomDriver::get_descriptor_ext(
                dev.device,
                &gdi,
                16,
                db_ptr_a.add(b0_off as usize).cast(),
            );
        }

        // Allocate & update traditional descriptor sets (set 0 = out_buf, set 1 = in_buf).
        let ps = sys::VkDescriptorPoolSize {
            type_: sys::VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            descriptorCount: 2,
        };
        let mut dp = null_mut();
        let dp_ci = sys::VkDescriptorPoolCreateInfo {
            sType: sys::VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            pNext: null(),
            flags: 0,
            maxSets: 2,
            poolSizeCount: 1,
            pPoolSizes: &ps,
        };
        assert_eq!(
            unsafe { VrooomDriver::create_descriptor_pool(dev.device, &dp_ci, null(), &mut dp) },
            sys::VK_SUCCESS
        );
        let trad_dsls = [trad_dsl0, trad_dsl1];
        let mut trad_sets = [null_mut(); 2];
        let ds_ai = sys::VkDescriptorSetAllocateInfo {
            sType: sys::VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            pNext: null(),
            descriptorPool: dp,
            descriptorSetCount: 2,
            pSetLayouts: trad_dsls.as_ptr(),
        };
        assert_eq!(
            unsafe {
                VrooomDriver::allocate_descriptor_sets(dev.device, &ds_ai, trad_sets.as_mut_ptr())
            },
            sys::VK_SUCCESS
        );
        let bi0 = sys::VkDescriptorBufferInfo {
            buffer: out_buf,
            offset: 0,
            range: 64,
        };
        let bi1 = sys::VkDescriptorBufferInfo {
            buffer: in_buf,
            offset: 0,
            range: 64,
        };
        let writes = [
            sys::VkWriteDescriptorSet {
                sType: sys::VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                pNext: null(),
                dstSet: trad_sets[0],
                dstBinding: 0,
                dstArrayElement: 0,
                descriptorCount: 1,
                descriptorType: sys::VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                pImageInfo: null(),
                pBufferInfo: &bi0,
                pTexelBufferView: null(),
            },
            sys::VkWriteDescriptorSet {
                sType: sys::VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                pNext: null(),
                dstSet: trad_sets[1],
                dstBinding: 0,
                dstArrayElement: 0,
                descriptorCount: 1,
                descriptorType: sys::VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                pImageInfo: null(),
                pBufferInfo: &bi1,
                pTexelBufferView: null(),
            },
        ];
        unsafe {
            VrooomDriver::update_descriptor_sets(dev.device, 2, writes.as_ptr(), 0, null());
        }

        let mut cp = null_mut();
        let cp_ci = sys::VkCommandPoolCreateInfo {
            sType: sys::VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            pNext: null(),
            flags: sys::VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
            queueFamilyIndex: 0,
        };
        assert_eq!(
            unsafe { VrooomDriver::create_command_pool(dev.device, &cp_ci, null(), &mut cp) },
            sys::VK_SUCCESS
        );
        let mut cb = null_mut();
        let cb_ai = sys::VkCommandBufferAllocateInfo {
            sType: sys::VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            pNext: null(),
            commandPool: cp,
            level: sys::VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            commandBufferCount: 1,
        };
        assert_eq!(
            unsafe { VrooomDriver::allocate_command_buffers(dev.device, &cb_ai, &mut cb) },
            sys::VK_SUCCESS
        );
        let mut queue = null_mut();
        unsafe { VrooomDriver::get_device_queue(dev.device, 0, 0, &mut queue) };

        let begin_and_submit = |record: &dyn Fn(sys::VkCommandBuffer)| {
            let bi = sys::VkCommandBufferBeginInfo {
                sType: sys::VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                pNext: null(),
                flags: 0,
                pInheritanceInfo: null(),
            };
            assert_eq!(
                unsafe { VrooomDriver::begin_command_buffer(cb, &bi) },
                sys::VK_SUCCESS
            );
            record(cb);
            assert_eq!(
                unsafe { VrooomDriver::end_command_buffer(cb) },
                sys::VK_SUCCESS
            );
            let si = sys::VkSubmitInfo {
                sType: sys::VK_STRUCTURE_TYPE_SUBMIT_INFO,
                pNext: null(),
                waitSemaphoreCount: 0,
                pWaitSemaphores: null(),
                pWaitDstStageMask: null(),
                commandBufferCount: 1,
                pCommandBuffers: &cb,
                signalSemaphoreCount: 0,
                pSignalSemaphores: null(),
            };
            assert_eq!(
                unsafe { VrooomDriver::queue_submit(queue, 1, &si, null_mut()) },
                sys::VK_SUCCESS
            );
            assert_eq!(
                unsafe { VrooomDriver::queue_wait_idle(queue) },
                sys::VK_SUCCESS
            );
        };

        // Submit 1: fill all 256 compute ring slots with traditional dispatches (changing push
        // constants each iteration to mark `comp_state_dirty` so every slot 0..STATE_RING_CAP
        // is populated with `trad_sets`), then wrap onto slot 0 with a DB pipeline and
        // `push_desc_mask == 0` (set 1 unpushed!).
        begin_and_submit(&|cb| unsafe {
            VrooomDriver::cmd_bind_pipeline(cb, sys::VK_PIPELINE_BIND_POINT_COMPUTE, trad_pipe);
            VrooomDriver::cmd_bind_descriptor_sets(
                cb,
                sys::VK_PIPELINE_BIND_POINT_COMPUTE,
                trad_pl,
                0,
                2,
                trad_sets.as_ptr(),
                0,
                null(),
            );
            for i in 0..crate::device::STATE_RING_CAP {
                let pc = i as u32;
                VrooomDriver::cmd_push_constants(
                    cb,
                    trad_pl,
                    sys::VK_SHADER_STAGE_COMPUTE_BIT,
                    0,
                    4,
                    (&pc as *const u32).cast(),
                );
                VrooomDriver::cmd_dispatch(cb, 1, 1, 1);
            }
            let mb = sys::VkMemoryBarrier {
                sType: sys::VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                pNext: null(),
                srcAccessMask: sys::VK_ACCESS_SHADER_WRITE_BIT,
                dstAccessMask: sys::VK_ACCESS_SHADER_WRITE_BIT,
            };
            VrooomDriver::cmd_pipeline_barrier(
                cb,
                sys::VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                sys::VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                0,
                1,
                &mb,
                0,
                null(),
                0,
                null(),
            );
            let dbi = sys::VkDescriptorBufferBindingInfoEXT {
                sType: sys::VK_STRUCTURE_TYPE_DESCRIPTOR_BUFFER_BINDING_INFO_EXT,
                pNext: null(),
                address: db_addr_a,
                usage: sys::VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT,
            };
            let bidx = 0u32;
            let boff = 0u64;
            VrooomDriver::cmd_bind_pipeline(cb, sys::VK_PIPELINE_BIND_POINT_COMPUTE, db_pipe);
            VrooomDriver::cmd_bind_descriptor_buffers_ext(cb, 1, &dbi);
            VrooomDriver::cmd_set_descriptor_buffer_offsets_ext(
                cb,
                sys::VK_PIPELINE_BIND_POINT_COMPUTE,
                db_pl,
                0,
                1,
                &bidx,
                &boff,
            );
            VrooomDriver::cmd_dispatch(cb, 1, 1, 1);
        });
        let out_after_wrap = unsafe { core::slice::from_raw_parts(out_ptr as *const u32, 4) };
        // Unpushed set 1 must read 0 (not stale 0x1111..0x4444 from traditional slot 0!),
        // so out[lane] == 0 + 100 == 100.
        assert_eq!(out_after_wrap, &[100, 100, 100, 100]);

        // Submit 2: verify `vkCmdBindDescriptorBuffersEXT` invalidates previously set offsets!
        unsafe { core::slice::from_raw_parts_mut(out_ptr as *mut u32, 4).fill(0x7777) };
        begin_and_submit(&|cb| unsafe {
            let dbi_a = sys::VkDescriptorBufferBindingInfoEXT {
                sType: sys::VK_STRUCTURE_TYPE_DESCRIPTOR_BUFFER_BINDING_INFO_EXT,
                pNext: null(),
                address: db_addr_a,
                usage: sys::VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT,
            };
            let dbi_b = sys::VkDescriptorBufferBindingInfoEXT {
                sType: sys::VK_STRUCTURE_TYPE_DESCRIPTOR_BUFFER_BINDING_INFO_EXT,
                pNext: null(),
                address: db_addr_b,
                usage: sys::VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT,
            };
            let bidx = 0u32;
            let boff = 0u64;
            VrooomDriver::cmd_bind_pipeline(cb, sys::VK_PIPELINE_BIND_POINT_COMPUTE, db_pipe);
            VrooomDriver::cmd_bind_descriptor_buffers_ext(cb, 1, &dbi_a);
            VrooomDriver::cmd_set_descriptor_buffer_offsets_ext(
                cb,
                sys::VK_PIPELINE_BIND_POINT_COMPUTE,
                db_pl,
                0,
                1,
                &bidx,
                &boff,
            );
            // Re-binding descriptor buffers invalidates set 0's offset; subsequent dispatch
            // must NOT write to `out_buf` via stale `db_buf_a` offset!
            VrooomDriver::cmd_bind_descriptor_buffers_ext(cb, 1, &dbi_b);
            VrooomDriver::cmd_dispatch(cb, 1, 1, 1);
        });
        let out_after_rebind = unsafe { core::slice::from_raw_parts(out_ptr as *const u32, 4) };
        assert_eq!(out_after_rebind, &[0x7777, 0x7777, 0x7777, 0x7777]);

        unsafe {
            VrooomDriver::destroy_command_pool(dev.device, cp, null());
            VrooomDriver::destroy_descriptor_pool(dev.device, dp, null());
            VrooomDriver::destroy_pipeline(dev.device, trad_pipe, null());
            VrooomDriver::destroy_pipeline(dev.device, db_pipe, null());
            VrooomDriver::destroy_pipeline_layout(dev.device, trad_pl, null());
            VrooomDriver::destroy_pipeline_layout(dev.device, db_pl, null());
            VrooomDriver::destroy_descriptor_set_layout(dev.device, trad_dsl0, null());
            VrooomDriver::destroy_descriptor_set_layout(dev.device, trad_dsl1, null());
            VrooomDriver::destroy_descriptor_set_layout(dev.device, db_dsl0, null());
            VrooomDriver::destroy_descriptor_set_layout(dev.device, push_dsl1, null());
            VrooomDriver::destroy_shader_module(dev.device, sm, null());
            for (b, m) in [
                (in_buf, in_mem),
                (out_buf, out_mem),
                (db_buf_a, db_mem_a),
                (db_buf_b, db_mem_b),
            ] {
                VrooomDriver::destroy_buffer(dev.device, b, null());
                VrooomDriver::free_memory(dev.device, m, null());
            }
        }
    }

    #[cfg(feature = "hardened")]
    #[test]
    fn hardened_scrub_freed_memory_prunes_desc_buffer_ranges() {
        let dev = Device::new();
        let vdev = unsafe { &*(dev.device as *const VrooomDevice) };
        {
            let mut dbr = vdev.pools.desc_buffer_ranges.lock().unpoisoned();
            dbr.push((1, 0x1000_0000, 0x1000));
            dbr.push((2, 0x1000_0800, 0x2000));
            dbr.push((3, 0x2000_0000, 0x1000));
        }
        crate::entry::resources::scrub_freed_memory_range(vdev, 0x1000_0000, 0x1000, None);
        let dbr = vdev.pools.desc_buffer_ranges.lock().unpoisoned();
        assert_eq!(*dbr, vec![(3, 0x2000_0000, 0x1000)]);
    }
}
