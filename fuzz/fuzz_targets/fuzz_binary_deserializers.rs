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

#![no_main]

use libfuzzer_sys::fuzz_target;

struct RangeGuard {
    addr: u64,
    size: u64,
}

impl RangeGuard {
    fn register(addr: u64, size: u64) -> Self {
        vrooom_jit::register_device_memory_range(addr, size);
        vrooom_jit::register_as_range(addr, size);
        Self { addr, size }
    }
}

impl Drop for RangeGuard {
    fn drop(&mut self) {
        vrooom_jit::unregister_as_range(self.addr);
        vrooom_jit::unregister_device_memory_range(self.addr, self.size);
    }
}

fuzz_target!(|data: &[u8]| {
    if data.is_empty() || data.len() > 256 * 1024 {
        return;
    }

    // 1. VK_KHR_pipeline_binary compute + graphics deserializers (raw AND magic-prefixed so
    //    mutations immediately reach the post-header payload decoders without having to guess
    //    the 8-byte `VROOMBC*`/`VROOMBG*` signature first).
    vulkan_vrooom::fuzz_probes::probe_pipeline_binary(data);
    if data.len() >= 2 {
        let magic: &[u8; 8] = if (data[0] & 1) == 0 {
            vulkan_vrooom::fuzz_probes::PIPELINE_BINARY_MAGIC_COMPUTE
        } else {
            vulkan_vrooom::fuzz_probes::PIPELINE_BINARY_MAGIC_GRAPHICS
        };
        let mut prefixed = Vec::with_capacity(8 + data.len() - 1);
        prefixed.extend_from_slice(magic);
        prefixed.extend_from_slice(&data[1..]);
        vulkan_vrooom::fuzz_probes::probe_pipeline_binary(&prefixed);
    }

    // 1b. VK_EXT_multi_draw payload decoder + VK_EXT_inline_uniform_block layout support.
    vulkan_vrooom::fuzz_probes::probe_draw_multi_and_inline_ubo(data);

    // 2. Perfetto protobuf / IPC wire parsers.
    #[cfg(unix)]
    vulkan_vrooom::fuzz_probes::probe_perfetto_ipc(data);

    // 3. VK_KHR_acceleration_structure deserialization, compaction/serialization queries, and
    //    AABB header flag finalization with properly registered host-backed scratch buffers.
    //    Derive `dst_len` from a trailing byte outside the fixed 32-byte UUID header so
    //    inputs passing `is_version_compatible` exercise sub-header, truncated, and large sizes.
    let tail = data[data.len() - 1] as usize;
    let dst_len = if tail < 64 {
        tail + 1
    } else if tail < 192 {
        (tail - 63) * 64
    } else {
        ((tail - 191) * 512).min(32 * 1024)
    };
    let mut dst_buf = vec![0u8; dst_len];
    let dst_size = dst_buf.len() as u64;

    let mut src_buf = data.to_vec();
    let src_size = src_buf.len() as u64;

    let _src_guard = RangeGuard::register(src_buf.as_ptr() as u64, src_size);
    let _dst_guard = RangeGuard::register(dst_buf.as_mut_ptr() as u64, dst_size);

    unsafe {
        let _ = vrooom_jit::rt::query_compacted_size_bounded(src_buf.as_ptr(), src_size);
        let _ = vrooom_jit::rt::query_serialization_size_bounded(src_buf.as_ptr(), src_size);
        let _ =
            vrooom_jit::rt::query_serialization_blas_pointers_bounded(src_buf.as_ptr(), src_size);
        vrooom_jit::rt::finalize_as_aabb_flag(src_buf.as_mut_ptr(), src_size);
        vrooom_jit::rt::deserialize_as_ext(src_buf.as_ptr(), dst_buf.as_mut_ptr(), dst_size, false);
        let _ = vrooom_jit::rt::query_compacted_size_bounded(dst_buf.as_ptr(), dst_size);
        vrooom_jit::rt::finalize_as_aabb_flag(dst_buf.as_mut_ptr(), dst_size);
    }
});
