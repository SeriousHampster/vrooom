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

//! Shared multi-buffered Cranelift JIT memory arena, SHA-256 content-hash
//! deduplication caches, and pinned native `TargetIsa` builder.
//!
//! Replaces per-module `SystemMemoryProvider` allocations (which leaked `mmap`
//! regions forever because `JITModule::drop` forgets mappings unless
//! `free_memory()` is called) with:
//!
//! 1. **Segregated Shared Slabs (`Executable`, `ReadOnly`, `Writable`)**:
//!    Large `PROT_NONE` anonymous mappings (default 4 MiB code / 1 MiB data)
//!    carved into per-compilation page-aligned runs. Concurrent compilers grab
//!    disjoint page runs (`PROT_READ | PROT_WRITE`) and flip only their own
//!    pages to `PROT_READ | PROT_EXEC` (or `PROT_READ`) on `finalize()`, so
//!    strict W^X holds at all times and Linux auto-merges contiguous `RX` runs
//!    into a single VMA per slab.
//! 2. **Multi-Buffered Slab Rotation & Refcount/Epoch Reclamation**:
//!    Each compiled shader or sampler helper holds a [`JitCodeLease`] carrying
//!    `Arc<ArenaSlab>` ownership and a live allocation count. When a retired
//!    slab's `live_allocs` drops to `0`, its physical pages are released with
//!    `madvise(MADV_DONTNEED)` + `mprotect(PROT_NONE)` and either recycled into
//!    a double-buffered standby ring (`MAX_STANDBY_SLABS = 2`) for zero-`mmap`
//!    reuse or `munmap`ped back to the OS. Every slab unmaps cleanly on device
//!    destruction.
//! 3. **Content-Addressed Caching (SHA-256)**:
//!    Shaders are deduplicated across `VkShaderModule`s and pipelines by the
//!    256-bit SHA-256 hash of `(stage, isa_flags, entry_point, spirv_words,
//!    spec_overrides, binding_remap)`, and JIT sampler helpers share the same
//!    arena keyed by image/sampler state hash.

use core::ffi::c_void;
use core::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::collections::{HashMap, VecDeque};
use std::io;
use std::sync::{Arc, Mutex, OnceLock, Weak};

use cranelift_codegen::isa::OwnedTargetIsa;
use cranelift_codegen::settings::{self, Configurable};
use cranelift_jit::{BranchProtection, JITMemoryKind, JITMemoryProvider};
use cranelift_module::{ModuleError, ModuleResult};

use crate::compiler::{
    CompileError, CompiledComputeShader, CompiledFragmentShader, CompiledGeometryShader,
    CompiledVertexShader,
};

/// Default virtual size of an `Executable` JIT code slab (4 MiB).
pub const DEFAULT_EXEC_SLAB_BYTES: usize = 4 * 1024 * 1024;
/// Default virtual size of a `ReadOnly` / `Writable` JIT data slab (1 MiB).
pub const DEFAULT_DATA_SLAB_BYTES: usize = 1024 * 1024;
/// Number of recycled standby slabs retained per kind (double-buffered hot reuse).
pub const MAX_STANDBY_SLABS: usize = 2;
/// Maximum strong-referenced hot shaders kept in the arena's LRU per stage.
const MAX_HOT_SHADERS_PER_STAGE: usize = 64;

// ============================================================================
// Pure-Rust FIPS 180-4 SHA-256 (zero external crate dependencies)
// ============================================================================

/// Incremental FIPS 180-4 SHA-256 hasher used for SPIR-V content hashing,
/// sampler state hashing, and `VK_KHR_pipeline_binary` cache keys.
#[derive(Clone)]
pub struct Sha256 {
    state: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_bytes: u64,
}

impl Sha256 {
    const H0: [u32; 8] = [
        0x6a09_e667,
        0xbb67_ae85,
        0x3c6e_f372,
        0xa54f_f53a,
        0x510e_527f,
        0x9b05_688c,
        0x1f83_d9ab,
        0x5be0_cd19,
    ];

    const K: [u32; 64] = [
        0x428a_2f98,
        0x7137_4491,
        0xb5c0_fbcf,
        0xe9b5_dba5,
        0x3956_c25b,
        0x59f1_11f1,
        0x923f_82a4,
        0xab1c_5ed5,
        0xd807_aa98,
        0x1283_5b01,
        0x2431_85be,
        0x550c_7dc3,
        0x72be_5d74,
        0x80de_b1fe,
        0x9bdc_06a7,
        0xc19b_f174,
        0xe49b_69c1,
        0xefbe_4786,
        0x0fc1_9dc6,
        0x240c_a1cc,
        0x2de9_2c6f,
        0x4a74_84aa,
        0x5cb0_a9dc,
        0x76f9_88da,
        0x983e_5152,
        0xa831_c66d,
        0xb003_27c8,
        0xbf59_7fc7,
        0xc6e0_0bf3,
        0xd5a7_9147,
        0x06ca_6351,
        0x1429_2967,
        0x27b7_0a85,
        0x2e1b_2138,
        0x4d2c_6dfc,
        0x5338_0d13,
        0x650a_7354,
        0x766a_0abb,
        0x81c2_c92e,
        0x9272_2c85,
        0xa2bf_e8a1,
        0xa81a_664b,
        0xc24b_8b70,
        0xc76c_51a3,
        0xd192_e819,
        0xd699_0624,
        0xf40e_3585,
        0x106a_a070,
        0x19a4_c116,
        0x1e37_6c08,
        0x2748_774c,
        0x34b0_bcb5,
        0x391c_0cb3,
        0x4ed8_aa4a,
        0x5b9c_ca4f,
        0x682e_6ff3,
        0x748f_82ee,
        0x78a5_636f,
        0x84c8_7814,
        0x8cc7_0208,
        0x90be_fffa,
        0xa450_6ceb,
        0xbef9_a3f7,
        0xc671_78f2,
    ];

    #[inline]
    pub fn new() -> Self {
        Self {
            state: Self::H0,
            buf: [0u8; 64],
            buf_len: 0,
            total_bytes: 0,
        }
    }

    #[inline]
    fn compress(state: &mut [u32; 8], block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            let j = i * 4;
            w[i] = u32::from_be_bytes([block[j], block[j + 1], block[j + 2], block[j + 3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(Self::K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        state[0] = state[0].wrapping_add(a);
        state[1] = state[1].wrapping_add(b);
        state[2] = state[2].wrapping_add(c);
        state[3] = state[3].wrapping_add(d);
        state[4] = state[4].wrapping_add(e);
        state[5] = state[5].wrapping_add(f);
        state[6] = state[6].wrapping_add(g);
        state[7] = state[7].wrapping_add(h);
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.total_bytes = self.total_bytes.wrapping_add(data.len() as u64);
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let block = self.buf;
                Self::compress(&mut self.state, &block);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            let block: &[u8; 64] = data[..64].try_into().unwrap();
            Self::compress(&mut self.state, block);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    #[inline]
    pub fn update_u8(&mut self, v: u8) {
        self.update(&[v]);
    }

    #[inline]
    pub fn update_u32(&mut self, v: u32) {
        self.update(&v.to_le_bytes());
    }

    #[inline]
    pub fn update_u64(&mut self, v: u64) {
        self.update(&v.to_le_bytes());
    }

    pub fn finalize(mut self) -> [u8; 32] {
        let total_bits = self.total_bytes.wrapping_mul(8);
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            for b in &mut self.buf[self.buf_len..64] {
                *b = 0;
            }
            let block = self.buf;
            Self::compress(&mut self.state, &block);
            self.buf_len = 0;
        }
        for b in &mut self.buf[self.buf_len..56] {
            *b = 0;
        }
        self.buf[56..64].copy_from_slice(&total_bits.to_be_bytes());
        let block = self.buf;
        Self::compress(&mut self.state, &block);

        let mut out = [0u8; 32];
        for (i, &w) in self.state.iter().enumerate() {
            out[i * 4..(i + 1) * 4].copy_from_slice(&w.to_be_bytes());
        }
        out
    }
}

impl Default for Sha256 {
    fn default() -> Self {
        Self::new()
    }
}

/// Compute a domain-separated 256-bit SHA-256 digest.
pub fn sha256_tagged(tag: &[u8], payload: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update_u32(tag.len() as u32);
    h.update(tag);
    h.update(payload);
    h.finalize()
}

/// Compute a 256-bit content hash for a compiled shader stage (tagged by SPIR-V words,
/// entry point, specialization constants, binding remaps, and host/compile config).
pub fn hash_shader_content(
    stage_tag: u8,
    spirv_words: &[u32],
    entry_point_name: &str,
    spec_overrides: &HashMap<u32, u64>,
    binding_remap: &[(u32, u32, u32)],
) -> [u8; 32] {
    hash_shader_content_with_subgroup_size(
        stage_tag,
        spirv_words,
        entry_point_name,
        spec_overrides,
        binding_remap,
        4,
    )
}

pub fn hash_shader_content_with_subgroup_size(
    stage_tag: u8,
    spirv_words: &[u32],
    entry_point_name: &str,
    spec_overrides: &HashMap<u32, u64>,
    binding_remap: &[(u32, u32, u32)],
    subgroup_size: u32,
) -> [u8; 32] {
    hash_shader_content_with_subgroup_size_and_db(
        stage_tag,
        spirv_words,
        entry_point_name,
        spec_overrides,
        binding_remap,
        subgroup_size,
        None,
    )
}

pub fn hash_shader_content_with_subgroup_size_and_db(
    stage_tag: u8,
    spirv_words: &[u32],
    entry_point_name: &str,
    spec_overrides: &HashMap<u32, u64>,
    binding_remap: &[(u32, u32, u32)],
    subgroup_size: u32,
    db_layout: Option<&crate::runtime::DbPipelineLayoutDesc>,
) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"VROOOM-SHADER-SHA256-V2");
    h.update_u8(stage_tag);
    h.update_u32(subgroup_size);
    h.update_u8(u8::from(cfg!(feature = "workload-hist")));
    h.update_u8(u8::from(verify_ir_enabled()));
    h.update_u8(u8::from(fast_f16_enabled()));
    h.update_u32(entry_point_name.len() as u32);
    h.update(entry_point_name.as_bytes());
    h.update_u32(spirv_words.len() as u32);
    // Hash SPIR-V words in chunks to avoid per-word call overhead.
    for chunk in spirv_words.chunks(16) {
        let mut bytes = [0u8; 64];
        for (i, &w) in chunk.iter().enumerate() {
            bytes[i * 4..(i + 1) * 4].copy_from_slice(&w.to_le_bytes());
        }
        h.update(&bytes[..chunk.len() * 4]);
    }
    let mut sorted_spec: Vec<(u32, u64)> = spec_overrides.iter().map(|(&k, &v)| (k, v)).collect();
    sorted_spec.sort_unstable();
    h.update_u32(sorted_spec.len() as u32);
    for (k, v) in sorted_spec {
        h.update_u32(k);
        h.update_u64(v);
    }
    h.update_u32(binding_remap.len() as u32);
    for &(s, b, d) in binding_remap {
        h.update_u32(s);
        h.update_u32(b);
        h.update_u32(d);
    }
    if let Some(db) = db_layout {
        h.update(b"VROOOM-DB-LAYOUT-V1");
        for set_opt in &db.sets {
            match set_opt {
                None => h.update_u8(0),
                Some(set) => {
                    h.update_u8(1);
                    h.update_u8(u8::from(set.is_push_descriptor));
                    h.update_u8(u8::from(set.is_embedded_samplers));
                    h.update_u32(set.bindings.len() as u32);
                    for b in &set.bindings {
                        h.update_u32(b.vk_binding);
                        h.update_u64(b.byte_offset);
                        h.update_u32(b.stride);
                        h.update_u32(b.count);
                        let flags = u8::from(b.is_inline_ubo)
                            | (u8::from(b.is_combined) << 1)
                            | (u8::from(b.is_accel_struct) << 2)
                            | (u8::from(b.has_imm_samplers) << 3);
                        h.update_u8(flags);
                        h.update_u32(b.imm_sampler_base);
                    }
                }
            }
        }
    }
    h.finalize()
}

// ============================================================================
// Cached Compile Environment & Pinned Native TargetIsa
// ============================================================================

#[inline]
pub fn verify_ir_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        cfg!(debug_assertions) || std::env::var("VROOOM_VERIFY_IR").ok().as_deref() == Some("1")
    })
}

#[inline]
pub fn dump_clif_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VROOOM_DUMP_CLIF").ok().as_deref() == Some("1"))
}

#[inline]
pub fn dump_asm_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VROOOM_DUMP_ASM").ok().as_deref() == Some("1"))
}

#[inline]
pub fn compile_profile_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VROOOM_COMPILE_PROFILE").ok().as_deref() == Some("1"))
}

#[inline]
pub fn fast_f16_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VROOOM_FAST_F16").ok().as_deref() == Some("1"))
}

/// Build and cache a pinned native `OwnedTargetIsa` for the given optimization level.
///
/// - Unconditionally sets `use_colocated_libcalls = "false"` (required on both x86-64
///   and AArch64 when JIT code slabs live >2 GiB away from runtime symbols under ASLR).
/// - Sets `is_pic = "true"` on x86-64 (matching `cranelift-jit`'s `JITBuilder::with_flags`,
///   allowing GOT-relative relocation relaxation for >2 GiB symbol distances) and `"false"`
///   on other targets.
/// - Pins the ISA once per process so heterogeneous CPUs / multiple threads never build
///   inconsistent ISAs or re-probe CPUID/auxval on every shader.
pub fn cached_native_isa(opt_level: &str) -> Result<OwnedTargetIsa, CompileError> {
    fn build(opt: &str) -> Result<OwnedTargetIsa, String> {
        let mut flag_builder = settings::builder();
        flag_builder
            .set("opt_level", opt)
            .map_err(|e| e.to_string())?;
        flag_builder
            .set("regalloc_algorithm", "backtracking")
            .map_err(|e| e.to_string())?;
        // Match cranelift-jit's own JITBuilder::with_flags: x86-64 uses PIC + GOT
        // relaxation so code slabs >2 GiB away from host symbols never overflow rel32.
        let is_pic = if cfg!(target_arch = "x86_64") {
            "true"
        } else {
            "false"
        };
        flag_builder
            .set("is_pic", is_pic)
            .map_err(|e| e.to_string())?;
        flag_builder
            .set("use_colocated_libcalls", "false")
            .map_err(|e| e.to_string())?;
        // Defense in depth for large JIT frames: probe each guard-page sized stack step
        // before moving rsp past it. Inline strategy needs no external symbol.
        flag_builder
            .set("enable_probestack", "true")
            .map_err(|e| e.to_string())?;
        flag_builder
            .set("probestack_strategy", "inline")
            .map_err(|e| e.to_string())?;
        // VROOOM never unwinds across JIT shader frames (all runtime helpers are `extern "C"`),
        // so disabling unwind metadata cuts compile work and rodata footprint on x86-64/AArch64.
        flag_builder
            .set("unwind_info", "false")
            .map_err(|e| e.to_string())?;
        if !verify_ir_enabled() {
            flag_builder
                .set("enable_verifier", "false")
                .map_err(|e| e.to_string())?;
        }
        let isa_builder =
            cranelift_native::builder().map_err(|e| format!("native isa error: {e}"))?;
        isa_builder
            .finish(settings::Flags::new(flag_builder))
            .map_err(|e| e.to_string())
    }

    match opt_level {
        "speed" => {
            static ISA_SPEED: OnceLock<Result<OwnedTargetIsa, String>> = OnceLock::new();
            ISA_SPEED
                .get_or_init(|| build("speed"))
                .clone()
                .map_err(CompileError::Cranelift)
        }
        "none" => {
            static ISA_NONE: OnceLock<Result<OwnedTargetIsa, String>> = OnceLock::new();
            ISA_NONE
                .get_or_init(|| build("none"))
                .clone()
                .map_err(CompileError::Cranelift)
        }
        other => build(other).map_err(CompileError::Cranelift),
    }
}

// ============================================================================
// OS Page, W^X Protection & Instruction Cache Coherence Helpers
// ============================================================================

#[inline]
pub fn host_page_size() -> usize {
    static PS: OnceLock<usize> = OnceLock::new();
    *PS.get_or_init(|| {
        let p = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        if p > 0 && (p as usize).is_power_of_two() {
            p as usize
        } else {
            4096
        }
    })
}

#[inline]
fn align_up(val: usize, align: usize) -> Option<usize> {
    debug_assert!(align.is_power_of_two());
    let mask = align - 1;
    val.checked_add(mask).map(|v| v & !mask)
}

#[cfg(target_arch = "aarch64")]
fn aarch64_clear_icache(ptr: *const u8, len: usize) {
    if len == 0 {
        return;
    }
    let ctr: u64;
    unsafe {
        core::arch::asm!("mrs {}, ctr_el0", out(reg) ctr, options(nomem, nostack, preserves_flags));
    }
    // CTR_EL0.DminLine = bits [19:16], IminLine = bits [3:0] (log2 of words -> 4 << n bytes).
    let dline = (4usize << ((ctr >> 16) & 0xF)).max(16);
    let iline = (4usize << (ctr & 0xF)).max(16);
    let start = ptr as usize;
    let end = start.saturating_add(len);

    // 1. Clean D-cache to Point of Unification (PoU).
    let mut addr = start & !(dline - 1);
    while addr < end {
        unsafe {
            core::arch::asm!("dc cvau, {}", in(reg) addr, options(nostack, preserves_flags));
        }
        addr += dline;
    }
    unsafe {
        core::arch::asm!("dsb ish", options(nostack, preserves_flags));
    }

    // 2. Invalidate I-cache to Point of Unification (PoU).
    let mut iaddr = start & !(iline - 1);
    while iaddr < end {
        unsafe {
            core::arch::asm!("ic ivau, {}", in(reg) iaddr, options(nostack, preserves_flags));
        }
        iaddr += iline;
    }
    unsafe {
        core::arch::asm!("dsb ish", options(nostack, preserves_flags));
        core::arch::asm!("isb", options(nostack, preserves_flags));
    }
}

#[inline]
fn clear_icache(_ptr: *const u8, _len: usize) {
    #[cfg(target_arch = "aarch64")]
    aarch64_clear_icache(_ptr, _len);
}

#[inline]
fn pipeline_flush_mt() {
    #[cfg(all(
        target_arch = "aarch64",
        any(target_os = "linux", target_os = "android")
    ))]
    {
        const MEMBARRIER_CMD_GLOBAL: libc::c_int = 1;
        const MEMBARRIER_CMD_PRIVATE_EXPEDITED_SYNC_CORE: libc::c_int = 32;
        const MEMBARRIER_CMD_REGISTER_PRIVATE_EXPEDITED_SYNC_CORE: libc::c_int = 64;
        unsafe {
            let r = libc::syscall(
                libc::SYS_membarrier,
                MEMBARRIER_CMD_PRIVATE_EXPEDITED_SYNC_CORE,
                0 as libc::c_int,
            );
            if r != 0 {
                let err = io::Error::last_os_error().raw_os_error().unwrap_or(0);
                if err == libc::EPERM {
                    let _ = libc::syscall(
                        libc::SYS_membarrier,
                        MEMBARRIER_CMD_REGISTER_PRIVATE_EXPEDITED_SYNC_CORE,
                        0 as libc::c_int,
                    );
                    let _ = libc::syscall(
                        libc::SYS_membarrier,
                        MEMBARRIER_CMD_PRIVATE_EXPEDITED_SYNC_CORE,
                        0 as libc::c_int,
                    );
                } else if err == libc::EINVAL {
                    let _ = libc::syscall(
                        libc::SYS_membarrier,
                        MEMBARRIER_CMD_GLOBAL,
                        0 as libc::c_int,
                    );
                }
            }
        }
    }
}

fn mprotect_region(ptr: *mut u8, len: usize, prot: libc::c_int) -> io::Result<()> {
    if len == 0 {
        return Ok(());
    }
    let rc = unsafe { libc::mprotect(ptr as *mut c_void, len, prot) };
    if rc == 0 {
        Ok(())
    } else {
        Err(io::Error::last_os_error())
    }
}

// ============================================================================
// Shared Multi-Buffered JIT Arena Pool
// ============================================================================

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
enum SlabKind {
    Executable = 0,
    ReadOnly = 1,
    Writable = 2,
}

impl SlabKind {
    #[inline]
    fn from_jit_kind(k: JITMemoryKind) -> Self {
        match k {
            JITMemoryKind::Executable => Self::Executable,
            JITMemoryKind::ReadOnly => Self::ReadOnly,
            JITMemoryKind::Writable => Self::Writable,
        }
    }

    #[inline]
    fn index(self) -> usize {
        self as usize
    }
}

struct ArenaSlab {
    base: *mut u8,
    cap: usize,
    kind: SlabKind,
    #[allow(dead_code)]
    generation: u64,
    /// Number of active reservations + finalized `JitCodeLease`s referencing this slab.
    /// When a retired slab's `live_allocs` reaches `0`, its pages can be safely recycled
    /// (via `MADV_DONTNEED` + `PROT_NONE`) or `munmap`ped.
    live_allocs: AtomicUsize,
}

unsafe impl Send for ArenaSlab {}
unsafe impl Sync for ArenaSlab {}

impl ArenaSlab {
    fn map_new(cap: usize, kind: SlabKind, generation: u64) -> io::Result<Arc<Self>> {
        let ps = host_page_size();
        let aligned_cap = align_up(cap.max(ps), ps)
            .ok_or_else(|| io::Error::new(io::ErrorKind::OutOfMemory, "JIT slab size overflow"))?;
        let ptr = unsafe {
            libc::mmap(
                core::ptr::null_mut(),
                aligned_cap,
                libc::PROT_NONE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if ptr == libc::MAP_FAILED || ptr.is_null() {
            return Err(io::Error::new(
                io::ErrorKind::OutOfMemory,
                format!(
                    "JIT arena mmap({aligned_cap} B) failed: {}",
                    io::Error::last_os_error()
                ),
            ));
        }
        Ok(Arc::new(Self {
            base: ptr as *mut u8,
            cap: aligned_cap,
            kind,
            generation,
            live_allocs: AtomicUsize::new(0),
        }))
    }

    /// Release physical RSS and reset protection to `PROT_NONE` for standby reuse.
    /// Caller must guarantee `live_allocs == 0` and no active threads reference this slab.
    fn reset_for_standby(&self) -> bool {
        debug_assert_eq!(self.live_allocs.load(Ordering::Acquire), 0);
        unsafe {
            let _ = libc::madvise(self.base as *mut c_void, self.cap, libc::MADV_DONTNEED);
        }
        mprotect_region(self.base, self.cap, libc::PROT_NONE).is_ok()
    }
}

impl Drop for ArenaSlab {
    fn drop(&mut self) {
        if !self.base.is_null() && self.cap > 0 {
            unsafe {
                libc::munmap(self.base as *mut c_void, self.cap);
            }
            self.base = core::ptr::null_mut();
        }
    }
}

struct ActiveSlab {
    slab: Arc<ArenaSlab>,
    cursor: usize,
}

struct KindArenaState {
    default_slab_bytes: usize,
    active: Option<ActiveSlab>,
    retired: Vec<Arc<ArenaSlab>>,
    /// Double/multi-buffered recycled `PROT_NONE` slabs ready for instant zero-`mmap` reuse.
    standby: VecDeque<Arc<ArenaSlab>>,
    next_gen: u64,
    total_reclaimed: u64,
    total_unmapped: u64,
}

impl KindArenaState {
    fn new(default_slab_bytes: usize) -> Self {
        Self {
            default_slab_bytes,
            active: None,
            retired: Vec::new(),
            standby: VecDeque::with_capacity(MAX_STANDBY_SLABS),
            next_gen: 1,
            total_reclaimed: 0,
            total_unmapped: 0,
        }
    }

    /// Reclaim any retired slabs whose `live_allocs == 0` into `standby` (up to
    /// `MAX_STANDBY_SLABS`) or drop them (`munmap`). Also resets an empty active slab.
    fn reclaim_dead_slabs(&mut self) -> usize {
        let mut reclaimed = 0usize;
        let mut i = 0;
        while i < self.retired.len() {
            if self.retired[i].live_allocs.load(Ordering::Acquire) == 0 {
                let slab = self.retired.swap_remove(i);
                reclaimed += 1;
                self.total_reclaimed += 1;
                if slab.cap == self.default_slab_bytes
                    && self.standby.len() < MAX_STANDBY_SLABS
                    && slab.reset_for_standby()
                {
                    self.standby.push_back(slab);
                } else {
                    self.total_unmapped += 1;
                    drop(slab);
                }
            } else {
                i += 1;
            }
        }
        // If the active slab has advanced its cursor but ALL allocations in it have already
        // been freed, reset its cursor in-place (releasing RSS) so single-slab churn never leaks.
        if let Some(ref mut act) = self.active {
            if act.cursor > 0 && act.slab.live_allocs.load(Ordering::Acquire) == 0 {
                if act.slab.reset_for_standby() {
                    act.cursor = 0;
                    reclaimed += 1;
                    self.total_reclaimed += 1;
                }
            }
        }
        reclaimed
    }

    /// Force-retire the current active slab (if non-empty) so subsequent allocations roll
    /// into a standby/fresh buffer, enabling the previous generation to drain and reclaim.
    fn rotate_active(&mut self) {
        if let Some(act) = self.active.take() {
            if act.cursor == 0 && act.slab.live_allocs.load(Ordering::Acquire) == 0 {
                self.active = Some(act);
            } else if act.slab.live_allocs.load(Ordering::Acquire) == 0
                && act.slab.cap == self.default_slab_bytes
                && self.standby.len() < MAX_STANDBY_SLABS
                && act.slab.reset_for_standby()
            {
                self.total_reclaimed += 1;
                self.standby.push_back(act.slab);
            } else {
                self.retired.push(act.slab);
            }
        }
        self.reclaim_dead_slabs();
    }

    fn acquire_fresh_slab(
        &mut self,
        min_bytes: usize,
        kind: SlabKind,
    ) -> io::Result<Arc<ArenaSlab>> {
        self.reclaim_dead_slabs();
        if min_bytes <= self.default_slab_bytes {
            if let Some(slab) = self.standby.pop_front() {
                return Ok(slab);
            }
            let gen = self.next_gen;
            self.next_gen += 1;
            ArenaSlab::map_new(self.default_slab_bytes, kind, gen)
        } else {
            // Oversized shader/data blob gets its own dedicated slab and goes straight to retired.
            let gen = self.next_gen;
            self.next_gen += 1;
            ArenaSlab::map_new(min_bytes, kind, gen)
        }
    }

    /// Reserve a page-aligned writable run `[ptr, ptr + run_len)` and increment the slab's
    /// `live_allocs` before returning.
    fn reserve_pages(
        &mut self,
        kind: SlabKind,
        min_bytes: usize,
    ) -> io::Result<(Arc<ArenaSlab>, *mut u8, usize)> {
        let ps = host_page_size();
        let run_len = align_up(min_bytes.max(ps), ps)
            .ok_or_else(|| io::Error::new(io::ErrorKind::OutOfMemory, "JIT run size overflow"))?;

        // Oversized allocation (> default_slab_bytes): dedicated slab so we don't waste active.
        if run_len > self.default_slab_bytes {
            let slab = self.acquire_fresh_slab(run_len, kind)?;
            mprotect_region(slab.base, run_len, libc::PROT_READ | libc::PROT_WRITE)?;
            slab.live_allocs.fetch_add(1, Ordering::AcqRel);
            let ptr = slab.base;
            self.retired.push(Arc::clone(&slab));
            return Ok((slab, ptr, run_len));
        }

        // Reclaim dead retired slabs (and reset empty active slab) before checking space.
        self.reclaim_dead_slabs();

        let fits_active = self
            .active
            .as_ref()
            .is_some_and(|act| act.cursor + run_len <= act.slab.cap);
        if !fits_active {
            if let Some(old) = self.active.take() {
                self.retired.push(old.slab);
            }
            let fresh = self.acquire_fresh_slab(run_len, kind)?;
            self.active = Some(ActiveSlab {
                slab: fresh,
                cursor: 0,
            });
        }

        let act = self.active.as_mut().unwrap();
        let offset = act.cursor;
        let ptr = unsafe { act.slab.base.add(offset) };
        mprotect_region(ptr, run_len, libc::PROT_READ | libc::PROT_WRITE)?;
        act.cursor = offset + run_len;
        act.slab.live_allocs.fetch_add(1, Ordering::AcqRel);
        Ok((Arc::clone(&act.slab), ptr, run_len))
    }
}

/// Snapshot of live JIT arena memory & cache metrics (for diagnostics and regression tests).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct JitArenaStats {
    pub active_slabs: usize,
    pub retired_slabs: usize,
    pub standby_slabs: usize,
    pub total_mapped_bytes: usize,
    pub exec_allocated_bytes: usize,
    pub rodata_allocated_bytes: usize,
    pub writable_allocated_bytes: usize,
    pub total_live_allocs: usize,
    pub total_reclaimed_slabs: u64,
    pub total_unmapped_slabs: u64,
    pub shader_cache_hits: u64,
    pub shader_cache_misses: u64,
}

struct StageShaderCache<T> {
    by_hash: HashMap<[u8; 32], Weak<T>>,
    hot_lru: VecDeque<Arc<T>>,
}

impl<T> Default for StageShaderCache<T> {
    fn default() -> Self {
        Self {
            by_hash: HashMap::new(),
            hot_lru: VecDeque::with_capacity(MAX_HOT_SHADERS_PER_STAGE),
        }
    }
}

impl<T> StageShaderCache<T> {
    fn get(&self, hash: &[u8; 32]) -> Option<Arc<T>> {
        self.by_hash.get(hash).and_then(Weak::upgrade)
    }

    fn insert(&mut self, hash: [u8; 32], shader: &Arc<T>) {
        if self.by_hash.len() > 512 {
            self.by_hash.retain(|_, w| w.strong_count() > 0);
        }
        self.by_hash.insert(hash, Arc::downgrade(shader));
        if self.hot_lru.len() >= MAX_HOT_SHADERS_PER_STAGE {
            self.hot_lru.pop_front();
        }
        self.hot_lru.push_back(Arc::clone(shader));
    }

    fn clear_hot(&mut self) {
        self.hot_lru.clear();
        self.by_hash.retain(|_, w| w.strong_count() > 0);
    }
}

/// Ownership token held by every compiled shader and JIT sampler helper.
/// Keeps every backing `ArenaSlab` alive while machine code pointers exist, and
/// automatically decrements `live_allocs` and reclaims dead retired slabs on `Drop`.
pub struct JitCodeLease {
    pool: Arc<JitArenaPool>,
    slabs: Vec<Arc<ArenaSlab>>,
}

unsafe impl Send for JitCodeLease {}
unsafe impl Sync for JitCodeLease {}

impl JitCodeLease {
    /// Empty lease for Rust-SIMD helpers that do not allocate JIT pages.
    pub fn empty(pool: Arc<JitArenaPool>) -> Self {
        Self {
            pool,
            slabs: Vec::new(),
        }
    }

    #[inline]
    pub fn slab_count(&self) -> usize {
        self.slabs.len()
    }
}

impl Drop for JitCodeLease {
    fn drop(&mut self) {
        let mut any_zero = [false; 3];
        for slab in self.slabs.drain(..) {
            let prev = slab.live_allocs.fetch_sub(1, Ordering::AcqRel);
            if prev == 1 {
                any_zero[slab.kind.index()] = true;
            }
        }
        for (idx, hit_zero) in any_zero.into_iter().enumerate() {
            if hit_zero {
                if let Ok(mut st) = self.pool.kinds[idx].try_lock() {
                    st.reclaim_dead_slabs();
                }
            }
        }
    }
}

/// Shared per-device multi-buffered Cranelift JIT memory arena + SHA-256 shader cache.
pub struct JitArenaPool {
    kinds: [Mutex<KindArenaState>; 3],
    compute_cache: Mutex<StageShaderCache<CompiledComputeShader>>,
    vertex_cache: Mutex<StageShaderCache<CompiledVertexShader>>,
    geometry_cache: Mutex<StageShaderCache<CompiledGeometryShader>>,
    fragment_cache: Mutex<StageShaderCache<CompiledFragmentShader>>,
    /// Double-buffered epoch retirement bins for leases evicted while workers may still
    /// execute raw function pointers from the previous generation.
    retire_bins: Mutex<[Vec<JitCodeLease>; 2]>,
    retire_epoch: AtomicU64,
    allocated_bytes: [AtomicUsize; 3],
    shader_cache_hits: AtomicU64,
    shader_cache_misses: AtomicU64,
}

impl JitArenaPool {
    pub fn new() -> Arc<Self> {
        Self::with_slab_sizes(DEFAULT_EXEC_SLAB_BYTES, DEFAULT_DATA_SLAB_BYTES)
    }

    pub fn with_slab_sizes(exec_slab_bytes: usize, data_slab_bytes: usize) -> Arc<Self> {
        let ps = host_page_size();
        let exec_sz = align_up(exec_slab_bytes.max(ps), ps).unwrap_or(DEFAULT_EXEC_SLAB_BYTES);
        let data_sz = align_up(data_slab_bytes.max(ps), ps).unwrap_or(DEFAULT_DATA_SLAB_BYTES);
        Arc::new(Self {
            kinds: [
                Mutex::new(KindArenaState::new(exec_sz)),
                Mutex::new(KindArenaState::new(data_sz)),
                Mutex::new(KindArenaState::new(data_sz)),
            ],
            compute_cache: Mutex::new(StageShaderCache::default()),
            vertex_cache: Mutex::new(StageShaderCache::default()),
            geometry_cache: Mutex::new(StageShaderCache::default()),
            fragment_cache: Mutex::new(StageShaderCache::default()),
            retire_bins: Mutex::new([Vec::new(), Vec::new()]),
            retire_epoch: AtomicU64::new(0),
            allocated_bytes: [
                AtomicUsize::new(0),
                AtomicUsize::new(0),
                AtomicUsize::new(0),
            ],
            shader_cache_hits: AtomicU64::new(0),
            shader_cache_misses: AtomicU64::new(0),
        })
    }

    /// Process-wide fallback arena for standalone unit tests that don't construct a `VkDevice`.
    pub fn default_global() -> &'static Arc<JitArenaPool> {
        static GLOBAL: OnceLock<Arc<JitArenaPool>> = OnceLock::new();
        GLOBAL.get_or_init(JitArenaPool::new)
    }

    /// Create a fresh `JITMemoryProvider` bound to this shared arena plus a receiver slot
    /// that receives the finalized [`JitCodeLease`] once `JITModule::finalize_definitions()`
    /// completes.
    pub fn make_provider(
        self: &Arc<Self>,
    ) -> (Box<dyn JITMemoryProvider + Send>, JitLeaseReceiver) {
        let slot = Arc::new(Mutex::new(None));
        let provider = JitArenaProvider {
            pool: Arc::clone(self),
            runs: [Vec::new(), Vec::new(), Vec::new()],
            finalized_lease_slot: Arc::clone(&slot),
            handed_off: false,
        };
        (Box::new(provider), JitLeaseReceiver { slot })
    }

    /// Rotate active slabs to retired so empty/draining generations can recycle into the
    /// double-buffered standby pool, and reclaim all zero-refcount retired slabs.
    pub fn rotate_and_reclaim(&self) -> usize {
        let mut total = 0;
        for m in &self.kinds {
            if let Ok(mut st) = m.lock() {
                st.rotate_active();
                total += st.reclaim_dead_slabs();
            }
        }
        total
    }

    /// Reclaim any retired slabs with `live_allocs == 0` without forcing active rotation.
    pub fn reclaim_retired(&self) -> usize {
        let mut total = 0;
        for m in &self.kinds {
            if let Ok(mut st) = m.lock() {
                total += st.reclaim_dead_slabs();
            }
        }
        total
    }

    /// Drop strong hot-LRU references so unreferenced shaders release their slabs on reclaim.
    pub fn clear_hot_shader_caches(&self) {
        if let Ok(mut g) = self.compute_cache.lock() {
            g.clear_hot();
        }
        if let Ok(mut g) = self.vertex_cache.lock() {
            g.clear_hot();
        }
        if let Ok(mut g) = self.geometry_cache.lock() {
            g.clear_hot();
        }
        if let Ok(mut g) = self.fragment_cache.lock() {
            g.clear_hot();
        }
        self.reclaim_retired();
    }

    /// Defer dropping a [`JitCodeLease`] until two quiescent epoch advances have elapsed.
    pub fn retire_lease_deferred(&self, lease: JitCodeLease) {
        if let Ok(mut bins) = self.retire_bins.lock() {
            let cur = (self.retire_epoch.load(Ordering::Acquire) & 1) as usize;
            bins[cur].push(lease);
        }
    }

    /// Advance the double-buffered retirement epoch (call at quiescent `wait_all_idle` points),
    /// freeing leases retired in the previous epoch and reclaiming any emptied slabs.
    pub fn advance_epoch(&self) {
        let to_drop = if let Ok(mut bins) = self.retire_bins.lock() {
            let next = self
                .retire_epoch
                .fetch_add(1, Ordering::AcqRel)
                .wrapping_add(1);
            let drain_idx = (next & 1) as usize;
            core::mem::take(&mut bins[drain_idx])
        } else {
            Vec::new()
        };
        drop(to_drop);
        self.reclaim_retired();
    }

    pub fn stats(&self) -> JitArenaStats {
        let mut s = JitArenaStats {
            exec_allocated_bytes: self.allocated_bytes[0].load(Ordering::Relaxed),
            rodata_allocated_bytes: self.allocated_bytes[1].load(Ordering::Relaxed),
            writable_allocated_bytes: self.allocated_bytes[2].load(Ordering::Relaxed),
            shader_cache_hits: self.shader_cache_hits.load(Ordering::Relaxed),
            shader_cache_misses: self.shader_cache_misses.load(Ordering::Relaxed),
            ..JitArenaStats::default()
        };
        for m in &self.kinds {
            if let Ok(st) = m.lock() {
                if let Some(ref act) = st.active {
                    s.active_slabs += 1;
                    s.total_mapped_bytes += act.slab.cap;
                    s.total_live_allocs += act.slab.live_allocs.load(Ordering::Acquire);
                }
                s.retired_slabs += st.retired.len();
                for r in &st.retired {
                    s.total_mapped_bytes += r.cap;
                    s.total_live_allocs += r.live_allocs.load(Ordering::Acquire);
                }
                s.standby_slabs += st.standby.len();
                for sb in &st.standby {
                    s.total_mapped_bytes += sb.cap;
                }
                s.total_reclaimed_slabs += st.total_reclaimed;
                s.total_unmapped_slabs += st.total_unmapped;
            }
        }
        s
    }

    // ---- Content-addressed SPIR-V shader cache helpers ----

    pub fn get_or_compile_compute<F>(
        &self,
        hash: [u8; 32],
        compile: F,
    ) -> Result<Arc<CompiledComputeShader>, CompileError>
    where
        F: FnOnce() -> Result<CompiledComputeShader, CompileError>,
    {
        if let Ok(g) = self.compute_cache.lock() {
            if let Some(hit) = g.get(&hash) {
                self.shader_cache_hits.fetch_add(1, Ordering::Relaxed);
                return Ok(hit);
            }
        }
        self.shader_cache_misses.fetch_add(1, Ordering::Relaxed);
        let compiled = Arc::new(compile()?);
        if let Ok(mut g) = self.compute_cache.lock() {
            if let Some(existing) = g.get(&hash) {
                return Ok(existing);
            }
            g.insert(hash, &compiled);
        }
        Ok(compiled)
    }

    pub fn get_or_compile_vertex<F>(
        &self,
        hash: [u8; 32],
        compile: F,
    ) -> Result<Arc<CompiledVertexShader>, CompileError>
    where
        F: FnOnce() -> Result<CompiledVertexShader, CompileError>,
    {
        if let Ok(g) = self.vertex_cache.lock() {
            if let Some(hit) = g.get(&hash) {
                self.shader_cache_hits.fetch_add(1, Ordering::Relaxed);
                return Ok(hit);
            }
        }
        self.shader_cache_misses.fetch_add(1, Ordering::Relaxed);
        let compiled = Arc::new(compile()?);
        if let Ok(mut g) = self.vertex_cache.lock() {
            if let Some(existing) = g.get(&hash) {
                return Ok(existing);
            }
            g.insert(hash, &compiled);
        }
        Ok(compiled)
    }

    pub fn get_or_compile_geometry<F>(
        &self,
        hash: [u8; 32],
        compile: F,
    ) -> Result<Arc<CompiledGeometryShader>, CompileError>
    where
        F: FnOnce() -> Result<CompiledGeometryShader, CompileError>,
    {
        if let Ok(g) = self.geometry_cache.lock() {
            if let Some(hit) = g.get(&hash) {
                self.shader_cache_hits.fetch_add(1, Ordering::Relaxed);
                return Ok(hit);
            }
        }
        self.shader_cache_misses.fetch_add(1, Ordering::Relaxed);
        let compiled = Arc::new(compile()?);
        if let Ok(mut g) = self.geometry_cache.lock() {
            if let Some(existing) = g.get(&hash) {
                return Ok(existing);
            }
            g.insert(hash, &compiled);
        }
        Ok(compiled)
    }

    pub fn get_or_compile_fragment<F>(
        &self,
        hash: [u8; 32],
        compile: F,
    ) -> Result<Arc<CompiledFragmentShader>, CompileError>
    where
        F: FnOnce() -> Result<CompiledFragmentShader, CompileError>,
    {
        if let Ok(g) = self.fragment_cache.lock() {
            if let Some(hit) = g.get(&hash) {
                self.shader_cache_hits.fetch_add(1, Ordering::Relaxed);
                return Ok(hit);
            }
        }
        self.shader_cache_misses.fetch_add(1, Ordering::Relaxed);
        let compiled = Arc::new(compile()?);
        if let Ok(mut g) = self.fragment_cache.lock() {
            if let Some(existing) = g.get(&hash) {
                return Ok(existing);
            }
            g.insert(hash, &compiled);
        }
        Ok(compiled)
    }
}

/// Handle paired with [`JitArenaProvider`] to take ownership of the finalized [`JitCodeLease`]
/// right after `JITModule::finalize_definitions()` succeeds.
pub struct JitLeaseReceiver {
    slot: Arc<Mutex<Option<JitCodeLease>>>,
}

impl JitLeaseReceiver {
    pub fn take(self, fallback_pool: &Arc<JitArenaPool>) -> JitCodeLease {
        self.slot
            .lock()
            .ok()
            .and_then(|mut g| g.take())
            .unwrap_or_else(|| JitCodeLease::empty(Arc::clone(fallback_pool)))
    }
}

struct OpenRun {
    slab: Arc<ArenaSlab>,
    ptr: *mut u8,
    len: usize,
    pos: usize,
    finalized: bool,
}

unsafe impl Send for OpenRun {}

struct JitArenaProvider {
    pool: Arc<JitArenaPool>,
    runs: [Vec<OpenRun>; 3],
    finalized_lease_slot: Arc<Mutex<Option<JitCodeLease>>>,
    handed_off: bool,
}

unsafe impl Send for JitArenaProvider {}

impl JITMemoryProvider for JitArenaProvider {
    fn allocate(&mut self, size: usize, align: u64, kind: JITMemoryKind) -> io::Result<*mut u8> {
        let align = usize::try_from(align).map_err(|_| {
            io::Error::new(io::ErrorKind::InvalidInput, "JIT alignment exceeds usize")
        })?;
        let align = align.max(1);
        if !align.is_power_of_two() || align > host_page_size() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("unsupported JIT alignment {align}"),
            ));
        }

        let sk = SlabKind::from_jit_kind(kind);
        let kind_runs = &mut self.runs[sk.index()];

        // Fast path: sub-allocate inside an existing unfinalized RW run belonging to this module.
        if let Some(run) = kind_runs.last_mut() {
            if !run.finalized {
                if let Some(aligned_pos) = align_up(run.pos, align) {
                    if let Some(end) = aligned_pos.checked_add(size) {
                        if end <= run.len {
                            run.pos = end;
                            self.pool.allocated_bytes[sk.index()]
                                .fetch_add(size, Ordering::Relaxed);
                            return Ok(unsafe { run.ptr.add(aligned_pos) });
                        }
                    }
                }
            }
        }

        // Reserve a fresh page-aligned RW run from the shared arena pool.
        let mut st = self.pool.kinds[sk.index()]
            .lock()
            .map_err(|_| io::Error::other("JIT arena mutex poisoned"))?;
        let (slab, ptr, len) = st.reserve_pages(sk, size)?;
        drop(st);

        self.pool.allocated_bytes[sk.index()].fetch_add(size, Ordering::Relaxed);
        kind_runs.push(OpenRun {
            slab,
            ptr,
            len,
            pos: size,
            finalized: false,
        });
        Ok(ptr)
    }

    fn finalize(&mut self, branch_protection: BranchProtection) -> ModuleResult<()> {
        let mut any_exec = false;
        let mut owned_slabs: Vec<Arc<ArenaSlab>> = Vec::new();

        for (kind_idx, kind_runs) in self.runs.iter_mut().enumerate() {
            for run in kind_runs.iter_mut() {
                if !run.finalized {
                    match kind_idx {
                        0 => {
                            // Executable: clear icache BEFORE flipping RW -> RX (errata-safe).
                            clear_icache(run.ptr, run.len);
                            #[allow(unused_mut)]
                            let mut prot = libc::PROT_READ | libc::PROT_EXEC;
                            #[cfg(all(
                                target_arch = "aarch64",
                                any(target_os = "linux", target_os = "android")
                            ))]
                            if branch_protection == BranchProtection::BTI
                                && std::arch::is_aarch64_feature_detected!("bti")
                            {
                                prot |= 0x10; // PROT_BTI
                            }
                            let _ = branch_protection;
                            mprotect_region(run.ptr, run.len, prot)
                                .map_err(|err| ModuleError::Allocation { err })?;
                            any_exec = true;
                        }
                        1 => {
                            // ReadOnly: flip RW -> RO.
                            mprotect_region(run.ptr, run.len, libc::PROT_READ)
                                .map_err(|err| ModuleError::Allocation { err })?;
                        }
                        _ => {
                            // Writable: stays RW.
                        }
                    }
                    run.finalized = true;
                }
                owned_slabs.push(Arc::clone(&run.slab));
            }
        }

        if any_exec {
            pipeline_flush_mt();
        }

        if !self.handed_off {
            self.handed_off = true;
            let lease = JitCodeLease {
                pool: Arc::clone(&self.pool),
                slabs: owned_slabs,
            };
            if let Ok(mut slot) = self.finalized_lease_slot.lock() {
                *slot = Some(lease);
            }
        }
        Ok(())
    }

    unsafe fn free_memory(&mut self) {
        self.release_untransferred_runs();
    }
}

impl JitArenaProvider {
    fn release_untransferred_runs(&mut self) {
        if self.handed_off {
            for kind_runs in &mut self.runs {
                kind_runs.clear();
            }
            return;
        }
        self.handed_off = true;
        let mut any_zero = [false; 3];
        for (idx, kind_runs) in self.runs.iter_mut().enumerate() {
            for run in kind_runs.drain(..) {
                let prev = run.slab.live_allocs.fetch_sub(1, Ordering::AcqRel);
                if prev == 1 {
                    any_zero[idx] = true;
                }
            }
        }
        for (idx, hit_zero) in any_zero.into_iter().enumerate() {
            if hit_zero {
                if let Ok(mut st) = self.pool.kinds[idx].try_lock() {
                    st.reclaim_dead_slabs();
                }
            }
        }
    }
}

impl Drop for JitArenaProvider {
    fn drop(&mut self) {
        self.release_untransferred_runs();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_matches_nist_test_vectors() {
        let hex = |d: [u8; 32]| -> String { d.iter().map(|b| format!("{b:02x}")).collect() };
        let mut h = Sha256::new();
        h.update(b"");
        assert_eq!(
            hex(h.finalize()),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        let mut h2 = Sha256::new();
        h2.update(b"abc");
        assert_eq!(
            hex(h2.finalize()),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        let mut h3 = Sha256::new();
        h3.update(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq");
        assert_eq!(
            hex(h3.finalize()),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }

    #[test]
    fn arena_multibuffer_rotation_and_reclaim() {
        let ps = host_page_size();
        // Small 2-page slab so 3 compilations force slab rotation & standby recycling.
        let pool = JitArenaPool::with_slab_sizes(ps * 2, ps * 2);

        let mut leases = Vec::new();
        for _ in 0..4 {
            let (mut prov, rx) = pool.make_provider();
            let ptr = prov
                .allocate(64, 16, JITMemoryKind::Executable)
                .expect("alloc");
            unsafe {
                core::ptr::write_bytes(ptr, 0xC3, 64);
            }
            prov.finalize(BranchProtection::None).expect("finalize");
            drop(prov);
            leases.push(rx.take(&pool));
        }

        let st_live = pool.stats();
        assert_eq!(st_live.total_live_allocs, 4);
        assert!(st_live.retired_slabs >= 1, "expected slab rotation");

        // Dropping the first 2 leases (filling slab 0) must recycle slab 0 into standby!
        leases.drain(0..2);
        pool.reclaim_retired();
        let st_mid = pool.stats();
        assert_eq!(st_mid.total_live_allocs, 2);
        assert!(
            st_mid.standby_slabs >= 1 && st_mid.total_reclaimed_slabs >= 1,
            "expected recycled standby slab, got {st_mid:?}"
        );

        // Next allocation must reuse the standby slab instead of growing mapped bytes forever.
        let (mut prov, rx) = pool.make_provider();
        let _ = prov
            .allocate(64, 16, JITMemoryKind::Executable)
            .expect("alloc reuse");
        prov.finalize(BranchProtection::None).expect("finalize");
        drop(prov);
        let lease_reused = rx.take(&pool);

        // Retire via double-buffered epoch bins: stays alive for 1 epoch, frees on 2nd.
        pool.retire_lease_deferred(lease_reused);
        leases.clear();
        pool.rotate_and_reclaim();
        assert_eq!(pool.stats().total_live_allocs, 1);
        pool.advance_epoch();
        pool.advance_epoch();
        let st_end = pool.stats();
        assert_eq!(st_end.total_live_allocs, 0);
        assert_eq!(st_end.retired_slabs, 0);
    }
}
