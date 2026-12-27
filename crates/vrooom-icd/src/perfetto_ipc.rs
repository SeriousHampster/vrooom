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

//! Pure-Rust, zero-dependency Perfetto `traced` producer IPC & SharedMemoryABI v1 client.
//!
//! Connects over Unix domain sockets to the system Perfetto `traced` daemon:
//! - `PERFETTO_PRODUCER_SOCK_NAME` (if set)
//! - Android: `/dev/socket/traced_producer`
//! - ChromeOS / Linux: `/run/perfetto/traced-producer.sock` (if `/run/perfetto` exists),
//!   falling back to `/tmp/perfetto-producer`.
//!
//! Registers two standard Perfetto data sources:
//! - `"track_event"` (CPU/worker/CP/API slices, flows, counters, debug args)
//! - `"gpu.renderstages"` (native `GpuRenderStageEvent` queue/stage tracks)

#![cfg(all(feature = "perfetto", unix))]

use core::sync::atomic::{AtomicU16, AtomicU32, Ordering};
use std::collections::{HashMap, VecDeque};
use std::ffi::CString;
use std::os::unix::io::RawFd;

use super::pb::{PbBuf, PbReader, WireType};
use super::TraceLevel;

// ----------------------------------------------------------------------------
// SharedMemoryABI v1 constants (third_party/perfetto/.../shared_memory_abi.h)
// ----------------------------------------------------------------------------

const PAGE_HEADER_SIZE: usize = 8;
const CHUNK_HEADER_SIZE: usize = 8;
const PAGE_LAYOUT_DIV1: u32 = 1;
const PAGE_LAYOUT_SHIFT: u32 = 28;
const CHUNK_STATE_FREE: u32 = 0;
const CHUNK_STATE_BEING_WRITTEN: u32 = 1;
const CHUNK_STATE_COMPLETE: u32 = 3;
const MAX_PACKETS_PER_CHUNK: u16 = 1022; // ChunkHeader::Packets::kMaxCount (1023) - 1

const CHUNK_FLAG_FIRST_CONTINUES: u16 = 1 << 0;
const CHUNK_FLAG_LAST_CONTINUES: u16 = 1 << 1;

// Suggested SMB geometry (service may override page/total size).
// 4 KiB pages minimize wasted tail bytes per Flush/commit on low-rate tracks.
const HINT_PAGE_SIZE_BYTES: u32 = 4 * 1024;
const HINT_SMB_SIZE_BYTES: u32 = 2 * 1024 * 1024;
const MAX_IPC_FRAME_SIZE: usize = 4 * 1024 * 1024;

// DataSourceDescriptor IDs (unique within this producer).
const DS_DESC_ID_TRACK_EVENT: u64 = 1;
const DS_DESC_ID_GPU_RENDERSTAGES: u64 = 2;

// ----------------------------------------------------------------------------
// Default system `traced` producer socket resolution
// ----------------------------------------------------------------------------

pub(super) fn default_producer_socket_path() -> String {
    if let Ok(env_path) = std::env::var("PERFETTO_PRODUCER_SOCK_NAME") {
        let trimmed = env_path.trim();
        if !trimmed.is_empty() {
            return trimmed.to_string();
        }
    }
    #[cfg(target_os = "android")]
    {
        "/dev/socket/traced_producer".to_string()
    }
    #[cfg(not(target_os = "android"))]
    {
        let dir = b"/run/perfetto/\0";
        let ok = unsafe { libc::access(dir.as_ptr() as *const libc::c_char, libc::X_OK) == 0 };
        if ok {
            "/run/perfetto/traced-producer.sock".to_string()
        } else {
            "/tmp/perfetto-producer".to_string()
        }
    }
}

// ----------------------------------------------------------------------------
// SharedMemoryBuffer (mmap'd memfd or heap emulation buffer)
// ----------------------------------------------------------------------------

enum SmbBacking {
    Mmap {
        ptr: *mut u8,
        len: usize,
    },
    /// 4-byte-aligned interior-mutable emulation buffer (`UnsafeCell<u32>`) so `&AtomicU32` /
    /// `&AtomicU16` headers and `*mut u8` payload writes have neither alignment nor aliasing UB.
    Emulated {
        buf: Box<[core::cell::UnsafeCell<u32>]>,
    },
}

// SAFETY: SmbBacking is owned exclusively by the single VROOOM-Trace thread.
unsafe impl Send for SmbBacking {}

impl Drop for SmbBacking {
    fn drop(&mut self) {
        if let SmbBacking::Mmap { ptr, len } = self {
            if !ptr.is_null() && *len > 0 {
                unsafe {
                    libc::munmap(*ptr as *mut libc::c_void, *len);
                }
            }
        }
    }
}

struct SmbPool {
    backing: SmbBacking,
    page_size: usize,
    num_pages: usize,
    chunk_size: usize,
    emulation: bool,
    cursor: usize,
}

struct ActiveChunk {
    page_idx: usize,
    target_buffer: u32,
    write_off: usize, // offset within chunk payload (starts at 0)
    packet_count: u16,
    flags: u16,
}

struct PendingMove {
    page: u32,
    chunk: u32,
    target_buffer: u32,
    data: Option<Vec<u8>>, // Some(...) only in shmem_emulation mode
}

impl SmbPool {
    fn from_fd(fd: RawFd, page_size_kb: u32) -> Option<Self> {
        let page_size = (page_size_kb as usize).saturating_mul(1024);
        if !(4096..=65536).contains(&page_size) || !page_size.is_multiple_of(4096) {
            unsafe {
                libc::close(fd);
            }
            return None;
        }
        // Verify `F_SEAL_SHRINK` BEFORE `fstat` so a peer cannot race `ftruncate(fd, 0)` between
        // reading `st_size` and checking seals (`SIGBUS` on first access). Reject unsealed memfds
        // AND unsealable regular files (`S_IFREG` where `F_GET_SEALS < 0`), while still allowing
        // non-`S_IFREG` descriptors (e.g. Android ashmem `S_IFCHR`).
        #[cfg(any(target_os = "linux", target_os = "android"))]
        let seals = {
            let seals = unsafe { libc::fcntl(fd, libc::F_GET_SEALS) };
            if seals >= 0 && (seals & libc::F_SEAL_SHRINK) == 0 {
                unsafe {
                    libc::close(fd);
                }
                return None;
            }
            seals
        };
        let mut st: libc::stat = unsafe { core::mem::zeroed() };
        let rc = unsafe { libc::fstat(fd, &mut st) };
        if rc != 0 || st.st_size <= 0 {
            unsafe {
                libc::close(fd);
            }
            return None;
        }
        #[cfg(any(target_os = "linux", target_os = "android"))]
        {
            let is_reg = (st.st_mode & libc::S_IFMT) == libc::S_IFREG;
            if seals < 0 && is_reg {
                unsafe {
                    libc::close(fd);
                }
                return None;
            }
        }
        let total_size = st.st_size as usize;
        if total_size < page_size || total_size > 64 * 1024 * 1024 {
            unsafe {
                libc::close(fd);
            }
            return None;
        }
        let num_pages = total_size / page_size;
        let map_len = num_pages * page_size;
        let ptr = unsafe {
            libc::mmap(
                core::ptr::null_mut(),
                map_len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                fd,
                0,
            )
        };
        unsafe {
            libc::close(fd);
        }
        if ptr == libc::MAP_FAILED || ptr.is_null() {
            return None;
        }
        let chunk_size = (page_size - PAGE_HEADER_SIZE) & !3usize;
        Some(Self {
            backing: SmbBacking::Mmap {
                ptr: ptr as *mut u8,
                len: map_len,
            },
            page_size,
            num_pages,
            chunk_size,
            emulation: false,
            cursor: 0,
        })
    }

    fn emulated(page_size_kb: u32) -> Self {
        let page_size = ((page_size_kb as usize).saturating_mul(1024)).clamp(4096, 65536);
        let page_size = (page_size / 4096) * 4096;
        let num_pages = 16;
        let chunk_size = (page_size - PAGE_HEADER_SIZE) & !3usize;
        let words = (num_pages * page_size) / 4;
        let buf: Box<[core::cell::UnsafeCell<u32>]> = (0..words)
            .map(|_| core::cell::UnsafeCell::new(0u32))
            .collect();
        Self {
            backing: SmbBacking::Emulated { buf },
            page_size,
            num_pages,
            chunk_size,
            emulation: true,
            cursor: 0,
        }
    }

    #[inline]
    fn base_ptr(&self) -> *mut u8 {
        match &self.backing {
            SmbBacking::Mmap { ptr, .. } => *ptr,
            SmbBacking::Emulated { buf } => buf.as_ptr() as *mut u8,
        }
    }

    #[inline]
    fn payload_cap(&self) -> usize {
        self.chunk_size - CHUNK_HEADER_SIZE
    }

    #[inline]
    fn page_ptr(&self, page_idx: usize) -> *mut u8 {
        unsafe { self.base_ptr().add(page_idx * self.page_size) }
    }

    #[inline]
    fn page_bitmap(&self, page_idx: usize) -> &AtomicU32 {
        unsafe { &*(self.page_ptr(page_idx) as *const AtomicU32) }
    }

    #[inline]
    fn chunk_header_ptrs(&self, page_idx: usize) -> (&AtomicU32, &AtomicU16, &AtomicU16) {
        let cptr = unsafe { self.page_ptr(page_idx).add(PAGE_HEADER_SIZE) };
        unsafe {
            (
                &*(cptr as *const AtomicU32),        // chunk_id @ +0
                &*(cptr.add(4) as *const AtomicU16), // writer_id @ +4
                &*(cptr.add(6) as *const AtomicU16), // packets (count:10 | flags:6) @ +6
            )
        }
    }

    #[inline]
    fn chunk_payload_mut(&self, page_idx: usize) -> *mut u8 {
        unsafe {
            self.page_ptr(page_idx)
                .add(PAGE_HEADER_SIZE + CHUNK_HEADER_SIZE)
        }
    }

    fn try_acquire_chunk(
        &mut self,
        writer_id: u16,
        chunk_id: u32,
        target_buffer: u32,
        initial_flags: u16,
    ) -> Option<ActiveChunk> {
        let div1_free = (PAGE_LAYOUT_DIV1 << PAGE_LAYOUT_SHIFT) | CHUNK_STATE_FREE;
        let div1_writing = (PAGE_LAYOUT_DIV1 << PAGE_LAYOUT_SHIFT) | CHUNK_STATE_BEING_WRITTEN;

        for step in 0..self.num_pages {
            let page_idx = (self.cursor + step) % self.num_pages;
            let bm = self.page_bitmap(page_idx);
            let cur = bm.load(Ordering::Acquire);
            let acquired = if cur == 0 {
                // Partition page to kPageDiv1 then acquire chunk 0.
                bm.compare_exchange(0, div1_free, Ordering::AcqRel, Ordering::Relaxed)
                    .is_ok()
                    && bm
                        .compare_exchange(
                            div1_free,
                            div1_writing,
                            Ordering::AcqRel,
                            Ordering::Relaxed,
                        )
                        .is_ok()
            } else if cur == div1_free {
                bm.compare_exchange(div1_free, div1_writing, Ordering::AcqRel, Ordering::Relaxed)
                    .is_ok()
            } else {
                false
            };

            if acquired {
                self.cursor = (page_idx + 1) % self.num_pages;
                let (cid_a, wid_a, pkts_a) = self.chunk_header_ptrs(page_idx);
                wid_a.store(writer_id, Ordering::Relaxed);
                cid_a.store(chunk_id, Ordering::Relaxed);
                pkts_a.store(initial_flags << 10, Ordering::Release);
                return Some(ActiveChunk {
                    page_idx,
                    target_buffer,
                    write_off: 0,
                    packet_count: 0,
                    flags: initial_flags,
                });
            }
        }
        None
    }

    fn release_chunk_complete(&self, chunk: ActiveChunk) -> PendingMove {
        let (_, _, pkts_a) = self.chunk_header_ptrs(chunk.page_idx);
        let packed = (chunk.packet_count & 0x03FF) | ((chunk.flags & 0x3F) << 10);
        pkts_a.store(packed, Ordering::Release);

        let div1_writing = (PAGE_LAYOUT_DIV1 << PAGE_LAYOUT_SHIFT) | CHUNK_STATE_BEING_WRITTEN;
        let div1_complete = (PAGE_LAYOUT_DIV1 << PAGE_LAYOUT_SHIFT) | CHUNK_STATE_COMPLETE;
        let bm = self.page_bitmap(chunk.page_idx);
        let _ = bm.compare_exchange(
            div1_writing,
            div1_complete,
            Ordering::AcqRel,
            Ordering::Relaxed,
        );

        let emulated_data = if self.emulation {
            let chunk_ptr = unsafe { self.page_ptr(chunk.page_idx).add(PAGE_HEADER_SIZE) };
            let slice = unsafe { core::slice::from_raw_parts(chunk_ptr, self.chunk_size) };
            let data = slice.to_vec();
            // In emulation mode, immediately free the local scratch page for reuse.
            bm.store(0, Ordering::Release);
            Some(data)
        } else {
            None
        };

        PendingMove {
            page: chunk.page_idx as u32,
            chunk: 0,
            target_buffer: chunk.target_buffer,
            data: emulated_data,
        }
    }
}

// ----------------------------------------------------------------------------
// Per-DataSource TraceWriter state over SharedMemoryABI
// ----------------------------------------------------------------------------

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum DataSourceKind {
    TrackEvent,
    GpuRenderStages,
}

pub(super) struct ActiveInstance {
    pub instance_id: u64,
    pub kind: DataSourceKind,
    pub target_buffer: u32,
    pub writer_id: u16,
    pub level: TraceLevel,
    next_chunk_id: u32,
    chunk: Option<ActiveChunk>,
    pub first_packet_pending: bool,
    pub dropped_since_last: bool,
    pub needs_preamble: bool,
}

impl ActiveInstance {
    fn new(
        instance_id: u64,
        kind: DataSourceKind,
        target_buffer: u32,
        writer_id: u16,
        level: TraceLevel,
    ) -> Self {
        Self {
            instance_id,
            kind,
            target_buffer,
            writer_id,
            level,
            next_chunk_id: 0,
            chunk: None,
            first_packet_pending: true,
            dropped_since_last: false,
            needs_preamble: true,
        }
    }

    fn has_dirty_chunk(&self) -> bool {
        self.chunk.as_ref().is_some_and(|c| c.packet_count > 0)
    }

    /// Write a single serialized `TracePacket` (WITHOUT `trusted_packet_sequence_id`)
    /// into this writer's SMB chunk stream. Supports fragmentation if a packet ever
    /// exceeds one SMB chunk payload. Never blocks; drops cleanly if SMB is full.
    fn write_packet(
        &mut self,
        smb: &mut SmbPool,
        pkt_bytes: &[u8],
        pending_moves: &mut Vec<PendingMove>,
    ) -> bool {
        if pkt_bytes.is_empty() {
            return true;
        }
        let payload_cap = smb.payload_cap();
        let mut hdr = [0u8; 10];
        let hdr_len = encode_varint_to_slice(pkt_bytes.len() as u64, &mut hdr);

        // Fast path: packet fits in a single chunk (99.99% of all packets).
        if hdr_len + pkt_bytes.len() <= payload_cap {
            let need_new = match self.chunk {
                None => true,
                Some(ref c) => {
                    c.packet_count >= MAX_PACKETS_PER_CHUNK
                        || c.write_off + hdr_len + pkt_bytes.len() > payload_cap
                }
            };
            if need_new {
                if let Some(old) = self.chunk.take() {
                    if old.packet_count > 0 {
                        pending_moves.push(smb.release_chunk_complete(old));
                    } else {
                        // Empty chunk: still mark complete or never happened.
                        pending_moves.push(smb.release_chunk_complete(old));
                    }
                }
                let cid = self.next_chunk_id;
                match smb.try_acquire_chunk(self.writer_id, cid, self.target_buffer, 0) {
                    Some(c) => {
                        self.next_chunk_id = self.next_chunk_id.wrapping_add(1);
                        self.chunk = Some(c);
                    }
                    None => {
                        self.dropped_since_last = true;
                        self.needs_preamble = true;
                        return false;
                    }
                }
            }
            let c = self.chunk.as_mut().unwrap();
            let dst = unsafe { smb.chunk_payload_mut(c.page_idx).add(c.write_off) };
            unsafe {
                core::ptr::copy_nonoverlapping(hdr.as_ptr(), dst, hdr_len);
                core::ptr::copy_nonoverlapping(
                    pkt_bytes.as_ptr(),
                    dst.add(hdr_len),
                    pkt_bytes.len(),
                );
            }
            c.write_off += hdr_len + pkt_bytes.len();
            c.packet_count += 1;
            let (_, _, pkts_a) = smb.chunk_header_ptrs(c.page_idx);
            let packed = (c.packet_count & 0x03FF) | ((c.flags & 0x3F) << 10);
            pkts_a.store(packed, Ordering::Release);
            return true;
        }

        // Slow path: split oversized packet across multiple chunks using
        // kLastPacketContinuesOnNextChunk / kFirstPacketContinuesFromPrevChunk.
        let mut remaining = pkt_bytes;
        let mut is_first_frag = true;
        while !remaining.is_empty() {
            // Flush current chunk if it cannot fit at least 16 bytes of fragment.
            if let Some(ref c) = self.chunk {
                if c.packet_count >= MAX_PACKETS_PER_CHUNK || c.write_off + 20 > payload_cap {
                    let old = self.chunk.take().unwrap();
                    pending_moves.push(smb.release_chunk_complete(old));
                }
            }
            if self.chunk.is_none() {
                let cid = self.next_chunk_id;
                let init_flags = if is_first_frag {
                    0
                } else {
                    CHUNK_FLAG_FIRST_CONTINUES
                };
                match smb.try_acquire_chunk(self.writer_id, cid, self.target_buffer, init_flags) {
                    Some(c) => {
                        self.next_chunk_id = self.next_chunk_id.wrapping_add(1);
                        self.chunk = Some(c);
                    }
                    None => {
                        self.dropped_since_last = true;
                        self.needs_preamble = true;
                        return false;
                    }
                }
            }
            let c = self.chunk.as_mut().unwrap();
            let avail = payload_cap.saturating_sub(c.write_off);
            let max_frag = avail.saturating_sub(4);
            let frag_len = remaining.len().min(max_frag);
            let mut fhdr = [0u8; 10];
            let fhdr_len = encode_varint_to_slice(frag_len as u64, &mut fhdr);
            let dst = unsafe { smb.chunk_payload_mut(c.page_idx).add(c.write_off) };
            unsafe {
                core::ptr::copy_nonoverlapping(fhdr.as_ptr(), dst, fhdr_len);
                core::ptr::copy_nonoverlapping(remaining.as_ptr(), dst.add(fhdr_len), frag_len);
            }
            c.write_off += fhdr_len + frag_len;
            c.packet_count += 1;
            remaining = &remaining[frag_len..];
            if !remaining.is_empty() {
                c.flags |= CHUNK_FLAG_LAST_CONTINUES;
                let old = self.chunk.take().unwrap();
                pending_moves.push(smb.release_chunk_complete(old));
            } else {
                let (_, _, pkts_a) = smb.chunk_header_ptrs(c.page_idx);
                let packed = (c.packet_count & 0x03FF) | ((c.flags & 0x3F) << 10);
                pkts_a.store(packed, Ordering::Release);
            }
            is_first_frag = false;
        }
        true
    }

    fn flush_chunk(&mut self, smb: &SmbPool, pending_moves: &mut Vec<PendingMove>) {
        if let Some(c) = self.chunk.take() {
            if c.packet_count > 0 {
                pending_moves.push(smb.release_chunk_complete(c));
            } else {
                // Release empty chunk via CAS so we never overwrite a page concurrently scraped by traced.
                let div1_writing =
                    (PAGE_LAYOUT_DIV1 << PAGE_LAYOUT_SHIFT) | CHUNK_STATE_BEING_WRITTEN;
                let div1_free = (PAGE_LAYOUT_DIV1 << PAGE_LAYOUT_SHIFT) | CHUNK_STATE_FREE;
                let bm = smb.page_bitmap(c.page_idx);
                let _ = bm.compare_exchange(
                    div1_writing,
                    div1_free,
                    Ordering::AcqRel,
                    Ordering::Relaxed,
                );
            }
        }
    }
}

#[inline]
fn encode_varint_to_slice(mut v: u64, out: &mut [u8; 10]) -> usize {
    let mut i = 0;
    while v >= 0x80 {
        out[i] = (v as u8) | 0x80;
        v >>= 7;
        i += 1;
    }
    out[i] = v as u8;
    i + 1
}

// ----------------------------------------------------------------------------
// TrackEventConfig category matching
// ----------------------------------------------------------------------------

#[derive(Default)]
struct TrackEventFilter {
    disabled_categories: Vec<String>,
    enabled_categories: Vec<String>,
    disabled_tags: Vec<String>,
    enabled_tags: Vec<String>,
}

fn glob_match(pattern: &str, text: &str) -> bool {
    if pattern == "*" {
        return true;
    }
    let p = pattern.as_bytes();
    let t = text.as_bytes();
    let (mut pi, mut ti) = (0usize, 0usize);
    let (mut star_p, mut star_t) = (usize::MAX, 0usize);
    while ti < t.len() {
        if pi < p.len() && (p[pi] == b'?' || p[pi] == t[ti]) {
            pi += 1;
            ti += 1;
        } else if pi < p.len() && p[pi] == b'*' {
            star_p = pi;
            star_t = ti;
            pi += 1;
        } else if star_p != usize::MAX {
            pi = star_p + 1;
            star_t += 1;
            ti = star_t;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == b'*' {
        pi += 1;
    }
    pi == p.len()
}

impl TrackEventFilter {
    fn parse(bytes: &[u8]) -> Self {
        let mut f = Self::default();
        let mut r = PbReader::new(bytes);
        while let Some((field, wt)) = r.next_tag() {
            match (field, wt) {
                (1, WireType::Len) => {
                    if let Some(s) = r.read_str() {
                        f.disabled_categories.push(s.to_string());
                    }
                }
                (2, WireType::Len) => {
                    if let Some(s) = r.read_str() {
                        f.enabled_categories.push(s.to_string());
                    }
                }
                (3, WireType::Len) => {
                    if let Some(s) = r.read_str() {
                        f.disabled_tags.push(s.to_string());
                    }
                }
                (4, WireType::Len) => {
                    if let Some(s) = r.read_str() {
                        f.enabled_tags.push(s.to_string());
                    }
                }
                _ => {
                    if !r.skip(wt) {
                        break;
                    }
                }
            }
        }
        f
    }

    fn category_enabled(&self, name: &str, tags: &[&str]) -> bool {
        let default_disabled_tags = ["slow", "debug"];
        let disabled_tags_slice: Vec<&str> = if self.disabled_tags.is_empty() {
            default_disabled_tags.to_vec()
        } else {
            self.disabled_tags.iter().map(|s| s.as_str()).collect()
        };

        // 1. Exact matches in enabled_categories
        if self.enabled_categories.iter().any(|p| p == name) {
            return true;
        }
        // 2. Exact matches in enabled_tags
        if tags
            .iter()
            .any(|t| self.enabled_tags.iter().any(|p| p == t))
        {
            return true;
        }
        // 3. Exact matches in disabled_categories
        if self.disabled_categories.iter().any(|p| p == name) {
            return false;
        }
        // 4. Exact matches in disabled_tags
        if tags
            .iter()
            .any(|t| disabled_tags_slice.iter().any(|p| p == t))
        {
            return false;
        }
        // 5. Pattern matches in enabled_categories
        if self.enabled_categories.iter().any(|p| glob_match(p, name)) {
            return true;
        }
        // 6. Pattern matches in enabled_tags
        if tags
            .iter()
            .any(|t| self.enabled_tags.iter().any(|p| glob_match(p, t)))
        {
            return true;
        }
        // 7. Pattern matches in disabled_categories
        if self.disabled_categories.iter().any(|p| glob_match(p, name)) {
            return false;
        }
        // 8. Pattern matches in disabled_tags
        if tags
            .iter()
            .any(|t| disabled_tags_slice.iter().any(|p| glob_match(p, t)))
        {
            return false;
        }
        // Default (C++ SDK semantics): enabled by default if not matched above.
        true
    }

    fn effective_level(&self, env_cap: Option<TraceLevel>) -> TraceLevel {
        let verbose = self.category_enabled("vrooom.verbose", &["slow", "debug"]);
        let worker = self.category_enabled("vrooom.worker", &["graphics", "vulkan"]);
        let coarse = self.category_enabled("vrooom.api", &["graphics", "vulkan"])
            || self.category_enabled("vrooom.cp", &["graphics", "vulkan"])
            || self.category_enabled("vrooom.gpu", &["graphics", "vulkan"])
            || self.category_enabled("vrooom.jit", &["graphics", "vulkan"]);

        let base = if verbose {
            TraceLevel::All
        } else if worker {
            TraceLevel::Tile
        } else if coarse {
            TraceLevel::Frame
        } else {
            TraceLevel::Off
        };
        match env_cap {
            Some(cap) => base.min(cap),
            None => base,
        }
    }
}

// ----------------------------------------------------------------------------
// Decoded DataSourceConfig & Async Commands
// ----------------------------------------------------------------------------

struct ParsedDsConfig {
    name: String,
    target_buffer: u32,
    track_event_cfg: Option<TrackEventFilter>,
}

fn parse_data_source_config(bytes: &[u8]) -> ParsedDsConfig {
    let mut cfg = ParsedDsConfig {
        name: String::new(),
        target_buffer: 0,
        track_event_cfg: None,
    };
    let mut r = PbReader::new(bytes);
    while let Some((field, wt)) = r.next_tag() {
        match (field, wt) {
            (1, WireType::Len) => {
                if let Some(s) = r.read_str() {
                    cfg.name = s.to_string();
                }
            }
            (2, WireType::Varint) => {
                if let Some(v) = r.read_varint() {
                    cfg.target_buffer = v as u32;
                }
            }
            (113, WireType::Len) => {
                if let Some(b) = r.read_bytes() {
                    cfg.track_event_cfg = Some(TrackEventFilter::parse(b));
                }
            }
            _ => {
                if !r.skip(wt) {
                    break;
                }
            }
        }
    }
    cfg
}

// ----------------------------------------------------------------------------
// Events surfaced from TracedClient to the coordinator loop
// ----------------------------------------------------------------------------

pub(super) enum IpcEvent {
    /// Active data sources changed (started, stopped, or disconnected).
    StateChanged,
    /// One or more instances need their preamble (InternedData / TrackDescriptors) emitted.
    EmitPreamble(Vec<u64>),
    /// Flush requested by `traced` with `flush_request_id` (coordinator should drain TLS / commit).
    FlushRequested {
        request_id: u64,
        instance_ids: Vec<u64>,
    },
}

// ----------------------------------------------------------------------------
// TracedClient — Unix-socket IPC + SharedMemoryABI state machine
// ----------------------------------------------------------------------------

#[derive(Copy, Clone, PartialEq, Eq)]
enum ConnState {
    Disconnected,
    BindingService,
    Initializing,
    Ready,
}

pub(super) struct TracedClient {
    sock_path: String,
    env_level_cap: Option<TraceLevel>,
    fd: RawFd,
    state: ConnState,
    next_req_id: u64,
    bind_req_id: u64,
    init_req_id: u64,
    async_cmd_req_id: u64,
    service_id: u32,
    methods: HashMap<String, u32>,
    rx_buf: Vec<u8>,
    rx_fds: VecDeque<RawFd>,
    use_shmem_emulation: bool,
    smb: Option<SmbPool>,
    next_writer_id: u16,
    pub instances: Vec<ActiveInstance>,
    pending_moves: Vec<PendingMove>,
    /// Next reconnect deadline in monotonic ns (`0` = connect immediately).
    next_retry_ns: u64,
    retry_backoff_ms: u64,
}

impl Drop for TracedClient {
    fn drop(&mut self) {
        self.disconnect();
    }
}

impl TracedClient {
    pub(super) fn new(sock_path: String, env_level_cap: Option<TraceLevel>) -> Self {
        Self {
            sock_path,
            env_level_cap,
            fd: -1,
            state: ConnState::Disconnected,
            next_req_id: 1,
            bind_req_id: 0,
            init_req_id: 0,
            async_cmd_req_id: 0,
            service_id: 0,
            methods: HashMap::new(),
            rx_buf: Vec::new(),
            rx_fds: VecDeque::new(),
            use_shmem_emulation: false,
            smb: None,
            next_writer_id: 1,
            instances: Vec::new(),
            pending_moves: Vec::new(),
            next_retry_ns: 0,
            retry_backoff_ms: 1000,
        }
    }

    /// Construct a client attached to an already-connected socket FD (used in tests).
    #[cfg(test)]
    pub(super) fn from_connected_fd(fd: RawFd, env_level_cap: Option<TraceLevel>) -> Self {
        let mut c = Self::new(String::new(), env_level_cap);
        c.attach_fd(fd);
        c
    }

    pub(super) fn poll_fd(&self) -> RawFd {
        self.fd
    }

    pub(super) fn is_connected(&self) -> bool {
        self.fd >= 0
    }

    pub(super) fn has_active_instances(&self) -> bool {
        !self.instances.is_empty()
    }

    pub(super) fn has_dirty_chunks(&self) -> bool {
        self.instances.iter().any(|i| i.has_dirty_chunk()) || !self.pending_moves.is_empty()
    }

    pub(super) fn effective_track_event_level(&self) -> TraceLevel {
        self.instances
            .iter()
            .filter(|i| i.kind == DataSourceKind::TrackEvent)
            .map(|i| i.level)
            .max()
            .unwrap_or(TraceLevel::Off)
    }

    pub(super) fn has_gpu_renderstages(&self) -> bool {
        self.instances
            .iter()
            .any(|i| i.kind == DataSourceKind::GpuRenderStages)
    }

    /// Attempt to connect to `self.sock_path` if disconnected and backoff expired.
    pub(super) fn maybe_connect(&mut self, now_ns: u64) {
        if self.fd >= 0 || self.sock_path.is_empty() {
            return;
        }
        if now_ns < self.next_retry_ns {
            return;
        }
        match connect_unix_socket(&self.sock_path) {
            Some(fd) => {
                self.retry_backoff_ms = 1000;
                self.attach_fd(fd);
            }
            None => {
                self.next_retry_ns = now_ns.saturating_add(self.retry_backoff_ms * 1_000_000);
                self.retry_backoff_ms = (self.retry_backoff_ms * 2).min(5000);
            }
        }
    }

    fn attach_fd(&mut self, fd: RawFd) {
        // Set non-blocking for recvmsg polling; sends handle EAGAIN/short writes.
        unsafe {
            let flags = libc::fcntl(fd, libc::F_GETFL);
            if flags >= 0 {
                libc::fcntl(fd, libc::F_SETFL, flags | libc::O_NONBLOCK);
            }
        }
        self.fd = fd;
        self.state = ConnState::BindingService;
        self.rx_buf.clear();
        self.drain_rx_fds();
        self.methods.clear();
        self.smb = None;
        self.instances.clear();
        self.pending_moves.clear();
        self.send_bind_service();
    }

    fn drain_rx_fds(&mut self) {
        while let Some(fd) = self.rx_fds.pop_front() {
            unsafe {
                libc::close(fd);
            }
        }
    }

    pub(super) fn disconnect(&mut self) {
        if self.fd >= 0 {
            unsafe {
                libc::close(self.fd);
            }
            self.fd = -1;
        }
        self.drain_rx_fds();
        self.rx_buf.clear();
        self.methods.clear();
        self.smb = None;
        self.instances.clear();
        self.pending_moves.clear();
        self.state = ConnState::Disconnected;
    }

    fn alloc_req_id(&mut self) -> u64 {
        let id = self.next_req_id;
        self.next_req_id += 1;
        id
    }

    fn send_frame(&mut self, frame: &PbBuf) -> bool {
        if self.fd < 0 {
            return false;
        }
        let payload = frame.as_slice();
        let len_le = (payload.len() as u32).to_le_bytes();
        let mut wire = Vec::with_capacity(4 + payload.len());
        wire.extend_from_slice(&len_le);
        wire.extend_from_slice(payload);

        let mut sent = 0usize;
        let mut spins = 0u32;
        while sent < wire.len() {
            #[cfg(any(target_os = "linux", target_os = "android"))]
            let flags = libc::MSG_NOSIGNAL;
            #[cfg(not(any(target_os = "linux", target_os = "android")))]
            let flags = 0;

            let n = unsafe {
                libc::send(
                    self.fd,
                    wire.as_ptr().add(sent) as *const libc::c_void,
                    wire.len() - sent,
                    flags,
                )
            };
            if n > 0 {
                sent += n as usize;
                spins = 0;
            } else if n < 0 {
                let err = std::io::Error::last_os_error().raw_os_error().unwrap_or(0);
                if err == libc::EINTR {
                    continue;
                }
                if err == libc::EAGAIN || err == libc::EWOULDBLOCK {
                    spins += 1;
                    if spins > 50 {
                        return false;
                    }
                    let mut pfd = libc::pollfd {
                        fd: self.fd,
                        events: libc::POLLOUT,
                        revents: 0,
                    };
                    unsafe {
                        libc::poll(&mut pfd, 1, 20);
                    }
                    continue;
                }
                return false;
            } else {
                return false;
            }
        }
        true
    }

    fn send_bind_service(&mut self) {
        let req_id = self.alloc_req_id();
        self.bind_req_id = req_id;
        let mut frame = PbBuf::with_capacity(48);
        frame.write_uint64(2, req_id);
        frame.write_msg(3, |bs| {
            bs.write_str(1, "ProducerPort");
        });
        if !self.send_frame(&frame) {
            self.disconnect();
        }
    }

    fn invoke_method(&mut self, name: &str, args: &PbBuf, drop_reply: bool) -> Option<u64> {
        let method_id = *self.methods.get(name)?;
        let req_id = self.alloc_req_id();
        let mut frame = PbBuf::with_capacity(32 + args.as_slice().len());
        frame.write_uint64(2, req_id);
        frame.write_msg(5, |im| {
            im.write_uint32(1, self.service_id);
            im.write_uint32(2, method_id);
            im.write_bytes(3, args.as_slice());
            if drop_reply {
                im.write_uint32(4, 1);
            }
        });
        if self.send_frame(&frame) {
            Some(req_id)
        } else {
            self.disconnect();
            None
        }
    }

    fn send_initialize_and_async_cmd(&mut self) {
        let mut init_args = PbBuf::with_capacity(64);
        init_args.write_uint32(1, HINT_PAGE_SIZE_BYTES);
        init_args.write_uint32(2, HINT_SMB_SIZE_BYTES);
        init_args.write_str(3, "vrooom");
        init_args.write_uint32(4, 1); // SMB_SCRAPING_ENABLED
        init_args.write_str(8, "vrooom-0.1");
        init_args.write_uint32(9, 1); // PROTOCOL_ABI_VERSION_V1

        if let Some(req_id) = self.invoke_method("InitializeConnection", &init_args, false) {
            self.init_req_id = req_id;
            self.state = ConnState::Initializing;
        } else {
            return;
        }

        // Open GetAsyncCommand streaming backchannel (matches ProducerIPCClientImpl::OnConnect).
        let empty = PbBuf::with_capacity(0);
        if let Some(req_id) = self.invoke_method("GetAsyncCommand", &empty, false) {
            self.async_cmd_req_id = req_id;
        }
    }

    fn register_data_sources(&mut self) {
        // 1. Register "track_event"
        let mut te_req = PbBuf::with_capacity(256);
        te_req.write_msg(1, |dsd| {
            dsd.write_str(1, "track_event");
            dsd.write_uint32(2, 1); // will_notify_on_stop
            dsd.write_uint32(3, 1); // will_notify_on_start
            dsd.write_uint32(4, 1); // handles_incremental_state_clear
            dsd.write_uint64(7, DS_DESC_ID_TRACK_EVENT);
            dsd.write_msg(6, |ted| {
                let cats: &[(&str, &str, &[&str])] = &[
                    ("vrooom.api", "Vulkan API calls", &["graphics", "vulkan"]),
                    (
                        "vrooom.cp",
                        "VROOOM command processor",
                        &["graphics", "vulkan"],
                    ),
                    (
                        "vrooom.worker",
                        "VROOOM tile/compute workers",
                        &["graphics", "vulkan"],
                    ),
                    (
                        "vrooom.gpu",
                        "VROOOM GPU stage events",
                        &["graphics", "vulkan"],
                    ),
                    (
                        "vrooom.jit",
                        "VROOOM shader JIT compilation",
                        &["graphics", "vulkan"],
                    ),
                    (
                        "vrooom.verbose",
                        "VROOOM worker sleep/spin spans",
                        &["slow", "debug"],
                    ),
                ];
                for &(name, desc, tags) in cats {
                    ted.write_msg(1, |cat| {
                        cat.write_str(1, name);
                        cat.write_str(2, desc);
                        for &t in tags {
                            cat.write_str(3, t);
                        }
                    });
                }
            });
        });
        let _ = self.invoke_method("RegisterDataSource", &te_req, true);

        // 2. Register "gpu.renderstages"
        let mut gpu_req = PbBuf::with_capacity(96);
        gpu_req.write_msg(1, |dsd| {
            dsd.write_str(1, "gpu.renderstages");
            dsd.write_uint32(2, 1); // will_notify_on_stop
            dsd.write_uint32(3, 1); // will_notify_on_start
            dsd.write_uint32(4, 1); // handles_incremental_state_clear
            dsd.write_uint64(7, DS_DESC_ID_GPU_RENDERSTAGES);
        });
        let _ = self.invoke_method("RegisterDataSource", &gpu_req, true);
    }

    /// Read available frames from the `traced` socket and handle protocol transitions.
    pub(super) fn on_socket_readable(&mut self, events: &mut Vec<IpcEvent>) {
        if self.fd < 0 {
            return;
        }
        let mut tmp = [0u8; 8192];
        loop {
            let mut iov = libc::iovec {
                iov_base: tmp.as_mut_ptr() as *mut libc::c_void,
                iov_len: tmp.len(),
            };
            // Control buffer for up to 4 SCM_RIGHTS FDs, properly aligned for `libc::cmsghdr`.
            #[repr(C, align(16))]
            struct AlignedCmsgBuf([u8; 128]);
            let mut cmsg_buf = AlignedCmsgBuf([0u8; 128]);
            let mut msg: libc::msghdr = unsafe { core::mem::zeroed() };
            msg.msg_iov = &mut iov;
            msg.msg_iovlen = 1;
            msg.msg_control = cmsg_buf.0.as_mut_ptr() as *mut libc::c_void;
            msg.msg_controllen = cmsg_buf.0.len() as _;

            #[cfg(any(target_os = "linux", target_os = "android"))]
            let recv_flags = libc::MSG_CMSG_CLOEXEC | libc::MSG_DONTWAIT;
            #[cfg(not(any(target_os = "linux", target_os = "android")))]
            let recv_flags = libc::MSG_DONTWAIT;

            let n = unsafe { libc::recvmsg(self.fd, &mut msg, recv_flags) };
            if n > 0 {
                const MAX_RX_FDS: usize = 8;
                const MAX_RX_BUF: usize = MAX_IPC_FRAME_SIZE * 2;
                let ctrunc = (msg.msg_flags & libc::MSG_CTRUNC) != 0;
                // Extract any SCM_RIGHTS FDs attached to this message.
                unsafe {
                    let mut cmsg = libc::CMSG_FIRSTHDR(&msg);
                    while !cmsg.is_null() {
                        if (*cmsg).cmsg_level == libc::SOL_SOCKET
                            && (*cmsg).cmsg_type == libc::SCM_RIGHTS
                        {
                            let data_ptr = libc::CMSG_DATA(cmsg);
                            let hdr_len = libc::CMSG_LEN(0) as usize;
                            let cmsg_len = (*cmsg).cmsg_len as usize;
                            if cmsg_len > hdr_len {
                                let nfds = (cmsg_len - hdr_len) / core::mem::size_of::<RawFd>();
                                for i in 0..nfds {
                                    let mut rfd: RawFd = -1;
                                    core::ptr::copy_nonoverlapping(
                                        data_ptr.add(i * core::mem::size_of::<RawFd>()),
                                        &mut rfd as *mut RawFd as *mut u8,
                                        core::mem::size_of::<RawFd>(),
                                    );
                                    if rfd >= 0 {
                                        if ctrunc || self.rx_fds.len() >= MAX_RX_FDS {
                                            libc::close(rfd);
                                        } else {
                                            self.rx_fds.push_back(rfd);
                                        }
                                    }
                                }
                            }
                        }
                        cmsg = libc::CMSG_NXTHDR(&msg, cmsg);
                    }
                }
                if ctrunc || self.rx_buf.len().saturating_add(n as usize) > MAX_RX_BUF {
                    let had_active = !self.instances.is_empty();
                    self.disconnect();
                    if had_active {
                        events.push(IpcEvent::StateChanged);
                    }
                    return;
                }
                self.rx_buf.extend_from_slice(&tmp[..n as usize]);
            } else if n == 0 {
                // Peer closed connection.
                let had_active = !self.instances.is_empty();
                self.disconnect();
                if had_active {
                    events.push(IpcEvent::StateChanged);
                }
                return;
            } else {
                let err = std::io::Error::last_os_error().raw_os_error().unwrap_or(0);
                if err == libc::EINTR {
                    continue;
                }
                if err == libc::EAGAIN || err == libc::EWOULDBLOCK {
                    break;
                }
                let had_active = !self.instances.is_empty();
                self.disconnect();
                if had_active {
                    events.push(IpcEvent::StateChanged);
                }
                return;
            }
        }

        // Decode all complete frames from rx_buf.
        let mut consumed = 0usize;
        while self.rx_buf.len() >= consumed + 4 {
            let payload_len = u32::from_le_bytes([
                self.rx_buf[consumed],
                self.rx_buf[consumed + 1],
                self.rx_buf[consumed + 2],
                self.rx_buf[consumed + 3],
            ]) as usize;
            if payload_len > MAX_IPC_FRAME_SIZE {
                let had_active = !self.instances.is_empty();
                self.disconnect();
                if had_active {
                    events.push(IpcEvent::StateChanged);
                }
                return;
            }
            if self.rx_buf.len() < consumed + 4 + payload_len {
                break;
            }
            let frame_bytes = self.rx_buf[consumed + 4..consumed + 4 + payload_len].to_vec();
            consumed += 4 + payload_len;
            self.handle_ipc_frame(&frame_bytes, events);
            if self.fd < 0 {
                return;
            }
        }
        if consumed > 0 {
            self.rx_buf.drain(..consumed);
        }
    }

    fn handle_ipc_frame(&mut self, bytes: &[u8], events: &mut Vec<IpcEvent>) {
        let mut req_id = 0u64;
        let mut bind_reply: Option<&[u8]> = None;
        let mut invoke_reply: Option<&[u8]> = None;
        let mut req_err = false;

        let mut r = PbReader::new(bytes);
        while let Some((field, wt)) = r.next_tag() {
            match (field, wt) {
                (2, WireType::Varint) => {
                    if let Some(v) = r.read_varint() {
                        req_id = v;
                    }
                }
                (4, WireType::Len) => bind_reply = r.read_bytes(),
                (6, WireType::Len) => invoke_reply = r.read_bytes(),
                (7, WireType::Len) => {
                    let _ = r.read_bytes();
                    req_err = true;
                }
                _ => {
                    if !r.skip(wt) {
                        break;
                    }
                }
            }
        }

        if req_err {
            return;
        }

        if let Some(br) = bind_reply {
            if req_id == self.bind_req_id && self.state == ConnState::BindingService {
                self.handle_bind_reply(br);
            }
            return;
        }

        if let Some(ir) = invoke_reply {
            let mut success = false;
            let mut reply_proto: &[u8] = &[];
            let mut rr = PbReader::new(ir);
            while let Some((field, wt)) = rr.next_tag() {
                match (field, wt) {
                    (1, WireType::Varint) => success = rr.read_varint().unwrap_or(0) != 0,
                    (3, WireType::Len) => reply_proto = rr.read_bytes().unwrap_or(&[]),
                    _ => {
                        if !rr.skip(wt) {
                            break;
                        }
                    }
                }
            }
            if !success {
                if req_id == self.init_req_id {
                    self.disconnect();
                }
                return;
            }
            if req_id == self.init_req_id && self.state == ConnState::Initializing {
                self.handle_init_reply(reply_proto);
            } else if req_id == self.async_cmd_req_id {
                self.handle_async_cmd(reply_proto, events);
            }
        }
    }

    fn handle_bind_reply(&mut self, bytes: &[u8]) {
        let mut success = false;
        let mut service_id = 0u32;
        let mut r = PbReader::new(bytes);
        while let Some((field, wt)) = r.next_tag() {
            match (field, wt) {
                (1, WireType::Varint) => success = r.read_varint().unwrap_or(0) != 0,
                (2, WireType::Varint) => service_id = r.read_varint().unwrap_or(0) as u32,
                (3, WireType::Len) => {
                    if let Some(mb) = r.read_bytes() {
                        let mut mid = 0u32;
                        let mut mname = String::new();
                        let mut mr = PbReader::new(mb);
                        while let Some((mf, mwt)) = mr.next_tag() {
                            match (mf, mwt) {
                                (1, WireType::Varint) => mid = mr.read_varint().unwrap_or(0) as u32,
                                (2, WireType::Len) => {
                                    if let Some(s) = mr.read_str() {
                                        mname = s.to_string();
                                    }
                                }
                                _ => {
                                    if !mr.skip(mwt) {
                                        break;
                                    }
                                }
                            }
                        }
                        const MAX_IPC_METHODS: usize = 128;
                        if !mname.is_empty() && self.methods.len() < MAX_IPC_METHODS {
                            self.methods.insert(mname, mid);
                        }
                    }
                }
                _ => {
                    if !r.skip(wt) {
                        break;
                    }
                }
            }
        }
        if !success || service_id == 0 {
            self.disconnect();
            return;
        }
        self.service_id = service_id;
        self.send_initialize_and_async_cmd();
    }

    fn handle_init_reply(&mut self, bytes: &[u8]) {
        let mut r = PbReader::new(bytes);
        while let Some((field, wt)) = r.next_tag() {
            match (field, wt) {
                (3, WireType::Varint) => {
                    self.use_shmem_emulation = r.read_varint().unwrap_or(0) != 0;
                }
                _ => {
                    if !r.skip(wt) {
                        break;
                    }
                }
            }
        }
        self.state = ConnState::Ready;
        self.register_data_sources();
    }

    fn handle_async_cmd(&mut self, bytes: &[u8], events: &mut Vec<IpcEvent>) {
        let mut r = PbReader::new(bytes);
        while let Some((field, wt)) = r.next_tag() {
            match (field, wt) {
                // setup_tracing = 3
                (3, WireType::Len) => {
                    if let Some(st) = r.read_bytes() {
                        self.handle_setup_tracing(st);
                    }
                }
                // setup_data_source = 6 (optional pre-setup; we act on StartDataSource)
                (6, WireType::Len) => {
                    let _ = r.read_bytes();
                }
                // start_data_source = 1
                (1, WireType::Len) => {
                    if let Some(sd) = r.read_bytes() {
                        self.handle_start_data_source(sd, events);
                    }
                }
                // stop_data_source = 2
                (2, WireType::Len) => {
                    if let Some(sd) = r.read_bytes() {
                        self.handle_stop_data_source(sd, events);
                    }
                }
                // flush = 5
                (5, WireType::Len) => {
                    if let Some(fl) = r.read_bytes() {
                        self.handle_flush_cmd(fl, events);
                    }
                }
                // clear_incremental_state = 7
                (7, WireType::Len) => {
                    if let Some(cl) = r.read_bytes() {
                        self.handle_clear_incremental_state(cl, events);
                    }
                }
                _ => {
                    if !r.skip(wt) {
                        break;
                    }
                }
            }
        }
    }

    fn handle_setup_tracing(&mut self, bytes: &[u8]) {
        let mut page_size_kb = 4u32;
        let mut r = PbReader::new(bytes);
        while let Some((field, wt)) = r.next_tag() {
            match (field, wt) {
                (1, WireType::Varint) => {
                    if let Some(v) = r.read_varint() {
                        page_size_kb = v as u32;
                    }
                }
                _ => {
                    if !r.skip(wt) {
                        break;
                    }
                }
            }
        }
        // Flush/drop any active chunks pointing into the old SMB BEFORE replacing `self.smb`,
        // otherwise a smaller replacement memfd would cause OOB writes on stale `page_idx`s.
        if let Some(ref old_smb) = self.smb {
            for inst in &mut self.instances {
                inst.flush_chunk(old_smb, &mut self.pending_moves);
                inst.needs_preamble = true;
            }
        } else {
            for inst in &mut self.instances {
                inst.chunk = None;
                inst.needs_preamble = true;
            }
        }
        self.pending_moves.clear();
        if self.use_shmem_emulation {
            self.smb = Some(SmbPool::emulated(page_size_kb));
        } else if let Some(fd) = self.rx_fds.pop_front() {
            self.smb = SmbPool::from_fd(fd, page_size_kb);
            if self.smb.is_none() {
                self.disconnect();
            }
        }
    }

    fn handle_start_data_source(&mut self, bytes: &[u8], events: &mut Vec<IpcEvent>) {
        let mut instance_id = 0u64;
        let mut cfg_bytes: &[u8] = &[];
        let mut r = PbReader::new(bytes);
        while let Some((field, wt)) = r.next_tag() {
            match (field, wt) {
                (1, WireType::Varint) => instance_id = r.read_varint().unwrap_or(0),
                (2, WireType::Len) => cfg_bytes = r.read_bytes().unwrap_or(&[]),
                _ => {
                    if !r.skip(wt) {
                        break;
                    }
                }
            }
        }
        let cfg = parse_data_source_config(cfg_bytes);
        let (kind, level) = match cfg.name.as_str() {
            "track_event" => {
                let lvl = match cfg.track_event_cfg {
                    Some(ref f) => f.effective_level(self.env_level_cap),
                    None => self.env_level_cap.unwrap_or(TraceLevel::Tile),
                };
                (DataSourceKind::TrackEvent, lvl)
            }
            "gpu.renderstages" => (DataSourceKind::GpuRenderStages, TraceLevel::Frame),
            _ => {
                self.send_notify_started(instance_id);
                return;
            }
        };

        // Release any active SMB chunk on a stale duplicate instance before removing it.
        if let Some(ref smb) = self.smb {
            for inst in &mut self.instances {
                if inst.instance_id == instance_id {
                    inst.flush_chunk(smb, &mut self.pending_moves);
                }
            }
        }
        self.instances.retain(|i| i.instance_id != instance_id);

        const MAX_ACTIVE_INSTANCES: usize = 64;
        if level != TraceLevel::Off && self.instances.len() < MAX_ACTIVE_INSTANCES {
            let writer_id = self.alloc_writer_id();
            let mut reg = PbBuf::with_capacity(16);
            reg.write_uint32(1, writer_id as u32);
            reg.write_uint32(2, cfg.target_buffer);
            let _ = self.invoke_method("RegisterTraceWriter", &reg, true);

            self.instances.push(ActiveInstance::new(
                instance_id,
                kind,
                cfg.target_buffer,
                writer_id,
                level,
            ));
            events.push(IpcEvent::EmitPreamble(vec![instance_id]));
            events.push(IpcEvent::StateChanged);
        }

        self.send_notify_started(instance_id);
    }

    fn handle_stop_data_source(&mut self, bytes: &[u8], events: &mut Vec<IpcEvent>) {
        let mut instance_id = 0u64;
        let mut r = PbReader::new(bytes);
        while let Some((field, wt)) = r.next_tag() {
            match (field, wt) {
                (1, WireType::Varint) => instance_id = r.read_varint().unwrap_or(0),
                _ => {
                    if !r.skip(wt) {
                        break;
                    }
                }
            }
        }
        if let Some(pos) = self
            .instances
            .iter()
            .position(|i| i.instance_id == instance_id)
        {
            let mut inst = self.instances.remove(pos);
            if let Some(ref smb) = self.smb {
                inst.flush_chunk(smb, &mut self.pending_moves);
            }
            self.commit_pending(None);

            let mut unreg = PbBuf::with_capacity(12);
            unreg.write_uint32(1, inst.writer_id as u32);
            let _ = self.invoke_method("UnregisterTraceWriter", &unreg, true);
            events.push(IpcEvent::StateChanged);
        }
        self.send_notify_stopped(instance_id);
    }

    fn handle_flush_cmd(&mut self, bytes: &[u8], events: &mut Vec<IpcEvent>) {
        let mut req_id = 0u64;
        let mut ds_ids = Vec::new();
        let mut r = PbReader::new(bytes);
        while let Some((field, wt)) = r.next_tag() {
            match (field, wt) {
                (1, WireType::Varint) => {
                    if let Some(v) = r.read_varint() {
                        ds_ids.push(v);
                    }
                }
                (1, WireType::Len) => {
                    // Packed repeated uint64 (defensive)
                    if let Some(b) = r.read_bytes() {
                        let mut pr = PbReader::new(b);
                        while let Some(v) = pr.read_varint() {
                            ds_ids.push(v);
                        }
                    }
                }
                (2, WireType::Varint) => req_id = r.read_varint().unwrap_or(0),
                _ => {
                    if !r.skip(wt) {
                        break;
                    }
                }
            }
        }
        events.push(IpcEvent::FlushRequested {
            request_id: req_id,
            instance_ids: ds_ids,
        });
    }

    fn handle_clear_incremental_state(&mut self, bytes: &[u8], events: &mut Vec<IpcEvent>) {
        let mut ds_ids = Vec::new();
        let mut r = PbReader::new(bytes);
        while let Some((field, wt)) = r.next_tag() {
            match (field, wt) {
                (1, WireType::Varint) => {
                    if let Some(v) = r.read_varint() {
                        ds_ids.push(v);
                    }
                }
                (1, WireType::Len) => {
                    if let Some(b) = r.read_bytes() {
                        let mut pr = PbReader::new(b);
                        while let Some(v) = pr.read_varint() {
                            ds_ids.push(v);
                        }
                    }
                }
                _ => {
                    if !r.skip(wt) {
                        break;
                    }
                }
            }
        }
        let mut to_reemit = Vec::new();
        for inst in &mut self.instances {
            if ds_ids.is_empty() || ds_ids.contains(&inst.instance_id) {
                inst.needs_preamble = true;
                to_reemit.push(inst.instance_id);
            }
        }
        if !to_reemit.is_empty() {
            events.push(IpcEvent::EmitPreamble(to_reemit));
        }
    }

    fn send_notify_started(&mut self, instance_id: u64) {
        let mut req = PbBuf::with_capacity(16);
        req.write_uint64(1, instance_id);
        let _ = self.invoke_method("NotifyDataSourceStarted", &req, true);
    }

    fn send_notify_stopped(&mut self, instance_id: u64) {
        let mut req = PbBuf::with_capacity(16);
        req.write_uint64(1, instance_id);
        let _ = self.invoke_method("NotifyDataSourceStopped", &req, true);
    }

    fn alloc_writer_id(&mut self) -> u16 {
        let id = self.next_writer_id;
        self.next_writer_id = self.next_writer_id.wrapping_add(1);
        if self.next_writer_id == 0 {
            self.next_writer_id = 1;
        }
        id
    }

    /// Return IDs of active instances whose `needs_preamble` flag is set and clear it.
    pub(super) fn take_instances_needing_preamble(&mut self) -> Vec<(u64, DataSourceKind)> {
        let mut out = Vec::new();
        for inst in &mut self.instances {
            if inst.needs_preamble {
                inst.needs_preamble = false;
                out.push((inst.instance_id, inst.kind));
            }
        }
        out
    }

    pub(super) fn instance_kind(&self, instance_id: u64) -> Option<DataSourceKind> {
        self.instances
            .iter()
            .find(|i| i.instance_id == instance_id)
            .map(|i| i.kind)
    }

    /// Write a `TracePacket` (with optional sequence-header flags appended if needed)
    /// to a specific active instance.
    pub(super) fn write_packet_to_instance(&mut self, instance_id: u64, pkt: &PbBuf) {
        let Some(ref mut smb) = self.smb else {
            return;
        };
        let Some(inst) = self
            .instances
            .iter_mut()
            .find(|i| i.instance_id == instance_id)
        else {
            return;
        };
        let data = pkt.as_slice();
        if inst.first_packet_pending || inst.dropped_since_last {
            let mut augmented = PbBuf::with_capacity(data.len() + 16);
            augmented.extend_raw(data);
            if inst.first_packet_pending {
                augmented.write_uint32(87, 1); // first_packet_on_sequence = true
            }
            if inst.dropped_since_last {
                // DATA_LOSS_PRESENT (1) | DATA_LOSS_SMB_FULL (256)
                augmented.write_uint32(42, 1 | 256);
            }
            if inst.write_packet(smb, augmented.as_slice(), &mut self.pending_moves) {
                inst.first_packet_pending = false;
                inst.dropped_since_last = false;
            }
        } else {
            let _ = inst.write_packet(smb, data, &mut self.pending_moves);
        }
    }

    /// Broadcast a `TracePacket` to every active instance of `kind` (and meeting `min_level`).
    pub(super) fn write_packet_to_kind(
        &mut self,
        kind: DataSourceKind,
        min_level: TraceLevel,
        pkt: &PbBuf,
    ) {
        let Some(ref mut smb) = self.smb else {
            return;
        };
        let data = pkt.as_slice();
        for inst in &mut self.instances {
            if inst.kind != kind || inst.level < min_level {
                continue;
            }
            if inst.first_packet_pending || inst.dropped_since_last {
                let mut augmented = PbBuf::with_capacity(data.len() + 16);
                augmented.extend_raw(data);
                if inst.first_packet_pending {
                    augmented.write_uint32(87, 1);
                }
                if inst.dropped_since_last {
                    augmented.write_uint32(42, 1 | 256);
                }
                if inst.write_packet(smb, augmented.as_slice(), &mut self.pending_moves) {
                    inst.first_packet_pending = false;
                    inst.dropped_since_last = false;
                }
            } else {
                let _ = inst.write_packet(smb, data, &mut self.pending_moves);
            }
        }
    }

    /// Flush open SMB chunks for matching instances (or all if `instance_ids` is empty)
    /// and send `CommitData` (with optional `flush_request_id`).
    pub(super) fn flush_and_commit(&mut self, instance_ids: &[u64], flush_request_id: Option<u64>) {
        if let Some(ref smb) = self.smb {
            for inst in &mut self.instances {
                if instance_ids.is_empty() || instance_ids.contains(&inst.instance_id) {
                    inst.flush_chunk(smb, &mut self.pending_moves);
                }
            }
        }
        self.commit_pending(flush_request_id);
    }

    /// Send any completed chunks currently queued in `pending_moves` (and optional flush ack).
    pub(super) fn commit_pending(&mut self, flush_request_id: Option<u64>) {
        if self.pending_moves.is_empty() && flush_request_id.is_none() {
            return;
        }
        if self.fd < 0 {
            self.pending_moves.clear();
            return;
        }
        let moves = core::mem::take(&mut self.pending_moves);
        let mut req = PbBuf::with_capacity(32 + moves.len() * 16);
        for m in &moves {
            req.write_msg(1, |cm| {
                cm.write_uint32(1, m.page);
                cm.write_uint32(2, m.chunk);
                cm.write_uint32(3, m.target_buffer);
                if let Some(ref d) = m.data {
                    cm.write_bytes(4, d);
                }
            });
        }
        if let Some(fid) = flush_request_id {
            req.write_uint64(3, fid);
        }
        let _ = self.invoke_method("CommitData", &req, true);
    }
}

fn connect_unix_socket(path: &str) -> Option<RawFd> {
    let cpath = CString::new(path).ok()?;
    let bytes = cpath.as_bytes_with_nul();

    #[cfg(any(target_os = "linux", target_os = "android"))]
    let sock_type = libc::SOCK_STREAM | libc::SOCK_CLOEXEC;
    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    let sock_type = libc::SOCK_STREAM;

    let fd = unsafe { libc::socket(libc::AF_UNIX, sock_type, 0) };
    if fd < 0 {
        return None;
    }

    let mut addr: libc::sockaddr_un = unsafe { core::mem::zeroed() };
    addr.sun_family = libc::AF_UNIX as libc::sa_family_t;
    if bytes.len() > addr.sun_path.len() {
        unsafe {
            libc::close(fd);
        }
        return None;
    }
    unsafe {
        core::ptr::copy_nonoverlapping(
            bytes.as_ptr(),
            addr.sun_path.as_mut_ptr() as *mut u8,
            bytes.len(),
        );
    }
    let addr_len = core::mem::size_of::<libc::sockaddr_un>() as libc::socklen_t;
    let rc = unsafe {
        libc::connect(
            fd,
            &addr as *const libc::sockaddr_un as *const libc::sockaddr,
            addr_len,
        )
    };
    if rc != 0 {
        unsafe {
            libc::close(fd);
        }
        return None;
    }
    Some(fd)
}

/// Exercises protobuf wire decoding (`PbReader`), `DataSourceConfig`, and `TrackEventFilter`
/// parsing on untrusted bytes without touching sockets or OS FDs.
pub(crate) fn fuzz_probe_ipc_bytes(data: &[u8]) {
    let _ = parse_data_source_config(data);
    let filter = TrackEventFilter::parse(data);
    let _ = filter.effective_level(None);
    let _ = filter.effective_level(Some(TraceLevel::Frame));
    let mut r = PbReader::new(data);
    let mut steps = 0usize;
    while let Some((_, wt)) = r.next_tag() {
        steps += 1;
        if steps > 4096 || !r.skip(wt) {
            break;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn track_event_filter_category_and_tag_rules() {
        // Default config: all non-slow/debug categories enabled -> Tile level.
        let def = TrackEventFilter::default();
        assert_eq!(def.effective_level(None), TraceLevel::Tile);
        assert_eq!(
            def.effective_level(Some(TraceLevel::Frame)),
            TraceLevel::Frame
        );

        // Explicitly disable all categories, enable only "vrooom.api" -> Frame level.
        let mut pb = PbBuf::with_capacity(64);
        pb.write_str(1, "*"); // disabled_categories
        pb.write_str(2, "vrooom.api"); // enabled_categories
        let f_frame = TrackEventFilter::parse(pb.as_slice());
        assert_eq!(f_frame.effective_level(None), TraceLevel::Frame);

        // Explicitly disable all categories, enable unrelated category -> Off.
        let mut pb2 = PbBuf::with_capacity(64);
        pb2.write_str(1, "*");
        pb2.write_str(2, "chromium.viz");
        let f_off = TrackEventFilter::parse(pb2.as_slice());
        assert_eq!(f_off.effective_level(None), TraceLevel::Off);

        // Explicitly enable "vrooom.verbose" (slow/debug tag) -> All level.
        let mut pb3 = PbBuf::with_capacity(64);
        pb3.write_str(2, "vrooom.verbose");
        let f_all = TrackEventFilter::parse(pb3.as_slice());
        assert_eq!(f_all.effective_level(None), TraceLevel::All);
    }

    #[test]
    fn duplicate_setup_tracing_clears_active_chunks_and_emulated_smb_is_safe() {
        // P1 & P2 regression: replacing SMB while an instance has an open chunk must flush/clear
        // `inst.chunk` so subsequent writes acquire from the new SMB cleanly.
        let mut client = TracedClient::new("/nonexistent".into(), None);
        client.use_shmem_emulation = true;
        let mut cfg = PbBuf::with_capacity(16);
        cfg.write_uint32(1, 4); // 4 KiB pages
        client.handle_setup_tracing(cfg.as_slice());
        client.instances.push(ActiveInstance::new(
            1,
            DataSourceKind::TrackEvent,
            0,
            1,
            TraceLevel::Tile,
        ));
        let mut pkt = PbBuf::with_capacity(32);
        pkt.write_uint64(8, 12345);
        client.write_packet_to_kind(DataSourceKind::TrackEvent, TraceLevel::Tile, &pkt);
        assert!(client.instances[0].chunk.is_some());

        // Second SetupTracing with a new page size must clear active chunk & pending_moves.
        let mut cfg2 = PbBuf::with_capacity(16);
        cfg2.write_uint32(1, 8);
        client.handle_setup_tracing(cfg2.as_slice());
        assert!(client.instances[0].chunk.is_none());
        assert!(client.instances[0].needs_preamble);
        assert!(client.pending_moves.is_empty());

        client.write_packet_to_kind(DataSourceKind::TrackEvent, TraceLevel::Tile, &pkt);
        assert!(client.instances[0].chunk.is_some());
    }

    #[cfg(any(target_os = "linux", target_os = "android"))]
    #[test]
    fn smb_from_fd_rejects_unsealed_memfd_and_accepts_shrink_sealed() {
        // P4 regression: unsealed memfd could be shrunk by peer causing SIGBUS.
        let cname = CString::new("vrooom_test_smb").unwrap();
        let fd_unsealed = unsafe {
            libc::memfd_create(cname.as_ptr(), libc::MFD_CLOEXEC | libc::MFD_ALLOW_SEALING)
        };
        assert!(fd_unsealed >= 0);
        assert_eq!(unsafe { libc::ftruncate(fd_unsealed, 16384) }, 0);
        assert!(
            SmbPool::from_fd(fd_unsealed, 4).is_none(),
            "unsealed memfd without F_SEAL_SHRINK must be rejected"
        );

        let fd_sealed = unsafe {
            libc::memfd_create(cname.as_ptr(), libc::MFD_CLOEXEC | libc::MFD_ALLOW_SEALING)
        };
        assert!(fd_sealed >= 0);
        assert_eq!(unsafe { libc::ftruncate(fd_sealed, 16384) }, 0);
        assert_eq!(
            unsafe { libc::fcntl(fd_sealed, libc::F_ADD_SEALS, libc::F_SEAL_SHRINK) },
            0
        );
        let pool = SmbPool::from_fd(fd_sealed, 4);
        assert!(pool.is_some(), "F_SEAL_SHRINK memfd must be accepted");
    }
}
