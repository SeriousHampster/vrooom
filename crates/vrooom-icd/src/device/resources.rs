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

//! Device resource states: command pools, memory (udmabuf/AHB), buffers, shaders,
//! samplers, descriptor layouts/pools/sets/templates, caches, and pipelines.

use super::*;

pub struct CommandPoolState {
    #[allow(dead_code)]
    pub queue_family_index: u32,
    #[allow(dead_code)]
    pub flags: sys::VkCommandPoolCreateFlags,
    /// Raw addresses of all live `VrooomCommandBuffer` allocations owned by this pool so
    /// `vkResetCommandPool` resets them and `vkDestroyCommandPool` frees any unfreed CBs.
    pub allocated_cbs: Vec<usize>,
}

/// Host-backed "Virtual VRAM" allocation created via `mmap(MAP_ANONYMOUS)`
/// Locked per-plane pointer & strides from Android `AHardwareBuffer_lockPlanes`.
#[derive(Copy, Clone, Default)]
pub struct AhbLockedPlane {
    pub ptr: *mut u8,
    pub row_stride: u32,
    pub pixel_stride: u32,
}

/// Token header flag on `CmdOpcode::PipelineBarrier` / `PipelineBarrier2` indicating an external
/// queue-family acquire (`VK_QUEUE_FAMILY_EXTERNAL` / `VK_QUEUE_FAMILY_FOREIGN_EXT`) or host write
/// barrier that must invalidate the shared RO uncached-texture tile cache.
pub const BARRIER_FLAG_EXTERNAL_ACQUIRE: u16 = 1;

/// (ready to also back imported `dma-buf` fds in Milestone 3).
pub struct DeviceMemoryState {
    pub ptr: *mut u8,
    pub size: usize,
    pub mapped: bool,
    pub fd: Option<i32>,
    pub ahb: *mut c_void,
    pub ahb_locked: bool,
    pub ahb_planes: [AhbLockedPlane; 3],
    pub ahb_plane_count: u8,
    pub ahb_format: u32,
    pub ahb_stride_pixels: u32,
    pub memory_object_id: u64,
    tracked_budget_key: SharedBudgetKey,
    pub imported: bool,
    pub is_uncached_external: bool,
    range_registered: AtomicBool,
}

unsafe impl Send for DeviceMemoryState {}
unsafe impl Sync for DeviceMemoryState {}

#[repr(C)]
pub(super) struct UdmabufCreate {
    pub(super) memfd: u32,
    pub(super) flags: u32,
    pub(super) offset: u64,
    pub(super) size: u64,
}

pub(super) const UDMABUF_FLAGS_CLOEXEC: u32 = 0x01;
pub(super) const UDMABUF_CREATE_IOCTL: libc::c_ulong = 0x4018_7542;
#[cfg(target_env = "gnu")]
type IoctlRequest = libc::c_ulong;
#[cfg(not(target_env = "gnu"))]
type IoctlRequest = libc::c_int;

/// Typed deduplication key for `VK_EXT_memory_budget` shared/imported memory refcounting,
/// keeping `(st_dev, st_ino)` file descriptors and Android `AHardwareBuffer` pointers disjoint.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
enum SharedBudgetKey {
    None,
    Fd {
        dev: u64,
        ino: u64,
    },
    #[cfg(target_os = "android")]
    Ahb(u64),
}

/// Live device-memory bytes tracked across all `DeviceMemoryState` instances for `VK_EXT_memory_budget`.
static TOTAL_ALLOCATED_MEM_BYTES: AtomicU64 = AtomicU64::new(0);
/// Refcount table deduplicating external/shared memory objects (exported + re-imported FDs or
/// AHBs) so they are not double-counted in `VK_EXT_memory_budget` `heapUsage`.
static SHARED_MEM_BUDGET_REFS: std::sync::OnceLock<Mutex<HashMap<SharedBudgetKey, (usize, u64)>>> =
    std::sync::OnceLock::new();

#[inline]
fn add_budget_bytes(bytes: u64) {
    TOTAL_ALLOCATED_MEM_BYTES.fetch_add(bytes, Ordering::Relaxed);
}

#[inline]
fn sub_budget_bytes(bytes: u64) {
    let mut cur = TOTAL_ALLOCATED_MEM_BYTES.load(Ordering::Relaxed);
    while let Err(next) = TOTAL_ALLOCATED_MEM_BYTES.compare_exchange_weak(
        cur,
        cur.saturating_sub(bytes),
        Ordering::Relaxed,
        Ordering::Relaxed,
    ) {
        cur = next;
    }
}

fn track_budget_alloc(budget_key: SharedBudgetKey, bytes: u64) {
    if bytes == 0 {
        return;
    }
    if budget_key == SharedBudgetKey::None {
        add_budget_bytes(bytes);
        return;
    }
    let map = SHARED_MEM_BUDGET_REFS.get_or_init(|| Mutex::new(HashMap::new()));
    let mut g = map.lock().unpoisoned();
    match g.entry(budget_key) {
        std::collections::hash_map::Entry::Occupied(mut e) => {
            e.get_mut().0 += 1;
        }
        std::collections::hash_map::Entry::Vacant(e) => {
            e.insert((1, bytes));
            add_budget_bytes(bytes);
        }
    }
}

fn track_budget_free(budget_key: SharedBudgetKey, bytes: u64) {
    if bytes == 0 {
        return;
    }
    if budget_key == SharedBudgetKey::None {
        sub_budget_bytes(bytes);
        return;
    }
    if let Some(map) = SHARED_MEM_BUDGET_REFS.get() {
        let mut g = map.lock().unpoisoned();
        if let std::collections::hash_map::Entry::Occupied(mut e) = g.entry(budget_key) {
            let entry = e.get_mut();
            if entry.0 <= 1 {
                let tracked_sz = entry.1;
                e.remove();
                sub_budget_bytes(tracked_sz);
            } else {
                entry.0 -= 1;
            }
            return;
        }
    }
    sub_budget_bytes(bytes);
}

#[inline]
pub fn total_allocated_memory_bytes() -> u64 {
    TOTAL_ALLOCATED_MEM_BYTES.load(Ordering::Relaxed)
}

impl DeviceMemoryState {
    pub fn allocate(size: usize) -> Option<Self> {
        let alloc_size = try_align_up_page(size)?;
        let ptr = unsafe {
            libc::mmap(
                core::ptr::null_mut(),
                alloc_size,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if ptr == libc::MAP_FAILED || ptr.is_null() {
            return None;
        }
        vrooom_jit::register_device_memory_range(ptr as u64, alloc_size as u64);
        track_budget_alloc(SharedBudgetKey::None, alloc_size as u64);
        Some(Self {
            ptr: ptr as *mut u8,
            size: alloc_size,
            mapped: false,
            fd: None,
            ahb: core::ptr::null_mut(),
            ahb_locked: false,
            ahb_planes: [AhbLockedPlane::default(); 3],
            ahb_plane_count: 0,
            ahb_format: 0,
            ahb_stride_pixels: 0,
            memory_object_id: 0,
            tracked_budget_key: SharedBudgetKey::None,
            imported: false,
            is_uncached_external: false,
            range_registered: AtomicBool::new(true),
        })
    }

    pub fn allocate_exportable(size: usize) -> Option<Self> {
        let alloc_size = try_align_up_page(size)?;
        let name = c"vrooom_vk_mem";
        let fd = unsafe {
            libc::syscall(
                libc::SYS_memfd_create,
                name.as_ptr(),
                libc::MFD_CLOEXEC | libc::MFD_ALLOW_SEALING,
            ) as i32
        };
        if fd < 0 {
            return None;
        }
        if unsafe { libc::ftruncate(fd, alloc_size as libc::off_t) } != 0 {
            unsafe { libc::close(fd) };
            return None;
        }
        unsafe {
            let _ = libc::fcntl(
                fd,
                libc::F_ADD_SEALS,
                libc::F_SEAL_SHRINK | libc::F_SEAL_GROW | libc::F_SEAL_SEAL,
            );
        }
        let ptr = unsafe {
            libc::mmap(
                core::ptr::null_mut(),
                alloc_size,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                fd,
                0,
            )
        };
        if ptr == libc::MAP_FAILED || ptr.is_null() {
            unsafe { libc::close(fd) };
            return None;
        }
        let mut st: libc::stat = unsafe { core::mem::zeroed() };
        let (mem_id, budget_key) = if unsafe { libc::fstat(fd, &mut st) } == 0 && st.st_ino != 0 {
            (
                st.st_ino as u64,
                SharedBudgetKey::Fd {
                    dev: st.st_dev as u64,
                    ino: st.st_ino as u64,
                },
            )
        } else {
            (0, SharedBudgetKey::None)
        };
        vrooom_jit::register_device_memory_range(ptr as u64, alloc_size as u64);
        track_budget_alloc(budget_key, alloc_size as u64);
        Some(Self {
            ptr: ptr as *mut u8,
            size: alloc_size,
            mapped: false,
            fd: Some(fd),
            ahb: core::ptr::null_mut(),
            ahb_locked: false,
            ahb_planes: [AhbLockedPlane::default(); 3],
            ahb_plane_count: 0,
            ahb_format: 0,
            ahb_stride_pixels: 0,
            memory_object_id: mem_id,
            tracked_budget_key: budget_key,
            imported: false,
            is_uncached_external: false,
            range_registered: AtomicBool::new(true),
        })
    }

    pub fn import_fd(size: usize, fd: i32) -> Option<Self> {
        if fd < 0 {
            return None;
        }
        // Protect imported memfds against peer `ftruncate` shrink (`SIGBUS` on access) BEFORE
        // calling `fstat` / `lseek`, so the size read below cannot be shrunk between check and seal.
        // Non-memfd descriptors (dma-buf / regular files) return -1/EINVAL from `F_GET_SEALS`.
        #[cfg(any(target_os = "linux", target_os = "android"))]
        let seals = {
            let seals = unsafe { libc::fcntl(fd, libc::F_GET_SEALS) };
            if seals >= 0 && (seals & libc::F_SEAL_SHRINK) == 0 {
                let _ = unsafe { libc::fcntl(fd, libc::F_ADD_SEALS, libc::F_SEAL_SHRINK) };
                #[cfg(feature = "hardened")]
                {
                    let seals2 = unsafe { libc::fcntl(fd, libc::F_GET_SEALS) };
                    if seals2 < 0 || (seals2 & libc::F_SEAL_SHRINK) == 0 {
                        crate::stats::log_anomaly(
                            "import_fd",
                            &format!("rejecting unsealed memfd fd={fd} (missing F_SEAL_SHRINK)"),
                        );
                        return None;
                    }
                }
            }
            seals
        };
        let mut st: libc::stat = unsafe { core::mem::zeroed() };
        let fstat_ok = unsafe { libc::fstat(fd, &mut st) } == 0;
        // In hardened mode, reject unsealable regular files (which a peer could asynchronously
        // `ftruncate` to trigger `SIGBUS`), while permitting immutable kernel `dma-buf` FDs
        // (`ANON_INODE_FS_MAGIC = 0x09041934`) and character devices (e.g. Android ashmem).
        #[cfg(all(any(target_os = "linux", target_os = "android"), feature = "hardened"))]
        if seals < 0 && fstat_ok && (st.st_mode & libc::S_IFMT) == libc::S_IFREG {
            const ANON_INODE_FS_MAGIC: i64 = 0x0904_1934;
            let mut sfs: libc::statfs = unsafe { core::mem::zeroed() };
            let is_anon_inode = unsafe { libc::fstatfs(fd, &mut sfs) } == 0
                && (sfs.f_type as i64) == ANON_INODE_FS_MAGIC;
            if !is_anon_inode {
                crate::stats::log_anomaly(
                    "import_fd",
                    &format!(
                        "rejecting unsealable regular file fd={fd} (f_type={:#x}) in hardened mode",
                        sfs.f_type
                    ),
                );
                return None;
            }
        }
        #[cfg(all(
            any(target_os = "linux", target_os = "android"),
            not(feature = "hardened")
        ))]
        let _ = seals;
        let (mut file_size, mem_id, budget_key) = if fstat_ok {
            let key = if st.st_ino != 0 {
                SharedBudgetKey::Fd {
                    dev: st.st_dev as u64,
                    ino: st.st_ino as u64,
                }
            } else {
                SharedBudgetKey::None
            };
            (
                if st.st_size > 0 {
                    st.st_size as usize
                } else {
                    0
                },
                st.st_ino as u64,
                key,
            )
        } else {
            (0, 0, SharedBudgetKey::None)
        };
        if file_size == 0 {
            let end = unsafe { libc::lseek(fd, 0, libc::SEEK_END) };
            if end > 0 {
                let _ = unsafe { libc::lseek(fd, 0, libc::SEEK_SET) };
                file_size = end as usize;
            }
        }
        // Reject 0-byte regular files/memfds so `mmap` never maps pages past EOF (SIGBUS).
        if file_size == 0 && fstat_ok && (st.st_mode & libc::S_IFMT) == libc::S_IFREG {
            return None;
        }
        // Never request an mmap length exceeding an imported dma-buf's actual size
        // (dma-buf mmap fails with EINVAL if len > dmabuf->size, e.g. under 16KB page rounding).
        let map_size = if file_size > 0 {
            file_size
        } else {
            try_align_up_page(size)?
        };
        let ptr = unsafe {
            libc::mmap(
                core::ptr::null_mut(),
                map_size,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                fd,
                0,
            )
        };
        if ptr == libc::MAP_FAILED || ptr.is_null() {
            let err = std::io::Error::last_os_error();
            crate::stats::log_anomaly(
                "import_fd",
                &format!(
                    "mmap failed: fd={fd} req_size={size} file_size={file_size} map_size={map_size} err={err}"
                ),
            );
            return None;
        }
        vrooom_jit::register_device_memory_range(ptr as u64, map_size as u64);
        track_budget_alloc(budget_key, map_size as u64);
        Some(Self {
            ptr: ptr as *mut u8,
            size: map_size,
            mapped: false,
            fd: Some(fd),
            ahb: core::ptr::null_mut(),
            ahb_locked: false,
            ahb_planes: [AhbLockedPlane::default(); 3],
            ahb_plane_count: 0,
            ahb_format: 0,
            ahb_stride_pixels: 0,
            memory_object_id: mem_id,
            tracked_budget_key: budget_key,
            imported: true,
            is_uncached_external: false,
            range_registered: AtomicBool::new(true),
        })
    }

    #[cfg(target_os = "android")]
    pub fn from_ahb_planes(
        ptr: *mut u8,
        size: usize,
        ahb: *mut c_void,
        ahb_planes: [AhbLockedPlane; 3],
        ahb_plane_count: u8,
        ahb_format: u32,
        ahb_stride_pixels: u32,
        ahb_locked: bool,
        fd: Option<i32>,
    ) -> Self {
        let is_uncached_external = ahb_plane_count <= 1
            && ahb_format != crate::android::AHARDWAREBUFFER_FORMAT_BLOB
            && !crate::android::is_ycbcr_ahb_format(ahb_format);
        let ahb_id = ahb as u64;
        let budget_key = if ahb_id != 0 {
            SharedBudgetKey::Ahb(ahb_id)
        } else {
            SharedBudgetKey::None
        };
        vrooom_jit::register_device_memory_range(ptr as u64, size as u64);
        track_budget_alloc(budget_key, size as u64);
        Self {
            ptr,
            size,
            mapped: false,
            fd,
            ahb,
            ahb_locked,
            ahb_planes,
            ahb_plane_count,
            ahb_format,
            ahb_stride_pixels,
            memory_object_id: ahb_id,
            tracked_budget_key: budget_key,
            imported: true,
            is_uncached_external,
            range_registered: AtomicBool::new(true),
        }
    }

    /// Returns true when `/dev/udmabuf` can actually be opened for exporting memfds as real `dma-buf` FDs.
    pub fn udmabuf_available() -> bool {
        static AVAIL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *AVAIL.get_or_init(|| {
            let fd =
                unsafe { libc::open(c"/dev/udmabuf".as_ptr(), libc::O_RDWR | libc::O_CLOEXEC) };
            if fd >= 0 {
                unsafe { libc::close(fd) };
                true
            } else {
                false
            }
        })
    }

    pub fn export_fd(&self, handle_type: sys::VkExternalMemoryHandleTypeFlagBits) -> Option<i32> {
        let fd = self.fd?;
        if handle_type == sys::VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT {
            // An imported non-memfd descriptor (`F_GET_SEALS < 0`) is already a real dma-buf FD;
            // duplicate it directly instead of passing it to `/dev/udmabuf`.
            #[cfg(any(target_os = "linux", target_os = "android"))]
            let is_memfd = unsafe { libc::fcntl(fd, libc::F_GET_SEALS) } >= 0;
            #[cfg(not(any(target_os = "linux", target_os = "android")))]
            let is_memfd = !self.imported;
            if !is_memfd {
                let dup = unsafe { libc::fcntl(fd, libc::F_DUPFD_CLOEXEC, 0) };
                return (dup >= 0).then_some(dup);
            }
            let udev =
                unsafe { libc::open(c"/dev/udmabuf".as_ptr(), libc::O_RDWR | libc::O_CLOEXEC) };
            if udev < 0 {
                // Never silently return a raw memfd when a real dma-buf FD was requested.
                return None;
            }
            let req = UdmabufCreate {
                memfd: fd as u32,
                flags: UDMABUF_FLAGS_CLOEXEC,
                offset: 0,
                size: self.size as u64,
            };
            let dmabuf_fd =
                unsafe { libc::ioctl(udev, UDMABUF_CREATE_IOCTL as IoctlRequest, &req) };
            unsafe { libc::close(udev) };
            return (dmabuf_fd >= 0).then_some(dmabuf_fd);
        }
        let dup = unsafe { libc::fcntl(fd, libc::F_DUPFD_CLOEXEC, 0) };
        (dup >= 0).then_some(dup)
    }
}

impl DeviceMemoryState {
    /// Unregisters this allocation's address range from `vrooom-jit` at most once so explicit
    /// pre-scrub unregistration followed by `Drop` never evicts an aliased live mapping.
    #[inline]
    pub fn unregister_range_once(&self) {
        if !self.ptr.is_null()
            && self.size > 0
            && self.range_registered.swap(false, Ordering::AcqRel)
        {
            vrooom_jit::unregister_device_memory_range(self.ptr as u64, self.size as u64);
        }
    }
}

impl Drop for DeviceMemoryState {
    fn drop(&mut self) {
        if self.size > 0 {
            track_budget_free(self.tracked_budget_key, self.size as u64);
        }
        self.unregister_range_once();
        #[cfg(target_os = "android")]
        if !self.ahb.is_null() {
            if self.ahb_locked {
                unsafe { crate::android::release_ahb_memory(self.ahb) };
                self.ahb = core::ptr::null_mut();
                self.ptr = core::ptr::null_mut();
                self.size = 0;
                return;
            }
            if !self.ptr.is_null() && self.size > 0 {
                unsafe {
                    libc::munmap(self.ptr as *mut c_void, self.size);
                }
            }
            if let Some(fd) = self.fd.take() {
                if fd >= 0 {
                    unsafe {
                        crate::android::dmabuf_sync_fd(fd, true);
                        libc::close(fd);
                    }
                }
            }
            unsafe { crate::android::release_ahb_ref_only(self.ahb) };
            self.ahb = core::ptr::null_mut();
            self.ptr = core::ptr::null_mut();
            self.size = 0;
            return;
        }
        if !self.ptr.is_null() && self.size > 0 {
            unsafe {
                libc::munmap(self.ptr as *mut c_void, self.size);
            }
        }
        if let Some(fd) = self.fd.take() {
            if fd >= 0 {
                unsafe { libc::close(fd) };
            }
        }
    }
}

#[derive(Copy, Clone)]
pub struct BufferState {
    pub size: u64,
    #[allow(dead_code)]
    pub usage: sys::VkBufferUsageFlags,
    pub protected: bool,
    pub bound_ptr: *mut u8,
    pub bound_size: u64,
}

unsafe impl Send for BufferState {}
unsafe impl Sync for BufferState {}

pub type ShaderCacheKey = (
    String,
    Vec<(u32, u64)>,
    Vec<(u32, u32, u32)>,
    Option<Arc<DbPipelineLayoutDesc>>,
);
pub type ComputeShaderCacheKey = (
    String,
    Vec<(u32, u64)>,
    Vec<(u32, u32, u32)>,
    u32,
    Option<Arc<DbPipelineLayoutDesc>>,
);

pub struct ShaderModuleState {
    pub words: Vec<u32>,
    pub vs_cache: Mutex<HashMap<ShaderCacheKey, Arc<CompiledVertexShader>>>,
    pub gs_cache: Mutex<HashMap<ShaderCacheKey, Arc<CompiledGeometryShader>>>,
    pub fs_cache: Mutex<HashMap<ShaderCacheKey, Arc<CompiledFragmentShader>>>,
    pub cs_cache: Mutex<HashMap<ComputeShaderCacheKey, Arc<CompiledComputeShader>>>,
}

impl ShaderModuleState {
    pub fn new(words: Vec<u32>) -> Self {
        Self {
            words,
            vs_cache: Mutex::new(HashMap::new()),
            gs_cache: Mutex::new(HashMap::new()),
            fs_cache: Mutex::new(HashMap::new()),
            cs_cache: Mutex::new(HashMap::new()),
        }
    }
}

#[derive(Copy, Clone)]
pub struct SamplerState(pub DescriptorSamplerBinding);

pub const MAX_INLINE_UBO_SLAB_BYTES: usize = 1024;

/// Per-binding descriptor resource-plane bitmask stored alongside binding remap entries so
/// split per-type dense slot spaces (`buf`, `img`, `samp`) never collide during
/// `vkCopyDescriptorSet`.
pub const DESC_KIND_BUF: u8 = 1 << 0;
pub const DESC_KIND_IMG: u8 = 1 << 1;
pub const DESC_KIND_SAMP: u8 = 1 << 2;
pub const DESC_KIND_INLINE: u8 = 1 << 3;
pub const DESC_KIND_ALL: u8 = DESC_KIND_BUF | DESC_KIND_IMG | DESC_KIND_SAMP;

#[inline(always)]
pub const fn descriptor_type_kind_mask(ty: sys::VkDescriptorType) -> u8 {
    match ty {
        sys::VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK => DESC_KIND_BUF | DESC_KIND_INLINE,
        sys::VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER
        | sys::VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
        | sys::VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC
        | sys::VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC
        | sys::VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR => DESC_KIND_BUF,
        sys::VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE
        | sys::VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
        | sys::VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT
        | sys::VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER
        | sys::VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER => DESC_KIND_IMG,
        sys::VK_DESCRIPTOR_TYPE_SAMPLER => DESC_KIND_SAMP,
        sys::VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER => DESC_KIND_IMG | DESC_KIND_SAMP,
        _ => DESC_KIND_ALL,
    }
}

#[derive(Clone)]
pub struct DescriptorSetLayoutState {
    pub id: u64,
    pub flags: sys::VkDescriptorSetLayoutCreateFlags,
    #[allow(dead_code)]
    pub binding_count: u32,
    /// Total descriptor-buffer byte size for this layout (aligned to `DB_OFFSET_ALIGNMENT`,
    /// `0` for `EMBEDDED_IMMUTABLE_SAMPLERS_BIT_EXT` or non-DB layouts).
    pub db_size: u64,
    /// Per-binding `VK_EXT_descriptor_buffer` layout metadata sorted ascending by `vk_binding`.
    pub db_bindings: Option<Arc<Vec<DbBindingDesc>>>,
    /// Driver-owned immutable sampler array for `EMBEDDED_IMMUTABLE_SAMPLERS_BIT_EXT` sets and
    /// regular `DESCRIPTOR_BUFFER_BIT_EXT` sets containing `pImmutableSamplers != NULL`.
    pub db_embedded_samplers: Option<Arc<[DescriptorSamplerBinding]>>,
    /// Dense buffer-slot indices (in Vulkan dynamic-offset binding order) that consume dynamic
    /// offsets. Pass 1b always places these at slots `< 48 < DESC_PAGE_SIZE` (Page 0).
    pub dynamic_bindings: [u32; MAX_DYNAMIC_BUFFERS_PER_SET],
    pub dynamic_count: usize,
    /// Immutable samplers baked into layout bindings (`VK_DESCRIPTOR_TYPE_SAMPLER` / `COMBINED_IMAGE_SAMPLER`).
    pub immutable_samplers: [Option<DescriptorSamplerBinding>; MAX_BINDINGS_PER_SET],
    /// Optional remapping from arbitrary/overlapping Vulkan binding numbers
    /// `(vk_binding, dense_base, count, kind_mask)` sorted ascending by `vk_binding`.
    /// Empty (`sparse_count == 0`) for standard dense 0..16 layouts.
    pub sparse_bindings: [(u32, u8, u8, u8); MAX_BINDINGS_PER_SET],
    pub sparse_count: u8,
    /// Extended binding remap `(vk_binding, dense_base, count, kind_mask)` sorted ascending by
    /// `vk_binding` for layouts with `> MAX_BINDINGS_PER_SET` slots/bindings or variable counts.
    pub ext_bindings: Option<Arc<Vec<(u32, u32, u32, u8)>>>,
    /// Immutable samplers for extended layouts `(dense_samp_slot, sampler)`.
    pub ext_immutable_samplers: Option<Arc<Vec<(u32, DescriptorSamplerBinding)>>>,
    /// Independent per-type descriptor slot capacities (using declared max count for variable
    /// bindings).
    pub total_buf_slots: u32,
    pub total_img_slots: u32,
    pub total_samp_slots: u32,
    /// `VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT` metadata (always the highest binding).
    pub has_variable_count: bool,
    pub variable_binding: u32,
    pub variable_base_slot: u32,
    pub variable_kind: u8,
    pub variable_is_inline: bool,
    /// Inline uniform block byte offset and byte size within a set's `MAX_INLINE_UBO_SLAB_BYTES` slab.
    pub inline_offsets: [u16; MAX_BINDINGS_PER_SET],
    pub inline_sizes: [u16; MAX_BINDINGS_PER_SET],
    pub inline_mask: u16,
    /// Every slot declared as `VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK` by the layout,
    /// whether or not it currently holds bytes (a variable inline block may have count 0).
    pub inline_declared_mask: u16,
    pub has_immutable_samplers: bool,
    /// True if any binding in this layout is `VK_DESCRIPTOR_TYPE_MUTABLE_EXT`.
    pub has_mutable_bindings: bool,
}

impl Default for DescriptorSetLayoutState {
    fn default() -> Self {
        Self {
            id: 0,
            flags: 0,
            binding_count: 0,
            db_size: 0,
            db_bindings: None,
            db_embedded_samplers: None,
            dynamic_bindings: [0; MAX_DYNAMIC_BUFFERS_PER_SET],
            dynamic_count: 0,
            immutable_samplers: [None; MAX_BINDINGS_PER_SET],
            sparse_bindings: [(0, 0, 0, 0); MAX_BINDINGS_PER_SET],
            sparse_count: 0,
            ext_bindings: None,
            ext_immutable_samplers: None,
            total_buf_slots: 0,
            total_img_slots: 0,
            total_samp_slots: 0,
            has_variable_count: false,
            variable_binding: 0,
            variable_base_slot: 0,
            variable_kind: 0,
            variable_is_inline: false,
            inline_offsets: [0; MAX_BINDINGS_PER_SET],
            inline_sizes: [0; MAX_BINDINGS_PER_SET],
            inline_mask: 0,
            inline_declared_mask: 0,
            has_immutable_samplers: false,
            has_mutable_bindings: false,
        }
    }
}

pub struct PipelineLayoutState {
    #[allow(dead_code)]
    pub set_layout_count: u32,
    /// Snapshotted set layouts per set slot so `vkCmdPushDescriptorSet` survives DSL destruction.
    pub set_layouts: [Option<Arc<DescriptorSetLayoutState>>; MAX_DESCRIPTOR_SETS],
    /// `(set, vk_binding, dense_slot)` pairs for any set in this layout whose bindings are remapped.
    pub binding_remap: Vec<(u32, u32, u32)>,
}

impl PipelineLayoutState {
    /// Build Option-A `VK_EXT_descriptor_buffer` JIT layout metadata and per-set layout-immutable
    /// sampler arrays for a pipeline compiled with `VK_PIPELINE_CREATE_DESCRIPTOR_BUFFER_BIT_EXT`.
    pub fn build_db_layout_and_samplers(
        &self,
    ) -> (
        DbPipelineLayoutDesc,
        [Option<Arc<[DescriptorSamplerBinding]>>; MAX_DESCRIPTOR_SETS],
    ) {
        let mut db_layout = DbPipelineLayoutDesc::default();
        let mut imm_samplers: [Option<Arc<[DescriptorSamplerBinding]>>; MAX_DESCRIPTOR_SETS] =
            core::array::from_fn(|_| None);
        for (s, opt) in self.set_layouts.iter().enumerate() {
            let Some(dsl) = opt else {
                continue;
            };
            let is_push =
                (dsl.flags & sys::VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT) != 0;
            let is_embedded = (dsl.flags
                & sys::VK_DESCRIPTOR_SET_LAYOUT_CREATE_EMBEDDED_IMMUTABLE_SAMPLERS_BIT_EXT)
                != 0;
            let bindings = dsl
                .db_bindings
                .as_ref()
                .map(|b| b.as_ref().clone())
                .unwrap_or_default();
            db_layout.sets[s] = Some(DbSetLayoutDesc {
                is_push_descriptor: is_push,
                is_embedded_samplers: is_embedded,
                bindings,
            });
            if !is_push && !is_embedded {
                imm_samplers[s] = dsl.db_embedded_samplers.clone();
            }
        }
        (db_layout, imm_samplers)
    }
}

pub struct DescriptorPoolState {
    pub max_sets: u32,
    pub allocated_sets: Vec<GenHandle>,
    /// O(1) handle -> index lookup into `allocated_sets` for `vkFreeDescriptorSets`.
    pub allocated_index: HashMap<u64, usize>,
}

impl DescriptorPoolState {
    #[inline]
    pub fn push_set(&mut self, h: GenHandle) {
        let idx = self.allocated_sets.len();
        self.allocated_sets.push(h);
        self.allocated_index.insert(h.0, idx);
    }

    #[inline]
    pub fn pop_set(&mut self) -> Option<GenHandle> {
        let h = self.allocated_sets.pop()?;
        self.allocated_index.remove(&h.0);
        Some(h)
    }

    #[inline]
    pub fn remove_set(&mut self, h: GenHandle) -> bool {
        let Some(pos) = self.allocated_index.remove(&h.0) else {
            return false;
        };
        self.allocated_sets.swap_remove(pos);
        if pos < self.allocated_sets.len() {
            let moved = self.allocated_sets[pos];
            self.allocated_index.insert(moved.0, pos);
        }
        true
    }

    #[inline]
    pub fn take_all_sets(&mut self) -> Vec<GenHandle> {
        self.allocated_index.clear();
        core::mem::take(&mut self.allocated_sets)
    }
}

pub struct DescriptorSetState {
    pub layout: GenHandle,
    pub buffers: [DescriptorBufferBinding; MAX_BINDINGS_PER_SET],
    /// Total remaining bytes in the underlying VkBuffer starting at `VkDescriptorBufferInfo.offset`,
    /// needed for dynamic UBO/SSBO offsets (`offset + dynamicOffset + range <= bound_size`).
    pub buffer_avail_sizes: [u64; MAX_BINDINGS_PER_SET],
    /// True if `VkDescriptorBufferInfo.range == VK_WHOLE_SIZE`.
    pub buffer_whole_size: [bool; MAX_BINDINGS_PER_SET],
    pub images: [DescriptorImageBinding; MAX_BINDINGS_PER_SET],
    pub samplers: [DescriptorSamplerBinding; MAX_BINDINGS_PER_SET],
    pub has_immutable_sampler: [bool; MAX_BINDINGS_PER_SET],
    /// Bitmasks of bindings populated in this descriptor set (`bit b` = binding `b`),
    /// avoiding full 16-slot `DescriptorImageBinding` copies on every draw.
    pub buffers_mask: u16,
    pub images_mask: u16,
    pub samplers_mask: u16,
    /// Copied from layout on allocation so writes/copies/binds survive layout destruction.
    pub dynamic_bindings: [u32; MAX_DYNAMIC_BUFFERS_PER_SET],
    pub dynamic_count: u8,
    pub sparse_bindings: [(u32, u8, u8, u8); MAX_BINDINGS_PER_SET],
    pub sparse_count: u8,
    pub ext_bindings: Option<Arc<Vec<(u32, u32, u32, u8)>>>,
    /// Heap-backed 2-level paged extended descriptor storage for sets exceeding 16 slots in any
    /// resource plane. `None` for standard `<= 16`-slot sets (zero heap alloc / zero Arc overhead).
    pub ext: Option<Arc<DescriptorSetExtStorage>>,
    pub total_buf_slots: u32,
    pub total_img_slots: u32,
    pub total_samp_slots: u32,
    pub inline_offsets: [u16; MAX_BINDINGS_PER_SET],
    pub inline_sizes: [u16; MAX_BINDINGS_PER_SET],
    pub inline_mask: u16,
    /// Slots whose descriptor type is inline uniform block in the set layout.
    pub inline_declared_mask: u16,
    /// Per-set copy-on-write inline uniform block storage (lazily allocated only when
    /// `inline_mask != 0`). Snapshotted by `Arc` clone into `ComputeDispatchState` /
    /// `GraphicsDrawState` so concurrent host descriptor updates never race in-flight workers
    /// and allocation works beyond `MAX_DESC_SETS` slots.
    pub inline_ubo: Option<Arc<[u8; MAX_INLINE_UBO_SLAB_BYTES]>>,
    /// True if this set's layout contains any `VK_DESCRIPTOR_TYPE_MUTABLE_EXT` binding.
    pub has_mutable_bindings: bool,
}

impl DescriptorSetState {
    /// Lazily allocate the per-set inline UBO slab (if `inline_mask != 0`) and wire all
    /// inline binding buffer pointers to it (mirroring into `ext.buffers` when extended).
    pub fn init_inline_ubo(&mut self) {
        if self.inline_mask == 0 {
            return;
        }
        let base_ptr = self
            .inline_ubo
            .get_or_insert_with(|| Arc::new([0u8; MAX_INLINE_UBO_SLAB_BYTES]))
            .as_ptr() as *mut u8;
        let mut m = self.inline_mask;
        while m != 0 {
            let b = m.trailing_zeros() as usize;
            m &= m - 1;
            let off = self.inline_offsets[b] as usize;
            let sz = self.inline_sizes[b] as usize;
            if off.saturating_add(sz) <= MAX_INLINE_UBO_SLAB_BYTES {
                let binding = DescriptorBufferBinding {
                    ptr: unsafe { base_ptr.add(off) },
                    size: sz as u64,
                };
                self.write_buffer(b, binding, sz as u64, false);
            }
        }
    }

    /// Copy-on-write update into an inline UBO binding, refreshing all inline binding pointers
    /// (both inline and extended `ext.buffers` mirrors) if `Arc::make_mut` cloned a new backing
    /// slab while workers held the previous snapshot.
    pub fn write_inline_ubo(&mut self, binding_idx: usize, byte_off: usize, src: &[u8]) {
        if binding_idx >= MAX_BINDINGS_PER_SET
            || (self.inline_mask & (1u16 << binding_idx)) == 0
            || src.is_empty()
        {
            return;
        }
        let base_off = self.inline_offsets[binding_idx] as usize;
        let max_sz = self.inline_sizes[binding_idx] as usize;
        if byte_off >= max_sz || base_off.saturating_add(max_sz) > MAX_INLINE_UBO_SLAB_BYTES {
            return;
        }
        let copy_n = src.len().min(max_sz - byte_off);
        if copy_n == 0 {
            return;
        }
        let base_ptr = {
            let slab_arc = self
                .inline_ubo
                .get_or_insert_with(|| Arc::new([0u8; MAX_INLINE_UBO_SLAB_BYTES]));
            let slab_mut = Arc::make_mut(slab_arc);
            slab_mut[base_off + byte_off..base_off + byte_off + copy_n]
                .copy_from_slice(&src[..copy_n]);
            slab_mut.as_mut_ptr()
        };
        let mut m = self.inline_mask;
        while m != 0 {
            let b = m.trailing_zeros() as usize;
            m &= m - 1;
            let off = self.inline_offsets[b] as usize;
            let sz = self.inline_sizes[b] as usize;
            if off.saturating_add(sz) <= MAX_INLINE_UBO_SLAB_BYTES {
                let binding = DescriptorBufferBinding {
                    ptr: unsafe { base_ptr.add(off) },
                    size: sz as u64,
                };
                self.write_buffer(b, binding, sz as u64, false);
            }
        }
    }

    /// Copy-on-write self-copy within the same descriptor set's inline UBO slab (avoiding a full
    /// set clone).
    pub fn copy_inline_ubo_within(
        &mut self,
        src_binding: usize,
        src_off: usize,
        dst_binding: usize,
        dst_off: usize,
        len: usize,
    ) {
        if src_binding >= MAX_BINDINGS_PER_SET
            || dst_binding >= MAX_BINDINGS_PER_SET
            || (self.inline_mask & (1u16 << dst_binding)) == 0
            || len == 0
        {
            return;
        }
        let d_base = self.inline_offsets[dst_binding] as usize;
        let d_sz = self.inline_sizes[dst_binding] as usize;
        let s_base = self.inline_offsets[src_binding] as usize;
        let s_sz = self.inline_sizes[src_binding] as usize;
        if dst_off >= d_sz
            || src_off >= s_sz
            || d_base.saturating_add(d_sz) > MAX_INLINE_UBO_SLAB_BYTES
            || s_base.saturating_add(s_sz) > MAX_INLINE_UBO_SLAB_BYTES
        {
            return;
        }
        let copy_n = len.min(d_sz - dst_off).min(s_sz - src_off);
        if copy_n == 0 {
            return;
        }
        let base_ptr = {
            let slab_arc = self
                .inline_ubo
                .get_or_insert_with(|| Arc::new([0u8; MAX_INLINE_UBO_SLAB_BYTES]));
            let slab_mut = Arc::make_mut(slab_arc);
            let s_start = s_base + src_off;
            let d_start = d_base + dst_off;
            slab_mut.copy_within(s_start..s_start + copy_n, d_start);
            slab_mut.as_mut_ptr()
        };
        let mut m = self.inline_mask;
        while m != 0 {
            let b = m.trailing_zeros() as usize;
            m &= m - 1;
            let off = self.inline_offsets[b] as usize;
            let sz = self.inline_sizes[b] as usize;
            if off.saturating_add(sz) <= MAX_INLINE_UBO_SLAB_BYTES {
                let binding = DescriptorBufferBinding {
                    ptr: unsafe { base_ptr.add(off) },
                    size: sz as u64,
                };
                self.write_buffer(b, binding, sz as u64, false);
            }
        }
    }
}

impl Clone for DescriptorSetState {
    fn clone(&self) -> Self {
        Self {
            layout: self.layout,
            buffers: self.buffers,
            buffer_avail_sizes: self.buffer_avail_sizes,
            buffer_whole_size: self.buffer_whole_size,
            images: self.images,
            samplers: self.samplers,
            has_immutable_sampler: self.has_immutable_sampler,
            buffers_mask: self.buffers_mask,
            images_mask: self.images_mask,
            samplers_mask: self.samplers_mask,
            dynamic_bindings: self.dynamic_bindings,
            dynamic_count: self.dynamic_count,
            sparse_bindings: self.sparse_bindings,
            sparse_count: self.sparse_count,
            ext_bindings: self.ext_bindings.clone(),
            ext: self.ext.clone(),
            total_buf_slots: self.total_buf_slots,
            total_img_slots: self.total_img_slots,
            total_samp_slots: self.total_samp_slots,
            inline_offsets: self.inline_offsets,
            inline_sizes: self.inline_sizes,
            inline_mask: self.inline_mask,
            inline_declared_mask: self.inline_declared_mask,
            inline_ubo: self.inline_ubo.clone(),
            has_mutable_bindings: self.has_mutable_bindings,
        }
    }
}

impl DescriptorSetState {
    /// Reset metadata & drop optional heap allocations in-place so the backing ~7 KiB
    /// descriptor slot arrays can be reused by `ConcurrentSlab::alloc_reused` without zeroing
    /// or moving untouched slots. Every reader checks `buffers_mask`/`images_mask`/`samplers_mask`.
    #[inline]
    pub fn reset_for_reuse(&mut self) {
        self.layout = GenHandle::NULL;
        self.buffers_mask = 0;
        self.images_mask = 0;
        self.samplers_mask = 0;
        self.has_immutable_sampler = [false; MAX_BINDINGS_PER_SET];
        self.dynamic_count = 0;
        self.sparse_count = 0;
        self.ext_bindings = None;
        self.ext = None;
        self.total_buf_slots = 0;
        self.total_img_slots = 0;
        self.total_samp_slots = 0;
        self.inline_mask = 0;
        self.inline_declared_mask = 0;
        self.inline_ubo = None;
        self.has_mutable_bindings = false;
    }

    #[inline]
    pub fn slot_capacity_for_kind(&self, kind: u8) -> usize {
        if self.ext.is_none() {
            return MAX_BINDINGS_PER_SET;
        }
        let mut cap = usize::MAX;
        if (kind & DESC_KIND_BUF) != 0 {
            cap = cap.min(self.total_buf_slots as usize);
        }
        if (kind & DESC_KIND_IMG) != 0 {
            cap = cap.min(self.total_img_slots as usize);
        }
        if (kind & DESC_KIND_SAMP) != 0 {
            cap = cap.min(self.total_samp_slots as usize);
        }
        if cap == usize::MAX {
            0
        } else {
            cap
        }
    }

    /// Map `(vk_binding, elem)` to `(dense_slot, kind_mask)`, handling extended bindings,
    /// sparse binding numbers, and consecutive-binding overflow per Vulkan §14.2.5.
    #[inline]
    pub fn map_binding_with_kind(&self, vk_binding: u32, elem: u32) -> (usize, u8) {
        if let Some(ref ext_b) = self.ext_bindings {
            let start = ext_b.partition_point(|e| e.0 < vk_binding);
            let mut i = start;
            let mut rem = elem as usize;
            while i < ext_b.len() {
                let (_, base, cnt, kind) = ext_b[i];
                let cnt = cnt as usize;
                if rem < cnt {
                    return ((base as usize).saturating_add(rem), kind);
                }
                rem -= cnt;
                i += 1;
            }
            return (usize::MAX, 0);
        }
        if self.sparse_count == 0 {
            return (
                (vk_binding as usize).saturating_add(elem as usize),
                DESC_KIND_ALL,
            );
        }
        let n = self.sparse_count as usize;
        let mut start = None;
        for i in 0..n {
            if self.sparse_bindings[i].0 >= vk_binding {
                start = Some(i);
                break;
            }
        }
        let Some(mut i) = start else {
            return (MAX_BINDINGS_PER_SET, 0);
        };
        let mut rem = elem as usize;
        while i < n {
            let (_, base, cnt, kind) = self.sparse_bindings[i];
            let cnt = cnt as usize;
            if rem < cnt {
                return ((base as usize).saturating_add(rem), kind);
            }
            rem -= cnt;
            i += 1;
        }
        (MAX_BINDINGS_PER_SET, 0)
    }

    #[inline]
    pub fn map_binding(&self, vk_binding: u32, elem: u32) -> usize {
        self.map_binding_with_kind(vk_binding, elem).0
    }

    /// Walk contiguous binding runs starting at `(vk_binding, first_elem)` for `count` elements,
    /// invoking `f(elem_offset, dst_slot_base, run_len, kind_mask)` once per binding rather than
    /// binary-searching per descriptor element.
    #[inline]
    pub fn for_each_binding_span<F>(&self, vk_binding: u32, first_elem: u32, count: usize, mut f: F)
    where
        F: FnMut(usize, usize, usize, u8),
    {
        if count == 0 {
            return;
        }
        if let Some(ref ext_b) = self.ext_bindings {
            let mut i = ext_b.partition_point(|e| e.0 < vk_binding);
            let mut skip = first_elem as usize;
            let mut elem_off = 0usize;
            let mut remaining = count;
            while i < ext_b.len() && remaining > 0 {
                let (_, base, cnt, kind) = ext_b[i];
                let cnt = cnt as usize;
                if skip >= cnt {
                    skip -= cnt;
                    i += 1;
                    continue;
                }
                let avail = cnt - skip;
                let take = remaining.min(avail);
                let dst_base = (base as usize).saturating_add(skip);
                f(elem_off, dst_base, take, kind);
                elem_off += take;
                remaining -= take;
                skip = 0;
                i += 1;
            }
            return;
        }
        if self.sparse_count == 0 {
            let base = (vk_binding as usize).saturating_add(first_elem as usize);
            let avail = MAX_BINDINGS_PER_SET.saturating_sub(base);
            let take = count.min(avail);
            if take > 0 {
                f(0, base, take, DESC_KIND_ALL);
            }
            return;
        }
        let n = self.sparse_count as usize;
        let mut i = 0usize;
        while i < n && self.sparse_bindings[i].0 < vk_binding {
            i += 1;
        }
        let mut skip = first_elem as usize;
        let mut elem_off = 0usize;
        let mut remaining = count;
        while i < n && remaining > 0 {
            let (_, base, cnt, kind) = self.sparse_bindings[i];
            let cnt = cnt as usize;
            if skip >= cnt {
                skip -= cnt;
                i += 1;
                continue;
            }
            let avail = cnt - skip;
            let take = remaining.min(avail);
            let dst_base = (base as usize).saturating_add(skip);
            f(elem_off, dst_base, take, kind);
            elem_off += take;
            remaining -= take;
            skip = 0;
            i += 1;
        }
    }

    #[inline]
    pub fn write_buffer(
        &mut self,
        slot: usize,
        binding: DescriptorBufferBinding,
        avail: u64,
        whole: bool,
    ) {
        if slot < MAX_BINDINGS_PER_SET {
            self.buffers[slot] = binding;
            self.buffer_avail_sizes[slot] = avail;
            self.buffer_whole_size[slot] = whole;
            if !binding.ptr.is_null() {
                self.buffers_mask |= 1u16 << slot;
            } else {
                self.buffers_mask &= !(1u16 << slot);
            }
        }
        if let Some(ref mut ext_arc) = self.ext {
            if slot < self.total_buf_slots as usize {
                let p = slot >> DESC_PAGE_SHIFT;
                let o = slot & DESC_PAGE_MASK;
                if binding.ptr.is_null()
                    && ext_arc
                        .buffers
                        .pages
                        .get(p)
                        .and_then(|opt| opt.as_ref())
                        .is_none()
                {
                    if slot < DESC_PAGE_SIZE && ext_arc.page0_dyn_meta.is_some() {
                        Arc::make_mut(ext_arc).set_page0_dyn_meta(slot, 0, false);
                    }
                    return;
                }
                let ext = Arc::make_mut(ext_arc);
                if !ext.buffers.ensure_capacity_for(slot) {
                    return;
                }
                if let Some(page) = ext.buffers.page_mut(p) {
                    page.slots[o] = binding;
                    note_buffer_va(page, &binding);
                }
                if slot < DESC_PAGE_SIZE {
                    ext.set_page0_dyn_meta(slot, avail, whole);
                }
            }
        }
    }

    /// Batched buffer write over a contiguous destination slot range `[dst_base, dst_base + count)`:
    /// performs at most ONE `Arc::make_mut(&mut self.ext)` and ONE `page_mut` per 256-slot page.
    #[inline]
    pub fn write_buffer_run<F>(&mut self, dst_base: usize, count: usize, mut resolve: F)
    where
        F: FnMut(usize) -> (DescriptorBufferBinding, u64, bool),
    {
        if count == 0 {
            return;
        }
        let inline_end = dst_base.saturating_add(count).min(MAX_BINDINGS_PER_SET);
        let Some(ref mut ext_arc) = self.ext else {
            for slot in dst_base..inline_end {
                let (binding, avail, whole) = resolve(slot - dst_base);
                self.buffers[slot] = binding;
                self.buffer_avail_sizes[slot] = avail;
                self.buffer_whole_size[slot] = whole;
                if !binding.ptr.is_null() {
                    self.buffers_mask |= 1u16 << slot;
                } else {
                    self.buffers_mask &= !(1u16 << slot);
                }
            }
            return;
        };
        let cap = self.total_buf_slots as usize;
        if dst_base >= cap {
            return;
        }
        let end = dst_base.saturating_add(count).min(cap);
        let ext = Arc::make_mut(ext_arc);
        let mut cursor = dst_base;
        while cursor < end {
            let p = cursor >> DESC_PAGE_SHIFT;
            let page_end = ((p + 1) << DESC_PAGE_SHIFT).min(end);
            let mut page_allocated = ext
                .buffers
                .pages
                .get(p)
                .and_then(|opt| opt.as_ref())
                .is_some();
            for slot in cursor..page_end {
                let (binding, avail, whole) = resolve(slot - dst_base);
                if slot < MAX_BINDINGS_PER_SET {
                    self.buffers[slot] = binding;
                    self.buffer_avail_sizes[slot] = avail;
                    self.buffer_whole_size[slot] = whole;
                    if !binding.ptr.is_null() {
                        self.buffers_mask |= 1u16 << slot;
                    } else {
                        self.buffers_mask &= !(1u16 << slot);
                    }
                }
                if !binding.ptr.is_null() || page_allocated {
                    if !page_allocated {
                        if !ext.buffers.ensure_capacity_for(page_end - 1) {
                            return;
                        }
                        page_allocated = true;
                    } else if slot >= ext.buffers.len as usize {
                        ext.buffers.len = (slot + 1) as u32;
                    }
                    if let Some(page) = ext.buffers.page_mut(p) {
                        page.slots[slot & DESC_PAGE_MASK] = binding;
                        note_buffer_va(page, &binding);
                    }
                }
                if slot < DESC_PAGE_SIZE {
                    ext.set_page0_dyn_meta(slot, avail, whole);
                }
            }
            cursor = page_end;
        }
    }

    #[inline]
    pub fn write_image(&mut self, slot: usize, binding: DescriptorImageBinding) {
        self.write_image_ref(slot, &binding);
    }

    /// Write an image descriptor by reference into inline mirror + 2-level paged storage.
    #[inline]
    pub fn write_image_ref(&mut self, slot: usize, binding: &DescriptorImageBinding) {
        if slot < MAX_BINDINGS_PER_SET {
            self.images[slot] = *binding;
            if !binding.ptr.is_null() {
                self.images_mask |= 1u16 << slot;
            } else {
                self.images_mask &= !(1u16 << slot);
            }
        }
        if let Some(ref mut ext_arc) = self.ext {
            if slot < self.total_img_slots as usize {
                let p = slot >> DESC_PAGE_SHIFT;
                let o = slot & DESC_PAGE_MASK;
                if binding.ptr.is_null()
                    && ext_arc
                        .images
                        .pages
                        .get(p)
                        .and_then(|opt| opt.as_ref())
                        .is_none()
                {
                    return;
                }
                let ext = Arc::make_mut(ext_arc);
                if !ext.images.ensure_capacity_for(slot) {
                    return;
                }
                if let Some(page) = ext.images.page_mut(p) {
                    page.slots[o] = *binding;
                    note_image_va(page, binding);
                }
            }
        }
    }

    /// Batched image write over a contiguous destination slot range `[dst_base, dst_base + count)`:
    /// performs at most ONE `Arc::make_mut(&mut self.ext)` and ONE `page_mut` per 256-slot page.
    #[inline]
    pub fn write_image_run<F>(&mut self, dst_base: usize, count: usize, mut resolve: F)
    where
        F: FnMut(usize) -> DescriptorImageBinding,
    {
        if count == 0 {
            return;
        }
        let inline_end = dst_base.saturating_add(count).min(MAX_BINDINGS_PER_SET);
        let Some(ref mut ext_arc) = self.ext else {
            for slot in dst_base..inline_end {
                let binding = resolve(slot - dst_base);
                self.images[slot] = binding;
                if !binding.ptr.is_null() {
                    self.images_mask |= 1u16 << slot;
                } else {
                    self.images_mask &= !(1u16 << slot);
                }
            }
            return;
        };
        let cap = self.total_img_slots as usize;
        if dst_base >= cap {
            return;
        }
        let end = dst_base.saturating_add(count).min(cap);
        let ext = Arc::make_mut(ext_arc);
        let mut cursor = dst_base;
        while cursor < end {
            let p = cursor >> DESC_PAGE_SHIFT;
            let page_end = ((p + 1) << DESC_PAGE_SHIFT).min(end);
            let mut page_allocated = ext
                .images
                .pages
                .get(p)
                .and_then(|opt| opt.as_ref())
                .is_some();
            for slot in cursor..page_end {
                let binding = resolve(slot - dst_base);
                if slot < MAX_BINDINGS_PER_SET {
                    self.images[slot] = binding;
                    if !binding.ptr.is_null() {
                        self.images_mask |= 1u16 << slot;
                    } else {
                        self.images_mask &= !(1u16 << slot);
                    }
                }
                if !binding.ptr.is_null() || page_allocated {
                    if !page_allocated {
                        if !ext.images.ensure_capacity_for(page_end - 1) {
                            return;
                        }
                        page_allocated = true;
                    } else if slot >= ext.images.len as usize {
                        ext.images.len = (slot + 1) as u32;
                    }
                    if let Some(page) = ext.images.page_mut(p) {
                        page.slots[slot & DESC_PAGE_MASK] = binding;
                        note_image_va(page, &binding);
                    }
                }
            }
            cursor = page_end;
        }
    }

    #[inline]
    pub fn write_sampler_ref(&mut self, slot: usize, binding: &DescriptorSamplerBinding) {
        let is_imm = if let Some(ref ext_arc) = self.ext {
            ext_arc.has_immutable_sampler(slot)
        } else if slot < MAX_BINDINGS_PER_SET {
            self.has_immutable_sampler[slot]
        } else {
            return;
        };
        if is_imm {
            return;
        }
        if slot < MAX_BINDINGS_PER_SET {
            self.samplers[slot] = *binding;
            self.samplers_mask |= 1u16 << slot;
        }
        if let Some(ref mut ext_arc) = self.ext {
            if slot < self.total_samp_slots as usize {
                let ext = Arc::make_mut(ext_arc);
                if !ext.samplers.ensure_capacity_for(slot) {
                    return;
                }
                let p = slot >> DESC_PAGE_SHIFT;
                let o = slot & DESC_PAGE_MASK;
                if let Some(page) = ext.samplers.page_mut(p) {
                    page.slots[o] = *binding;
                }
            }
        }
    }

    /// Batched sampler write over a contiguous destination slot range `[dst_base, dst_base + count)`:
    /// honors immutable samplers and performs at most ONE `Arc::make_mut(&mut self.ext)` per run.
    #[inline]
    pub fn write_sampler_run<F>(&mut self, dst_base: usize, count: usize, mut resolve: F)
    where
        F: FnMut(usize) -> Option<DescriptorSamplerBinding>,
    {
        if count == 0 {
            return;
        }
        let inline_end = dst_base.saturating_add(count).min(MAX_BINDINGS_PER_SET);
        let Some(ref mut ext_arc) = self.ext else {
            for slot in dst_base..inline_end {
                if self.has_immutable_sampler[slot] {
                    continue;
                }
                if let Some(samp) = resolve(slot - dst_base) {
                    self.samplers[slot] = samp;
                    self.samplers_mask |= 1u16 << slot;
                } else {
                    self.samplers[slot] = DescriptorSamplerBinding::default();
                    self.samplers_mask &= !(1u16 << slot);
                }
            }
            return;
        };
        let cap = self.total_samp_slots as usize;
        if dst_base >= cap {
            return;
        }
        let end = dst_base.saturating_add(count).min(cap);
        let ext = Arc::make_mut(ext_arc);
        let mut cursor = dst_base;
        while cursor < end {
            let p = cursor >> DESC_PAGE_SHIFT;
            let page_end = ((p + 1) << DESC_PAGE_SHIFT).min(end);
            let mut page_allocated = ext
                .samplers
                .pages
                .get(p)
                .and_then(|opt| opt.as_ref())
                .is_some();
            for slot in cursor..page_end {
                if ext.has_immutable_sampler(slot) {
                    continue;
                }
                if let Some(samp) = resolve(slot - dst_base) {
                    if slot < MAX_BINDINGS_PER_SET {
                        self.samplers[slot] = samp;
                        self.samplers_mask |= 1u16 << slot;
                    }
                    if !page_allocated {
                        if !ext.samplers.ensure_capacity_for(page_end - 1) {
                            return;
                        }
                        page_allocated = true;
                    } else if slot >= ext.samplers.len as usize {
                        ext.samplers.len = (slot + 1) as u32;
                    }
                    if let Some(page) = ext.samplers.page_mut(p) {
                        page.slots[slot & DESC_PAGE_MASK] = samp;
                    }
                } else {
                    if slot < MAX_BINDINGS_PER_SET {
                        self.samplers[slot] = DescriptorSamplerBinding::default();
                        self.samplers_mask &= !(1u16 << slot);
                    }
                    if page_allocated {
                        if let Some(page) = ext.samplers.page_mut_if_allocated(p) {
                            page.slots[slot & DESC_PAGE_MASK] = DescriptorSamplerBinding::default();
                        }
                    }
                }
            }
            cursor = page_end;
        }
    }

    /// Clear a sampler descriptor slot when writing `VK_NULL_HANDLE`, preserving immutable
    /// samplers and avoiding allocating pages for null writes.
    #[inline]
    pub fn clear_sampler(&mut self, slot: usize) {
        let is_imm = if let Some(ref ext_arc) = self.ext {
            ext_arc.has_immutable_sampler(slot)
        } else if slot < MAX_BINDINGS_PER_SET {
            self.has_immutable_sampler[slot]
        } else {
            return;
        };
        if is_imm {
            return;
        }
        if slot < MAX_BINDINGS_PER_SET {
            self.samplers[slot] = DescriptorSamplerBinding::default();
            self.samplers_mask &= !(1u16 << slot);
        }
        if let Some(ref mut ext_arc) = self.ext {
            let p = slot >> DESC_PAGE_SHIFT;
            if ext_arc
                .samplers
                .pages
                .get(p)
                .and_then(|opt| opt.as_ref())
                .is_some()
            {
                let ext = Arc::make_mut(ext_arc);
                if let Some(page) = ext.samplers.page_mut_if_allocated(p) {
                    page.slots[slot & DESC_PAGE_MASK] = DescriptorSamplerBinding::default();
                }
            }
        }
    }

    #[inline]
    pub fn write_immutable_sampler(&mut self, slot: usize, binding: DescriptorSamplerBinding) {
        if let Some(ref mut ext_arc) = self.ext {
            if slot < self.total_samp_slots as usize {
                let ext = Arc::make_mut(ext_arc);
                if !ext.samplers.ensure_capacity_for(slot) || !ext.set_immutable_sampler(slot) {
                    return;
                }
                let p = slot >> DESC_PAGE_SHIFT;
                let o = slot & DESC_PAGE_MASK;
                if let Some(page) = ext.samplers.page_mut(p) {
                    page.slots[o] = binding;
                }
            }
        }
        if slot < MAX_BINDINGS_PER_SET {
            self.samplers[slot] = binding;
            self.has_immutable_sampler[slot] = true;
            self.samplers_mask |= 1u16 << slot;
        }
    }

    /// Clear stale sibling resource planes over `[dst_base, dst_base + count)` when a
    /// `VK_DESCRIPTOR_TYPE_MUTABLE_EXT` slot switches active descriptor type. Only touches
    /// already-populated inline bits or already-allocated extended pages (never allocates).
    #[inline]
    pub fn clear_planes_run(&mut self, dst_base: usize, count: usize, clear_mask: u8) {
        let mask = clear_mask & DESC_KIND_ALL;
        if mask == 0 || count == 0 {
            return;
        }
        let end = dst_base.saturating_add(count);
        let inline_end = end.min(MAX_BINDINGS_PER_SET);
        if (mask & DESC_KIND_BUF) != 0 {
            for slot in dst_base..inline_end {
                if (self.buffers_mask & (1u16 << slot)) != 0 {
                    self.buffers[slot] = DescriptorBufferBinding::default();
                    self.buffer_avail_sizes[slot] = 0;
                    self.buffer_whole_size[slot] = false;
                    self.buffers_mask &= !(1u16 << slot);
                }
            }
            if let Some(ref mut ext_arc) = self.ext {
                let b_end = end.min(self.total_buf_slots as usize);
                if dst_base < b_end && ext_arc.buffers.pages.iter().any(Option::is_some) {
                    let mut cursor = dst_base;
                    while cursor < b_end {
                        let p = cursor >> DESC_PAGE_SHIFT;
                        let page_end = ((p + 1) << DESC_PAGE_SHIFT).min(b_end);
                        let has_page = ext_arc
                            .buffers
                            .pages
                            .get(p)
                            .and_then(|o| o.as_ref())
                            .is_some();
                        if has_page {
                            let ext = Arc::make_mut(ext_arc);
                            if let Some(page) = ext.buffers.page_mut(p) {
                                for slot in cursor..page_end {
                                    page.slots[slot & DESC_PAGE_MASK] =
                                        DescriptorBufferBinding::default();
                                }
                            }
                            if p == 0 {
                                if let Some(ref mut meta) = ext.page0_dyn_meta {
                                    for slot in cursor..page_end {
                                        meta[slot] = (0, false);
                                    }
                                }
                            }
                        }
                        cursor = page_end;
                    }
                }
            }
        }
        if (mask & DESC_KIND_IMG) != 0 {
            for slot in dst_base..inline_end {
                if (self.images_mask & (1u16 << slot)) != 0 {
                    self.images[slot] = DescriptorImageBinding::default();
                    self.images_mask &= !(1u16 << slot);
                }
            }
            if let Some(ref mut ext_arc) = self.ext {
                let i_end = end.min(self.total_img_slots as usize);
                if dst_base < i_end && ext_arc.images.pages.iter().any(Option::is_some) {
                    let mut cursor = dst_base;
                    while cursor < i_end {
                        let p = cursor >> DESC_PAGE_SHIFT;
                        let page_end = ((p + 1) << DESC_PAGE_SHIFT).min(i_end);
                        let has_page = ext_arc
                            .images
                            .pages
                            .get(p)
                            .and_then(|o| o.as_ref())
                            .is_some();
                        if has_page {
                            let ext = Arc::make_mut(ext_arc);
                            if let Some(page) = ext.images.page_mut(p) {
                                for slot in cursor..page_end {
                                    page.slots[slot & DESC_PAGE_MASK] =
                                        DescriptorImageBinding::default();
                                }
                            }
                        }
                        cursor = page_end;
                    }
                }
            }
        }
        if (mask & DESC_KIND_SAMP) != 0 {
            for slot in dst_base..inline_end {
                if (self.samplers_mask & (1u16 << slot)) != 0 && !self.has_immutable_sampler[slot] {
                    self.samplers[slot] = DescriptorSamplerBinding::default();
                    self.samplers_mask &= !(1u16 << slot);
                }
            }
            if let Some(ref mut ext_arc) = self.ext {
                let s_end = end.min(self.total_samp_slots as usize);
                if dst_base < s_end && ext_arc.samplers.pages.iter().any(Option::is_some) {
                    let mut cursor = dst_base;
                    while cursor < s_end {
                        let p = cursor >> DESC_PAGE_SHIFT;
                        let page_end = ((p + 1) << DESC_PAGE_SHIFT).min(s_end);
                        let has_page = ext_arc
                            .samplers
                            .pages
                            .get(p)
                            .and_then(|o| o.as_ref())
                            .is_some();
                        if has_page {
                            let ext = Arc::make_mut(ext_arc);
                            let mut imm_flags = [false; DESC_PAGE_SIZE];
                            for slot in cursor..page_end {
                                imm_flags[slot & DESC_PAGE_MASK] = ext.has_immutable_sampler(slot);
                            }
                            if let Some(page) = ext.samplers.page_mut(p) {
                                for slot in cursor..page_end {
                                    let o = slot & DESC_PAGE_MASK;
                                    if !imm_flags[o] {
                                        page.slots[o] = DescriptorSamplerBinding::default();
                                    }
                                }
                            }
                        }
                        cursor = page_end;
                    }
                }
            }
        }
    }

    #[inline]
    pub fn copy_slot_from_kind(
        &mut self,
        d_idx: usize,
        src: &DescriptorSetState,
        s_idx: usize,
        kind_mask: u8,
    ) {
        // Common fast path: standard `<= 16`-slot descriptor sets (no extended storage).
        if self.ext.is_none() && src.ext.is_none() {
            if d_idx >= MAX_BINDINGS_PER_SET || s_idx >= MAX_BINDINGS_PER_SET {
                return;
            }
            let s_bit = 1u16 << s_idx;
            let d_bit = 1u16 << d_idx;
            if (kind_mask & DESC_KIND_BUF) != 0 {
                if (src.buffers_mask & s_bit) != 0 {
                    self.buffers[d_idx] = src.buffers[s_idx];
                    self.buffer_avail_sizes[d_idx] = src.buffer_avail_sizes[s_idx];
                    self.buffer_whole_size[d_idx] = src.buffer_whole_size[s_idx];
                    self.buffers_mask |= d_bit;
                } else {
                    self.buffers_mask &= !d_bit;
                }
            }
            if (kind_mask & DESC_KIND_IMG) != 0 {
                if (src.images_mask & s_bit) != 0 {
                    self.images[d_idx] = src.images[s_idx];
                    self.images_mask |= d_bit;
                } else {
                    self.images_mask &= !d_bit;
                }
            }
            if (kind_mask & DESC_KIND_SAMP) != 0 {
                if (src.samplers_mask & s_bit) != 0 {
                    if !self.has_immutable_sampler[d_idx] {
                        self.samplers[d_idx] = src.samplers[s_idx];
                        self.samplers_mask |= d_bit;
                    }
                } else if !self.has_immutable_sampler[d_idx] {
                    self.samplers_mask &= !d_bit;
                }
            }
            return;
        }

        if (kind_mask & DESC_KIND_BUF) != 0 {
            let (buf, avail, whole, has_buf) = if let Some(ref src_ext) = src.ext {
                if let Some(&b) = src_ext.buffers.get(s_idx) {
                    let (av, wh) = src_ext.page0_dyn_meta(s_idx);
                    (b, av, wh, !b.ptr.is_null())
                } else {
                    (DescriptorBufferBinding::default(), 0, false, false)
                }
            } else if s_idx < MAX_BINDINGS_PER_SET && (src.buffers_mask & (1u16 << s_idx)) != 0 {
                (
                    src.buffers[s_idx],
                    src.buffer_avail_sizes[s_idx],
                    src.buffer_whole_size[s_idx],
                    true,
                )
            } else {
                (DescriptorBufferBinding::default(), 0, false, false)
            };
            if has_buf
                || d_idx < MAX_BINDINGS_PER_SET
                || self
                    .ext
                    .as_ref()
                    .is_some_and(|e| e.buffers.get(d_idx).is_some())
            {
                self.write_buffer(d_idx, buf, avail, whole);
            }
        }

        if (kind_mask & DESC_KIND_IMG) != 0 {
            let (img, has_img) = if let Some(ref src_ext) = src.ext {
                if let Some(&im) = src_ext.images.get(s_idx) {
                    (im, !im.ptr.is_null())
                } else {
                    (DescriptorImageBinding::default(), false)
                }
            } else if s_idx < MAX_BINDINGS_PER_SET && (src.images_mask & (1u16 << s_idx)) != 0 {
                (src.images[s_idx], true)
            } else {
                (DescriptorImageBinding::default(), false)
            };
            if has_img
                || d_idx < MAX_BINDINGS_PER_SET
                || self
                    .ext
                    .as_ref()
                    .is_some_and(|e| e.images.get(d_idx).is_some())
            {
                self.write_image_ref(d_idx, &img);
            }
        }

        if (kind_mask & DESC_KIND_SAMP) != 0 {
            let (samp, has_samp) = if let Some(ref src_ext) = src.ext {
                if let Some(&sm) = src_ext.samplers.get(s_idx) {
                    (sm, true)
                } else {
                    (DescriptorSamplerBinding::default(), false)
                }
            } else if s_idx < MAX_BINDINGS_PER_SET && (src.samplers_mask & (1u16 << s_idx)) != 0 {
                (src.samplers[s_idx], true)
            } else {
                (DescriptorSamplerBinding::default(), false)
            };
            if has_samp {
                self.write_sampler_ref(d_idx, &samp);
            } else {
                self.clear_sampler(d_idx);
            }
        }
    }

    /// Snapshot one descriptor slot for in-place self-copies (`vkCopyDescriptorSet` with
    /// `srcSet == dstSet`) without cloning the entire set or its paged bindless arrays.
    #[inline]
    pub fn read_slot_snapshot_kind(&self, s_idx: usize, kind_mask: u8) -> SlotCopySnapshot {
        let (buf, avail, whole, has_buf) = if (kind_mask & DESC_KIND_BUF) == 0 {
            (DescriptorBufferBinding::default(), 0, false, false)
        } else if let Some(ref src_ext) = self.ext {
            if let Some(&b) = src_ext.buffers.get(s_idx) {
                let (av, wh) = src_ext.page0_dyn_meta(s_idx);
                (b, av, wh, !b.ptr.is_null())
            } else {
                (DescriptorBufferBinding::default(), 0, false, false)
            }
        } else if s_idx < MAX_BINDINGS_PER_SET && (self.buffers_mask & (1u16 << s_idx)) != 0 {
            (
                self.buffers[s_idx],
                self.buffer_avail_sizes[s_idx],
                self.buffer_whole_size[s_idx],
                true,
            )
        } else {
            (DescriptorBufferBinding::default(), 0, false, false)
        };

        let (img, has_img) = if (kind_mask & DESC_KIND_IMG) == 0 {
            (DescriptorImageBinding::default(), false)
        } else if let Some(ref src_ext) = self.ext {
            if let Some(&im) = src_ext.images.get(s_idx) {
                (im, !im.ptr.is_null())
            } else {
                (DescriptorImageBinding::default(), false)
            }
        } else if s_idx < MAX_BINDINGS_PER_SET && (self.images_mask & (1u16 << s_idx)) != 0 {
            (self.images[s_idx], true)
        } else {
            (DescriptorImageBinding::default(), false)
        };

        let (samp, has_samp) = if (kind_mask & DESC_KIND_SAMP) == 0 {
            (DescriptorSamplerBinding::default(), false)
        } else if let Some(ref src_ext) = self.ext {
            if let Some(&sm) = src_ext.samplers.get(s_idx) {
                (sm, true)
            } else {
                (DescriptorSamplerBinding::default(), false)
            }
        } else if s_idx < MAX_BINDINGS_PER_SET && (self.samplers_mask & (1u16 << s_idx)) != 0 {
            (self.samplers[s_idx], true)
        } else {
            (DescriptorSamplerBinding::default(), false)
        };

        SlotCopySnapshot {
            buf,
            avail,
            whole,
            has_buf,
            img,
            has_img,
            samp,
            has_samp,
        }
    }

    /// Apply a snapshot produced by [`Self::read_slot_snapshot_kind`] into destination slot `d_idx`.
    #[inline]
    pub fn write_slot_snapshot_kind(
        &mut self,
        d_idx: usize,
        snap: &SlotCopySnapshot,
        kind_mask: u8,
    ) {
        if (kind_mask & DESC_KIND_BUF) != 0
            && (snap.has_buf
                || d_idx < MAX_BINDINGS_PER_SET
                || self
                    .ext
                    .as_ref()
                    .is_some_and(|e| e.buffers.get(d_idx).is_some()))
        {
            self.write_buffer(d_idx, snap.buf, snap.avail, snap.whole);
        }
        if (kind_mask & DESC_KIND_IMG) != 0
            && (snap.has_img
                || d_idx < MAX_BINDINGS_PER_SET
                || self
                    .ext
                    .as_ref()
                    .is_some_and(|e| e.images.get(d_idx).is_some()))
        {
            self.write_image_ref(d_idx, &snap.img);
        }
        if (kind_mask & DESC_KIND_SAMP) != 0 {
            if snap.has_samp {
                self.write_sampler_ref(d_idx, &snap.samp);
            } else {
                self.clear_sampler(d_idx);
            }
        }
    }
}

pub struct SlotCopySnapshot {
    pub buf: DescriptorBufferBinding,
    pub avail: u64,
    pub whole: bool,
    pub has_buf: bool,
    pub img: DescriptorImageBinding,
    pub has_img: bool,
    pub samp: DescriptorSamplerBinding,
    pub has_samp: bool,
}

/// Thread-safe slot wrapper for `DescriptorSetState` inside `ConcurrentSlab`:
/// - `update_version` sits outside the `RwLock` so CP's cache-reuse check stays lock-free.
/// - `inner: RwLock<DescriptorSetState>` eliminates `&mut`/`&` Rust aliasing UB and torn
///   descriptor reads/writes during Vulkan-spec-legal `UpdateAfterBind` concurrent updates.
pub struct DescriptorSetSlot {
    pub update_version: AtomicU64,
    pub inner: std::sync::RwLock<DescriptorSetState>,
}

impl Default for DescriptorSetSlot {
    fn default() -> Self {
        Self {
            update_version: AtomicU64::new(1),
            inner: std::sync::RwLock::new(DescriptorSetState::default()),
        }
    }
}

impl DescriptorSetSlot {
    #[inline]
    pub fn bump_version(&self) {
        self.update_version.fetch_add(1, Ordering::Release);
    }

    #[inline]
    pub fn reset_for_reuse(&mut self) {
        self.inner.write().unpoisoned().reset_for_reuse();
        self.update_version.fetch_add(1, Ordering::Release);
    }
}

impl Default for DescriptorSetState {
    fn default() -> Self {
        Self {
            layout: GenHandle::NULL,
            buffers: [DescriptorBufferBinding::default(); MAX_BINDINGS_PER_SET],
            buffer_avail_sizes: [0; MAX_BINDINGS_PER_SET],
            buffer_whole_size: [false; MAX_BINDINGS_PER_SET],
            images: [DescriptorImageBinding::default(); MAX_BINDINGS_PER_SET],
            samplers: [DescriptorSamplerBinding::default(); MAX_BINDINGS_PER_SET],
            has_immutable_sampler: [false; MAX_BINDINGS_PER_SET],
            buffers_mask: 0,
            images_mask: 0,
            samplers_mask: 0,
            dynamic_bindings: [0; MAX_DYNAMIC_BUFFERS_PER_SET],
            dynamic_count: 0,
            sparse_bindings: [(0, 0, 0, 0); MAX_BINDINGS_PER_SET],
            sparse_count: 0,
            ext_bindings: None,
            ext: None,
            total_buf_slots: 0,
            total_img_slots: 0,
            total_samp_slots: 0,
            inline_offsets: [0; MAX_BINDINGS_PER_SET],
            inline_sizes: [0; MAX_BINDINGS_PER_SET],
            inline_mask: 0,
            inline_declared_mask: 0,
            inline_ubo: None,
            has_mutable_bindings: false,
        }
    }
}

#[derive(Clone)]
pub struct DescriptorUpdateTemplateState {
    pub entries: Arc<[sys::VkDescriptorUpdateTemplateEntry]>,
    #[allow(dead_code)]
    pub template_type: sys::VkDescriptorUpdateTemplateType,
    pub pipeline_bind_point: sys::VkPipelineBindPoint,
    pub pipeline_layout: GenHandle,
    #[allow(dead_code)]
    pub set: u32,
    pub push_dsl: Option<Arc<DescriptorSetLayoutState>>,
}

pub struct PrivateDataSlotState {
    pub entries: Mutex<HashMap<(u32, u64), u64>>,
}

impl Default for PrivateDataSlotState {
    fn default() -> Self {
        Self {
            entries: Mutex::new(HashMap::new()),
        }
    }
}

pub struct PipelineCacheState {
    pub keys: Mutex<HashSet<u64>>,
}

impl Default for PipelineCacheState {
    fn default() -> Self {
        Self {
            keys: Mutex::new(HashSet::new()),
        }
    }
}

/// Owned, `pNext`-free copy of `VkSamplerYcbcrConversionCreateInfo` stored in `DevicePools`.
#[derive(Copy, Clone, Debug)]
#[allow(dead_code)]
pub struct SamplerYcbcrConversionState {
    pub format: sys::VkFormat,
    pub ycbcr_model: sys::VkSamplerYcbcrModelConversion,
    pub ycbcr_range: sys::VkSamplerYcbcrRange,
    pub components: sys::VkComponentMapping,
    pub x_chroma_offset: sys::VkChromaLocation,
    pub y_chroma_offset: sys::VkChromaLocation,
    pub chroma_filter: sys::VkFilter,
    pub force_explicit_reconstruction: bool,
}

#[derive(Clone)]
pub struct PipelineBinaryState {
    pub key: [u8; 32],
    pub data: Vec<u8>,
}

pub struct PipelineState {
    pub compute: Option<Arc<CompiledComputeShader>>,
    pub compute_is_descriptor_buffer: bool,
    pub compute_db_immutable_samplers:
        [Option<Arc<[DescriptorSamplerBinding]>>; MAX_DESCRIPTOR_SETS],
    pub graphics: Option<Arc<GraphicsPipelineState>>,
    pub graphics_library: Option<Arc<GraphicsPipelineLibraryPart>>,
    pub captured_binary: Mutex<Option<PipelineBinaryState>>,
}
