#!/usr/bin/env python3

# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Spec-driven Rust ICD boilerplate generator for VROOOM.

Subclasses KhronosGroup/vulkan-object's BaseGenerator directly and parses
third_party/Vulkan-Headers/registry/vk.xml to emit:
  - crates/vrooom-vk/src/generated/dispatch.rs    (traits, trampolines, proc-addr lookup)
  - crates/vrooom-vk/src/generated/cmd_opcodes.rs (vkCmd* token enum & metadata)
  - crates/vrooom-vk/src/generated/formats.rs     (VkFormat layout / component table)
  - crates/vrooom-vk/src/generated/extensions.rs  (extension registry & spec versions)
  - crates/vrooom-vk/src/generated/handles.rs     (HandleKind tags & dispatchability)
"""

from __future__ import annotations

import os
import re
import sys
import tempfile
from pathlib import Path
from xml.etree import ElementTree

REPO_ROOT = Path(__file__).resolve().parent.parent
VULKAN_OBJECT_SRC = REPO_ROOT / "third_party" / "vulkan-object" / "src"
VK_XML_PATH = REPO_ROOT / "third_party" / "Vulkan-Headers" / "registry" / "vk.xml"
VIDEO_XML_PATH = REPO_ROOT / "third_party" / "Vulkan-Headers" / "registry" / "video.xml"
OUT_DIR = REPO_ROOT / "crates" / "vrooom-vk" / "src" / "generated"

LICENSE_HEADER: list[str] = [
    "// Copyright 2026 Google LLC",
    "//",
    '// Licensed under the Apache License, Version 2.0 (the "License");',
    "// you may not use this file except in compliance with the License.",
    "// You may obtain a copy of the License at",
    "//",
    "//     https://www.apache.org/licenses/LICENSE-2.0",
    "//",
    "// Unless required by applicable law or agreed to in writing, software",
    '// distributed under the License is distributed on an "AS IS" BASIS,',
    "// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.",
    "// See the License for the specific language governing permissions and",
    "// limitations under the License.",
    "",
]

sys.path.insert(0, str(VULKAN_OBJECT_SRC))

from vulkan_object.base_generator import (
    BaseGenerator,
    BaseGeneratorOptions,
    SetMergedApiNames,
    SetOutputDirectory,
    SetOutputFileName,
    SetTargetApiName,
)
from vulkan_object.reg import Registry
from vulkan_object.vulkan_object import CommandScope

# Platform guards enabled in scripts/wrapper.h.
ENABLED_PROTECTS = {
    None,
    "VK_USE_PLATFORM_WAYLAND_KHR",
    "VK_USE_PLATFORM_XCB_KHR",
}

RUST_KEYWORDS = {
    "as", "async", "await", "break", "const", "continue", "crate", "dyn",
    "else", "enum", "extern", "false", "fn", "for", "if", "impl", "in",
    "let", "loop", "match", "mod", "move", "mut", "pub", "ref", "return",
    "self", "Self", "static", "struct", "super", "trait", "true", "type",
    "unsafe", "use", "where", "while", "abstract", "become", "box", "do",
    "final", "macro", "override", "priv", "try", "typeof", "unsized",
    "virtual", "yield",
}

C_PRIMITIVES = {
    "void": "core::ffi::c_void",
    "char": "core::ffi::c_char",
    "int": "core::ffi::c_int",
    "uint8_t": "u8",
    "int8_t": "i8",
    "uint16_t": "u16",
    "int16_t": "i16",
    "uint32_t": "u32",
    "int32_t": "i32",
    "uint64_t": "u64",
    "int64_t": "i64",
    "size_t": "usize",
    "float": "f32",
    "double": "f64",
    "bool": "bool",
}

# Version strings from vk.xml -> (major, minor)
VERSION_MAP = {
    "VK_VERSION_1_0": (1, 0),
    "VK_VERSION_1_1": (1, 1),
    "VK_VERSION_1_2": (1, 2),
    "VK_VERSION_1_3": (1, 3),
    "VK_VERSION_1_4": (1, 4),
}


def to_snake_case(name: str) -> str:
    """Convert a Vulkan identifier (with leading 'vk' stripped) to snake_case."""
    s = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", name)
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s)
    return s.lower()


def rust_ident(name: str) -> str:
    s = to_snake_case(name)
    if s in RUST_KEYWORDS:
        return f"{s}_"
    return s


def rust_base_type(c_type: str) -> str:
    c_type = c_type.strip()
    if c_type.startswith("struct "):
        c_type = c_type[len("struct "):].strip()
    if c_type in C_PRIMITIVES:
        return C_PRIMITIVES[c_type]
    return f"sys::{c_type}"


def c_param_type_to_rust(full_type: str, base_type: str, fixed_array: list[str]) -> str:
    """Translate a C parameter type from VulkanObject into an exact Rust FFI type."""
    ft = full_type.replace("struct ", " ").strip()
    base_rs = rust_base_type(base_type)
    parts = ft.split("*")
    if len(parts) == 1:
        if fixed_array:
            # C array parameters (e.g., `const float blendConstants[4]`) decay to pointers.
            is_const = "const" in parts[0].split()
            return f"*const {base_rs}" if is_const else f"*mut {base_rs}"
        return base_rs

    ty = base_rs
    for segment in parts[:-1]:
        is_const = "const" in segment.split()
        ty = f"*const {ty}" if is_const else f"*mut {ty}"
    if fixed_array:
        is_const = "const" in parts[-1].split()
        ty = f"*const {ty}" if is_const else f"*mut {ty}"
    return ty


def c_return_type_to_rust(ret_type: str) -> str:
    if ret_type == "void":
        return "()"
    return rust_base_type(ret_type)


def default_unimpl_expr(ret_type: str) -> str:
    if ret_type == "void":
        return "()"
    if ret_type == "VkResult":
        return "sys::VK_ERROR_FEATURE_NOT_PRESENT"
    if ret_type == "PFN_vkVoidFunction":
        return "None"
    if ret_type in ("uint32_t", "uint64_t", "int32_t", "int64_t", "size_t",
                    "VkBool32", "VkDeviceSize", "VkDeviceAddress", "VkFlags", "VkFlags64"):
        return "0"
    return "Default::default()"


def panic_fallback_expr(ret_type: str) -> str:
    if ret_type == "void":
        return "()"
    if ret_type == "VkResult":
        return "sys::VK_ERROR_DEVICE_LOST"
    if ret_type == "PFN_vkVoidFunction":
        return "None"
    if ret_type in ("uint32_t", "uint64_t", "int32_t", "int64_t", "size_t",
                    "VkBool32", "VkDeviceSize", "VkDeviceAddress", "VkFlags", "VkFlags64"):
        return "0"
    return "Default::default()"


def queue_flags_expr(queues: list[str]) -> str:
    bits = []
    mapping = {
        "VK_QUEUE_GRAPHICS_BIT": "QUEUE_GRAPHICS",
        "VK_QUEUE_COMPUTE_BIT": "QUEUE_COMPUTE",
        "VK_QUEUE_TRANSFER_BIT": "QUEUE_TRANSFER",
        "VK_QUEUE_SPARSE_BINDING_BIT": "QUEUE_SPARSE_BINDING",
        "VK_QUEUE_PROTECTED_BIT": "QUEUE_PROTECTED",
        "VK_QUEUE_VIDEO_DECODE_BIT_KHR": "QUEUE_VIDEO_DECODE",
        "VK_QUEUE_VIDEO_ENCODE_BIT_KHR": "QUEUE_VIDEO_ENCODE",
        "VK_QUEUE_OPTICAL_FLOW_BIT_NV": "QUEUE_OPTICAL_FLOW",
        "VK_QUEUE_DATA_GRAPH_BIT_ARM": "QUEUE_DATA_GRAPH",
    }
    for q in queues:
        if q in mapping:
            bits.append(mapping[q])
    return " | ".join(bits) if bits else "0"


def render_pass_scope_expr(scope: CommandScope) -> str:
    if scope == CommandScope.INSIDE:
        return "RenderPassScope::Inside"
    if scope == CommandScope.OUTSIDE:
        return "RenderPassScope::Outside"
    if scope == CommandScope.BOTH:
        return "RenderPassScope::Both"
    return "RenderPassScope::None"


def _parse_depends_expr(expr: str) -> str:
    """Convert a vk.xml `depends` boolean expression (`,` = OR, `+` = AND, `(...)`) into Rust."""
    tokens = re.findall(r"[(),+]|[A-Za-z0-9_]+", expr)
    pos = 0

    def parse_or() -> str:
        nonlocal pos
        parts = [parse_and()]
        while pos < len(tokens) and tokens[pos] == ",":
            pos += 1
            parts.append(parse_and())
        return parts[0] if len(parts) == 1 else "(" + " || ".join(parts) + ")"

    def parse_and() -> str:
        nonlocal pos
        parts = [parse_atom()]
        while pos < len(tokens) and tokens[pos] == "+":
            pos += 1
            parts.append(parse_atom())
        return parts[0] if len(parts) == 1 else "(" + " && ".join(parts) + ")"

    def parse_atom() -> str:
        nonlocal pos
        tok = tokens[pos]
        if tok == "(":
            pos += 1
            inner = parse_or()
            if pos < len(tokens) and tokens[pos] == ")":
                pos += 1
            return inner
        pos += 1
        if tok in VERSION_MAP:
            maj, min_ = VERSION_MAP[tok]
            return f"api_version >= vk_make_api_version(0, {maj}, {min_}, 0)"
        if tok == "VK_VERSION_1_0":
            return "true"
        return f'has_ext("{tok}")'

    return parse_or()


def cmd_gate_expr(cmd, vk_extensions: dict) -> str:
    """Emit a Rust boolean expression checking whether a command is enabled by API version or extensions."""
    checks: list[str] = []
    if cmd.definingRequirements:
        for owner, dep in cmd.definingRequirements.items():
            if owner == "VK_VERSION_1_0":
                if not dep:
                    return "true"
                checks.append(_parse_depends_expr(dep))
                continue
            if owner in VERSION_MAP:
                maj, min_ = VERSION_MAP[owner]
                owner_expr = f"api_version >= vk_make_api_version(0, {maj}, {min_}, 0)"
            else:
                owner_expr = f'has_ext("{owner}")'
                # Canonical (non-alias) extension commands gated on another extension via
                # `<require depends="...">` (e.g. VK_KHR_maintenance6's *2EXT descriptor-buffer
                # commands) remain available when the owner extension is promoted to core Vulkan.
                ext_obj = vk_extensions.get(owner)
                if (
                    cmd.alias is None
                    and dep
                    and ext_obj is not None
                    and ext_obj.promotedTo in VERSION_MAP
                ):
                    pmaj, pmin = VERSION_MAP[ext_obj.promotedTo]
                    owner_expr = (
                        f"(api_version >= vk_make_api_version(0, {pmaj}, {pmin}, 0) "
                        f'|| has_ext("{owner}"))'
                    )
            if dep:
                dep_expr = _parse_depends_expr(dep)
                term = f"({owner_expr} && {dep_expr})"
            else:
                term = owner_expr
            if term not in checks:
                checks.append(term)
        if checks:
            return " || ".join(checks)

    if cmd.version is not None:
        vname = cmd.version.name
        if vname in VERSION_MAP:
            maj, min_ = VERSION_MAP[vname]
            checks.append(f"api_version >= vk_make_api_version(0, {maj}, {min_}, 0)")
    elif not cmd.extensions:
        # Core Vulkan 1.0 command
        return "true"

    for ext in cmd.extensions:
        checks.append(f'has_ext("{ext}")')

    if not checks:
        return "true"
    return " || ".join(checks)


class VrooomRustGenerator(BaseGenerator):
    """Khronos BaseGenerator subclass emitting VROOOM Rust driver boilerplate."""

    def __init__(self, out_dir: Path):
        super().__init__()
        self.out_dir = out_dir

    def _is_cmd_supported_platform(self, cmd_name: str) -> bool:
        cmd = self.vk.commands[cmd_name]
        if cmd.protect not in ENABLED_PROTECTS:
            return False
        # Verify canonical alias target is also on a supported platform
        seen = set()
        cur = cmd
        while cur.alias is not None:
            if cur.alias in seen or cur.alias not in self.vk.commands:
                return False
            seen.add(cur.alias)
            cur = self.vk.commands[cur.alias]
            if cur.protect not in ENABLED_PROTECTS:
                return False
        # Verify none of the parameter types require an unenabled platform protect
        for p in cmd.params:
            if p.type in self.vk.structs and self.vk.structs[p.type].protect not in ENABLED_PROTECTS:
                return False
            if p.type in self.vk.handles and self.vk.handles[p.type].protect not in ENABLED_PROTECTS:
                return False
            if p.type in self.vk.enums and self.vk.enums[p.type].protect not in ENABLED_PROTECTS:
                return False
        return True

    def _canonical_cmd_name(self, cmd_name: str) -> str:
        cur = self.vk.commands[cmd_name]
        while cur.alias is not None:
            cur = self.vk.commands[cur.alias]
        return cur.name

    def _cmd_scope(self, cmd) -> str:
        """Classify a command as 'global', 'instance', 'physical_device', or 'device'."""
        if cmd.name in (
            "vkEnumerateInstanceVersion",
            "vkEnumerateInstanceExtensionProperties",
            "vkEnumerateInstanceLayerProperties",
            "vkCreateInstance",
        ):
            return "global"
        if not cmd.params or cmd.params[0].type not in self.vk.handles:
            return "global"
        first_handle = cmd.params[0].type
        if first_handle == "VkInstance":
            return "instance"
        if first_handle == "VkPhysicalDevice":
            return "physical_device"
        return "device"

    def generate(self):
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self._emit_dispatch()
        self._emit_cmd_opcodes()
        self._emit_formats()
        self._emit_extensions()
        self._emit_handles()

    def _emit_dispatch(self):
        canonical_cmds = []
        all_cmds = []
        for name, cmd in self.vk.commands.items():
            if not self._is_cmd_supported_platform(name):
                continue
            all_cmds.append(cmd)
            if cmd.alias is None:
                canonical_cmds.append(cmd)

        # Verify unique snake_case trait method names
        method_names: dict[str, str] = {}
        used_names: set[str] = set()
        for cmd in canonical_cmds:
            raw = cmd.name[2:] if cmd.name.startswith("vk") else cmd.name
            mname = rust_ident(raw)
            assert mname not in used_names, f"Method name collision: {mname} ({cmd.name})"
            used_names.add(mname)
            method_names[cmd.name] = mname

        lines: list[str] = [
            *LICENSE_HEADER,
            "// @generated by scripts/gen_vk.py from third_party/Vulkan-Headers/registry/vk.xml",
            "// DO NOT EDIT BY HAND.",
            "#![allow(non_snake_case, unused_variables, dead_code, clippy::all)]",
            "",
            "use crate::generated::sys;",
            "use crate::vk_make_api_version;",
            "",
            f"pub const VK_HEADER_VERSION: u32 = {int(self.vk.headerVersion)};",
            f'pub const VK_HEADER_VERSION_COMPLETE_STR: &str = "{self.vk.headerVersionComplete}";',
            "",
            "/// Optional trace hook invoked whenever an unimplemented Vulkan entrypoint is called.",
            "#[inline]",
            "fn trace_unimplemented(name: &str) {",
            "    if std::env::var_os(\"VROOOM_TRACE_UNIMPL\").is_some() {",
            "        eprintln!(\"[vrooom] UNIMPLEMENTED entrypoint called: {name}\");",
            "    }",
            "}",
            "",
            "/// Complete Vulkan ICD driver interface generated from `vk.xml`.",
            "/// Every canonical command has a safe default stub so milestones can implement",
            "/// entrypoints incrementally while keeping 100% spec-exact signatures.",
            "pub trait VulkanDriver: Sized + 'static {",
        ]

        for cmd in canonical_cmds:
            mname = method_names[cmd.name]
            params_sig = ", ".join(
                f"{rust_ident(p.name)}: {c_param_type_to_rust(p.fullType, p.type, p.fixedSizeArray)}"
                for p in cmd.params
            )
            ret_rs = c_return_type_to_rust(cmd.returnType)
            ret_clause = "" if ret_rs == "()" else f" -> {ret_rs}"
            unimpl_val = default_unimpl_expr(cmd.returnType)
            lines.append(f"    unsafe fn {mname}({params_sig}){ret_clause} {{")
            lines.append(f'        trace_unimplemented("{cmd.name}");')
            if unimpl_val != "()":
                lines.append(f"        {unimpl_val}")
            lines.append("    }")

        lines.append("}")
        lines.append("")
        lines.append("// Panic-safe C-ABI trampolines wrapping every canonical `VulkanDriver` method.")

        for cmd in canonical_cmds:
            mname = method_names[cmd.name]
            params_sig = ", ".join(
                f"{rust_ident(p.name)}: {c_param_type_to_rust(p.fullType, p.type, p.fixedSizeArray)}"
                for p in cmd.params
            )
            param_args = ", ".join(rust_ident(p.name) for p in cmd.params)
            ret_rs = c_return_type_to_rust(cmd.returnType)
            ret_clause = "" if ret_rs == "()" else f" -> {ret_rs}"
            panic_val = panic_fallback_expr(cmd.returnType)
            lines.append(
                f"pub unsafe extern \"system\" fn trampoline_{cmd.name}<D: VulkanDriver>({params_sig}){ret_clause} {{"
            )
            lines.append("    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {")
            lines.append(f"        D::{mname}({param_args})")
            lines.append("    })) {")
            lines.append("        Ok(v) => v,")
            lines.append("        Err(_) => {")
            lines.append(f'            eprintln!("[vrooom] PANIC caught at FFI boundary in {cmd.name}");')
            lines.append(f"            {panic_val}")
            lines.append("        }")
            lines.append("    }")
            lines.append("}")
            lines.append("")

        # Helper cast macro for function pointers -> PFN_vkVoidFunction
        lines.extend([
            "#[inline(always)]",
            "unsafe fn as_pfn(ptr: *const core::ffi::c_void) -> sys::PFN_vkVoidFunction {",
            "    core::mem::transmute::<*const core::ffi::c_void, sys::PFN_vkVoidFunction>(ptr)",
            "}",
            "",
        ])

        # Group commands by scope for lookup tables
        global_cmds = [c for c in all_cmds if self._cmd_scope(c) == "global"]
        phys_cmds = [c for c in all_cmds if self._cmd_scope(c) == "physical_device"]
        device_cmds = [c for c in all_cmds if self._cmd_scope(c) == "device"]

        # 1. Global lookup (when instance == NULL)
        lines.extend([
            "/// Resolve global Vulkan entrypoints (callable when `VkInstance` is null).",
            "pub fn lookup_global_proc<D: VulkanDriver>(",
            "    name: &str,",
            "    api_version: u32,",
            "    has_ext: impl Fn(&str) -> bool,",
            ") -> sys::PFN_vkVoidFunction {",
            "    match name {",
        ])
        for cmd in global_cmds:
            canon = self._canonical_cmd_name(cmd.name)
            gate = cmd_gate_expr(cmd, self.vk.extensions)
            lines.append(
                f'        "{cmd.name}" if {gate} => unsafe {{ as_pfn(trampoline_{canon}::<D> as *const core::ffi::c_void) }},'
            )
        lines.extend([
            "        _ => None,",
            "    }",
            "}",
            "",
        ])

        # 2. Instance lookup (non-null VkInstance: resolves instance, physical_device, and device procs,
        #    plus vkGetInstanceProcAddr; excludes global creation/enumeration procs except vkGetInstanceProcAddr
        #    per Vulkan spec, though returning global procs on non-null instance is also allowed if needed—
        #    per VUID-vkGetInstanceProcAddr-instance-00124 we exclude global-only procs when instance != NULL.)
        non_global_cmds = [c for c in all_cmds if self._cmd_scope(c) != "global"]
        lines.extend([
            "/// Resolve instance, physical-device, and device Vulkan entrypoints (when `VkInstance` is non-null).",
            "pub fn lookup_instance_proc<D: VulkanDriver>(",
            "    name: &str,",
            "    api_version: u32,",
            "    has_ext: impl Fn(&str) -> bool,",
            ") -> sys::PFN_vkVoidFunction {",
            "    match name {",
        ])
        for cmd in non_global_cmds:
            canon = self._canonical_cmd_name(cmd.name)
            gate = cmd_gate_expr(cmd, self.vk.extensions)
            lines.append(
                f'        "{cmd.name}" if {gate} => unsafe {{ as_pfn(trampoline_{canon}::<D> as *const core::ffi::c_void) }},'
            )
        lines.extend([
            "        _ => None,",
            "    }",
            "}",
            "",
        ])

        # 3. Physical-device-only lookup (for vk_icdGetPhysicalDeviceProcAddr)
        lines.extend([
            "/// Resolve physical-device-level entrypoints for `vk_icdGetPhysicalDeviceProcAddr`.",
            "pub fn lookup_physical_device_proc<D: VulkanDriver>(",
            "    name: &str,",
            "    api_version: u32,",
            "    has_ext: impl Fn(&str) -> bool,",
            ") -> sys::PFN_vkVoidFunction {",
            "    match name {",
        ])
        for cmd in phys_cmds:
            canon = self._canonical_cmd_name(cmd.name)
            gate = cmd_gate_expr(cmd, self.vk.extensions)
            lines.append(
                f'        "{cmd.name}" if {gate} => unsafe {{ as_pfn(trampoline_{canon}::<D> as *const core::ffi::c_void) }},'
            )
        lines.extend([
            "        _ => None,",
            "    }",
            "}",
            "",
        ])

        # 4. Device-level lookup (for vkGetDeviceProcAddr)
        lines.extend([
            "/// Resolve device/queue/command-buffer entrypoints for `vkGetDeviceProcAddr`.",
            "pub fn lookup_device_proc<D: VulkanDriver>(",
            "    name: &str,",
            "    api_version: u32,",
            "    has_ext: impl Fn(&str) -> bool,",
            ") -> sys::PFN_vkVoidFunction {",
            "    match name {",
        ])
        for cmd in device_cmds:
            canon = self._canonical_cmd_name(cmd.name)
            gate = cmd_gate_expr(cmd, self.vk.extensions)
            lines.append(
                f'        "{cmd.name}" if {gate} => unsafe {{ as_pfn(trampoline_{canon}::<D> as *const core::ffi::c_void) }},'
            )
        lines.extend([
            "        _ => None,",
            "    }",
            "}",
            "",
            "/// Internal per-method forwarding helper emitted from `vk.xml`.",
            "#[doc(hidden)]",
            "#[macro_export]",
            "macro_rules! __delegate_vulkan_driver_method {",
        ])

        for cmd in canonical_cmds:
            mname = method_names[cmd.name]
            params_sig = ", ".join(
                f"{rust_ident(p.name)}: {c_param_type_to_rust(p.fullType, p.type, p.fixedSizeArray).replace('sys::', '$crate::sys::')}"
                for p in cmd.params
            )
            param_args = ", ".join(rust_ident(p.name) for p in cmd.params)
            ret_rs = c_return_type_to_rust(cmd.returnType).replace("sys::", "$crate::sys::")
            ret_clause = "" if ret_rs == "()" else f" -> {ret_rs}"
            lines.append(f"    ($ty:ty, {mname}) => {{")
            lines.append("        #[inline(always)]")
            lines.append(f"        unsafe fn {mname}({params_sig}){ret_clause} {{")
            lines.append(f"            <$ty>::{mname}({param_args})")
            lines.append("        }")
            lines.append("    };")

        lines.extend([
            "}",
            "",
            "/// Generate `impl VulkanDriver for $ty` forwarding each listed canonical",
            "/// Vulkan entrypoint to the inherent `<$ty>::<method>(...)` implementation.",
            "/// Unlisted commands automatically retain `VulkanDriver`'s default stub.",
            "#[macro_export]",
            "macro_rules! delegate_vulkan_driver {",
            "    ($ty:ty { $( $(#[$meta:meta])* $method:ident ),* $(,)? }) => {",
            "        #[allow(clippy::too_many_arguments)]",
            "        impl $crate::dispatch::VulkanDriver for $ty {",
            "            $(",
            "                $(#[$meta])*",
            "                $crate::__delegate_vulkan_driver_method!($ty, $method);",
            "            )*",
            "        }",
            "    };",
            "}",
            "",
            f"pub const GENERATED_CANONICAL_COMMAND_COUNT: usize = {len(canonical_cmds)};",
            f"pub const GENERATED_TOTAL_COMMAND_COUNT: usize = {len(all_cmds)};",
        ])

        (self.out_dir / "dispatch.rs").write_text("\n".join(lines) + "\n")

    def _emit_cmd_opcodes(self):
        cmd_funcs = [
            cmd
            for name, cmd in self.vk.commands.items()
            if name.startswith("vkCmd")
            and cmd.alias is None
            and self._is_cmd_supported_platform(name)
        ]

        lines = [
            *LICENSE_HEADER,
            "// @generated by scripts/gen_vk.py from third_party/Vulkan-Headers/registry/vk.xml",
            "// DO NOT EDIT BY HAND.",
            "#![allow(dead_code, clippy::all)]",
            "",
            "pub const QUEUE_GRAPHICS: u32 = 1 << 0;",
            "pub const QUEUE_COMPUTE: u32 = 1 << 1;",
            "pub const QUEUE_TRANSFER: u32 = 1 << 2;",
            "pub const QUEUE_SPARSE_BINDING: u32 = 1 << 3;",
            "pub const QUEUE_PROTECTED: u32 = 1 << 4;",
            "pub const QUEUE_VIDEO_DECODE: u32 = 1 << 5;",
            "pub const QUEUE_VIDEO_ENCODE: u32 = 1 << 6;",
            "pub const QUEUE_OPTICAL_FLOW: u32 = 1 << 7;",
            "pub const QUEUE_DATA_GRAPH: u32 = 1 << 8;",
            "",
            "#[derive(Copy, Clone, Debug, PartialEq, Eq)]",
            "pub enum RenderPassScope {",
            "    None,",
            "    Inside,",
            "    Outside,",
            "    Both,",
            "}",
            "",
            "#[derive(Copy, Clone, Debug)]",
            "pub struct CmdOpcodeMeta {",
            "    pub opcode: CmdOpcode,",
            "    pub vk_name: &'static str,",
            "    pub queues: u32,",
            "    pub render_pass: RenderPassScope,",
            "    pub primary: bool,",
            "    pub secondary: bool,",
            "}",
            "",
            "/// Spec-derived command buffer token opcodes for VROOOM's binary token stream.",
            "#[repr(u16)]",
            "#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]",
            "pub enum CmdOpcode {",
            "    Nop = 0,",
        ]

        variants = []
        for idx, cmd in enumerate(cmd_funcs, start=1):
            variant = cmd.name[len("vkCmd"):]
            variants.append((idx, variant, cmd))
            lines.append(f"    {variant} = {idx},")

        lines.extend([
            "}",
            "",
            "impl CmdOpcode {",
            f"    pub const COUNT: usize = {len(variants) + 1};",
            "",
            "    pub fn from_u16(raw: u16) -> Option<Self> {",
            "        match raw {",
            "            0 => Some(Self::Nop),",
        ])
        for idx, variant, _ in variants:
            lines.append(f"            {idx} => Some(Self::{variant}),")
        lines.extend([
            "            _ => None,",
            "        }",
            "    }",
            "",
            "    pub fn meta(self) -> &'static CmdOpcodeMeta {",
            "        &CMD_OPCODE_META[self as usize]",
            "    }",
            "}",
            "",
            "pub static CMD_OPCODE_META: [CmdOpcodeMeta; CmdOpcode::COUNT] = [",
            "    CmdOpcodeMeta {",
            "        opcode: CmdOpcode::Nop,",
            '        vk_name: "vroomNop",',
            "        queues: 0,",
            "        render_pass: RenderPassScope::Both,",
            "        primary: true,",
            "        secondary: true,",
            "    },",
        ])
        for _, variant, cmd in variants:
            lines.extend([
                "    CmdOpcodeMeta {",
                f"        opcode: CmdOpcode::{variant},",
                f'        vk_name: "{cmd.name}",',
                f"        queues: {queue_flags_expr(cmd.queues)},",
                f"        render_pass: {render_pass_scope_expr(cmd.renderPass)},",
                f"        primary: {'true' if cmd.primary else 'false'},",
                f"        secondary: {'true' if cmd.secondary else 'false'},",
                "    },",
            ])
        lines.append("];")
        (self.out_dir / "cmd_opcodes.rs").write_text("\n".join(lines) + "\n")

    def _emit_formats(self):
        lines = [
            *LICENSE_HEADER,
            "// @generated by scripts/gen_vk.py from third_party/Vulkan-Headers/registry/vk.xml",
            "// DO NOT EDIT BY HAND.",
            "#![allow(dead_code, clippy::all)]",
            "",
            "use crate::generated::sys;",
            "",
            "#[derive(Copy, Clone, Debug, PartialEq, Eq)]",
            "pub enum ChannelKind {",
            "    None,",
            "    R,",
            "    G,",
            "    B,",
            "    A,",
            "    D,",
            "    S,",
            "}",
            "",
            "#[derive(Copy, Clone, Debug, PartialEq, Eq)]",
            "pub enum NumericFormat {",
            "    None,",
            "    UNorm,",
            "    SNorm,",
            "    UScaled,",
            "    SScaled,",
            "    UInt,",
            "    SInt,",
            "    UFloat,",
            "    SFloat,",
            "    Srgb,",
            "}",
            "",
            "#[derive(Copy, Clone, Debug, PartialEq, Eq)]",
            "pub struct FormatComponentInfo {",
            "    pub channel: ChannelKind,",
            "    pub bits: u8,",
            "    pub numeric: NumericFormat,",
            "}",
            "",
            "impl FormatComponentInfo {",
            "    pub const EMPTY: Self = Self {",
            "        channel: ChannelKind::None,",
            "        bits: 0,",
            "        numeric: NumericFormat::None,",
            "    };",
            "}",
            "",
            "#[derive(Copy, Clone, Debug)]",
            "pub struct FormatInfo {",
            "    pub format: sys::VkFormat,",
            "    pub name: &'static str,",
            "    pub block_size: u8,",
            "    pub texels_per_block: u8,",
            "    pub block_extent: [u8; 3],",
            "    pub component_count: u8,",
            "    pub plane_count: u8,",
            "    pub is_compressed: bool,",
            "    pub is_depth: bool,",
            "    pub is_stencil: bool,",
            "    pub is_srgb: bool,",
            "    pub components: [FormatComponentInfo; 4],",
            "}",
            "",
        ]

        chan_map = {
            "R": "ChannelKind::R",
            "G": "ChannelKind::G",
            "B": "ChannelKind::B",
            "A": "ChannelKind::A",
            "D": "ChannelKind::D",
            "S": "ChannelKind::S",
        }
        num_map = {
            "UNORM": "NumericFormat::UNorm",
            "SNORM": "NumericFormat::SNorm",
            "USCALED": "NumericFormat::UScaled",
            "SSCALED": "NumericFormat::SScaled",
            "UINT": "NumericFormat::UInt",
            "SINT": "NumericFormat::SInt",
            "UFLOAT": "NumericFormat::UFloat",
            "SFLOAT": "NumericFormat::SFloat",
            "SRGB": "NumericFormat::Srgb",
        }

        # Filter to formats whose enum variant exists in enabled sys.rs (skip beta/protected ones)
        enum_formats = self.vk.enums["VkFormat"]
        enabled_fmt_names = {
            f.name for f in enum_formats.fields if f.protect in ENABLED_PROTECTS
        }

        formats = [fmt for fmt in self.vk.formats.values() if fmt.name in enabled_fmt_names]

        lines.append(f"pub static FORMAT_TABLE: [FormatInfo; {len(formats)}] = [")
        for fmt in formats:
            bx = [int(v) for v in fmt.blockExtent] if fmt.blockExtent else [1, 1, 1]
            is_depth = any(c.type == "D" for c in fmt.components)
            is_stencil = any(c.type == "S" for c in fmt.components)
            is_srgb = any(c.numericFormat == "SRGB" for c in fmt.components)
            comp_strs = []
            for c in fmt.components[:4]:
                ck = chan_map.get(c.type, "ChannelKind::None")
                nf = num_map.get(c.numericFormat, "NumericFormat::None")
                bits = int(c.bits) if c.bits.isdigit() else 0
                comp_strs.append(
                    f"FormatComponentInfo {{ channel: {ck}, bits: {bits}, numeric: {nf} }}"
                )
            while len(comp_strs) < 4:
                comp_strs.append("FormatComponentInfo::EMPTY")
            plane_count = len(fmt.planes) if fmt.planes else 1
            lines.extend([
                "    FormatInfo {",
                f"        format: sys::{fmt.name},",
                f'        name: "{fmt.name}",',
                f"        block_size: {fmt.blockSize},",
                f"        texels_per_block: {fmt.texelsPerBlock},",
                f"        block_extent: [{bx[0]}, {bx[1]}, {bx[2]}],",
                f"        component_count: {len(fmt.components)},",
                f"        plane_count: {plane_count},",
                f"        is_compressed: {'true' if fmt.compressed else 'false'},",
                f"        is_depth: {'true' if is_depth else 'false'},",
                f"        is_stencil: {'true' if is_stencil else 'false'},",
                f"        is_srgb: {'true' if is_srgb else 'false'},",
                f"        components: [{', '.join(comp_strs)}],",
                "    },",
            ])
        lines.extend([
            "];",
            "",
            "pub fn format_info(format: sys::VkFormat) -> Option<&'static FormatInfo> {",
            "    match format {",
        ])
        for idx, fmt in enumerate(formats):
            lines.append(f"        sys::{fmt.name} => Some(&FORMAT_TABLE[{idx}]),")
        lines.extend([
            "        _ => None,",
            "    }",
            "}",
        ])
        (self.out_dir / "formats.rs").write_text("\n".join(lines) + "\n")

    def _emit_extensions(self):
        exts = [
            e for e in self.vk.extensions.values()
            if e.protect in ENABLED_PROTECTS and not e.provisional
        ]
        lines = [
            *LICENSE_HEADER,
            "// @generated by scripts/gen_vk.py from third_party/Vulkan-Headers/registry/vk.xml",
            "// DO NOT EDIT BY HAND.",
            "#![allow(dead_code, clippy::all)]",
            "",
            "use crate::generated::sys;",
            "",
            "#[derive(Copy, Clone, Debug)]",
            "pub struct ExtensionMeta {",
            "    pub name: &'static str,",
            "    pub spec_version: u32,",
            "    pub is_instance: bool,",
            "    pub is_device: bool,",
            "}",
            "",
            f"pub static EXTENSIONS: [ExtensionMeta; {len(exts)}] = [",
        ]
        for e in exts:
            lines.extend([
                "    ExtensionMeta {",
                f'        name: "{e.name}",',
                f"        spec_version: sys::{e.specVersion},",
                f"        is_instance: {'true' if e.instance else 'false'},",
                f"        is_device: {'true' if e.device else 'false'},",
                "    },",
            ])
        lines.extend([
            "];",
            "",
            "pub fn extension_meta(name: &str) -> Option<&'static ExtensionMeta> {",
            "    match name {",
        ])
        for idx, e in enumerate(exts):
            lines.append(f'        "{e.name}" => Some(&EXTENSIONS[{idx}]),')
        lines.extend([
            "        _ => None,",
            "    }",
            "}",
        ])
        (self.out_dir / "extensions.rs").write_text("\n".join(lines) + "\n")

    def _emit_handles(self):
        handles = [
            h for h in self.vk.handles.values()
            if h.protect in ENABLED_PROTECTS
        ]
        lines = [
            *LICENSE_HEADER,
            "// @generated by scripts/gen_vk.py from third_party/Vulkan-Headers/registry/vk.xml",
            "// DO NOT EDIT BY HAND.",
            "#![allow(dead_code, clippy::all)]",
            "",
            "use crate::generated::sys;",
            "",
            "/// Type tags for VROOOM's 64-bit generational non-dispatchable handles.",
            "#[repr(u8)]",
            "#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]",
            "pub enum HandleKind {",
            "    Unknown = 0,",
        ]
        for idx, h in enumerate(handles, start=1):
            variant = h.name[2:] if h.name.startswith("Vk") else h.name
            lines.append(f"    {variant} = {idx},")
        lines.extend([
            "}",
            "",
            "impl HandleKind {",
            "    pub const fn is_dispatchable(self) -> bool {",
            "        matches!(",
            "            self,",
        ])
        disp_variants = [
            f"Self::{h.name[2:] if h.name.startswith('Vk') else h.name}"
            for h in handles if h.dispatchable
        ]
        lines.append("            " + " | ".join(disp_variants))
        lines.extend([
            "        )",
            "    }",
            "",
            "    pub const fn object_type(self) -> sys::VkObjectType {",
            "        match self {",
            "            Self::Unknown => sys::VK_OBJECT_TYPE_UNKNOWN,",
        ])
        for h in handles:
            variant = h.name[2:] if h.name.startswith("Vk") else h.name
            lines.append(f"            Self::{variant} => sys::{h.type},")
        lines.extend([
            "        }",
            "    }",
            "}",
        ])
        (self.out_dir / "handles.rs").write_text("\n".join(lines) + "\n")


def main() -> None:
    if not VK_XML_PATH.is_file():
        raise FileNotFoundError(f"Missing {VK_XML_PATH}; did you initialize submodules?")

    with tempfile.TemporaryDirectory() as tmpdir:
        SetOutputDirectory(tmpdir)
        SetOutputFileName("unused.rs")
        SetTargetApiName("vulkan")
        SetMergedApiNames(None)

        gen = VrooomRustGenerator(OUT_DIR)
        opts = BaseGeneratorOptions(
            videoXmlPath=str(VIDEO_XML_PATH) if VIDEO_XML_PATH.is_file() else None
        )
        reg = Registry(gen, opts)
        tree = ElementTree.parse(str(VK_XML_PATH))
        reg.loadElementTree(tree)
        reg.apiGen()

    print(
        f"[gen_vk] Generated VROOOM Rust Vulkan boilerplate for Vulkan "
        f"{gen.vk.headerVersionComplete} into {OUT_DIR}"
    )


if __name__ == "__main__":
    main()
