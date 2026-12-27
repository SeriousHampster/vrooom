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

use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn env_for_target(base: &str, target: &str) -> Option<String> {
    let target_us = target.replace('-', "_");
    env::var(format!("{base}_{target_us}"))
        .ok()
        .or_else(|| env::var(format!("{base}_{}", target_us.to_ascii_uppercase())).ok())
        .or_else(|| env::var(base).ok())
        .filter(|v| !v.trim().is_empty())
}

fn find_wayland_protocols_dir() -> Option<PathBuf> {
    if let Ok(dir) = env::var("WAYLAND_PROTOCOLS_DIR") {
        let p = PathBuf::from(dir);
        if p.is_dir() {
            return Some(p);
        }
    }
    if let Ok(out) = Command::new("pkg-config")
        .args(["--variable=pkgdatadir", "wayland-protocols"])
        .output()
    {
        if out.status.success() {
            let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
            if !s.is_empty() {
                let p = PathBuf::from(s);
                if p.is_dir() {
                    return Some(p);
                }
            }
        }
    }
    let fallback = PathBuf::from("/usr/share/wayland-protocols");
    fallback.is_dir().then_some(fallback)
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=src/wsi_wayland.c");
    println!("cargo:rerun-if-changed=src/wsi_xcb.c");
    for var in [
        "CC",
        "AR",
        "CFLAGS",
        "PKG_CONFIG_PATH",
        "WAYLAND_PROTOCOLS_DIR",
    ] {
        println!("cargo:rerun-if-env-changed={var}");
    }

    if env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("android") {
        println!("cargo:rustc-link-lib=nativewindow");
        println!("cargo:rustc-link-lib=log");
        return;
    }

    // Offscreen / headless Linux build (`--no-default-features`): skip Wayland/XCB C shims
    // and system windowing libraries; `VK_EXT_headless_surface` remains built-in.
    if env::var_os("CARGO_FEATURE_WSI").is_none() {
        return;
    }

    let target = env::var("TARGET").unwrap_or_default();
    let target_under = target.replace('-', "_");
    let target_under_upper = target_under.to_ascii_uppercase();
    for var in ["CC", "AR", "CFLAGS"] {
        if !target.is_empty() {
            println!("cargo:rerun-if-env-changed={var}_{target_under}");
            println!("cargo:rerun-if-env-changed={var}_{target_under_upper}");
        }
    }
    let host = env::var("HOST").unwrap_or_default();
    let explicit_cc = env_for_target("CC", &target);
    let cc = explicit_cc.clone().unwrap_or_else(|| "clang".to_string());
    let ar = env_for_target("AR", &target).unwrap_or_else(|| "ar".to_string());
    let mut extra_cflags: Vec<String> = env_for_target("CFLAGS", &target)
        .map(|s| s.split_whitespace().map(str::to_string).collect())
        .unwrap_or_default();
    if explicit_cc.is_none()
        && !target.is_empty()
        && !host.is_empty()
        && target != host
        && !extra_cflags
            .iter()
            .any(|f| f == "--target" || f == "-target" || f.starts_with("--target="))
    {
        extra_cflags.push(format!("--target={target}"));
    }

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR not set"));
    let proto_root = find_wayland_protocols_dir().expect(
        "wayland-protocols directory not found via pkg-config or /usr/share/wayland-protocols \
         (build with --no-default-features for headless/offscreen Linux without WSI)",
    );
    let dmabuf_xml_candidates = [
        proto_root.join("stable/linux-dmabuf/linux-dmabuf-v1.xml"),
        proto_root.join("unstable/linux-dmabuf/linux-dmabuf-unstable-v1.xml"),
    ];
    let dmabuf_xml = dmabuf_xml_candidates
        .iter()
        .find(|p| Path::new(p).exists())
        .unwrap_or_else(|| {
            panic!(
                "linux-dmabuf wayland protocol XML not found under {}",
                proto_root.display()
            )
        });

    let proto_h = out_dir.join("linux-dmabuf-client-protocol.h");
    let proto_c = out_dir.join("linux-dmabuf-client-protocol.c");

    let st = Command::new("wayland-scanner")
        .arg("client-header")
        .arg(dmabuf_xml)
        .arg(&proto_h)
        .status()
        .expect("failed to execute wayland-scanner client-header");
    assert!(st.success(), "wayland-scanner client-header failed");

    let st = Command::new("wayland-scanner")
        .arg("private-code")
        .arg(dmabuf_xml)
        .arg(&proto_c)
        .status()
        .expect("failed to execute wayland-scanner private-code");
    assert!(st.success(), "wayland-scanner private-code failed");

    let proto_o = out_dir.join("linux-dmabuf-client-protocol.o");
    let shim_o = out_dir.join("wsi_wayland.o");
    let xcb_o = out_dir.join("wsi_xcb.o");
    let lib_a = out_dir.join("libvrooom_wsi_wl.a");

    let base_flags = ["-O2", "-fPIC", "-fvisibility=hidden", "-Wall", "-Wextra"];

    let st = Command::new(&cc)
        .args(base_flags)
        .args(&extra_cflags)
        .arg("-c")
        .arg(&proto_c)
        .arg("-o")
        .arg(&proto_o)
        .status()
        .expect("failed to compile linux-dmabuf-client-protocol.c");
    assert!(
        st.success(),
        "{cc} failed on linux-dmabuf-client-protocol.c"
    );

    let st = Command::new(&cc)
        .args(base_flags)
        .args(&extra_cflags)
        .arg("-I")
        .arg(&out_dir)
        .args(["-c", "src/wsi_wayland.c", "-o"])
        .arg(&shim_o)
        .status()
        .expect("failed to compile src/wsi_wayland.c");
    assert!(st.success(), "{cc} failed on src/wsi_wayland.c");

    let st = Command::new(&cc)
        .args(base_flags)
        .args(&extra_cflags)
        .args(["-c", "src/wsi_xcb.c", "-o"])
        .arg(&xcb_o)
        .status()
        .expect("failed to compile src/wsi_xcb.c");
    assert!(st.success(), "{cc} failed on src/wsi_xcb.c");

    let st = Command::new(&ar)
        .arg("rcs")
        .arg(&lib_a)
        .arg(&proto_o)
        .arg(&shim_o)
        .arg(&xcb_o)
        .status()
        .expect("failed to run ar");
    assert!(st.success(), "{ar} failed");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=vrooom_wsi_wl");
    println!("cargo:rustc-link-lib=wayland-client");
    println!("cargo:rustc-link-lib=xcb");
    println!("cargo:rustc-link-lib=xcb-shm");
}
