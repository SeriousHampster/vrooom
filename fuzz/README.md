# VROOOM Fuzzing & Sanitizer Harnesses

This standalone crate (`exclude = ["fuzz"]` in the root `Cargo.toml`) provides
`cargo-fuzz` / libFuzzer targets covering VROOOM's untrusted-input boundaries and
SIMD-vs-scalar differential invariants.

## Prerequisites

```bash
rustup toolchain install nightly --component miri,rust-src,llvm-tools-preview
cargo install cargo-fuzz
# Optional (needed by scripts/fuzz_seed_corpus.sh to compile in-tree GLSL shaders):
# sudo apt-get install -y glslang-tools
```

## Targets

| Target | Surface Covered |
|---|---|
| `fuzz_spirv_parse_validate` | `SpirvModule::from_words_with_spec`, `validate_for_jit`, `type_byte_size`/`type_alignment` |
| `fuzz_jit_compile` | Word-aligned SPIR-V mutator driving `compile_{compute,vertex,geometry,fragment}_shader_with_spec` and variable compute subgroup sizes (`4..=64`) with `VROOOM_VERIFY_IR=1` and `--features hardened` |
| `fuzz_binary_deserializers` | `VK_KHR_pipeline_binary` compute/graphics deserializers, Perfetto protobuf/IPC wire parsers, and `VK_KHR_acceleration_structure` deserialization/queries under `--features hardened,perfetto` |
| `fuzz_compressed_tex_decoders` | BC1–BC7, ASTC LDR (all 14 block sizes), ETC2/EAC, and YCbCr decoders |
| `fuzz_simd_vs_scalar_diff` | `Arbitrary`-driven differential oracle comparing SIMD vs scalar ROP/texture kernels on adversarial floats (`sNaN`, `qNaN`, `±Inf`, `-0.0`, subnormals) and unaligned pointers |

## Quick Start

```bash
# Seed SPIR-V corpus from in-tree test shaders (and optional extra directories):
./scripts/fuzz_seed_corpus.sh

# Run any target under nightly ASan (60 seconds example):
cargo +nightly fuzz run fuzz_spirv_parse_validate -- -max_total_time=60
cargo +nightly fuzz run fuzz_jit_compile -- -max_total_time=60
cargo +nightly fuzz run fuzz_binary_deserializers -- -max_total_time=60
cargo +nightly fuzz run fuzz_compressed_tex_decoders -- -max_total_time=60
cargo +nightly fuzz run fuzz_simd_vs_scalar_diff -- -max_total_time=60

# Minimize corpus after a run:
cargo +nightly fuzz cmin fuzz_jit_compile
```

## Miri Verification (Pure-Rust Crates)

```bash
MIRIFLAGS="-Zmiri-tree-borrows -Zmiri-strict-provenance -Zmiri-disable-isolation" \
  cargo +nightly miri test -p vrooom-spirv -p vrooom-vk -p vrooom-cmd -p vrooom-sched
```

## Vulkan Validation Layers

```bash
VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation ./scripts/run_vk_tests.sh --driver vrooom --suite local
```
