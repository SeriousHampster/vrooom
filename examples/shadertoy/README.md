# VROOOM Shadertoy Showcase & Compile-Scaling Suite

Original Apache-2.0 procedural Shadertoy GLSL shaders (zero external texture
assets required) for visual showcases and benchmarking VROOOM's SPIR-V →
Cranelift shader compilation time, peak compile RSS, JIT code size, and runtime
FPS against Mesa Lavapipe.

## Shaders

| File | Description | Target Size (SPIR-V insts) |
|---|---|---|
| `terrain_vista.glsl` | Procedural alpine mountain range (`fbmLo`/`fbmHi` ridged multifractal), adaptive terrain raymarching + bisection, soft shadows, AO, reflective glacial lake with capillary waves & Fresnel, volumetric sunlit clouds, Rayleigh/Mie sky, ACES tonemap. | ~1,400–2,000 (helper-call heavy) |
| `trippy_fractal.glsl` | Psychedelic 3D kaleidoscopic octahedral/Kali-set crystal cathedral tunnel with volumetric glow, orbit-trap spectral palette, tetrahedron normals, and chromatic-aberration reflections. | ~1,000–1,800 (transcendental heavy) |
| `scale_ladder.glsl` | Parameterized complexity ladder (`-DTIER=1..5`) ranging from a simple analytical sphere up to a 432-stage unrolled procedural spectral crystal mega-shader. | T1 ~250, T2 ~1.2K, T3 ~5K, T4 ~20K, T5 ~60K+ |

## Running

### Single-Pass Offscreen Benchmark & VROOOM-vs-Lavapipe Scaling Table
```bash
./scripts/run_shadertoy_bench.sh --driver both --res 640x360 --frames 15
./scripts/run_shadertoy_bench.sh --driver both --spirv-opt --jit-microbench --screenshots-dir /tmp/vrooom_shots
```

### Pure Rust JIT Compile + Raw Wave Microbenchmark (`vrooom-jit`)
```bash
cargo run --release -p vrooom-jit --example shader_compile_bench -- /path/to/shader.frag.spv
```

### Interactive / Headless Window via `vulkan-shadertoy-launcher`
```bash
./scripts/run_shadertoy.sh --driver vrooom --shader examples/shadertoy/terrain_vista.glsl --fps
./scripts/run_shadertoy.sh --driver vrooom --shader examples/shadertoy/trippy_fractal.glsl --fps
./scripts/run_shadertoy.sh --driver both --headless --shader examples/shadertoy/scale_ladder.glsl -DTIER=3 --frames 20 --measure
```
