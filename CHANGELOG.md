# Changelog

All notable changes to this fork are recorded here. The format is loosely based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project follows semantic
versioning once it starts publishing releases.

## [0.2.0] - 2026-12-18

This is the first standalone 0.2.0 release of `ferrum-lm`, a fork of
[claveren/nanochat-rs](https://github.com/claveren/nanochat-rs) previously developed
under the fork name `nanochat-rs`. The project, crate, binary, CLI, environment variable
prefix (`FERRUM_*`), and autotune cache (`.ferrum-tune`) were renamed to `ferrum-lm`
(library crate `ferrum_lm`); upstream nanochat architecture and attribution are
unchanged. The default build remains the original `std`-only, zero-dependency CPU
engine; the `gpu` Cargo feature is optional and off by default.

### Added

- `backend` module with the `InferenceBackend` trait, `BackendInfo`, `BackendError`,
  `DeviceChoice`, `open`, and the default `CpuBackend`.
- Optional `gpu` Cargo feature (disabled by default) adding a portable `wgpu` compute
  backend (`GpuBackend`) with WGSL shaders for embedding, RMSNorm, matvec, split-half RoPE,
  QK-norm, GQA attention, residuals, squared-ReLU MLP, LM head, and logit softcapping.
  The shaders target Vulkan, Metal, DirectX 12, OpenGL/GLES, and browser WebGPU; this
  release's synchronous readback is supported on native backends.
- `GpuOptions` with API selection (`GraphicsApi`), case-insensitive adapter name filter,
  software-adapter control, `force_scalar`, and autotuning configuration.
- Runtime matvec autotuning (`AutotuneMode::{Off, Auto, Cached}`): benchmarks `scalar` and
  `vec4` kernels at workgroup sizes 64/128/256 per `(rows, cols)` shape, selects the
  fastest, reports choices through `TuneReport`/`TuneEntry`, and can persist per-adapter
  results in a plain-text `.ferrum-tune` cache (best-effort I/O; `none` disables it).
- `list_adapters()` / `AdapterSummary` for diagnosing adapter discovery across backends.
- `Config::validate()` and backend-side configuration validation, including the even
  `head_dim` requirement for split-half RoPE and weight/KV size checks against adapter
  buffer limits.
- `tests/gpu_parity.rs`: exact token-sequence parity against `CpuBackend` for vec4-eligible
  shapes, scalar-only shapes, forced-scalar mode, `AutotuneMode::Auto`, cached-autotune
  round trip, config validation, and adapter enumeration. Tests skip cleanly when no GPU
  adapter is available.
- Optional GPU comparison in `examples/bench.rs` (`--gpu` / `--device gpu`, `--adapter`,
  `--tune`, `--tune-cache`, `--steps`, `--rounds`). The default benchmark output and CPU
  path are unchanged.
- CLI options in `src/main.rs`: `--device auto|cpu|gpu|vulkan|metal|dx12|gl|webgpu`,
  `--adapter`, `--tune`, `--tune-cache`, `--no-tune-cache`, `--no-software`,
  `--force-scalar`, `--list-adapters`, `--verbose`, and `--steps`, plus
  `FERRUM_DEVICE`, `FERRUM_ADAPTER`, `FERRUM_TUNE`, `FERRUM_TUNE_CACHE`, and
  `FERRUM_NO_SOFTWARE` environment defaults. Explicit GPU requests in a CPU-only build
  return a clear error.
- `docs/BACKENDS.md` documenting the GPU architecture, adapter selection, autotuning,
  cache format, tested vs untested platforms, and honest benchmark interpretation.
- CI job exercising the `gpu` feature on Ubuntu with Mesa Vulkan (lavapipe/llvmpipe):
  tests, clippy, and a GPU benchmark smoke test.
- `Scratch`, a reusable set of activation, logit, and attention-score buffers.
- `forward_token_with_scratch` for allocation-free decode loops.
- `gqa_attention_with_scores` for reusing the attention score buffer across heads.
- `rms_norm_in_place` for normalizing the embedding vector without a temporary buffer.
- `examples/bench.rs`, a deterministic benchmark for the decode loop.
- Parity tests for SIMD matmul shapes, RoPE, QK-norm, GQA, and the scratch-buffer forward
  pass.

### Changed

- Default `auto` device selection and `open(DeviceChoice::Auto, ...)` use a hardware GPU
  only when one is discovered and fall back to the CPU otherwise; software adapters are
  reserved for explicit GPU requests. The CLI `--device auto` likewise reports fallback in
  verbose mode instead of silently selecting llvmpipe.
- Matrix-vector multiplication in the CPU core dispatches to an AVX2+FMA kernel on
  x86_64 and keeps a portable scalar fallback for other targets.
- `apply_rope` computes the rotation angle once per feature pair instead of once per head.
- `forward_token` now uses the shared scratch-buffer path internally while keeping its
  original signature.
- README, `docs/OPTIMIZATIONS.md`, `docs/BENCHMARKS.md`, and `CONTRIBUTING.md` now cover
  the CPU core, optional GPU backend, autotuning, reproducible GPU benchmarks, and the
  crate's own 0.2.0 versioning and maintenance identity while retaining upstream
  attribution.

### Fixed

- `matmul` validates all buffer lengths before entering the unsafe SIMD kernel, so a short
  buffer panics instead of reading out of bounds.
- GPU backend validates weight tensor lengths, storage limits, and 32-bit offset ranges
  up front instead of failing inside shader validation.

## [0.1.0]

- Initial upstream revision (`233fd88`) of claveren/nanochat-rs: zero-dependency nanochat
  inference engine with RMSNorm, split-half RoPE, QK-norm, GQA, KV cache, ReLU² MLP, and
  greedy decoding.
