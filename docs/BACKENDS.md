# Backends and GPU autotuning

`ferrum-lm` (library crate `ferrum_lm`) 0.2.0 keeps its default build dependency-free: with no Cargo features the
crate is the original `std`-only CPU engine. The optional `gpu` feature adds a second
implementation of the same decode-step interface, backed by [`wgpu`](https://wgpu.rs/).
`wgpu` translates one set of WGSL compute shaders to Vulkan, Metal, DirectX 12,
OpenGL/GLES, and (in browser builds) WebGPU.

The feature is off by default. Enabling it adds `wgpu`, `pollster`, and `bytemuck` and
their transitive dependencies; the CPU-only build is unchanged.

```bash
# Default build: std-only CPU engine
cargo test --release
cargo run --release

# Optional build: CPU + GPU backends
cargo test --release --features gpu
cargo run --release --features gpu -- --list-adapters
cargo run --release --features gpu -- --device gpu
```

## Public API

Everything is re-exported from `ferrum_lm::backend`:

| Item | Purpose |
| :--- | :--- |
| `InferenceBackend` | `info()`, `reset()`, `forward_token(token, pos)`, `tune_report()` |
| `CpuBackend` | Wraps the existing SIMD/scratch CPU forward pass (default build and `gpu` builds) |
| `GpuBackend` | `wgpu` compute backend, built with `GpuOptions` |
| `open(DeviceChoice, &Config, &Weights)` | Convenience constructor returning `Box<dyn InferenceBackend>` |
| `DeviceChoice` | `Auto`, `Cpu`, and (with `gpu`) `Gpu(GraphicsApi)` |
| `GpuOptions` | Adapter, API, software-adapter, and autotuning controls |
| `GraphicsApi` | `Auto`, `Vulkan`, `Metal`, `Dx12`, `Gl`, `BrowserWebGpu` |
| `AutotuneMode` | `Off`, `Auto`, `Cached` |
| `TuneReport` / `TuneEntry` | Selected kernel and source per matrix shape |
| `list_adapters()` / `AdapterSummary` | Diagnostic list of adapters visible to `wgpu` |
| `BackendInfo` | Backend, API, device name, driver, and software flag |

`InferenceBackend::forward_token` validates the token and position and returns
`BackendError::InvalidToken` or `BackendError::PositionOutOfRange` instead of panicking.
`Config::validate()` / `BackendError::InvalidConfig` catch inconsistent dimensions
(including odd `head_dim`, which split-half RoPE cannot represent) before a GPU device is
created.

The original stateless CPU functions (`engine::forward_token`, `engine::forward_token_with_scratch`,
`math::matmul`, etc.) keep their signatures and behavior. `CpuBackend` simply owns a
`KVCache` and `Scratch` around `forward_token_with_scratch`.

### Selecting a backend

`open(DeviceChoice::Auto, cfg, weights)` tries the GPU first only when the `gpu` feature
is enabled and a **hardware** adapter is present; software adapters such as llvmpipe or
SwiftShader are skipped in `Auto` mode so a machine without a usable GPU falls back to
the CPU backend instead of running slower on a software rasteriser. Other GPU
initialisation errors are returned rather than hidden.

`GpuBackend::new(cfg, weights, &options)` gives full control. With `GpuOptions::default()`
software adapters are allowed (`allow_software: true`) and are ranked after hardware
adapters, which is useful for CI and parity testing.

```rust
use ferrum_lm::backend::{open, DeviceChoice, InferenceBackend};
use ferrum_lm::model::{Config, Weights};

fn run(cfg: &Config, weights: &Weights) -> Result<(), Box<dyn std::error::Error>> {
    let mut backend = open(DeviceChoice::Auto, cfg, weights)?;
    eprintln!("using {}", backend.info());
    let mut token = 13 % cfg.vocab_size;
    for pos in 0..8 {
        token = backend.forward_token(token, pos)?;
    }
    Ok(())
}
```

> The snippet above needs the `gpu` feature only for `DeviceChoice::Gpu`; `Auto` and
> `Cpu` compile in the default build.

## Adapter discovery and selection

`GpuBackend::new` creates a `wgpu::Instance` for the requested backend set and enumerates
adapters with `enumerate_adapters`. Selection rules:

1. If `adapter_name` is set, only adapters whose name contains that substring
   (case-insensitive) are considered. This is how tests force a specific device, for
   example `--adapter llvmpipe`.
2. Unless `allow_software` is true, adapters detected as software/CPU are skipped.
3. Remaining adapters are ranked by device class first (discrete, integrated, virtual,
   other, software/CPU), then by backend priority (Vulkan, Metal, DirectX 12, OpenGL/GLES,
   WebGPU, no-op).
4. If no adapter remains, construction fails with `BackendError::NoAdapter` listing the
   adapters that were visible. `open(DeviceChoice::Auto, ...)` and the CLI's default
   `auto` device treat `NoAdapter` as a signal to fall back to the CPU; explicit GPU
   requests return the error.

Software detection covers `DeviceType::Cpu`, llvmpipe/lavapipe, SwiftShader, softpipe,
WARP, and names containing "software". Some drivers report a software implementation with
a misleading device type, so both signals are used.

`list_adapters()` returns the same candidates in ranked order:

```bash
cargo run --release --features gpu -- --list-adapters
```

Example output on the development laptop (Debian 13, Mesa 25.0.7):

```text
Intel(R) HD Graphics 620 (KBL GT2) [Vulkan]
Mesa Intel(R) HD Graphics 620 (KBL GT2) [GL/GLES]
llvmpipe (LLVM 19.1.7, 256 bits) [Vulkan] (software)
```

`GpuBackend::new` checks packed weights and KV-cache element counts against the adapter's
`max_storage_buffer_binding_size` and `max_buffer_size` limits and rejects 32-bit offset
overflow with readable `BackendError::Init` errors. It also validates every weight slice
length against `Config`.

## What the GPU backend executes

At construction time the CPU-side weights are packed into one contiguous `f32` storage
buffer in this order: `token_emb`, `w_q`, `w_k`, `w_v`, `w_o`, `w_up`, `w_down`, `lm_head`.
All weights, activations, attention scores, and the KV cache stay in GPU memory across
decode steps. A decode step records one command encoder containing a single compute pass
with these dispatches (mirroring the CPU `engine.rs` math):

| Stage | WGSL shader | Work |
| :--- | :--- | :--- |
| Embedding | `embed` | copy token row from packed weights to `x` |
| RMSNorm | `rms_norm` | parameterless RMSNorm (`epsilon = 1e-6`), 128-thread reduction |
| Matvec | `matvec_scalar` / `matvec_vec4` | one workgroup per output row; scalar or `vec4<f32>` loads |
| RoPE | `rope` | split-half rotation, in place, one dispatch for all heads |
| QK-norm | `qk_norm` | per-head RMSNorm after RoPE, in place |
| Attention | `attn_scores`, `attn_softmax`, `attn_pv` | GQA scores over positions `0..=pos`, softmax, value-weighted sum |
| Residual | `add_residual` | add projection output to the residual stream in place |
| MLP | `relu2` | in-place squared ReLU |
| Logits | `rms_norm`, matvec, `softcap` | final RMSNorm, LM-head matvec, `15 * tanh(x / 15)` |

The vec4 matvec variant is enabled only when `dim`, `hidden_dim`, and `head_dim` are all
multiples of four (and `force_scalar` is false), which guarantees every matrix width,
packed-weight offset, and buffer size is 16-byte aligned. `force_scalar: true` exercises
the scalar path on any shape.

Each dispatch gets its parameters from a 64-byte uniform block (`Params`) placed in a
single dynamic-offset uniform buffer. The pool is sized for `18 * n_layers + 16` slots and
aligned to the adapter's `min_uniform_buffer_offset_alignment`. Buffers are either
read-only or read-write in the shader so `wgpu`'s validation never sees the same storage
buffer bound as both readable and writable in one bind group; operations that transform a
tensor in place (RoPE, QK-norm, softmax, ReLU², softcap) use dummy read bindings for the
unused slots.

Logits are copied into a `MAP_READ` staging buffer after the compute pass; the argmax is
computed on the CPU (first strict maximum, matching the CPU engine's tie behavior).

### Synchronous readback caveat

`forward_token` is a synchronous API: it submits the command buffer and waits for the
mapping callback with `device.poll(PollType::wait_indefinitely())`. This works on native
`wgpu` backends (Vulkan, Metal, DirectX 12, OpenGL/GLES). Browser WebGPU (`wasm32`
targets) does not allow blocking waits on the main thread and returns an error from this
code path. The shaders are portable WGSL and the backend architecture is API-agnostic, but
browser support would require an async `forward_token` API and an event-loop integration;
that is not part of 0.2.0.

## Runtime autotuning

The matvec kernel has six candidates: `scalar` and `vec4`, each compiled at workgroup
sizes 64, 128, and 256. The best choice depends on the GPU, driver, and matrix shape
(`rows x cols`). Instead of hard-coding one, `GpuBackend` selects a kernel for each unique
shape in the model:

- `(dim, dim)` for Q, O, and other square projections
- `(kv_dim, dim)` for K and V
- `(hidden_dim, dim)` for W_up
- `(dim, hidden_dim)` for W_down
- `(vocab_size, dim)` for the LM head

`AutotuneMode` controls the strategy:

| Mode | Behavior |
| :--- | :--- |
| `Off` | No benchmarking or cache I/O. Uses `vec4` at workgroup 128 when allowed, otherwise `scalar` 128. Report source is `default`. |
| `Auto` | Benchmarks every shape on each launch. In-memory only, never reads or writes a cache. Report source is `benchmarked`. |
| `Cached` (default) | Loads cached winners for the exact shape and adapter, benchmarks only missing shapes, and writes them back. Report source is `cached` or `benchmarked`. |

### How a shape is benchmarked

For each candidate, the backend binds a dedicated scratch input/output buffer pair and a
bind group over the packed weights, writes candidate parameters into the uniform buffer,
runs two warm-up dispatches (shader compilation and clock ramp-up), then times
`tune_trials` (default 3) submissions. Each submission dispatches the kernel repeatedly
(`tune_iterations`; `0` picks `clamp(2_000_000 / (rows * cols), 4, 24)`) so that launch
and synchronization overhead is amortized. The trial time is divided by the iteration
count, the fastest trial is kept, and the candidate with the lowest per-dispatch time
wins. Ties keep the earlier candidate (scalar first).

`TuneReport` is available from `GpuBackend::tune_report()` and the CLI `--verbose` flag:

```text
      64x64     vec4   workgroup=64  [cached]
      32x64     scalar workgroup=64  [cached]
     256x64     scalar workgroup=64  [cached]
      64x256    vec4   workgroup=64  [cached]
      14x64     scalar workgroup=64  [cached]
```

Microbenchmark noise is real. On the Intel HD 620 development laptop, repeated runs have
selected either `vec4` or `scalar` for a given shape depending on thermal state and
driver scheduling, and the throughput difference is small for tiny matrices. The cache
stores whichever kernel won that session; delete `.ferrum-tune` (or pass
`--tune auto`) to re-measure. Do not treat cached results as portable across machines,
adapters, or major driver updates.

### Cache format and failure handling

The default cache path is `.ferrum-tune` in the current working directory (ignored by
git). `--tune-cache <path>` / `GpuOptions::cache_path` overrides it; `none` or `None`
disables disk I/O. The file is plain tab-separated text with a header comment:

```text
# ferrum-lm autotune cache v1 (generated; safe to delete)
# adapter	rows	cols	kernel	workgroup
wgpu/Vulkan|Intel(R) HD Graphics 620 (KBL GT2)|8086:5916|hardware	256	512	vec4	64
```

The adapter key is `api|adapter name|vendor_id:device_id|hardware|software`. It does not
include the driver version, so a driver upgrade reuses the prior choices until the cache
is deleted. The key is sanitized so tabs/newlines in adapter names cannot corrupt the
format. Cache reads and writes are best-effort: missing files, malformed lines, and
read-only directories never fail inference; they just mean the shape is benchmarked again
next time (or falls back to defaults when tuning is on). Entries for other adapters in the
same file are preserved when updating.

## CLI

The binary in `src/main.rs` uses the backend layer. With the feature disabled it remains
CPU-only; GPU flags produce a clear error explaining how to rebuild with
`--features gpu`.

```text
--device <auto|cpu|gpu|vulkan|metal|dx12|gl|webgpu>   default: auto
--adapter <name>       case-insensitive adapter name substring
--tune <off|auto|cached>                              default: cached
--tune-cache <path>    default: .ferrum-tune (`none` disables)
--no-tune-cache        same as --tune-cache none
--no-software          ignore llvmpipe/lavapipe/SwiftShader/WARP adapters
--force-scalar         use scalar matvec even for vec4-compatible shapes
--steps <n>            number of tokens to generate (default 8)
--list-adapters        print adapters visible to wgpu and exit
--verbose              print backend and autotune details to stderr
```

Environment variables `FERRUM_DEVICE`, `FERRUM_ADAPTER`, `FERRUM_TUNE`,
`FERRUM_TUNE_CACHE`, and `FERRUM_NO_SOFTWARE` provide defaults that flags override.
`auto` uses a GPU only if a hardware adapter is found (or an explicit `--adapter` is
given); otherwise it prints a note in verbose mode and uses the CPU backend. Default
stdout remains `Generated text: ...`.

## Benchmarks and tested hardware

The full benchmark results and methodology are in [BENCHMARKS.md](BENCHMARKS.md).
The short version from the 0.2.0 development machine (Intel Core i5-7200U, Intel HD
Graphics 620 via Mesa Vulkan 25.0.7, 32 decode steps, synthetic 70 MiB model):

| Backend / settings | Time per token | Notes |
| :--- | ---: | :--- |
| CPU (`forward_token_with_scratch`) | ~6.6–7.1 ms | AVX2+FMA, single thread |
| GPU Vulkan (`AutotuneMode::Auto`) | ~16.1 ms | 0.85 s init including autotune |
| GPU Vulkan (`AutotuneMode::Off`) | ~16.5 ms | 0.13 s init |
| GPU Vulkan (`Cached`, warm cache) | ~16.5 ms | 0.13 s init, no benchmarking |
| GPU Vulkan llvmpipe (software) | ~170.6 ms | 0.22 s init with tuning off |

On this small model the GPU backend is **slower than the CPU backend**. The model's
matrices are memory-bound, the Intel HD 620 shares system memory bandwidth, and each
token performs one host round-trip to read back logits before the next token can be
encoded. The GPU backend is honest infrastructure for larger models, more layers, or
discrete GPUs, and for future fused/prefill kernels; it is not presented as a speedup for
this particular synthetic workload.

### Tested vs untested

| Platform | Status in 0.2.0 |
| :--- | :--- |
| Linux x86_64, Vulkan, Intel HD 620 (hardware) | Tested locally; parity tests pass |
| Linux x86_64, Vulkan, llvmpipe (software) | Tested locally via `--adapter llvmpipe`; parity tests pass |
| Linux x86_64, OpenGL/GLES, Mesa | Adapter enumerated; full inference not separately validated |
| macOS / iOS, Metal | Not tested (no hardware available) |
| Windows, DirectX 12 (including WARP) | Not tested (no hardware available) |
| Android / other Vulkan devices | Not tested |
| Browser WebGPU / wasm32 | Not supported by the synchronous API (see caveat above) |

CI runs the GPU tests and a benchmark smoke test on Ubuntu using Mesa's lavapipe/llvmpipe
software Vulkan driver, so the software path stays covered without GPU runners. The
parity tests exercise both vec4-eligible and scalar-only shapes, forced-scalar mode,
config validation, adapter enumeration, and the autotune cache round trip.

## References and related projects

This backend was written from scratch against the `wgpu` API and WGSL specs. The following
projects were useful context for architecture and API design; no code was copied from
them:

- [wgpu](https://wgpu.rs/) and [WebGPU](https://www.w3.org/TR/webgpu/) — the portable GPU
  abstraction and shader language.
- [Burn](https://burn.dev/) / [CubeCL](https://github.com/tracel-ai/cubecl) — Rust
  multi-backend tensor and kernel DSL work.
- [Candle](https://github.com/huggingface/candle) — a minimal Rust ML framework with
  multiple backends.
- [mistral.rs](https://github.com/EricLBuehler/mistral.rs) — Rust LLM inference using
  `wgpu`/other backends.
- [llama.cpp](https://github.com/ggml-org/llama.cpp) — practical CPU/GPU LLM inference
  and kernel dispatch patterns.
- [Cera](https://github.com/iravelmakina/cera) — a small Rust inference engine.

The transformer architecture itself follows Andrej Karpathy's
[nanochat](https://github.com/karpathy/nanochat/), and this repository is a fork of
[claveren/nanochat-rs](https://github.com/claveren/nanochat-rs).
