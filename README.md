# ferrum-lm

A small Rust inference engine for [Andrej Karpathy's nanochat](https://github.com/karpathy/nanochat/) Transformer architecture. Its default build is a readable, zero-dependency (`std`-only) CPU reference implementation; an optional `gpu` feature adds a portable cross-vendor GPU backend built on [`wgpu`](https://wgpu.rs/) with runtime kernel autotuning.

> **Fork note (0.2.0):** `ferrum-lm` is a standalone fork of
> [claveren/nanochat-rs](https://github.com/claveren/nanochat-rs) (MIT), renamed from the
> earlier fork name `nanochat-rs`. The crate is published as `ferrum-lm` (library name
> `ferrum_lm`) with its own versioning, CLI, documentation, environment variables, and
> optional GPU backend. The upstream CPU engine and its public function signatures are
> preserved; the default build still has zero external dependencies. See
> [CHANGELOG.md](CHANGELOG.md), [docs/OPTIMIZATIONS.md](docs/OPTIMIZATIONS.md), and
> [docs/BACKENDS.md](docs/BACKENDS.md).

---

## Architectural Overview

Rather than relying on high-level tensor abstractions (such as PyTorch, Candle or Burn), all model weights, activations and key-value caches are stored as contiguous, flat 1D vectors (`Vec<f32>`) and indexed via explicit stride arithmetic. The CPU core keeps that layout end to end; the optional GPU backend packs the same tensors into storage buffers and runs WGSL shaders.

The forward pass implements the exact architectural specifications of `nanochat`:

* **Parameterless RMSNorm:** Functional root-mean-square normalisation without learnable affine parameters, applied post-embedding, pre-attention, pre-MLP, and pre-unembedding.
* **Split-Half RoPE:** Rotary Position Embeddings computed in-place by pairing feature index $i$ with $i + d_{\text{head}} / 2$.
* **QK-Norm:** Per-head RMS normalisation applied to queries and keys immediately following rotary embeddings.
* **Grouped-Query Attention (GQA):** Zero-copy head sharing mapping query head $h$ to shared key/value head $h_{\text{kv}} = \lfloor h / (n_{\text{heads}} / n_{\text{kv}}) \rfloor$.
* **Pre-Allocated KV Cache:** Contiguous tensor buffers of shape $L \times T_{\max} \times n_{\text{kv}} \times d_{\text{head}}$ written in-place at each decoding step without dynamic heap reallocation.
* **$\mathbf{ReLU}^2$ MLP & Logit Softcapping:** Feed-forward network utilising squared ReLU activations ($\max(0, x)^2$) and final vocabulary logits scaled via $15 \cdot \tanh(x / 15)$.

---

## Performance and Backends

### CPU core (default build)

* **SIMD matvec kernel:** `matmul` dispatches at runtime to an AVX2+FMA kernel on x86_64 (processing four output rows at a time to reuse loaded input vectors), with a portable scalar fallback for other targets.
* **Reusable scratch buffers:** `Scratch` + `forward_token_with_scratch` reuse all activation, logit, and attention-score buffers across decode steps instead of allocating per token/head. The original `forward_token` API remains available.
* **Faster RoPE:** rotation frequencies and `sin_cos` are computed once per feature pair and shared across heads, rather than recomputed for every head.
* **In-place RMSNorm and GQA score reuse:** embedding normalization writes in place, and `gqa_attention_with_scores` reuses a single score buffer across heads and layers.
* **No API breakage:** existing public functions (`rms_norm`, `matmul`, `softmax`, `apply_rope`, `qk_norm`, `gqa_attention`, `forward_token`) keep their original signatures.

### Optional GPU backend (`--features gpu`, off by default)

* **One shader set, multiple APIs:** `wgpu` lowers the WGSL compute shaders to Vulkan, Metal, DirectX 12, and OpenGL/GLES; native synchronous decode is supported in this release, while browser WebGPU would need an async readback API.
* **Persistent GPU state:** packed weights, activations, attention scores, and the KV cache stay in GPU memory; one command buffer is recorded per decode token.
* **Runtime adapter discovery:** `--list-adapters` reports adapters and their API; `--device`, `--adapter`, and `--no-software` select one. `auto` uses a hardware GPU when found and falls back to the CPU otherwise.
* **Runtime kernel autotuning:** scalar and `vec4` matvec kernels at workgroup sizes 64/128/256 are benchmarked per matrix shape. Modes are `off`, `auto`, and `cached` (default); cached choices live in a best-effort `.ferrum-tune` file keyed by adapter.
* **Same numerical contract:** GPU parity tests compare generated token IDs exactly with the CPU backend for vec4, scalar-only, forced-scalar, and autotuned configurations.

### Benchmark

`cargo run --release --example bench` runs a deterministic synthetic workload: `dim=512`, `hidden_dim=2048`, `n_layers=6`, `n_heads=8`, `n_kv_heads=4`, `head_dim=64`, `vocab_size=1024`, 32-token greedy decode.

Measured single-threaded on an Intel Core i5-7200U (AVX2+FMA). In the cleanest runs:

| Version | Time per token |
| :--- | ---: |
| Original scalar CPU kernel | ~28.3 ms |
| Optimized CPU kernel (0.2.0) | ~6.1–7.1 ms |

That is roughly **4.6× faster** than the original scalar CPU kernel with identical generated tokens; warm/thermal-throttled reruns landed around 3.4–4×. The workload streams about 70 MiB of `f32` weights per token, so it is primarily memory-bandwidth bound; the SIMD kernel closes the gap between scalar compute and available bandwidth.

The optional GPU comparison is reproducible and reported honestly:

```bash
cargo run --release --features gpu --example bench -- --gpu
```

On the same laptop (Intel HD Graphics 620, Mesa Vulkan 25.0.7), GPU decode was **slower** than the CPU for this small synthetic model: ~16.1–21.4 ms/token (including synchronous logits readback) and 0.13 s startup without autotuning or 0.78–0.85 s with a cold/autotune benchmark, versus ~6.6–7.1 ms/token on the CPU. llvmpipe software Vulkan was ~170.6 ms/token. The integrated GPU shares system memory bandwidth and each token waits for a host readback; the GPU backend is infrastructure for larger models, discrete GPUs, and future fused/batched kernels, not a claimed speedup on every machine. See [docs/BACKENDS.md](docs/BACKENDS.md) for the tested/untested matrix and [docs/BENCHMARKS.md](docs/BENCHMARKS.md) for full numbers and methodology.

## Documentation

- [Backends and GPU autotuning](docs/BACKENDS.md) — architecture, adapter selection, cache format, tested vs untested platforms.
- [Optimization notes](docs/OPTIMIZATIONS.md) — what changed in the decode loop and why.
- [Benchmark methodology](docs/BENCHMARKS.md) — CPU and GPU workloads, hardware, and how to reproduce them.
- [Contributing](CONTRIBUTING.md) — build, test, benchmark, and review expectations.
- [Changelog](CHANGELOG.md) — notable changes in this fork (0.2.0, 2026-12-18).

---

## File Structure

```text
ferrum-lm/
├── .github/workflows/ci.yml # Default CPU checks + GPU (Mesa lavapipe) job
├── Cargo.toml               # Optional gpu feature; default build has zero dependencies
├── CHANGELOG.md
├── CONTRIBUTING.md
├── LICENSE
├── README.md
├── docs/
│   ├── BACKENDS.md          # GPU backend, adapter selection, autotune, tested matrix
│   ├── BENCHMARKS.md        # CPU and GPU benchmark results and caveats
│   └── OPTIMIZATIONS.md     # Decode-loop and GPU optimization notes
├── examples/
│   └── bench.rs             # Deterministic CPU benchmark + optional --gpu comparison
├── scripts/
│   └── export_test.py       # PyTorch reference trainer and binary weight exporter
├── src/
│   ├── lib.rs               # Library root exporting core and backend modules
│   ├── math.rs              # rms_norm, matmul, softmax, apply_rope, qk_norm
│   ├── model.rs             # Config (+ validate), Weights, binary deserialisation
│   ├── engine.rs            # KVCache, Scratch, zero-copy GQA, forward pass
│   ├── backend/
│   │   ├── mod.rs           # InferenceBackend trait, errors, open(), re-exports
│   │   ├── cpu.rs           # CpuBackend wrapping the existing CPU forward pass
│   │   └── gpu/
│   │       ├── mod.rs       # GpuBackend, wgpu setup, pipelines, encode_step
│   │       ├── autotune.rs  # Tune modes, benchmarks, cache, reports
│   │       └── shaders/     # WGSL matvec scalar/vec4 and transformer ops
│   └── main.rs              # CLI entrypoint for text generation
└── tests/
    ├── parity_test.rs       # CPU numerical verification tests
    └── gpu_parity.rs        # GPU-vs-CPU token parity/autotune tests (skips without adapter)
```

---

## Quick Start

### 1. Prerequisites
* **Rust 1.88 or newer** (`rustc` and `cargo`) — install via [rustup.rs](https://rustup.rs)
* **Python 3** with `torch` and `numpy` (required only to train and export weights)
* **Optional GPU:** a working Vulkan, Metal, DirectX 12, or OpenGL/GLES driver. On Linux, Mesa's `llvmpipe`/`lavapipe` can stand in for CI and parity tests.

### 2. Export Reference Weights & Vocabulary
Run the included PyTorch script to train a small verification model on CPU, output the reference PyTorch sequence and serialise `model.bin` and `vocab.txt`:

```bash
python scripts/export_test.py
```

Example output:
```text
PyTorch output: the quick brown fox jumps over the lazy dog
Exported! Set vocab_size = 14 in Rust main.rs and start with token = 13
```

### 3. Run Tests & Inference in Rust
Verify the core math primitives with Cargo's test runner, then compile and execute the release binary:

```bash
cargo test
cargo run --release
```

Output:
```text
Generated text: the quick brown fox jumps over the lazy dog
```

To use the optional GPU backend:

```bash
cargo test --release --features gpu
cargo run --release --features gpu -- --list-adapters
cargo run --release --features gpu -- --device auto --verbose
# force a particular API/adapter or mode:
cargo run --release --features gpu -- --device vulkan --adapter llvmpipe --tune off
```

---

## Usage

After generating `model.bin` and `vocab.txt`, run the compiled binary from that working directory:

```bash
cargo run --release
```

With the `gpu` feature, the CLI accepts:

```text
--device <auto|cpu|gpu|vulkan|metal|dx12|gl|webgpu>   default: auto
--adapter <name>       case-insensitive adapter name substring
--tune <off|auto|cached>                              default: cached
--tune-cache <path>    default: .ferrum-tune (`none` disables)
--no-tune-cache        shorthand for --tune-cache none
--no-software          ignore llvmpipe/lavapipe/SwiftShader/WARP adapters
--force-scalar         use scalar matvec even for vec4-compatible shapes
--steps <n>            number of tokens to generate (default 8)
--list-adapters        print visible GPU adapters and exit
--verbose              print backend and autotune details to stderr
```

Environment variables `FERRUM_DEVICE`, `FERRUM_ADAPTER`, `FERRUM_TUNE`, `FERRUM_TUNE_CACHE`, and `FERRUM_NO_SOFTWARE` supply defaults; flags override them. `auto` uses a hardware GPU automatically when the feature is enabled, otherwise falls back to the CPU. Explicit GPU requests in a build without `--features gpu` return a clear error telling you to rebuild. Default stdout remains `Generated text: ...`.

### Library API (`ferrum_lm`)
Because the simple core inference components are exposed via `src/lib.rs`, the engine can also be embedded directly into other Rust applications:

```rust
use ferrum_lm::engine::{forward_token_with_scratch, KVCache, Scratch};
use ferrum_lm::model::{load_vocab, Config, Weights};

fn main() {
    let cfg = Config {
        vocab_size: 14,
        dim: 64,
        hidden_dim: 256,
        n_layers: 2,
        n_heads: 4,
        n_kv_heads: 2,
        head_dim: 16,
        max_seq_len: 64,
    };
    cfg.validate().expect("valid model configuration");

    let vocab = load_vocab("vocab.txt");
    let weights = Weights::load("model.bin", &cfg);
    let mut cache = KVCache::new(&cfg);
    let mut scratch = Scratch::new(&cfg);

    let mut token = 13; // starting token ID
    for pos in 0..8 {
        token = forward_token_with_scratch(
            token, pos, &cfg, &weights, &mut cache, &mut scratch,
        );
        print!("{} ", vocab[token]);
    }
}
```

The backend abstraction gives the same decode loop a runtime device choice:

```rust
use ferrum_lm::backend::{open, DeviceChoice, InferenceBackend};
use ferrum_lm::model::{Config, Weights};

fn decode(cfg: &Config, weights: &Weights) -> Result<(), Box<dyn std::error::Error>> {
    let mut backend = open(DeviceChoice::Auto, cfg, weights)?;
    eprintln!("using {}", backend.info());
    let mut token = 13;
    for pos in 0..8 {
        token = backend.forward_token(token, pos)?;
    }
    Ok(())
}
```

`open(DeviceChoice::Auto, ...)` picks a hardware GPU only when the `gpu` feature is built and a hardware adapter exists, otherwise `CpuBackend`. Use `GpuBackend::new(cfg, weights, &GpuOptions { .. })` for explicit API/adapter/autotune control. See [docs/BACKENDS.md](docs/BACKENDS.md) for the full API and options.

---

## Verification and Results

### 1. PyTorch vs. Rust Token Parity
Running the same prompt (`"the"`) for 8 autoregressive decoding steps produces identical token sequences between the PyTorch reference model and the Rust engine:

| Runtime | Generated Sequence |
| :--- | :--- |
| **PyTorch (`scripts/export_test.py`)** | `the quick brown fox jumps over the lazy dog` |
| **Rust (`cargo run --release`)** | `the quick brown fox jumps over the lazy dog` |

### 2. Unit & Integration Test Suite
Core tensor operations (`rms_norm`, `matmul`, `softmax`, split-half `apply_rope`, `qk_norm`, and zero-copy `gqa_attention`) are verified against analytical/naive references via `cargo test`, including varied non-multiple-of-vector-width shapes, reusable GQA score buffers, and scratch-buffer forward-pass parity. The default build runs 10 tests:

```text
running 10 tests
test test_apply_rope_matches_per_head_reference ... ok
test test_forward_token_scratch_matches_stateless_wrapper ... ok
test test_gqa_attention_matches_reference_and_reuses_scores ... ok
test test_gqa_single_token_attention ... ok
test test_matmul_matches_naive_for_varied_shapes ... ok
test test_matmul_strides ... ok
test test_qk_norm_matches_rms_norm ... ok
test test_rms_norm_unit_scale ... ok
test test_rope_pos_zero_identity ... ok
test test_softmax_sums_to_one ... ok

test result: ok. 10 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out
```

With `--features gpu`, seven additional GPU tests run when an adapter is visible (and skip cleanly with an explanation when none is present):

```text
running 7 tests
test gpu_rejects_invalid_config_before_adapter_lookup ... ok
test gpu_autotune_cached_roundtrip_matches_cpu ... ok
test gpu_autotune_auto_matches_fixed_kernels ... ok
test list_adapters_reports_names_or_is_empty ... ok
test gpu_force_scalar_matches_vec4_shape ... ok
test gpu_scalar_matches_cpu_for_non_vec4_shapes ... ok
test gpu_vec4_matches_cpu_and_validates_inputs ... ok

test result: ok. 7 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out
```

The GPU tests compare exact generated token sequences against `CpuBackend`; on the
development laptop they passed on Intel HD 620 Vulkan, and the benchmark/CLI parity checks
also passed on llvmpipe software Vulkan. `Config::validate()` / backend validation rejects
inconsistent dimensions and off-the-end steps with readable errors.

---

## Binary Weight Format (`model.bin`)

`model.bin` is a headerless, flat binary stream of IEEE 754 32-bit little-endian floating-point numbers (`f32`) serialised in row-major order:

1. `token_emb`: `[vocab_size, dim]`
2. `w_q`: `[n_layers, dim, dim]`
3. `w_k`: `[n_layers, n_kv_heads * head_dim, dim]`
4. `w_v`: `[n_layers, n_kv_heads * head_dim, dim]`
5. `w_o`: `[n_layers, dim, dim]`
6. `w_up`: `[n_layers, hidden_dim, dim]`
7. `w_down`: `[n_layers, dim, hidden_dim]`
8. `lm_head`: `[vocab_size, dim]`

Any `nanochat` checkpoint exported in this tensor order can be executed directly by updating the `Config` parameters in `src/main.rs`.

---

## Limitations

To prioritise clarity, zero external dependencies in the default build, and direct visibility into tensor memory layouts, this implementation makes several deliberate simplifications:

* **Single-Threaded CPU Execution:** Matrix-vector multiplications run sequentially on a single CPU thread in the default core. The hot path uses an AVX2+FMA kernel on x86_64 with a portable scalar fallback. GPU execution is available only through the optional `gpu` feature, which adds external dependencies and is not enabled by default.
* **GPU Backend Scope:** The GPU backend targets native `wgpu` APIs (Vulkan, Metal, DirectX 12, OpenGL/GLES) with synchronous logits readback, one token per command buffer, and simple per-operation kernels. Browser WebGPU/wasm32 is not supported by the synchronous API. It is slower than the CPU on the small synthetic benchmark on an integrated GPU; Metal and DirectX 12 paths are implemented but untested in this release. See [docs/BACKENDS.md](docs/BACKENDS.md).
* **No Embedded BPE Tokenizer:** Inference relies on a pre-tokenized, line-delimited `vocab.txt` lookup rather than a native Byte Pair Encoding (BPE) tokenizer (such as `tiktoken` or `rustbpe`) to encode arbitrary raw strings at runtime.
* **Greedy Decoding & Full-Precision (`f32`) Weights:** Token selection is restricted to deterministic greedy argmax sampling (no temperature, top-$k$ or top-$p$ sampling), and all weights are stored in uncompressed 32-bit floating-point format without quantisation (`int8`/`int4`).

---

## Future Work and Extensions

Several natural extensions build directly on this minimal baseline while preserving its emphasis on explicit memory control:

* **Post-Training Weight Quantisation (`int8` / `int4`):** Extending the binary serialisation format and `matmul` kernel to support symmetric row-wise `i8` quantisation with `f32` scaling factors, enabling empirical evaluation of memory footprint reduction (~75%) against numerical drift and token parity.
* **Zero-Dependency Multi-Threading (`std::thread::scope`):** Partitioning output rows in `matmul` and attention heads in `gqa_attention` across a persistent worker pool using only the standard library, to measure CPU scaling on top of the existing SIMD kernel without external crates.
* **Batched Matrix-Matrix Prefill (GEMM):** Processing multi-token prompt sequences simultaneously via tiled matrix-matrix multiplication rather than sequential token-by-token decoding, on CPU and GPU.
* **GPU Kernel Fusion and Async Decode:** Combining RMSNorm/matvec/residual stages, fusing attention, and pipelining multiple decode steps to reduce dispatch and readback overhead on larger models and discrete GPUs.

---

## References and Related Work

The transformer architecture is from Andrej Karpathy's [nanochat](https://github.com/karpathy/nanochat/). This fork's upstream is [claveren/nanochat-rs](https://github.com/claveren/nanochat-rs). The optional GPU backend was written against [`wgpu`](https://wgpu.rs/) and the WebGPU/WGSL specifications; other Rust inference projects that informed the design discussion include [Burn/CubeCL](https://github.com/tracel-ai/cubecl), [Candle](https://github.com/huggingface/candle), [mistral.rs](https://github.com/EricLBuehler/mistral.rs), [llama.cpp](https://github.com/ggml-org/llama.cpp), and [Cera](https://github.com/iravelmakina/cera). No code was copied from those projects.

## Citation

This implementation is based on the model architecture defined in Andrej Karpathy's `nanochat`. If you reference the upstream architecture, please cite:

```bibtex
@misc{nanochat,
  author = {Andrej Karpathy},
  title = {nanochat: The best ChatGPT that $100 can buy},
  year = {2025},
  publisher = {GitHub},
  url = {https://github.com/karpathy/nanochat}
}
```

## License

MIT. This fork retains the upstream MIT license and attribution; see [LICENSE](LICENSE).
