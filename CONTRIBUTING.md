# Contributing

Thanks for taking a look at the project. This is a small reference implementation, so the
bar for changes is less about feature count and more about keeping the code readable and
the numerics easy to verify.

## Before you open a pull request

Run the same checks CI runs:

```bash
cargo fmt --all -- --check
cargo clippy --all-targets -- -D warnings
cargo test --release
cargo run --release --example bench
```

The default build must stay dependency-free (`std` only). If you touch the optional GPU
backend or the backend abstraction, also run the `gpu` feature checks:

```bash
cargo fmt --all -- --check
cargo clippy --all-targets --features gpu -- -D warnings
cargo test --release --features gpu
cargo run --release --features gpu --example bench -- --gpu --steps 8 --rounds 1
```

`tests/gpu_parity.rs` skips cleanly when `wgpu` reports no adapter. On a machine with a
GPU (or Mesa's llvmpipe/lavapipe software Vulkan driver) it compares generated token IDs
against `CpuBackend` for vec4, scalar-only, forced-scalar, and autotuned runs. CI runs the
GPU checks with `mesa-vulkan-drivers` installed on Ubuntu; if you change a shader, make
sure the parity tests still pass on at least one dedicated or software adapter and note
which adapter you used in the pull request.

The autotune cache (`.nanochat-tune`) is machine- and adapter-specific. Do not commit it
or use it as benchmark evidence; delete it or pass `--tune auto` to re-measure. If you
change adapter discovery or cache format, update `docs/BACKENDS.md` and the cache
round-trip test.

If you changed the hot path, also run the benchmark before and after your change on the
same machine and include both numbers in the pull request. A performance claim without a
reproducible command is hard to review. For GPU numbers, state the adapter, driver/API,
autotune mode, and whether the cache was warm or cold; do not compare numbers from a
different adapter or tuning mode.

## What fits the project

- Small, focused changes that preserve the default zero-dependency, `std`-only design.
  GPU code belongs behind the optional `gpu` feature.
- Optimizations that keep the explicit stride arithmetic and memory layout visible.
- Tests that compare optimized code against a straightforward reference implementation.
- Documentation that explains the reasoning, not just the result.

## What to avoid

- Adding a tensor framework or a large dependency for a small amount of glue code.
- Hiding allocations in the decode loop. If a buffer can be reused, prefer passing it in.
- Unsafe code without a clear safety argument. SIMD intrinsics are fine when they are
  behind runtime feature detection and the slice bounds are checked before the call.
- Changing the public API when a new function or type can be added alongside the old one.

## Numerical parity

FMA and SIMD change the rounding of individual operations. For primitive tests, compare
against a naive reference with a small tolerance. For end-to-end checks, compare generated
token IDs exactly; that is the behaviour users actually observe.

If you change the forward pass, please add or update a parity test. The existing
`tests/parity_test.rs` has examples for matmul, RoPE, GQA, and the scratch-buffer forward
pass.

## Benchmarking

Use the checked-in benchmark:

```bash
cargo run --release --example bench
```

Report the machine, the build profile, and the observed range, not just the best run. The
benchmark is memory-bound on purpose; see [docs/BENCHMARKS.md](docs/BENCHMARKS.md) for the
details.

## Commit messages

Short and specific is enough. For example:

```text
perf: reuse GQA score buffer across heads
test: cover matmul shapes that are not multiples of 16
docs: explain why the benchmark is memory-bound
```

If a commit changes performance, include the before/after numbers in the body.
