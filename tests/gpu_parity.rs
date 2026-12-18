#![cfg(feature = "gpu")]

use nanochat_rs::backend::{
    AutotuneMode, BackendError, CpuBackend, GpuBackend, GpuOptions, InferenceBackend, list_adapters,
};
use nanochat_rs::model::{Config, Weights};
use std::sync::Mutex;

// Serialise the GPU tests: CI may only have a software adapter and parallel devices
// would both slow down and add noise to the autotuning benchmarks.
static GPU_LOCK: Mutex<()> = Mutex::new(());

fn pseudo_random(len: usize, seed: u64) -> Vec<f32> {
    let mut state = seed;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let v = ((state >> 33) as u32) as f32 / (u32::MAX as f32 / 2.0);
        out.push(v - 0.5);
    }
    out
}

fn test_weights(cfg: &Config) -> Weights {
    let kv_dim = cfg.n_kv_heads * cfg.head_dim;
    let mut seed = 700u64;
    let mut next = |len: usize| {
        seed += 1;
        pseudo_random(len, seed)
    };
    Weights {
        token_emb: next(cfg.vocab_size * cfg.dim),
        w_q: next(cfg.n_layers * cfg.dim * cfg.dim),
        w_k: next(cfg.n_layers * kv_dim * cfg.dim),
        w_v: next(cfg.n_layers * kv_dim * cfg.dim),
        w_o: next(cfg.n_layers * cfg.dim * cfg.dim),
        w_up: next(cfg.n_layers * cfg.hidden_dim * cfg.dim),
        w_down: next(cfg.n_layers * cfg.dim * cfg.hidden_dim),
        lm_head: next(cfg.vocab_size * cfg.dim),
    }
}

fn identity_weights(cfg: &Config) -> Weights {
    let mut w = test_weights(cfg);
    // Make outputs less likely to sit on an argmax tie while keeping all kernels exercised.
    for (i, value) in w.lm_head.iter_mut().enumerate() {
        *value += ((i % 7) as f32 - 3.0) * 0.001;
    }
    w
}

fn vec4_cfg() -> Config {
    Config {
        vocab_size: 32,
        dim: 16,
        hidden_dim: 40,
        n_layers: 2,
        n_heads: 2,
        n_kv_heads: 1,
        head_dim: 8,
        max_seq_len: 12,
    }
}

fn scalar_cfg() -> Config {
    Config {
        vocab_size: 20,
        dim: 6,
        hidden_dim: 10,
        n_layers: 2,
        n_heads: 3,
        n_kv_heads: 1,
        head_dim: 2,
        max_seq_len: 12,
    }
}

fn tiny_cfg() -> Config {
    Config {
        vocab_size: 16,
        dim: 8,
        hidden_dim: 12,
        n_layers: 1,
        n_heads: 2,
        n_kv_heads: 1,
        head_dim: 4,
        max_seq_len: 8,
    }
}

fn off_options() -> GpuOptions {
    GpuOptions {
        autotune: AutotuneMode::Off,
        cache_path: None,
        ..GpuOptions::default()
    }
}

fn open_gpu_or_skip(cfg: &Config, weights: &Weights, options: &GpuOptions) -> Option<GpuBackend> {
    match GpuBackend::new(cfg, weights, options) {
        Ok(backend) => Some(backend),
        Err(BackendError::NoAdapter(message)) => {
            eprintln!("skipping GPU parity test: {message}");
            None
        }
        Err(err) => panic!("GPU backend failed to initialise: {err}"),
    }
}

fn cpu_tokens(cfg: &Config, weights: &Weights, steps: usize) -> Vec<usize> {
    let mut backend = CpuBackend::new(cfg, weights).expect("CPU backend");
    run_tokens(&mut backend, 13 % cfg.vocab_size, steps, cfg.vocab_size)
}

fn gpu_tokens(cfg: &Config, weights: &Weights, options: &GpuOptions, steps: usize) -> Vec<usize> {
    let mut backend = open_gpu_or_skip(cfg, weights, options).expect("GPU backend available");
    run_tokens(&mut backend, 13 % cfg.vocab_size, steps, cfg.vocab_size)
}

fn run_tokens(
    backend: &mut dyn InferenceBackend,
    start_token: usize,
    steps: usize,
    vocab_size: usize,
) -> Vec<usize> {
    let mut token = start_token % vocab_size;
    let mut out = Vec::with_capacity(steps);
    for pos in 0..steps {
        token = backend
            .forward_token(token, pos)
            .unwrap_or_else(|err| panic!("decode step {pos} failed: {err}"));
        out.push(token);
    }
    out
}

#[test]
fn gpu_vec4_matches_cpu_and_validates_inputs() {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let cfg = vec4_cfg();
    let weights = identity_weights(&cfg);

    let mut backend = match open_gpu_or_skip(&cfg, &weights, &off_options()) {
        Some(backend) => backend,
        None => return,
    };
    assert_eq!(backend.info().backend, "gpu");
    assert!(backend.info().api.starts_with("wgpu/"));
    assert_eq!(
        backend.kernel_for(cfg.dim, cfg.dim),
        Some(("vec4", 128)),
        "multiples of four should use the vec4 kernel in fixed/default mode"
    );

    assert!(matches!(
        backend.forward_token(cfg.vocab_size, 0),
        Err(BackendError::InvalidToken { .. })
    ));
    assert!(matches!(
        backend.forward_token(0, cfg.max_seq_len),
        Err(BackendError::PositionOutOfRange { .. })
    ));
    backend.reset();

    let expected = cpu_tokens(&cfg, &weights, 8);
    let got = gpu_tokens(&cfg, &weights, &off_options(), 8);
    assert_eq!(got, expected, "GPU vec4 token sequence must match CPU");
}

#[test]
fn gpu_scalar_matches_cpu_for_non_vec4_shapes() {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let cfg = scalar_cfg();
    let weights = identity_weights(&cfg);

    let backend = match open_gpu_or_skip(&cfg, &weights, &off_options()) {
        Some(backend) => backend,
        None => return,
    };
    assert_eq!(
        backend.kernel_for(cfg.dim, cfg.dim),
        Some(("scalar", 128)),
        "shapes that are not multiples of four must fall back to scalar loads"
    );
    drop(backend);

    let expected = cpu_tokens(&cfg, &weights, 8);
    let got = gpu_tokens(&cfg, &weights, &off_options(), 8);
    assert_eq!(got, expected, "GPU scalar token sequence must match CPU");
}

#[test]
fn gpu_force_scalar_matches_vec4_shape() {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let cfg = vec4_cfg();
    let weights = identity_weights(&cfg);
    let options = GpuOptions {
        force_scalar: true,
        ..off_options()
    };

    let backend = match open_gpu_or_skip(&cfg, &weights, &options) {
        Some(backend) => backend,
        None => return,
    };
    assert_eq!(backend.kernel_for(cfg.dim, cfg.dim), Some(("scalar", 128)));
    drop(backend);

    let expected = cpu_tokens(&cfg, &weights, 8);
    let got = gpu_tokens(&cfg, &weights, &options, 8);
    assert_eq!(got, expected, "forced scalar GPU path must match CPU");
}

#[test]
fn gpu_autotune_cached_roundtrip_matches_cpu() {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let cfg = tiny_cfg();
    let weights = identity_weights(&cfg);
    let cache_path = std::env::temp_dir().join(format!(
        "nanochat-rs-tune-{}-{}.cache",
        std::process::id(),
        std::thread::current().name().unwrap_or("test")
    ));
    let _ = std::fs::remove_file(&cache_path);
    let options = GpuOptions {
        autotune: AutotuneMode::Cached,
        cache_path: Some(cache_path.clone()),
        tune_trials: 1,
        tune_iterations: 1,
        ..GpuOptions::default()
    };

    let expected = cpu_tokens(&cfg, &weights, 6);
    let mut first = match open_gpu_or_skip(&cfg, &weights, &options) {
        Some(backend) => backend,
        None => {
            let _ = std::fs::remove_file(&cache_path);
            return;
        }
    };
    let first_report = first
        .tune_report()
        .expect("GPU backend reports tuning state");
    assert!(
        first_report.contains("benchmarked"),
        "first run should benchmark shapes:\n{first_report}"
    );
    assert!(
        cache_path.exists(),
        "cached mode should write the cache file"
    );
    let first_tokens = run_tokens(&mut first, 13 % cfg.vocab_size, 6, cfg.vocab_size);
    assert_eq!(first_tokens, expected);
    drop(first);

    let mut second = GpuBackend::new(&cfg, &weights, &options).expect("second GPU backend");
    let second_report = second
        .tune_report()
        .expect("GPU backend reports tuning state");
    assert!(
        second_report.contains("cached"),
        "second run should reuse cached choices:\n{second_report}"
    );
    assert!(
        !second_report.contains("benchmarked"),
        "second run should not benchmark again:\n{second_report}"
    );
    let second_tokens = run_tokens(&mut second, 13 % cfg.vocab_size, 6, cfg.vocab_size);
    assert_eq!(second_tokens, expected);
    drop(second);

    let _ = std::fs::remove_file(&cache_path);
}

#[test]
fn gpu_autotune_auto_matches_fixed_kernels() {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let cfg = tiny_cfg();
    let weights = identity_weights(&cfg);
    let options = GpuOptions {
        autotune: AutotuneMode::Auto,
        cache_path: None,
        tune_trials: 1,
        tune_iterations: 2,
        ..GpuOptions::default()
    };

    let expected = cpu_tokens(&cfg, &weights, 6);
    let mut backend = match open_gpu_or_skip(&cfg, &weights, &options) {
        Some(backend) => backend,
        None => return,
    };
    let report = backend
        .tune_report()
        .expect("GPU backend reports tuning state");
    assert!(
        report.contains("benchmarked"),
        "auto mode benchmarks:\n{report}"
    );
    assert!(
        report.contains("workgroup="),
        "report should list selected kernels:\n{report}"
    );
    assert!(
        backend.shapes().contains(&(cfg.vocab_size, cfg.dim)),
        "LM head shape should be tuned"
    );
    let got = run_tokens(&mut backend, 13 % cfg.vocab_size, 6, cfg.vocab_size);
    assert_eq!(got, expected);
}

#[test]
fn gpu_rejects_invalid_config_before_adapter_lookup() {
    let mut cfg = vec4_cfg();
    cfg.dim = 63; // not n_heads * head_dim
    let weights = test_weights(&vec4_cfg());
    match GpuBackend::new(&cfg, &weights, &GpuOptions::default()) {
        Err(BackendError::InvalidConfig(message)) => {
            assert!(message.contains("dim"), "unexpected message: {message}");
        }
        Ok(_) => panic!("expected InvalidConfig, got a backend"),
        Err(other) => panic!("expected InvalidConfig, got {other}"),
    }
}

#[test]
fn list_adapters_reports_names_or_is_empty() {
    let adapters = list_adapters();
    for adapter in &adapters {
        assert!(!adapter.name.is_empty());
        assert!(!adapter.api.is_empty());
    }
    if adapters.is_empty() {
        eprintln!("no GPU adapters reported by wgpu on this machine");
    } else {
        eprintln!("adapters: {adapters:?}");
    }
}
