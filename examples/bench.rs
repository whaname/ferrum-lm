use nanochat_rs::engine::{KVCache, Scratch, forward_token, forward_token_with_scratch};
use nanochat_rs::model::{Config, Weights};
use std::time::Instant;

fn pseudo_random_weights(n: usize, seed: u64) -> Vec<f32> {
    let mut state = seed;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let v = ((state >> 33) as u32) as f32 / (u32::MAX as f32 / 2.0);
        out.push(v - 0.5);
    }
    out
}

fn make_weights(cfg: &Config) -> Weights {
    let kv_dim = cfg.n_kv_heads * cfg.head_dim;
    let mut seed = 0x1234_5678_9abc_def0u64;
    let mut next = |n: usize| {
        seed = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        pseudo_random_weights(n, seed)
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

fn bench_wrapper(
    cfg: &Config,
    weights: &Weights,
    steps: usize,
    rounds: usize,
) -> (f64, Vec<usize>) {
    let mut total = std::time::Duration::ZERO;
    let mut last_tokens = Vec::new();
    for _ in 0..rounds {
        let mut cache = KVCache::new(cfg);
        let mut token = 13 % cfg.vocab_size;
        let start = Instant::now();
        let mut tokens = Vec::with_capacity(steps);
        for pos in 0..steps {
            token = forward_token(token, pos, cfg, weights, &mut cache);
            tokens.push(token);
        }
        total += start.elapsed();
        last_tokens = tokens;
    }
    let ms_per_token = total.as_secs_f64() * 1000.0 / (rounds * steps) as f64;
    (ms_per_token, last_tokens)
}

fn bench_scratch(
    cfg: &Config,
    weights: &Weights,
    steps: usize,
    rounds: usize,
) -> (f64, Vec<usize>) {
    let mut total = std::time::Duration::ZERO;
    let mut last_tokens = Vec::new();
    for _ in 0..rounds {
        let mut cache = KVCache::new(cfg);
        let mut scratch = Scratch::new(cfg);
        let mut token = 13 % cfg.vocab_size;
        let start = Instant::now();
        let mut tokens = Vec::with_capacity(steps);
        for pos in 0..steps {
            token = forward_token_with_scratch(token, pos, cfg, weights, &mut cache, &mut scratch);
            tokens.push(token);
        }
        total += start.elapsed();
        last_tokens = tokens;
    }
    let ms_per_token = total.as_secs_f64() * 1000.0 / (rounds * steps) as f64;
    (ms_per_token, last_tokens)
}

struct BenchArgs {
    gpu: bool,
    device: Option<String>,
    adapter: Option<String>,
    tune: Option<String>,
    cache_path: Option<String>,
    steps: usize,
    rounds: usize,
}

impl Default for BenchArgs {
    fn default() -> Self {
        Self {
            gpu: false,
            device: None,
            adapter: None,
            tune: None,
            cache_path: None,
            steps: 32,
            rounds: 2,
        }
    }
}

fn parse_args() -> Result<BenchArgs, String> {
    let mut args = BenchArgs::default();
    let mut iter = std::env::args().skip(1);
    while let Some(arg) = iter.next() {
        let (flag, inline) = match arg.split_once('=') {
            Some((flag, value)) => (flag.to_string(), Some(value.to_string())),
            None => (arg, None),
        };
        let mut value = |name: &str| -> Result<String, String> {
            inline
                .clone()
                .or_else(|| iter.next())
                .ok_or_else(|| format!("missing value for {name}"))
        };
        match flag.as_str() {
            "--gpu" => args.gpu = true,
            "--device" => {
                let device = value("--device")?.to_ascii_lowercase();
                if device == "gpu" || device == "auto" {
                    args.gpu = true;
                } else if device == "cpu" {
                    args.gpu = false;
                } else {
                    args.gpu = true;
                    args.device = Some(device);
                }
            }
            "--adapter" => args.adapter = Some(value("--adapter")?),
            "--tune" => args.tune = Some(value("--tune")?),
            "--tune-cache" => args.cache_path = Some(value("--tune-cache")?),
            "--steps" => {
                args.steps = value("--steps")?
                    .parse()
                    .map_err(|_| "--steps must be a positive integer".to_string())?;
                if args.steps == 0 {
                    return Err("--steps must be at least 1".to_string());
                }
            }
            "--rounds" => {
                args.rounds = value("--rounds")?
                    .parse()
                    .map_err(|_| "--rounds must be a positive integer".to_string())?;
                if args.rounds == 0 {
                    return Err("--rounds must be at least 1".to_string());
                }
            }
            "-h" | "--help" => {
                println!(
                    "Usage: bench [--gpu | --device gpu|<api>] [--adapter <name>] \
                     [--tune off|auto|cached] [--tune-cache <path|none>] \
                     [--steps N] [--rounds N]\n\n\
                     Without --gpu this runs the original CPU benchmark. With --gpu \
                     (requires `cargo run --release --features gpu --example bench -- --gpu`) \
                     it also runs the GPU backend, prints backend/tuning details, and checks \
                     that the generated tokens match the CPU result."
                );
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument `{other}` (try --help)")),
        }
    }
    Ok(args)
}

#[cfg(feature = "gpu")]
fn run_gpu_bench(
    cfg: &Config,
    weights: &Weights,
    args: &BenchArgs,
    expected_tokens: &[usize],
) -> Result<(), String> {
    use nanochat_rs::backend::{
        AutotuneMode, GpuBackend, GpuOptions, GraphicsApi, InferenceBackend,
    };
    use std::path::PathBuf;

    let options = GpuOptions {
        api: args
            .device
            .as_deref()
            .map(|device| {
                device
                    .parse::<GraphicsApi>()
                    .map_err(|err| format!("invalid --device value: {err}"))
            })
            .transpose()?
            .unwrap_or(GraphicsApi::Auto),
        adapter_name: args.adapter.clone(),
        autotune: args
            .tune
            .as_deref()
            .map(str::parse::<AutotuneMode>)
            .transpose()
            .map_err(|err| format!("invalid --tune value: {err}"))?
            .unwrap_or(AutotuneMode::Auto),
        cache_path: match args.cache_path.as_deref() {
            Some(value) if value.eq_ignore_ascii_case("none") => None,
            Some(value) => Some(PathBuf::from(value)),
            None => Some(PathBuf::from(".nanochat-tune")),
        },
        ..GpuOptions::default()
    };

    let start = Instant::now();
    let mut backend = GpuBackend::new(cfg, weights, &options).map_err(|err| err.to_string())?;
    let init = start.elapsed();
    println!("GPU backend: {}", backend.info());
    println!(
        "GPU init + weight upload + autotune: {:.3} ms",
        init.as_secs_f64() * 1000.0
    );
    if let Some(report) = backend.tune_report() {
        println!("GPU autotune report:\n{report}");
    }

    let mut last_tokens = Vec::new();
    let mut total = std::time::Duration::ZERO;
    for _ in 0..args.rounds {
        backend.reset();
        let mut token = 13 % cfg.vocab_size;
        last_tokens.clear();
        let start = Instant::now();
        for pos in 0..args.steps {
            token = backend
                .forward_token(token, pos)
                .map_err(|err| format!("GPU decode step {pos} failed: {err}"))?;
            last_tokens.push(token);
        }
        total += start.elapsed();
    }
    let ms_per_token = total.as_secs_f64() * 1000.0 / (args.rounds * args.steps) as f64;
    println!("forward_token (GPU, includes logits readback): {ms_per_token:.3} ms/token");
    println!("GPU last tokens: {last_tokens:?}");
    assert_eq!(
        last_tokens, expected_tokens,
        "GPU output tokens must match the CPU reference"
    );
    println!("GPU tokens match CPU reference: yes");
    Ok(())
}

fn main() {
    let args = match parse_args() {
        Ok(args) => args,
        Err(err) => {
            eprintln!("error: {err}");
            std::process::exit(2);
        }
    };

    let cfg = Config {
        vocab_size: 1024,
        dim: 512,
        hidden_dim: 2048,
        n_layers: 6,
        n_heads: 8,
        n_kv_heads: 4,
        head_dim: 64,
        max_seq_len: 128,
    };
    let weights = make_weights(&cfg);

    let (ms_wrapper, tokens_wrapper) = bench_wrapper(&cfg, &weights, args.steps, args.rounds);
    let (ms_scratch, tokens_scratch) = bench_scratch(&cfg, &weights, args.steps, args.rounds);

    println!(
        "config: dim={} hidden={} layers={} heads={} kv_heads={} vocab={}",
        cfg.dim, cfg.hidden_dim, cfg.n_layers, cfg.n_heads, cfg.n_kv_heads, cfg.vocab_size
    );
    println!(
        "forward_token (fresh scratch per call): {:.3} ms/token",
        ms_wrapper
    );
    println!(
        "forward_token_with_scratch (reused):    {:.3} ms/token",
        ms_scratch
    );
    assert_eq!(tokens_wrapper, tokens_scratch);
    println!("last tokens: {:?}", tokens_scratch);
    std::hint::black_box(&tokens_scratch);

    if args.gpu {
        #[cfg(feature = "gpu")]
        if let Err(err) = run_gpu_bench(&cfg, &weights, &args, &tokens_scratch) {
            eprintln!("error: {err}");
            std::process::exit(2);
        }
        #[cfg(not(feature = "gpu"))]
        {
            eprintln!(
                "error: GPU benchmarking requires the optional `gpu` backend; run with \
                 `cargo run --release --features gpu --example bench -- --gpu`"
            );
            std::process::exit(2);
        }
    }
}
