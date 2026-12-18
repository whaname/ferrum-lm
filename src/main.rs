#[cfg(feature = "gpu")]
use nanochat_rs::backend::{AutotuneMode, BackendError, GpuBackend, GpuOptions, GraphicsApi};
use nanochat_rs::backend::{CpuBackend, InferenceBackend};
use nanochat_rs::model::{Config, Weights, load_vocab};
use std::env;

const HELP: &str = "\
Usage: nanochat_rs [OPTIONS]

Runs the bundled tiny check model (model.bin + vocab.txt) and prints one
greedy continuation. With the optional `gpu` feature (cargo build --features gpu)
the same decode loop can run on a GPU through wgpu.

Options:
  --device <auto|cpu|gpu|vulkan|metal|dx12|gl|webgpu>
                         Backend selection (default: auto; tries GPU, falls back to CPU)
  --adapter <name>       Case-insensitive substring of the GPU adapter name
  --tune <off|auto|cached>
                         GPU kernel autotuning mode (default: cached)
  --tune-cache <path>    Autotune cache file (default: .nanochat-tune; `none` disables)
  --no-tune-cache        Shorthand for --tune-cache none
  --no-software          Ignore software GPU adapters such as llvmpipe
  --force-scalar         Use the scalar-load GPU matvec kernel (debugging/parity)
  --steps <n>            Number of tokens to generate (default: 8)
  --list-adapters        Print GPU adapters visible to wgpu and exit
  --verbose              Print backend and autotuning details to stderr
  -h, --help             Show this help

Environment variables (overridden by flags): NANOCHAT_DEVICE, NANOCHAT_ADAPTER,
NANOCHAT_TUNE, NANOCHAT_TUNE_CACHE, NANOCHAT_NO_SOFTWARE.
";

enum DeviceKind {
    Auto,
    Cpu,
    Gpu,
}

struct Cli {
    device_kind: DeviceKind,
    api: String,
    adapter: Option<String>,
    tune: String,
    cache_path: Option<String>,
    allow_software: bool,
    force_scalar: bool,
    steps: usize,
    list_adapters: bool,
    verbose: bool,
}

impl Default for Cli {
    fn default() -> Self {
        let env_nonempty = |name: &str| env::var(name).ok().filter(|value| !value.is_empty());
        Self {
            device_kind: DeviceKind::Auto,
            api: "auto".to_string(),
            adapter: env_nonempty("NANOCHAT_ADAPTER"),
            tune: env_nonempty("NANOCHAT_TUNE").unwrap_or_else(|| "cached".to_string()),
            cache_path: match env_nonempty("NANOCHAT_TUNE_CACHE") {
                Some(value) if value.eq_ignore_ascii_case("none") => None,
                Some(value) => Some(value),
                None => Some(".nanochat-tune".to_string()),
            },
            allow_software: !env_truthy("NANOCHAT_NO_SOFTWARE"),
            force_scalar: false,
            steps: 8,
            list_adapters: false,
            verbose: false,
        }
    }
}

impl Cli {
    fn set_device(&mut self, value: &str) -> Result<(), String> {
        match value.to_ascii_lowercase().as_str() {
            "auto" => {
                self.device_kind = DeviceKind::Auto;
                self.api = "auto".to_string();
            }
            "cpu" => {
                self.device_kind = DeviceKind::Cpu;
                self.api = "auto".to_string();
            }
            "gpu" => {
                self.device_kind = DeviceKind::Gpu;
                self.api = "auto".to_string();
            }
            other => {
                // Validate the API name locally so a default (CPU-only) build can
                // still report a useful error instead of silently ignoring the flag.
                if !matches!(
                    other,
                    "vulkan"
                        | "vk"
                        | "metal"
                        | "dx12"
                        | "directx12"
                        | "d3d12"
                        | "gl"
                        | "opengl"
                        | "gles"
                        | "webgl"
                        | "webgpu"
                        | "browser-webgpu"
                ) {
                    return Err(format!(
                        "unknown device `{value}` (expected auto, cpu, gpu, vulkan, metal, dx12, gl, or webgpu)"
                    ));
                }
                self.device_kind = DeviceKind::Gpu;
                self.api = value.to_string();
            }
        }
        Ok(())
    }
}

fn env_truthy(name: &str) -> bool {
    env::var(name)
        .map(|value| {
            matches!(
                value.to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
        .unwrap_or(false)
}

fn parse_cli() -> Result<Option<Cli>, String> {
    let mut cli = Cli::default();
    if let Ok(device) = env::var("NANOCHAT_DEVICE")
        && !device.is_empty()
    {
        cli.set_device(&device)?;
    }

    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        let (flag, inline) = match arg.split_once('=') {
            Some((flag, value)) => (flag.to_string(), Some(value.to_string())),
            None => (arg, None),
        };
        let mut take = |name: &str| -> Result<String, String> {
            if let Some(value) = inline.clone() {
                Ok(value)
            } else {
                args.next()
                    .ok_or_else(|| format!("missing value for {name}"))
            }
        };
        match flag.as_str() {
            "-h" | "--help" => {
                print!("{HELP}");
                return Ok(None);
            }
            "--device" => cli.set_device(&take("--device")?)?,
            "--adapter" => cli.adapter = Some(take("--adapter")?),
            "--tune" => {
                let value = take("--tune")?;
                if !matches!(
                    value.to_ascii_lowercase().as_str(),
                    "off" | "auto" | "cached"
                ) {
                    return Err(format!(
                        "unknown autotune mode `{value}` (expected off, auto, or cached)"
                    ));
                }
                cli.tune = value;
            }
            "--tune-cache" => {
                let value = take("--tune-cache")?;
                cli.cache_path = if value.eq_ignore_ascii_case("none") {
                    None
                } else {
                    Some(value)
                };
            }
            "--no-tune-cache" => cli.cache_path = None,
            "--no-software" => cli.allow_software = false,
            "--force-scalar" => cli.force_scalar = true,
            "--steps" => {
                let value = take("--steps")?;
                cli.steps = value
                    .parse::<usize>()
                    .map_err(|_| format!("invalid step count `{value}`"))?;
                if cli.steps == 0 {
                    return Err("--steps must be at least 1".to_string());
                }
            }
            "--list-adapters" => cli.list_adapters = true,
            "--verbose" | "-v" => cli.verbose = true,
            other => return Err(format!("unrecognized option `{other}` (try --help)")),
        }
    }
    Ok(Some(cli))
}

#[cfg(feature = "gpu")]
fn make_backend<'a>(
    cli: &Cli,
    cfg: &'a Config,
    weights: &'a Weights,
) -> Result<Box<dyn InferenceBackend + 'a>, String> {
    let auto = matches!(cli.device_kind, DeviceKind::Auto);
    let options = GpuOptions {
        api: cli
            .api
            .parse::<GraphicsApi>()
            .map_err(|err| format!("invalid GPU API: {err}"))?,
        adapter_name: cli.adapter.clone(),
        // Auto (the default) should use the CPU rather than a slow software
        // rasteriser when no hardware GPU is present. Explicit GPU devices keep
        // software adapters available unless --no-software is passed.
        allow_software: cli.allow_software && (!auto || cli.adapter.is_some()),
        autotune: cli
            .tune
            .parse::<AutotuneMode>()
            .map_err(|err| format!("invalid autotune mode: {err}"))?,
        cache_path: cli.cache_path.as_ref().map(std::path::PathBuf::from),
        force_scalar: cli.force_scalar,
        ..GpuOptions::default()
    };

    match cli.device_kind {
        DeviceKind::Cpu => {
            let backend = CpuBackend::new(cfg, weights).map_err(|err| err.to_string())?;
            Ok(Box::new(backend))
        }
        DeviceKind::Gpu => {
            let backend = GpuBackend::new(cfg, weights, &options).map_err(|err| err.to_string())?;
            Ok(Box::new(backend))
        }
        DeviceKind::Auto => match GpuBackend::new(cfg, weights, &options) {
            Ok(backend) => Ok(Box::new(backend)),
            Err(BackendError::NoAdapter(message)) if cli.adapter.is_none() => {
                if cli.verbose {
                    eprintln!("GPU unavailable ({message}); falling back to CPU");
                }
                let backend = CpuBackend::new(cfg, weights).map_err(|err| err.to_string())?;
                Ok(Box::new(backend))
            }
            Err(err) => Err(err.to_string()),
        },
    }
}

#[cfg(not(feature = "gpu"))]
fn make_backend<'a>(
    cli: &Cli,
    cfg: &'a Config,
    weights: &'a Weights,
) -> Result<Box<dyn InferenceBackend + 'a>, String> {
    match cli.device_kind {
        DeviceKind::Auto | DeviceKind::Cpu => {
            let backend = CpuBackend::new(cfg, weights).map_err(|err| err.to_string())?;
            Ok(Box::new(backend))
        }
        DeviceKind::Gpu => Err(
            "this binary was built without the optional `gpu` backend; rebuild with `cargo run --features gpu -- ...`"
                .to_string(),
        ),
    }
}

fn run() -> Result<(), String> {
    let Some(cli) = parse_cli()? else {
        return Ok(());
    };

    if cli.list_adapters {
        #[cfg(feature = "gpu")]
        {
            let adapters = nanochat_rs::backend::list_adapters();
            if adapters.is_empty() {
                println!("no GPU adapters visible to wgpu");
            } else {
                for adapter in adapters {
                    println!("{adapter}");
                }
            }
            return Ok(());
        }
        #[cfg(not(feature = "gpu"))]
        {
            return Err(
                "adapter discovery requires the optional `gpu` backend; rebuild with `--features gpu`"
                    .to_string(),
            );
        }
    }

    if cli.device_kind_is_cpu() && cli.adapter.is_some() {
        return Err("--adapter only applies to GPU backends".to_string());
    }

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

    let vocab = load_vocab("vocab.txt");
    let weights = Weights::load("model.bin", &cfg);
    let mut backend = make_backend(&cli, &cfg, &weights)?;

    if cli.verbose {
        eprintln!("backend: {}", backend.info());
        if let Some(report) = backend.tune_report() {
            eprintln!("autotune:\n{report}");
        }
    }

    let mut token = 13.min(cfg.vocab_size - 1); // "the"
    print!("Generated text: {} ", vocab[token]);
    for pos in 0..cli.steps {
        let next_token = backend
            .forward_token(token, pos)
            .map_err(|err| format!("decode step {pos} failed: {err}"))?;
        print!("{} ", vocab[next_token]);
        token = next_token;
    }
    println!();
    Ok(())
}

impl Cli {
    fn device_kind_is_cpu(&self) -> bool {
        matches!(self.device_kind, DeviceKind::Cpu)
    }
}

fn main() {
    if let Err(err) = run() {
        eprintln!("error: {err}");
        std::process::exit(2);
    }
}
