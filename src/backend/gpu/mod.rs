//! Portable GPU backend built on [`wgpu`] compute shaders.
//!
//! The backend keeps the packed weights, activations, attention scores, and KV cache in
//! GPU memory and runs one WGSL kernel per transformer operation. `wgpu` translates the
//! same shaders to Vulkan, Metal, DirectX 12, OpenGL/GLES, and (in browser builds)
//! WebGPU, so a single implementation reaches NVIDIA, AMD, Intel, Apple, Qualcomm, and
//! software adapters.
//!
//! The matrix-vector kernel has scalar and `vec4` load variants, each compiled for
//! workgroup sizes 64, 128, and 256. [`AutotuneMode`] controls whether the backend
//! benchmarks those variants per matrix shape and caches the winner.
//!
//! ## Synchronous decode
//!
//! A decode step submits one command buffer and copies the logits to a mappable staging
//! buffer. Reading the argmax back on the host uses a blocking [`wgpu::Device::poll`],
//! which all native wgpu backends support. Browser WebGPU exposes mapping callbacks
//! through the event loop instead, so this synchronous API currently requires a native
//! wgpu backend and will return an error if blocking waits are unavailable.

mod autotune;

pub use autotune::{AutotuneMode, TuneEntry, TuneReport};

use super::{BackendError, BackendInfo, InferenceBackend, validate_config, validate_step};
use crate::model::{Config, Weights};
use autotune::{
    KernelChoice, KernelKind, adapter_cache_key, candidates, default_choice, load_cache, save_cache,
};
use std::collections::BTreeMap;
use std::fmt;
use std::num::NonZeroU64;
use std::path::PathBuf;
use std::str::FromStr;
use std::sync::mpsc;
use std::time::Instant;

const OPS_WGSL: &str = include_str!("shaders/ops.wgsl");
const MATVEC_SCALAR_WGSL: &str = include_str!("shaders/matvec_scalar.wgsl");
const MATVEC_VEC4_WGSL: &str = include_str!("shaders/matvec_vec4.wgsl");

/// Graphics API used by the GPU backend.
///
/// [`GraphicsApi::Auto`] enumerates every supported backend and prefers hardware
/// adapters (discrete before integrated) across Vulkan, Metal, DirectX 12, and
/// OpenGL/GLES. The explicit variants restrict adapter discovery to one API.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GraphicsApi {
    /// Discover adapters on every available backend.
    Auto,
    /// Vulkan (Windows, Linux, Android; macOS/iOS via MoltenVK).
    Vulkan,
    /// Metal (macOS and iOS).
    Metal,
    /// Direct3D 12 (Windows).
    Dx12,
    /// OpenGL / OpenGL ES / WebGL2.
    Gl,
    /// Browser WebGPU (`wgpu`'s WebGPU backend; synchronous readback is native-only).
    BrowserWebGpu,
}

impl GraphicsApi {
    /// Short lower-case name used by the CLI.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Vulkan => "vulkan",
            Self::Metal => "metal",
            Self::Dx12 => "dx12",
            Self::Gl => "gl",
            Self::BrowserWebGpu => "webgpu",
        }
    }

    /// The `wgpu` backend bitflags corresponding to this choice.
    pub fn backends(self) -> wgpu::Backends {
        match self {
            Self::Auto => wgpu::Backends::PRIMARY | wgpu::Backends::SECONDARY,
            Self::Vulkan => wgpu::Backends::VULKAN,
            Self::Metal => wgpu::Backends::METAL,
            Self::Dx12 => wgpu::Backends::DX12,
            Self::Gl => wgpu::Backends::GL,
            Self::BrowserWebGpu => wgpu::Backends::BROWSER_WEBGPU,
        }
    }
}

impl fmt::Display for GraphicsApi {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for GraphicsApi {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_ascii_lowercase().as_str() {
            "auto" | "gpu" => Ok(Self::Auto),
            "vulkan" | "vk" => Ok(Self::Vulkan),
            "metal" => Ok(Self::Metal),
            "dx12" | "directx12" | "d3d12" => Ok(Self::Dx12),
            "gl" | "opengl" | "gles" | "webgl" => Ok(Self::Gl),
            "webgpu" | "browser-webgpu" => Ok(Self::BrowserWebGpu),
            other => Err(format!(
                "unknown graphics API `{other}` (expected auto, vulkan, metal, dx12, gl, or webgpu)"
            )),
        }
    }
}

/// Options for constructing a [`GpuBackend`].
#[derive(Debug, Clone)]
pub struct GpuOptions {
    /// Graphics API to use. Defaults to [`GraphicsApi::Auto`].
    pub api: GraphicsApi,
    /// Optional case-insensitive substring of the adapter name (for example
    /// `"llvmpipe"` to test the software Vulkan adapter).
    pub adapter_name: Option<String>,
    /// Whether CPU/software adapters (llvmpipe, lavapipe, SwiftShader, WARP) are allowed.
    /// Hardware adapters are still preferred when both are present.
    pub allow_software: bool,
    /// Kernel selection strategy. Defaults to [`AutotuneMode::Cached`].
    pub autotune: AutotuneMode,
    /// Where to read/write cached kernel choices. `None` disables disk I/O; the default
    /// is `.ferrum-tune` in the current working directory.
    pub cache_path: Option<PathBuf>,
    /// Number of timed trials per candidate kernel during benchmarking (minimum 1).
    pub tune_trials: usize,
    /// Dispatches per timed trial. `0` selects an automatic count based on shape size.
    pub tune_iterations: usize,
    /// Force the scalar-load kernel even when the model dimensions allow `vec4` loads.
    /// Mainly useful for parity testing and debugging.
    pub force_scalar: bool,
}

impl Default for GpuOptions {
    fn default() -> Self {
        Self {
            api: GraphicsApi::Auto,
            adapter_name: None,
            allow_software: true,
            autotune: AutotuneMode::Cached,
            cache_path: Some(PathBuf::from(".ferrum-tune")),
            tune_trials: 3,
            tune_iterations: 0,
            force_scalar: false,
        }
    }
}

/// Summary of an adapter reported by [`list_adapters`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AdapterSummary {
    /// Adapter name reported by the driver.
    pub name: String,
    /// Graphics API name (`"Vulkan"`, `"Metal"`, `"DX12"`, `"GL/GLES"`, ...).
    pub api: String,
    /// Driver-specific vendor ID.
    pub vendor: u32,
    /// Driver-specific device ID.
    pub device: u32,
    /// True for CPU/software rasterisers such as llvmpipe or SwiftShader.
    pub is_software: bool,
}

impl fmt::Display for AdapterSummary {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} [{}]{}",
            self.name,
            self.api,
            if self.is_software { " (software)" } else { "" }
        )
    }
}

/// Lists every graphics adapter visible to `wgpu` across the supported backends.
///
/// This is a diagnostic helper for choosing [`GpuOptions::api`] /
/// [`GpuOptions::adapter_name`]; it does not create a device.
pub fn list_adapters() -> Vec<AdapterSummary> {
    let instance = create_instance(GraphicsApi::Auto.backends());
    let adapters = pollster::block_on(instance.enumerate_adapters(GraphicsApi::Auto.backends()));
    let mut ranked: Vec<(u8, u8, AdapterSummary)> = adapters
        .into_iter()
        .map(|adapter| {
            let info = adapter.get_info();
            let software = is_software_adapter(&info);
            let device = device_rank(&info);
            let api = api_rank(info.backend);
            let summary = AdapterSummary {
                name: info.name,
                api: backend_name(info.backend).to_string(),
                vendor: info.vendor,
                device: info.device,
                is_software: software,
            };
            (device, api, summary)
        })
        .collect();
    ranked.sort_by_key(|(device, api, _)| (*device, *api));
    ranked.into_iter().map(|(_, _, summary)| summary).collect()
}

fn create_instance(backends: wgpu::Backends) -> wgpu::Instance {
    let desc = wgpu::InstanceDescriptor {
        backends,
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    };
    wgpu::Instance::new(desc)
}

fn backend_name(backend: wgpu::Backend) -> &'static str {
    match backend {
        wgpu::Backend::Noop => "noop",
        wgpu::Backend::Vulkan => "Vulkan",
        wgpu::Backend::Metal => "Metal",
        wgpu::Backend::Dx12 => "DX12",
        wgpu::Backend::Gl => "GL/GLES",
        wgpu::Backend::BrowserWebGpu => "WebGPU",
    }
}

fn api_rank(backend: wgpu::Backend) -> u8 {
    match backend {
        wgpu::Backend::Vulkan => 0,
        wgpu::Backend::Metal => 1,
        wgpu::Backend::Dx12 => 2,
        wgpu::Backend::Gl => 3,
        wgpu::Backend::BrowserWebGpu => 4,
        wgpu::Backend::Noop => 5,
    }
}

fn is_software_adapter(info: &wgpu::AdapterInfo) -> bool {
    if matches!(info.device_type, wgpu::DeviceType::Cpu) {
        return true;
    }
    let name = info.name.to_ascii_lowercase();
    [
        "llvmpipe",
        "lavapipe",
        "swiftshader",
        "softpipe",
        "software",
        "warp",
        "basic render driver",
    ]
    .iter()
    .any(|needle| name.contains(needle))
}

fn device_rank(info: &wgpu::AdapterInfo) -> u8 {
    if is_software_adapter(info) {
        return 4;
    }
    match info.device_type {
        wgpu::DeviceType::DiscreteGpu => 0,
        wgpu::DeviceType::IntegratedGpu => 1,
        wgpu::DeviceType::VirtualGpu => 2,
        wgpu::DeviceType::Other => 3,
        wgpu::DeviceType::Cpu => 4,
    }
}

struct SelectedAdapter {
    adapter: wgpu::Adapter,
    info: wgpu::AdapterInfo,
    is_software: bool,
}

fn select_adapter(
    instance: &wgpu::Instance,
    options: &GpuOptions,
) -> Result<SelectedAdapter, BackendError> {
    let backends = options.api.backends();
    let adapters = pollster::block_on(instance.enumerate_adapters(backends));
    if adapters.is_empty() {
        return Err(BackendError::NoAdapter(format!(
            "no graphics adapters found for API `{}` (check that GPU drivers are installed and the crate was built with `--features gpu`)",
            options.api
        )));
    }

    let filter = options
        .adapter_name
        .as_deref()
        .map(|name| name.to_ascii_lowercase());
    let mut available = Vec::new();
    let mut ranked = Vec::new();
    for adapter in adapters {
        let info = adapter.get_info();
        let software = is_software_adapter(&info);
        available.push(format!(
            "{} [{}{}]",
            info.name,
            backend_name(info.backend),
            if software { ", software" } else { "" }
        ));
        if software && !options.allow_software {
            continue;
        }
        if let Some(filter) = &filter
            && !info.name.to_ascii_lowercase().contains(filter)
        {
            continue;
        }
        ranked.push((
            device_rank(&info),
            api_rank(info.backend),
            adapter,
            info,
            software,
        ));
    }

    if ranked.is_empty() {
        let reason = if let Some(filter) = &options.adapter_name {
            format!("no adapter matching `{filter}` is available")
        } else if !options.allow_software {
            "only software adapters were found and allow_software is false".to_string()
        } else {
            "no usable adapter was found".to_string()
        };
        return Err(BackendError::NoAdapter(format!(
            "{reason}; available adapters: {}",
            available.join(", ")
        )));
    }

    ranked.sort_by_key(|(device, api, _, _, _)| (*device, *api));
    let (_, _, adapter, info, is_software) = ranked.remove(0);
    Ok(SelectedAdapter {
        adapter,
        info,
        is_software,
    })
}

/// Uniform block shared by every WGSL kernel. The four `s*` floats and `pad*` words
/// round the struct up to 64 bytes and leave room for future scalar parameters.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    a: u32,
    b: u32,
    c: u32,
    d: u32,
    e: u32,
    f: u32,
    g: u32,
    h: u32,
    s0: f32,
    s1: f32,
    s2: f32,
    s3: f32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
    pad3: u32,
}

impl Params {
    const fn new(a: u32, b: u32, c: u32, d: u32, e: u32, f: u32) -> Self {
        Self {
            a,
            b,
            c,
            d,
            e,
            f,
            g: 0,
            h: 0,
            s0: 0.0,
            s1: 0.0,
            s2: 0.0,
            s3: 0.0,
            pad0: 0,
            pad1: 0,
            pad2: 0,
            pad3: 0,
        }
    }
}

struct WeightOffsets {
    token_emb: usize,
    w_q: usize,
    w_k: usize,
    w_v: usize,
    w_o: usize,
    w_up: usize,
    w_down: usize,
    lm_head: usize,
}

fn pack_weights(
    cfg: &Config,
    weights: &Weights,
) -> Result<(Vec<f32>, WeightOffsets), BackendError> {
    let dim = cfg.dim;
    let hidden_dim = cfg.hidden_dim;
    let kv_dim = cfg.n_kv_heads * cfg.head_dim;
    let layers = cfg.n_layers;
    let vocab = cfg.vocab_size;

    let expected = [
        ("token_emb", weights.token_emb.len(), vocab * dim),
        ("w_q", weights.w_q.len(), layers * dim * dim),
        ("w_k", weights.w_k.len(), layers * kv_dim * dim),
        ("w_v", weights.w_v.len(), layers * kv_dim * dim),
        ("w_o", weights.w_o.len(), layers * dim * dim),
        ("w_up", weights.w_up.len(), layers * hidden_dim * dim),
        ("w_down", weights.w_down.len(), layers * dim * hidden_dim),
        ("lm_head", weights.lm_head.len(), vocab * dim),
    ];
    for (name, got, want) in expected {
        if got < want {
            return Err(BackendError::InvalidConfig(format!(
                "weight tensor `{name}` has {got} values, expected at least {want}"
            )));
        }
    }

    let total = expected.iter().map(|(_, _, count)| *count).sum::<usize>();
    if total > u32::MAX as usize {
        return Err(BackendError::Unsupported(format!(
            "model has {total} weight elements, which exceeds the 32-bit offsets used by the WGSL kernels"
        )));
    }

    let mut packed = Vec::with_capacity(total);
    let mut push = |slice: &[f32]| -> usize {
        let offset = packed.len();
        packed.extend_from_slice(slice);
        offset
    };
    let offsets = WeightOffsets {
        token_emb: push(&weights.token_emb[..vocab * dim]),
        w_q: push(&weights.w_q[..layers * dim * dim]),
        w_k: push(&weights.w_k[..layers * kv_dim * dim]),
        w_v: push(&weights.w_v[..layers * kv_dim * dim]),
        w_o: push(&weights.w_o[..layers * dim * dim]),
        w_up: push(&weights.w_up[..layers * hidden_dim * dim]),
        w_down: push(&weights.w_down[..layers * dim * hidden_dim]),
        lm_head: push(&weights.lm_head[..vocab * dim]),
    };
    Ok((packed, offsets))
}

fn unique_shapes(cfg: &Config) -> Vec<(usize, usize)> {
    let kv_dim = cfg.n_kv_heads * cfg.head_dim;
    let all = [
        (cfg.dim, cfg.dim),
        (kv_dim, cfg.dim),
        (cfg.hidden_dim, cfg.dim),
        (cfg.dim, cfg.hidden_dim),
        (cfg.vocab_size, cfg.dim),
    ];
    let mut unique = Vec::with_capacity(all.len());
    for shape in all {
        if !unique.contains(&shape) {
            unique.push(shape);
        }
    }
    unique
}

struct OpsPipelines {
    embed: wgpu::ComputePipeline,
    rms_norm: wgpu::ComputePipeline,
    add_residual: wgpu::ComputePipeline,
    relu2: wgpu::ComputePipeline,
    softcap: wgpu::ComputePipeline,
    rope: wgpu::ComputePipeline,
    qk_norm: wgpu::ComputePipeline,
    attn_scores: wgpu::ComputePipeline,
    attn_softmax: wgpu::ComputePipeline,
    attn_pv: wgpu::ComputePipeline,
}

struct Pipelines {
    scalar: BTreeMap<u32, wgpu::ComputePipeline>,
    vec4: Option<BTreeMap<u32, wgpu::ComputePipeline>>,
    ops: OpsPipelines,
}

struct BindGroups {
    embed: wgpu::BindGroup,
    copy_xb_to_x: wgpu::BindGroup,
    norm_x: wgpu::BindGroup,
    q: wgpu::BindGroup,
    kv: wgpu::BindGroup,
    o: wgpu::BindGroup,
    up: wgpu::BindGroup,
    down: wgpu::BindGroup,
    logits: wgpu::BindGroup,
    add_x: wgpu::BindGroup,
    rope_q: wgpu::BindGroup,
    rope_kv: wgpu::BindGroup,
    attn_scores: wgpu::BindGroup,
    scores_inplace: wgpu::BindGroup,
    attn_pv: wgpu::BindGroup,
    relu2: wgpu::BindGroup,
    softcap: wgpu::BindGroup,
}

/// Handles kept alongside the bind groups. The bind groups already retain what they
/// reference; keeping the handles here makes ownership explicit and leaves the buffers
/// available for future inspection helpers.
#[allow(dead_code)]
struct Buffers {
    weights: wgpu::Buffer,
    x: wgpu::Buffer,
    xb: wgpu::Buffer,
    q: wgpu::Buffer,
    att: wgpu::Buffer,
    hidden: wgpu::Buffer,
    logits: wgpu::Buffer,
    scores: wgpu::Buffer,
    kv: wgpu::Buffer,
    dummy: wgpu::Buffer,
    staging: wgpu::Buffer,
    uniforms: wgpu::Buffer,
}

struct Initialized {
    pipelines: Pipelines,
    bind_groups: BindGroups,
    buffers: Buffers,
    weight_offsets: WeightOffsets,
    choices: BTreeMap<(usize, usize), KernelChoice>,
    report: TuneReport,
    pool: Vec<u8>,
    slot_size: usize,
}

fn check_shader(module: &wgpu::ShaderModule, label: &str) -> Result<(), BackendError> {
    let info = pollster::block_on(module.get_compilation_info());
    let errors: Vec<&str> = info
        .messages
        .iter()
        .filter(|message| matches!(message.message_type, wgpu::CompilationMessageType::Error))
        .map(|message| message.message.as_str())
        .collect();
    if errors.is_empty() {
        Ok(())
    } else {
        Err(BackendError::Init(format!(
            "shader `{label}` failed to compile: {}",
            errors.join("; ")
        )))
    }
}

fn create_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    module: &wgpu::ShaderModule,
    label: &str,
    entry_point: &str,
) -> wgpu::ComputePipeline {
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        module,
        entry_point: Some(entry_point),
        compilation_options: Default::default(),
        cache: None,
    })
}

fn compile_single_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    label: &str,
    source: String,
    entry_point: &str,
) -> Result<wgpu::ComputePipeline, BackendError> {
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    check_shader(&module, label)?;
    Ok(create_pipeline(device, layout, &module, label, entry_point))
}

fn template_shader(template: &str, workgroup: u32) -> String {
    template.replace("{{WG}}", &workgroup.to_string())
}

fn storage_buffer(
    device: &wgpu::Device,
    label: &str,
    elements: usize,
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    let bytes = elements.max(1) as u64 * std::mem::size_of::<f32>() as u64;
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: bytes,
        usage,
        mapped_at_creation: false,
    })
}

fn grid_1d(n: usize, workgroup: u32) -> u32 {
    let wg = workgroup as u64;
    ((n as u64).div_ceil(wg)).max(1) as u32
}

fn matvec_pipeline(
    pipelines: &Pipelines,
    choice: KernelChoice,
) -> Result<&wgpu::ComputePipeline, BackendError> {
    let found = match choice.kernel {
        KernelKind::Scalar => pipelines.scalar.get(&choice.workgroup),
        KernelKind::Vec4 => pipelines
            .vec4
            .as_ref()
            .and_then(|kernels| kernels.get(&choice.workgroup)),
    };
    found.ok_or_else(|| {
        BackendError::Unsupported(format!(
            "GPU kernel {} with workgroup {} was not compiled",
            choice.kernel.as_str(),
            choice.workgroup
        ))
    })
}

/// Small helper that appends a uniform block to the per-step pool and records a dispatch.
struct Dispatcher<'a, 'pass> {
    pass: &'a mut wgpu::ComputePass<'pass>,
    pool: &'a mut [u8],
    slot_count: &'a mut usize,
    slot_size: usize,
}

impl Dispatcher<'_, '_> {
    fn dispatch(
        &mut self,
        pipeline: &wgpu::ComputePipeline,
        bind_group: &wgpu::BindGroup,
        params: Params,
        grid: (u32, u32, u32),
    ) -> Result<(), BackendError> {
        let slot = *self.slot_count;
        let offset = slot * self.slot_size;
        if offset + std::mem::size_of::<Params>() > self.pool.len() {
            return Err(BackendError::Gpu(
                "uniform pool exhausted while encoding a decode step".to_string(),
            ));
        }
        self.pool[offset..offset + std::mem::size_of::<Params>()]
            .copy_from_slice(bytemuck::bytes_of(&params));
        *self.slot_count = slot + 1;
        self.pass.set_pipeline(pipeline);
        self.pass.set_bind_group(0, bind_group, &[offset as u32]);
        self.pass.dispatch_workgroups(grid.0, grid.1, grid.2);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn matvec(
        &mut self,
        pipelines: &Pipelines,
        choices: &BTreeMap<(usize, usize), KernelChoice>,
        bind_group: &wgpu::BindGroup,
        rows: usize,
        cols: usize,
        weight_offset: usize,
        out_offset: usize,
    ) -> Result<(), BackendError> {
        let choice = choices.get(&(rows, cols)).copied().ok_or_else(|| {
            BackendError::Gpu(format!("no tuned kernel for shape ({rows}, {cols})"))
        })?;
        let pipeline = matvec_pipeline(pipelines, choice)?;
        let (cols_param, weight_param) = match choice.kernel {
            KernelKind::Scalar => (cols as u32, weight_offset as u32),
            KernelKind::Vec4 => ((cols / 4) as u32, (weight_offset / 4) as u32),
        };
        let grid_x = (rows as u32).clamp(1, 65_535);
        let grid_y = (rows as u64).div_ceil(grid_x as u64) as u32;
        let params = Params::new(
            rows as u32,
            cols_param,
            weight_param,
            out_offset as u32,
            0,
            grid_x,
        );
        self.dispatch(pipeline, bind_group, params, (grid_x, grid_y, 1))
    }
}

#[allow(clippy::too_many_arguments)]
fn submit_repeated(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    pipeline: &wgpu::ComputePipeline,
    bind_group: &wgpu::BindGroup,
    grid_x: u32,
    grid_y: u32,
    iterations: usize,
) -> Result<(), BackendError> {
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("ferrum-lm tune encoder"),
    });
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, bind_group, &[0u32]);
        for _ in 0..iterations.max(1) {
            pass.dispatch_workgroups(grid_x, grid_y, 1);
        }
    }
    queue.submit([encoder.finish()]);
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .map_err(|err| BackendError::Gpu(format!("GPU wait failed while autotuning: {err}")))?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn benchmark_shape(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    uniforms: &wgpu::Buffer,
    tune_bind_group: &wgpu::BindGroup,
    pipelines: &Pipelines,
    rows: usize,
    cols: usize,
    vec4_allowed: bool,
    tune_trials: usize,
    tune_iterations: usize,
) -> Result<KernelChoice, BackendError> {
    let mut best: Option<(f64, KernelChoice)> = None;
    let iterations = if tune_iterations > 0 {
        tune_iterations
    } else {
        (2_000_000usize / rows.saturating_mul(cols).max(1)).clamp(4, 24)
    };
    let trials = tune_trials.max(1);

    for choice in candidates(vec4_allowed) {
        let pipeline = matvec_pipeline(pipelines, choice)?;
        let (cols_param, weight_param) = match choice.kernel {
            KernelKind::Scalar => (cols as u32, 0u32),
            KernelKind::Vec4 => ((cols / 4) as u32, 0u32),
        };
        let grid_x = (rows as u32).clamp(1, 65_535);
        let grid_y = (rows as u64).div_ceil(grid_x as u64) as u32;
        let params = Params::new(rows as u32, cols_param, weight_param, 0, 0, grid_x);
        queue.write_buffer(uniforms, 0, bytemuck::bytes_of(&params));

        // Warm up shader caches and clocks before timing.
        submit_repeated(device, queue, pipeline, tune_bind_group, grid_x, grid_y, 2)?;

        let mut best_trial = f64::MAX;
        for _ in 0..trials {
            let start = Instant::now();
            submit_repeated(
                device,
                queue,
                pipeline,
                tune_bind_group,
                grid_x,
                grid_y,
                iterations,
            )?;
            let per_dispatch = start.elapsed().as_secs_f64() / iterations as f64;
            if per_dispatch < best_trial {
                best_trial = per_dispatch;
            }
        }
        if best.is_none_or(|(time, _)| best_trial < time) {
            best = Some((best_trial, choice));
        }
    }

    best.map(|(_, choice)| choice).ok_or_else(|| {
        BackendError::Init(format!("no candidate kernel for shape ({rows}, {cols})"))
    })
}

#[allow(clippy::too_many_arguments)]
fn init_resources(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    cfg: &Config,
    weights: &Weights,
    options: &GpuOptions,
    adapter_info: &wgpu::AdapterInfo,
    info: &BackendInfo,
    is_software: bool,
    limits: &wgpu::Limits,
) -> Result<Initialized, BackendError> {
    let dim = cfg.dim;
    let hidden_dim = cfg.hidden_dim;
    let kv_dim = cfg.n_kv_heads * cfg.head_dim;
    let max_seq_len = cfg.max_seq_len;
    let layers = cfg.n_layers;
    let n_heads = cfg.n_heads;
    let vocab = cfg.vocab_size;
    let layer_cache = max_seq_len * kv_dim;
    let keys_total = layers * layer_cache;

    let (packed, weight_offsets) = pack_weights(cfg, weights)?;
    let vec4_allowed = !options.force_scalar
        && dim.is_multiple_of(4)
        && hidden_dim.is_multiple_of(4)
        && cfg.head_dim.is_multiple_of(4);

    // Validate storage sizes against adapter limits before creating buffers so the
    // failure mode is a readable error rather than a validation panic.
    let check_storage = |name: &str, elements: usize| -> Result<u64, BackendError> {
        let bytes = elements as u64 * std::mem::size_of::<f32>() as u64;
        if bytes > limits.max_storage_buffer_binding_size {
            return Err(BackendError::Init(format!(
                "{name} needs {bytes} bytes but adapter `{}` supports at most {} bytes per storage binding",
                adapter_info.name, limits.max_storage_buffer_binding_size
            )));
        }
        if bytes > limits.max_buffer_size {
            return Err(BackendError::Init(format!(
                "{name} needs {bytes} bytes but adapter `{}` supports at most {} bytes per buffer",
                adapter_info.name, limits.max_buffer_size
            )));
        }
        Ok(bytes)
    };
    check_storage("packed weights", packed.len())?;
    check_storage("activations", dim)?;
    check_storage("hidden activations", hidden_dim)?;
    check_storage("logits", vocab)?;
    check_storage("attention scores", n_heads * max_seq_len)?;
    let kv_elements = keys_total
        .checked_mul(2)
        .ok_or_else(|| BackendError::Init("KV cache size overflow".to_string()))?;
    check_storage("KV cache", kv_elements)?;
    if kv_elements > u32::MAX as usize {
        return Err(BackendError::Init(format!(
            "KV cache needs {kv_elements} elements, which exceeds the 32-bit offsets used by the WGSL kernels"
        )));
    }
    if n_heads * max_seq_len > u32::MAX as usize {
        return Err(BackendError::Init(
            "attention score buffer exceeds 32-bit WGSL offsets".to_string(),
        ));
    }

    let storage_usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
    let weights_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("ferrum-lm weights"),
        size: (packed.len() * std::mem::size_of::<f32>()) as u64,
        usage: storage_usage,
        mapped_at_creation: false,
    });
    queue.write_buffer(&weights_buf, 0, bytemuck::cast_slice(&packed));

    let x_buf = storage_buffer(device, "ferrum-lm x", dim, storage_usage);
    let xb_buf = storage_buffer(device, "ferrum-lm xb", dim, storage_usage);
    let q_buf = storage_buffer(device, "ferrum-lm q", dim, storage_usage);
    let att_buf = storage_buffer(device, "ferrum-lm attention output", dim, storage_usage);
    let hidden_buf = storage_buffer(device, "ferrum-lm mlp hidden", hidden_dim, storage_usage);
    let logits_buf = storage_buffer(
        device,
        "ferrum-lm logits",
        vocab,
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
    );
    let scores_buf = storage_buffer(
        device,
        "ferrum-lm scores",
        n_heads * max_seq_len,
        storage_usage,
    );
    let kv_buf = storage_buffer(device, "ferrum-lm kv cache", keys_total * 2, storage_usage);
    let dummy_buf = storage_buffer(device, "ferrum-lm dummy", 1, wgpu::BufferUsages::STORAGE);
    let staging_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("ferrum-lm logits staging"),
        size: (vocab * std::mem::size_of::<f32>()) as u64,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let align = (limits.min_uniform_buffer_offset_alignment as usize).max(1);
    let slot_size = 64usize.div_ceil(align) * align;
    let max_ops = 18usize
        .checked_mul(layers)
        .and_then(|n| n.checked_add(16))
        .ok_or_else(|| BackendError::Init("layer count overflows the uniform pool".to_string()))?;
    let uniform_bytes = max_ops
        .checked_mul(slot_size)
        .ok_or_else(|| BackendError::Init("uniform pool size overflow".to_string()))?;
    if uniform_bytes > limits.max_buffer_size as usize {
        return Err(BackendError::Init(format!(
            "uniform pool needs {uniform_bytes} bytes, above the adapter buffer limit"
        )));
    }
    let uniforms_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("ferrum-lm uniforms"),
        size: uniform_bytes as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let pool = vec![0u8; uniform_bytes];

    let uniform_size = NonZeroU64::new(std::mem::size_of::<Params>() as u64);
    let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("ferrum-lm bind group layout"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: uniform_size,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("ferrum-lm pipeline layout"),
        bind_group_layouts: &[Some(&bind_group_layout)],
        immediate_size: 0,
    });

    let make_bind_group = |label: &str,
                           in0: &wgpu::Buffer,
                           in1: &wgpu::Buffer,
                           out: &wgpu::Buffer|
     -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout: &bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &uniforms_buf,
                        offset: 0,
                        size: uniform_size,
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: in0,
                        offset: 0,
                        size: None,
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: in1,
                        offset: 0,
                        size: None,
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: out,
                        offset: 0,
                        size: None,
                    }),
                },
            ],
        })
    };

    let bind_groups = BindGroups {
        embed: make_bind_group("ferrum-lm embed", &weights_buf, &dummy_buf, &x_buf),
        copy_xb_to_x: make_bind_group("ferrum-lm copy xb->x", &xb_buf, &dummy_buf, &x_buf),
        norm_x: make_bind_group("ferrum-lm norm x->xb", &x_buf, &dummy_buf, &xb_buf),
        q: make_bind_group("ferrum-lm q", &xb_buf, &weights_buf, &q_buf),
        kv: make_bind_group("ferrum-lm kv", &xb_buf, &weights_buf, &kv_buf),
        o: make_bind_group("ferrum-lm o", &att_buf, &weights_buf, &xb_buf),
        up: make_bind_group("ferrum-lm up", &xb_buf, &weights_buf, &hidden_buf),
        down: make_bind_group("ferrum-lm down", &hidden_buf, &weights_buf, &xb_buf),
        logits: make_bind_group("ferrum-lm logits", &xb_buf, &weights_buf, &logits_buf),
        add_x: make_bind_group("ferrum-lm residual", &xb_buf, &dummy_buf, &x_buf),
        rope_q: make_bind_group("ferrum-lm rope q", &dummy_buf, &dummy_buf, &q_buf),
        rope_kv: make_bind_group("ferrum-lm rope kv", &dummy_buf, &dummy_buf, &kv_buf),
        attn_scores: make_bind_group("ferrum-lm attention scores", &q_buf, &kv_buf, &scores_buf),
        scores_inplace: make_bind_group(
            "ferrum-lm attention softmax",
            &dummy_buf,
            &dummy_buf,
            &scores_buf,
        ),
        attn_pv: make_bind_group("ferrum-lm attention values", &scores_buf, &kv_buf, &att_buf),
        relu2: make_bind_group("ferrum-lm relu2", &dummy_buf, &dummy_buf, &hidden_buf),
        softcap: make_bind_group("ferrum-lm softcap", &dummy_buf, &dummy_buf, &logits_buf),
    };

    let mut scalar = BTreeMap::new();
    for workgroup in autotune::WORKGROUP_SIZES {
        let label = format!("ferrum-lm matvec scalar wg{workgroup}");
        let source = template_shader(MATVEC_SCALAR_WGSL, workgroup);
        let pipeline = compile_single_pipeline(device, &pipeline_layout, &label, source, "main")?;
        scalar.insert(workgroup, pipeline);
    }

    let mut vec4_map = BTreeMap::new();
    if vec4_allowed {
        for workgroup in autotune::WORKGROUP_SIZES {
            let label = format!("ferrum-lm matvec vec4 wg{workgroup}");
            let source = template_shader(MATVEC_VEC4_WGSL, workgroup);
            let pipeline =
                compile_single_pipeline(device, &pipeline_layout, &label, source, "main")?;
            vec4_map.insert(workgroup, pipeline);
        }
    }
    let vec4 = if vec4_map.is_empty() {
        None
    } else {
        Some(vec4_map)
    };

    let ops_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("ferrum-lm ops"),
        source: wgpu::ShaderSource::Wgsl(OPS_WGSL.into()),
    });
    check_shader(&ops_module, "ferrum-lm ops")?;
    let ops = OpsPipelines {
        embed: create_pipeline(
            device,
            &pipeline_layout,
            &ops_module,
            "ferrum-lm embed",
            "embed",
        ),
        rms_norm: create_pipeline(
            device,
            &pipeline_layout,
            &ops_module,
            "ferrum-lm rms_norm",
            "rms_norm",
        ),
        add_residual: create_pipeline(
            device,
            &pipeline_layout,
            &ops_module,
            "ferrum-lm add_residual",
            "add_residual",
        ),
        relu2: create_pipeline(
            device,
            &pipeline_layout,
            &ops_module,
            "ferrum-lm relu2",
            "relu2",
        ),
        softcap: create_pipeline(
            device,
            &pipeline_layout,
            &ops_module,
            "ferrum-lm softcap",
            "softcap",
        ),
        rope: create_pipeline(
            device,
            &pipeline_layout,
            &ops_module,
            "ferrum-lm rope",
            "rope",
        ),
        qk_norm: create_pipeline(
            device,
            &pipeline_layout,
            &ops_module,
            "ferrum-lm qk_norm",
            "qk_norm",
        ),
        attn_scores: create_pipeline(
            device,
            &pipeline_layout,
            &ops_module,
            "ferrum-lm attn_scores",
            "attn_scores",
        ),
        attn_softmax: create_pipeline(
            device,
            &pipeline_layout,
            &ops_module,
            "ferrum-lm attn_softmax",
            "attn_softmax",
        ),
        attn_pv: create_pipeline(
            device,
            &pipeline_layout,
            &ops_module,
            "ferrum-lm attn_pv",
            "attn_pv",
        ),
    };
    let pipelines = Pipelines { scalar, vec4, ops };

    // Autotuning scratch buffers and bind group.
    let tune_in_len = dim.max(hidden_dim);
    let tune_out_len = dim.max(hidden_dim).max(kv_dim).max(vocab);
    let tune_in_buf = storage_buffer(device, "ferrum-lm tune input", tune_in_len, storage_usage);
    let tune_out_buf = storage_buffer(device, "ferrum-lm tune output", tune_out_len, storage_usage);
    let tune_input: Vec<f32> = (0..tune_in_len)
        .map(|i| ((i * 37 % 101) as f32 / 101.0) - 0.5)
        .collect();
    queue.write_buffer(&tune_in_buf, 0, bytemuck::cast_slice(&tune_input));
    let tune_bind_group =
        make_bind_group("ferrum-lm tune", &tune_in_buf, &weights_buf, &tune_out_buf);

    let shapes = unique_shapes(cfg);
    let cache_key = adapter_cache_key(info, adapter_info, is_software);
    let mut choices = BTreeMap::new();
    let mut report = TuneReport::default();
    let mut newly_tuned = BTreeMap::new();

    if options.autotune == AutotuneMode::Off {
        let choice = default_choice(vec4_allowed);
        for &(rows, cols) in &shapes {
            choices.insert((rows, cols), choice);
            report.push(rows, cols, choice, "default");
        }
    } else {
        let cached = if options.autotune == AutotuneMode::Cached {
            options
                .cache_path
                .as_deref()
                .map(|path| load_cache(path, &cache_key))
                .unwrap_or_default()
        } else {
            BTreeMap::new()
        };
        let valid_candidates = candidates(vec4_allowed);
        for &(rows, cols) in &shapes {
            if let Some(&choice) = cached.get(&(rows, cols))
                && valid_candidates.contains(&choice)
            {
                choices.insert((rows, cols), choice);
                report.push(rows, cols, choice, "cached");
                continue;
            }
            let choice = benchmark_shape(
                device,
                queue,
                &uniforms_buf,
                &tune_bind_group,
                &pipelines,
                rows,
                cols,
                vec4_allowed,
                options.tune_trials,
                options.tune_iterations,
            )?;
            choices.insert((rows, cols), choice);
            newly_tuned.insert((rows, cols), choice);
            report.push(rows, cols, choice, "benchmarked");
        }
        if options.autotune == AutotuneMode::Cached
            && !newly_tuned.is_empty()
            && let Some(path) = options.cache_path.as_deref()
        {
            save_cache(path, &cache_key, &newly_tuned);
        }
    }

    Ok(Initialized {
        pipelines,
        bind_groups,
        buffers: Buffers {
            weights: weights_buf,
            x: x_buf,
            xb: xb_buf,
            q: q_buf,
            att: att_buf,
            hidden: hidden_buf,
            logits: logits_buf,
            scores: scores_buf,
            kv: kv_buf,
            dummy: dummy_buf,
            staging: staging_buf,
            uniforms: uniforms_buf,
        },
        weight_offsets,
        choices,
        report,
        pool,
        slot_size,
    })
}

/// GPU implementation of [`InferenceBackend`] backed by `wgpu` compute shaders.
///
/// The backend copies the model weights into GPU memory once at construction, keeps a
/// KV cache and activation buffers resident, and records one command buffer per decode
/// step. See [`GpuOptions`] for adapter selection and autotuning controls.
pub struct GpuBackend {
    info: BackendInfo,
    cfg: Config,
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipelines: Pipelines,
    bind_groups: BindGroups,
    buffers: Buffers,
    weight_offsets: WeightOffsets,
    choices: BTreeMap<(usize, usize), KernelChoice>,
    report: TuneReport,
    pool: Vec<u8>,
    slot_size: usize,
    slot_count: usize,
    keys_total: usize,
    layer_cache: usize,
    kv_dim: usize,
}

impl GpuBackend {
    /// Creates a GPU backend, uploads the model weights, and runs kernel selection.
    ///
    /// Returns [`BackendError::NoAdapter`] when no adapter matches the requested API
    /// and name, and [`BackendError::Init`] if the device cannot be created or the
    /// shaders/model do not fit the adapter limits.
    pub fn new(
        cfg: &Config,
        weights: &Weights,
        options: &GpuOptions,
    ) -> Result<Self, BackendError> {
        validate_config(cfg)?;

        let instance = create_instance(options.api.backends());
        let selected = select_adapter(&instance, options)?;
        let adapter_info = selected.info.clone();
        let limits = selected.adapter.limits();
        let (device, queue) =
            pollster::block_on(selected.adapter.request_device(&wgpu::DeviceDescriptor {
                label: Some("ferrum-lm"),
                required_features: wgpu::Features::empty(),
                required_limits: limits.clone(),
                ..Default::default()
            }))
            .map_err(|err| {
                BackendError::Init(format!(
                    "failed to create GPU device on `{}`: {err}",
                    adapter_info.name
                ))
            })?;

        let driver = if adapter_info.driver_info.trim().is_empty() {
            if adapter_info.driver.trim().is_empty() {
                None
            } else {
                Some(adapter_info.driver.clone())
            }
        } else if adapter_info.driver.trim().is_empty() {
            Some(adapter_info.driver_info.clone())
        } else {
            Some(format!(
                "{} {}",
                adapter_info.driver, adapter_info.driver_info
            ))
        };
        let info = BackendInfo {
            backend: "gpu".to_string(),
            api: format!("wgpu/{}", backend_name(adapter_info.backend)),
            device: adapter_info.name.clone(),
            driver,
            is_software: selected.is_software,
        };

        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let resources = init_resources(
            &device,
            &queue,
            cfg,
            weights,
            options,
            &adapter_info,
            &info,
            selected.is_software,
            &limits,
        );
        let scope_error = pollster::block_on(scope.pop());
        let resources = match (resources, scope_error) {
            (Ok(resources), None) => resources,
            (Ok(_), Some(err)) => {
                return Err(BackendError::Init(format!(
                    "GPU validation error while initialising `{}`: {err}",
                    adapter_info.name
                )));
            }
            (Err(err), _) => return Err(err),
        };

        let cfg_copy = Config {
            vocab_size: cfg.vocab_size,
            dim: cfg.dim,
            hidden_dim: cfg.hidden_dim,
            n_layers: cfg.n_layers,
            n_heads: cfg.n_heads,
            n_kv_heads: cfg.n_kv_heads,
            head_dim: cfg.head_dim,
            max_seq_len: cfg.max_seq_len,
        };
        let kv_dim = cfg_copy.n_kv_heads * cfg_copy.head_dim;
        let layer_cache = cfg_copy.max_seq_len * kv_dim;
        let keys_total = cfg_copy.n_layers * layer_cache;

        Ok(Self {
            info,
            cfg: cfg_copy,
            device,
            queue,
            pipelines: resources.pipelines,
            bind_groups: resources.bind_groups,
            buffers: resources.buffers,
            weight_offsets: resources.weight_offsets,
            choices: resources.choices,
            report: resources.report,
            pool: resources.pool,
            slot_size: resources.slot_size,
            slot_count: 0,
            keys_total,
            layer_cache,
            kv_dim,
        })
    }

    /// Geometry and weight offsets for one decode step, recorded into `pass`.
    fn encode_step(
        &mut self,
        pass: &mut wgpu::ComputePass<'_>,
        token: usize,
        pos: usize,
    ) -> Result<(), BackendError> {
        let dim = self.cfg.dim;
        let hidden_dim = self.cfg.hidden_dim;
        let layers = self.cfg.n_layers;
        let n_heads = self.cfg.n_heads;
        let n_kv_heads = self.cfg.n_kv_heads;
        let head_dim = self.cfg.head_dim;
        let max_seq_len = self.cfg.max_seq_len;
        let vocab = self.cfg.vocab_size;
        let kv_dim = self.kv_dim;
        let layer_cache = self.layer_cache;
        let keys_total = self.keys_total;
        let count = pos + 1;
        let half_dim = head_dim / 2;

        let w_emb = self.weight_offsets.token_emb;
        let wq = self.weight_offsets.w_q;
        let wk = self.weight_offsets.w_k;
        let wv = self.weight_offsets.w_v;
        let wo = self.weight_offsets.w_o;
        let wup = self.weight_offsets.w_up;
        let wdown = self.weight_offsets.w_down;
        let wlm = self.weight_offsets.lm_head;

        let mut d = Dispatcher {
            pass,
            pool: &mut self.pool,
            slot_count: &mut self.slot_count,
            slot_size: self.slot_size,
        };
        let pipelines = &self.pipelines;
        let bgs = &self.bind_groups;
        let choices = &self.choices;
        let ops = &pipelines.ops;

        // 1. Embedding lookup, post-embedding RMSNorm, and write back to x.
        d.dispatch(
            &ops.embed,
            &bgs.embed,
            Params::new(dim as u32, (w_emb + token * dim) as u32, 0, 0, 0, 0),
            (grid_1d(dim, 128), 1, 1),
        )?;
        let norm_x = Params::new(dim as u32, 0, 0, 0, 0, 0);
        d.dispatch(&ops.rms_norm, &bgs.norm_x, norm_x, (1, 1, 1))?;
        d.dispatch(
            &ops.embed,
            &bgs.copy_xb_to_x,
            Params::new(dim as u32, 0, 0, 0, 0, 0),
            (grid_1d(dim, 128), 1, 1),
        )?;

        // 2. Transformer layers.
        for layer in 0..layers {
            // Attention reads the layer from position zero; writes and in-place
            // transforms target the slot for the current position.
            let key_layer_offset = layer * layer_cache;
            let val_layer_offset = keys_total + layer * layer_cache;
            let key_offset = key_layer_offset + pos * kv_dim;
            let val_offset = val_layer_offset + pos * kv_dim;

            // Pre-attention RMSNorm into xb.
            d.dispatch(&ops.rms_norm, &bgs.norm_x, norm_x, (1, 1, 1))?;

            d.matvec(
                pipelines,
                choices,
                &bgs.q,
                dim,
                dim,
                wq + layer * dim * dim,
                0,
            )?;
            d.matvec(
                pipelines,
                choices,
                &bgs.kv,
                kv_dim,
                dim,
                wk + layer * kv_dim * dim,
                key_offset,
            )?;
            d.matvec(
                pipelines,
                choices,
                &bgs.kv,
                kv_dim,
                dim,
                wv + layer * kv_dim * dim,
                val_offset,
            )?;

            // RoPE and QK-norm on Q and on the new K cache slot.
            let rope_grid = (grid_1d(n_heads * half_dim, 128), 1, 1);
            d.dispatch(
                &ops.rope,
                &bgs.rope_q,
                Params::new(0, pos as u32, n_heads as u32, head_dim as u32, 0, 0),
                rope_grid,
            )?;
            let kv_rope_grid = (grid_1d(n_kv_heads * half_dim, 128), 1, 1);
            d.dispatch(
                &ops.rope,
                &bgs.rope_kv,
                Params::new(
                    key_offset as u32,
                    pos as u32,
                    n_kv_heads as u32,
                    head_dim as u32,
                    0,
                    0,
                ),
                kv_rope_grid,
            )?;
            d.dispatch(
                &ops.qk_norm,
                &bgs.rope_q,
                Params::new(0, n_heads as u32, head_dim as u32, 0, 0, 0),
                (n_heads as u32, 1, 1),
            )?;
            d.dispatch(
                &ops.qk_norm,
                &bgs.rope_kv,
                Params::new(
                    key_offset as u32,
                    n_kv_heads as u32,
                    head_dim as u32,
                    0,
                    0,
                    0,
                ),
                (n_kv_heads as u32, 1, 1),
            )?;

            // GQA attention over positions 0..=pos.
            d.dispatch(
                &ops.attn_scores,
                &bgs.attn_scores,
                Params::new(
                    n_heads as u32,
                    n_kv_heads as u32,
                    head_dim as u32,
                    max_seq_len as u32,
                    key_layer_offset as u32,
                    count as u32,
                ),
                (count as u32, n_heads as u32, 1),
            )?;
            d.dispatch(
                &ops.attn_softmax,
                &bgs.scores_inplace,
                Params::new(count as u32, max_seq_len as u32, 0, 0, 0, 0),
                (n_heads as u32, 1, 1),
            )?;
            d.dispatch(
                &ops.attn_pv,
                &bgs.attn_pv,
                Params::new(
                    n_heads as u32,
                    n_kv_heads as u32,
                    head_dim as u32,
                    max_seq_len as u32,
                    val_layer_offset as u32,
                    count as u32,
                ),
                (n_heads as u32, 1, 1),
            )?;

            // Output projection and residual.
            d.matvec(
                pipelines,
                choices,
                &bgs.o,
                dim,
                dim,
                wo + layer * dim * dim,
                0,
            )?;
            d.dispatch(
                &ops.add_residual,
                &bgs.add_x,
                Params::new(dim as u32, 0, 0, 0, 0, 0),
                (grid_1d(dim, 128), 1, 1),
            )?;

            // MLP: RMSNorm -> up -> ReLU^2 -> down -> residual.
            d.dispatch(&ops.rms_norm, &bgs.norm_x, norm_x, (1, 1, 1))?;
            d.matvec(
                pipelines,
                choices,
                &bgs.up,
                hidden_dim,
                dim,
                wup + layer * hidden_dim * dim,
                0,
            )?;
            d.dispatch(
                &ops.relu2,
                &bgs.relu2,
                Params::new(hidden_dim as u32, 0, 0, 0, 0, 0),
                (grid_1d(hidden_dim, 128), 1, 1),
            )?;
            d.matvec(
                pipelines,
                choices,
                &bgs.down,
                dim,
                hidden_dim,
                wdown + layer * dim * hidden_dim,
                0,
            )?;
            d.dispatch(
                &ops.add_residual,
                &bgs.add_x,
                Params::new(dim as u32, 0, 0, 0, 0, 0),
                (grid_1d(dim, 128), 1, 1),
            )?;
        }

        // 3. Final norm, LM head, and logit softcap.
        d.dispatch(&ops.rms_norm, &bgs.norm_x, norm_x, (1, 1, 1))?;
        d.matvec(pipelines, choices, &bgs.logits, vocab, dim, wlm, 0)?;
        d.dispatch(
            &ops.softcap,
            &bgs.softcap,
            Params::new(vocab as u32, 0, 0, 0, 0, 0),
            (grid_1d(vocab, 128), 1, 1),
        )?;

        Ok(())
    }

    fn read_argmax(&self) -> Result<usize, BackendError> {
        let bytes = self.cfg.vocab_size * std::mem::size_of::<f32>();
        let slice = self.buffers.staging.slice(0..bytes as u64);
        let (tx, rx) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = tx.send(result);
        });
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|err| BackendError::Gpu(format!("failed waiting for GPU logits: {err}")))?;
        match rx.recv() {
            Ok(Ok(())) => {}
            Ok(Err(err)) => {
                return Err(BackendError::Gpu(format!(
                    "failed to map logits staging buffer: {err:?}"
                )));
            }
            Err(err) => {
                return Err(BackendError::Gpu(format!(
                    "logits mapping callback was dropped: {err}"
                )));
            }
        }
        let view = slice
            .get_mapped_range()
            .map_err(|err| BackendError::Gpu(format!("failed to read mapped logits: {err:?}")))?;
        let mut best_token = 0usize;
        let mut best_score = 0.0f32;
        for (i, chunk) in view.as_chunks::<4>().0.iter().enumerate() {
            let score = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            if i == 0 {
                best_score = score;
            } else if score > best_score {
                best_score = score;
                best_token = i;
            }
        }
        drop(view);
        self.buffers.staging.unmap();
        Ok(best_token)
    }

    /// Returns the unique matrix shapes the backend tuned for this model.
    pub fn shapes(&self) -> Vec<(usize, usize)> {
        self.choices.keys().copied().collect()
    }

    /// Returns the selected kernel choice for one matrix shape.
    pub fn kernel_for(&self, rows: usize, cols: usize) -> Option<(&'static str, u32)> {
        self.choices
            .get(&(rows, cols))
            .map(|choice| (choice.kernel.as_str(), choice.workgroup))
    }
}

impl InferenceBackend for GpuBackend {
    fn info(&self) -> &BackendInfo {
        &self.info
    }

    fn reset(&mut self) {
        // Every position is written before attention reads it, so no stale value can
        // be observed after a reset. Clearing the GPU buffer is unnecessary.
    }

    fn forward_token(&mut self, token: usize, pos: usize) -> Result<usize, BackendError> {
        validate_step(&self.cfg, token, pos)?;
        self.slot_count = 0;
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("ferrum-lm decode step"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("ferrum-lm decode ops"),
                ..Default::default()
            });
            self.encode_step(&mut pass, token, pos)?;
        }
        let logits_bytes = (self.cfg.vocab_size * std::mem::size_of::<f32>()) as u64;
        encoder.copy_buffer_to_buffer(
            &self.buffers.logits,
            0,
            &self.buffers.staging,
            0,
            logits_bytes,
        );
        let used = self.slot_count * self.slot_size;
        self.queue
            .write_buffer(&self.buffers.uniforms, 0, &self.pool[..used]);
        self.queue.submit([encoder.finish()]);
        self.read_argmax()
    }

    fn tune_report(&self) -> Option<String> {
        Some(self.report.to_string())
    }
}
