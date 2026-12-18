//! Backend abstraction for the ferrum-lm inference engine.
//!
//! The original crate is a portable, dependency-free CPU implementation. This module
//! adds a small runtime abstraction so the same decode loop can run on the CPU or on a
//! GPU through the optional `gpu` feature:
//!
//! * [`CpuBackend`] wraps the existing SIMD/scalar forward pass and owns its KV cache
//!   and scratch buffers.
//! * [`GpuBackend`] (behind the `gpu` feature) keeps all weights, activations and the
//!   KV cache in GPU memory and runs WGSL compute shaders through [`wgpu`], which
//!   targets Vulkan, Metal, DirectX 12 and OpenGL/GLES from one code base.
//!
//! Both implement [`InferenceBackend`], so callers can pick a device at runtime with
//! [`open`] or construct a backend directly when they need backend-specific options
//! such as autotuning.

use crate::model::{Config, Weights};
use std::fmt;

pub mod cpu;

#[cfg(feature = "gpu")]
pub mod gpu;

pub use cpu::CpuBackend;

#[cfg(feature = "gpu")]
pub use gpu::{
    AdapterSummary, AutotuneMode, GpuBackend, GpuOptions, GraphicsApi, TuneEntry, TuneReport,
    list_adapters,
};

/// Static description of a backend and the device it is running on.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BackendInfo {
    /// Backend family: `"cpu"` or `"gpu"`.
    pub backend: String,
    /// Graphics/compute API in use, for example `"x86_64 AVX2+FMA"` or `"wgpu/Vulkan"`.
    pub api: String,
    /// Human-readable device name.
    pub device: String,
    /// Driver name and version, when the backend exposes one.
    pub driver: Option<String>,
    /// Whether this is a software implementation (the CPU backend, or a GPU software
    /// rasteriser such as llvmpipe/lavapipe).
    pub is_software: bool,
}

impl fmt::Display for BackendInfo {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} [{}] on {}", self.backend, self.api, self.device)?;
        if let Some(driver) = &self.driver
            && !driver.is_empty()
        {
            write!(f, " ({driver})")?;
        }
        if self.is_software {
            write!(f, " [software]")?;
        }
        Ok(())
    }
}

/// Errors returned by backend construction or a decode step.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BackendError {
    /// No GPU adapter matched the requested API/filter.
    NoAdapter(String),
    /// Backend or pipeline initialisation failed.
    Init(String),
    /// The configuration is internally inconsistent.
    InvalidConfig(String),
    /// A token ID is outside the vocabulary.
    InvalidToken { token: usize, vocab_size: usize },
    /// The position is outside the KV cache capacity.
    PositionOutOfRange { pos: usize, max_seq_len: usize },
    /// A GPU operation failed at runtime.
    Gpu(String),
    /// The requested feature is unavailable in this build or on this device.
    Unsupported(String),
}

impl fmt::Display for BackendError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoAdapter(msg) => write!(f, "no suitable GPU adapter: {msg}"),
            Self::Init(msg) => write!(f, "backend initialisation failed: {msg}"),
            Self::InvalidConfig(msg) => write!(f, "invalid model configuration: {msg}"),
            Self::InvalidToken { token, vocab_size } => {
                write!(
                    f,
                    "token {token} is outside the vocabulary (size {vocab_size})"
                )
            }
            Self::PositionOutOfRange { pos, max_seq_len } => {
                write!(f, "position {pos} exceeds max_seq_len {max_seq_len}")
            }
            Self::Gpu(msg) => write!(f, "GPU operation failed: {msg}"),
            Self::Unsupported(msg) => write!(f, "unsupported: {msg}"),
        }
    }
}

impl std::error::Error for BackendError {}

/// A stateful single-token decoder backend.
///
/// A backend owns its KV cache (and, for the GPU backend, its weights and scratch
/// buffers). Call [`forward_token`](InferenceBackend::forward_token) once per position
/// and [`reset`](InferenceBackend::reset) to start a new sequence.
pub trait InferenceBackend {
    /// Returns the selected backend and device description.
    fn info(&self) -> &BackendInfo;

    /// Drops all cached keys/values so the next call starts at position 0.
    fn reset(&mut self);

    /// Runs one decode step for `token` at sequence position `pos` and returns the
    /// greedy next token ID.
    fn forward_token(&mut self, token: usize, pos: usize) -> Result<usize, BackendError>;

    /// A human-readable autotuning report, if this backend tunes its kernels.
    fn tune_report(&self) -> Option<String> {
        None
    }
}

/// Device preference used by [`open`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceChoice {
    /// Use a hardware GPU when the `gpu` feature is enabled and one is available,
    /// otherwise fall back to the CPU backend.
    Auto,
    /// Always use the dependency-free CPU backend.
    Cpu,
    /// Use the GPU backend with the requested graphics API.
    #[cfg(feature = "gpu")]
    Gpu(GraphicsApi),
}

/// Validates a model configuration and returns an error suitable for [`BackendError`].
pub(crate) fn validate_config(cfg: &Config) -> Result<(), BackendError> {
    cfg.validate().map_err(BackendError::InvalidConfig)?;
    if !cfg.head_dim.is_multiple_of(2) {
        return Err(BackendError::InvalidConfig(
            "head_dim must be even for split-half RoPE".to_string(),
        ));
    }
    Ok(())
}

/// Validates a decode step before it reaches a backend.
pub(crate) fn validate_step(cfg: &Config, token: usize, pos: usize) -> Result<(), BackendError> {
    if token >= cfg.vocab_size {
        return Err(BackendError::InvalidToken {
            token,
            vocab_size: cfg.vocab_size,
        });
    }
    if pos >= cfg.max_seq_len {
        return Err(BackendError::PositionOutOfRange {
            pos,
            max_seq_len: cfg.max_seq_len,
        });
    }
    Ok(())
}

/// Opens a backend for the given device choice using default backend options.
///
/// With [`DeviceChoice::Auto`] this tries the GPU backend first when the `gpu` feature
/// is enabled and a hardware adapter is present, then falls back to [`CpuBackend`].
/// Use [`GpuBackend::new`] directly if you need autotune or adapter options.
pub fn open<'a>(
    choice: DeviceChoice,
    cfg: &'a Config,
    weights: &'a Weights,
) -> Result<Box<dyn InferenceBackend + 'a>, BackendError> {
    match choice {
        DeviceChoice::Cpu => Ok(Box::new(CpuBackend::new(cfg, weights)?)),
        #[cfg(feature = "gpu")]
        DeviceChoice::Gpu(api) => {
            let options = GpuOptions {
                api,
                ..GpuOptions::default()
            };
            Ok(Box::new(GpuBackend::new(cfg, weights, &options)?))
        }
        DeviceChoice::Auto => {
            #[cfg(feature = "gpu")]
            {
                // Auto mode only selects hardware adapters; a software rasteriser
                // such as llvmpipe is slower than the CPU backend, so it is reserved
                // for explicit GPU requests. Any GPU failure other than "no hardware
                // adapter" is reported rather than silently hidden.
                let options = GpuOptions {
                    allow_software: false,
                    ..GpuOptions::default()
                };
                match GpuBackend::new(cfg, weights, &options) {
                    Ok(gpu) => return Ok(Box::new(gpu)),
                    Err(BackendError::NoAdapter(_)) => {}
                    Err(err) => return Err(err),
                }
            }
            Ok(Box::new(CpuBackend::new(cfg, weights)?))
        }
    }
}
