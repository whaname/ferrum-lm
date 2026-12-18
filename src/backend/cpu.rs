//! Reference CPU backend using the SIMD-accelerated decode loop.

use super::{BackendError, BackendInfo, InferenceBackend, validate_config, validate_step};
use crate::engine::{KVCache, Scratch, forward_token_with_scratch};
use crate::model::{Config, Weights};

/// CPU implementation of [`InferenceBackend`].
///
/// It borrows the model configuration and weights and owns the KV cache and scratch
/// buffers used by [`forward_token_with_scratch`]. For the original stateless API,
/// keep calling those functions directly.
pub struct CpuBackend<'a> {
    cfg: &'a Config,
    weights: &'a Weights,
    cache: KVCache,
    scratch: Scratch,
    info: BackendInfo,
}

impl<'a> CpuBackend<'a> {
    /// Creates a CPU backend, validating the configuration first.
    pub fn new(cfg: &'a Config, weights: &'a Weights) -> Result<Self, BackendError> {
        validate_config(cfg)?;
        let info = BackendInfo {
            backend: "cpu".to_string(),
            api: cpu_api().to_string(),
            device: "host CPU".to_string(),
            driver: None,
            is_software: true,
        };
        Ok(Self {
            cfg,
            weights,
            cache: KVCache::new(cfg),
            scratch: Scratch::new(cfg),
            info,
        })
    }
}

impl InferenceBackend for CpuBackend<'_> {
    fn info(&self) -> &BackendInfo {
        &self.info
    }

    fn reset(&mut self) {
        self.cache = KVCache::new(self.cfg);
    }

    fn forward_token(&mut self, token: usize, pos: usize) -> Result<usize, BackendError> {
        validate_step(self.cfg, token, pos)?;
        Ok(forward_token_with_scratch(
            token,
            pos,
            self.cfg,
            self.weights,
            &mut self.cache,
            &mut self.scratch,
        ))
    }
}

fn cpu_api() -> &'static str {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            "x86_64 AVX2+FMA"
        } else {
            "x86_64 scalar"
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        "portable scalar (auto-vectorised)"
    }
}
