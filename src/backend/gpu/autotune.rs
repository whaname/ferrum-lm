//! Runtime autotuning state, cache persistence, and reporting for the GPU backend.
//!
//! The GPU kernels are small enough that the best workgroup size and load width
//! depends on the device (integrated GPUs, discrete GPUs, and software Vulkan all
//! behave differently). Rather than hard-coding one choice, the backend benchmarks
//! the candidates once per matrix shape and remembers the winner.

use super::BackendInfo;
use std::collections::BTreeMap;
use std::fmt::{self, Write as _};
use std::fs;
use std::path::Path;
use std::str::FromStr;

/// Controls whether the GPU backend benchmarks its matrix-vector kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AutotuneMode {
    /// Use a fixed, reasonable kernel choice without benchmarking or reading a cache.
    Off,
    /// Benchmark every shape on each launch and keep the result in memory only.
    Auto,
    /// Reuse winners from the cache file, benchmark missing shapes, and persist them.
    #[default]
    Cached,
}

impl AutotuneMode {
    /// Lower-case name used by the CLI and the cache file.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Auto => "auto",
            Self::Cached => "cached",
        }
    }
}

impl fmt::Display for AutotuneMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for AutotuneMode {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_ascii_lowercase().as_str() {
            "off" | "none" | "disabled" => Ok(Self::Off),
            "auto" => Ok(Self::Auto),
            "cached" | "cache" | "on" => Ok(Self::Cached),
            other => Err(format!(
                "unknown autotune mode `{other}` (expected off, auto, or cached)"
            )),
        }
    }
}

/// One selected matrix-vector kernel for a `(rows, cols)` shape.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TuneEntry {
    /// Number of output rows of the matrix.
    pub rows: usize,
    /// Number of columns (input features) of the matrix.
    pub cols: usize,
    /// Selected kernel variant: `"scalar"` or `"vec4"`.
    pub kernel: String,
    /// Selected workgroup size (64, 128, or 256).
    pub workgroup: u32,
    /// Where the choice came from: `"default"`, `"cached"`, or `"benchmarked"`.
    pub source: String,
}

impl fmt::Display for TuneEntry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{:>6}x{:<6} {:<6} workgroup={:<3} [{}]",
            self.rows, self.cols, self.kernel, self.workgroup, self.source
        )
    }
}

/// Result of kernel selection for one backend instance.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TuneReport {
    /// One entry per unique matrix shape used by the model.
    pub entries: Vec<TuneEntry>,
}

impl TuneReport {
    /// Appends a line for one shape.
    pub(crate) fn push(&mut self, rows: usize, cols: usize, choice: KernelChoice, source: &str) {
        self.entries.push(TuneEntry {
            rows,
            cols,
            kernel: choice.kernel.as_str().to_string(),
            workgroup: choice.workgroup,
            source: source.to_string(),
        });
    }
}

impl fmt::Display for TuneReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (i, entry) in self.entries.iter().enumerate() {
            if i > 0 {
                writeln!(f)?;
            }
            write!(f, "  {entry}")?;
        }
        Ok(())
    }
}

/// Which weight/load width a matrix-vector kernel uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum KernelKind {
    Scalar,
    Vec4,
}

impl KernelKind {
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Scalar => "scalar",
            Self::Vec4 => "vec4",
        }
    }

    fn parse(s: &str) -> Option<Self> {
        match s {
            "scalar" => Some(Self::Scalar),
            "vec4" => Some(Self::Vec4),
            _ => None,
        }
    }
}

/// A concrete kernel choice: load width plus workgroup size.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct KernelChoice {
    pub(crate) kernel: KernelKind,
    pub(crate) workgroup: u32,
}

pub(crate) const WORKGROUP_SIZES: [u32; 3] = [64, 128, 256];

/// Conservative default when autotuning is disabled.
pub(crate) fn default_choice(vec4_allowed: bool) -> KernelChoice {
    KernelChoice {
        kernel: if vec4_allowed {
            KernelKind::Vec4
        } else {
            KernelKind::Scalar
        },
        workgroup: 128,
    }
}

/// All candidates valid for a model with the given vectorisation eligibility.
pub(crate) fn candidates(vec4_allowed: bool) -> Vec<KernelChoice> {
    let mut out = Vec::with_capacity(6);
    for workgroup in WORKGROUP_SIZES {
        out.push(KernelChoice {
            kernel: KernelKind::Scalar,
            workgroup,
        });
    }
    if vec4_allowed {
        for workgroup in WORKGROUP_SIZES {
            out.push(KernelChoice {
                kernel: KernelKind::Vec4,
                workgroup,
            });
        }
    }
    out
}

/// Key used to separate cache entries for different adapters/drivers.
pub(crate) fn adapter_cache_key(
    info: &BackendInfo,
    adapter: &wgpu::AdapterInfo,
    is_software: bool,
) -> String {
    let sanitize = |s: &str| {
        s.chars()
            .map(|c| {
                if c == '\t' || c == '\n' || c == '\r' {
                    ' '
                } else {
                    c
                }
            })
            .collect::<String>()
    };
    format!(
        "{}|{}|{:x}:{:x}|{}",
        info.api,
        sanitize(&adapter.name),
        adapter.vendor,
        adapter.device,
        if is_software { "software" } else { "hardware" }
    )
}

fn parse_cache_line(line: &str) -> Option<(String, usize, usize, KernelChoice)> {
    if line.starts_with('#') || line.trim().is_empty() {
        return None;
    }
    let mut fields = line.split('\t');
    let key = fields.next()?.to_string();
    let rows = fields.next()?.parse().ok()?;
    let cols = fields.next()?.parse().ok()?;
    let kernel = KernelKind::parse(fields.next()?)?;
    let workgroup = fields.next()?.parse().ok()?;
    if fields.next().is_some() || !WORKGROUP_SIZES.contains(&workgroup) {
        return None;
    }
    Some((key, rows, cols, KernelChoice { kernel, workgroup }))
}

/// Loads cached kernel choices for `key`, ignoring missing/corrupt files and lines.
pub(crate) fn load_cache(path: &Path, key: &str) -> BTreeMap<(usize, usize), KernelChoice> {
    let mut out = BTreeMap::new();
    let Ok(contents) = fs::read_to_string(path) else {
        return out;
    };
    for line in contents.lines() {
        if let Some((entry_key, rows, cols, choice)) = parse_cache_line(line)
            && entry_key == key
        {
            out.insert((rows, cols), choice);
        }
    }
    out
}

/// Merges `entries` for `key` into the cache file, preserving other adapters' data.
///
/// Cache I/O is deliberately best-effort: a read-only working directory should not
/// prevent inference from running. Failures are ignored and the choices simply are
/// not remembered for the next launch.
pub(crate) fn save_cache(path: &Path, key: &str, entries: &BTreeMap<(usize, usize), KernelChoice>) {
    if entries.is_empty() {
        return;
    }
    let mut merged: BTreeMap<(String, usize, usize), (String, u32)> = BTreeMap::new();
    if let Ok(contents) = fs::read_to_string(path) {
        for line in contents.lines() {
            if let Some((entry_key, rows, cols, choice)) = parse_cache_line(line) {
                merged.insert(
                    (entry_key, rows, cols),
                    (choice.kernel.as_str().to_string(), choice.workgroup),
                );
            }
        }
    }
    for (&(rows, cols), choice) in entries {
        merged.insert(
            (key.to_string(), rows, cols),
            (choice.kernel.as_str().to_string(), choice.workgroup),
        );
    }

    let mut out = String::from(
        "# nanochat-rs autotune cache v1 (generated; safe to delete)\n\
         # adapter\trows\tcols\tkernel\tworkgroup\n",
    );
    for ((entry_key, rows, cols), (kernel, workgroup)) in merged {
        let _ = writeln!(out, "{entry_key}\t{rows}\t{cols}\t{kernel}\t{workgroup}");
    }
    let _ = fs::write(path, out);
}
