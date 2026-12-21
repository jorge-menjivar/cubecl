use super::debug_info::resolve_debug_info;
use super::{LogLevel, LoggerConfig};
use cubecl_ir::settings::DebugInfo;

/// The debug data the cargo profile asks for: [`LineTables`](DebugInfo::LineTables) when the
/// profile sets `debug`, as `dev` does by default, else [`None`](DebugInfo::None).
pub const PROFILE_DEBUG_INFO: DebugInfo = if cfg!(cubecl_debug_info) {
    DebugInfo::LineTables
} else {
    DebugInfo::None
};

/// How kernels compile: their bounds checks, debug data and dumps, and the threads they compile on.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct CompilationConfig {
    /// Where the compilation log goes, and how much it says.
    #[serde(default)]
    pub logger: LoggerConfig<CompilationLogLevel>,
    /// Whether compiled kernels are cached in the active environment.
    ///
    /// Enabled by default: compiling the kernels of a program takes seconds to tens of seconds
    /// every time a process starts, and a cached artifact is only reused by the very build that
    /// produced it, for the very device it was compiled for. Disable it to compile everything
    /// again on every run, for instance when working on a compiler.
    #[serde(default = "default_cache")]
    #[cfg(persistence)]
    pub cache: bool,
    /// Controls whether kernel launches enforce bounds checks.
    #[serde(default)]
    pub check_mode: BoundsCheckMode,
    /// How far the CPU runtime carries an f16 intermediate in f32 before rounding it. `None`
    /// chooses by whether the host computes in f16 directly. Other runtimes ignore it.
    #[serde(default)]
    pub f16_evaluation: Option<F16Evaluation>,
    /// Directory for compiler dumps. Each kernel writes its IR after every compiler pass, and
    /// its final source, to a subdirectory named after the kernel. Set by `CUBECL_DEBUG_PLIRON`.
    #[serde(default)]
    #[cfg(feature = "std")]
    pub dump_dir: Option<std::path::PathBuf>,
    /// Log how long each compiler pass takes, at the `info` level. Set by `CUBECL_TIME_PASSES`.
    #[serde(default)]
    pub time_passes: bool,
    /// The most debug data a kernel may carry. `None` keeps what the cargo profile and the kernel
    /// ask for. It can only lower that level. Set by `CUBECL_DEBUG_INFO`.
    #[serde(default)]
    pub debug_info: Option<DebugInfo>,
    /// The format of the debug data in SPIR-V kernels. Set by `CUBECL_SPIRV_DEBUG_FORMAT`.
    #[serde(default)]
    pub spirv_debug_format: SpirvDebugFormat,
    /// A directory for the source text of kernels with full debug data. When no directory on this
    /// computer has the source files of a kernel, cubecl writes the texts into this directory, and
    /// the debug data points to them. `None` writes no files. Set by `CUBECL_SOURCE_CACHE`.
    #[serde(default)]
    #[cfg(feature = "std")]
    pub source_cache: Option<std::path::PathBuf>,
    /// How many threads a server compiles a queue of kernels on — see
    /// [`LaunchMode::Queue`](crate::execution::LaunchMode::Queue). The
    /// queue itself is as long as what was queued; each thread takes the next
    /// kernel as it finishes one. `None` uses every core the process may run
    /// on; a smaller number leaves cores to other work. It does not bound
    /// memory: a batch holds every queued kernel's artifacts until it ends.
    #[serde(default)]
    pub parallelism: Option<usize>,
    /// How many worker processes compile kernels, for a runtime whose compiler compiles one
    /// kernel at a time per process: CUDA's NVRTC holds a process-wide lock for most of each
    /// compile, so the [`parallelism`](Self::parallelism) threads would mostly wait on each
    /// other. Each worker is this executable started again, so it is used only where the
    /// executable calls `cubecl::init_compiler_workers()` first thing in `main`; elsewhere, and
    /// when a worker cannot be started, kernels compile in this process. `Some(0)` always compiles
    /// in this process. `None` uses the parallelism, up to [`DEFAULT_COMPILER_PROCESSES`]. Set by
    /// `CUBECL_COMPILER_PROCESSES`.
    #[serde(default)]
    pub compiler_processes: Option<usize>,
    /// Whether a kernel whose compiled code spills registers to scratch memory fails to compile
    /// with [`CompilationError::RegisterSpill`](crate::compiler::CompilationError::RegisterSpill)
    /// for every launch. An autotune then drops the candidate as it drops any that fails to
    /// compile, and a launch of the kernel fails. Off by default: a kernel with no candidate that
    /// fits in registers would fail where it now runs slowly, which
    /// [`refuse_register_spills_in_races`](Self::refuse_register_spills_in_races) avoids. Set by
    /// `CUBECL_REFUSE_REGISTER_SPILLS`.
    ///
    /// HIP reports spills for both of its backends, from the code object's metadata, and CUDA
    /// for both of its backends, from the assembler's log. wgpu, Metal and the CPU runtime
    /// report none, so they never refuse a kernel. A CUDA kernel whose stored machine code the
    /// driver refuses is assembled again when it loads, and judged by the stored report.
    ///
    /// Autotune tunes measured with this option on are kept apart from those measured with it
    /// off, so turning it on never serves a winner that spills.
    #[serde(default)]
    pub refuse_register_spills: bool,
    /// Whether a kernel that spills registers fails to compile, as
    /// [`refuse_register_spills`](Self::refuse_register_spills) has it fail, for an autotune
    /// race's warmup of a candidate alone: the run that loads its kernels before the race
    /// measures it. The kernel loads and is stored all the same, and every other launch of it runs
    /// it with its spills. The race places the refused candidate again behind the ones its
    /// estimate, slowed by the spill, now ranks ahead of it, then measures it without a warmup: a
    /// candidate that fits is measured first, a spilling one only where the race still reaches it,
    /// and a race whose every candidate spills measures them all. On by default. Set by
    /// `CUBECL_REFUSE_REGISTER_SPILLS_IN_RACES`.
    ///
    /// Unlike [`refuse_register_spills`](Self::refuse_register_spills), it does not keep its
    /// tunes apart: a winner that spills is measured like any other.
    #[serde(default = "refuse_register_spills_in_races_by_default")]
    pub refuse_register_spills_in_races: bool,
    /// The least stack a thread keeps when a cleanup lowers the stack limit to what the loaded
    /// kernels need, on CUDA, when set, and the limit from the first kernel's load on.
    ///
    /// The driver reserves the limit for every thread the device can hold, a kilobyte a thread
    /// by default, which is over 100 MiB on a large GPU, and raises it at the launch of a kernel
    /// that needs more. A cleanup lowers it again to what the kernels still loaded need, and never
    /// under the context's own limit unless this says so: an application on a memory budget whose
    /// kernels need no stack sets it lower, and a launch that needs more raises it again. Set by
    /// `CUBECL_MIN_STACK_BYTES`.
    #[serde(default)]
    pub min_stack_bytes: Option<u64>,
    /// The most scratch memory a thread of a race's candidate may reserve and still be measured
    /// once [`refuse_register_spills_in_races`](Self::refuse_register_spills_in_races) refused
    /// its warmup for spilling, when set: a candidate past it is out of the race, as one that
    /// fails to compile is, and runs only where every candidate fails.
    ///
    /// Measured, a spilling candidate launches its kernels, and on CUDA a launch raises the
    /// context's stack limit to what its kernel reserves, which the driver reserves for every
    /// thread the device holds, until a cleanup lowers it: 512 bytes a thread holds 62 MiB of a
    /// 3090 through the rest of the tunes. An application on a memory budget sets it to the stack
    /// its kernels keep, [`min_stack_bytes`](Self::min_stack_bytes). Set by
    /// `CUBECL_MAX_RACED_SPILL_BYTES`.
    #[serde(default)]
    pub max_raced_spill_bytes: Option<u64>,
}

/// Races refuse a spilling candidate's warmup unless told otherwise: enough to measure the
/// candidates that fit before it.
fn refuse_register_spills_in_races_by_default() -> bool {
    true
}

#[cfg(persistence)]
fn default_cache() -> bool {
    true
}

impl Default for CompilationConfig {
    fn default() -> Self {
        Self {
            logger: Default::default(),
            #[cfg(persistence)]
            cache: default_cache(),
            check_mode: Default::default(),
            f16_evaluation: Default::default(),
            #[cfg(feature = "std")]
            dump_dir: Default::default(),
            time_passes: Default::default(),
            debug_info: Default::default(),
            spirv_debug_format: Default::default(),
            #[cfg(feature = "std")]
            source_cache: Default::default(),
            parallelism: Default::default(),
            compiler_processes: Default::default(),
            refuse_register_spills: Default::default(),
            refuse_register_spills_in_races: refuse_register_spills_in_races_by_default(),
            min_stack_bytes: Default::default(),
            max_raced_spill_bytes: Default::default(),
        }
    }
}

impl CompilationConfig {
    /// The debug data of a kernel that asks for `requested`: at least [`PROFILE_DEBUG_INFO`], at
    /// most [`debug_info`](Self::debug_info).
    #[must_use]
    pub fn resolve_debug_info(&self, requested: DebugInfo) -> DebugInfo {
        resolve_debug_info(requested, self.debug_info)
    }

    /// How many threads compile at once: the configured count, or every core
    /// the process may run on. Never zero, and one without threads — on wasm
    /// too, whatever is configured, since it cannot spawn them.
    pub fn parallelism(&self) -> usize {
        #[cfg(all(feature = "std", not(target_family = "wasm")))]
        let threads = self
            .parallelism
            .unwrap_or_else(|| cubecl_common::device_handle::ProcessCpus::get().parallelism());
        #[cfg(any(not(feature = "std"), target_family = "wasm"))]
        let threads = 1;

        threads.max(1)
    }

    /// How many worker processes compile at once: the configured count, or the
    /// [`parallelism`](Self::parallelism) up to [`DEFAULT_COMPILER_PROCESSES`]. Zero compiles in
    /// this process.
    pub fn compiler_processes(&self) -> usize {
        self.compiler_processes
            .unwrap_or_else(|| self.parallelism().min(DEFAULT_COMPILER_PROCESSES))
    }
}

/// The most worker processes compile at once unless configured otherwise. Past about this many,
/// NVRTC's compiles no longer get faster on a desktop CPU, and each worker holds its own copy of
/// the compiler's memory, about 150 MiB.
pub const DEFAULT_COMPILER_PROCESSES: usize = 8;

/// How far an f32 intermediate is allowed to travel before it is rounded back to f16.
#[derive(Default, Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum F16Evaluation {
    /// Round after every operation, which is what a GPU does. Where f16 is not native it costs a
    /// convert pair per operation.
    #[serde(rename = "per-operation")]
    PerOperation,
    /// Round where a value is stored, a `let mut` included, or read by anything but arithmetic.
    /// The default where f16 is not native.
    #[default]
    #[serde(rename = "chain")]
    Chain,
    /// Also hold a private f16 variable in f32 where that removes more converts than it adds, so
    /// a running total read often enough inside its loop stays in f16. Costs vector registers, so
    /// a wide kernel may want a narrower line.
    #[serde(rename = "accumulators")]
    Accumulators,
}

impl F16Evaluation {
    /// The mode for a host that does or does not compute in f16 directly. Where it does, a chain
    /// held in f32 only adds converts.
    pub fn for_native_f16(native: bool) -> Self {
        match native {
            true => Self::PerOperation,
            false => Self::Chain,
        }
    }
}

impl core::fmt::Display for F16Evaluation {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(match self {
            Self::PerOperation => "per-operation",
            Self::Chain => "chain",
            Self::Accumulators => "accumulators",
        })
    }
}

/// The format of the debug data in SPIR-V kernels. A kernel without debug data ignores it.
#[derive(Default, Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum SpirvDebugFormat {
    /// `NonSemantic` when the device supports it, else `OpLine`.
    #[default]
    #[serde(rename = "auto")]
    Auto,
    /// Core `OpLine`: the line of the innermost `#[cube]` function only. All devices support it.
    #[serde(rename = "op-line")]
    OpLine,
    /// `NonSemantic.Shader.DebugInfo.100`: each inlined `#[cube]` function is a separate frame.
    /// A device without support gets `OpLine`.
    #[serde(rename = "non-semantic")]
    NonSemantic,
}

/// Which launches check their accesses against the bounds of what they read and write.
#[derive(Default, Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
pub enum BoundsCheckMode {
    #[serde(rename = "enforce")]
    /// Always enforce bounds checks on every kernel launch.
    Enforce,
    #[serde(rename = "validate")]
    /// Always enforce bounds checks on every kernel launch, and validate unchecked kernels for OOB.
    Validate,
    /// Enforce bounds checking on standard launches, but skip checks on
    /// explicitly unchecked launches for better performance.
    #[default]
    #[serde(rename = "auto")]
    Auto,
}

/// How much the compilation log says.
#[derive(Default, Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
pub enum CompilationLogLevel {
    /// No compilation log is written.
    #[default]
    #[serde(rename = "disabled")]
    Disabled,

    /// Basic compilation information is logged such as when kernels are compiled.
    #[serde(rename = "basic")]
    Basic,

    /// Full compilation details are logged including source code.
    #[serde(rename = "full")]
    Full,
}

impl LogLevel for CompilationLogLevel {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_configured_limit_lowers_debug_data() {
        let config = CompilationConfig {
            debug_info: Some(DebugInfo::LineTables),
            ..Default::default()
        };

        assert_eq!(
            config.resolve_debug_info(DebugInfo::Full),
            DebugInfo::LineTables
        );
    }

    #[test]
    fn at_least_one_thread_compiles() {
        let config = CompilationConfig {
            parallelism: Some(0),
            ..Default::default()
        };

        assert_eq!(config.parallelism(), 1);
    }

    #[test]
    fn compiler_processes_are_bounded_by_default() {
        let config = CompilationConfig {
            parallelism: Some(64),
            ..Default::default()
        };

        assert_eq!(config.compiler_processes(), DEFAULT_COMPILER_PROCESSES);
    }

    #[test]
    fn compiler_processes_follow_a_lower_parallelism() {
        let config = CompilationConfig {
            parallelism: Some(3),
            ..Default::default()
        };

        assert_eq!(config.compiler_processes(), 3);
    }

    #[cfg(feature = "std")]
    #[test]
    fn compiler_processes_can_be_turned_off() {
        let config: crate::config::CubeClRuntimeConfig =
            toml::from_str("[compilation]\ncompiler_processes = 0").unwrap();

        assert_eq!(config.compilation.compiler_processes(), 0);
    }

    #[test]
    fn a_host_with_native_f16_rounds_per_operation() {
        assert_eq!(
            F16Evaluation::for_native_f16(true),
            F16Evaluation::PerOperation
        );
    }

    #[test]
    fn a_host_without_native_f16_rounds_chains() {
        assert_eq!(F16Evaluation::for_native_f16(false), F16Evaluation::Chain);
    }

    #[cfg(feature = "std")]
    #[test]
    fn register_spills_are_accepted_by_default() {
        let config: crate::config::CubeClRuntimeConfig = toml::from_str("").unwrap();

        assert!(!config.compilation.refuse_register_spills);
    }

    #[cfg(feature = "std")]
    #[test]
    fn races_refuse_register_spills_by_default() {
        let config: crate::config::CubeClRuntimeConfig = toml::from_str("").unwrap();

        assert!(config.compilation.refuse_register_spills_in_races);
    }

    #[test]
    fn races_refuse_register_spills_in_a_default_config() {
        assert!(CompilationConfig::default().refuse_register_spills_in_races);
    }

    #[cfg(feature = "std")]
    #[test]
    fn a_raced_spill_is_unbounded_by_default_and_bounded_when_set() {
        let unset: crate::config::CubeClRuntimeConfig = toml::from_str("").unwrap();
        let set: crate::config::CubeClRuntimeConfig =
            toml::from_str("[compilation]\nmax_raced_spill_bytes = 32").unwrap();

        assert_eq!(unset.compilation.max_raced_spill_bytes, None);
        assert_eq!(set.compilation.max_raced_spill_bytes, Some(32));
    }

    #[cfg(feature = "std")]
    #[test]
    fn races_can_accept_register_spills() {
        let config: crate::config::CubeClRuntimeConfig =
            toml::from_str("[compilation]\nrefuse_register_spills_in_races = false").unwrap();

        assert!(!config.compilation.refuse_register_spills_in_races);
    }

    #[cfg(feature = "std")]
    #[test]
    fn register_spills_can_be_refused() {
        let config: crate::config::CubeClRuntimeConfig =
            toml::from_str("[compilation]\nrefuse_register_spills = true").unwrap();

        assert!(config.compilation.refuse_register_spills);
    }

    #[cfg(feature = "std")]
    #[test]
    fn display_writes_the_config_name() {
        for mode in [
            F16Evaluation::PerOperation,
            F16Evaluation::Chain,
            F16Evaluation::Accumulators,
        ] {
            assert_eq!(
                serde_json::to_string(&mode).unwrap(),
                alloc::format!("\"{mode}\"")
            );
        }
    }
}

#[cfg(all(test, persistence))]
mod cache_tests {
    use super::*;

    #[test]
    fn cache_is_enabled_by_default() {
        assert!(CompilationConfig::default().cache);
    }

    #[test]
    fn cache_omitted_in_toml_stays_enabled() {
        // A `[compilation]` section written for another setting must not turn the cache off.
        let config: CompilationConfig = toml::from_str("check_mode = \"validate\"").unwrap();
        assert!(config.cache);
    }

    #[test]
    fn cache_can_be_disabled_in_toml() {
        let config: CompilationConfig = toml::from_str("cache = false").unwrap();
        assert!(!config.cache);
    }
}
