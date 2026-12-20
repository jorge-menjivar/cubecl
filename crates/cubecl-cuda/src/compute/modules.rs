//! The half of CUDA's compilation that runs where the server does: the PTX
//! stores, and the modules loaded from what they hold.

use crate::compiler::CudaBackend;
use crate::compute::artifact::{CudaArtifact, CudaArtifactCompiler};
use crate::compute::events::{driver_error, poisons_device};
use cubecl_core::{ir::settings::DebugInfo, prelude::*};
use cubecl_environment::backtrace::BackTrace;
use cubecl_llvm::nvptx::ptx_version::PtxVersion;
use cubecl_server::compiler::{
    ArtifactId, ArtifactRoot, ArtifactStore, CompilationError, CompilationTarget, StoreNames,
};
use cubecl_server::config::{CubeClRuntimeConfig, RuntimeConfig};
use cubecl_server::kernel::BufferIOAttr;
use cudarc::driver::sys::{CUfunc_st, CUfunction_attribute, CUlimit};
use std::ffi::{CStr, CString, c_char};
use std::sync::Arc;

/// Loads CUDA modules for one device, from the PTX store when it holds the
/// kernel and from [`CudaArtifactCompiler`] when it does not.
#[derive(Debug)]
pub(crate) struct CudaModules {
    compiler: CudaArtifactCompiler,
    /// PTX kept by kernel and by C++ source, so a kernel expanding to text
    /// already compiled skips NVRTC. The LLVM backend emits PTX directly, so
    /// there is no source to keep it by.
    ptx_store: ArtifactStore<CudaArtifact>,
    /// The context's stack limit before any kernel loaded, which a cleanup
    /// never goes under unless `compilation.min_stack_bytes` says so.
    initial_stack_bytes: Option<usize>,
}

/// A loaded CUDA function and what launching it needs.
#[derive(Debug, Clone)]
pub struct CudaCompiledKernel {
    pub cube_dim: CubeDim,
    pub shared_mem_bytes: usize,
    pub func: *mut CUfunc_st,
    /// What the kernel does with each buffer binding, by buffer position --
    /// the compiler's answer, carried here because on a cache hit nothing
    /// else of the compilation survives. `None` for entries persisted before
    /// the answer existed, which the launch path reads as every buffer both
    /// read and written.
    pub io: Option<Arc<[BufferIOAttr]>>,
    /// The local memory each thread of it needs, which the driver reserves
    /// for every thread the device can hold once it launches.
    pub local_bytes: usize,
}

impl CudaModules {
    /// `backend` is which one compiles here; see [`cache_namespace`].
    pub fn new(compiler: CudaArtifactCompiler, backend: CudaBackend) -> Self {
        let fingerprint = cache_namespace(
            &format!("ptx_sm{}", compiler.arch().version),
            backend,
            compiler.options().ptx_version,
        );

        Self {
            ptx_store: ArtifactStore::with_sources(
                StoreNames {
                    kernels: ArtifactRoot::Cuda,
                    sources: ArtifactRoot::CudaSources,
                },
                fingerprint,
            ),
            compiler,
            initial_stack_bytes: None,
        }
    }

    /// Lowers the context's stack limit to `needed` bytes a thread, when it
    /// is higher: never under the context's own, or under the configured
    /// `compilation.min_stack_bytes` where one is.
    ///
    /// The driver raises the limit, and with it the local memory it reserves
    /// for every thread the device can hold, when it launches a kernel that
    /// needs more, and never lowers it. An autotune candidate that spills a
    /// few KiB a thread so holds most of a GiB for the process's life. A
    /// later launch that needs more raises the limit again.
    fn lower_stack_to(&self, needed: usize) {
        let Some(initial) = self.initial_stack_bytes else {
            return;
        };
        let floor = CubeClRuntimeConfig::get()
            .compilation
            .min_stack_bytes
            .map_or(initial, |bytes| {
                usize::try_from(bytes).unwrap_or(usize::MAX)
            });
        let needed = needed.max(floor);
        let Ok(current) = stack_limit() else {
            return;
        };
        if current <= needed {
            return;
        }
        // The driver resizes the reservation with nothing running.
        if let Err(err) = cudarc::driver::result::ctx::synchronize() {
            log::warn!("keeping the stack limit: the device did not finish: {err}");
            return;
        }
        // SAFETY: the server's context is current, and the device finished
        // its work above.
        match unsafe { cudarc::driver::sys::cuCtxSetLimit(CUlimit::CU_LIMIT_STACK_SIZE, needed) }
            .result()
        {
            Ok(()) => log::info!(
                target: "cubecl::compilation",
                "Lowering the stack limit from {current} to {needed} bytes a thread, what the \
                 kernels the work launched need"
            ),
            Err(err) => log::warn!("lowering the stack limit to {needed} bytes failed: {err}"),
        }
    }
}

/// The context's stack limit, in bytes a thread.
fn stack_limit() -> Result<usize, cudarc::driver::DriverError> {
    let mut bytes = 0usize;
    // SAFETY: the server's context is current, and `bytes` outlives the call.
    unsafe { cudarc::driver::sys::cuCtxGetLimit(&mut bytes, CUlimit::CU_LIMIT_STACK_SIZE) }
        .result()
        .map(|()| bytes)
}

impl CompilationTarget for CudaModules {
    type Compiler = CudaArtifactCompiler;
    type Loaded = CudaCompiledKernel;

    fn compiler(&self) -> &CudaArtifactCompiler {
        &self.compiler
    }

    fn persists(&self) -> bool {
        self.ptx_store.persists()
    }

    fn stored(&mut self, id: &ArtifactId<()>) -> Option<CudaArtifact> {
        self.ptx_store.take(&id.kernel)
    }

    fn stored_for_source(&mut self, source: &str) -> Option<CudaArtifact> {
        self.ptx_store.take_by_source(source)
    }

    fn load(
        &mut self,
        id: &ArtifactId<()>,
        artifact: &CudaArtifact,
    ) -> Result<CudaCompiledKernel, CompilationError> {
        dump_ptx(&id.kernel, &artifact.entrypoint_name, &artifact.ptx);
        // No kernel launched before the first one loaded, so the limit is
        // still the context's own, and lowered to the configured floor from
        // the start: the first load's tunes and kernels run under it, and a
        // launch that needs more raises it.
        if self.initial_stack_bytes.is_none() {
            self.initial_stack_bytes = stack_limit().ok();
            self.lower_stack_to(0);
        }

        let func_name = CString::new(artifact.entrypoint_name.clone()).unwrap();
        let line_info = id.kernel.debug_info() != DebugInfo::None;
        // A stored environment may carry machine code from a newer driver than this one, which
        // refuses it: the PTX is then assembled again here, and the spills of what it assembles
        // are not checked again.
        // SAFETY: both are machine code a driver assembled: the artifact's, and the one assembled
        // again from its PTX.
        let module = unsafe {
            match load_cubin(&artifact.cubin) {
                Err(err) if !poisons_device(err.0) => {
                    load_cubin(&self.compiler.assemble(&artifact.ptx, line_info)?.cubin)
                }
                loaded => loaded,
            }
        }
        .map_err(module_error)?;
        // SAFETY: `module` is loaded, and `func_name` a null-terminated `CString` matching the
        // kernel entry point in it.
        let func = unsafe { cudarc::driver::result::module::get_function(module, func_name) }
            .map_err(|err| CompilationError::Generic {
                reason: format!("Unable to fetch the function from the module: {err:?}"),
                backtrace: BackTrace::capture(),
            })?;
        let mut local_bytes = 0i32;
        // SAFETY: `func` is a function of the module just loaded, and
        // `local_bytes` outlives the call.
        let local_bytes = unsafe {
            cudarc::driver::sys::cuFuncGetAttribute(
                &mut local_bytes,
                CUfunction_attribute::CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES,
                func,
            )
        }
        .result()
        .map_or(0, |()| usize::try_from(local_bytes).unwrap_or(0));

        Ok(CudaCompiledKernel {
            cube_dim: id.kernel.cube_dim().into(),
            shared_mem_bytes: artifact.shared_mem_bytes,
            func,
            io: artifact.io.clone().map(Arc::from),
            local_bytes,
        })
    }

    fn store(&mut self, id: &ArtifactId<()>, artifact: CudaArtifact, source: Option<&str>) -> bool {
        self.ptx_store.keep(&id.kernel, artifact, source)
    }

    /// Unloads the module of each kernel, once every stream of the context is
    /// done: a queued launch of one would otherwise run unloaded code. A
    /// context that fails to finish keeps them all loaded.
    fn unload(&mut self, kernels: Vec<CudaCompiledKernel>) {
        if kernels.is_empty() {
            return;
        }
        // The server makes its context current before every call into its
        // kernels, this one too.
        if let Err(err) = cudarc::driver::result::ctx::synchronize() {
            log::warn!(
                "keeping {} kernels loaded: the device did not finish: {err}",
                kernels.len()
            );
            return;
        }
        for kernel in kernels {
            let mut module = core::ptr::null_mut();
            // SAFETY: `kernel.func` is the one function of a module `load`
            // loaded for it alone, which the loader hands over once, so nothing
            // unloaded it and nothing launches it again; the device finished
            // every launch of it above.
            let unloaded = unsafe {
                cudarc::driver::sys::cuFuncGetModule(&mut module, kernel.func)
                    .result()
                    .and_then(|()| cudarc::driver::result::module::unload(module))
            };
            if let Err(err) = unloaded {
                log::warn!("unloading a kernel's module failed: {err}");
            }
        }
    }

    /// Lowers the stack limit to what the kernels the work launched need: a
    /// race's candidate that spilled raised it for every later launch.
    fn settle(&mut self, work: &mut dyn Iterator<Item = &CudaCompiledKernel>) {
        self.lower_stack_to(work.map(|kernel| kernel.local_bytes).max().unwrap_or(0));
    }
}

/// The namespace a backend's compiled artifacts live under.
///
/// Both backends emit PTX, so without the backend in the key a stale artifact from one would
/// load and run happily under the other -- tests passing while measuring nothing. The LLVM
/// backend's PTX version follows the driver, so it is in the key too: after a driver downgrade,
/// PTX newer than the driver loads would otherwise be read back and refused.
fn cache_namespace(
    fingerprint: &str,
    backend: CudaBackend,
    ptx_version: Option<PtxVersion>,
) -> String {
    match (backend, ptx_version) {
        (CudaBackend::Cpp, _) => format!("{fingerprint}-cpp"),
        (CudaBackend::Llvm, None) => format!("{fingerprint}-llvm"),
        (CudaBackend::Llvm, Some(ptx_version)) => format!("{fingerprint}-llvm-{ptx_version}"),
    }
}

/// Loads the module of the machine code `cubin`. A driver older than the one that assembled it
/// refuses it with an error.
///
/// # Safety
///
/// `cubin` is machine code a CUDA driver assembled, an ELF image whose header states its size.
unsafe fn load_cubin(
    cubin: &[u8],
) -> Result<cudarc::driver::sys::CUmodule, cudarc::driver::DriverError> {
    // SAFETY: the caller's contract.
    unsafe { cudarc::driver::result::module::load_data(cubin.as_ptr().cast()) }
}

/// The error of a module that failed to load: the device's, when the failure poisoned it.
fn module_error(err: cudarc::driver::DriverError) -> CompilationError {
    match poisons_device(err.0) {
        true => driver_error("cuModuleLoadData", err).into(),
        false => CompilationError::Generic {
            reason: format!("Unable to load the machine code: {err}"),
            backtrace: BackTrace::capture(),
        },
    }
}

/// Writes the PTX for `kernel_id` under the directory named by `CUBECL_CUDA_DUMP_PTX`, if that
/// variable is set, in a file named by [`dump_file_name`].
///
/// Both backends end up here, so the two can be diffed instruction for instruction. That is the
/// comparison worth making: the PTX is deterministic, where a wall-clock measurement on a laptop
/// GPU is not.
fn dump_ptx(kernel_id: &KernelId, entrypoint: &str, ptx: &[c_char]) {
    let Some(dir) = std::env::var_os("CUBECL_CUDA_DUMP_PTX") else {
        return;
    };
    let dir = std::path::PathBuf::from(dir);
    if std::fs::create_dir_all(&dir).is_err() {
        return;
    }

    let bytes: &[u8] = bytemuck::cast_slice(ptx);
    let text = CStr::from_bytes_until_nul(bytes)
        .map(CStr::to_bytes)
        .unwrap_or(bytes);
    let name = dump_file_name(kernel_id, entrypoint);
    let _ = std::fs::write(dir.join(format!("{name}.ptx")), text);
}

/// The longest file name [`dump_file_name`] returns, the `.ptx` extension aside: well under
/// `NAME_MAX` (255 bytes on the usual Linux file systems).
const DUMP_NAME_MAX_BYTES: usize = 180;

/// The name, without extension, of the file the PTX of `kernel_id` is dumped to.
///
/// It is the kernel's entry point: its name (with any numeric/size generic suffixes), followed by
/// the discriminator of [`KernelId::entrypoint_name`], a hash of the whole id. Every comptime
/// variant of a kernel therefore gets its own file, named after the function the PTX defines. The
/// id's `Display` does not do: it leaves the kernel's name out and ends with the names of the
/// runtime arguments, which every variant shares.
///
/// The discriminator is added when the entry point does not already end with it, and shortening
/// truncates the end of the base name before the discriminator, so the head and hash survive.
fn dump_file_name(kernel_id: &KernelId, entrypoint: &str) -> String {
    let discriminator = kernel_id.entrypoint_name("");
    let base = entrypoint
        .strip_suffix(&discriminator)
        .unwrap_or(entrypoint);
    // An entry point is a C identifier, but sanitize anyway: a path must not escape the directory.
    let mut name: String = base
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .take(DUMP_NAME_MAX_BYTES.saturating_sub(discriminator.len()))
        .collect();
    name.push_str(&discriminator);
    name
}

#[cfg(test)]
mod tests {
    use super::{DUMP_NAME_MAX_BYTES, cache_namespace, dump_file_name};
    use crate::compiler::CudaBackend;
    use cubecl_core::prelude::KernelId;
    use cubecl_llvm::nvptx::ptx_version::PtxVersion;

    /// See [`super::cache_namespace`] for why this must hold.
    #[test]
    fn cache_namespace_separates_backends() {
        assert_ne!(
            cache_namespace("ptx_sm86", CudaBackend::Cpp, None),
            cache_namespace("ptx_sm86", CudaBackend::Llvm, None),
        );
    }

    /// See [`super::cache_namespace`] for why this must hold.
    #[test]
    fn cache_namespace_separates_the_llvm_backends_ptx_versions() {
        assert_ne!(
            cache_namespace("ptx_sm86", CudaBackend::Llvm, PtxVersion::for_driver(12080)),
            cache_namespace("ptx_sm86", CudaBackend::Llvm, PtxVersion::for_driver(12090)),
        );
    }

    /// Comptime variants of one kernel share the id's runtime argument names; their dumps must
    /// not overwrite each other.
    #[test]
    fn dump_file_name_separates_comptime_variants() {
        struct Kernel;
        let a = KernelId::new::<Kernel>().with_info((1u32, "f32"));
        let b = KernelId::new::<Kernel>().with_info((2u32, "f32"));

        let name_a = dump_file_name(&a, &a.entrypoint_name("factor_kernel_f_f32"));
        let name_b = dump_file_name(&b, &b.entrypoint_name("factor_kernel_f_f32"));

        assert_ne!(name_a, name_b);
        assert_eq!(name_a, a.entrypoint_name("factor_kernel_f_f32"));
    }

    /// An entry point without the id's discriminator, such as a fixed name, still gets one.
    #[test]
    fn dump_file_name_adds_a_missing_discriminator() {
        struct Kernel;
        let id = KernelId::new::<Kernel>().with_info(1u32);

        assert_eq!(dump_file_name(&id, "main"), id.entrypoint_name("main"));
    }

    /// A long entry point is truncated at the end of its base name, keeping its head and
    /// discriminator.
    #[test]
    fn dump_file_name_keeps_the_discriminator_when_shortening() {
        struct Kernel;
        let id = KernelId::new::<Kernel>().with_info(7u32);
        let discriminator = id.entrypoint_name("");
        let long = id.entrypoint_name(&format!("head_{}", "k".repeat(400)));

        let name = dump_file_name(&id, &long);

        assert_eq!(name.len(), DUMP_NAME_MAX_BYTES);
        assert!(name.starts_with("head_"), "{name}");
        assert!(name.ends_with(&discriminator), "{name}");
    }

    /// Non-alphanumeric characters are replaced so an entry point cannot name another directory.
    #[test]
    fn dump_file_name_sanitizes_path_characters() {
        struct Kernel;
        let id = KernelId::new::<Kernel>().with_info(7u32);

        assert_eq!(
            dump_file_name(&id, "../dir/kernel.ptx"),
            id.entrypoint_name("___dir_kernel_ptx"),
        );
    }
}
