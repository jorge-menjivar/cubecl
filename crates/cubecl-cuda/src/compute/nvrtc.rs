//! NVRTC, from C++ to PTX: in this process, or in worker processes.
//!
//! NVRTC holds a process-wide lock for most of each compile, so a batch of
//! kernels compiled on many threads of one process mostly waits on itself:
//! about two of them compile at a time, whatever the number of threads. In
//! separate processes they compile at once. A worker is this executable
//! started again, which serves compiles once the host calls
//! [`init_compiler_workers`] first thing in `main`; the threads of a batch
//! each hand their kernel to a worker and wait for its PTX, so everything
//! around the compile — the store, the count of each kernel, the assembly to
//! machine code — runs as it does without workers.
//!
//! A worker holds no CUDA context: NVRTC needs no device. It reads a source
//! and options, and answers the PTX or NVRTC's log, the very bytes NVRTC gives
//! in this process. It exits when its parent does, and the parent closes
//! the workers that sat idle for [`IDLE`].

use std::ffi::{CStr, CString, c_char};

/// How long a worker may sit idle before the pool closes it.
#[cfg(unix)]
const IDLE: std::time::Duration = std::time::Duration::from_secs(60);

/// What NVRTC compiles: a source, the options to compile it with, and the
/// options to try once more with when those fail.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Program<'a> {
    pub source: &'a str,
    pub options: Vec<String>,
    pub fallback: Option<Vec<String>>,
}

/// Why NVRTC gave no PTX.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Failure {
    /// NVRTC refused the source; its log says why.
    Rejected(String),
    /// An NVRTC call failed.
    Call(String),
}

/// Compiles `program` to PTX, in a worker process when the host enabled them
/// and one is available, else in this process.
pub(crate) fn compile(program: &Program<'_>) -> Result<Vec<c_char>, Failure> {
    #[cfg(unix)]
    if let Some(pool) = workers::pool() {
        return pool.compile(program);
    }
    compile_here(program)
}

/// Compiles `program` to PTX in this process.
pub(crate) fn compile_here(program: &Program<'_>) -> Result<Vec<c_char>, Failure> {
    let source = CString::new(program.source).map_err(|err| Failure::Call(err.to_string()))?;
    compile_with(&source, &program.options).or_else(|failure| {
        // On newer minor architectures (e.g. B300 sm_103a running on a CUDA 12.8 NVRTC
        // that only knows sm_100a), the fallback retries with the major architecture target.
        // Its own failure is not the one worth reporting.
        program
            .fallback
            .as_ref()
            .and_then(|fallback| compile_with(&source, fallback).ok())
            .ok_or(failure)
    })
}

/// Compiles `source` with `options` in this process.
fn compile_with(source: &CStr, options: &[String]) -> Result<Vec<c_char>, Failure> {
    let call = |err: cudarc::nvrtc::result::NvrtcError| Failure::Call(format!("{err}"));
    // I'd like to set the name to the kernel name, but keep getting UTF-8 errors so let's
    // leave it `None` for now
    let program = cudarc::nvrtc::result::create_program(source, None).map_err(call)?;
    // SAFETY: `program` was just created and is destroyed once, below, after its last use.
    unsafe {
        let compiled = match cudarc::nvrtc::result::compile_program(program, options) {
            Ok(()) => cudarc::nvrtc::result::get_ptx(program).map_err(call),
            Err(_) => Err(cudarc::nvrtc::result::get_program_log(program)
                .map(|log| Failure::Rejected(c_text(&log)))
                .unwrap_or_else(call)),
        };
        let _ = cudarc::nvrtc::result::destroy_program(program);
        compiled
    }
}

/// The text of the null-terminated `chars`, invalid UTF-8 replaced.
fn c_text(chars: &[c_char]) -> String {
    let bytes: Vec<u8> = chars
        .iter()
        .map(|&char| char as u8)
        .take_while(|&byte| byte != 0)
        .collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

/// Lets `CubeCL` compile CUDA kernels in worker processes that are this
/// executable started again. Call it first thing in `main`, before anything
/// that writes to the standard output, spawns threads or opens files:
///
/// ```no_run
/// fn main() {
///     cubecl_cuda::init_compiler_workers();
///     run();
/// }
/// # fn run() {}
/// ```
///
/// In the application it returns at once. In a worker `CubeCL` started, it
/// compiles what the application sends and exits the process when the
/// application closes it or exits, never returning.
///
/// Without this call kernels compile in the application's process, on threads
/// that NVRTC's lock mostly keeps waiting. See
/// `compilation.compiler_processes` in the configuration for how many workers
/// run, or to turn them off. Workers are started on Unix systems only;
/// elsewhere this does nothing.
pub fn init_compiler_workers() {
    #[cfg(unix)]
    workers::init();
}

#[cfg(unix)]
mod workers {
    use super::{Failure, IDLE, Program, compile_here};
    use cubecl_server::config::{CubeClRuntimeConfig, RuntimeConfig};
    use std::ffi::{OsString, c_char};
    use std::io::{self, BufReader, Read, Write};
    use std::os::unix::process::CommandExt;
    use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock};
    use std::time::{Duration, Instant};

    /// Set in a worker's environment: the parent's process id, then the CPUs it may run on.
    pub(super) const ENV: &str = "CUBECL_COMPILER_WORKER";
    /// What a worker writes first, once it serves: anything the process wrote
    /// before is skipped.
    const GREETING: &[u8; 8] = b"CCLNVRW1";
    /// How many workers a kernel is sent to before it compiles in this
    /// process: one that exits as it is handed the kernel is replaced once.
    const ATTEMPTS: usize = 2;
    /// How often a worker checks that its parent still runs.
    const PARENT_CHECK: Duration = Duration::from_millis(100);
    /// The most a worker may write before its greeting.
    const BEFORE_GREETING: usize = 1 << 20;

    /// Whether this executable called [`init`](super::init_compiler_workers),
    /// so it serves as a worker when started as one.
    static SERVES: AtomicBool = AtomicBool::new(false);

    pub(super) fn init() {
        match std::env::var_os(ENV) {
            Some(value) => serve(&value),
            None => SERVES.store(true, Ordering::Relaxed),
        }
    }

    /// The pool of this process: none when the executable cannot serve as a
    /// worker or the configuration asks for none.
    pub(super) fn pool() -> Option<&'static Pool> {
        static POOL: OnceLock<Option<Pool>> = OnceLock::new();
        POOL.get_or_init(|| {
            if !SERVES.load(Ordering::Relaxed) {
                return None;
            }
            let processes = CubeClRuntimeConfig::get().compilation.compiler_processes();
            if processes == 0 {
                return None;
            }
            log::info!(
                target: "cubecl::compilation",
                "NVRTC compiles kernels in up to {processes} worker processes"
            );
            Some(Pool::new(processes, Arc::new(this_executable)))
        })
        .as_ref()
    }

    /// This executable, started with no arguments, its first one telling it apart in a
    /// process list.
    fn this_executable() -> Command {
        let mut name = std::env::args_os()
            .next()
            .unwrap_or_else(|| OsString::from("cubecl"));
        name.push(" (cubecl compiler worker)");
        let mut command = Command::new(running_executable());
        command.arg0(name);
        command
    }

    /// The executable this process runs: by its path while the path still names it, so a
    /// process list shows a worker by the executable's name, else through `/proc/self/exe`,
    /// which names it even once the file was replaced or deleted.
    fn running_executable() -> std::path::PathBuf {
        #[cfg(target_os = "linux")]
        {
            use std::os::unix::fs::MetadataExt;

            let same = |path: &std::path::Path| {
                let (Ok(named), Ok(running)) =
                    (std::fs::metadata(path), std::fs::metadata("/proc/self/exe"))
                else {
                    return false;
                };
                named.dev() == running.dev() && named.ino() == running.ino()
            };
            match std::env::current_exe() {
                Ok(path) if same(&path) => path,
                _ => std::path::PathBuf::from("/proc/self/exe"),
            }
        }
        #[cfg(not(target_os = "linux"))]
        std::env::current_exe().unwrap_or_default()
    }

    /// Makes the command that starts a worker, before the pool adds what
    /// every worker is started with.
    pub(super) type Launcher = Arc<dyn Fn() -> Command + Send + Sync>;

    /// Worker processes, started as kernels need them, up to a number, and
    /// closed once idle.
    pub(super) struct Pool {
        launch: Launcher,
        state: Arc<Shared>,
    }

    struct Shared {
        state: Mutex<State>,
        /// Signalled when a worker is handed back or one fewer runs.
        freed: Condvar,
    }

    struct State {
        /// The workers waiting for a kernel, and since when; the last one was
        /// handed back last.
        idle: Vec<(Worker, Instant)>,
        /// How many workers run, idle or not.
        running: usize,
        /// The most that may run: lowered to what runs when one more fails to
        /// start, so the batch keeps the workers it has.
        most: usize,
        /// Whether the thread closing idle workers runs.
        closing: bool,
    }

    impl Shared {
        fn lock(&self) -> MutexGuard<'_, State> {
            self.state.lock().unwrap_or_else(|err| err.into_inner())
        }
    }

    impl Pool {
        pub(super) fn new(most: usize, launch: Launcher) -> Self {
            Self {
                launch,
                state: Arc::new(Shared {
                    state: Mutex::new(State {
                        idle: Vec::new(),
                        running: 0,
                        most,
                        closing: false,
                    }),
                    freed: Condvar::new(),
                }),
            }
        }

        /// Compiles `program` in a worker, waiting for one when every worker is
        /// busy; in this process when no worker can be had.
        ///
        /// A worker that dies on it is replaced: the compile is the same
        /// whoever runs it. One that dies on the replacement too compiles it here,
        /// which fails the way the workers did, or not.
        pub(super) fn compile(&self, program: &Program<'_>) -> Result<Vec<c_char>, Failure> {
            for _ in 0..ATTEMPTS {
                let Some(mut worker) = self.acquire() else {
                    break;
                };
                match worker.compile(program) {
                    Ok(compiled) => {
                        self.release(worker);
                        return compiled;
                    }
                    Err(err) => {
                        log::warn!(
                            target: "cubecl::compilation",
                            "A compiler worker stopped ({err}); the kernel compiles again"
                        );
                        self.discard(worker);
                    }
                }
            }
            compile_here(program)
        }

        /// An idle worker, or a new one while fewer than the most run; `None`
        /// when none runs and none starts.
        fn acquire(&self) -> Option<Worker> {
            let mut state = self.state.lock();
            loop {
                if state.most == 0 {
                    return None;
                }
                if let Some((worker, _)) = state.idle.pop() {
                    return Some(worker);
                }
                if state.running < state.most {
                    state.running += 1;
                    drop(state);
                    match Worker::start(&self.launch) {
                        Ok(worker) => return Some(worker),
                        Err(err) => {
                            state = self.state.lock();
                            state.running -= 1;
                            state.most = state.running;
                            log::warn!(
                                target: "cubecl::compilation",
                                "A compiler worker did not start ({err}); compiling with {} \
                                 workers",
                                state.running
                            );
                            self.state.freed.notify_all();
                            continue;
                        }
                    }
                }
                state = self
                    .state
                    .freed
                    .wait(state)
                    .unwrap_or_else(|err| err.into_inner());
            }
        }

        /// Hands `worker` back, for the next kernel.
        fn release(&self, worker: Worker) {
            let mut state = self.state.lock();
            state.idle.push((worker, Instant::now()));
            if !state.closing {
                state.closing = close_idle(Arc::downgrade(&self.state));
            }
            drop(state);
            self.state.freed.notify_one();
        }

        /// Closes `worker`, which failed, making room for another.
        fn discard(&self, worker: Worker) {
            drop(worker);
            self.state.lock().running -= 1;
            self.state.freed.notify_one();
        }

        #[cfg(test)]
        pub(super) fn running(&self) -> usize {
            self.state.lock().running
        }

        #[cfg(test)]
        pub(super) fn idle_pids(&self) -> Vec<u32> {
            let state = self.state.lock();
            state
                .idle
                .iter()
                .map(|(worker, _)| worker.child.id())
                .collect()
        }

        /// Closes every idle worker idle since longer than `idle`.
        #[cfg(test)]
        pub(super) fn close_idle_now(&self, idle: Duration) {
            close_idle_since(&self.state, idle);
        }
    }

    /// Starts the thread that closes the idle workers of `shared` while it
    /// lives, and says whether it started.
    fn close_idle(shared: std::sync::Weak<Shared>) -> bool {
        std::thread::Builder::new()
            .name("cubecl-compiler-workers".into())
            .spawn(move || {
                loop {
                    std::thread::sleep(IDLE / 4);
                    let Some(shared) = shared.upgrade() else {
                        return;
                    };
                    close_idle_since(&shared, IDLE);
                }
            })
            .is_ok()
    }

    fn close_idle_since(shared: &Shared, idle: Duration) {
        let mut state = shared.lock();
        let (stale, kept) = core::mem::take(&mut state.idle)
            .into_iter()
            .partition::<Vec<_>, _>(|(_, since)| since.elapsed() >= idle);
        state.idle = kept;
        state.running -= stale.len();
        drop(state);
        // Each one closed outside the lock: a kernel may want a worker meanwhile.
        drop(stale);
        shared.freed.notify_all();
    }

    /// One worker process, with the pipes it reads kernels from and writes
    /// PTX to.
    struct Worker {
        child: Child,
        input: ChildStdin,
        output: BufReader<ChildStdout>,
    }

    impl Worker {
        /// Starts a worker and waits for its greeting.
        fn start(launch: &Launcher) -> io::Result<Self> {
            let mut command = launch();
            command
                .env(ENV, worker_env())
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::inherit())
                // Out of the terminal's process group, so Ctrl-C reaches the
                // application alone; the workers exit with it.
                .process_group(0);
            let mut child = command.spawn()?;
            let (Some(input), Some(output)) = (child.stdin.take(), child.stdout.take()) else {
                unreachable!("both are piped");
            };
            let mut worker = Self {
                child,
                input,
                output: BufReader::new(output),
            };
            worker.greeted()?;
            Ok(worker)
        }

        /// Reads up to the worker's greeting: it serves.
        fn greeted(&mut self) -> io::Result<()> {
            let mut last = [0; GREETING.len()];
            for read in 1..=BEFORE_GREETING {
                let mut byte = [0];
                if self.output.read(&mut byte)? == 0 {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "it exited before it served: does `main` call \
                         `cubecl::init_compiler_workers()` first?",
                    ));
                }
                last.rotate_left(1);
                last[GREETING.len() - 1] = byte[0];
                if read >= GREETING.len() && &last == GREETING {
                    return Ok(());
                }
            }
            Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "it wrote no greeting",
            ))
        }

        /// Sends `program` and reads what the worker answers; an error when the
        /// worker could not be reached.
        fn compile(&mut self, program: &Program<'_>) -> io::Result<Result<Vec<c_char>, Failure>> {
            let mut request = Vec::with_capacity(program.source.len() + 512);
            write_program(&mut request, program);
            self.input.write_all(&request)?;
            self.input.flush()?;
            read_answer(&mut self.output)
        }
    }

    impl Drop for Worker {
        fn drop(&mut self) {
            // Its input closes with it too, which alone would end it; it is
            // killed so a worker in the middle of a kernel ends now, and
            // waited for so no zombie stays.
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }

    /// What a worker finds in [`ENV`]: this process's id, then the CPUs this process may run
    /// on, so a worker started from a thread kept under one cache runs on all of them.
    fn worker_env() -> String {
        let cpus = cubecl_common::device_handle::ProcessCpus::get()
            .cpus()
            .map(|cpus| {
                cpus.iter()
                    .map(usize::to_string)
                    .collect::<Vec<_>>()
                    .join(",")
            })
            .unwrap_or_default();
        format!("{} {cpus}", std::process::id())
    }

    /// Serves as a worker: compiles each program read from the standard input
    /// and writes the answer to the standard output, until the input closes or
    /// the parent exits. Never returns.
    fn serve(value: &std::ffi::OsStr) -> ! {
        let value = value.to_string_lossy();
        let mut fields = value.split(' ');
        let Some(parent) = fields.next().and_then(|pid| pid.parse::<u32>().ok()) else {
            exit(2);
        };
        if let Some(cpus) = fields.next() {
            run_on(cpus);
        }
        // A parent that exits, however it exits, ends the worker within the
        // check's interval, even in the middle of a kernel.
        if std::os::unix::process::parent_id() != parent {
            exit(0);
        }
        let watch = std::thread::Builder::new().spawn(move || {
            loop {
                std::thread::sleep(PARENT_CHECK);
                if std::os::unix::process::parent_id() != parent {
                    exit(0);
                }
            }
        });
        if watch.is_err() {
            exit(2);
        }

        let mut input = io::stdin().lock();
        let mut output = io::stdout().lock();
        if output
            .write_all(GREETING)
            .and_then(|()| output.flush())
            .is_err()
        {
            exit(0);
        }
        let mut answer = Vec::new();
        loop {
            let program = match read_owned_program(&mut input) {
                Ok(Some(program)) => program,
                Ok(None) | Err(_) => exit(0),
            };
            let compiled = compile_here(&program.borrow());
            answer.clear();
            write_answer(&mut answer, &compiled);
            if output
                .write_all(&answer)
                .and_then(|()| output.flush())
                .is_err()
            {
                exit(0);
            }
        }
    }

    /// Lets the calling thread, and the threads it starts, run on `cpus`, a comma-separated list.
    fn run_on(cpus: &str) {
        #[cfg(target_os = "linux")]
        {
            // SAFETY: an all-zero `cpu_set_t` is the empty set.
            let mut set: libc::cpu_set_t = unsafe { core::mem::zeroed() };
            let mut any = false;
            for cpu in cpus.split(',').filter_map(|cpu| cpu.parse::<usize>().ok()) {
                if cpu < libc::CPU_SETSIZE as usize {
                    // SAFETY: `set` is a valid `cpu_set_t` and `cpu` within its size.
                    unsafe { libc::CPU_SET(cpu, &mut set) };
                    any = true;
                }
            }
            if any {
                // SAFETY: `set` is a valid `cpu_set_t` of the size passed.
                unsafe { libc::sched_setaffinity(0, size_of::<libc::cpu_set_t>(), &set) };
            }
        }
        #[cfg(not(target_os = "linux"))]
        let _ = cpus;
    }

    /// Ends the worker at once, whatever its other thread is doing.
    fn exit(code: i32) -> ! {
        // SAFETY: `_exit` ends the process without running anything of it: the
        // compiler's own exit handlers could race the thread inside it.
        unsafe { libc::_exit(code) }
    }

    /// A [`Program`] read from a parent.
    pub(super) struct OwnedProgram {
        source: String,
        options: Vec<String>,
        fallback: Option<Vec<String>>,
    }

    impl OwnedProgram {
        pub(super) fn borrow(&self) -> Program<'_> {
            Program {
                source: &self.source,
                options: self.options.clone(),
                fallback: self.fallback.clone(),
            }
        }
    }

    // The frames, little-endian: a program is its option list, then a flag and
    // the fallback list when the flag is set, then its source; a list is its
    // length, then each string. A string is its length in bytes, as a `u64`,
    // then its bytes. An answer is a tag — PTX, a refusal or a failed call —
    // then its bytes as a string.

    const PTX: u8 = 0;
    const REJECTED: u8 = 1;
    const CALL: u8 = 2;

    fn write_bytes(out: &mut Vec<u8>, bytes: &[u8]) {
        out.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(bytes);
    }

    fn write_list(out: &mut Vec<u8>, list: &[String]) {
        out.extend_from_slice(&(list.len() as u64).to_le_bytes());
        for item in list {
            write_bytes(out, item.as_bytes());
        }
    }

    pub(super) fn write_program(out: &mut Vec<u8>, program: &Program<'_>) {
        write_list(out, &program.options);
        match &program.fallback {
            Some(fallback) => {
                out.push(1);
                write_list(out, fallback);
            }
            None => out.push(0),
        }
        write_bytes(out, program.source.as_bytes());
    }

    pub(super) fn write_answer(out: &mut Vec<u8>, compiled: &Result<Vec<c_char>, Failure>) {
        match compiled {
            Ok(ptx) => {
                out.push(PTX);
                write_bytes(out, bytemuck::cast_slice(ptx));
            }
            Err(Failure::Rejected(log)) => {
                out.push(REJECTED);
                write_bytes(out, log.as_bytes());
            }
            Err(Failure::Call(reason)) => {
                out.push(CALL);
                write_bytes(out, reason.as_bytes());
            }
        }
    }

    fn read_u64(input: &mut impl Read) -> io::Result<u64> {
        let mut bytes = [0; 8];
        input.read_exact(&mut bytes)?;
        Ok(u64::from_le_bytes(bytes))
    }

    fn read_u8(input: &mut impl Read) -> io::Result<u8> {
        let mut byte = [0];
        input.read_exact(&mut byte)?;
        Ok(byte[0])
    }

    fn read_bytes(input: &mut impl Read) -> io::Result<Vec<u8>> {
        let len = usize::try_from(read_u64(input)?)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "a length past memory"))?;
        let mut bytes = Vec::new();
        Read::take(&mut *input, len as u64).read_to_end(&mut bytes)?;
        if bytes.len() != len {
            return Err(io::ErrorKind::UnexpectedEof.into());
        }
        Ok(bytes)
    }

    fn read_string(input: &mut impl Read) -> io::Result<String> {
        String::from_utf8(read_bytes(input)?)
            .map_err(|err| io::Error::new(io::ErrorKind::InvalidData, err))
    }

    fn read_list(input: &mut impl Read) -> io::Result<Vec<String>> {
        (0..read_u64(input)?).map(|_| read_string(input)).collect()
    }

    /// The next program, or `None` when the input closed between two.
    pub(super) fn read_owned_program(input: &mut impl Read) -> io::Result<Option<OwnedProgram>> {
        let mut first = [0; 8];
        match input.read(&mut first[..1])? {
            0 => return Ok(None),
            _ => input.read_exact(&mut first[1..])?,
        }
        let options = (0..u64::from_le_bytes(first))
            .map(|_| read_string(input))
            .collect::<io::Result<_>>()?;
        let fallback = match read_u8(input)? {
            0 => None,
            _ => Some(read_list(input)?),
        };
        let source = read_string(input)?;
        Ok(Some(OwnedProgram {
            source,
            options,
            fallback,
        }))
    }

    pub(super) fn read_answer(input: &mut impl Read) -> io::Result<Result<Vec<c_char>, Failure>> {
        let tag = read_u8(input)?;
        let bytes = read_bytes(input)?;
        let text = || String::from_utf8_lossy(&bytes).into_owned();
        Ok(match tag {
            PTX => Ok(bytes.iter().map(|&byte| byte as c_char).collect()),
            REJECTED => Err(Failure::Rejected(text())),
            CALL => Err(Failure::Call(text())),
            _ => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "an answer of no known kind",
                ));
            }
        })
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::workers::{ENV, Launcher, Pool};
    use super::*;
    use std::sync::Arc;
    use std::time::Duration;

    /// The test binary started again to run [`worker_entry`] alone: it serves
    /// as a worker, whatever the test harness writes first.
    fn test_binary() -> Launcher {
        Arc::new(|| {
            let mut command = std::process::Command::new(std::env::current_exe().unwrap());
            command.args([
                "compute::nvrtc::tests::worker_entry",
                "--exact",
                "--nocapture",
                "--test-threads=1",
            ]);
            command
        })
    }

    /// The entry of a worker the tests start; nothing in a plain test run.
    #[test]
    fn worker_entry() {
        if std::env::var_os(ENV).is_some() {
            init_compiler_workers();
            unreachable!("a worker never returns");
        }
    }

    fn arch_options() -> Vec<String> {
        let include = crate::install::include_path();
        vec![
            "--gpu-architecture=sm_86".into(),
            format!("--include-path={}", include.display()),
            "-lineinfo".into(),
        ]
    }

    fn source(number: usize) -> String {
        format!(
            "#include <cuda_fp16.h>\n\
             extern \"C\" __global__ void kernel_{number}(const __half* a, float* b) {{\n\
                 b[threadIdx.x] = __half2float(a[threadIdx.x]) * {number}.0f;\n\
             }}\n"
        )
    }

    fn program(source: &str) -> Program<'_> {
        Program {
            source,
            options: arch_options(),
            fallback: None,
        }
    }

    /// No CUDA installation, no test: NVRTC is part of it.
    fn nvrtc_installed() -> bool {
        let installed = crate::install::cuda_path().is_some()
            && cudarc::nvrtc::result::create_program(c"", None).is_ok();
        if !installed {
            eprintln!("NVRTC is not installed: skipped");
        }
        installed
    }

    #[test]
    fn a_worker_answers_the_bytes_this_process_compiles() {
        if !nvrtc_installed() {
            return;
        }
        let pool = Pool::new(3, test_binary());
        let sources: Vec<String> = (0..6).map(source).collect();

        let compiled: Vec<_> = std::thread::scope(|scope| {
            let handles: Vec<_> = sources
                .iter()
                .map(|source| {
                    let pool = &pool;
                    scope.spawn(move || pool.compile(&program(source)))
                })
                .collect();
            handles
                .into_iter()
                .map(|handle| handle.join().unwrap())
                .collect()
        });

        for (source, compiled) in sources.iter().zip(compiled) {
            let here = compile_here(&program(source));
            assert!(here.is_ok(), "{here:?}");
            assert_eq!(compiled, here);
        }
        assert!(pool.running() <= 3);
        assert!(pool.running() >= 1, "the kernels went to workers");
    }

    #[test]
    fn a_rejected_source_reports_the_same_log() {
        if !nvrtc_installed() {
            return;
        }
        let pool = Pool::new(1, test_binary());
        let broken = "extern \"C\" __global__ void broken() { undeclared = 1; }";

        let compiled = pool.compile(&program(broken));

        assert!(matches!(compiled, Err(Failure::Rejected(ref log)) if log.contains("undeclared")));
        assert_eq!(compiled, compile_here(&program(broken)));
    }

    #[test]
    fn a_worker_that_died_is_replaced() {
        if !nvrtc_installed() {
            return;
        }
        let pool = Pool::new(1, test_binary());
        let source = source(1);
        pool.compile(&program(&source)).unwrap();
        let [pid] = pool.idle_pids()[..] else {
            panic!("one idle worker");
        };
        // SAFETY: `pid` is the pool's own child, alive until it is waited for.
        unsafe { libc::kill(pid as i32, libc::SIGKILL) };

        let compiled = pool.compile(&program(&source));

        assert_eq!(compiled, compile_here(&program(&source)));
        assert_ne!(pool.idle_pids(), vec![pid]);
        assert_eq!(pool.running(), 1);
    }

    #[test]
    fn without_a_worker_the_kernel_compiles_here() {
        if !nvrtc_installed() {
            return;
        }
        let pool = Pool::new(
            4,
            Arc::new(|| std::process::Command::new("/nonexistent/cubecl-worker")),
        );
        let source = source(2);

        let compiled = pool.compile(&program(&source));

        assert_eq!(compiled, compile_here(&program(&source)));
        assert_eq!(pool.running(), 0);
    }

    #[test]
    fn an_executable_that_does_not_serve_is_not_a_worker() {
        if !nvrtc_installed() {
            return;
        }
        let pool = Pool::new(2, Arc::new(|| std::process::Command::new("true")));
        let source = source(3);

        assert_eq!(
            pool.compile(&program(&source)),
            compile_here(&program(&source))
        );
        assert_eq!(pool.running(), 0);
    }

    #[test]
    fn idle_workers_are_closed() {
        if !nvrtc_installed() {
            return;
        }
        let pool = Pool::new(2, test_binary());
        let source = source(4);
        pool.compile(&program(&source)).unwrap();
        let pids = pool.idle_pids();
        assert_eq!(pids.len(), 1);

        pool.close_idle_now(Duration::ZERO);

        assert_eq!(pool.running(), 0);
        // Waited for: no process, not even a zombie, has its id.
        assert!(!std::path::Path::new(&format!("/proc/{}", pids[0])).exists());
    }

    #[test]
    fn frames_carry_a_program_and_its_answer() {
        use super::workers::{read_answer, read_owned_program, write_answer, write_program};

        let program = Program {
            source: "int main() {}",
            options: vec!["-a".into(), "--b=c".into()],
            fallback: Some(vec!["-d".into()]),
        };
        let mut bytes = Vec::new();
        write_program(&mut bytes, &program);
        let read = read_owned_program(&mut bytes.as_slice()).unwrap().unwrap();
        assert_eq!(read.borrow(), program);
        assert!(read_owned_program(&mut [].as_slice()).unwrap().is_none());

        for answer in [
            Ok(vec![1 as c_char, 2, 0]),
            Err(Failure::Rejected("log".into())),
            Err(Failure::Call("call".into())),
        ] {
            let mut bytes = Vec::new();
            write_answer(&mut bytes, &answer);
            assert_eq!(read_answer(&mut bytes.as_slice()).unwrap(), answer);
        }
    }
}
