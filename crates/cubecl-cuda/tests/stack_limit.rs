//! The driver raises a context's stack limit for a kernel that needs more
//! local memory a thread, and reserves that much for every thread the device
//! can hold. A cleanup lowers it again to what the kernels the work launched
//! need: one an autotune race alone launched gives it back, one the work
//! launched keeps it. A binary of its own: the limit is the whole process's.

use cubecl_core as cubecl;
use cubecl_core::prelude::*;
use cubecl_core::tune::{LocalTuner, Tunable, TunableSet};
use cubecl_cuda::CudaRuntime;
use cubecl_server::runtime::Runtime;
use cubecl_server::server::Handle;
use cudarc::driver::sys::CUlimit;
use std::sync::Arc;

/// Reads `output[0]` back out of 4 KiB of local memory a thread, indexed by
/// a runtime value, so it cannot live in registers.
#[cube(launch)]
fn through_local(output: &mut [u32]) {
    let mut local = Array::<u32>::new(1024usize);
    for i in 0..1024usize {
        local[i] = u32::cast_from(i) + output[0];
    }
    if ABSOLUTE_POS == 0 {
        output[0] = local[usize::cast_from(output[1]) % 1024];
    }
}

/// Writes 1 to `output[0]`, with no local memory.
#[cube(launch)]
fn write_one(output: &mut [u32]) {
    if ABSOLUTE_POS == 0 {
        output[0] = 1;
    }
}

type Inputs = (Client, Handle);

fn arg(output: &Handle) -> BufferArg {
    // SAFETY: the handle holds two values of `u32`.
    unsafe { BufferArg::from_raw_parts(output.clone(), 2) }
}

fn launch_local(client: &Client, output: &Handle) {
    through_local::launch(
        client,
        CubeCount::new_single(),
        CubeDim::new_1d(32),
        arg(output),
    );
}

/// The context's stack limit, in bytes a thread.
fn stack_limit() -> usize {
    let mut bytes = 0usize;
    // SAFETY: the device's primary context is current on this thread, and
    // `bytes` outlives the call.
    unsafe { cudarc::driver::sys::cuCtxGetLimit(&mut bytes, CUlimit::CU_LIMIT_STACK_SIZE) }
        .result()
        .expect("the stack limit should read");
    bytes
}

/// Makes the primary context `CubeCL` uses current on this thread too.
fn use_primary_context() {
    cudarc::driver::result::init().expect("the driver should start");
    let device = cudarc::driver::result::device::get(0).expect("a device");
    // SAFETY: the device exists; the retained context stays alive for the
    // test's process, which CubeCL also retains it for.
    unsafe {
        let context = cudarc::driver::result::primary_ctx::retain(device).expect("retain");
        cudarc::driver::result::ctx::set_current(context).expect("current");
    }
}

#[test]
fn a_cleanup_lowers_the_stack_limit_a_raced_kernel_raised() {
    static TUNER: LocalTuner<String, String> = LocalTuner::new("stack_limit");
    let client = CudaRuntime::client(&Default::default());
    let output = client.create_from_slice(u32::as_bytes(&[0, 0]));
    use_primary_context();
    let initial = stack_limit();

    // A key of its own each run: one the autotune cache keeps from an
    // earlier run is never raced.
    let key = format!(
        "stack-limit-{:?}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
    );
    let set: Arc<TunableSet<String, Inputs, ()>> = Arc::new(
        TunableSet::new_cloning_inputs(move |_: &Inputs| key.clone())
            .with(Tunable::new(
                "no-local",
                |(client, output): Inputs| -> Result<(), String> {
                    write_one::launch(
                        &client,
                        CubeCount::new_single(),
                        CubeDim::new_1d(32),
                        arg(&output),
                    );
                    Ok(())
                },
            ))
            .with(Tunable::new(
                "local",
                |(client, output): Inputs| -> Result<(), String> {
                    launch_local(&client, &output);
                    Ok(())
                },
            )),
    );
    TUNER.execute(
        &String::from("device"),
        &client,
        set,
        (client.clone(), output.clone()),
    );
    let _ = client.read_one(output.clone()).unwrap();
    let raised = stack_limit();
    assert!(
        raised > initial,
        "the race's launch raised it: {initial} -> {raised}"
    );

    // The first cleanup lowers it, the race's kernel still loaded.
    client.memory_cleanup().expect("no stream records a graph");
    assert_eq!(stack_limit(), initial, "the cleanup lowered it");

    // The work's own kernel keeps what it needs.
    launch_local(&client, &output);
    let _ = client.read_one(output.clone()).unwrap();
    let needed = stack_limit();
    assert!(needed > initial);
    client.memory_cleanup().expect("no stream records a graph");
    client.memory_cleanup().expect("no stream records a graph");
    assert_eq!(stack_limit(), needed, "the work's kernel is still loaded");
}
