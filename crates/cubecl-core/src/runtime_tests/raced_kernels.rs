//! The kernels of the candidates no autotune picked, launched by its race
//! alone, are unloaded by the second explicit cleanup that finds them idle and
//! load again when the work launches them; a kernel the work launched stays
//! loaded.
//!
//! Not part of `testgen_all`: it counts the kernels the whole process loads,
//! so it needs a process to itself. A runtime calls it from an integration
//! test of its own.

use crate::{self as cubecl};
use alloc::format;
use alloc::string::String;
use alloc::sync::Arc;
use cubecl::prelude::*;
use cubecl_runtime::execution::{ProcessMode, ProcessModeOverride, StatisticsCollector};
use cubecl_runtime::runtime::Runtime;
use cubecl_runtime::server::Handle;
use cubecl_runtime::tune::{LocalTuner, Tunable, TunableSet};

/// Writes `value` to the first value of `output`. Each value is a kernel of its own.
#[cube(launch)]
fn write_value(output: &mut [u32], #[comptime] value: u32) {
    if ABSOLUTE_POS == 0 {
        output[0] = value.runtime();
    }
}

/// Values no other test launches, so each kernel registers here first.
const VALUES: [u32; 3] = [12_345, 23_451, 34_512];

type Inputs = (Client, Handle);

fn launch(client: &Client, output: &Handle, value: u32) {
    // SAFETY: the handle holds one value of `u32`.
    let output = unsafe { BufferArg::from_raw_parts(output.clone(), 1) };
    write_value::launch(
        client,
        CubeCount::new_single(),
        CubeDim::new_1d(1),
        output,
        value,
    );
}

/// Launches every value's kernel as the work and checks each one ran: how
/// many registered, which is how many were not loaded.
fn launch_every_value(client: &Client, output: &Handle) -> usize {
    let collector = StatisticsCollector::new();
    let pass = ProcessModeOverride::new(ProcessMode::Execute, &collector);
    for value in VALUES {
        launch(client, output, value);
        let bytes = client.read_one(output.clone()).unwrap();
        assert_eq!(u32::from_bytes(&bytes)[0], value, "the kernel ran");
    }
    core::mem::drop(pass);
    collector.statistics().compilation.registered_count
}

/// Autotunes between three kernels, so at least one of them is launched by
/// the race alone: one is picked, and at most one other runs as the work
/// before the tune decides. The second cleanup that finds it idle unloads it,
/// and its launch by the work loads it again; once the work launched every
/// kernel, cleanups keep them.
pub fn a_cleanup_unloads_the_kernels_only_a_race_launched<R: Runtime>() {
    static TUNER: LocalTuner<String, String> = LocalTuner::new("raced_kernels");
    let key = format!(
        "raced-kernels-{:?}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
    );
    let candidate = |value: u32| {
        move |(client, output): Inputs| -> Result<(), String> {
            launch(&client, &output, value);
            Ok(())
        }
    };
    let set: Arc<TunableSet<String, Inputs, ()>> = Arc::new(
        TunableSet::new_cloning_inputs(move |_: &Inputs| key.clone())
            .with(Tunable::new("first", candidate(VALUES[0])))
            .with(Tunable::new("second", candidate(VALUES[1])))
            .with(Tunable::new("third", candidate(VALUES[2]))),
    );
    let client = R::client(&Default::default());
    let output = client.create_from_slice(u32::as_bytes(&[0]));
    let id = String::from("device");
    TUNER.execute(&id, &client, set, (client.clone(), output.clone()));
    let _ = client.read_one(output.clone()).unwrap();

    // The first cleanup spares what was launched since the last one: the
    // second, with nothing launched between, unloads it.
    client.memory_cleanup().expect("no stream records a graph");
    client.memory_cleanup().expect("no stream records a graph");
    let reloaded = launch_every_value(&client, &output);
    assert!(
        (1..=2).contains(&reloaded),
        "the kernels only the race launched load again, {reloaded} did"
    );

    client.memory_cleanup().expect("no stream records a graph");
    client.memory_cleanup().expect("no stream records a graph");
    assert_eq!(
        launch_every_value(&client, &output),
        0,
        "the work launched every kernel: the cleanup keeps them"
    );
}
