//! Alone in its binary: it keeps the device's server thread on one CPU before the threadpool
//! exists, as the device handle keeps it under the last-level cache of the thread issuing its
//! launches.
#![cfg(target_os = "linux")]

use cubecl_common::device_handle::ProcessCpus;
use cubecl_core as cubecl;
use cubecl_core::prelude::*;
use cubecl_cpu::CpuRuntime;
use cubecl_server::runtime::Runtime;
use std::{collections::BTreeSet, sync::mpsc, time::Duration};

/// Cubes of the launch, each crossing one cube barrier.
const CUBES: u32 = 256;

/// Units of each cube, at most. Few, so that a busy machine rarely keeps one of them waiting:
/// a barrier crossing waits for the slowest unit of its cube.
const UNITS: usize = 4;

/// Far above the milliseconds the launch takes with a CPU to each unit, even on a loaded machine.
/// With every unit stacked on the server's one CPU, each crossing instead waits for the system's
/// scheduler to run every unit in turn, and the launch takes seconds; what fails the test then is
/// the placement check below, whatever the timing.
const TIMEOUT: Duration = Duration::from_secs(120);

/// Every unit writes its position to the cube's shared array, and once the cube has synced,
/// reads the next unit's.
#[cube(launch)]
fn next_unit(output: &mut [u32], #[comptime] units: usize) {
    let mut shared = Shared::<[u32]>::new_slice(units);
    shared[UNIT_POS as usize] = UNIT_POS;
    sync_cube();
    output[ABSOLUTE_POS] = shared[(UNIT_POS as usize + 1) % units];
}

/// The pool puts its workers on the CPUs of the process, however few CPUs the server thread that
/// builds it is kept on, and a cube barrier crosses.
#[test]
fn a_cube_barrier_crosses_when_the_server_is_kept_on_one_cpu() {
    // Read before any thread is kept, as the device handle reads it before keeping its server.
    ProcessCpus::get();
    let client = CpuRuntime::client(&Default::default());
    let kept = first_cpu_of_current_thread();
    client
        .exclusive(move || keep_current_thread_on(kept))
        .unwrap();

    let units = (client.properties().hardware.max_units_per_cube as usize).min(UNITS);
    let len = units * CUBES as usize;
    let output = client.empty(len * size_of::<u32>());
    let (done, finished) = mpsc::channel();
    let start = std::time::Instant::now();
    std::thread::spawn({
        let output = output.clone();
        move || {
            next_unit::launch(
                &client,
                CubeCount::new_1d(CUBES),
                CubeDim::new_1d(units as u32),
                unsafe { BufferArg::from_raw_parts(output.clone(), len) },
                units,
            );
            let _ = done.send(client.read_one(output).unwrap());
        }
    });

    let bytes = finished
        .recv_timeout(TIMEOUT)
        .expect("a cube barrier did not cross in time");
    println!("{CUBES} cubes of {units} units in {:?}", start.elapsed());
    let expected: Vec<u32> = (0..len)
        .map(|pos| ((pos % units + 1) % units) as u32)
        .collect();
    assert_eq!(u32::from_bytes(&bytes), expected);

    // The pool's workers are each pinned to one CPU; the server is kept on `kept`.
    let pinned = cpus_of_threads_pinned_to_one();
    assert!(
        pinned.len() >= units,
        "the pool's workers share {pinned:?}, fewer CPUs than a cube's {units} units"
    );
}

/// The CPUs this process's threads are pinned to, for each thread that may run on one CPU only.
fn cpus_of_threads_pinned_to_one() -> BTreeSet<usize> {
    let mut cpus = BTreeSet::new();
    for task in std::fs::read_dir("/proc/self/task").unwrap() {
        let Ok(status) = std::fs::read_to_string(task.unwrap().path().join("status")) else {
            continue;
        };
        let allowed = status
            .lines()
            .find_map(|line| line.strip_prefix("Cpus_allowed_list:"))
            .map(str::trim);
        if let Some(Ok(cpu)) = allowed.map(str::parse::<usize>) {
            cpus.insert(cpu);
        }
    }
    cpus
}

/// The lowest CPU the calling thread may run on.
fn first_cpu_of_current_thread() -> usize {
    // SAFETY: an all-zero `cpu_set_t` is the empty set, `sched_getaffinity` writes a valid set of
    // the size passed, and `CPU_ISSET` reads one bit of it.
    unsafe {
        let mut set: libc::cpu_set_t = core::mem::zeroed();
        assert_eq!(
            libc::sched_getaffinity(0, size_of::<libc::cpu_set_t>(), &mut set),
            0
        );
        (0..libc::CPU_SETSIZE as usize)
            .find(|&cpu| libc::CPU_ISSET(cpu, &set))
            .expect("the thread runs on some CPU")
    }
}

/// Keeps the calling thread on `cpu` alone.
fn keep_current_thread_on(cpu: usize) {
    // SAFETY: an all-zero `cpu_set_t` is the empty set, `CPU_SET` writes one bit of it, and
    // `sched_setaffinity` reads a valid set of the size passed.
    unsafe {
        let mut set: libc::cpu_set_t = core::mem::zeroed();
        libc::CPU_SET(cpu, &mut set);
        assert_eq!(
            libc::sched_setaffinity(0, size_of::<libc::cpu_set_t>(), &set),
            0
        );
    }
}
