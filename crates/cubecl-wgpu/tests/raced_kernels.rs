//! Kernels only an autotune race launched, see
//! [`cubecl_core::runtime_tests::raced_kernels`]. A binary of its own: it
//! counts the kernels the whole process loads.

use cubecl_core::runtime_tests::raced_kernels;
use cubecl_wgpu::WgpuRuntime;

#[test]
fn a_cleanup_unloads_the_kernels_only_a_race_launched() {
    raced_kernels::a_cleanup_unloads_the_kernels_only_a_race_launched::<WgpuRuntime>();
}
