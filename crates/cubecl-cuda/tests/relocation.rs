//! Relocation on the device, see [`cubecl_core::runtime_tests::relocation`].
//!
//! The checks run in one test, in turn: each reads what the whole memory
//! holds, which a test running beside it would change.

use cubecl_core::runtime_tests::relocation;
use cubecl_cuda::CudaRuntime;

#[test]
fn relocation() {
    relocation::relocation_moves_live_bytes_off_outdated_pages::<CudaRuntime>();
    relocation::an_explicit_cleanup_fits_the_pages_to_what_is_alive::<CudaRuntime>();
}
