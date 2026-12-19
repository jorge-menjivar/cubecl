//! The adaptive memory on a runtime's device: an allocation the pages held no
//! longer fit outdates the pool holding them, and an explicit cleanup
//! relocates what is still live on it, bytes included. An explicit cleanup
//! also sizes the pages to the largest allocation still alive, so a peak's
//! pages do not outlive it.
//!
//! Not part of `testgen_all`: each check reads what the whole memory holds, so
//! it needs a process to itself. A runtime calls these from an integration
//! test of their own.

use alloc::vec::Vec;

use crate::{MemoryPoolKind, MemoryScope};
use cubecl_runtime::{client::Client, runtime::Runtime};

const MIB: usize = 1024 * 1024;
/// Not a multiple of any copy alignment: a relocation copies the rounded size,
/// which has to stay inside both slices.
const KEPT_SIZE: usize = 4 * MIB + 3;

/// A live allocation on an outdated page moves onto the current pages at an
/// explicit cleanup, its bytes with it, and the outdated pool goes back.
pub fn relocation_moves_live_bytes_off_outdated_pages<R: Runtime>() {
    let client = R::client(&Default::default());
    client.memory_cleanup().expect("no stream records a graph");

    let pattern = pattern(KEPT_SIZE);
    let kept = client.create_from_slice(&pattern);
    let (page_size, _) = adaptive(&client);
    // Larger than `kept`'s page: the pool holding it is outdated, and a pool
    // carving larger pages takes over. `large` stays alive, so the cleanup
    // keeps pages its size.
    let large = client.empty(page_size as usize + MIB);
    assert_eq!(adaptive(&client).1, 1, "`kept`'s page is outdated");
    let room = client.empty(page_size as usize + MIB);

    // The cleanup relocates before it releases anything: the page `room`
    // leaves free is the room `kept` moves into.
    drop(room);
    client.memory_cleanup().expect("no stream records a graph");

    assert_eq!(adaptive(&client).1, 0, "the outdated pool is gone");
    let bytes = client.read_one(kept).unwrap();
    assert_eq!(bytes.len(), KEPT_SIZE, "the read-back ran");
    assert_eq!(
        &bytes[..],
        &pattern[..],
        "the bytes moved with the allocation"
    );
    drop(large);
}

/// An explicit cleanup sizes the pages to the largest allocation still alive:
/// what a peak left on its pages moves onto pages its own size, bytes
/// included, and the peak's pages go back.
pub fn an_explicit_cleanup_fits_the_pages_to_what_is_alive<R: Runtime>() {
    let client = R::client(&Default::default());
    client.memory_cleanup().expect("no stream records a graph");

    let (page_size, _) = adaptive(&client);
    let peak = client.empty(page_size as usize + 64 * MIB);
    let (peak_page_size, _) = adaptive(&client);
    // Carved after the peak, on the peak's page.
    let pattern = pattern(KEPT_SIZE);
    let kept = client.create_from_slice(&pattern);

    drop(peak);
    client.memory_cleanup().expect("no stream records a graph");

    let (fitted, outdated) = adaptive(&client);
    assert!(
        fitted < peak_page_size,
        "pages of {fitted} bytes, the peak's were {peak_page_size}"
    );
    assert!(fitted >= KEPT_SIZE as u64, "pages of {fitted} bytes");
    assert_eq!(outdated, 0, "the peak's pool is gone");
    let bytes = client.read_one(kept).unwrap();
    assert_eq!(
        &bytes[..],
        &pattern[..],
        "the bytes moved with the allocation"
    );
}

/// On a runtime whose read-backs point into the memory they read, a held
/// read-back keeps its allocation where it is: a cleanup leaves its page
/// outdated rather than freeing the bytes the read-back points at.
pub fn a_held_read_back_keeps_its_allocation_in_place<R: Runtime>() {
    let client = R::client(&Default::default());
    client.memory_cleanup().expect("no stream records a graph");

    let pattern = pattern(KEPT_SIZE);
    let kept = client.create_from_slice(&pattern);
    let read = client.read_one(kept.clone()).unwrap();
    let (page_size, _) = adaptive(&client);
    // `large` stays alive, so the cleanup keeps pages its size; `room`
    // leaves one free that `kept` could move into.
    let large = client.empty(page_size as usize + MIB);
    drop(client.empty(page_size as usize + MIB));

    client.memory_cleanup().expect("no stream records a graph");
    assert_eq!(
        adaptive(&client).1,
        1,
        "the read-back's page stays where it is"
    );
    assert_eq!(
        &read[..],
        &pattern[..],
        "the read-back still reads the bytes"
    );

    drop(read);
    // That cleanup gave the empty current page back, and an explicit
    // relocation only moves into room already held: take a current page
    // again, and leave it free for `kept`.
    drop(client.empty(KEPT_SIZE));
    client.memory_cleanup().expect("no stream records a graph");
    assert_eq!(
        adaptive(&client).1,
        0,
        "once the read-back goes, the allocation moves"
    );
    let bytes = client.read_one(kept).unwrap();
    assert_eq!(&bytes[..], &pattern[..], "the bytes moved with it");
    drop(large);
}

fn pattern(size: usize) -> Vec<u8> {
    (0..size).map(|i| (i % 251) as u8).collect()
}

/// The size the adaptive memory carves pages at, and how many pages its
/// outdated pools still hold.
fn adaptive(client: &Client) -> (u64, u64) {
    client
        .memory_report(MemoryScope::CurrentStream)
        .streams
        .iter()
        .flat_map(|stream| stream.pools.dynamic.iter())
        .find_map(|pool| match pool.kind {
            MemoryPoolKind::Adaptive {
                page_size,
                outdated_pages,
            } => Some((page_size, outdated_pages)),
            _ => None,
        })
        .expect("the default memory has an adaptive pool")
}
