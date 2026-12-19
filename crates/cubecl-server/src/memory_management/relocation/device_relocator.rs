//! A relocation as a server runs it: across every stream, since any of them
//! may use the memory that moves.

use super::{RelocationNeed, RelocationReason, RelocationScope};
use crate::server::ServerError;

/// Runs a relocation of one stream's memory, or every stream's, when a
/// relocation is wanted: nothing moves while a graph records, since the pages
/// it touches keep their addresses until it seals. Waiting for every stream's
/// work before a byte moves is the copier's, which the runtime builds from
/// what knows its device.
///
/// A runtime supplies each step. When they run lives here, once.
pub trait DeviceRelocator {
    /// Whether the memory of `scope` wants a relocation, resolved against the
    /// bytes every stream's memory holds from the device.
    ///
    /// # Guarantees
    ///
    /// [`RelocationNeed::Recording`] whenever a stream records a graph,
    /// whatever the memory holds.
    fn relocation_need(&mut self, scope: RelocationScope) -> RelocationNeed;

    /// Move what the memory of `scope` holds on outdated pages, for `reason`.
    /// An explicit one first sizes the pages to the largest allocation still
    /// alive, which may outdate the current pages.
    ///
    /// # Guarantees
    ///
    /// - Moves nothing while a stream records a graph.
    /// - Copies with a copier that waits for every stream's work before its
    ///   first copy.
    fn relocate_memory(&mut self, scope: RelocationScope, reason: RelocationReason);

    /// Give back every page the relocating stream's memory holds and nothing
    /// needs.
    fn cleanup_memory(&mut self);

    /// Refuse while any stream records a graph: the pages a recording
    /// touches keep their addresses until it seals, and nothing may wait on
    /// the device under it.
    ///
    /// What [`reclaim`](Self::reclaim) checks first, for a caller with work of
    /// its own to refuse before it.
    ///
    /// # Errors
    ///
    /// [`ServerError`] naming the recording when a stream records.
    fn refuse_while_recording(&mut self) -> Result<(), ServerError> {
        match self.relocation_need(RelocationScope::Stream) {
            RelocationNeed::Recording => Err(ServerError::graph_state(
                "memory_cleanup: a stream is recording a graph, whose pages keep their addresses \
                 until it seals",
            )),
            _ => Ok(()),
        }
    }

    /// Give back everything the relocating stream's memory holds and nothing
    /// needs: the pages are sized to the largest allocation still alive, what
    /// larger or outdated pages still hold moves onto them, then every page
    /// left empty goes back.
    ///
    /// The relocation runs even with nothing outdated: sizing the pages is
    /// what outdates pages a past peak grew. It moves nothing when the pages
    /// already fit what is alive.
    ///
    /// # Guarantees
    ///
    /// Moves nothing while a stream records a graph.
    ///
    /// # Errors
    ///
    /// Refused while any stream records a graph, see
    /// [`refuse_while_recording`](Self::refuse_while_recording).
    fn reclaim(&mut self) -> Result<(), ServerError> {
        self.refuse_while_recording()?;
        self.relocate_memory(RelocationScope::Stream, RelocationReason::Explicit);
        self.cleanup_memory();
        Ok(())
    }

    /// Relocate the relocating stream's memory when it asks for it: while
    /// the device still has a page to spare, or before the pools run out of
    /// page sizes.
    ///
    /// # Guarantees
    ///
    /// Moves nothing while a stream records a graph.
    fn relocate_when_wanted(&mut self) {
        if let RelocationNeed::Wanted(reason) = self.relocation_need(RelocationScope::Stream) {
            self.relocate_memory(RelocationScope::Stream, reason);
        }
    }

    /// Relocate the relocating stream's memory for `reason`, unless a graph
    /// records or nothing is outdated.
    ///
    /// # Guarantees
    ///
    /// Moves nothing while a stream records a graph.
    fn relocate(&mut self, reason: RelocationReason) {
        self.relocate_outdated(RelocationScope::Stream, reason);
    }

    /// Relocate every stream's memory for `reason`, unless a graph records.
    /// Nothing outdated anywhere, it runs anyway when the reason
    /// [fits the pages](RelocationReason::fits_pages), which is what outdates
    /// the ones a past peak grew; otherwise it has nothing to move.
    ///
    /// What a capture does before its warmup: a recording may touch memory
    /// any stream owns, and every page it touches is guarded for the graph's
    /// life, where no relocation can empty it.
    ///
    /// # Guarantees
    ///
    /// Moves nothing while a stream records a graph.
    fn relocate_device(&mut self, reason: RelocationReason) {
        let need = self.relocation_need(RelocationScope::Device);
        if need != RelocationNeed::Recording && (reason.fits_pages() || need.has_outdated()) {
            self.relocate_memory(RelocationScope::Device, reason);
        }
    }

    /// Relocate the memory of `scope` for `reason`, unless a graph records or
    /// nothing is outdated there.
    fn relocate_outdated(&mut self, scope: RelocationScope, reason: RelocationReason) {
        if self.relocation_need(scope).has_outdated() {
            self.relocate_memory(scope, reason);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec::Vec;

    /// A device whose memory needs `need`, recording each step it is asked
    /// for.
    struct RecordingDeviceRelocator {
        need: RelocationNeed,
        steps: Vec<&'static str>,
    }

    impl DeviceRelocator for RecordingDeviceRelocator {
        fn relocation_need(&mut self, _scope: RelocationScope) -> RelocationNeed {
            self.need
        }

        fn relocate_memory(&mut self, _scope: RelocationScope, _reason: RelocationReason) {
            self.steps.push("relocate");
        }

        fn cleanup_memory(&mut self) {
            self.steps.push("cleanup");
        }
    }

    fn device(need: RelocationNeed) -> RecordingDeviceRelocator {
        RecordingDeviceRelocator {
            need,
            steps: Vec::new(),
        }
    }

    #[test]
    fn a_reclaim_is_refused_while_a_stream_records() {
        let mut device = device(RelocationNeed::Recording);

        assert!(device.reclaim().is_err());
        assert!(device.steps.is_empty());
    }

    #[test]
    fn a_reclaim_moves_what_is_outdated_then_cleans_up() {
        let mut device = device(RelocationNeed::Settled);

        device.reclaim().expect("nothing should record");

        assert_eq!(device.steps, ["relocate", "cleanup"]);
    }

    /// Nothing outdated yet, the relocation still runs: sizing the pages to
    /// what is alive is what outdates the ones a past peak grew.
    #[test]
    fn a_reclaim_with_nothing_outdated_still_fits_the_pages() {
        let mut device = device(RelocationNeed::Nothing);

        device.reclaim().expect("nothing should record");

        assert_eq!(device.steps, ["relocate", "cleanup"]);
    }

    #[test]
    fn a_settled_relocation_does_not_run_unasked() {
        let mut settled = device(RelocationNeed::Settled);

        settled.relocate_when_wanted();

        assert!(settled.steps.is_empty());
    }

    #[test]
    fn a_wanted_relocation_runs_unasked() {
        let mut wanted = device(RelocationNeed::Wanted(RelocationReason::ArenaFull));

        wanted.relocate_when_wanted();

        assert_eq!(wanted.steps, ["relocate"]);
    }

    #[test]
    fn a_device_relocation_waits_for_a_recording() {
        let mut recording = device(RelocationNeed::Recording);

        recording.relocate_device(RelocationReason::Capture);

        assert!(recording.steps.is_empty());
    }

    #[test]
    fn a_device_relocation_runs_with_something_outdated() {
        let mut settled = device(RelocationNeed::Settled);

        settled.relocate_device(RelocationReason::Capture);

        assert_eq!(settled.steps, ["relocate"]);
    }

    /// Nothing outdated, a capture's relocation still runs: it sizes the
    /// pages its graph will guard to what is alive.
    #[test]
    fn a_capture_relocation_with_nothing_outdated_still_fits_the_pages() {
        let mut fitting = device(RelocationNeed::Nothing);

        fitting.relocate_device(RelocationReason::Capture);

        assert_eq!(fitting.steps, ["relocate"]);
    }

    #[test]
    fn a_device_relocation_for_pressure_with_nothing_outdated_does_not_run() {
        let mut nothing = device(RelocationNeed::Nothing);

        nothing.relocate_device(RelocationReason::MemoryPressure);

        assert!(nothing.steps.is_empty());
    }
}
