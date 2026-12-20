/// Whether throughput measurements are cached, and whether they are taken at all.
#[derive(Default, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct ThroughputConfig {
    /// Whether measured values are kept off disk, neither read from nor stored to it. How long a
    /// value is kept in memory is [`ThroughputCache`](crate::throughput::ThroughputCache)'s to say.
    #[serde(default)]
    pub disable_cache: bool,
    /// Whether no probe runs, so a throughput is known only where the cache holds it. A test
    /// turns them off: its result depends on no timing, and a probe takes seconds.
    #[serde(default)]
    pub disable_probes: bool,
    /// The most device memory, in bytes, one memory probe holds at once, its buffers together.
    ///
    /// `None` leaves it to the probe: a gigabyte for each buffer it touches, two for a copy,
    /// or half the device's largest allocation for each where that is less. A process that
    /// must stay within a memory budget on its first run sets one: the probes then measure
    /// working sets up to half of it (a buffer holds two windows), and the plateau a tune
    /// is bounded by is read at the largest of those, so on a device whose last-level cache
    /// is a large share of the budget the bound reads high and a tune short-circuits less.
    #[serde(default)]
    pub max_probe_bytes: Option<u64>,
}
