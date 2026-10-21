//! Process-wide resource counters for attributing memory, IO and latency.
//!
//! Each counter is a relaxed atomic its owner bumps on its own path, without
//! locks. The process host logs [`snapshot`] every minute at the
//! `mimir::resources` debug target (docs/plugin-resources.md). Values are
//! totals since process start, except the `jsonl_cached_*` gauges, which report
//! what is resident now. Readers diff two lines to get a rate.

use std::{
    fmt,
    sync::atomic::{AtomicU64, Ordering},
    time::Duration,
};

/// A relaxed process-wide counter, or a gauge when its owner also subtracts.
#[derive(Debug)]
pub struct Counter(AtomicU64);

impl Counter {
    const fn new() -> Self {
        Self(AtomicU64::new(0))
    }

    pub fn increment(&self) {
        self.add(1);
    }

    pub fn add(&self, amount: usize) {
        self.0.fetch_add(amount as u64, Ordering::Relaxed);
    }

    /// Lowers a gauge by an amount its owner added earlier.
    pub fn subtract(&self, amount: usize) {
        self.0.fetch_sub(amount as u64, Ordering::Relaxed);
    }

    /// Accumulates elapsed time in microseconds.
    pub fn add_duration(&self, duration: Duration) {
        let micros = u64::try_from(duration.as_micros()).unwrap_or(u64::MAX);
        self.0.fetch_add(micros, Ordering::Relaxed);
    }

    #[must_use]
    pub fn get(&self) -> u64 {
        self.0.load(Ordering::Relaxed)
    }
}

/// Declares each counter once: its static, its [`Snapshot`] field, and its
/// `field=value` log key, so no counter can be missing from the log line.
macro_rules! counters {
    ($($(#[doc = $doc:literal])* $name:ident => $field:ident;)*) => {
        $(
            $(#[doc = $doc])*
            pub static $name: Counter = Counter::new();
        )*

        /// Every counter's value, read one counter at a time.
        #[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
        pub struct Snapshot {
            $(
                $(#[doc = $doc])*
                pub $field: u64,
            )*
        }

        /// Reads every counter.
        #[must_use]
        pub fn snapshot() -> Snapshot {
            Snapshot {
                $($field: $name.get(),)*
            }
        }

        impl fmt::Display for Snapshot {
            fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                let fields: &[(&str, u64)] = &[$((stringify!($field), self.$field),)*];
                for (index, (key, value)) in fields.iter().enumerate() {
                    let separator = if index == 0 { "" } else { " " };
                    write!(formatter, "{separator}{key}={value}")?;
                }
                Ok(())
            }
        }
    };
}

counters! {
    /// Gauge: sessions held in JSONL session-store caches.
    JSONL_CACHED_SESSIONS => jsonl_cached_sessions;
    /// Gauge: entries held in JSONL session-store caches.
    JSONL_CACHED_ENTRIES => jsonl_cached_entries;
    /// Whole session files read and parsed into a cache.
    JSONL_FILE_LOADS => jsonl_file_loads;
    /// Bytes of session files read by those loads.
    JSONL_FILE_LOAD_BYTES => jsonl_file_load_bytes;
    /// Cached sessions discarded and reloaded because the file changed underneath.
    JSONL_RELOADS => jsonl_reloads;
    /// Session files scanned for listing metadata, revision, or projection.
    JSONL_SUMMARY_SCANS => jsonl_summary_scans;
    /// Bytes parsed by summary scans, including session discovery.
    JSONL_SUMMARY_BYTES => jsonl_summary_bytes;
    /// Model-visible projections built from an active path.
    JSONL_PROJECTIONS => jsonl_projections;
    /// Messages cloned into those projections.
    JSONL_PROJECTED_MESSAGES => jsonl_projected_messages;
    /// Public display payloads materialized from journal entries.
    JSONL_DISPLAY_ENTRIES => jsonl_display_entries;
    /// Journal entries reduced into listing summaries.
    JSONL_SUMMARY_ENTRIES => jsonl_summary_entries;
    /// Journal entries reduced into compact control state.
    JSONL_CONTROL_ENTRIES => jsonl_control_entries;
    /// Whole cached transcripts cloned for a caller.
    JSONL_TRANSCRIPT_CLONES => jsonl_transcript_clones;
    /// Entries cloned by those transcript clones.
    JSONL_TRANSCRIPT_CLONED_ENTRIES => jsonl_transcript_cloned_entries;
    /// Bytes appended to session files.
    JSONL_APPENDED_BYTES => jsonl_appended_bytes;
    /// Session file fsyncs.
    JSONL_FSYNCS => jsonl_fsyncs;
    /// Microseconds spent in session file fsyncs.
    JSONL_FSYNC_MICROS => jsonl_fsync_us;
    /// Bytes appended to usage journals.
    USAGE_JOURNAL_APPENDED_BYTES => usage_journal_appended_bytes;
    /// Usage journal fsyncs.
    USAGE_JOURNAL_FSYNCS => usage_journal_fsyncs;
    /// Microseconds spent in usage journal fsyncs.
    USAGE_JOURNAL_FSYNC_MICROS => usage_journal_fsync_us;
    /// Durable plugin-state namespace reads; each parses the whole file.
    PLUGIN_STATE_READS => plugin_state_reads;
    /// Bytes parsed by those reads.
    PLUGIN_STATE_READ_BYTES => plugin_state_read_bytes;
    /// Durable plugin-state namespace rewrites.
    PLUGIN_STATE_WRITES => plugin_state_writes;
    /// Bytes written by those rewrites.
    PLUGIN_STATE_WRITTEN_BYTES => plugin_state_written_bytes;
    /// Microseconds spent in plugin-state file and directory fsyncs.
    PLUGIN_STATE_FSYNC_MICROS => plugin_state_fsync_us;
    /// Plugin `read-entries` pages and `read-entry-chunk` reads answered.
    PLUGIN_ENTRY_READS => plugin_entry_reads;
    /// JSON bytes of the entries and chunks those reads returned.
    PLUGIN_ENTRY_READ_BYTES => plugin_entry_read_bytes;
    /// Session view items delivered into guest streams.
    PLUGIN_SESSION_EVENTS => plugin_session_events;
    /// Model response events (inference or intercepted turns) delivered into guest streams.
    PLUGIN_MODEL_EVENTS => plugin_model_events;
    /// MCP progress events delivered into guest streams.
    PLUGIN_MCP_EVENTS => plugin_mcp_events;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn snapshot_reports_counters() {
        let before = snapshot();
        JSONL_FSYNCS.increment();
        JSONL_APPENDED_BYTES.add(120);
        JSONL_CACHED_ENTRIES.add(5);
        JSONL_CACHED_ENTRIES.subtract(2);
        PLUGIN_STATE_FSYNC_MICROS.add_duration(Duration::from_millis(3));
        let after = snapshot();

        assert_eq!(after.jsonl_fsyncs - before.jsonl_fsyncs, 1);
        assert_eq!(
            after.jsonl_appended_bytes - before.jsonl_appended_bytes,
            120
        );
        assert_eq!(after.jsonl_cached_entries - before.jsonl_cached_entries, 3);
        assert_eq!(
            after.plugin_state_fsync_us - before.plugin_state_fsync_us,
            3_000
        );
        assert_eq!(after.plugin_entry_reads, before.plugin_entry_reads);
    }

    #[test]
    fn snapshot_renders_every_counter_as_a_key_value_pair() {
        let line = Snapshot {
            jsonl_cached_sessions: 8,
            jsonl_summary_bytes: 42,
            plugin_mcp_events: 2,
            ..Snapshot::default()
        }
        .to_string();

        assert!(line.starts_with("jsonl_cached_sessions=8 jsonl_cached_entries=0 "));
        assert!(line.ends_with(" plugin_mcp_events=2"));
        assert!(line.contains(" jsonl_summary_bytes=42 "));
        assert_eq!(line.split(' ').count(), 29);
        assert!(line.split(' ').all(|pair| {
            pair.split_once('=')
                .is_some_and(|(key, value)| !key.is_empty() && value.parse::<u64>().is_ok())
        }));
    }
}
