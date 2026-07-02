//! SQLite-backed long-term memory for Mimir.
//!
//! The store owns durable facts, lessons, tombstones, and the consolidation
//! queue used by the Mimir runtime.

use std::time::Duration;

const DB_FILE_NAME: &str = "mimir-memory.sqlite3";
const RENDERER_VERSION: i64 = 1;
const SNAPSHOT_CAP_BYTES: usize = 8 * 1024;
const SNAPSHOT_ITEM_LIMIT: usize = 96;
const CONSOLIDATION_CONTEXT_ITEM_LIMIT: usize = 24;
const CONSOLIDATION_CONTEXT_CAP_BYTES: usize = 2 * 1024;
const MAX_FACT_VALUE_BYTES: usize = 1_000;
const MAX_LESSON_BYTES: usize = 800;
const MAX_SEARCH_LIMIT: usize = 50;

const STALE_RUNNING_CONSOLIDATION: Duration = Duration::from_secs(10 * 60);

mod consolidation;
mod extraction;
mod persistence;
mod schema;
mod search;
mod snapshot;
mod store;
#[cfg(test)]
mod tests;
mod types;
mod util;
mod validation;
mod writes;

pub use extraction::{consolidation_system_prompt, parse_consolidation_extraction};
pub use store::MimirMemory;
pub use types::{
    ConsolidationExtraction, ConsolidationJobInput, ConsolidationJobRecord, ConsolidationSource,
    ExtractedFact, ExtractedLesson, ForgetMemory, MemoryFact, MemoryLesson, MemoryOrigin,
    MemoryScope, MemorySearchHit, MemorySearchKind, MemorySnapshot, MemoryStats,
    MemoryWriteOutcome, PendingConsolidationJob, ProjectIdentity, RememberFact, SnapshotRequest,
};
