//! Markdown-backed long-term memory for Mimir.
//!
//! Markdown files are the durable source of truth. Runtime indexes and prompt
//! snapshots are derived from those files and can be rebuilt at any time.

const MAX_MEMORY_VALUE_BYTES: usize = 1_000;
const MAX_DAILY_ENTRY_BYTES: usize = 16 * 1024;

// Keep recent context for direct reads/search while preventing unbounded daily log growth.
const DAILY_LOG_RETENTION_DAYS: i64 = 3;
const MAX_SEARCH_LIMIT: usize = 50;

mod markdown;
mod retrieval;
mod store;
#[cfg(test)]
mod tests;
mod types;
mod util;
mod validation;
mod writes;

pub use store::MimirMemory;
pub use types::{
    DailyLogRequest, MemoryOrigin, MemoryRetrievalHit, MemoryScope, MemoryStats,
    MemoryWriteOutcome, MemoryWriteRequest, ProjectIdentity,
};
