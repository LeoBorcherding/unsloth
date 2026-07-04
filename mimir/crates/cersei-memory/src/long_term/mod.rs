//! Markdown-backed long-term memory for Mimir.
//!
//! Markdown files are the durable source of truth. Queue state and retrieval
//! indexes are derived runtime data owned by Mimir.

use std::time::Duration;

const MAX_MEMORY_VALUE_BYTES: usize = 1_000;
const MAX_SEARCH_LIMIT: usize = 50;
const DEFAULT_SEARCH_LIMIT: usize = 8;

const STALE_RUNNING_SUMMARY: Duration = Duration::from_mins(10);

mod markdown;
mod retrieval;
mod state;
mod store;
mod summaries;
mod summary_prompt;
#[cfg(test)]
mod tests;
mod types;
mod util;
mod validation;
mod writes;

pub use store::MimirMemory;
pub use summary_prompt::summary_system_prompt;
pub use types::{
    ForgetMemory, MemoryOrigin, MemoryRetrievalHit, MemoryScope, MemoryStats, MemoryWriteOutcome,
    MemoryWriteRequest, PendingSummaryJob, ProjectIdentity, SummaryJobInput, SummaryJobRecord,
    SummarySource,
};
