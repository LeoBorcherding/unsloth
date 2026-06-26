mod ledger;
mod manager;
mod pruning;
mod repair;
mod source_visibility;
#[cfg(test)]
mod tests;
mod tool_round;
mod visibility;

const CHARS_PER_TOKEN: u64 = 4;
const PERCENT_SCALE: u64 = 100;

pub(super) use ledger::VisibleAnchoredRead;
pub(super) use manager::{ContextFrameOutcome, ContextManager};
pub(super) use visibility::{
    ContextVisibilityState, context_visibility_from_details, visible_anchor_words_by_path,
    visible_anchor_words_for_file_change, write_canonical_tool_metadata,
    write_context_visibility_for_result,
};
