pub(in crate::runner) mod cap;
pub(in crate::runner) mod finalize;

use crate::events::{ToolResultCompaction, ToolResultCompactionStage};

#[derive(Debug)]
pub(super) struct CompactedToolText {
    pub(super) content: String,
    pub(super) compactions: Vec<ToolResultCompaction>,
}

impl CompactedToolText {
    fn unchanged(content: &str) -> Self {
        Self {
            content: content.to_string(),
            compactions: Vec::new(),
        }
    }

    fn compacted(
        stage: ToolResultCompactionStage,
        tool_call_id: &str,
        tool_name: &str,
        original: &str,
        content: String,
        strategy: &'static str,
        profile_kind: &'static str,
    ) -> Self {
        let compaction = ToolResultCompaction::new(
            stage,
            tool_name,
            original.len(),
            content.len(),
            strategy,
            profile_kind,
        )
        .with_tool_call_id(tool_call_id);
        Self {
            content,
            compactions: vec![compaction],
        }
    }

    fn extend(&mut self, next: Self) {
        self.content = next.content;
        self.compactions.extend(next.compactions);
    }
}

pub(in crate::runner) fn log_tool_result_compaction(
    tool_name: &str,
    original_len: usize,
    compacted_len: usize,
    strategy: &'static str,
    profile_kind: &'static str,
) {
    tracing::debug!(
        target: "cersei_agent",
        tool = tool_name,
        original_len,
        compacted_len,
        strategy,
        profile_kind,
        "tool result compacted"
    );
}
