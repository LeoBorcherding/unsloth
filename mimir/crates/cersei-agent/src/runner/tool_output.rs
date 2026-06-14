pub(in crate::runner) mod budget;
pub(in crate::runner) mod cap;

use cersei_tools::{RetrievalKind, ToolOutputProfile};

use crate::events::{ToolResultCompaction, ToolResultCompactionStage};

#[derive(Debug)]
pub(super) struct CompactedToolText {
    pub(super) content: String,
    pub(super) compaction: Option<ToolResultCompaction>,
}

impl CompactedToolText {
    fn unchanged(content: &str) -> Self {
        Self {
            content: content.to_string(),
            compaction: None,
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
        Self {
            compaction: Some(
                ToolResultCompaction::new(
                    stage,
                    tool_name,
                    original.len(),
                    content.len(),
                    strategy,
                    profile_kind,
                )
                .with_tool_call_id(tool_call_id),
            ),
            content,
        }
    }
}

fn is_source_bearing_profile(profile: &ToolOutputProfile) -> bool {
    matches!(
        profile,
        ToolOutputProfile::FileRead { .. }
            | ToolOutputProfile::Retrieval(cersei_tools::RetrievalProfile {
                kind: RetrievalKind::Source,
                ..
            })
    )
}

fn tool_output_profile(details: &serde_json::Value) -> ToolOutputProfile {
    ToolOutputProfile::from_details(details).unwrap_or_default()
}

fn log_tool_result_compaction(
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
