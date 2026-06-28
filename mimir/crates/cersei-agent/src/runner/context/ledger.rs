use std::collections::HashSet;

use cersei_tools::{FileChangeProfile, ToolOutputProfile, VisibleFullFileRead};
use cersei_types::Message;

use super::visibility::{
    context_visibility_from_details, sha256_hex, tool_result_content_text,
    unsectioned_anchor_words, visible_anchor_words_by_path, visible_anchor_words_for_file_change,
};

const PROTECTED_ANCHORED_PATHS: usize = 8;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(in crate::runner) struct VisibleAnchoredRead {
    pub(in crate::runner) path: String,
    pub(in crate::runner) tool_call_id: String,
    pub(in crate::runner) content_fingerprint: String,
    pub(in crate::runner) visible_fingerprint: String,
    pub(in crate::runner) anchor_words: HashSet<String>,
}

pub(super) struct ContextLedger {
    pub(super) protected_indices: HashSet<usize>,
    pub(super) visible_anchored_reads: Vec<VisibleAnchoredRead>,
    pub(super) visible_full_file_reads: Vec<VisibleFullFileRead>,
}

impl ContextLedger {
    pub(super) fn from_messages(
        messages: &[Message],
        protected_round_indices: &HashSet<usize>,
    ) -> Self {
        let mut protected_indices = protected_round_indices.clone();
        let mut visible_anchored_reads = Vec::new();
        let mut visible_full_file_reads = Vec::new();
        let mut seen_paths = HashSet::new();
        let mut seen_full_reads = HashSet::new();

        for (index, message) in messages.iter().enumerate().rev() {
            let Message::ToolResult(result) = message else {
                continue;
            };
            if result.is_error {
                continue;
            }

            if visible_anchored_reads.len() < PROTECTED_ANCHORED_PATHS {
                for read in visible_anchor_reads_from_result(result) {
                    if !seen_paths.insert(read.path.clone()) {
                        continue;
                    }
                    protected_indices.insert(index);
                    visible_anchored_reads.push(read);
                    if visible_anchored_reads.len() >= PROTECTED_ANCHORED_PATHS {
                        break;
                    }
                }
            }

            for read in visible_full_file_reads_from_result(result) {
                if seen_full_reads.insert((read.path.clone(), read.include_anchors)) {
                    visible_full_file_reads.push(read);
                }
            }
        }

        Self {
            protected_indices,
            visible_anchored_reads,
            visible_full_file_reads,
        }
    }
}

fn visible_anchor_reads_from_result(
    result: &cersei_types::ToolResultMessage,
) -> Vec<VisibleAnchoredRead> {
    match ToolOutputProfile::from_details(&result.details) {
        Some(ToolOutputProfile::FileRead(_))
            if result.tool_name == cersei_tools::tool_names::READ_FILE =>
        {
            visible_anchor_reads_from_file_read(result)
        }
        Some(ToolOutputProfile::FileChange(profile)) => {
            visible_anchor_reads_from_file_change(result, &profile)
        }
        Some(
            ToolOutputProfile::Generic
            | ToolOutputProfile::Retrieval(_)
            | ToolOutputProfile::FileRead(_),
        )
        | None => Vec::new(),
    }
}

fn visible_anchor_reads_from_file_read(
    result: &cersei_types::ToolResultMessage,
) -> Vec<VisibleAnchoredRead> {
    let Some(visibility) = context_visibility_from_details(&result.details) else {
        return Vec::new();
    };
    if !visibility.anchors_available {
        return Vec::new();
    }
    let anchor_words_by_path =
        visible_anchor_words_by_path(&tool_result_content_text(&result.content));
    visibility
        .source_spans
        .iter()
        .filter(|span| span.anchors_available)
        .filter_map(|span| {
            let anchor_words = anchor_words_by_path.get(&span.path).cloned().or_else(|| {
                (visibility.source_spans.len() == 1)
                    .then(|| unsectioned_anchor_words(&tool_result_content_text(&result.content)))
            })?;
            if anchor_words.is_empty() {
                return None;
            }
            Some(VisibleAnchoredRead {
                path: span.path.clone(),
                tool_call_id: result.tool_call_id.clone(),
                content_fingerprint: visibility
                    .content_fingerprint
                    .clone()
                    .unwrap_or_else(|| span.content_fingerprint.clone()),
                visible_fingerprint: visibility
                    .visible_fingerprint
                    .clone()
                    .unwrap_or_else(|| span.content_fingerprint.clone()),
                anchor_words,
            })
        })
        .collect()
}

fn visible_full_file_reads_from_result(
    result: &cersei_types::ToolResultMessage,
) -> Vec<VisibleFullFileRead> {
    if result.tool_name != cersei_tools::tool_names::READ_FILE {
        return Vec::new();
    }
    let Some(ToolOutputProfile::FileRead(profile)) =
        ToolOutputProfile::from_details(&result.details)
    else {
        return Vec::new();
    };
    let Some(visibility) = context_visibility_from_details(&result.details) else {
        return Vec::new();
    };
    if visibility.state != super::visibility::ContextVisibilityState::Full {
        return Vec::new();
    }

    let visible_paths = visibility
        .source_spans
        .iter()
        .map(|span| span.path.as_str())
        .collect::<HashSet<_>>();
    profile
        .files
        .iter()
        .filter(|file| {
            file.requested_start_line.is_none()
                && file.requested_end_line.is_none()
                && visible_paths.contains(file.path.as_str())
        })
        .map(|file| VisibleFullFileRead {
            path: file.path.clone(),
            include_anchors: file.include_anchors,
        })
        .collect()
}

fn visible_anchor_reads_from_file_change(
    result: &cersei_types::ToolResultMessage,
    profile: &FileChangeProfile,
) -> Vec<VisibleAnchoredRead> {
    let content = tool_result_content_text(&result.content);
    let visible_fingerprint = sha256_hex(content.as_bytes());
    visible_anchor_words_for_file_change(profile, &content)
        .into_iter()
        .filter(|(_path, anchor_words)| !anchor_words.is_empty())
        .map(|(path, anchor_words)| VisibleAnchoredRead {
            path,
            tool_call_id: result.tool_call_id.clone(),
            content_fingerprint: visible_fingerprint.clone(),
            visible_fingerprint: visible_fingerprint.clone(),
            anchor_words,
        })
        .collect()
}
