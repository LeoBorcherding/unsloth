use std::collections::HashSet;

use cersei_tools::{FileChangeProfile, RetrievalProfile, ToolOutputProfile};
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
    pub(super) visible_anchored_reads: Vec<VisibleAnchoredRead>,
}

impl ContextLedger {
    pub(super) fn from_messages(messages: &[Message]) -> Self {
        let mut visible_anchored_reads = Vec::new();
        let mut seen_paths = HashSet::new();

        for message in messages.iter().rev() {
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
                    visible_anchored_reads.push(read);
                    if visible_anchored_reads.len() >= PROTECTED_ANCHORED_PATHS {
                        break;
                    }
                }
            }
        }

        Self {
            visible_anchored_reads,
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
        Some(ToolOutputProfile::Retrieval(profile))
            if result.tool_name == cersei_tools::tool_names::GREP =>
        {
            visible_anchor_reads_from_retrieval(result, &profile)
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
    let Some(ToolOutputProfile::FileRead(profile)) =
        ToolOutputProfile::from_details(&result.details)
    else {
        return Vec::new();
    };
    let spans = context_visibility_from_details(&result.details)
        .map(|visibility| visibility.source_spans)
        .filter(|spans| !spans.is_empty())
        .unwrap_or_else(|| {
            profile
                .files
                .iter()
                .map(|file| super::visibility::VisibleSourceSpan {
                    path: file.path.clone(),
                    start_line: file.start_line,
                    end_line: file.end_line,
                    anchors_available: file.include_anchors,
                    content_fingerprint: file.content_fingerprint.clone(),
                })
                .collect()
        });
    let anchor_words_by_path =
        visible_anchor_words_by_path(&tool_result_content_text(&result.content));
    spans
        .iter()
        .filter(|span| span.anchors_available)
        .filter_map(|span| {
            let anchor_words = anchor_words_by_path.get(&span.path).cloned().or_else(|| {
                (spans.len() == 1)
                    .then(|| unsectioned_anchor_words(&tool_result_content_text(&result.content)))
            })?;
            if anchor_words.is_empty() {
                return None;
            }
            Some(VisibleAnchoredRead {
                path: span.path.clone(),
                tool_call_id: result.tool_call_id.clone(),
                content_fingerprint: profile.content_fingerprint.clone(),
                visible_fingerprint: sha256_hex(
                    tool_result_content_text(&result.content).as_bytes(),
                ),
                anchor_words,
            })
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

fn visible_anchor_reads_from_retrieval(
    result: &cersei_types::ToolResultMessage,
    profile: &RetrievalProfile,
) -> Vec<VisibleAnchoredRead> {
    let content = tool_result_content_text(&result.content);
    let visible_fingerprint = sha256_hex(content.as_bytes());
    let anchor_words_by_path = visible_anchor_words_by_path(&content);
    let mut seen_paths = HashSet::new();
    profile
        .anchors
        .iter()
        .filter_map(|anchor| anchor.read_path.as_deref())
        .filter_map(|path| {
            if !seen_paths.insert(path.to_string()) {
                return None;
            }
            let anchor_words = anchor_words_by_path.get(path)?.clone();
            if anchor_words.is_empty() {
                return None;
            }
            Some(VisibleAnchoredRead {
                path: path.to_string(),
                tool_call_id: result.tool_call_id.clone(),
                content_fingerprint: visible_fingerprint.clone(),
                visible_fingerprint: visible_fingerprint.clone(),
                anchor_words,
            })
        })
        .collect()
}
