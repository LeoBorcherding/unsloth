use std::collections::{HashMap, HashSet};

use cersei_tools::{FileChangeProfile, ToolOutputProfile};
use cersei_types::{ContentBlock, Message, ToolResultContent};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::source_visibility::{full_source_visibility, preview_source_visibility};

pub(super) const CONTEXT_VISIBILITY_DETAILS_KEY: &str = "context_visibility";
pub(super) const TRANSCRIPT_GROUP_ID_DETAILS_KEY: &str = "transcript_group_id";
pub(super) const DURATION_MS_DETAILS_KEY: &str = "duration_ms";

#[derive(Debug, Clone, PartialEq, Eq)]
pub(in crate::runner) struct ContextVisibilityUpdate {
    pub(in crate::runner) tool_call_id: String,
    pub(in crate::runner) visibility: ContextVisibility,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub(in crate::runner) enum ContextVisibilityState {
    Full,
    Preview,
    Hidden,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub(in crate::runner) struct ContextVisibility {
    pub state: ContextVisibilityState,
    pub source_spans: Vec<VisibleSourceSpan>,
    pub anchors_available: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content_fingerprint: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub visible_fingerprint: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub omitted_ranges: Vec<OmittedSourceRange>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub(in crate::runner) struct VisibleSourceSpan {
    pub path: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub start_line: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub end_line: Option<u64>,
    pub anchors_available: bool,
    pub content_fingerprint: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub(in crate::runner) struct OmittedSourceRange {
    pub path: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub start_line: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub end_line: Option<u64>,
}

pub(super) fn tool_result_chars(messages: &[Message]) -> usize {
    messages
        .iter()
        .filter_map(Message::as_tool_result)
        .map(|result| tool_result_content_len(&result.content))
        .sum()
}

fn tool_result_content_len(content: &ToolResultContent) -> usize {
    match content {
        ToolResultContent::Text(text) => text.len(),
        ToolResultContent::Blocks(blocks) => blocks
            .iter()
            .map(|block| match block {
                ContentBlock::Text { text } | ContentBlock::ModelContext { text } => text.len(),
                ContentBlock::Image { .. }
                | ContentBlock::ToolCall { .. }
                | ContentBlock::Thinking { .. }
                | ContentBlock::RedactedThinking { .. }
                | ContentBlock::Document { .. }
                | ContentBlock::Unknown { .. } => 0,
            })
            .sum(),
    }
}

pub(super) fn tool_result_content_text(content: &ToolResultContent) -> String {
    match content {
        ToolResultContent::Text(text) => text.clone(),
        ToolResultContent::Blocks(blocks) => blocks
            .iter()
            .filter_map(|block| match block {
                ContentBlock::Text { text } | ContentBlock::ModelContext { text } => {
                    Some(text.as_str())
                }
                ContentBlock::Image { .. }
                | ContentBlock::ToolCall { .. }
                | ContentBlock::Thinking { .. }
                | ContentBlock::RedactedThinking { .. }
                | ContentBlock::Document { .. }
                | ContentBlock::Unknown { .. } => None,
            })
            .collect::<Vec<_>>()
            .join(""),
    }
}

pub(super) fn context_visibility_updates_from_messages(
    messages: &[Message],
) -> Vec<ContextVisibilityUpdate> {
    messages
        .iter()
        .filter_map(Message::as_tool_result)
        .filter_map(|result| {
            Some(ContextVisibilityUpdate {
                tool_call_id: result.tool_call_id.clone(),
                visibility: context_visibility_from_details(&result.details)?,
            })
        })
        .collect()
}

pub(super) fn write_context_visibility(
    details: &mut serde_json::Value,
    visibility: ContextVisibility,
) {
    write_detail(details, CONTEXT_VISIBILITY_DETAILS_KEY, visibility);
}

pub(in crate::runner) fn context_visibility_from_details(
    details: &serde_json::Value,
) -> Option<ContextVisibility> {
    serde_json::from_value(details.get(CONTEXT_VISIBILITY_DETAILS_KEY)?.clone()).ok()
}

pub(in crate::runner) fn write_canonical_tool_metadata(
    details: &mut serde_json::Value,
    duration_ms: u64,
    transcript_group_id: &str,
) {
    write_detail(details, DURATION_MS_DETAILS_KEY, duration_ms);
    write_detail(
        details,
        TRANSCRIPT_GROUP_ID_DETAILS_KEY,
        transcript_group_id.to_string(),
    );
}

pub(in crate::runner) fn write_context_visibility_for_result(
    details: &mut serde_json::Value,
    visible_content: &str,
) {
    let visibility = match ToolOutputProfile::from_details(details) {
        Some(ToolOutputProfile::FileRead(profile)) => {
            if sha256_hex(visible_content.as_bytes()) == profile.content_fingerprint {
                full_source_visibility(&profile, visible_content)
            } else {
                preview_source_visibility(&profile, visible_content)
            }
        }
        Some(ToolOutputProfile::FileChange(profile)) => {
            file_change_context_visibility(&profile, visible_content)
        }
        Some(ToolOutputProfile::Retrieval(_) | ToolOutputProfile::Generic) | None => {
            hidden_context_visibility(visible_content)
        }
    };
    write_context_visibility(details, visibility);
}

fn file_change_context_visibility(
    profile: &FileChangeProfile,
    visible_content: &str,
) -> ContextVisibility {
    let anchor_words_by_path = visible_anchor_words_for_file_change(profile, visible_content);
    let visible_fingerprint = sha256_hex(visible_content.as_bytes());
    let source_spans = profile
        .files
        .iter()
        .filter(|file| {
            anchor_words_by_path
                .get(&file.path)
                .is_some_and(|words| !words.is_empty())
        })
        .map(|file| VisibleSourceSpan {
            path: file.path.clone(),
            start_line: None,
            end_line: None,
            anchors_available: true,
            content_fingerprint: visible_fingerprint.clone(),
        })
        .collect::<Vec<_>>();
    let anchors_available = !source_spans.is_empty();
    ContextVisibility {
        state: if anchors_available {
            ContextVisibilityState::Full
        } else {
            ContextVisibilityState::Hidden
        },
        source_spans,
        anchors_available,
        content_fingerprint: Some(visible_fingerprint.clone()),
        visible_fingerprint: Some(visible_fingerprint),
        omitted_ranges: Vec::new(),
    }
}

fn hidden_context_visibility(visible_content: &str) -> ContextVisibility {
    ContextVisibility {
        state: ContextVisibilityState::Hidden,
        source_spans: Vec::new(),
        anchors_available: false,
        content_fingerprint: None,
        visible_fingerprint: Some(sha256_hex(visible_content.as_bytes())),
        omitted_ranges: Vec::new(),
    }
}

pub(in crate::runner) fn visible_anchor_words_by_path(
    content: &str,
) -> HashMap<String, HashSet<String>> {
    let mut anchors = HashMap::<String, HashSet<String>>::new();
    let mut current_path = None::<String>;
    for line in content.lines() {
        if let Some(path) = file_section_path(line) {
            current_path = Some(path.to_string());
            continue;
        }
        let Some(path) = current_path.as_ref() else {
            continue;
        };
        let Ok(parsed) = cersei_tools::line_anchors::parse_raw_anchor(line) else {
            continue;
        };
        anchors.entry(path.clone()).or_default().insert(parsed.word);
    }
    anchors
}

pub(super) fn file_section_path(line: &str) -> Option<&str> {
    line.strip_prefix("--- ")?.strip_suffix(" ---")
}

pub(super) fn unsectioned_anchor_words(content: &str) -> HashSet<String> {
    content
        .lines()
        .filter_map(|line| cersei_tools::line_anchors::parse_raw_anchor(line).ok())
        .map(|parsed| parsed.word)
        .collect()
}

pub(in crate::runner) fn visible_anchor_words_for_file_change(
    profile: &FileChangeProfile,
    content: &str,
) -> HashMap<String, HashSet<String>> {
    let known_paths = profile
        .files
        .iter()
        .map(|file| file.path.as_str())
        .collect::<HashSet<_>>();
    let mut anchors = HashMap::<String, HashSet<String>>::new();
    let mut current_path = None::<String>;
    let mut in_text_block = false;
    for line in content.lines() {
        if known_paths.contains(line) {
            current_path = Some(line.to_string());
            in_text_block = false;
            continue;
        }
        if current_path.is_some() && line.trim() == "```text" {
            in_text_block = true;
            continue;
        }
        if in_text_block && line.trim() == "```" {
            current_path = None;
            in_text_block = false;
            continue;
        }
        if !in_text_block {
            continue;
        }
        let Some(path) = current_path.as_ref() else {
            continue;
        };
        let Ok(parsed) = cersei_tools::line_anchors::parse_raw_anchor(line) else {
            continue;
        };
        anchors.entry(path.clone()).or_default().insert(parsed.word);
    }
    anchors
}

fn write_detail<T: Serialize>(details: &mut serde_json::Value, key: &str, value: T) {
    if !details.is_object() {
        *details = serde_json::json!({});
    }
    if let Some(map) = details.as_object_mut()
        && let Ok(value) = serde_json::to_value(value)
    {
        map.insert(key.to_string(), value);
    }
}

pub(super) fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    let digest = hasher.finalize();
    let mut output = String::with_capacity(digest.len() * 2);
    for byte in digest {
        use std::fmt::Write as _;
        let _ = write!(output, "{byte:02x}");
    }
    output
}
