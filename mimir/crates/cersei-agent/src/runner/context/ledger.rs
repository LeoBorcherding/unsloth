use std::{
    collections::{HashMap, HashSet},
    path::Path,
};

#[cfg(test)]
use cersei_tools::ToolResult;
use cersei_tools::{FileChangeProfile, RetrievalProfile, ToolOutputProfile};
use cersei_types::{Message, ToolResultMessage};

use super::visibility::{
    TRANSCRIPT_GROUP_ID_DETAILS_KEY, context_visibility_from_details, sha256_hex,
    tool_result_content_text, unsectioned_anchor_words, visible_anchor_words_by_path,
    visible_anchor_words_for_file_change,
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

#[derive(Debug, Clone, Default)]
pub(in crate::runner) struct ContextLedger {
    pub(super) visible_anchored_reads: Vec<VisibleAnchoredRead>,
    allowed_anchor_words: HashMap<String, HashSet<String>>,
}

impl ContextLedger {
    pub(in crate::runner) fn from_messages(messages: &[Message], working_dir: &Path) -> Self {
        let mut ledger = Self::default();
        ledger.replace_from_messages(messages, working_dir);
        ledger
    }

    pub(in crate::runner) fn replace_from_messages(
        &mut self,
        messages: &[Message],
        working_dir: &Path,
    ) {
        self.visible_anchored_reads.clear();
        self.allowed_anchor_words.clear();

        let mut round = Vec::new();
        let mut round_id = None;
        for message in messages {
            let Some(result) = message.as_tool_result() else {
                if !round.is_empty() {
                    self.ingest_visible_tool_result_messages(&round, working_dir);
                    round.clear();
                    round_id = None;
                }
                continue;
            };
            let result_round_id = result
                .details
                .get(TRANSCRIPT_GROUP_ID_DETAILS_KEY)
                .and_then(serde_json::Value::as_str);
            if !round.is_empty() && (result_round_id.is_none() || result_round_id != round_id) {
                self.ingest_visible_tool_result_messages(&round, working_dir);
                round.clear();
            }
            round_id = result_round_id;
            round.push(result);
        }
        if !round.is_empty() {
            self.ingest_visible_tool_result_messages(&round, working_dir);
        }
    }

    pub(in crate::runner) fn replace_with(&mut self, ledger: Self) {
        *self = ledger;
    }

    #[cfg(test)]
    pub(in crate::runner) fn ingest_visible_tool_result(
        &mut self,
        tool_call_id: &str,
        tool_name: &str,
        result: &ToolResult,
        visible_content: &str,
        working_dir: &Path,
    ) {
        if result.is_error {
            return;
        }
        if let ToolOutputProfile::FileChange(profile) = &result.output_profile {
            for file in &profile.files {
                self.remove_path(&file.path, working_dir);
            }
        }
        let reads = visible_anchor_reads(
            tool_call_id,
            tool_name,
            &result.output_profile,
            visible_content,
            None,
        );
        self.ingest_reads(reads, working_dir, true);
    }

    pub(in crate::runner) fn ingest_visible_tool_result_round(
        &mut self,
        results: &[Message],
        working_dir: &Path,
    ) {
        let results = results
            .iter()
            .filter_map(Message::as_tool_result)
            .collect::<Vec<_>>();
        self.ingest_visible_tool_result_messages(&results, working_dir);
    }

    fn ingest_visible_tool_result_messages(
        &mut self,
        results: &[&ToolResultMessage],
        working_dir: &Path,
    ) {
        let changed_paths = results
            .iter()
            .copied()
            .filter(|result| !result.is_error)
            .filter_map(|result| ToolOutputProfile::from_details(&result.details))
            .filter_map(|profile| match profile {
                ToolOutputProfile::FileChange(profile) => Some(profile),
                ToolOutputProfile::Generic
                | ToolOutputProfile::FileRead(_)
                | ToolOutputProfile::Retrieval(_) => None,
            })
            .flat_map(|profile| profile.files)
            .map(|file| normalized_path(&file.path, working_dir))
            .collect::<HashSet<_>>();

        for result in results.iter().copied().filter(|result| !result.is_error) {
            let Some(profile) = ToolOutputProfile::from_details(&result.details) else {
                continue;
            };
            let is_file_change = matches!(&profile, ToolOutputProfile::FileChange(_));
            if let ToolOutputProfile::FileChange(profile) = &profile {
                for file in &profile.files {
                    self.remove_path(&file.path, working_dir);
                }
            }
            let content = tool_result_content_text(&result.content);
            let reads = visible_anchor_reads(
                &result.tool_call_id,
                &result.tool_name,
                &profile,
                &content,
                Some(result),
            )
            .into_iter()
            .filter(|read| {
                is_file_change || !changed_paths.contains(&normalized_path(&read.path, working_dir))
            })
            .collect();
            self.ingest_reads(reads, working_dir, true);
        }
    }

    #[cfg(test)]

    pub(in crate::runner) fn allowed_anchor_words(
        &self,
        path: &str,
        working_dir: &Path,
    ) -> Option<&HashSet<String>> {
        self.allowed_anchor_words
            .get(&normalized_path(path, working_dir))
    }
    fn remove_path(&mut self, path: &str, working_dir: &Path) {
        let key = normalized_path(path, working_dir);
        self.allowed_anchor_words.remove(&key);
        self.visible_anchored_reads
            .retain(|read| normalized_path(&read.path, working_dir) != key);
    }

    fn ingest_reads(&mut self, reads: Vec<VisibleAnchoredRead>, working_dir: &Path, newest: bool) {
        for read in reads {
            let key = normalized_path(&read.path, working_dir);
            if self.allowed_anchor_words.contains_key(&key) {
                if newest {
                    self.visible_anchored_reads
                        .retain(|existing| normalized_path(&existing.path, working_dir) != key);
                    self.allowed_anchor_words.remove(&key);
                } else {
                    continue;
                }
            }
            self.allowed_anchor_words
                .insert(key, read.anchor_words.clone());
            if newest {
                self.visible_anchored_reads.insert(0, read);
            } else {
                self.visible_anchored_reads.push(read);
            }
        }
        self.visible_anchored_reads
            .truncate(PROTECTED_ANCHORED_PATHS);
        if self.allowed_anchor_words.len() > self.visible_anchored_reads.len() {
            self.rebuild_allowed_anchor_words(working_dir);
        }
    }

    fn rebuild_allowed_anchor_words(&mut self, working_dir: &Path) {
        self.allowed_anchor_words.clear();
        for read in &self.visible_anchored_reads {
            self.allowed_anchor_words
                .entry(normalized_path(&read.path, working_dir))
                .or_insert_with(|| read.anchor_words.clone());
        }
    }
}

pub(in crate::runner) fn normalized_path(path: &str, working_dir: &Path) -> String {
    let resolved = cersei_tools::tool_primitives::fs::resolve_path(path, working_dir);
    let canonical = resolved.canonicalize().unwrap_or(resolved);
    canonical.to_string_lossy().replace('\\', "/")
}

fn visible_anchor_reads(
    tool_call_id: &str,
    tool_name: &str,
    profile: &ToolOutputProfile,
    content: &str,
    framed_result: Option<&ToolResultMessage>,
) -> Vec<VisibleAnchoredRead> {
    match profile {
        ToolOutputProfile::FileRead(profile)
            if tool_name == cersei_tools::tool_names::READ_FILE =>
        {
            visible_anchor_reads_from_file_read(
                tool_call_id,
                profile,
                content,
                framed_result.and_then(|result| context_visibility_from_details(&result.details)),
            )
        }
        ToolOutputProfile::FileChange(profile)
            if tool_name == cersei_tools::tool_names::EDIT_FILE =>
        {
            visible_anchor_reads_from_file_change(tool_call_id, profile, content)
        }
        ToolOutputProfile::Retrieval(profile) if tool_name == cersei_tools::tool_names::GREP => {
            visible_anchor_reads_from_retrieval(tool_call_id, profile, content)
        }
        ToolOutputProfile::Generic
        | ToolOutputProfile::Retrieval(_)
        | ToolOutputProfile::FileRead(_)
        | ToolOutputProfile::FileChange(_) => Vec::new(),
    }
}

fn visible_anchor_reads_from_file_read(
    tool_call_id: &str,
    profile: &cersei_tools::FileReadProfile,
    content: &str,
    visibility: Option<super::visibility::ContextVisibility>,
) -> Vec<VisibleAnchoredRead> {
    if visibility.is_none() && !model_visible_read_matches_profile(profile, content) {
        return Vec::new();
    }
    let spans = visibility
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
    let anchor_words_by_path = visible_anchor_words_by_path(content);
    let visible_fingerprint = sha256_hex(content.as_bytes());
    spans
        .iter()
        .filter(|span| span.anchors_available)
        .filter_map(|span| {
            let anchor_words = anchor_words_by_path
                .get(&span.path)
                .cloned()
                .or_else(|| (spans.len() == 1).then(|| unsectioned_anchor_words(content)))?;
            if anchor_words.is_empty() {
                return None;
            }
            Some(VisibleAnchoredRead {
                path: span.path.clone(),
                tool_call_id: tool_call_id.to_string(),
                content_fingerprint: profile.content_fingerprint.clone(),
                visible_fingerprint: visible_fingerprint.clone(),
                anchor_words,
            })
        })
        .collect()
}

fn visible_anchor_reads_from_file_change(
    tool_call_id: &str,
    profile: &FileChangeProfile,
    content: &str,
) -> Vec<VisibleAnchoredRead> {
    let visible_fingerprint = sha256_hex(content.as_bytes());
    visible_anchor_words_for_file_change(profile, content)
        .into_iter()
        .filter(|(_path, anchor_words)| !anchor_words.is_empty())
        .map(|(path, anchor_words)| VisibleAnchoredRead {
            path,
            tool_call_id: tool_call_id.to_string(),
            content_fingerprint: visible_fingerprint.clone(),
            visible_fingerprint: visible_fingerprint.clone(),
            anchor_words,
        })
        .collect()
}

fn visible_anchor_reads_from_retrieval(
    tool_call_id: &str,
    profile: &RetrievalProfile,
    content: &str,
) -> Vec<VisibleAnchoredRead> {
    let visible_fingerprint = sha256_hex(content.as_bytes());
    let anchor_words_by_path = visible_anchor_words_by_path(content);
    let mut seen_paths = HashSet::new();
    profile
        .anchors
        .iter()
        .filter_map(|anchor| anchor.read_path.as_deref())
        .filter_map(|path| {
            if !seen_paths.insert(path) {
                return None;
            }
            let anchor_words = anchor_words_by_path.get(path)?.clone();
            if anchor_words.is_empty() {
                return None;
            }
            Some(VisibleAnchoredRead {
                path: path.to_string(),
                tool_call_id: tool_call_id.to_string(),
                content_fingerprint: visible_fingerprint.clone(),
                visible_fingerprint: visible_fingerprint.clone(),
                anchor_words,
            })
        })
        .collect()
}

pub(super) fn model_visible_read_matches_profile(
    profile: &cersei_tools::FileReadProfile,
    visible_content: &str,
) -> bool {
    profile.includes_anchors()
        && profile.content_fingerprint == sha256_hex(visible_content.as_bytes())
}
