//! Tree-shaped session transcript types.

use cersei_types::{
    CerseiError, ContextCompactionReason, ContextCompactionStatus, ContextCompactionStrategy,
    ContextTokenBreakdown, Message, Result,
};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;

pub(crate) const TREE_SESSION_VERSION: u8 = 3;

/// A tree-shaped session transcript.
#[derive(Debug, Clone, Default)]
pub struct SessionTranscript {
    pub header: Option<SessionHeader>,
    pub entries: Vec<SessionEntry>,
    pub path: Option<PathBuf>,
}

impl SessionTranscript {
    /// Returns the default active leaf for this transcript.
    #[must_use]
    pub fn default_leaf_id(&self) -> Option<String> {
        self.entries
            .last()
            .map(SessionEntry::id)
            .filter(|id| !id.trim().is_empty())
            .map(ToString::to_string)
    }

    /// Returns entries on the root-to-leaf path.
    ///
    /// # Errors
    ///
    /// Returns an error if the selected leaf or one of its ancestors is absent.
    pub fn active_path_entries(&self, leaf_id: Option<&str>) -> Result<Vec<&SessionEntry>> {
        let Some(leaf_id) = leaf_id
            .map(str::trim)
            .filter(|id| !id.is_empty())
            .or_else(|| self.entries.last().map(SessionEntry::id))
        else {
            return Ok(Vec::new());
        };

        let mut by_id = HashMap::new();
        for entry in &self.entries {
            if by_id.insert(entry.id(), entry).is_some() {
                return Err(CerseiError::Config(format!(
                    "Session transcript contains duplicate entry id '{}'",
                    entry.id()
                )));
            }
        }
        let mut path = Vec::new();
        let mut current_id = Some(leaf_id);
        let mut seen = HashSet::new();

        while let Some(id) = current_id {
            if !seen.insert(id.to_string()) {
                return Err(CerseiError::Config(format!(
                    "Session branch contains a parent cycle at '{id}'"
                )));
            }
            let entry = by_id.get(id).copied().ok_or_else(|| {
                CerseiError::Config(format!("Session branch references missing entry '{id}'"))
            })?;
            path.push(entry);
            current_id = entry.parent_id();
        }

        path.reverse();
        Ok(path)
    }

    /// Returns active entries projected into model messages.
    ///
    /// # Errors
    ///
    /// Returns an error if the active path or compaction boundary is invalid.
    pub fn active_model_messages(&self, leaf_id: Option<&str>) -> Result<Vec<Message>> {
        Ok(self
            .active_projection(leaf_id)?
            .into_iter()
            .map(|projected| projected.message)
            .collect())
    }

    /// Returns active projected model messages with their source entry ids.
    ///
    /// # Errors
    ///
    /// Returns an error if the active path or compaction boundary is invalid.
    pub fn active_projection(&self, leaf_id: Option<&str>) -> Result<Vec<ProjectedMessage>> {
        Ok(self
            .active_projected_entries(leaf_id)?
            .into_iter()
            .map(ProjectedSessionEntry::into_message)
            .collect())
    }

    /// Returns active projected entries with compactions preserved as entries.
    ///
    /// # Errors
    ///
    /// Returns an error if the active path or compaction boundary is invalid.
    pub fn active_projected_entries(
        &self,
        leaf_id: Option<&str>,
    ) -> Result<Vec<ProjectedSessionEntry>> {
        let path = self.active_path_entries(leaf_id)?;
        project_entries(&path)
    }
}

/// Header metadata for a tree-shaped session transcript.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SessionHeader {
    #[serde(rename = "type")]
    pub(crate) entry_type: String,
    pub version: u8,
    pub id: String,
    pub timestamp: String,
    pub cwd: String,
}

/// A typed entry in a tree-shaped session transcript.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", deny_unknown_fields)]
pub enum SessionEntry {
    #[serde(rename = "message")]
    Message {
        id: String,
        #[serde(rename = "parentId")]
        parent_id: Option<String>,
        timestamp: String,
        message: Message,
    },
    #[serde(rename = "compaction")]
    Compaction {
        id: String,
        #[serde(rename = "parentId")]
        parent_id: Option<String>,
        timestamp: String,
        summary: String,
        #[serde(rename = "firstKeptEntryId")]
        first_kept_entry_id: String,
        #[serde(rename = "tokensBefore")]
        tokens_before: u64,
        #[serde(skip_serializing_if = "Option::is_none")]
        details: Option<Box<SessionCompactionDetails>>,
    },
}

impl SessionEntry {
    /// Creates a message entry.
    #[must_use]
    pub fn new_message(
        id: String,
        parent_id: Option<String>,
        timestamp: String,
        message: Message,
    ) -> Self {
        Self::Message {
            id,
            parent_id,
            timestamp,
            message,
        }
    }

    /// Creates a compaction entry.
    #[must_use]
    pub fn new_compaction(
        id: String,
        parent_id: Option<String>,
        timestamp: String,
        compaction: SessionCompaction,
    ) -> Self {
        Self::Compaction {
            id,
            parent_id,
            timestamp,
            summary: compaction.summary,
            first_kept_entry_id: compaction.first_kept_entry_id,
            tokens_before: compaction.tokens_before,
            details: compaction.details.map(Box::new),
        }
    }

    /// Returns this entry's stable id.
    #[must_use]
    pub fn id(&self) -> &str {
        match self {
            Self::Message { id, .. } | Self::Compaction { id, .. } => id,
        }
    }

    /// Returns this entry's parent id.
    #[must_use]
    pub fn parent_id(&self) -> Option<&str> {
        match self {
            Self::Message { parent_id, .. } | Self::Compaction { parent_id, .. } => {
                parent_id.as_deref()
            }
        }
    }

    /// Returns this entry's timestamp.
    #[must_use]
    pub fn timestamp(&self) -> &str {
        match self {
            Self::Message { timestamp, .. } | Self::Compaction { timestamp, .. } => timestamp,
        }
    }

    /// Returns this entry's message when it is a message entry.
    #[must_use]
    pub fn message(&self) -> Option<&Message> {
        match self {
            Self::Message { message, .. } => Some(message),
            Self::Compaction { .. } => None,
        }
    }

    /// Returns this entry's compaction details when it is a compaction entry.
    #[must_use]
    pub fn compaction(&self) -> Option<SessionCompactionRef<'_>> {
        match self {
            Self::Message { .. } => None,
            Self::Compaction {
                summary,
                first_kept_entry_id,
                tokens_before,
                details,
                ..
            } => Some(SessionCompactionRef {
                summary,
                first_kept_entry_id,
                tokens_before: *tokens_before,
                details: details.as_deref(),
            }),
        }
    }
}

/// A compaction entry without generated tree metadata.
#[derive(Debug, Clone, PartialEq)]
pub struct SessionCompaction {
    pub summary: String,
    pub first_kept_entry_id: String,
    pub tokens_before: u64,
    pub details: Option<SessionCompactionDetails>,
}

/// Borrowed compaction fields from a session entry.
#[derive(Debug, Clone, Copy)]
pub struct SessionCompactionRef<'a> {
    pub summary: &'a str,
    pub first_kept_entry_id: &'a str,
    pub tokens_before: u64,
    pub details: Option<&'a SessionCompactionDetails>,
}

/// Mimir-specific context compaction metadata.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
#[serde(rename_all = "camelCase")]
pub struct SessionCompactionDetails {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub turn: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub status: Option<ContextCompactionStatus>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<ContextCompactionReason>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub strategy: Option<ContextCompactionStrategy>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tokens_after: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub input_token_estimate: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output_token_estimate: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub messages_before: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub messages_after: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub context_window: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub target_tokens_after: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kept_message_count: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kept_token_estimate: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub before_breakdown: Option<ContextTokenBreakdown>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub after_breakdown: Option<ContextTokenBreakdown>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub file_ledger: Option<String>,
}

/// A projected model message and the entry that produced it.
#[derive(Debug, Clone, PartialEq)]
pub struct ProjectedMessage {
    pub entry_id: String,
    pub message: Message,
}

/// A projected transcript entry.
#[derive(Debug, Clone, PartialEq)]
pub enum ProjectedSessionEntry {
    Message(ProjectedMessage),
    Compaction(ProjectedCompaction),
}

impl ProjectedSessionEntry {
    /// Returns the source session entry id.
    #[must_use]
    pub fn entry_id(&self) -> &str {
        match self {
            Self::Message(message) => &message.entry_id,
            Self::Compaction(compaction) => &compaction.entry_id,
        }
    }

    fn into_message(self) -> ProjectedMessage {
        match self {
            Self::Message(message) => message,
            Self::Compaction(compaction) => ProjectedMessage {
                entry_id: compaction.entry_id,
                message: Message::user(compaction.compaction.summary),
            },
        }
    }
}

/// A projected compaction entry and its persisted fields.
#[derive(Debug, Clone, PartialEq)]
pub struct ProjectedCompaction {
    pub entry_id: String,
    pub compaction: SessionCompaction,
}

pub(crate) fn parse_tree(content: &str) -> Result<SessionTranscript> {
    let mut header: Option<SessionHeader> = None;
    let mut entries = Vec::new();
    let mut non_empty_line_count = 0usize;

    for (line_number, line) in content
        .lines()
        .enumerate()
        .filter(|(_, line)| !line.trim().is_empty())
    {
        non_empty_line_count += 1;
        let value: serde_json::Value = serde_json::from_str(line)?;
        match value.get("type").and_then(serde_json::Value::as_str) {
            Some("session") => {
                if header.is_some() {
                    return Err(CerseiError::Config(format!(
                        "Session transcript line {} has a duplicate session header",
                        line_number.saturating_add(1)
                    )));
                }
                if non_empty_line_count != 1 {
                    return Err(CerseiError::Config(format!(
                        "Session transcript line {} has a session header after entries",
                        line_number.saturating_add(1)
                    )));
                }
                header = Some(serde_json::from_value(value)?);
            }
            Some("message" | "compaction") => {
                if header.is_none() {
                    return Err(CerseiError::Config(format!(
                        "Session transcript line {} has an entry before the session header",
                        line_number.saturating_add(1)
                    )));
                }
                entries.push(serde_json::from_value(value)?);
            }
            Some(entry_type) => {
                return Err(CerseiError::Config(format!(
                    "Session transcript line {} has unsupported entry type '{entry_type}'",
                    line_number.saturating_add(1)
                )));
            }
            None => {
                return Err(CerseiError::Config(format!(
                    "Session transcript line {} is missing a typed entry kind",
                    line_number.saturating_add(1)
                )));
            }
        }
    }

    if non_empty_line_count == 0 {
        return Err(CerseiError::Config(
            "Session transcript is empty".to_string(),
        ));
    }

    let header_ref = header.as_ref().ok_or_else(|| {
        CerseiError::Config("Session transcript entries require a session header".to_string())
    })?;
    if header_ref.entry_type != "session" {
        return Err(CerseiError::Config(format!(
            "Session transcript header has unsupported type '{}'",
            header_ref.entry_type
        )));
    }
    if header_ref.id.trim().is_empty() {
        return Err(CerseiError::Config(
            "Session transcript header id is empty".to_string(),
        ));
    }
    if header_ref.version != TREE_SESSION_VERSION {
        return Err(CerseiError::Config(format!(
            "Session transcript version {} is not supported",
            header_ref.version
        )));
    }

    let transcript = SessionTranscript {
        header,
        entries,
        path: None,
    };
    validate_canonical_transcript(&transcript)?;
    Ok(transcript)
}

fn validate_canonical_transcript(transcript: &SessionTranscript) -> Result<()> {
    let mut seen = HashSet::new();
    let mut seen_messages = HashSet::new();

    for entry in &transcript.entries {
        let id = entry.id().trim();
        if id.is_empty() {
            return Err(CerseiError::Config(
                "Session transcript contains an entry with an empty id".to_string(),
            ));
        }
        if !seen.insert(id.to_string()) {
            return Err(CerseiError::Config(format!(
                "Session transcript contains duplicate entry id '{id}'"
            )));
        }
        if entry.message().is_some() {
            seen_messages.insert(id.to_string());
        }
        if entry.timestamp().trim().is_empty() {
            return Err(CerseiError::Config(format!(
                "Session transcript entry '{id}' has an empty timestamp"
            )));
        }
        if let Some(parent_id) = entry.parent_id() {
            let parent_id = parent_id.trim();
            if parent_id.is_empty() {
                return Err(CerseiError::Config(format!(
                    "Session transcript entry '{id}' has an empty parentId"
                )));
            }
            if !seen.contains(parent_id) {
                return Err(CerseiError::Config(format!(
                    "Session transcript entry '{id}' references unknown or later parentId \
                     '{parent_id}'"
                )));
            }
        }
        if let Some(compaction) = entry.compaction() {
            if compaction.summary.trim().is_empty() {
                return Err(CerseiError::Config(format!(
                    "Compaction entry '{id}' has an empty summary"
                )));
            }
            let first_kept_entry_id = compaction.first_kept_entry_id.trim();
            if first_kept_entry_id.is_empty() {
                return Err(CerseiError::Config(format!(
                    "Compaction entry '{id}' has an empty firstKeptEntryId"
                )));
            }
            if !seen.contains(first_kept_entry_id) {
                return Err(CerseiError::Config(format!(
                    "Compaction entry '{id}' references missing firstKeptEntryId \
                     '{first_kept_entry_id}'"
                )));
            }
            if !seen_messages.contains(first_kept_entry_id) {
                return Err(CerseiError::Config(format!(
                    "Compaction entry '{id}' firstKeptEntryId '{first_kept_entry_id}' does not \
                     reference a message entry"
                )));
            }
        }
        transcript.active_projected_entries(Some(id))?;
    }

    Ok(())
}

fn project_entries(path: &[&SessionEntry]) -> Result<Vec<ProjectedSessionEntry>> {
    let mut projected = Vec::new();
    let Some((compaction_index, compaction_entry)) = path
        .iter()
        .enumerate()
        .rev()
        .find(|(_, entry)| matches!(entry, SessionEntry::Compaction { .. }))
    else {
        for entry in path {
            if let SessionEntry::Message { id, message, .. } = *entry {
                projected.push(ProjectedSessionEntry::Message(ProjectedMessage {
                    entry_id: id.clone(),
                    message: message.clone(),
                }));
            }
        }
        return Ok(projected);
    };

    let SessionEntry::Compaction {
        id,
        summary,
        first_kept_entry_id,
        tokens_before,
        details,
        ..
    } = *compaction_entry
    else {
        unreachable!("latest compaction search only returns compaction entries");
    };

    projected.push(ProjectedSessionEntry::Compaction(ProjectedCompaction {
        entry_id: id.clone(),
        compaction: SessionCompaction {
            summary: summary.clone(),
            first_kept_entry_id: first_kept_entry_id.clone(),
            tokens_before: *tokens_before,
            details: details.as_deref().cloned(),
        },
    }));

    let first_kept_index = path
        .iter()
        .position(|entry| entry.id() == first_kept_entry_id)
        .ok_or_else(|| {
            CerseiError::Config(format!(
                "Compaction entry '{id}' references missing firstKeptEntryId \
                 '{first_kept_entry_id}'"
            ))
        })?;
    if first_kept_index >= compaction_index {
        return Err(CerseiError::Config(format!(
            "Compaction entry '{id}' has firstKeptEntryId '{first_kept_entry_id}' outside the \
             compacted prefix"
        )));
    }
    if path[first_kept_index].message().is_none() {
        return Err(CerseiError::Config(format!(
            "Compaction entry '{id}' firstKeptEntryId '{first_kept_entry_id}' does not reference \
             a message entry"
        )));
    }

    for entry in &path[first_kept_index..compaction_index] {
        if let SessionEntry::Message { id, message, .. } = *entry {
            projected.push(ProjectedSessionEntry::Message(ProjectedMessage {
                entry_id: id.clone(),
                message: message.clone(),
            }));
        }
    }

    for entry in &path[compaction_index + 1..] {
        if let SessionEntry::Message { id, message, .. } = *entry {
            projected.push(ProjectedSessionEntry::Message(ProjectedMessage {
                entry_id: id.clone(),
                message: message.clone(),
            }));
        }
    }

    Ok(projected)
}
