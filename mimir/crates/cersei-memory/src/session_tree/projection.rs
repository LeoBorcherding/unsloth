//! Project active session paths into model-visible entries.

use cersei_types::{CerseiError, Message, Result};

use super::schema::{SessionCompaction, SessionEntry};

/// A projected model message and the entry that produced it.
#[derive(Debug, Clone, PartialEq)]
pub struct ProjectedMessage {
    pub entry_id: String,
    pub message: Message,
}

/// A projected transcript entry.
#[derive(Debug, Clone, PartialEq)]
#[expect(
    clippy::large_enum_variant,
    reason = "session projection keeps compaction state inline for straightforward cloning and matching"
)]
pub enum ProjectedSessionEntry {
    Message(ProjectedMessage),
    BranchSummary(ProjectedMessage),
    Compaction(ProjectedCompaction),
}

impl ProjectedSessionEntry {
    /// Returns the source session entry id.
    #[must_use]
    pub fn entry_id(&self) -> &str {
        match self {
            Self::Message(message) | Self::BranchSummary(message) => &message.entry_id,
            Self::Compaction(compaction) => &compaction.entry_id,
        }
    }

    /// Returns the model-visible message for this projected entry.
    #[must_use]
    pub fn message(&self) -> Message {
        self.clone().into_message().message
    }

    pub(super) fn into_message(self) -> ProjectedMessage {
        match self {
            Self::Message(message) | Self::BranchSummary(message) => message,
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

pub(crate) fn project_entries(path: &[&SessionEntry]) -> Result<Vec<ProjectedSessionEntry>> {
    let mut projected = Vec::new();
    let Some((compaction_index, compaction_entry)) = path
        .iter()
        .enumerate()
        .rev()
        .find(|(_, entry)| matches!(entry, SessionEntry::Compaction { .. }))
    else {
        for entry in path {
            push_projected_message(&mut projected, entry);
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

    let Some(first_kept_entry_id) = first_kept_entry_id else {
        for entry in &path[compaction_index + 1..] {
            push_projected_message(&mut projected, entry);
        }
        return Ok(projected);
    };

    let first_kept_index = path
        .iter()
        .position(|entry| entry.id() == first_kept_entry_id.as_str())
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
    if !path[first_kept_index].can_start_compaction_suffix() {
        return Err(CerseiError::Config(format!(
            "Compaction entry '{id}' firstKeptEntryId '{first_kept_entry_id}' does not reference \
             a message or branch summary entry"
        )));
    }

    for entry in &path[first_kept_index..compaction_index] {
        push_projected_message(&mut projected, entry);
    }

    for entry in &path[compaction_index + 1..] {
        push_projected_message(&mut projected, entry);
    }

    Ok(projected)
}

pub(crate) fn branch_messages_after_common_ancestor(
    from_path: &[&SessionEntry],
    to_path: &[&SessionEntry],
) -> Vec<Message> {
    let common_len = from_path
        .iter()
        .zip(to_path.iter())
        .take_while(|(left, right)| left.id() == right.id())
        .count();
    from_path[common_len..]
        .iter()
        .filter_map(|entry| branch_summary_message(entry))
        .collect()
}

fn branch_summary_message(entry: &SessionEntry) -> Option<Message> {
    match entry {
        SessionEntry::Message { message, .. } => Some(message.clone()),
        SessionEntry::BranchSummary { summary, .. } | SessionEntry::Compaction { summary, .. } => {
            Some(Message::user(summary.clone()))
        }
        SessionEntry::CompressionIntent { .. }
        | SessionEntry::FileContext { .. }
        | SessionEntry::ModeSelection { .. }
        | SessionEntry::PromptCommand { .. }
        | SessionEntry::RunLifecycle { .. }
        | SessionEntry::PlanLifecycle { .. }
        | SessionEntry::ActiveLeaf { .. } => None,
    }
}

fn push_projected_message(projected: &mut Vec<ProjectedSessionEntry>, entry: &SessionEntry) {
    match entry {
        SessionEntry::Message { id, message, .. } => {
            projected.push(ProjectedSessionEntry::Message(ProjectedMessage {
                entry_id: id.clone(),
                message: message.clone(),
            }));
        }
        SessionEntry::BranchSummary { id, summary, .. } => {
            projected.push(ProjectedSessionEntry::BranchSummary(ProjectedMessage {
                entry_id: id.clone(),
                message: Message::user(summary.clone()),
            }));
        }
        SessionEntry::Compaction { .. }
        | SessionEntry::CompressionIntent { .. }
        | SessionEntry::FileContext { .. }
        | SessionEntry::ModeSelection { .. }
        | SessionEntry::PromptCommand { .. }
        | SessionEntry::RunLifecycle { .. }
        | SessionEntry::PlanLifecycle { .. }
        | SessionEntry::ActiveLeaf { .. } => {}
    }
}
