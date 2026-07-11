//! Project active session paths into model-visible entries.

use cersei_types::{Message, Result};

use super::schema::{SessionCompaction, SessionEntry};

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
        match self {
            Self::Message(message) | Self::BranchSummary(message) => message.message.clone(),
            Self::Compaction(compaction) => compaction.message.clone(),
        }
    }
}

/// One model observation emitted by an applied compaction.
#[derive(Debug, Clone, PartialEq)]
pub struct ProjectedCompaction {
    pub entry_id: String,
    pub message: Message,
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
        trigger,
        source_revision,
        source_boundary,
        messages,
        ..
    } = *compaction_entry
    else {
        unreachable!("latest compaction search only returns compaction entries");
    };
    let compaction = SessionCompaction {
        trigger: *trigger,
        source_revision: source_revision.clone(),
        source_boundary: source_boundary.clone(),
        messages: messages.clone(),
    };
    for message in messages {
        projected.push(ProjectedSessionEntry::Compaction(ProjectedCompaction {
            entry_id: id.clone(),
            message: message.clone(),
            compaction: compaction.clone(),
        }));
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
        .flat_map(|entry| branch_messages(entry))
        .collect()
}

fn branch_messages(entry: &SessionEntry) -> Vec<Message> {
    match entry {
        SessionEntry::Message { message, .. } => vec![message.clone()],
        SessionEntry::BranchSummary { summary, .. } => vec![Message::user(summary.clone())],
        SessionEntry::Compaction { messages, .. } => messages.clone(),
        SessionEntry::FileContext { .. }
        | SessionEntry::ModeSelection { .. }
        | SessionEntry::PromptCommand { .. }
        | SessionEntry::RunLifecycle { .. }
        | SessionEntry::PlanLifecycle { .. }
        | SessionEntry::ActiveLeaf { .. } => Vec::new(),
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
        | SessionEntry::FileContext { .. }
        | SessionEntry::ModeSelection { .. }
        | SessionEntry::PromptCommand { .. }
        | SessionEntry::RunLifecycle { .. }
        | SessionEntry::PlanLifecycle { .. }
        | SessionEntry::ActiveLeaf { .. } => {}
    }
}
