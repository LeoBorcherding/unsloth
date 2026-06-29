//! Session tree browser row projection.

use cersei_types::{Result, Role};
use std::collections::{HashMap, HashSet};

use super::leaf::SessionLeafTarget;
use super::schema::SessionEntry;
use super::transcript::SessionTranscript;

/// A row in the session tree browser.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionTreeRow {
    pub entry_id: String,
    pub parent_id: Option<String>,
    pub depth: usize,
    pub kind: SessionTreeRowKind,
    pub on_active_path: bool,
    pub is_active_leaf: bool,
    pub child_count: usize,
    pub timestamp: String,
    pub snippet: String,
    pub prompt_text: Option<String>,
}

/// Display kind for a session tree row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SessionTreeRowKind {
    User,
    Assistant,
    Tool,
    System,
    Compaction,
    BranchSummary,
}

impl SessionTreeRowKind {
    fn from_entry(entry: &SessionEntry) -> Option<Self> {
        match entry {
            SessionEntry::Message { message, .. } => Some(match message.role() {
                Role::User => Self::User,
                Role::Assistant => Self::Assistant,
                Role::ToolResult => Self::Tool,
                Role::System => Self::System,
            }),
            SessionEntry::Compaction { .. } => Some(Self::Compaction),
            SessionEntry::BranchSummary { .. } => Some(Self::BranchSummary),
            SessionEntry::FileContext { .. }
            | SessionEntry::ModeSelection { .. }
            | SessionEntry::PromptCommand { .. }
            | SessionEntry::RunLifecycle { .. }
            | SessionEntry::PlanLifecycle { .. }
            | SessionEntry::ActiveLeaf { .. } => None,
        }
    }

    /// Returns the compact badge shown in tree navigation.
    #[must_use]
    pub const fn badge(self) -> &'static str {
        match self {
            Self::User => "[user]",
            Self::Assistant => "[assistant]",
            Self::Tool => "[tool]",
            Self::System => "[system]",
            Self::Compaction => "[compact]",
            Self::BranchSummary => "[summary]",
        }
    }
}

impl SessionTranscript {
    /// Returns tree rows for branch browsing.
    ///
    /// # Errors
    ///
    /// Returns an error if the selected active path is invalid.
    pub fn tree_rows(&self, target: &SessionLeafTarget) -> Result<Vec<SessionTreeRow>> {
        let active_path = self.active_path_entries(target)?;
        let active_leaf_id = active_path
            .iter()
            .rev()
            .find(|entry| SessionTreeRowKind::from_entry(entry).is_some())
            .map(|entry| entry.id());
        let active_ids = active_path
            .iter()
            .map(|entry| entry.id().to_string())
            .collect::<HashSet<_>>();
        let visible_links = visible_tree_links(&self.entries);
        let mut rows = Vec::new();

        for entry in self.entries.iter().filter(|entry| entry.is_branch_entry()) {
            let Some(kind) = SessionTreeRowKind::from_entry(entry) else {
                continue;
            };
            rows.push(SessionTreeRow {
                entry_id: entry.id().to_string(),
                parent_id: visible_links.parent_ids.get(entry.id()).cloned().flatten(),
                depth: visible_links
                    .depths
                    .get(entry.id())
                    .copied()
                    .unwrap_or_default(),
                kind,
                on_active_path: active_ids.contains(entry.id()),
                is_active_leaf: active_leaf_id == Some(entry.id()),
                child_count: visible_links
                    .child_counts
                    .get(entry.id())
                    .copied()
                    .unwrap_or_default(),
                timestamp: entry.timestamp().to_string(),
                snippet: entry.snippet(),
                prompt_text: entry.user_prompt_text(),
            });
        }

        Ok(rows)
    }
}

struct VisibleTreeLinks {
    parent_ids: HashMap<String, Option<String>>,
    depths: HashMap<String, usize>,
    child_counts: HashMap<String, usize>,
}

fn visible_tree_links(entries: &[SessionEntry]) -> VisibleTreeLinks {
    let mut parent_ids = HashMap::new();
    let mut depths = HashMap::new();
    let mut child_counts = HashMap::new();
    let mut visible_self_or_ancestor: HashMap<String, Option<String>> = HashMap::new();

    for entry in entries.iter().filter(|entry| entry.is_branch_entry()) {
        let parent_id = entry
            .parent_id()
            .and_then(|id| visible_self_or_ancestor.get(id).cloned().flatten());

        if SessionTreeRowKind::from_entry(entry).is_some() {
            let depth = parent_id
                .as_deref()
                .and_then(|id| depths.get(id).copied())
                .map_or(0, |depth| depth + 1);
            if let Some(parent_id) = &parent_id {
                *child_counts.entry(parent_id.clone()).or_default() += 1;
            }
            parent_ids.insert(entry.id().to_string(), parent_id);
            depths.insert(entry.id().to_string(), depth);
            visible_self_or_ancestor.insert(entry.id().to_string(), Some(entry.id().to_string()));
        } else {
            visible_self_or_ancestor.insert(entry.id().to_string(), parent_id);
        }
    }

    VisibleTreeLinks {
        parent_ids,
        depths,
        child_counts,
    }
}
