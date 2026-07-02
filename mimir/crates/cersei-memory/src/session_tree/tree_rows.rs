//! Session tree browser row projection.

use cersei_types::{ContentBlock, Message, Result, Role, StopReason};
use std::collections::{HashMap, HashSet};

use super::leaf::SessionLeafTarget;
use super::schema::SessionEntry;
use super::transcript::SessionTranscript;

/// A row in the session tree browser.
#[expect(
    clippy::struct_excessive_bools,
    reason = "tree rows are compact UI snapshot DTOs with independent visibility flags"
)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionTreeRow {
    pub entry_id: String,
    pub parent_id: Option<String>,
    pub depth: usize,
    pub kind: SessionTreeRowKind,
    pub action_target: SessionLeafTarget,
    pub on_active_path: bool,
    pub is_active_leaf: bool,
    pub child_count: usize,
    pub timestamp: String,
    pub snippet: String,
    pub prompt_text: Option<String>,
    pub tool_name: Option<String>,
    pub hidden_by_default: bool,
    pub folded_by_default: bool,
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
        let tool_names_by_entry_id = tool_names_by_entry_id(&self.entries);
        let visible_links = visible_tree_links(&self.entries);
        let mut rows = Vec::new();

        for entry in self.entries.iter().filter(|entry| entry.is_branch_entry()) {
            let Some(kind) = SessionTreeRowKind::from_entry(entry) else {
                continue;
            };
            let parent_id = visible_links.parent_ids.get(entry.id()).cloned().flatten();
            let on_active_path = active_ids.contains(entry.id());
            let prompt_text = entry.user_prompt_text();
            rows.push(SessionTreeRow {
                entry_id: entry.id().to_string(),
                parent_id: parent_id.clone(),
                depth: visible_links
                    .depths
                    .get(entry.id())
                    .copied()
                    .unwrap_or_default(),
                kind,
                action_target: action_target(kind, entry, parent_id.clone()),
                on_active_path,
                is_active_leaf: active_leaf_id == Some(entry.id()),
                child_count: visible_links
                    .child_counts
                    .get(entry.id())
                    .copied()
                    .unwrap_or_default(),
                timestamp: entry.timestamp().to_string(),
                snippet: entry.snippet(),
                prompt_text,
                tool_name: tool_names_by_entry_id.get(entry.id()).cloned(),
                hidden_by_default: assistant_hidden_by_default(entry, on_active_path),
                folded_by_default: false,
            });
        }

        rows = active_branch_first_rows(&rows);
        mark_default_folded_rows(&mut rows);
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

fn action_target(
    kind: SessionTreeRowKind,
    entry: &SessionEntry,
    parent_id: Option<String>,
) -> SessionLeafTarget {
    if kind == SessionTreeRowKind::User {
        SessionLeafTarget::from_entry_id(parent_id)
    } else {
        SessionLeafTarget::Entry(entry.id().to_string())
    }
}

fn tool_names_by_entry_id(entries: &[SessionEntry]) -> HashMap<String, String> {
    let mut names = HashMap::new();
    for entry in entries {
        let Some(message) = entry.message() else {
            continue;
        };
        match message.role() {
            Role::ToolResult => {
                if let Some(tool_result) = message.as_tool_result()
                    && !tool_result.tool_name.trim().is_empty()
                {
                    names.insert(entry.id().to_string(), tool_result.tool_name.clone());
                }
            }
            Role::Assistant => {
                if let Some(label) = assistant_tool_label(message) {
                    names.insert(entry.id().to_string(), label);
                }
            }
            Role::User | Role::System => {}
        }
    }
    names
}

fn assistant_tool_label(message: &Message) -> Option<String> {
    let mut names = Vec::<String>::new();
    for block in message.content_blocks() {
        let ContentBlock::ToolCall { name, .. } = block else {
            continue;
        };
        if name.trim().is_empty() || names.iter().any(|seen| seen == &name) {
            continue;
        }
        names.push(name);
        if names.len() > 1 {
            return Some("tools".to_string());
        }
    }
    names.pop()
}

fn assistant_hidden_by_default(entry: &SessionEntry, on_active_path: bool) -> bool {
    if on_active_path {
        return false;
    }
    let Some(message_value) = entry.message() else {
        return false;
    };
    let Message::Assistant(message) = message_value else {
        return false;
    };
    let has_text = !message_value.display_text().trim().is_empty();
    let abnormal_stop = message
        .stop_reason
        .as_ref()
        .is_some_and(|reason| !matches!(reason, StopReason::EndTurn | StopReason::ToolUse));
    !has_text && !abnormal_stop && assistant_has_tool_call(message_value)
}

fn assistant_has_tool_call(message: &Message) -> bool {
    message
        .content_blocks()
        .iter()
        .any(|block| matches!(block, ContentBlock::ToolCall { .. }))
}

fn active_branch_first_rows(rows: &[SessionTreeRow]) -> Vec<SessionTreeRow> {
    let index_by_id = rows
        .iter()
        .enumerate()
        .map(|(index, row)| (row.entry_id.as_str(), index))
        .collect::<HashMap<_, _>>();
    let mut children_by_parent = HashMap::<Option<&str>, Vec<&str>>::new();
    for row in rows {
        children_by_parent
            .entry(row.parent_id.as_deref())
            .or_default()
            .push(row.entry_id.as_str());
    }

    let mut ordered_indices = Vec::with_capacity(rows.len());
    let mut stack = Vec::<&str>::new();
    if let Some(root_ids) = children_by_parent.get(&None) {
        push_children_active_first(&mut stack, root_ids, rows, &index_by_id);
    }
    while let Some(entry_id) = stack.pop() {
        let Some(index) = index_by_id.get(entry_id).copied() else {
            continue;
        };
        ordered_indices.push(index);
        if let Some(children) = children_by_parent.get(&Some(entry_id)) {
            push_children_active_first(&mut stack, children, rows, &index_by_id);
        }
    }

    ordered_indices
        .into_iter()
        .filter_map(|index| rows.get(index).cloned())
        .collect()
}

fn push_children_active_first<'a>(
    stack: &mut Vec<&'a str>,
    children: &[&'a str],
    rows: &[SessionTreeRow],
    index_by_id: &HashMap<&'a str, usize>,
) {
    let (active_children, inactive_children): (Vec<_>, Vec<_>) = children.iter().partition(|id| {
        index_by_id
            .get(**id)
            .and_then(|index| rows.get(*index))
            .is_some_and(|row| row.on_active_path)
    });
    let ordered = active_children
        .into_iter()
        .chain(inactive_children)
        .copied()
        .collect::<Vec<_>>();
    for entry_id in ordered.into_iter().rev() {
        stack.push(entry_id);
    }
}

fn mark_default_folded_rows(rows: &mut [SessionTreeRow]) {
    let folded_ids = {
        let hidden_entry_ids = rows
            .iter()
            .filter(|row| row.hidden_by_default)
            .map(|row| row.entry_id.as_str())
            .collect::<HashSet<_>>();
        let parent_by_id = rows
            .iter()
            .map(|row| (row.entry_id.as_str(), row.parent_id.as_deref()))
            .collect::<HashMap<_, _>>();
        let unhidden_indices = rows
            .iter()
            .enumerate()
            .filter_map(|(index, row)| {
                (!hidden_entry_ids.contains(row.entry_id.as_str())).then_some(index)
            })
            .collect::<Vec<_>>();
        let unhidden_parent_by_id = visible_parent_by_id(rows, &unhidden_indices, &parent_by_id);
        let child_counts = foldable_child_counts_from_parent_map(&unhidden_parent_by_id);
        rows.iter()
            .filter(|row| !row.on_active_path)
            .filter(|row| {
                child_counts
                    .get(row.entry_id.as_str())
                    .copied()
                    .unwrap_or_default()
                    > 0
            })
            .map(|row| row.entry_id.clone())
            .collect::<HashSet<_>>()
    };
    for row in rows.iter_mut() {
        row.folded_by_default = folded_ids.contains(&row.entry_id);
    }
}

fn nearest_visible_ancestor<'a>(
    row: &'a SessionTreeRow,
    visible_ids: &HashSet<&'a str>,
    parent_by_id: &HashMap<&'a str, Option<&'a str>>,
) -> Option<&'a str> {
    let mut remaining = parent_by_id.len();
    let mut parent_id = row.parent_id.as_deref();
    while let Some(id) = parent_id {
        if visible_ids.contains(id) {
            return Some(id);
        }
        if remaining == 0 {
            return None;
        }
        remaining -= 1;
        parent_id = parent_by_id.get(id).copied().flatten();
    }
    None
}

fn visible_parent_by_id<'a>(
    rows: &'a [SessionTreeRow],
    visible_indices: &[usize],
    parent_by_id: &HashMap<&'a str, Option<&'a str>>,
) -> HashMap<&'a str, Option<&'a str>> {
    let visible_ids = visible_indices
        .iter()
        .map(|index| rows[*index].entry_id.as_str())
        .collect::<HashSet<_>>();
    visible_indices
        .iter()
        .map(|index| {
            let row = &rows[*index];
            (
                row.entry_id.as_str(),
                nearest_visible_ancestor(row, &visible_ids, parent_by_id),
            )
        })
        .collect()
}

fn child_counts_from_parent_map<'a>(
    visible_parent_by_id: &HashMap<&'a str, Option<&'a str>>,
) -> HashMap<&'a str, usize> {
    let mut child_counts = HashMap::<&str, usize>::new();
    for parent_id in visible_parent_by_id.values().copied().flatten() {
        *child_counts.entry(parent_id).or_default() += 1;
    }
    child_counts
}

fn foldable_child_counts_from_parent_map<'a>(
    visible_parent_by_id: &HashMap<&'a str, Option<&'a str>>,
) -> HashMap<&'a str, usize> {
    let child_counts = child_counts_from_parent_map(visible_parent_by_id);
    child_counts
        .iter()
        .filter_map(|(entry_id, child_count)| {
            let parent_id = visible_parent_by_id.get(entry_id).copied().flatten();
            let parent_branches =
                parent_id.is_some_and(|id| child_counts.get(id).copied().unwrap_or_default() > 1);
            (parent_id.is_none() || parent_branches).then_some((*entry_id, *child_count))
        })
        .collect()
}
