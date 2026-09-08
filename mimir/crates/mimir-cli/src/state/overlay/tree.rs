use std::collections::{HashMap, HashSet};

use mimir_memory::{SessionTreeRow, SessionTreeRowKind, SessionTreeSnapshot};

use crate::state::{TextEdit, TextEditor, choice_index};

#[derive(Debug, Clone)]
pub struct TreeOverlay {
    pub rows: Vec<SessionTreeRow>,
    pub selected: usize,
    pub error: Option<String>,
    pub loading_request_id: Option<u64>,
    pub session_id: Option<String>,

    active_entry_id: Option<String>,
    pub filter: TreeFilter,
    pub mode: TreeMode,
    pub search: TextEditor,
    pub custom_summary: TextEditor,
    pub action_selected: usize,
    folded_entry_ids: HashSet<String>,
    visible_rows: Vec<TreeVisibleRow>,
    preserved_selection: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TreeFilter {
    Default,
    NoTools,
    UserOnly,
    All,
}

impl TreeFilter {
    #[must_use]
    fn matches(self, kind: SessionTreeRowKind) -> bool {
        match self {
            Self::Default => kind != SessionTreeRowKind::System,
            Self::NoTools => !matches!(kind, SessionTreeRowKind::Tool | SessionTreeRowKind::System),
            Self::UserOnly => kind == SessionTreeRowKind::User,
            Self::All => true,
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Default => "default",
            Self::NoTools => "no tools",
            Self::UserOnly => "users",
            Self::All => "all",
        }
    }

    const fn next(self) -> Self {
        match self {
            Self::Default => Self::NoTools,
            Self::NoTools => Self::UserOnly,
            Self::UserOnly => Self::All,
            Self::All => Self::Default,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TreeMode {
    Browse,
    Search,
    Actions,
    CustomSummary,
    Busy,
}

impl TreeMode {
    #[must_use]
    pub const fn shows_actions(self) -> bool {
        matches!(self, Self::Actions | Self::CustomSummary)
    }

    #[must_use]
    pub const fn dialog_max_width(self) -> u16 {
        if self.shows_actions() { 76 } else { 92 }
    }

    #[must_use]
    pub const fn help(self) -> &'static str {
        match self {
            Self::Browse => {
                "↑↓ move · PgUp/PgDn page · ←→ fold/branch · / search · f filter · Enter actions · Esc close"
            }
            Self::Search => "type to search · Enter keep · Esc browse",
            Self::Actions => "↑↓ choose · Enter confirm · Esc browse",
            Self::CustomSummary => "type instructions · Enter confirm · Esc actions",
            Self::Busy => "Esc cancel operation",
        }
    }
}
#[derive(Debug, Clone, Copy)]
enum BranchDirection {
    Previous,
    Next,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TreeActionChoice {
    ContinueHere,
    SummarizeBranch,
    CustomSummary,
    ForkSession,
}

const TREE_ACTIONS: [TreeActionChoice; 4] = [
    TreeActionChoice::ContinueHere,
    TreeActionChoice::SummarizeBranch,
    TreeActionChoice::CustomSummary,
    TreeActionChoice::ForkSession,
];

impl TreeActionChoice {
    pub const fn label(self) -> &'static str {
        match self {
            Self::ContinueHere => "Continue here",
            Self::SummarizeBranch => "Summarize branch",
            Self::CustomSummary => "Custom summary",
            Self::ForkSession => "Fork session",
        }
    }

    pub const fn description(self) -> &'static str {
        match self {
            Self::ContinueHere => "Continue from this point",
            Self::SummarizeBranch => "Bring abandoned branch context forward",
            Self::CustomSummary => "Summarize with your instructions",
            Self::ForkSession => "New session with this path only",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TreeActionTarget {
    pub selected_entry_id: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TreeNavigationSelection {
    pub selected_entry_id: String,
    pub summary: mimir_agent::TreeSummaryMode,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct TreeVisibleRow {
    row_index: usize,
    foldable_child_count: usize,
    prefix: String,
}

#[derive(Debug, Clone)]
struct VisualStackItem<'a> {
    entry_id: &'a str,
    depth: usize,
    connector_level: Option<usize>,
    is_last_sibling: bool,
    gutters: Vec<(usize, bool)>,
}

impl TreeOverlay {
    pub fn loading(request_id: u64, session_id: impl Into<String>) -> Self {
        Self {
            rows: Vec::new(),
            selected: 0,
            error: None,
            loading_request_id: Some(request_id),
            session_id: Some(session_id.into()),

            active_entry_id: None,
            filter: TreeFilter::Default,
            mode: TreeMode::Browse,
            search: TextEditor::new(),
            custom_summary: TextEditor::new(),
            action_selected: 0,
            folded_entry_ids: HashSet::new(),
            visible_rows: Vec::new(),
            preserved_selection: None,
        }
    }

    pub fn from_snapshot(snapshot: &SessionTreeSnapshot) -> Self {
        let rows = snapshot.rows.clone();
        let folded_entry_ids = HashSet::new();
        let mut overlay = Self {
            rows,
            selected: 0,
            error: None,
            loading_request_id: None,
            session_id: Some(snapshot.session_id.clone()),

            active_entry_id: snapshot.selected_entry_id.clone(),
            filter: TreeFilter::Default,
            mode: TreeMode::Browse,
            search: TextEditor::new(),
            custom_summary: TextEditor::new(),
            action_selected: 0,
            folded_entry_ids,
            visible_rows: Vec::new(),
            preserved_selection: None,
        };
        overlay.rebuild_visible_indices(None);
        if let Some(selected_index) = snapshot.selected_entry_id.as_deref().and_then(|entry_id| {
            overlay
                .visible_rows
                .iter()
                .position(|visible| overlay.rows[visible.row_index].entry_id == entry_id)
        }) {
            overlay.selected = selected_index;
        }
        overlay
    }

    pub fn finish_loading(
        &mut self,
        request_id: u64,
        session_id: &str,
        snapshot: &SessionTreeSnapshot,
    ) -> bool {
        if self.loading_request_id != Some(request_id)
            || self.session_id.as_deref() != Some(session_id)
            || snapshot.session_id != session_id
        {
            return false;
        }
        *self = Self::from_snapshot(snapshot);
        true
    }

    pub fn fail_loading(
        &mut self,
        request_id: u64,
        session_id: &str,
        error: impl Into<String>,
    ) -> bool {
        if self.loading_request_id != Some(request_id)
            || self.session_id.as_deref() != Some(session_id)
        {
            return false;
        }
        *self = Self::with_error(error);
        true
    }

    pub fn with_error(error: impl Into<String>) -> Self {
        Self {
            rows: Vec::new(),
            selected: 0,
            error: Some(error.into()),
            loading_request_id: None,
            session_id: None,

            active_entry_id: None,
            filter: TreeFilter::Default,
            mode: TreeMode::Browse,
            search: TextEditor::new(),
            custom_summary: TextEditor::new(),
            action_selected: 0,
            folded_entry_ids: HashSet::new(),
            visible_rows: Vec::new(),
            preserved_selection: None,
        }
    }

    pub fn is_loading(&self) -> bool {
        self.loading_request_id.is_some()
    }

    pub fn visible_len(&self) -> usize {
        self.visible_rows.len()
    }

    pub fn dialog_content_rows(&self) -> usize {
        if self.mode.shows_actions() {
            Self::actions().len()
        } else {
            self.visible_len()
        }
    }

    pub fn panel_text(&self) -> String {
        match self.mode {
            TreeMode::Browse => format!(
                "filter: {} · {}/{} visible{}",
                self.filter.label(),
                self.selected.saturating_add(1).min(self.visible_len()),
                self.visible_len(),
                if self.search.is_empty() {
                    String::new()
                } else {
                    format!(" · /{}", self.search.text())
                }
            ),
            TreeMode::Search => format!("search: /{}", self.search.text()),
            TreeMode::Actions => self.selected_row().map_or_else(
                || "choose an action".to_string(),
                |row| format!("selected: {}", row.content.display_text()),
            ),
            TreeMode::CustomSummary => format!("instructions: {}", self.custom_summary.text()),
            TreeMode::Busy => "working… · Esc cancels".to_string(),
        }
    }

    pub fn visible_row(&self, visible_index: usize) -> Option<&SessionTreeRow> {
        self.visible_rows
            .get(visible_index)
            .and_then(|visible| self.rows.get(visible.row_index))
    }

    fn foldable_child_count(&self, visible_index: usize) -> usize {
        self.visible_rows
            .get(visible_index)
            .map_or(0, |visible| visible.foldable_child_count)
    }

    pub fn visible_prefix(&self, visible_index: usize) -> &str {
        self.visible_rows
            .get(visible_index)
            .map_or("", |visible| visible.prefix.as_str())
    }

    #[cfg(test)]
    pub fn tool_name(&self, entry_id: &str) -> Option<&str> {
        self.rows
            .iter()
            .find(|row| row.entry_id == entry_id)
            .and_then(|row| match &row.content {
                mimir_memory::SessionTreeRowContent::Tool { invocations, .. } => invocations
                    .first()
                    .map(|invocation| invocation.name.as_str()),
                _ => None,
            })
    }

    pub fn selected_row(&self) -> Option<&SessionTreeRow> {
        self.visible_row(self.selected)
    }

    pub fn selected_is_active_point(&self) -> bool {
        self.selected_row()
            .is_some_and(|row| self.active_entry_id.as_deref() == Some(row.entry_id.as_str()))
    }

    pub fn fail_operation(&mut self, error: impl Into<String>) {
        self.mode = TreeMode::Browse;
        self.error = Some(error.into());
    }

    pub fn fold_or_select_previous_branch(&mut self) {
        if !self.fold_selected() {
            self.select_branch_segment(BranchDirection::Previous);
        }
    }

    pub fn unfold_or_select_next_branch(&mut self) {
        if !self.unfold_selected() {
            self.select_branch_segment(BranchDirection::Next);
        }
    }

    fn fold_selected(&mut self) -> bool {
        let Some(row) = self.selected_row() else {
            return false;
        };
        if self.foldable_child_count(self.selected) == 0 {
            return false;
        }
        let entry_id = row.entry_id.clone();
        if !self.folded_entry_ids.insert(entry_id.clone()) {
            return false;
        }
        self.rebuild_visible_indices(Some(&entry_id));
        true
    }

    fn unfold_selected(&mut self) -> bool {
        let Some(row) = self.selected_row() else {
            return false;
        };
        let entry_id = row.entry_id.clone();
        if !self.folded_entry_ids.remove(&entry_id) {
            return false;
        }
        self.rebuild_visible_indices(Some(&entry_id));
        true
    }

    fn select_branch_segment(&mut self, direction: BranchDirection) {
        let Some(selected_id) = self.selected_row().map(|row| row.entry_id.clone()) else {
            return;
        };
        let visible_parent_by_id = self.visible_parent_map();
        let children_by_parent = self.visible_children_map(&visible_parent_by_id);
        let index_by_id = self
            .visible_rows
            .iter()
            .enumerate()
            .map(|(index, visible)| (self.rows[visible.row_index].entry_id.as_str(), index))
            .collect::<HashMap<_, _>>();
        let mut current_id = selected_id.as_str();
        let target = match direction {
            BranchDirection::Next => loop {
                let children = children_by_parent
                    .get(&Some(current_id))
                    .map(Vec::as_slice)
                    .unwrap_or_default();
                if children.is_empty() {
                    break index_by_id.get(current_id).copied();
                }
                if children.len() > 1 {
                    break index_by_id.get(children[0]).copied();
                }
                current_id = children[0];
            },
            BranchDirection::Previous => loop {
                let parent_id = visible_parent_by_id.get(current_id).copied().flatten();
                let Some(parent_id) = parent_id else {
                    break index_by_id.get(current_id).copied();
                };
                let siblings = children_by_parent
                    .get(&Some(parent_id))
                    .map(Vec::as_slice)
                    .unwrap_or_default();
                if siblings.len() > 1 {
                    let segment_start = index_by_id.get(current_id).copied();
                    if segment_start.is_some_and(|index| index < self.selected) {
                        break segment_start;
                    }
                }
                current_id = parent_id;
            },
        };
        if let Some(target) = target {
            self.selected = target;
            self.remember_selected_entry();
        }
    }

    fn visible_parent_map(&self) -> HashMap<&str, Option<&str>> {
        let parent_by_id = self
            .rows
            .iter()
            .map(|row| (row.entry_id.as_str(), row.parent_id.as_deref()))
            .collect::<HashMap<_, _>>();
        let visible_indices = self
            .visible_rows
            .iter()
            .map(|visible| visible.row_index)
            .collect::<Vec<_>>();
        visible_parent_by_id(&self.rows, &visible_indices, &parent_by_id)
    }

    fn visible_children_map<'a>(
        &'a self,
        visible_parent_by_id: &HashMap<&'a str, Option<&'a str>>,
    ) -> HashMap<Option<&'a str>, Vec<&'a str>> {
        let visible_indices = self
            .visible_rows
            .iter()
            .map(|visible| visible.row_index)
            .collect::<Vec<_>>();
        siblings_by_parent(&visible_indices, &self.rows, visible_parent_by_id)
    }

    pub fn action_target(&self) -> Option<TreeActionTarget> {
        let row = self.selected_row()?;
        Some(TreeActionTarget {
            selected_entry_id: row.entry_id.clone(),
        })
    }

    pub fn select_previous(&mut self) {
        self.selected = choice_index::previous(self.selected, self.visible_rows.len());
        self.remember_selected_entry();
    }

    pub fn select_next(&mut self) {
        self.selected = choice_index::next(self.selected, self.visible_rows.len());
        self.remember_selected_entry();
    }

    pub fn page_up(&mut self, rows: usize) {
        self.selected = self.selected.saturating_sub(rows.max(1));

        self.remember_selected_entry();
    }

    pub fn page_down(&mut self, rows: usize) {
        self.selected = self
            .selected
            .saturating_add(rows.max(1))
            .min(self.visible_rows.len().saturating_sub(1));

        self.remember_selected_entry();
    }

    pub fn cycle_filter(&mut self) {
        self.filter = self.filter.next();
        self.folded_entry_ids.clear();
        self.rebuild_visible_indices(None);
    }

    pub fn begin_search(&mut self) {
        self.mode = TreeMode::Search;
    }

    pub(crate) fn apply_search_edit(&mut self, edit: TextEdit) {
        self.search.apply_edit(edit);
        self.folded_entry_ids.clear();
        self.rebuild_visible_indices(None);
    }

    pub fn open_actions(&mut self) {
        if self.selected_row().is_some() {
            self.mode = TreeMode::Actions;
            self.action_selected = 0;
        }
    }

    pub fn back(&mut self) -> bool {
        if self.mode == TreeMode::Browse {
            return false;
        }
        self.mode = match self.mode {
            TreeMode::CustomSummary => TreeMode::Actions,
            TreeMode::Search | TreeMode::Actions | TreeMode::Busy => TreeMode::Browse,
            TreeMode::Browse => unreachable!(),
        };
        true
    }

    pub fn select_previous_action(&mut self) {
        self.action_selected = choice_index::previous(self.action_selected, TREE_ACTIONS.len());
    }

    pub fn select_next_action(&mut self) {
        self.action_selected = choice_index::next(self.action_selected, TREE_ACTIONS.len());
    }

    pub fn selected_action(&self) -> TreeActionChoice {
        TREE_ACTIONS[self.action_selected.min(TREE_ACTIONS.len() - 1)]
    }

    pub const fn actions() -> &'static [TreeActionChoice] {
        &TREE_ACTIONS
    }

    pub fn begin_custom_summary(&mut self) {
        self.mode = TreeMode::CustomSummary;
    }

    pub(crate) fn apply_custom_summary_edit(&mut self, edit: TextEdit) {
        self.custom_summary.apply_edit(edit);
    }

    pub fn navigation_selection(&self) -> Option<TreeNavigationSelection> {
        let target = self.action_target()?;
        let summary = match self.selected_action() {
            TreeActionChoice::ContinueHere | TreeActionChoice::ForkSession => {
                mimir_agent::TreeSummaryMode::None
            }
            TreeActionChoice::SummarizeBranch => mimir_agent::TreeSummaryMode::Summarize {
                custom_instructions: None,
            },
            TreeActionChoice::CustomSummary => mimir_agent::TreeSummaryMode::Summarize {
                custom_instructions: Some(self.custom_summary.text())
                    .filter(|prompt| !prompt.trim().is_empty()),
            },
        };
        Some(TreeNavigationSelection {
            selected_entry_id: target.selected_entry_id,
            summary,
        })
    }

    pub fn insert_paste_text(&mut self, text: &str) -> bool {
        match self.mode {
            TreeMode::Search => self.search.insert_str(text),
            TreeMode::CustomSummary => self.custom_summary.insert_str(text),
            _ => return false,
        }
        if self.mode == TreeMode::Search {
            self.rebuild_visible_indices(None);
        }
        true
    }

    fn remember_selected_entry(&mut self) {
        if let Some(entry_id) = self.selected_row().map(|row| row.entry_id.clone()) {
            self.preserved_selection = Some(entry_id);
        }
    }

    fn rebuild_visible_indices(&mut self, prefer_entry_id: Option<&str>) {
        let previous_entry_id = prefer_entry_id
            .map(ToString::to_string)
            .or_else(|| self.selected_row().map(|row| row.entry_id.clone()))
            .or_else(|| self.preserved_selection.clone());
        if previous_entry_id.is_some() {
            self.preserved_selection.clone_from(&previous_entry_id);
        }

        let parent_by_id = self
            .rows
            .iter()
            .map(|row| (row.entry_id.as_str(), row.parent_id.as_deref()))
            .collect::<HashMap<_, _>>();
        let query = self.search.text();
        let tokens = query
            .split_whitespace()
            .map(str::to_lowercase)
            .collect::<Vec<_>>();
        let unhidden_indices = self
            .rows
            .iter()
            .enumerate()
            .filter_map(|(index, row)| {
                let kind_matches = self.filter.matches(row.content.kind());
                let searchable = row.content.display_text().to_lowercase();
                (kind_matches && tokens.iter().all(|token| searchable.contains(token)))
                    .then_some(index)
            })
            .collect::<Vec<_>>();
        let unhidden_parent_by_id =
            visible_parent_by_id(&self.rows, &unhidden_indices, &parent_by_id);
        let foldable_child_counts = foldable_child_counts_from_parent_map(&unhidden_parent_by_id);
        let visible_indices = unhidden_indices
            .iter()
            .copied()
            .filter(|index| !self.has_folded_ancestor(&self.rows[*index], &parent_by_id))
            .collect::<Vec<_>>();

        self.visible_rows =
            self.visual_rows(&visible_indices, &parent_by_id, &foldable_child_counts);
        let visible_count = self.visible_rows.len();
        let exact_or_ancestor = previous_entry_id.as_deref().and_then(|entry_id| {
            let visible_ids = self
                .visible_rows
                .iter()
                .map(|visible| self.rows[visible.row_index].entry_id.as_str())
                .collect::<HashSet<_>>();
            if visible_ids.contains(entry_id) {
                Some(entry_id)
            } else {
                let mut current = parent_by_id.get(entry_id).copied().flatten();
                let mut remaining = parent_by_id.len();
                while let Some(candidate) = current {
                    if visible_ids.contains(candidate) {
                        return Some(candidate);
                    }
                    if remaining == 0 {
                        break;
                    }
                    remaining -= 1;
                    current = parent_by_id.get(candidate).copied().flatten();
                }
                None
            }
        });
        self.selected = exact_or_ancestor
            .and_then(|entry_id| {
                self.visible_rows
                    .iter()
                    .position(|visible| self.rows[visible.row_index].entry_id == entry_id)
            })
            .unwrap_or_else(|| self.selected.min(visible_count.saturating_sub(1)));
        if visible_count > 0 {
            self.remember_selected_entry();
        }
    }

    fn visual_rows(
        &self,
        visible_indices: &[usize],
        parent_by_id: &HashMap<&str, Option<&str>>,
        foldable_child_counts: &HashMap<&str, usize>,
    ) -> Vec<TreeVisibleRow> {
        let row_index_by_id = visible_indices
            .iter()
            .map(|index| (self.rows[*index].entry_id.as_str(), *index))
            .collect::<HashMap<_, _>>();
        let visible_parent_by_id = visible_parent_by_id(&self.rows, visible_indices, parent_by_id);
        let children_by_parent =
            siblings_by_parent(visible_indices, &self.rows, &visible_parent_by_id);
        let mut rows = Vec::with_capacity(visible_indices.len());
        let mut stack = Vec::new();

        if let Some(root_ids) = children_by_parent.get(&None) {
            for (position, entry_id) in root_ids.iter().enumerate().rev() {
                stack.push(VisualStackItem {
                    entry_id,
                    depth: 0,
                    connector_level: None,
                    is_last_sibling: position + 1 == root_ids.len(),
                    gutters: Vec::new(),
                });
            }
        }

        while let Some(item) = stack.pop() {
            let Some(row_index) = row_index_by_id.get(item.entry_id).copied() else {
                continue;
            };
            let foldable_child_count = foldable_child_counts
                .get(item.entry_id)
                .copied()
                .unwrap_or_default();
            rows.push(TreeVisibleRow {
                row_index,
                foldable_child_count,
                prefix: visual_prefix(
                    item.depth,
                    item.connector_level,
                    item.is_last_sibling,
                    &item.gutters,
                    foldable_child_count,
                    self.folded_entry_ids.contains(item.entry_id),
                ),
            });

            let Some(children) = children_by_parent.get(&Some(item.entry_id)) else {
                continue;
            };
            let child_depth = if children.len() > 1 {
                item.depth.saturating_add(1)
            } else {
                item.depth
            };
            let child_connector_level =
                (child_depth > item.depth).then_some(child_depth.saturating_sub(1));
            let child_gutters = child_gutters(&item);
            for (position, entry_id) in children.iter().enumerate().rev() {
                stack.push(VisualStackItem {
                    entry_id,
                    depth: child_depth,
                    connector_level: child_connector_level,
                    is_last_sibling: position + 1 == children.len(),
                    gutters: child_gutters.clone(),
                });
            }
        }

        rows
    }

    fn has_folded_ancestor(
        &self,
        row: &SessionTreeRow,
        parent_by_id: &HashMap<&str, Option<&str>>,
    ) -> bool {
        let mut remaining = self.rows.len();
        let mut parent_id = row.parent_id.as_deref();
        while let Some(id) = parent_id {
            if self.folded_entry_ids.contains(id) {
                return true;
            }
            if remaining == 0 {
                return false;
            }
            remaining -= 1;
            parent_id = parent_by_id.get(id).copied().flatten();
        }
        false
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

fn siblings_by_parent<'a>(
    visible_indices: &[usize],
    rows: &'a [SessionTreeRow],
    visible_parent_by_id: &HashMap<&'a str, Option<&'a str>>,
) -> HashMap<Option<&'a str>, Vec<&'a str>> {
    let mut siblings = HashMap::<Option<&str>, Vec<&str>>::new();
    for index in visible_indices {
        let entry_id = rows[*index].entry_id.as_str();
        let parent_id = visible_parent_by_id.get(entry_id).copied().flatten();
        siblings.entry(parent_id).or_default().push(entry_id);
    }
    let active_by_id = rows
        .iter()
        .map(|row| (row.entry_id.as_str(), row.on_active_path))
        .collect::<HashMap<_, _>>();
    for entries in siblings.values_mut() {
        entries.sort_by_key(|entry_id| !active_by_id.get(entry_id).copied().unwrap_or_default());
    }
    siblings
}

fn child_gutters(item: &VisualStackItem<'_>) -> Vec<(usize, bool)> {
    let mut gutters = item.gutters.clone();
    if let Some(level) = item.connector_level {
        gutters.push((level, !item.is_last_sibling));
    }
    gutters
}

fn visual_prefix(
    depth: usize,
    connector_level: Option<usize>,
    is_last_sibling: bool,
    gutters: &[(usize, bool)],
    foldable_child_count: usize,
    is_folded: bool,
) -> String {
    let mut prefix = String::new();
    for level in 0..depth {
        if connector_level == Some(level) {
            prefix.push(if is_last_sibling { '└' } else { '├' });
            prefix.push(fold_marker(foldable_child_count, is_folded));
            prefix.push(' ');
        } else {
            let show_gutter = gutters
                .iter()
                .any(|(gutter_level, show)| *gutter_level == level && *show);
            prefix.push(if show_gutter { '│' } else { ' ' });
            prefix.push_str("  ");
        }
    }
    if depth == 0 && foldable_child_count > 0 {
        prefix.push(fold_marker(foldable_child_count, is_folded));
        prefix.push(' ');
    }
    prefix
}

fn fold_marker(foldable_child_count: usize, is_folded: bool) -> char {
    if foldable_child_count == 0 {
        '─'
    } else if is_folded {
        '⊞'
    } else {
        '⊟'
    }
}

#[cfg(test)]
mod tests {
    use mimir_memory::{
        SessionBranchSummary, SessionEntry, SessionLeafTarget, SessionTranscript,
        SessionTreeSnapshot,
    };
    use mimir_types::{ContentBlock, Message, MessageContent, MessageMetadata, StopReason};

    use super::*;

    fn tree_from(transcript: &SessionTranscript, target: &SessionLeafTarget) -> TreeOverlay {
        let snapshot = SessionTreeSnapshot::from_transcript("test-session", transcript, target)
            .expect("test transcript should produce tree snapshot");
        TreeOverlay::from_snapshot(&snapshot)
    }

    fn test_transcript() -> SessionTranscript {
        SessionTranscript {
            header: None,
            entries: vec![
                SessionEntry::new_message(
                    "user-1".to_string(),
                    None,
                    "2026-06-24T12:00:00.000Z".to_string(),
                    Message::user("edit this prompt"),
                ),
                SessionEntry::new_message(
                    "assistant-1".to_string(),
                    Some("user-1".to_string()),
                    "2026-06-24T12:00:01.000Z".to_string(),
                    Message::assistant("answer"),
                ),
            ],
            path: None,
        }
    }

    fn non_contiguous_descendant_transcript() -> SessionTranscript {
        SessionTranscript {
            header: None,
            entries: vec![
                SessionEntry::new_message(
                    "root".to_string(),
                    None,
                    "2026-06-24T12:00:00.000Z".to_string(),
                    Message::user("root"),
                ),
                SessionEntry::new_message(
                    "child-a".to_string(),
                    Some("root".to_string()),
                    "2026-06-24T12:00:01.000Z".to_string(),
                    Message::assistant("child a"),
                ),
                SessionEntry::new_message(
                    "child-b".to_string(),
                    Some("root".to_string()),
                    "2026-06-24T12:00:02.000Z".to_string(),
                    Message::assistant("child b"),
                ),
                SessionEntry::new_message(
                    "grandchild-a".to_string(),
                    Some("child-a".to_string()),
                    "2026-06-24T12:00:03.000Z".to_string(),
                    Message::user("grandchild a"),
                ),
            ],
            path: None,
        }
    }

    #[test]
    fn action_target_carries_selected_entry_id() {
        let transcript = test_transcript();
        let mut tree = tree_from(
            &transcript,
            &SessionLeafTarget::Entry("assistant-1".to_string()),
        );
        tree.selected = 0;

        assert_eq!(tree.selected_row().unwrap().entry_id, "user-1");
        let target = tree
            .action_target()
            .expect("user row should select a target");

        assert_eq!(target.selected_entry_id, "user-1");
    }

    #[test]
    fn folding_hides_descendants_without_changing_selection_target() {
        let transcript = test_transcript();
        let mut tree = tree_from(
            &transcript,
            &SessionLeafTarget::Entry("assistant-1".to_string()),
        );
        tree.selected = 0;

        assert_eq!(tree.visible_len(), 2);
        assert!(tree.fold_selected());

        assert_eq!(tree.visible_len(), 1);
        assert_eq!(tree.selected_row().unwrap().entry_id, "user-1");
        assert!(tree.unfold_selected());
        assert_eq!(tree.visible_len(), 2);
    }

    #[test]
    fn folding_hides_descendants_even_when_rows_are_not_contiguous() {
        let transcript = non_contiguous_descendant_transcript();
        let mut tree = tree_from(
            &transcript,
            &SessionLeafTarget::Entry("grandchild-a".to_string()),
        );
        tree.selected = 1;

        assert!(tree.fold_selected());
        let visible_ids = (0..tree.visible_len())
            .map(|index| tree.visible_row(index).unwrap().entry_id.as_str())
            .collect::<Vec<_>>();

        assert_eq!(visible_ids, ["root", "child-a", "child-b"]);
    }

    #[test]
    fn single_child_chain_stays_visually_flat() {
        let transcript = test_transcript();
        let tree = tree_from(
            &transcript,
            &SessionLeafTarget::Entry("assistant-1".to_string()),
        );

        let prefixes = (0..tree.visible_len())
            .map(|index| tree.visible_prefix(index).to_string())
            .collect::<Vec<_>>();

        assert_eq!(prefixes, ["⊟ ", ""]);
    }

    #[test]
    fn branch_points_indent_visible_children_only() {
        let transcript = non_contiguous_descendant_transcript();
        let tree = tree_from(
            &transcript,
            &SessionLeafTarget::Entry("grandchild-a".to_string()),
        );

        let rows = (0..tree.visible_len())
            .map(|index| {
                (
                    tree.visible_row(index).unwrap().entry_id.as_str(),
                    tree.visible_prefix(index).to_string(),
                    tree.foldable_child_count(index),
                )
            })
            .collect::<Vec<_>>();

        assert_eq!(
            rows,
            [
                ("root", "⊟ ".to_string(), 2),
                ("child-a", "├⊟ ".to_string(), 1),
                ("grandchild-a", "│  ".to_string(), 0),
                ("child-b", "└─ ".to_string(), 0),
            ]
        );
    }

    #[test]
    fn expanded_branch_keeps_linear_descendants_shallow() {
        let transcript = SessionTranscript {
            header: None,
            entries: vec![
                SessionEntry::new_message(
                    "root".to_string(),
                    None,
                    "2026-06-24T12:00:00.000Z".to_string(),
                    Message::assistant("draft"),
                ),
                SessionEntry::new_message(
                    "branch-user".to_string(),
                    Some("root".to_string()),
                    "2026-06-24T12:00:01.000Z".to_string(),
                    Message::user("dont say similar"),
                ),
                SessionEntry::new_message(
                    "branch-assistant".to_string(),
                    Some("branch-user".to_string()),
                    "2026-06-24T12:00:02.000Z".to_string(),
                    Message::assistant("cleaner version"),
                ),
                SessionEntry::new_message(
                    "branch-user-2".to_string(),
                    Some("branch-assistant".to_string()),
                    "2026-06-24T12:00:03.000Z".to_string(),
                    Message::user("less technical"),
                ),
                SessionEntry::new_branch_summary(
                    "summary".to_string(),
                    Some("root".to_string()),
                    "2026-06-24T12:00:04.000Z".to_string(),
                    SessionBranchSummary {
                        summary: "returned branch".to_string(),
                        source_leaf_id: "branch-user-2".to_string(),
                        target_leaf_id: Some("root".to_string()),
                        message_count: 3,
                        custom_prompt: None,
                        usage: mimir_types::Usage::default(),
                    },
                ),
            ],
            path: None,
        };
        let mut tree = tree_from(&transcript, &SessionLeafTarget::Entry("summary".into()));
        tree.selected = 2;

        assert_eq!(tree.visible_prefix(2), "└⊟ ");

        let rows = (0..tree.visible_len())
            .map(|index| {
                (
                    tree.visible_row(index).unwrap().entry_id.as_str(),
                    tree.visible_prefix(index).to_string(),
                    tree.foldable_child_count(index),
                )
            })
            .collect::<Vec<_>>();

        assert_eq!(
            rows,
            [
                ("root", "⊟ ".to_string(), 2),
                ("summary", "├─ ".to_string(), 0),
                ("branch-user", "└⊟ ".to_string(), 1),
                ("branch-assistant", "   ".to_string(), 0),
                ("branch-user-2", "   ".to_string(), 0),
            ]
        );

        tree.selected = 3;
        assert!(!tree.fold_selected());
    }

    #[test]
    fn active_branch_is_ordered_first_and_other_branches_start_expanded() {
        let transcript = SessionTranscript {
            header: None,
            entries: vec![
                SessionEntry::new_message(
                    "root".to_string(),
                    None,
                    "2026-06-24T12:00:00.000Z".to_string(),
                    Message::user("root"),
                ),
                SessionEntry::new_message(
                    "active-user".to_string(),
                    Some("root".to_string()),
                    "2026-06-24T12:00:01.000Z".to_string(),
                    Message::user("active user"),
                ),
                SessionEntry::new_message(
                    "active-assistant".to_string(),
                    Some("active-user".to_string()),
                    "2026-06-24T12:00:02.000Z".to_string(),
                    Message::assistant("active answer"),
                ),
                SessionEntry::new_message(
                    "side-user".to_string(),
                    Some("root".to_string()),
                    "2026-06-24T12:00:03.000Z".to_string(),
                    Message::user("side user"),
                ),
                SessionEntry::new_message(
                    "side-assistant".to_string(),
                    Some("side-user".to_string()),
                    "2026-06-24T12:00:04.000Z".to_string(),
                    Message::assistant("side answer"),
                ),
            ],
            path: None,
        };
        let tree = tree_from(
            &transcript,
            &SessionLeafTarget::Entry("active-assistant".to_string()),
        );

        let visible_ids = (0..tree.visible_len())
            .map(|index| tree.visible_row(index).unwrap().entry_id.as_str())
            .collect::<Vec<_>>();
        assert_eq!(
            visible_ids,
            [
                "root",
                "active-user",
                "active-assistant",
                "side-user",
                "side-assistant"
            ]
        );
        assert_eq!(tree.visible_prefix(3), "└⊟ ");
    }

    #[test]
    fn branch_keys_follow_fold_then_segment_navigation() {
        let transcript = SessionTranscript {
            header: None,
            entries: vec![
                SessionEntry::new_message(
                    "root".to_string(),
                    None,
                    "2026-06-24T12:00:00.000Z".to_string(),
                    Message::user("root"),
                ),
                SessionEntry::new_message(
                    "active-user".to_string(),
                    Some("root".to_string()),
                    "2026-06-24T12:00:01.000Z".to_string(),
                    Message::user("active user"),
                ),
                SessionEntry::new_message(
                    "active-assistant".to_string(),
                    Some("active-user".to_string()),
                    "2026-06-24T12:00:02.000Z".to_string(),
                    Message::assistant("active answer"),
                ),
                SessionEntry::new_message(
                    "side-user".to_string(),
                    Some("root".to_string()),
                    "2026-06-24T12:00:03.000Z".to_string(),
                    Message::user("side user"),
                ),
                SessionEntry::new_message(
                    "side-assistant".to_string(),
                    Some("side-user".to_string()),
                    "2026-06-24T12:00:04.000Z".to_string(),
                    Message::assistant("side answer"),
                ),
            ],
            path: None,
        };
        let mut tree = tree_from(
            &transcript,
            &SessionLeafTarget::Entry("active-assistant".to_string()),
        );

        tree.selected = 2;
        tree.fold_or_select_previous_branch();
        assert_eq!(tree.selected_row().unwrap().entry_id, "active-user");

        tree.unfold_or_select_next_branch();
        assert_eq!(tree.selected_row().unwrap().entry_id, "active-assistant");

        tree.selected = 0;
        tree.fold_or_select_previous_branch();
        assert_eq!(tree.visible_len(), 1);
        tree.unfold_or_select_next_branch();
        assert_eq!(tree.visible_len(), 5);
        assert_eq!(tree.selected_row().unwrap().entry_id, "root");
    }

    #[test]
    fn tool_result_rows_keep_tool_name() {
        let transcript = SessionTranscript {
            header: None,
            entries: vec![
                SessionEntry::new_message(
                    "user".to_string(),
                    None,
                    "2026-06-24T12:00:00.000Z".to_string(),
                    Message::user("run a command"),
                ),
                SessionEntry::new_message(
                    "tool".to_string(),
                    Some("user".to_string()),
                    "2026-06-24T12:00:01.000Z".to_string(),
                    Message::tool_result("call-1", "shell", "ok", false),
                ),
            ],
            path: None,
        };
        let tree = tree_from(&transcript, &SessionLeafTarget::Entry("tool".to_string()));

        assert_eq!(tree.tool_name("tool"), Some("shell"));
    }

    #[test]
    fn active_tool_call_assistant_targets_completed_result() {
        let transcript = SessionTranscript {
            header: None,
            entries: vec![
                SessionEntry::new_message(
                    "user".to_string(),
                    None,
                    "2026-06-24T12:00:00.000Z".to_string(),
                    Message::user("search"),
                ),
                SessionEntry::new_message(
                    "assistant-tool".to_string(),
                    Some("user".to_string()),
                    "2026-06-24T12:00:01.000Z".to_string(),
                    Message::assistant_blocks(vec![ContentBlock::ToolCall {
                        invocation: None,
                        id: "call-1".to_string(),
                        name: "search_contents_by_grep".to_string(),
                        arguments: serde_json::json!({"query": "dream"}),
                        provider_data: serde_json::Value::Null,

                        provider_metadata: mimir_types::ProviderMetadata::default(),
                    }]),
                ),
                SessionEntry::new_message(
                    "tool-result".to_string(),
                    Some("assistant-tool".to_string()),
                    "2026-06-24T12:00:02.000Z".to_string(),
                    Message::tool_result("call-1", "search_contents_by_grep", "done", false),
                ),
            ],
            path: None,
        };
        let tree = tree_from(
            &transcript,
            &SessionLeafTarget::Entry("assistant-tool".to_string()),
        );

        assert_eq!(tree.selected_row().unwrap().entry_id, "assistant-tool");
        assert_eq!(
            tree.tool_name("assistant-tool"),
            Some("search_contents_by_grep")
        );
        assert_eq!(
            tree.action_target().unwrap().selected_entry_id,
            "assistant-tool"
        );
    }

    #[test]
    fn assistant_with_only_tool_calls_is_hidden_by_default() {
        let transcript = SessionTranscript {
            header: None,
            entries: vec![
                SessionEntry::new_message(
                    "root".to_string(),
                    None,
                    "2026-06-24T12:00:00.000Z".to_string(),
                    Message::user("root"),
                ),
                SessionEntry::new_message(
                    "tool-call".to_string(),
                    Some("root".to_string()),
                    "2026-06-24T12:00:01.000Z".to_string(),
                    Message::assistant_blocks(vec![ContentBlock::ToolCall {
                        invocation: None,
                        id: "call-1".to_string(),
                        name: "read".to_string(),
                        arguments: serde_json::json!({}),
                        provider_data: serde_json::Value::Null,

                        provider_metadata: mimir_types::ProviderMetadata::default(),
                    }]),
                ),
                SessionEntry::new_message(
                    "active".to_string(),
                    Some("root".to_string()),
                    "2026-06-24T12:00:02.000Z".to_string(),
                    Message::user("active"),
                ),
            ],
            path: None,
        };
        let tree = tree_from(&transcript, &SessionLeafTarget::Entry("active".to_string()));
        let visible_ids = (0..tree.visible_len())
            .map(|index| tree.visible_row(index).unwrap().entry_id.as_str())
            .collect::<Vec<_>>();

        assert_eq!(visible_ids, ["root", "active"]);
    }

    #[test]
    fn assistant_with_text_remains_visible() {
        let transcript = SessionTranscript {
            header: None,
            entries: vec![
                SessionEntry::new_message(
                    "root".to_string(),
                    None,
                    "2026-06-24T12:00:00.000Z".to_string(),
                    Message::user("root"),
                ),
                SessionEntry::new_message(
                    "assistant".to_string(),
                    Some("root".to_string()),
                    "2026-06-24T12:00:01.000Z".to_string(),
                    Message::assistant_blocks(vec![
                        ContentBlock::Text {
                            text: "visible".to_string(),

                            provider_metadata: mimir_types::ProviderMetadata::default(),
                        },
                        ContentBlock::ToolCall {
                            invocation: None,
                            id: "call-1".to_string(),
                            name: "read".to_string(),
                            arguments: serde_json::json!({}),
                            provider_data: serde_json::Value::Null,

                            provider_metadata: mimir_types::ProviderMetadata::default(),
                        },
                    ]),
                ),
                SessionEntry::new_message(
                    "active".to_string(),
                    Some("root".to_string()),
                    "2026-06-24T12:00:02.000Z".to_string(),
                    Message::user("active"),
                ),
            ],
            path: None,
        };
        let tree = tree_from(&transcript, &SessionLeafTarget::Entry("active".to_string()));
        let visible_ids = (0..tree.visible_len())
            .map(|index| tree.visible_row(index).unwrap().entry_id.as_str())
            .collect::<Vec<_>>();

        assert_eq!(visible_ids, ["root", "active", "assistant"]);
    }

    #[test]
    fn active_empty_assistant_remains_visible() {
        let transcript = SessionTranscript {
            header: None,
            entries: vec![
                SessionEntry::new_message(
                    "root".to_string(),
                    None,
                    "2026-06-24T12:00:00.000Z".to_string(),
                    Message::user("root"),
                ),
                SessionEntry::new_message(
                    "active".to_string(),
                    Some("root".to_string()),
                    "2026-06-24T12:00:01.000Z".to_string(),
                    Message::assistant_blocks(vec![ContentBlock::ToolCall {
                        invocation: None,
                        id: "call-1".to_string(),
                        name: "read".to_string(),
                        arguments: serde_json::json!({}),
                        provider_data: serde_json::Value::Null,

                        provider_metadata: mimir_types::ProviderMetadata::default(),
                    }]),
                ),
            ],
            path: None,
        };
        let tree = tree_from(&transcript, &SessionLeafTarget::Entry("active".to_string()));

        assert_eq!(tree.visible_len(), 2);
        assert_eq!(tree.visible_row(1).unwrap().entry_id, "active");
    }

    #[test]
    fn abnormal_stop_empty_assistant_remains_visible() {
        let transcript = SessionTranscript {
            header: None,
            entries: vec![
                SessionEntry::new_message(
                    "root".to_string(),
                    None,
                    "2026-06-24T12:00:00.000Z".to_string(),
                    Message::user("root"),
                ),
                SessionEntry::new_message(
                    "assistant".to_string(),
                    Some("root".to_string()),
                    "2026-06-24T12:00:01.000Z".to_string(),
                    Message::assistant_with_metadata(
                        MessageContent::Blocks(vec![ContentBlock::ToolCall {
                            invocation: None,
                            id: "call-1".to_string(),
                            name: "read".to_string(),
                            arguments: serde_json::json!({}),
                            provider_data: serde_json::Value::Null,

                            provider_metadata: mimir_types::ProviderMetadata::default(),
                        }]),
                        MessageMetadata {
                            stop_reason: Some(StopReason::MaxTokens),
                            ..MessageMetadata::default()
                        },
                    ),
                ),
                SessionEntry::new_message(
                    "active".to_string(),
                    Some("root".to_string()),
                    "2026-06-24T12:00:02.000Z".to_string(),
                    Message::user("active"),
                ),
            ],
            path: None,
        };
        let tree = tree_from(&transcript, &SessionLeafTarget::Entry("active".to_string()));
        let visible_ids = (0..tree.visible_len())
            .map(|index| tree.visible_row(index).unwrap().entry_id.as_str())
            .collect::<Vec<_>>();

        assert_eq!(visible_ids, ["root", "active", "assistant"]);
    }
}
