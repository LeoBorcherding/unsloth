use std::collections::{HashMap, HashSet};

use cersei::TreeSummaryMode;
use cersei::memory::{SessionLeafTarget, SessionTranscript, SessionTreeRow, SessionTreeRowKind};

use crate::state::choice_index;
use crate::state::{TextEdit, TextEditKey, TextEditModifiers, TextEditor};

const TREE_ACTION_CHOICES: [TreeActionChoice; 4] = [
    TreeActionChoice::ContinueHere,
    TreeActionChoice::Summarize,
    TreeActionChoice::SummarizeCustom,
    TreeActionChoice::ForkSession,
];
const CUSTOM_PROMPT_CHAR_LIMIT: usize = 1_000;

#[derive(Debug, Clone)]
pub struct TreeOverlay {
    pub rows: Vec<SessionTreeRow>,
    pub selected: usize,
    pub mode: TreeOverlayMode,
    pub action_selected: usize,
    pub custom_prompt: TextEditor,
    pub error: Option<String>,
    folded_entry_ids: HashSet<String>,
    visible_indices: Vec<usize>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TreeOverlayMode {
    Browse,
    ChooseSummary,
    EditCustomPrompt,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TreeActionChoice {
    ContinueHere,
    Summarize,
    SummarizeCustom,
    ForkSession,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TreeNavigationSelection {
    pub target: SessionLeafTarget,
    pub summary: TreeSummaryMode,
    pub restore_prompt: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TreeForkSelection {
    pub target: SessionLeafTarget,
    pub restore_prompt: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TreeOverlaySubmit {
    Navigate(TreeNavigationSelection),
    Fork(TreeForkSelection),
}

impl TreeOverlay {
    pub fn new(transcript: &SessionTranscript, active_target: &SessionLeafTarget) -> Self {
        match transcript.tree_rows(active_target) {
            Ok(rows) => {
                let mut overlay = Self {
                    rows,
                    selected: 0,
                    mode: TreeOverlayMode::Browse,
                    action_selected: 0,
                    custom_prompt: TextEditor::new(),
                    error: None,
                    folded_entry_ids: HashSet::new(),
                    visible_indices: Vec::new(),
                };
                overlay.rebuild_visible_indices(None);
                if let Some(active_index) = overlay
                    .visible_indices
                    .iter()
                    .position(|row_index| overlay.rows[*row_index].is_active_leaf)
                {
                    overlay.selected = active_index;
                }
                overlay
            }
            Err(error) => Self::with_error(error.to_string()),
        }
    }

    pub fn with_error(error: impl Into<String>) -> Self {
        Self {
            rows: Vec::new(),
            selected: 0,
            mode: TreeOverlayMode::Browse,
            action_selected: 0,
            custom_prompt: TextEditor::new(),
            error: Some(error.into()),
            folded_entry_ids: HashSet::new(),
            visible_indices: Vec::new(),
        }
    }

    pub fn visible_len(&self) -> usize {
        self.visible_indices.len()
    }

    pub fn visible_row(&self, visible_index: usize) -> Option<&SessionTreeRow> {
        self.visible_indices
            .get(visible_index)
            .and_then(|row_index| self.rows.get(*row_index))
    }

    pub fn selected_row(&self) -> Option<&SessionTreeRow> {
        self.visible_row(self.selected)
    }

    pub fn selected_action_choice(&self) -> TreeActionChoice {
        TREE_ACTION_CHOICES
            .get(self.action_selected)
            .copied()
            .unwrap_or(TreeActionChoice::ContinueHere)
    }

    pub fn is_folded(&self, entry_id: &str) -> bool {
        self.folded_entry_ids.contains(entry_id)
    }

    pub fn fold_selected(&mut self) -> bool {
        let Some(row) = self.selected_row() else {
            return false;
        };
        if row.child_count == 0 {
            return false;
        }
        let entry_id = row.entry_id.clone();
        if !self.folded_entry_ids.insert(entry_id.clone()) {
            return false;
        }
        self.rebuild_visible_indices(Some(&entry_id));
        true
    }

    pub fn unfold_selected(&mut self) -> bool {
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

    pub fn fork_selection(&self) -> Option<TreeForkSelection> {
        let (target, restore_prompt) = self.target_and_restore_prompt()?;
        Some(TreeForkSelection {
            target,
            restore_prompt,
        })
    }

    fn rebuild_visible_indices(&mut self, prefer_entry_id: Option<&str>) {
        let previous_entry_id = prefer_entry_id
            .map(ToString::to_string)
            .or_else(|| self.selected_row().map(|row| row.entry_id.clone()));
        self.visible_indices.clear();

        let parent_by_id = self
            .rows
            .iter()
            .map(|row| (row.entry_id.as_str(), row.parent_id.as_deref()))
            .collect::<HashMap<_, _>>();
        for (index, row) in self.rows.iter().enumerate() {
            if !self.has_folded_ancestor(row, &parent_by_id) {
                self.visible_indices.push(index);
            }
        }

        self.selected = previous_entry_id
            .as_deref()
            .and_then(|entry_id| {
                self.visible_indices
                    .iter()
                    .position(|row_index| self.rows[*row_index].entry_id == entry_id)
            })
            .unwrap_or_else(|| {
                self.selected
                    .min(self.visible_indices.len().saturating_sub(1))
            });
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

    fn target_and_restore_prompt(&self) -> Option<(SessionLeafTarget, Option<String>)> {
        let row = self.selected_row()?;
        if row.kind == SessionTreeRowKind::User {
            Some((
                SessionLeafTarget::from_entry_id(row.parent_id.clone()),
                row.prompt_text.clone(),
            ))
        } else {
            Some((SessionLeafTarget::Entry(row.entry_id.clone()), None))
        }
    }

    pub(crate) fn move_custom_prompt_left(&mut self) {
        self.apply_custom_prompt_edit(TextEdit::new(
            TextEditKey::Left,
            TextEditModifiers::new(false, false, false),
        ));
    }

    pub(crate) fn move_custom_prompt_right(&mut self) {
        self.apply_custom_prompt_edit(TextEdit::new(
            TextEditKey::Right,
            TextEditModifiers::new(false, false, false),
        ));
    }

    pub fn select_previous(&mut self) {
        match self.mode {
            TreeOverlayMode::Browse => {
                self.selected = choice_index::previous(self.selected, self.visible_indices.len());
            }
            TreeOverlayMode::ChooseSummary => {
                self.action_selected =
                    choice_index::previous(self.action_selected, TREE_ACTION_CHOICES.len());
            }
            TreeOverlayMode::EditCustomPrompt => {}
        }
    }

    pub fn select_next(&mut self) {
        match self.mode {
            TreeOverlayMode::Browse => {
                self.selected = choice_index::next(self.selected, self.visible_indices.len());
            }
            TreeOverlayMode::ChooseSummary => {
                self.action_selected =
                    choice_index::next(self.action_selected, TREE_ACTION_CHOICES.len());
            }
            TreeOverlayMode::EditCustomPrompt => {}
        }
    }

    pub fn back(&mut self) -> bool {
        match self.mode {
            TreeOverlayMode::Browse => false,
            TreeOverlayMode::ChooseSummary => {
                self.mode = TreeOverlayMode::Browse;
                true
            }
            TreeOverlayMode::EditCustomPrompt => {
                self.mode = TreeOverlayMode::ChooseSummary;
                true
            }
        }
    }

    pub fn activate(&mut self) -> Option<TreeOverlaySubmit> {
        match self.mode {
            TreeOverlayMode::Browse => {
                if self.selected_row().is_some() {
                    self.mode = TreeOverlayMode::ChooseSummary;
                }
                None
            }
            TreeOverlayMode::ChooseSummary => match self.selected_action_choice() {
                TreeActionChoice::SummarizeCustom => {
                    self.mode = TreeOverlayMode::EditCustomPrompt;
                    None
                }
                TreeActionChoice::ForkSession => self.fork_selection().map(TreeOverlaySubmit::Fork),
                choice => self.navigation_selection(choice, None),
            },
            TreeOverlayMode::EditCustomPrompt => {
                let prompt = self.custom_prompt.text();
                self.navigation_selection(TreeActionChoice::SummarizeCustom, Some(prompt))
            }
        }
    }

    pub(crate) fn apply_custom_prompt_edit(&mut self, edit: crate::state::TextEdit) {
        if self.mode != TreeOverlayMode::EditCustomPrompt {
            return;
        }
        self.custom_prompt.apply_edit(edit);
        let text = self.custom_prompt.text();
        if text.chars().count() <= CUSTOM_PROMPT_CHAR_LIMIT {
            return;
        }
        let trimmed = text
            .chars()
            .take(CUSTOM_PROMPT_CHAR_LIMIT)
            .collect::<String>();
        self.custom_prompt.clear();
        self.custom_prompt.insert_str(&trimmed);
    }

    pub fn insert_paste_text(&mut self, text: &str) -> bool {
        if self.mode != TreeOverlayMode::EditCustomPrompt {
            return false;
        }
        let remaining =
            CUSTOM_PROMPT_CHAR_LIMIT.saturating_sub(self.custom_prompt.text().chars().count());
        self.custom_prompt
            .insert_str(&text.chars().take(remaining).collect::<String>());
        true
    }

    fn navigation_selection(
        &self,
        choice: TreeActionChoice,
        custom_prompt: Option<String>,
    ) -> Option<TreeOverlaySubmit> {
        let (target, restore_prompt) = self.target_and_restore_prompt()?;
        let summary = match choice {
            TreeActionChoice::ContinueHere => TreeSummaryMode::None,
            TreeActionChoice::Summarize => TreeSummaryMode::Summarize {
                custom_instructions: None,
            },
            TreeActionChoice::SummarizeCustom => TreeSummaryMode::Summarize {
                custom_instructions: custom_prompt.filter(|prompt| !prompt.trim().is_empty()),
            },
            TreeActionChoice::ForkSession => {
                return self.fork_selection().map(TreeOverlaySubmit::Fork);
            }
        };
        Some(TreeOverlaySubmit::Navigate(TreeNavigationSelection {
            target,
            summary,
            restore_prompt,
        }))
    }
}

#[cfg(test)]
mod tests {
    use cersei::memory::{SessionEntry, SessionTranscript};
    use cersei::types::Message;

    use super::*;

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
    fn selecting_user_row_targets_parent_and_restores_prompt_text() {
        let transcript = test_transcript();
        let mut tree = TreeOverlay::new(
            &transcript,
            &SessionLeafTarget::Entry("assistant-1".to_string()),
        );
        tree.selected = 0;

        assert_eq!(tree.selected_row().unwrap().entry_id, "user-1");
        assert!(tree.activate().is_none());
        let selection = match tree.activate().expect("summary choice should navigate") {
            TreeOverlaySubmit::Navigate(selection) => selection,
            TreeOverlaySubmit::Fork(_) => panic!("continue action should navigate"),
        };

        assert_eq!(selection.target, SessionLeafTarget::Root);
        assert_eq!(selection.summary, TreeSummaryMode::None);
        assert_eq!(
            selection.restore_prompt.as_deref(),
            Some("edit this prompt")
        );
    }

    #[test]
    fn custom_summary_choice_carries_editor_prompt() {
        let transcript = test_transcript();
        let mut tree = TreeOverlay::new(
            &transcript,
            &SessionLeafTarget::Entry("assistant-1".to_string()),
        );

        assert!(tree.activate().is_none());
        tree.action_selected = 2;
        assert!(tree.activate().is_none());
        assert_eq!(tree.mode, TreeOverlayMode::EditCustomPrompt);
        tree.custom_prompt.insert_str("focus on decisions");

        let selection = match tree.activate().expect("custom prompt should navigate") {
            TreeOverlaySubmit::Navigate(selection) => selection,
            TreeOverlaySubmit::Fork(_) => panic!("custom summary should navigate"),
        };

        assert_eq!(
            selection.target,
            SessionLeafTarget::Entry("assistant-1".to_string())
        );
        assert_eq!(
            selection.summary,
            TreeSummaryMode::Summarize {
                custom_instructions: Some("focus on decisions".to_string())
            }
        );
        assert_eq!(selection.restore_prompt, None);
    }

    #[test]
    fn custom_prompt_editor_keeps_summary_action_selected() {
        let transcript = test_transcript();
        let mut tree = TreeOverlay::new(
            &transcript,
            &SessionLeafTarget::Entry("assistant-1".to_string()),
        );
        tree.activate();
        tree.action_selected = 2;
        tree.activate();

        tree.select_next();
        tree.select_previous();

        assert_eq!(tree.mode, TreeOverlayMode::EditCustomPrompt);
        assert_eq!(
            tree.selected_action_choice(),
            TreeActionChoice::SummarizeCustom
        );
    }

    #[test]
    fn folding_hides_descendants_without_changing_selection_target() {
        let transcript = test_transcript();
        let mut tree = TreeOverlay::new(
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
        let mut tree = TreeOverlay::new(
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
}
