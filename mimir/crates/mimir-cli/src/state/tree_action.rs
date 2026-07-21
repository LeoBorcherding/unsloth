use cersei_agent::TreeSummaryMode;

use super::{TreeActionTarget, TreeNavigationSelection, next_choice_index, previous_choice_index};

const TREE_ACTIONS: &[TreeActionChoice] = &[
    TreeActionChoice::ContinueHere,
    TreeActionChoice::SummarizeBranch,
    TreeActionChoice::CustomSummary,
    TreeActionChoice::ForkSession,
];

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TreeActionChooser {
    target: TreeActionTarget,
    selected: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TreeActionChoice {
    ContinueHere,
    SummarizeBranch,
    CustomSummary,
    ForkSession,
}

impl TreeActionChooser {
    pub fn new(target: TreeActionTarget) -> Self {
        Self {
            target,
            selected: 0,
        }
    }

    pub fn selected_action(&self) -> TreeActionChoice {
        TREE_ACTIONS
            .get(self.selected)
            .copied()
            .unwrap_or(TreeActionChoice::ContinueHere)
    }

    pub const fn selected_index(&self) -> usize {
        self.selected
    }

    pub fn selected_is_custom_summary(&self) -> bool {
        self.selected_action() == TreeActionChoice::CustomSummary
    }

    pub fn select_next(&mut self) {
        self.selected = next_choice_index(self.selected, TREE_ACTIONS.len());
    }

    pub fn select_previous(&mut self) {
        self.selected = previous_choice_index(self.selected, TREE_ACTIONS.len());
    }

    pub fn select_index(&mut self, index: usize) {
        self.selected = index.min(TREE_ACTIONS.len().saturating_sub(1));
    }

    pub const fn actions() -> &'static [TreeActionChoice] {
        TREE_ACTIONS
    }

    pub fn navigation_selection(&self, custom_prompt: Option<String>) -> TreeNavigationSelection {
        let summary = match self.selected_action() {
            TreeActionChoice::ContinueHere | TreeActionChoice::ForkSession => TreeSummaryMode::None,
            TreeActionChoice::SummarizeBranch => TreeSummaryMode::Summarize {
                custom_instructions: None,
            },
            TreeActionChoice::CustomSummary => TreeSummaryMode::Summarize {
                custom_instructions: custom_prompt.filter(|prompt| !prompt.trim().is_empty()),
            },
        };
        TreeNavigationSelection {
            selected_entry_id: self.target.selected_entry_id.clone(),
            summary,
        }
    }

    pub fn into_target(self) -> TreeActionTarget {
        self.target
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn custom_summary_choice_carries_prompt() {
        let mut chooser = TreeActionChooser::new(TreeActionTarget {
            selected_entry_id: "assistant-1".to_string(),
        });
        chooser.select_index(2);

        let selection = chooser.navigation_selection(Some("focus on decisions".to_string()));

        assert_eq!(selection.selected_entry_id, "assistant-1");
        assert_eq!(
            selection.summary,
            TreeSummaryMode::Summarize {
                custom_instructions: Some("focus on decisions".to_string())
            }
        );
    }

    #[test]
    fn root_user_row_selection_carries_selected_entry_id() {
        let chooser = TreeActionChooser::new(TreeActionTarget {
            selected_entry_id: "user-1".to_string(),
        });

        let selection = chooser.navigation_selection(None);

        assert_eq!(selection.selected_entry_id, "user-1");
        assert_eq!(selection.summary, TreeSummaryMode::None);
    }

    #[test]
    fn fork_choice_returns_original_target() {
        let target = TreeActionTarget {
            selected_entry_id: "tool-result-1".to_string(),
        };
        let chooser = TreeActionChooser::new(target.clone());

        assert_eq!(chooser.into_target(), target);
    }
}
