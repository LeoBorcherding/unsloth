use cersei_agent::TreeSummaryMode;

use super::{
    TreeActionTarget, TreeForkSelection, TreeNavigationSelection, next_choice_index,
    previous_choice_index,
};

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
            target: self.target.target.clone(),
            summary,
            restore_prompt: self.target.restore_prompt.clone(),
        }
    }

    pub fn fork_selection(&self) -> TreeForkSelection {
        TreeForkSelection {
            target: self.target.target.clone(),
            restore_prompt: self.target.restore_prompt.clone(),
        }
    }
}

#[cfg(test)]
mod tests {
    use cersei_memory::SessionLeafTarget;

    use super::*;

    #[test]
    fn custom_summary_choice_carries_prompt() {
        let mut chooser = TreeActionChooser::new(TreeActionTarget {
            target: SessionLeafTarget::Entry("assistant-1".to_string()),
            restore_prompt: None,
        });
        chooser.select_index(2);

        let selection = chooser.navigation_selection(Some("focus on decisions".to_string()));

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
    fn root_user_row_target_restores_prompt_text() {
        let chooser = TreeActionChooser::new(TreeActionTarget {
            target: SessionLeafTarget::Root,
            restore_prompt: Some("edit this prompt".to_string()),
        });

        let selection = chooser.navigation_selection(None);

        assert_eq!(selection.target, SessionLeafTarget::Root);
        assert_eq!(selection.summary, TreeSummaryMode::None);
        assert_eq!(
            selection.restore_prompt.as_deref(),
            Some("edit this prompt")
        );
    }
}
