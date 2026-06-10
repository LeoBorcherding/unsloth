use crate::plan::PlanDocument;

use super::scroll::TranscriptScroll;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum PromptMode {
    #[default]
    Chat,
    Plan,
    Bash,
}

#[derive(Debug, Clone)]
pub struct PlanState {
    pub document: Option<PlanDocument>,
    pub view_open: bool,
    pub selected_tab: usize,
    scroll: TranscriptScroll,
    pub action: Option<PlanActionChooser>,
}

#[derive(Debug, Clone)]
pub struct PlanActionChooser {
    pub selected: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlanAction {
    Implement,
    ClearContextAndImplement,
    StayInPlan,
}

const PLAN_ACTIONS: &[PlanAction] = &[
    PlanAction::Implement,
    PlanAction::ClearContextAndImplement,
    PlanAction::StayInPlan,
];

impl PlanState {
    pub fn new() -> Self {
        Self {
            document: None,
            view_open: false,
            selected_tab: 0,
            scroll: TranscriptScroll::new(),
            action: None,
        }
    }

    pub fn has_document(&self) -> bool {
        self.document.is_some()
    }

    pub fn set_document(&mut self, document: PlanDocument) {
        self.document = Some(document);
        self.selected_tab = self.selected_tab.min(self.max_tab_index());
        self.scroll.scroll_to_top();
    }

    pub fn clear_document(&mut self) {
        self.document = None;
        self.view_open = false;
        self.selected_tab = 0;
        self.scroll.scroll_to_top();
        self.close_actions();
    }

    pub fn open_view(&mut self) {
        self.view_open = true;
    }

    pub fn close_view(&mut self) {
        self.view_open = false;
    }

    pub fn toggle_view(&mut self) {
        self.view_open = !self.view_open;
    }

    pub fn select_next_tab(&mut self) {
        let count = self.tab_count();
        if count == 0 {
            return;
        }
        self.select_tab((self.selected_tab + 1) % count);
    }

    pub fn select_previous_tab(&mut self) {
        let count = self.tab_count();
        if count == 0 {
            return;
        }
        let selected = if self.selected_tab == 0 {
            count - 1
        } else {
            self.selected_tab - 1
        };
        self.select_tab(selected);
    }

    pub fn select_tab(&mut self, index: usize) {
        let count = self.tab_count();
        if count == 0 {
            return;
        }
        self.selected_tab = index.min(count - 1);
        self.scroll.scroll_to_top();
    }

    pub fn tab_count(&self) -> usize {
        self.document
            .as_ref()
            .map(|document| document.sections.len())
            .unwrap_or_default()
    }

    pub fn scroll_offset(&self) -> u16 {
        self.scroll.offset()
    }

    pub fn scroll_offset_for_dimensions(&self, content_height: usize, viewport_height: u16) -> u16 {
        self.scroll
            .offset_for_dimensions(content_height, viewport_height)
    }

    pub fn update_scroll_dimensions(&mut self, content_height: usize, viewport_height: u16) {
        self.scroll
            .update_dimensions(content_height, viewport_height);
    }

    pub fn scroll_up(&mut self, rows: u16) {
        self.scroll.scroll_up(rows);
    }

    pub fn scroll_down(&mut self, rows: u16) {
        self.scroll.scroll_down(rows);
    }

    pub fn scroll_to_top(&mut self) {
        self.scroll.scroll_to_top();
    }

    pub fn scroll_to_bottom(&mut self) {
        self.scroll.scroll_to_bottom();
    }

    pub fn show_actions(&mut self) {
        self.action = Some(PlanActionChooser::new());
    }

    pub fn close_actions(&mut self) {
        self.action = None;
    }

    fn max_tab_index(&self) -> usize {
        self.tab_count().saturating_sub(1)
    }
}

impl Default for PlanState {
    fn default() -> Self {
        Self::new()
    }
}

impl PlanActionChooser {
    pub const fn new() -> Self {
        Self { selected: 0 }
    }

    pub fn selected_action(&self) -> PlanAction {
        PLAN_ACTIONS
            .get(self.selected)
            .copied()
            .unwrap_or(PlanAction::StayInPlan)
    }

    pub fn select_next(&mut self) {
        self.selected = (self.selected + 1) % PLAN_ACTIONS.len();
    }

    pub fn select_previous(&mut self) {
        self.selected = if self.selected == 0 {
            PLAN_ACTIONS.len() - 1
        } else {
            self.selected - 1
        };
    }

    pub const fn actions() -> &'static [PlanAction] {
        PLAN_ACTIONS
    }
}

impl Default for PlanActionChooser {
    fn default() -> Self {
        Self::new()
    }
}

impl PlanAction {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Implement => "Yes, implement this plan",
            Self::ClearContextAndImplement => "Yes, clear context and implement",
            Self::StayInPlan => "No, stay in Plan mode",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plan::PlanDocument;
    use std::path::PathBuf;

    #[test]
    fn tab_selection_wraps() {
        let mut state = PlanState::new();
        state.set_document(PlanDocument::new(
            "session-a".to_string(),
            "plan".to_string(),
            PathBuf::from("plan.md"),
            "# One\nA\n# Two\nB".to_string(),
        ));

        state.select_previous_tab();
        assert_eq!(state.selected_tab, 1);

        state.select_next_tab();
        assert_eq!(state.selected_tab, 0);
    }

    #[test]
    fn chooser_defaults_to_implement_and_wraps() {
        let mut chooser = PlanActionChooser::new();

        assert_eq!(chooser.selected_action(), PlanAction::Implement);
        chooser.select_previous();
        assert_eq!(chooser.selected_action(), PlanAction::StayInPlan);
    }
}
