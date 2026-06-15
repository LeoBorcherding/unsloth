use crate::codebase::{CodebaseSettings, CodebaseStatus};
use crate::state::selection;

#[derive(Debug, Clone)]
pub struct CodebaseOverlay {
    pub settings: CodebaseSettings,
    pub status: CodebaseStatus,
    pub selected: usize,
}

impl CodebaseOverlay {
    pub fn new(settings: CodebaseSettings, status: CodebaseStatus) -> Self {
        Self {
            settings,
            status,
            selected: 0,
        }
    }

    pub const fn selected_item(&self) -> CodebaseOverlayItem {
        match self.selected {
            0 => CodebaseOverlayItem::Enabled,
            _ => CodebaseOverlayItem::AutoIndex,
        }
    }

    pub fn select_previous(&mut self) {
        self.selected = selection::previous_index(self.selected, CODEBASE_ITEM_COUNT);
    }

    pub fn select_next(&mut self) {
        self.selected = selection::next_index(self.selected, CODEBASE_ITEM_COUNT);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CodebaseOverlayItem {
    Enabled,
    AutoIndex,
}

const CODEBASE_ITEM_COUNT: usize = 2;
