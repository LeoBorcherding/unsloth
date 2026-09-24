use crate::state::{next_choice_index, previous_choice_index};

/// A snapshot of the warnings store, oldest first.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WarningsOverlay {
    pub warnings: Vec<String>,
    pub selected: usize,
}

impl WarningsOverlay {
    pub const fn new(warnings: Vec<String>) -> Self {
        Self {
            warnings,
            selected: 0,
        }
    }

    pub const fn select_previous(&mut self) {
        self.selected = previous_choice_index(self.selected, self.warnings.len());
    }

    pub const fn select_next(&mut self) {
        self.selected = next_choice_index(self.selected, self.warnings.len());
    }
}
