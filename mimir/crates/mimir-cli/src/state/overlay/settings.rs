use crate::session::ModelSettings;

const SETTINGS_ROW_COUNT: usize = 2;
const EFFORT_ROW: usize = 0;
const CONTEXT_WINDOW_ROW: usize = 1;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SettingsOverlay {
    pub selected: usize,
    pub model: ModelSettings,
}

impl SettingsOverlay {
    pub const fn new(model: ModelSettings) -> Self {
        Self { selected: 0, model }
    }

    pub fn select_previous(&mut self) {
        self.selected = if self.selected == 0 {
            SETTINGS_ROW_COUNT - 1
        } else {
            self.selected - 1
        };
    }

    pub fn select_next(&mut self) {
        self.selected = (self.selected + 1) % SETTINGS_ROW_COUNT;
    }

    pub fn decrease_selected(&mut self) {
        match self.selected {
            EFFORT_ROW => {
                self.model.thinking_effort = self.model.thinking_effort.previous();
            }
            CONTEXT_WINDOW_ROW => self.model.decrease_context_window(),
            _ => {}
        }
    }

    pub fn increase_selected(&mut self) {
        match self.selected {
            EFFORT_ROW => {
                self.model.thinking_effort = self.model.thinking_effort.next();
            }
            CONTEXT_WINDOW_ROW => self.model.increase_context_window(),
            _ => {}
        }
    }
}
