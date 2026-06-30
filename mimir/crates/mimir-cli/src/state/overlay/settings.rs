use cersei_tools::web_search::WebSearchProvider;

use crate::session::ModelSettings;

const SETTINGS_ROW_COUNT: usize = 3;
const EFFORT_ROW: usize = 0;
const CONTEXT_WINDOW_ROW: usize = 1;
const WEB_SEARCH_ROW: usize = 2;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SettingsOverlay {
    pub selected: usize,
    pub model: ModelSettings,
    pub web_search_provider: WebSearchProvider,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SettingsChange {
    Model,
    WebSearchProvider,
}

impl SettingsOverlay {
    pub const fn new(model: ModelSettings, web_search_provider: WebSearchProvider) -> Self {
        Self {
            selected: 0,
            model,
            web_search_provider,
        }
    }

    pub const fn model_selection(&self) -> Option<usize> {
        if self.selected < WEB_SEARCH_ROW {
            Some(self.selected)
        } else {
            None
        }
    }

    pub const fn runtime_selection(&self) -> Option<usize> {
        if self.selected == WEB_SEARCH_ROW {
            Some(0)
        } else {
            None
        }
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

    pub fn decrease_selected(&mut self) -> Option<SettingsChange> {
        let change = match self.selected {
            EFFORT_ROW => {
                self.model.thinking_effort = self.model.thinking_effort.previous();
                SettingsChange::Model
            }
            CONTEXT_WINDOW_ROW => {
                self.model.decrease_context_window();
                SettingsChange::Model
            }
            WEB_SEARCH_ROW => {
                self.web_search_provider = self.web_search_provider.previous();
                SettingsChange::WebSearchProvider
            }
            _ => return None,
        };
        Some(change)
    }

    pub fn increase_selected(&mut self) -> Option<SettingsChange> {
        let change = match self.selected {
            EFFORT_ROW => {
                self.model.thinking_effort = self.model.thinking_effort.next();
                SettingsChange::Model
            }
            CONTEXT_WINDOW_ROW => {
                self.model.increase_context_window();
                SettingsChange::Model
            }
            WEB_SEARCH_ROW => {
                self.web_search_provider = self.web_search_provider.next();
                SettingsChange::WebSearchProvider
            }
            _ => return None,
        };
        Some(change)
    }
}
