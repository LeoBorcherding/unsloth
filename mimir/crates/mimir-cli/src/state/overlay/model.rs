use crate::session::ModelSettings;

#[derive(Debug, Clone)]
pub struct ModelOverlay {
    pub settings: ModelSettings,
    pub selected: usize,
}

impl ModelOverlay {
    pub fn new(settings: ModelSettings) -> Self {
        Self {
            settings,
            selected: 0,
        }
    }

    pub const fn selected_item(&self) -> ModelOverlayItem {
        ModelOverlayItem::ContextWindow
    }

    pub fn increase_context_window(&mut self) {
        self.settings.increase_context_window();
    }

    pub fn decrease_context_window(&mut self) {
        self.settings.decrease_context_window();
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelOverlayItem {
    ContextWindow,
}
