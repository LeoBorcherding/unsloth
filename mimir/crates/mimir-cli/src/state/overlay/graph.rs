use crate::graph::{GraphSettings, GraphStatus};
use crate::session::ToolProfile;
use crate::state::selection;

#[derive(Debug, Clone)]
pub struct GraphOverlay {
    pub profile: ToolProfile,
    pub settings: GraphSettings,
    pub status: GraphStatus,
    pub selected: usize,
}

impl GraphOverlay {
    pub fn new(profile: ToolProfile, settings: GraphSettings, status: GraphStatus) -> Self {
        Self {
            profile,
            settings,
            status,
            selected: 0,
        }
    }

    pub const fn selected_item(&self) -> GraphOverlayItem {
        match self.selected {
            0 => GraphOverlayItem::Mode,
            _ => GraphOverlayItem::AutoIndex,
        }
    }

    pub fn select_previous(&mut self) {
        self.selected = selection::previous_index(self.selected, GRAPH_ITEM_COUNT);
    }

    pub fn select_next(&mut self) {
        self.selected = selection::next_index(self.selected, GRAPH_ITEM_COUNT);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GraphOverlayItem {
    Mode,
    AutoIndex,
}

const GRAPH_ITEM_COUNT: usize = 2;
