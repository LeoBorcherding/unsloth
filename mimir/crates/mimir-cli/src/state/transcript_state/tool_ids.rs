use std::collections::HashSet;

#[derive(Debug, Clone, Default)]
pub(super) struct ToolIdTracker {
    known_tool_ids: HashSet<String>,
    completed_tool_ids: HashSet<String>,
}

impl ToolIdTracker {
    pub(super) fn is_empty(&self) -> bool {
        self.known_tool_ids.is_empty() && self.completed_tool_ids.is_empty()
    }

    pub(super) fn has_seen(&self, id: &str) -> bool {
        !id.is_empty() && self.known_tool_ids.contains(id)
    }

    pub(super) fn is_completed(&self, id: &str) -> bool {
        !id.is_empty() && self.completed_tool_ids.contains(id)
    }

    pub(super) fn track(&mut self, id: &str) {
        if !id.is_empty() {
            self.known_tool_ids.insert(id.to_string());
        }
    }

    pub(super) fn complete(&mut self, id: &str) {
        if !id.is_empty() {
            self.completed_tool_ids.insert(id.to_string());
        }
    }

    pub(super) fn clear(&mut self) {
        self.known_tool_ids.clear();
        self.completed_tool_ids.clear();
    }
}
