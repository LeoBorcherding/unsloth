//! Plan mode runtime helpers.

use crate::ToolRuntimeState;

/// Check if plan mode is currently active for a session.
#[must_use]
pub fn is_plan_mode(runtime: &ToolRuntimeState, session_id: &str) -> bool {
    runtime.is_plan_mode(session_id)
}

/// Set plan mode state programmatically for a session.
pub fn set_plan_mode(runtime: &ToolRuntimeState, session_id: &str, active: bool) {
    runtime.set_plan_mode(session_id, active);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plan_mode_helpers_toggle_runtime_state() {
        let runtime = ToolRuntimeState::new();
        let session_id = "plan-session";

        set_plan_mode(&runtime, session_id, false);
        assert!(!is_plan_mode(&runtime, session_id));

        set_plan_mode(&runtime, session_id, true);
        assert!(is_plan_mode(&runtime, session_id));

        set_plan_mode(&runtime, session_id, false);
        assert!(!is_plan_mode(&runtime, session_id));
    }
}
