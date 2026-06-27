//! Request-local interaction modes for build runs.

pub mod prompts;
pub mod router;
pub mod tool_policy;
pub mod types;

use cersei_types::SessionMode;

pub use types::{BuildSubmode, ModeSelection, ModeSelectionOrigin, TurnMode};

/// Returns Mimir's default request mode for a coarse session mode.
#[must_use]
pub fn default_selection_for_session_mode(mode: SessionMode) -> ModeSelection {
    ModeSelection::default_for_session_mode(mode)
}
