//! Request-local interaction modes for build runs.

pub(crate) mod acceptance;

pub mod prompts;

pub mod router;
pub mod spec;
pub mod tool_policy;

pub use spec::code_task_selection;

pub use cersei_types::{
    BuildSubmode, ModeCandidates, ModeSelectionOrigin, SelectedMode, SessionMode, TurnMode,
};

/// Returns Mimir's default request mode for a coarse session mode.
#[must_use]
pub fn default_selection_for_session_mode(mode: SessionMode) -> ModeCandidates {
    match mode {
        SessionMode::Build => spec::default_build_selection(),
        SessionMode::Plan => ModeCandidates::single(TurnMode::Plan),
    }
}
