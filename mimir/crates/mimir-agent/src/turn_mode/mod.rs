//! Turn modes: the Build submodes and Plan, their runtime contracts, and tool policy.

pub(crate) mod acceptance;

pub(crate) mod plan;
pub mod prompts;

pub mod router;
pub mod spec;
pub(crate) mod tool_policy;

pub use spec::code_task_selection;

pub use mimir_types::{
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
