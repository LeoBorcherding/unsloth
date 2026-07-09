//! cersei-tools: Tool trait, built-in tool implementations, and permission system.
#![warn(clippy::pedantic)]
#![expect(
    clippy::doc_markdown,
    clippy::duration_suboptimal_units,
    clippy::format_push_string,
    clippy::manual_let_else,
    clippy::map_unwrap_or,
    clippy::missing_errors_doc,
    clippy::must_use_candidate,
    clippy::needless_pass_by_value,
    clippy::non_std_lazy_statics,
    clippy::return_self_not_must_use,
    clippy::single_match_else,
    clippy::uninlined_format_args,
    clippy::unnecessary_literal_bound,
    reason = "cersei-tools has existing internal tool modules not yet pedantic-clean"
)]

pub mod anchor_edit;
mod anchored_document;
pub mod ask_user;
pub mod code_search;
pub mod config_tool;
mod context;
mod contract;
pub mod cron;
pub mod file_context;
pub mod file_create;
pub mod file_read;
pub mod glob_tool;
pub mod grep_tool;
pub mod intermediate_answer;
pub mod line_anchors;
pub mod lsp_tool;
pub mod notebook_edit;
mod output;
mod path_guidance;
pub mod permissions;
mod registry;
pub mod remote_trigger;
mod result;
mod runtime_state;

mod runtime_observation;
pub mod send_message;
pub mod shell;
pub mod skill_tool;
pub mod skills;
pub mod sleep;
pub mod status_update;
pub mod submit;
pub mod synthetic_output;

pub mod tasks;
#[cfg(test)]
pub(crate) mod test_support;
pub mod tool_names;
pub mod tool_presentation;
pub mod tool_primitives;
pub mod view_image;
pub mod web_fetch;
pub mod web_search;
pub mod worktree;

#[doc(inline)]
pub use context::{Extensions, ToolContext};
pub(crate) use contract::explicit_contract;
#[doc(inline)]
pub use contract::{PermissionLevel, Tool, ToolCategory, ToolContract, ToolExecute, ToolUseScope};
#[doc(inline)]
pub use file_context::{FileContextRecord, FileContextSource};
#[doc(inline)]
pub use output::{
    FileChangeFile, FileChangeHunk, FileChangeLine, FileChangeLineKind, FileChangeProfile,
    FileChangeStatus, FileReadEntry, FileReadProfile, RetrievalAnchor, RetrievalProfile,
    ToolOutputProfile,
};
#[doc(inline)]
pub use registry::{
    all, coding, filesystem, none, orchestration, planning, scheduling, shell, web,
};
#[doc(inline)]
pub use result::{ToolResult, ToolRetryPolicy};

#[doc(inline)]
pub use runtime_observation::{RuntimeObservation, RuntimeObservationKind};
#[doc(inline)]
pub use runtime_state::{
    ActiveShellProcess, BackgroundProcess, PlanFileArtifact, ShellState, ToolRuntimeState,
};
#[doc(inline)]
pub use tool_presentation::{
    ToolDisplayKind, ToolDisplayLabels, ToolPresentation, ToolPreviewPolicy, ToolResultState,
};
