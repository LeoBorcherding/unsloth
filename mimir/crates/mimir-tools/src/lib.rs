//! mimir-tools: Tool contracts, built-in implementations, and runtime primitives.
#![warn(clippy::pedantic)]
#![expect(
    clippy::format_push_string,
    clippy::map_unwrap_or,
    clippy::missing_errors_doc,
    clippy::must_use_candidate,
    clippy::needless_pass_by_value,
    clippy::uninlined_format_args,
    reason = "mimir-tools has existing internal tool modules not yet pedantic-clean"
)]

pub mod anchor_edit;
mod anchored_document;
pub mod ask_user;
mod boundary_signal;

pub mod catalog;
mod context;
mod contract;
pub mod file_context;
mod input_normalization;

pub mod file_read;
pub mod file_write;
pub mod glob_tool;
pub mod goal;
pub mod grep_tool;
pub mod intermediate_answer;
pub mod line_anchors;
mod output;
mod path_guidance;

pub mod prompt_context;
mod result;

mod retained_terminal;
mod runtime_state;

mod tool_updates;

mod runtime_observation;
pub mod shell;
pub mod skill_tool;
pub mod skills;
pub mod status_update;
pub mod submit;

#[cfg(test)]
pub(crate) mod test_support;
pub mod tool_names;
pub mod tool_presentation;
pub mod tool_primitives;
pub mod view_image;
mod web;
pub mod web_fetch;
pub mod web_search;

#[doc(inline)]
pub use boundary_signal::{BoundarySignal, BoundaryUpdate, BoundaryUpdates};
#[doc(inline)]
pub use catalog::{
    CommittedTool, PinnedTool, ToolCatalog, ToolCatalogBatch, ToolCatalogError,
    ToolCatalogSnapshot, ToolCatalogView, ToolContribution, ToolDescriptor, ToolFilter,
    ToolFilterContribution, ToolGeneration, ToolInspection, ToolOwner, ToolSuppression,
};

#[doc(inline)]
pub use context::{
    Extensions, InvocationDeadline, ShellOutputDelta, ShellOutputStream, ShellProcess,
    ShellProcessAdapter, ShellProcessAdapterHandle, ShellProcessHandle, ShellProcessLaunch,
    ShellProcessOutput, ToolContext,
};
#[doc(inline)]
pub use contract::{
    PermissionLevel, Tool, ToolContract, ToolUseScope, compact_contract, explicit_contract,
};
#[doc(inline)]
pub use file_context::{FileContextRecord, FileContextSource};
#[doc(inline)]
pub use output::{
    FileChangeContents, FileChangeFile, FileChangeHunk, FileChangeLine, FileChangeLineKind,
    FileChangeProfile, FileChangeStatus, FileReadEntry, FileReadProfile,
    MAX_FILE_CHANGE_CONTENT_BYTES, RetrievalAnchor, RetrievalProfile, ShellExecutionMetadata,
    ShellWaitOutcome, ToolOutputProfile,
};
pub use result::{ToolResult, ToolRetryPolicy};

#[doc(inline)]
pub use tool_updates::{ToolUpdate, ToolUpdateEmitter};

#[doc(inline)]
pub use mimir_types::{ValidationOutcome, WorkspaceMutation, WorkspaceRuntimeState};
#[doc(inline)]
pub use retained_terminal::{RetainedTerminalSnapshot, RetainedTerminalStatus};
#[doc(inline)]
pub use runtime_observation::{RuntimeObservation, RuntimeObservationKind};
#[doc(inline)]
pub use runtime_state::{PlanFileArtifact, ShellState, ToolRuntimeState};
#[doc(inline)]
pub use tool_presentation::{
    ToolDisplayKind, ToolLocation, ToolPresentation, ToolPresentationOverride, ToolPreviewPolicy,
    ToolResultState, ToolRowGroup, ToolRowStyle,
};
