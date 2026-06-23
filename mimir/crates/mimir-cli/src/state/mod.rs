mod app_state;
pub(crate) mod choice_index;
mod conversation;
mod input_mode;
mod overlay_input;
mod permission;
mod plan;
mod stats_state;
mod status;
mod transcript_state;
mod view_state;

pub mod overlay;
pub mod prompt;
pub(crate) mod scroll;
pub(crate) mod selection;

pub use app_state::AppState;
pub use conversation::{
    ActiveRequest, BashTranscript, PlanReadyPreview, ToolCall, ToolStatus, Turn, TurnPart, TurnRole,
};
pub(crate) use conversation::{ToolFinishedUpdate, ToolStartedUpdate};
pub use input_mode::InputMode;
pub use overlay::{
    LoginField, LoginOverlay, LoginStage, ModelChoice, ModelOverlay, ModelOverlayAction,
    ModelOverlayMode, Overlay, ProviderStatus, SessionsOverlay,
};
pub(crate) use overlay_input::{OverlayEffect, OverlayInputAction};
pub(crate) use permission::{PendingPermissionRequest, PermissionApprovalAction, PermissionState};
pub use plan::{PlanAction, PlanActionChooser, PlanControlFocus, PlanProtocolState, PlanState};
pub use prompt::PromptEditor;
pub(crate) use prompt::{ReferenceToken, SubmittedPrompt};
pub(crate) use selection::{SelectionPoint, SelectionSnapshot, TextSelection};
pub use stats_state::StatsState;
pub use status::StatusState;
pub use transcript_state::{TranscriptExpansion, TranscriptState};
pub(crate) use view_state::InputSurface;
pub use view_state::ViewState;
