mod app_state;
mod choice_index;
mod conversation;
mod input_mode;
mod overlay_input;
mod plan;
mod stats_state;
mod status;
mod text_editor;
mod transcript_state;
mod tree_action;
mod view_state;

mod overlay;
mod prompt;
mod scroll;
mod selection;

pub use app_state::AppState;
pub(crate) use choice_index::{
    clamp as clamp_choice_index, next as next_choice_index, previous as previous_choice_index,
};
#[cfg(test)]
pub(crate) use conversation::PlanPreviewSection;
#[cfg(test)]
pub(crate) use conversation::ThinkingPart;
pub use conversation::{
    PlanReadyPreview, ShellTranscript, ToolCall, ToolContextVisibility, ToolContextVisibilityState,
    ToolStatus, Turn, TurnPart, TurnRole,
};
pub(crate) use conversation::{SubagentToolInput, ToolFinishedUpdate, ToolStartedUpdate};
pub use input_mode::InputMode;
pub(crate) use overlay::{
    AgentsAction, AgentsOverlay, AgentsRunMode, AgentsSection, SubagentSetting,
};
pub use overlay::{
    LoginField, LoginOverlay, LoginStage, ModelChoice, ModelOverlay, ModelOverlayAction,
    ModelOverlayMode, OAuthLoginMethod, Overlay, SessionsOverlay, SettingsChange, SettingsOverlay,
    TreeActionTarget, TreeForkSelection, TreeNavigationSelection, TreeOverlay,
};
pub(crate) use overlay_input::{OverlayEffect, OverlayInputAction};
pub(crate) use plan::PlanCompactionState;
pub use plan::{PlanAction, PlanActionChooser, PlanControlFocus, PlanState};
#[cfg(test)]
pub(crate) use prompt::LARGE_PASTE_CHAR_THRESHOLD;
pub use prompt::PromptComposer;
pub(crate) use prompt::{ReferenceToken, SubmittedPrompt};
pub(crate) use selection::{
    SelectionPoint, SelectionScrollDirection, SelectionSnapshot, TextSelection, TranscriptPoint,
    TranscriptSelectionSegment,
};
pub use stats_state::{CumulativeUsage, StatsState};
pub use status::StatusState;
pub use text_editor::TextEditor;
pub(crate) use text_editor::{TextEdit, TextEditKey, TextEditModifiers, normalize_paste_newlines};
#[cfg(test)]
pub(crate) use transcript_state::OptimisticUserTurn;
pub use transcript_state::{ActiveRequest, TranscriptExpansion, TranscriptState};
pub use tree_action::{TreeActionChoice, TreeActionChooser};
pub(crate) use view_state::InputSurface;
pub use view_state::ViewState;
