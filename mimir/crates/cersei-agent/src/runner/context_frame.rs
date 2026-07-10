use crate::{
    Agent,
    context_analyzer::ContextAnalysis,
    contract::RequestGuidance,
    turn_mode::{ModeSelection, default_selection_for_session_mode},
};

use cersei_types::Result;

use super::{
    context::ContextFrameOutcome, context::ContextManager, request,
    runtime_awareness::RuntimePromptContext,
};

pub(super) fn selection_for_current_session(agent: &Agent) -> ModeSelection {
    let session_mode = agent.mode();
    if let Some(selection) = agent
        .mode_selection()
        .filter(|selection| selection.compatible_with_session_mode(session_mode))
    {
        return selection;
    }

    default_selection_for_session_mode(session_mode)
}

pub(super) fn build_analyzed_request(
    agent: &Agent,
    request_guidance: &[RequestGuidance],
    selection: &ModeSelection,
    runtime_context: Option<RuntimePromptContext>,
) -> Result<(
    request::CompletionRequestBundle,
    ContextAnalysis,
    ContextFrameOutcome,
)> {
    let frame =
        ContextManager::new(agent).build_request(request_guidance, selection, runtime_context)?;
    Ok((frame.request_bundle, frame.analysis, frame.outcome))
}
