use crate::{
    Agent, context_analyzer::ContextAnalysis, contract::RequestGuidance, turn_mode::ModeSelection,
};

use cersei_types::Result;

use super::{
    context::ContextFrameOutcome, context::ContextManager, request,
    runtime_awareness::RuntimePromptContext,
};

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
