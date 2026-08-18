use crate::{
    Agent, ExecutionController, context_analyzer::ContextAnalysis, contract::RequestGuidance,
    turn_mode::SelectedMode,
};

use cersei_types::Result;

use super::{context::ContextFrameOutcome, context::ContextManager, request};

pub(super) fn build_analyzed_request(
    agent: &Agent,
    request_guidance: &[RequestGuidance],
    selection: SelectedMode,
    execution: &ExecutionController,
) -> Result<(
    request::CompletionRequestBundle,
    ContextAnalysis,
    ContextFrameOutcome,
)> {
    let frame = ContextManager::new(agent).build_request(request_guidance, selection, execution)?;
    Ok((frame.request_bundle, frame.analysis, frame.outcome))
}
