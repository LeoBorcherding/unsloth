use crate::{
    Agent, ExecutionController,
    context_analyzer::ContextAnalysis,
    contract::RequestGuidance,
    turn_mode::{ModeSelection, tool_policy::ModelRequestKind},
};

use cersei_types::Result;

use super::{context::ContextFrameOutcome, context::ContextManager, request};

pub(super) fn build_analyzed_request(
    agent: &Agent,
    request_guidance: &[RequestGuidance],
    selection: &ModeSelection,
    execution: &ExecutionController,
    request_kind: ModelRequestKind,
) -> Result<(
    request::CompletionRequestBundle,
    ContextAnalysis,
    ContextFrameOutcome,
)> {
    let frame = ContextManager::new(agent).build_request(
        request_guidance,
        selection,
        execution,
        request_kind,
    )?;
    Ok((frame.request_bundle, frame.analysis, frame.outcome))
}
