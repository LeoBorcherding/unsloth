use crate::{
    Agent, ExecutionController, context_analyzer::ContextAnalysis, contract::RequestGuidance,
    turn_mode::SelectedMode,
};

use mimir_types::Result;

use super::{context::ContextManager, request};

pub(super) fn build_analyzed_request(
    agent: &Agent,
    request_guidance: &[RequestGuidance],
    selection: SelectedMode,

    prompt_context: Option<&mimir_tools::prompt_context::PromptContextSnapshot>,
    execution: &ExecutionController,
) -> Result<(request::CompletionRequestBundle, ContextAnalysis)> {
    let frame = ContextManager::new(agent).build_request(
        request_guidance,
        selection,
        prompt_context,
        execution,
    )?;
    Ok((frame.request_bundle, frame.analysis))
}
