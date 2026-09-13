use mimir_types::{Message, Result};

use crate::{
    Agent, ExecutionController, context_analyzer::ContextAnalysis, contract::RequestGuidance,
    turn_mode::SelectedMode,
};

use super::super::{context_events::request_context_analysis, request, tool_output};
use super::{ledger::ContextLedger, repair};

pub(in crate::runner) struct ContextManager<'a> {
    agent: &'a Agent,
}

pub(in crate::runner) struct ContextRequestFrame {
    pub(in crate::runner) request_bundle: request::CompletionRequestBundle,
    pub(in crate::runner) analysis: ContextAnalysis,
    pub(in crate::runner) outcome: ContextFrameOutcome,
}

#[derive(Debug, Clone, Default)]
pub(in crate::runner) struct ContextFrameOutcome {
    pub(in crate::runner) ledger: ContextLedger,
}

impl<'a> ContextManager<'a> {
    pub(in crate::runner) const fn new(agent: &'a Agent) -> Self {
        Self { agent }
    }

    pub(in crate::runner) fn build_request(
        &self,
        request_guidance: &[RequestGuidance],
        selection: SelectedMode,

        prompt_context: Option<&mimir_tools::prompt_context::PromptContextSnapshot>,
        execution: &ExecutionController,
    ) -> Result<ContextRequestFrame> {
        let transcript_messages = self.agent.conversation.messages.lock().clone();
        let (mut messages, outcome) =
            Self::frame_messages(transcript_messages, &self.agent.runtime.tools.working_dir);

        tool_output::hydrate_artifact_recovery_paths_from_filesystem(
            &mut messages,
            self.agent.runtime.tools.artifact_filesystem.as_ref(),
        );
        crate::images::prepare_message_images(self.agent, &mut messages)?;
        let request_bundle = request::build_completion_request_with_prompt_context(
            self.agent,
            messages,
            request_guidance.to_vec(),
            selection,
            execution,
            prompt_context
                .cloned()
                .unwrap_or_else(|| self.agent.prompt_context.snapshot()),
        )?;
        let analysis = request_context_analysis(&request_bundle.request);

        Ok(ContextRequestFrame {
            request_bundle,
            analysis,
            outcome,
        })
    }

    pub(super) fn frame_messages(
        mut messages: Vec<Message>,
        working_dir: &std::path::Path,
    ) -> (Vec<Message>, ContextFrameOutcome) {
        let repair = repair::ensure_tool_results_follow_tool_use(&mut messages);
        let mut ledger = ContextLedger::from_messages(&messages, working_dir);
        if repair.repaired {
            ledger = ContextLedger::default();
        }
        (messages, ContextFrameOutcome { ledger })
    }
}
