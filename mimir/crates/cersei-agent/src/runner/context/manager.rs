use cersei_types::{Message, Result};

use crate::{
    Agent, context_analyzer::ContextAnalysis, contract::RequestGuidance, turn_mode::ModeSelection,
};

use super::super::{
    context_events::request_context_analysis, request, runtime_awareness::RuntimePromptContext,
};
use super::{VisibleAnchoredRead, ledger::ContextLedger, repair, tool_round::ContextToolRound};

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
    pub(in crate::runner) visible_anchored_reads: Vec<VisibleAnchoredRead>,
    pub(in crate::runner) tool_rounds: Vec<ContextToolRound>,
}

impl<'a> ContextManager<'a> {
    pub(in crate::runner) const fn new(agent: &'a Agent) -> Self {
        Self { agent }
    }

    pub(in crate::runner) fn build_request(
        &self,
        request_guidance: &[RequestGuidance],
        selection: &ModeSelection,

        runtime_context: Option<RuntimePromptContext>,
    ) -> Result<ContextRequestFrame> {
        let transcript_messages = self.agent.conversation.messages.lock().clone();
        let preliminary = request::build_completion_request_with_guidance(
            self.agent,
            transcript_messages,
            request_guidance.to_vec(),
            selection,
            runtime_context,
        );
        let (mut messages, outcome) = Self::frame_messages(preliminary.request.messages);
        crate::images::prepare_message_images(self.agent, &mut messages)?;
        let request_bundle = request::build_completion_request_with_guidance(
            self.agent,
            messages,
            request_guidance.to_vec(),
            selection,
            runtime_context,
        );
        let analysis = request_context_analysis(&request_bundle.request);

        Ok(ContextRequestFrame {
            request_bundle,
            analysis,
            outcome,
        })
    }

    pub(super) fn frame_messages(
        mut messages: Vec<Message>,
    ) -> (Vec<Message>, ContextFrameOutcome) {
        let mut outcome = ContextFrameOutcome::default();
        let mut rounds = ContextToolRound::from_messages(&messages);
        outcome.tool_rounds.clone_from(&rounds);

        let repair = repair::ensure_tool_results_follow_tool_use(&mut messages);
        rounds = ContextToolRound::from_messages(&messages);
        let mut final_ledger = ContextLedger::from_messages(&messages);
        if repair.repaired {
            final_ledger.visible_anchored_reads.clear();
        }
        outcome
            .visible_anchored_reads
            .clone_from(&final_ledger.visible_anchored_reads);
        outcome.tool_rounds = rounds;
        (messages, outcome)
    }
}
