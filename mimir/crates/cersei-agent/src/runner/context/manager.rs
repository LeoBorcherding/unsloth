use std::collections::HashMap;

use cersei_types::Message;

use crate::{
    Agent, context_analyzer::ContextAnalysis, contract::ContractNudge,
    events::ToolResultCompaction, turn_mode::ModeSelection,
};

use super::super::{context_events::request_context_analysis, request};
use super::{
    VisibleAnchoredRead,
    ledger::ContextLedger,
    pruning, repair,
    source_visibility::SourceVisibilityPolicy,
    tool_round::{ContextToolRound, protected_tool_round_result_indices},
    visibility::{
        ContextVisibilityUpdate, context_visibility_updates_from_messages, write_context_visibility,
    },
};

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
    pub(in crate::runner) compactions: Vec<ToolResultCompaction>,
    pub(in crate::runner) visible_anchored_reads: Vec<VisibleAnchoredRead>,
    pub(in crate::runner) visible_full_file_reads: Vec<cersei_tools::VisibleFullFileRead>,
    pub(in crate::runner) tool_rounds: Vec<ContextToolRound>,
    pub(in crate::runner) visibility_updates: Vec<ContextVisibilityUpdate>,
}

impl<'a> ContextManager<'a> {
    pub(in crate::runner) const fn new(agent: &'a Agent) -> Self {
        Self { agent }
    }

    pub(in crate::runner) fn build_request(
        &self,
        nudges: &[ContractNudge],
        selection: &ModeSelection,
    ) -> ContextRequestFrame {
        let transcript_messages = self.agent.conversation.messages.lock().clone();
        let preliminary = request::build_completion_request_with_nudges(
            self.agent,
            transcript_messages,
            nudges.to_vec(),
            selection,
        );
        let context_window = self.agent.provider.context_window(&preliminary.model);
        let (messages, outcome) = self.frame_messages(preliminary.request.messages, context_window);
        self.persist_visibility_updates(&outcome.visibility_updates);
        let request_bundle = request::build_completion_request_with_nudges(
            self.agent,
            messages,
            nudges.to_vec(),
            selection,
        );
        let analysis = request_context_analysis(&request_bundle.request);

        ContextRequestFrame {
            request_bundle,
            analysis,
            outcome,
        }
    }

    pub(super) fn frame_messages(
        &self,
        mut messages: Vec<Message>,
        context_window: u64,
    ) -> (Vec<Message>, ContextFrameOutcome) {
        let mut outcome = ContextFrameOutcome::default();
        let mut rounds = ContextToolRound::from_messages(&messages);
        outcome.tool_rounds.clone_from(&rounds);

        let protected_round_indices = protected_tool_round_result_indices(&rounds);
        let policy = SourceVisibilityPolicy::new(context_window);
        outcome
            .compactions
            .extend(policy.apply_source_visibility(&mut messages));

        let ledger = ContextLedger::from_messages(&messages, &protected_round_indices);
        outcome.compactions.extend(pruning::apply_value_pruning(
            &mut messages,
            &ledger,
            context_window,
            self.agent.runtime.tool_result_budget,
        ));

        let repair = repair::ensure_tool_results_follow_tool_use(&mut messages);
        if repair.repaired {
            outcome.compactions.push(repair::repair_compaction());
        }
        rounds = ContextToolRound::from_messages(&messages);
        let final_ledger =
            ContextLedger::from_messages(&messages, &protected_tool_round_result_indices(&rounds));
        outcome
            .visible_anchored_reads
            .clone_from(&final_ledger.visible_anchored_reads);
        outcome
            .visible_full_file_reads
            .clone_from(&final_ledger.visible_full_file_reads);
        outcome.tool_rounds = rounds;
        outcome.visibility_updates = context_visibility_updates_from_messages(&messages);
        (messages, outcome)
    }

    pub(super) fn persist_visibility_updates(&self, updates: &[ContextVisibilityUpdate]) {
        if updates.is_empty() {
            return;
        }
        let updates = updates
            .iter()
            .map(|update| (update.tool_call_id.as_str(), &update.visibility))
            .collect::<HashMap<_, _>>();
        let mut messages = self.agent.conversation.messages.lock();
        for message in messages.iter_mut() {
            let Message::ToolResult(result) = message else {
                continue;
            };
            let Some(visibility) = updates.get(result.tool_call_id.as_str()) else {
                continue;
            };
            write_context_visibility(&mut result.details, (*visibility).clone());
        }
    }
}
