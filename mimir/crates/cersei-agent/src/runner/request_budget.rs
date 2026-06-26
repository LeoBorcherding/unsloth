use tokio::sync::mpsc;

use crate::{
    Agent, SessionMode,
    context_analyzer::ContextAnalysis,
    contract::ContractNudge,
    events::{SessionEvent, ToolEvent},
    turn_mode::{BuildSubmode, ModeFamily, ModeSelection, TurnMode},
};

use super::{
    compaction,
    context_events::{emit_agent_event, request_context_analysis},
    request, tool_output,
};

const TOOL_RESULT_CHARS_PER_TOKEN: u64 = 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ToolBudgetEvents {
    Emit,
    Suppress,
}

pub(super) fn selection_for_current_session(agent: &Agent) -> ModeSelection {
    let session_mode = agent.mode();
    if let Some(selection) = agent
        .mode_selection()
        .filter(|selection| selection.compatible_with_session_mode(session_mode))
    {
        return selection;
    }

    match session_mode {
        SessionMode::Plan => ModeSelection::single(TurnMode::Plan),
        SessionMode::Build => {
            ModeSelection::new(TurnMode::Build(BuildSubmode::Code), ModeFamily::CodeTask)
        }
    }
}

pub(super) fn build_analyzed_request(
    agent: &Agent,
    nudges: &[ContractNudge],
    selection: &ModeSelection,
) -> (request::CompletionRequestBundle, ContextAnalysis) {
    let messages = agent.conversation.messages.lock().clone();
    let request_bundle =
        request::build_completion_request_with_nudges(agent, messages, nudges.to_vec(), selection);
    let analysis = request_context_analysis(&request_bundle.request);
    (request_bundle, analysis)
}

pub(super) async fn apply_request_tool_result_budget(
    agent: &Agent,
    event_tx: &mpsc::Sender<SessionEvent>,
    request_bundle: &mut request::CompletionRequestBundle,
    analysis: &ContextAnalysis,
    events: ToolBudgetEvents,
) -> bool {
    let budget_chars = request_tool_result_budget_chars(
        agent,
        &request_bundle.model,
        analysis,
        request_bundle.request.max_tokens,
    );
    let compactions = tool_output::budget::apply_request_tool_result_budget(
        &mut request_bundle.request.messages,
        budget_chars,
    );
    if events == ToolBudgetEvents::Emit {
        for compaction in &compactions {
            emit_agent_event(
                agent,
                event_tx,
                SessionEvent::Tool(ToolEvent::ResultCompacted(compaction.clone())),
            )
            .await;
        }
    }
    !compactions.is_empty()
}

fn request_tool_result_budget_chars(
    agent: &Agent,
    model: &str,
    analysis: &ContextAnalysis,
    max_tokens: u32,
) -> usize {
    if analysis.tool_results_tokens == 0 {
        return agent.runtime.tool_result_budget;
    }

    let context_window = agent.provider.context_window(model);
    if context_window == 0 {
        return agent.runtime.tool_result_budget;
    }

    let target_tokens = compaction::compaction_trigger_tokens(
        context_window,
        u64::from(max_tokens),
        agent.runtime.compact_threshold,
    );
    let non_tool_tokens = analysis
        .total_tokens
        .saturating_sub(analysis.tool_results_tokens);
    let tool_budget_tokens = target_tokens.saturating_sub(non_tool_tokens);
    token_budget_to_chars(tool_budget_tokens).min(agent.runtime.tool_result_budget)
}

fn token_budget_to_chars(tokens: u64) -> usize {
    usize::try_from(tokens.saturating_mul(TOOL_RESULT_CHARS_PER_TOKEN)).unwrap_or(usize::MAX)
}
