use tokio::sync::mpsc;

use crate::{
    Agent,
    context_analyzer::ContextAnalysis,
    contract::ContractNudge,
    events::{SessionEvent, ToolEvent},
    turn_mode::{ModeSelection, default_selection_for_session_mode},
};

use super::{
    context::ContextFrameOutcome, context::ContextManager, context_events::emit_agent_event,
    request,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ContextFrameEvents {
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

    default_selection_for_session_mode(session_mode)
}

pub(super) fn build_analyzed_request(
    agent: &Agent,
    nudges: &[ContractNudge],
    selection: &ModeSelection,
) -> (
    request::CompletionRequestBundle,
    ContextAnalysis,
    ContextFrameOutcome,
) {
    let frame = ContextManager::new(agent).build_request(nudges, selection);
    (frame.request_bundle, frame.analysis, frame.outcome)
}

pub(super) async fn emit_context_frame_compactions(
    agent: &Agent,
    event_tx: &mpsc::Sender<SessionEvent>,
    outcome: &ContextFrameOutcome,
    events: ContextFrameEvents,
) -> bool {
    if events == ContextFrameEvents::Emit {
        for compaction in &outcome.compactions {
            emit_agent_event(
                agent,
                event_tx,
                SessionEvent::Tool(ToolEvent::ResultCompacted(compaction.clone())),
            )
            .await;
        }
    }
    !outcome.compactions.is_empty()
}
