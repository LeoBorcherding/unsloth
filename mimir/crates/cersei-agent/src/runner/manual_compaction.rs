use cersei_types::{CerseiError, Message, Result, StopReason, Usage};
use tokio::sync::mpsc;

use crate::{Agent, AgentOutput, events::AgentControl};

use super::{
    cancel::{self, ActiveRunGuard},
    compaction,
    context_events::emit_context_snapshot,
    context_frame,
    context_frame::ContextFrameEvents,
    history,
};

const MANUAL_COMPACTION_TURN: u32 = 0;

pub(crate) async fn compact_context_streaming(
    agent: &Agent,
    event_tx: mpsc::Sender<crate::SessionEvent>,
    mut control_rx: mpsc::Receiver<AgentControl>,
    custom_instructions: Option<String>,
) -> Result<AgentOutput> {
    let run_cancel = cancel::install_active_run_cancel(agent)?;
    let _active_run = ActiveRunGuard::new(agent);
    cancel::handle_control_messages(&mut control_rx, &run_cancel)?;
    if agent.runtime.cancel_token.is_cancelled() {
        return Err(CerseiError::Cancelled);
    }

    history::load_session_history_silent(agent).await?;
    let selection = context_frame::selection_for_current_session(agent);
    let (mut request_bundle, mut analysis, mut outcome) =
        context_frame::build_analyzed_request(agent, &[], &selection);
    let _ = context_frame::emit_context_frame_compactions(
        agent,
        &event_tx,
        &outcome,
        ContextFrameEvents::Suppress,
    )
    .await;

    if let Some(pending_compaction) = compaction::compact_context_for_request(
        agent,
        &event_tx,
        MANUAL_COMPACTION_TURN,
        custom_instructions.as_deref(),
        compaction::ContextCompactionRequest::new(
            &request_bundle.model,
            &analysis,
            request_bundle.message_count,
            &request_bundle.request.messages,
        ),
    )
    .await?
    {
        (request_bundle, analysis, outcome) =
            context_frame::build_analyzed_request(agent, &[], &selection);
        let _ = context_frame::emit_context_frame_compactions(
            agent,
            &event_tx,
            &outcome,
            ContextFrameEvents::Suppress,
        )
        .await;
        if !compaction::complete_preflight_compaction(
            agent,
            &event_tx,
            pending_compaction,
            &analysis,
        )
        .await?
        {
            (request_bundle, analysis, outcome) =
                context_frame::build_analyzed_request(agent, &[], &selection);
            let _ = context_frame::emit_context_frame_compactions(
                agent,
                &event_tx,
                &outcome,
                ContextFrameEvents::Suppress,
            )
            .await;
        }
    } else {
        (request_bundle, analysis, outcome) =
            context_frame::build_analyzed_request(agent, &[], &selection);
        let _ = context_frame::emit_context_frame_compactions(
            agent,
            &event_tx,
            &outcome,
            ContextFrameEvents::Suppress,
        )
        .await;
    }

    emit_context_snapshot(
        agent,
        &event_tx,
        MANUAL_COMPACTION_TURN,
        &request_bundle.request.messages,
        &analysis,
        &request_bundle.model,
    )
    .await;
    history::checkpoint_session_history(agent).await?;

    Ok(AgentOutput {
        message: Message::assistant(""),
        usage: Usage::default(),
        stop_reason: StopReason::EndTurn,
        turns: 0,
        tool_calls: Vec::new(),
    })
}
