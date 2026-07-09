use cersei_types::{CerseiError, Message, Result, StopReason, Usage};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use crate::{Agent, AgentOutput, events::AgentControl};

use super::{
    cancel::{self, ActiveRunGuard},
    compaction,
    context_events::emit_context_snapshot,
    context_frame, history,
};

const MANUAL_COMPACTION_TURN: u32 = 0;

pub(crate) async fn compact_context_streaming(
    agent: &Agent,
    event_tx: mpsc::Sender<crate::SessionEvent>,
    mut control_rx: mpsc::Receiver<AgentControl>,
    graceful_cancel: CancellationToken,
    custom_instructions: Option<String>,
) -> Result<AgentOutput> {
    let run_cancel = cancel::install_active_run_cancel(agent)?;
    let _active_run = ActiveRunGuard::new(agent);
    match cancel::poll_cancellation(&mut control_rx, &run_cancel, &graceful_cancel) {
        Some(cancel::CancellationKind::Graceful) => return Ok(cancelled_output(agent)),
        Some(cancel::CancellationKind::Hard) => return Err(CerseiError::Cancelled),
        None => {}
    }
    if cancel::hard_cancelled(agent, &run_cancel) {
        return Err(CerseiError::Cancelled);
    }
    if graceful_cancel.is_cancelled() {
        return Ok(cancelled_output(agent));
    }

    history::load_session_history_silent(agent).await?;
    let selection = context_frame::selection_for_current_session(agent);

    let runtime_context = None;
    let (mut request_bundle, mut analysis, _) =
        context_frame::build_analyzed_request(agent, &[], &selection, runtime_context)?;

    if let Some(pending_compaction) = tokio::select! {
        result = compaction::compact_context_for_request(
            agent,
            &event_tx,
            MANUAL_COMPACTION_TURN,
            custom_instructions.as_deref(),
            compaction::ContextCompactionRequest::new(
                &request_bundle.model,
                &analysis,
                request_bundle.message_count,

                None,
            ),
        ) => result?,
        () = graceful_cancel.cancelled() => {
            if cancel::hard_cancelled(agent, &run_cancel) {
                return Err(CerseiError::Cancelled);
            }
            return Ok(cancelled_output(agent));
        },
        () = agent.runtime.cancel_token.cancelled() => return Err(CerseiError::Cancelled),
        () = run_cancel.cancelled() => return Err(CerseiError::Cancelled),
    } {
        if cancel::hard_cancelled(agent, &run_cancel) {
            compaction::abort_pending_compaction(agent, pending_compaction);
            return Err(CerseiError::Cancelled);
        }
        if graceful_cancel.is_cancelled() {
            compaction::abort_pending_compaction(agent, pending_compaction);
            return Ok(cancelled_output(agent));
        }
        (request_bundle, analysis, _) =
            context_frame::build_analyzed_request(agent, &[], &selection, runtime_context)?;
        let completed = compaction::complete_preflight_compaction(
            agent,
            &event_tx,
            pending_compaction,
            &analysis,
            &run_cancel,
            &graceful_cancel,
        )
        .await;
        let completed = match completed {
            Ok(completed) => completed,
            Err(CerseiError::Cancelled)
                if graceful_cancel.is_cancelled()
                    && !cancel::hard_cancelled(agent, &run_cancel) =>
            {
                return Ok(cancelled_output(agent));
            }
            Err(error) => return Err(error),
        };
        if !completed {
            (request_bundle, analysis, _) =
                context_frame::build_analyzed_request(agent, &[], &selection, runtime_context)?;
        }
    } else {
        (request_bundle, analysis, _) =
            context_frame::build_analyzed_request(agent, &[], &selection, runtime_context)?;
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
    Ok(AgentOutput {
        message: Message::assistant(""),
        usage: Usage::default(),
        stop_reason: StopReason::EndTurn,
        turns: 0,
        tool_calls: Vec::new(),
    })
}

fn cancelled_output(agent: &Agent) -> AgentOutput {
    let response = super::request::cancelled_response(
        agent.model.model.as_deref().unwrap_or("claude-sonnet-4-6"),
    );
    AgentOutput {
        message: response.message,
        usage: response.usage,
        stop_reason: StopReason::Cancelled,
        turns: 0,
        tool_calls: Vec::new(),
    }
}
