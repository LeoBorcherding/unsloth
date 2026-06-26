use cersei_types::{CerseiError, Message, Result, StopReason, Usage};
use tokio::sync::mpsc;

use crate::{Agent, AgentOutput, events::AgentControl};

use super::{
    cancel::{self, ActiveRunGuard},
    compaction,
    context_events::{emit_context_snapshot, request_context_analysis},
    history, request_budget,
    request_budget::ToolBudgetEvents,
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
    let selection = request_budget::selection_for_current_session(agent);
    let (mut request_bundle, mut analysis) =
        request_budget::build_analyzed_request(agent, &[], &selection);
    if request_budget::apply_request_tool_result_budget(
        agent,
        &event_tx,
        &mut request_bundle,
        &analysis,
        ToolBudgetEvents::Suppress,
    )
    .await
    {
        analysis = request_context_analysis(&request_bundle.request);
    }

    if let Some(pending_compaction) = compaction::compact_context_for_request(
        agent,
        &event_tx,
        MANUAL_COMPACTION_TURN,
        &request_bundle.model,
        &analysis,
        request_bundle.message_count,
        custom_instructions.as_deref(),
    )
    .await?
    {
        (request_bundle, analysis) = request_budget::build_analyzed_request(agent, &[], &selection);
        if request_budget::apply_request_tool_result_budget(
            agent,
            &event_tx,
            &mut request_bundle,
            &analysis,
            ToolBudgetEvents::Suppress,
        )
        .await
        {
            analysis = request_context_analysis(&request_bundle.request);
        }
        if !compaction::complete_preflight_compaction(
            agent,
            &event_tx,
            pending_compaction,
            &analysis,
        )
        .await?
        {
            (request_bundle, analysis) =
                request_budget::build_analyzed_request(agent, &[], &selection);
            if request_budget::apply_request_tool_result_budget(
                agent,
                &event_tx,
                &mut request_bundle,
                &analysis,
                ToolBudgetEvents::Suppress,
            )
            .await
            {
                analysis = request_context_analysis(&request_bundle.request);
            }
        }
    } else {
        (request_bundle, analysis) = request_budget::build_analyzed_request(agent, &[], &selection);
        if request_budget::apply_request_tool_result_budget(
            agent,
            &event_tx,
            &mut request_bundle,
            &analysis,
            ToolBudgetEvents::Suppress,
        )
        .await
        {
            analysis = request_context_analysis(&request_bundle.request);
        }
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
