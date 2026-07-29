use cersei_memory::{SessionAppendItem, SessionAppendParent};
use cersei_provider::CompletionResponse;
use cersei_types::{CerseiError, Result};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use crate::{
    Agent, ExecutionController, SessionMode,
    contract::RequestGuidance,
    events::{AgentControl, SessionEvent},
    turn_mode::tool_policy::ModelRequestKind,
};

use super::{context_events::record_completed_model_turn, guidance::guidance_trace_names, request};

#[derive(Clone, Copy)]

pub(super) enum RetryRequest {
    Unchanged,
    Rebuild,
}

#[derive(Clone, Copy)]
pub(super) struct RetryPlan {
    pub(super) request: RetryRequest,
    pub(super) attempt: u32,
    pub(super) max_retries: u32,
}

pub(super) fn retry_plan(
    error: &CerseiError,
    semantic_output: bool,
    retry_count: u32,
    silent_attempt_retried: bool,
) -> Option<RetryPlan> {
    if semantic_output || !error.is_retryable() {
        return None;
    }
    if matches!(error, CerseiError::ProviderStream { .. }) {
        return (!silent_attempt_retried).then_some(RetryPlan {
            request: RetryRequest::Unchanged,
            attempt: 1,
            max_retries: request::SILENT_ATTEMPT_MAX_RETRIES,
        });
    }
    request::can_retry_assistant(retry_count).then_some(RetryPlan {
        request: RetryRequest::Rebuild,
        attempt: retry_count.saturating_add(1),
        max_retries: request::ASSISTANT_RETRY_MAX_RETRIES,
    })
}

#[expect(
    clippy::too_many_arguments,
    reason = "retry handling needs explicit cancellation, event, turn, and attempt state"
)]
pub(super) async fn handle_failed_provider_attempt(
    agent: &Agent,
    event_tx: &mpsc::Sender<SessionEvent>,
    control_rx: &mut mpsc::Receiver<AgentControl>,
    run_cancel: &CancellationToken,
    graceful_cancel: &CancellationToken,
    turn: u32,
    session_mode: SessionMode,
    model: &str,
    retry_count: &mut u32,
    silent_attempt_retried: &mut bool,
    retry_plan: Option<RetryPlan>,
    error: CerseiError,
) -> Result<RetryRequest> {
    let failed_response = request::provider_error_response(model, &error);
    if error.is_context_limit() {
        record_completed_model_turn(agent, event_tx, turn, &failed_response, session_mode).await?;
        return Err(error);
    }
    let Some(retry_plan) = retry_plan else {
        record_completed_model_turn(agent, event_tx, turn, &failed_response, session_mode).await?;
        return Err(error);
    };

    match retry_plan.request {
        RetryRequest::Unchanged => *silent_attempt_retried = true,
        RetryRequest::Rebuild => *retry_count = retry_plan.attempt,
    }
    let removed_from_active_context = persist_retry_failed_attempt(agent, &failed_response).await?;
    wait_for_retry(
        agent,
        event_tx,
        control_rx,
        run_cancel,
        graceful_cancel,
        retry_plan,
        &error,
        removed_from_active_context,
    )
    .await?;
    Ok(retry_plan.request)
}

#[expect(
    clippy::too_many_arguments,
    reason = "retry waiting receives the active cancellation channels and retry facts"
)]
async fn wait_for_retry(
    agent: &Agent,
    event_tx: &mpsc::Sender<SessionEvent>,
    control_rx: &mut mpsc::Receiver<AgentControl>,
    run_cancel: &CancellationToken,
    graceful_cancel: &CancellationToken,
    retry_plan: RetryPlan,
    error: &CerseiError,
    removed_from_active_context: bool,
) -> Result<()> {
    match request::wait_before_assistant_retry(
        agent,
        event_tx,
        control_rx,
        run_cancel,
        graceful_cancel,
        retry_plan.attempt,
        retry_plan.max_retries,
        error,
        removed_from_active_context,
    )
    .await
    {
        Ok(()) => Ok(()),
        Err(request::ModelAttemptError::Cancelled { .. }) => Err(CerseiError::Cancelled),
        Err(request::ModelAttemptError::Boundary { .. }) => {
            unreachable!("retry waits do not carry execution grants")
        }
        Err(
            request::ModelAttemptError::EventDelivery(error)
            | request::ModelAttemptError::Failed { error, .. },
        ) => Err(error),
    }
}

pub(super) async fn persist_retry_failed_attempt(
    agent: &Agent,
    response: &CompletionResponse,
) -> Result<bool> {
    let (Some(memory), Some(session_id)) =
        (&agent.integrations.memory, &agent.conversation.session_id)
    else {
        return Ok(false);
    };
    let active_leaf = memory.active_leaf_target(session_id).await?;
    memory
        .append_entries(
            session_id,
            SessionAppendParent::Active,
            &[SessionAppendItem::Message(response.message.clone())],
        )
        .await
        .map_err(CerseiError::from)?;
    memory
        .set_active_leaf_target(session_id, active_leaf)
        .await?;
    Ok(true)
}

pub(super) fn retry_refusal_reason(
    execution: &ExecutionController,
    request_kind: ModelRequestKind,
    error: &CerseiError,
    retry_plan: RetryPlan,
) -> Option<String> {
    let delay = request::assistant_retry_wait_duration(error, retry_plan.attempt);
    (!execution.retry_fits(request_kind == ModelRequestKind::Finalization, delay)).then(|| {
        format!(
            "Skipped provider retry {}: its {}ms delay plus the minimum attempt allowance would cross the {} boundary.",
            retry_plan.attempt,
            delay.as_millis(),
            if request_kind == ModelRequestKind::Finalization {
                "hard deadline"
            } else {
                "finalization reserve"
            }
        )
    })
}

pub(super) fn enter_finalization(
    request_kind: &mut ModelRequestKind,
    request_guidance: &mut Vec<RequestGuidance>,
    guidance_names: &mut Vec<String>,
    reason: Option<String>,
) {
    *request_kind = ModelRequestKind::Finalization;
    request_guidance.retain(|guidance| !matches!(guidance, RequestGuidance::StatusReminder));
    request_guidance.push(RequestGuidance::Finalization);
    if let Some(reason) = reason {
        request_guidance.push(RequestGuidance::Custom(reason));
    }
    *guidance_names = guidance_trace_names(request_guidance);
}

pub(super) fn promote_to_finalization(
    execution: &ExecutionController,
    request_kind: &mut ModelRequestKind,
    request_guidance: &mut Vec<RequestGuidance>,
    guidance_names: &mut Vec<String>,
) {
    if *request_kind == ModelRequestKind::Ordinary && execution.snapshot().work_cutoff_reached {
        *request_kind = ModelRequestKind::Finalization;
        request_guidance.retain(|guidance| !matches!(guidance, RequestGuidance::StatusReminder));
        request_guidance.push(RequestGuidance::Finalization);
        *guidance_names = guidance_trace_names(request_guidance);
    }
}
