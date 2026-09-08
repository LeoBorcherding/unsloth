use mimir_types::{MimirError, Result};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use crate::{Agent, ExecutionController, SessionMode, events::AgentControl};

use super::{context_events::record_completed_model_turn, request};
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
    error: &MimirError,
    semantic_output: bool,
    retry_count: u32,
    stream_attempt_retried: bool,
) -> Option<RetryPlan> {
    if !error.is_retryable() {
        return None;
    }
    if matches!(error, MimirError::ProviderStream { .. }) {
        return (!stream_attempt_retried).then_some(RetryPlan {
            request: RetryRequest::Unchanged,
            attempt: 1,
            max_retries: request::STREAM_ATTEMPT_MAX_RETRIES,
        });
    }
    if semantic_output {
        return None;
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
    event_tx: &crate::SessionEventEmitter,
    control_rx: &mut mpsc::Receiver<AgentControl>,
    run_cancel: &CancellationToken,
    graceful_cancel: &CancellationToken,
    turn: u32,
    session_mode: SessionMode,
    model: &str,
    retry_count: &mut u32,
    stream_attempt_retried: &mut bool,
    retry_plan: Option<RetryPlan>,
    error: MimirError,
) -> Result<RetryRequest> {
    if error.is_context_limit() || retry_plan.is_none() {
        // A failed optional closing must not commit a synthetic provider error as
        // the answer. Run finalization publishes the accepted goal result instead.
        if super::output::accepted_goal_completion(agent).is_none() {
            let failed_response = request::provider_error_response(model, &error);
            record_completed_model_turn(agent, event_tx, turn, &failed_response, session_mode)
                .await?;
        }
        return Err(error);
    }
    let retry_plan = retry_plan.expect("retry plan checked above");

    match retry_plan.request {
        RetryRequest::Unchanged => *stream_attempt_retried = true,
        RetryRequest::Rebuild => *retry_count = retry_plan.attempt,
    }
    wait_for_retry(
        agent,
        event_tx,
        control_rx,
        run_cancel,
        graceful_cancel,
        retry_plan,
        &error,
    )
    .await?;
    Ok(retry_plan.request)
}

async fn wait_for_retry(
    agent: &Agent,
    event_tx: &crate::SessionEventEmitter,
    control_rx: &mut mpsc::Receiver<AgentControl>,
    run_cancel: &CancellationToken,
    graceful_cancel: &CancellationToken,
    retry_plan: RetryPlan,
    error: &MimirError,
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
    )
    .await
    {
        Ok(()) => Ok(()),
        Err(request::ModelAttemptError::Cancelled { .. }) => Err(MimirError::Cancelled),
        Err(request::ModelAttemptError::Boundary { .. }) => {
            unreachable!("retry waits do not carry execution grants")
        }
        Err(
            request::ModelAttemptError::Fatal(error)
            | request::ModelAttemptError::Failed { error, .. },
        ) => Err(error),
    }
}

pub(super) fn retry_refusal_reason(
    execution: &ExecutionController,
    error: &MimirError,
    retry_plan: RetryPlan,
) -> Option<String> {
    let delay = request::assistant_retry_wait_duration(error, retry_plan.attempt);
    (!execution.retry_fits(delay)).then(|| {
        format!(
            "Skipped provider retry {}: its {}ms delay plus the minimum attempt allowance would cross the hard deadline.",
            retry_plan.attempt,
            delay.as_millis(),
        )
    })
}
