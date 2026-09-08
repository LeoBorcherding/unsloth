use mimir_types::{Message, Role, StopReason};

use crate::{Agent, AgentOutput, ExecutionSummary, FinishedTool};

pub(super) async fn finalize_output(
    agent: &Agent,
    event_tx: &crate::SessionEventEmitter,
    stop_reason: StopReason,
    turns: u32,
    tool_calls: Vec<FinishedTool>,
    execution: ExecutionSummary,
    goal_closing_interruption: Option<String>,
) -> mimir_types::Result<AgentOutput> {
    let goal_completion = accepted_goal_completion(agent);
    let last_assistant = agent
        .conversation
        .messages
        .lock()
        .iter()
        .rev()
        .find(|message| message.role() == Role::Assistant)
        .cloned()
        .unwrap_or_else(|| Message::assistant(""));
    let fallback_reason = goal_closing_interruption.or_else(|| {
        goal_completion
            .as_ref()
            .filter(|_| {
                last_assistant
                    .get_text()
                    .is_none_or(|text| text.trim().is_empty())
            })
            .map(|_| "the closing response was empty".to_string())
    });
    let last_message = if let (Some(error), Some(completion)) =
        (fallback_reason.as_deref(), goal_completion.as_ref())
    {
        let message = Message::assistant(goal_closing_fallback(completion, error));
        // The authoritative closing is public history, not an output-only suffix.
        // Append once and announce its exact durable identity before Run::Complete.
        super::history::append_messages_with_outcome(agent, vec![message.clone()], event_tx)
            .await
            .map_err(|error| error.source)?;
        message
    } else {
        last_assistant
    };

    Ok(AgentOutput {
        message: last_message,
        usage: agent.conversation.cumulative_usage.lock().clone(),
        stop_reason,
        turns,
        tool_calls,
        execution,

        goal_completion,
    })
}

pub(super) fn accepted_goal_completion(agent: &Agent) -> Option<mimir_types::GoalCompletion> {
    agent
        .runtime
        .tool_extensions
        .get::<mimir_types::GoalContext>()
        .and_then(|goal| goal.controller.snapshot())
        .and_then(|record| {
            (record.phase == mimir_types::GoalPhase::Complete)
                .then_some(record.completion)
                .flatten()
        })
}

fn goal_closing_fallback(completion: &mimir_types::GoalCompletion, error: &str) -> String {
    format!(
        "Goal complete.\n\nOutcome: {}\nVerification: {}\n\nNote: The final closing response was interrupted ({error}); the accepted result above is authoritative.",
        completion.outcome, completion.verification
    )
}
