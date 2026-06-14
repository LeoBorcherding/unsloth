use cersei_hooks::{HookAction, HookContext, HookEvent};
use cersei_types::{CerseiError, Result, Usage};

use crate::Agent;

pub(super) async fn run_pre_model_hooks(agent: &Agent, turn: u32) -> Result<()> {
    let hook_ctx = HookContext {
        event: HookEvent::PreModelTurn,
        tool_name: None,
        tool_input: None,
        tool_result: None,
        tool_is_error: None,
        tool_batch: Vec::new(),
        turn,
        cumulative_cost_usd: agent
            .conversation
            .cumulative_usage
            .lock()
            .cost_usd
            .unwrap_or(0.0),
        message_count: agent.conversation.messages.lock().len(),
    };
    match cersei_hooks::run_hooks(&agent.integrations.hooks, &hook_ctx).await {
        HookAction::Block(reason) => {
            Err(CerseiError::Provider(format!("Blocked by hook: {reason}")))
        }
        HookAction::Continue | HookAction::ModifyInput(_) => Ok(()),
    }
}

pub(super) async fn run_post_model_hooks(
    agent: &Agent,
    turn: u32,
    cumulative: &Usage,
) -> Result<()> {
    let hook_ctx = HookContext {
        event: HookEvent::PostModelTurn,
        tool_name: None,
        tool_input: None,
        tool_result: None,
        tool_is_error: None,
        tool_batch: Vec::new(),
        turn,
        cumulative_cost_usd: cumulative.cost_usd.unwrap_or(0.0),
        message_count: agent.conversation.messages.lock().len(),
    };
    match cersei_hooks::run_hooks(&agent.integrations.hooks, &hook_ctx).await {
        HookAction::Block(reason) => {
            Err(CerseiError::Provider(format!("Blocked by hook: {reason}")))
        }
        HookAction::Continue | HookAction::ModifyInput(_) => Ok(()),
    }
}

pub(super) async fn run_turns_elapsed_hooks(agent: &Agent, turn: u32, cumulative: &Usage) {
    if turn == 0 || !turn.is_multiple_of(agent.runtime.turns_elapsed_cadence) {
        return;
    }

    let cadence_ctx = HookContext {
        event: HookEvent::TurnsElapsed,
        tool_name: None,
        tool_input: None,
        tool_result: None,
        tool_is_error: None,
        tool_batch: Vec::new(),
        turn,
        cumulative_cost_usd: cumulative.cost_usd.unwrap_or(0.0),
        message_count: agent.conversation.messages.lock().len(),
    };
    let _ = cersei_hooks::run_hooks(&agent.integrations.hooks, &cadence_ctx).await;
}
