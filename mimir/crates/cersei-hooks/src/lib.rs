//! Mimir runtime hooks.
//!
//! Hooks cover concrete tool execution and narrow model-turn lifecycle points.
//!
//! The lifecycle surface is observe-only so hooks can audit prompt and model flow
//! without becoming a generic agent middleware system.

use async_trait::async_trait;
use cersei_types::{StopReason, Usage};
use serde::{Deserialize, Serialize};
use serde_json::Value;

// ─── Hook trait ──────────────────────────────────────────────────────────────

#[async_trait]
pub trait Hook: Send + Sync {
    /// Which events this hook handles.
    fn events(&self) -> &[HookEvent];

    /// Called when a matching event fires. Returns an action to control flow.
    async fn on_event(&self, ctx: &HookContext) -> HookAction;

    /// Optional name for logging/debugging.
    #[allow(clippy::unnecessary_literal_bound)]
    fn name(&self) -> &str {
        "unnamed-hook"
    }
}

// ─── Hook events ─────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "PascalCase")]
pub enum HookEvent {
    TurnStart,
    BeforeModelRequest,
    AfterModelResponse,
    TurnComplete,
    PreToolUse,
    PostToolUse,
    PostToolBatch,
}

/// One completed tool result included in a batch hook.
#[derive(Debug, Clone)]
pub struct HookToolResult {
    pub tool_name: String,
    pub tool_input: Value,
    pub tool_result: String,
    pub tool_is_error: bool,
}

/// Model request or response metadata for lifecycle hooks.
#[derive(Debug, Clone, Default)]
pub struct HookModelMetadata {
    pub model: Option<String>,
    pub token_estimate: Option<u64>,
    pub system_prompt_tokens: Option<u64>,
    pub tool_definitions_tokens: Option<u64>,
    pub conversation_history_tokens: Option<u64>,
    pub tool_results_tokens: Option<u64>,
    pub attachments_tokens: Option<u64>,
    pub request_local_guidance: Vec<String>,
    pub stop_reason: Option<StopReason>,
    pub usage: Option<Usage>,
}

// ─── Hook context ────────────────────────────────────────────────────────────

#[derive(Debug, Clone)]
pub struct HookContext {
    pub event: HookEvent,
    pub tool_name: Option<String>,
    pub tool_input: Option<Value>,
    pub tool_result: Option<String>,
    pub tool_is_error: Option<bool>,
    pub tool_batch: Vec<HookToolResult>,
    pub turn: u32,
    pub cumulative_cost_usd: f64,
    pub message_count: usize,
    pub model: Option<HookModelMetadata>,
}

impl HookContext {
    #[must_use]
    pub fn cumulative_cost_usd(&self) -> f64 {
        self.cumulative_cost_usd
    }

    /// Creates an empty hook context for a turn-scoped event.
    #[must_use]
    pub fn new(
        event: HookEvent,
        turn: u32,
        cumulative_cost_usd: f64,
        message_count: usize,
    ) -> Self {
        Self {
            event,
            tool_name: None,
            tool_input: None,
            tool_result: None,
            tool_is_error: None,
            tool_batch: Vec::new(),
            turn,
            cumulative_cost_usd,
            message_count,
            model: None,
        }
    }
}

// ─── Hook actions ────────────────────────────────────────────────────────────

#[derive(Debug, Clone)]
pub enum HookAction {
    /// Continue normally.
    Continue,
    /// Block the operation (`PreToolUse` only). Includes reason.
    Block(String),
    /// Replace the tool input with modified data (`PreToolUse` only).
    ModifyInput(Value),
}

// ─── Shell hook ─────────────────────────────────────────────────────────────

/// A hook that runs a shell command from Mimir configuration.
pub struct ShellHook {
    pub command: String,
    pub hook_events: Vec<HookEvent>,
    pub blocking: bool,
    hook_name: String,
}

impl ShellHook {
    pub fn new(command: impl Into<String>, events: &[HookEvent], blocking: bool) -> Self {
        let cmd = command.into();
        let name = format!("shell:{}", cmd.chars().take(40).collect::<String>());
        Self {
            command: cmd,
            hook_events: events.to_vec(),
            blocking,
            hook_name: name,
        }
    }
}

#[async_trait]
impl Hook for ShellHook {
    fn events(&self) -> &[HookEvent] {
        &self.hook_events
    }

    fn name(&self) -> &str {
        &self.hook_name
    }

    async fn on_event(&self, ctx: &HookContext) -> HookAction {
        let sh = if cfg!(windows) { "cmd" } else { "sh" };
        let flag = if cfg!(windows) { "/C" } else { "-c" };

        let ctx_json = serde_json::to_string(&serde_json::json!({
            "event": format!("{:?}", ctx.event),
            "tool_name": ctx.tool_name,
            "turn": ctx.turn,
            "message_count": ctx.message_count,
            "model": ctx.model.as_ref().and_then(|model| model.model.as_deref()),
            "stop_reason": ctx.model.as_ref().and_then(|model| model.stop_reason.as_ref()).map(|reason| format!("{reason:?}")),
        }))
        .unwrap_or_default();

        let output = match std::process::Command::new(sh)
            .args([flag, &self.command])
            .env("CERSEI_HOOK_CONTEXT", &ctx_json)
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .output()
        {
            Ok(o) => o,
            Err(e) => {
                tracing::warn!(command = %self.command, error = %e, "Shell hook failed to spawn");
                return HookAction::Continue;
            }
        };

        if output.status.success() {
            return HookAction::Continue;
        }

        let stderr = String::from_utf8_lossy(&output.stderr);
        let stdout = String::from_utf8_lossy(&output.stdout);
        let body = if stderr.trim().is_empty() {
            stdout.to_string()
        } else {
            stderr.to_string()
        };

        if self.blocking {
            HookAction::Block(format!("Hook '{}' failed: {}", self.command, body.trim()))
        } else {
            tracing::warn!(command = %self.command, body = %body.trim(), "Shell hook returned non-zero");
            HookAction::Continue
        }
    }
}

// ─── Hook runner ─────────────────────────────────────────────────────────────

/// Execute all matching hooks for a given event, returning the first non-Continue action.
pub async fn run_hooks(hooks: &[std::sync::Arc<dyn Hook>], ctx: &HookContext) -> HookAction {
    for hook in hooks {
        if hook.events().contains(&ctx.event) {
            let action = hook.on_event(ctx).await;
            if !matches!(action, HookAction::Continue) {
                return action;
            }
        }
    }
    HookAction::Continue
}
