//! Mimir runtime hooks.
//!
//! Hooks cover concrete tool execution and narrow model-turn lifecycle points.
//! The command-hook surface is intentionally small: JSON in, normalized outcome
//! out, and deterministic aggregation for coding-agent guardrails.

use std::{
    collections::HashMap,
    fmt::{self, Display},
    path::PathBuf,
    process::{ExitStatus, Stdio},
    sync::Arc,
    time::Duration,
};

use async_trait::async_trait;
use cersei_types::{StopReason, Usage};
use regex::Regex;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::Value;
use tokio::io::AsyncWriteExt;

const DEFAULT_COMMAND_HOOK_TIMEOUT_SECONDS: u64 = 30;
const DENY_EXIT_CODE: i32 = 2;

// ─── Hook trait ──────────────────────────────────────────────────────────────

#[async_trait]
pub trait Hook: Send + Sync {
    /// Which events this hook handles.
    fn events(&self) -> &[HookEvent];

    /// Called when a matching event fires.
    async fn on_event(&self, ctx: &HookContext) -> HookOutcome;

    /// Optional name for logging/debugging.
    #[expect(
        clippy::unnecessary_literal_bound,
        reason = "hook implementations may return dynamic names"
    )]
    fn name(&self) -> &str {
        "unnamed-hook"
    }
}

// ─── Hook events ─────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HookEvent {
    TurnStart,
    BeforeModelRequest,
    AfterModelResponse,
    TurnComplete,
    PreToolUse,
    PostToolUse,
    PostToolBatch,
}

impl HookEvent {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::TurnStart => "TurnStart",
            Self::BeforeModelRequest => "BeforeModelRequest",
            Self::AfterModelResponse => "AfterModelResponse",
            Self::TurnComplete => "TurnComplete",
            Self::PreToolUse => "PreToolUse",
            Self::PostToolUse => "PostToolUse",
            Self::PostToolBatch => "PostToolBatch",
        }
    }

    fn parse(value: &str) -> Option<Self> {
        let normalized = value
            .chars()
            .filter(|ch| !matches!(ch, '_' | '-' | ' '))
            .flat_map(char::to_lowercase)
            .collect::<String>();
        match normalized.as_str() {
            "turnstart" => Some(Self::TurnStart),
            "beforemodelrequest" => Some(Self::BeforeModelRequest),
            "aftermodelresponse" => Some(Self::AfterModelResponse),
            "turncomplete" => Some(Self::TurnComplete),
            "pretooluse" => Some(Self::PreToolUse),
            "posttooluse" => Some(Self::PostToolUse),
            "posttoolbatch" => Some(Self::PostToolBatch),
            _ => None,
        }
    }
}

impl Display for HookEvent {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl Serialize for HookEvent {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        serializer.serialize_str(self.as_str())
    }
}

impl<'de> Deserialize<'de> for HookEvent {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let value = String::deserialize(deserializer)?;
        Self::parse(&value)
            .ok_or_else(|| serde::de::Error::custom(format!("unknown hook event {value:?}")))
    }
}

// ─── Hook context ────────────────────────────────────────────────────────────

/// One completed tool result included in a batch hook.
#[derive(Debug, Clone, Serialize)]
pub struct HookToolResult {
    pub tool_name: String,
    pub tool_input: Value,
    pub tool_result: String,
    pub tool_is_error: bool,
}

/// Model request or response metadata for lifecycle hooks.
#[derive(Debug, Clone, Default, Serialize)]
pub struct HookModelMetadata {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub token_estimate: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub system_prompt_tokens: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_definitions_tokens: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub conversation_history_tokens: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_results_tokens: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub attachments_tokens: Option<u64>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub request_local_guidance: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stop_reason: Option<StopReason>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<Usage>,
}

/// Full hook invocation context passed to command hooks as JSON.
#[derive(Debug, Clone, Serialize)]
pub struct HookContext {
    pub event: HookEvent,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cwd: Option<PathBuf>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_id: Option<String>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_input: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub file_path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_result: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_is_error: Option<bool>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub tool_batch: Vec<HookToolResult>,
    pub turn: u32,
    pub cumulative_cost_usd: f64,
    pub message_count: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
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
            session_id: None,
            cwd: None,
            tool_id: None,

            tool_name: None,
            tool_input: None,
            file_path: None,
            tool_result: None,
            tool_is_error: None,
            tool_batch: Vec::new(),
            turn,
            cumulative_cost_usd,
            message_count,
            model: None,
        }
    }

    fn matcher_value(&self) -> &str {
        self.tool_name
            .as_deref()
            .or_else(|| self.model.as_ref().and_then(|model| model.model.as_deref()))
            .unwrap_or_else(|| self.event.as_str())
    }
}

// ─── Hook outcomes ───────────────────────────────────────────────────────────

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum HookDecision {
    #[default]
    NoOpinion,
    Allow,
    Deny {
        reason: String,
    },
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct HookOutcome {
    pub decision: HookDecision,
    pub updated_input: Option<Value>,
    pub context: Vec<String>,
}

impl HookOutcome {
    #[must_use]
    pub fn no_op() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn allow() -> Self {
        Self {
            decision: HookDecision::Allow,
            ..Self::default()
        }
    }

    #[must_use]
    pub fn deny(reason: impl Into<String>) -> Self {
        Self {
            decision: HookDecision::Deny {
                reason: reason.into(),
            },
            ..Self::default()
        }
    }

    #[must_use]
    pub fn with_updated_input(mut self, value: Value) -> Self {
        self.updated_input = Some(value);
        self
    }

    #[must_use]
    pub fn with_context(mut self, context: impl Into<String>) -> Self {
        let context = context.into();
        push_context(&mut self.context, &context);
        self
    }

    fn merge(&mut self, next: Self) {
        match (&self.decision, next.decision) {
            (HookDecision::Deny { .. }, _) | (_, HookDecision::NoOpinion) => {}
            (_, HookDecision::Allow) => {
                self.decision = HookDecision::Allow;
            }
            (_, HookDecision::Deny { reason }) => {
                self.decision = HookDecision::Deny { reason };
            }
        }

        if let Some(update) = next.updated_input {
            merge_input_update(&mut self.updated_input, update);
        }
        for context in next.context {
            push_context(&mut self.context, &context);
        }
    }
}

/// Applies a hook input update to the original tool input.
#[must_use]
pub fn apply_input_update(original: &Value, update: Value) -> Value {
    match (original, update) {
        (Value::Object(base), Value::Object(patch)) => {
            let mut updated = base.clone();
            for (key, value) in patch {
                updated.insert(key, value);
            }
            Value::Object(updated)
        }
        (_, value) => value,
    }
}

fn merge_input_update(existing: &mut Option<Value>, update: Value) {
    let Some(current) = existing else {
        *existing = Some(update);
        return;
    };

    match (current, update) {
        (Value::Object(current), Value::Object(next)) => {
            for (key, value) in next {
                current.insert(key, value);
            }
        }
        (current, next) => *current = next,
    }
}

fn push_context(contexts: &mut Vec<String>, value: &str) {
    let trimmed = value.trim();
    if !trimmed.is_empty() {
        contexts.push(trimmed.to_string());
    }
}

// ─── Command hooks ───────────────────────────────────────────────────────────

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CommandHookFile {
    #[serde(default)]
    pub hooks: HashMap<HookEvent, Vec<CommandHookDefinition>>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CommandHookDefinition {
    pub name: Option<String>,
    pub matcher: Option<String>,
    pub command: String,
    #[serde(default = "default_timeout_seconds", rename = "timeoutSeconds")]
    pub timeout_seconds: u64,
}

fn default_timeout_seconds() -> u64 {
    DEFAULT_COMMAND_HOOK_TIMEOUT_SECONDS
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CommandHookError {
    message: String,
}

impl CommandHookError {
    fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

impl Display for CommandHookError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for CommandHookError {}

/// A user-configured command hook.
#[derive(Debug, Clone)]
pub struct CommandHook {
    name: String,
    events: Vec<HookEvent>,
    matcher: Option<Regex>,
    command: String,
    timeout: Duration,
    source: Option<String>,
}

impl CommandHook {
    /// Builds a command hook for one event.
    ///
    /// # Errors
    ///
    /// Returns an error when the hook command is empty, the timeout is zero, or
    /// the matcher is not a valid regular expression.
    pub fn from_definition(
        event: HookEvent,
        definition: CommandHookDefinition,
    ) -> Result<Self, CommandHookError> {
        Self::from_definition_with_source(event, definition, None)
    }

    /// Builds a command hook for one event with source metadata.
    ///
    /// # Errors
    ///
    /// Returns an error when the hook command is empty, the timeout is zero, or
    /// the matcher is not a valid regular expression.
    pub fn from_definition_with_source(
        event: HookEvent,
        definition: CommandHookDefinition,
        source: Option<String>,
    ) -> Result<Self, CommandHookError> {
        let command = definition.command.trim().to_string();
        if command.is_empty() {
            return Err(CommandHookError::new(format!(
                "Ignoring {event} hook: command must not be empty"
            )));
        }
        if definition.timeout_seconds == 0 {
            return Err(CommandHookError::new(format!(
                "Ignoring {event} hook {command:?}: timeoutSeconds must be greater than zero"
            )));
        }
        let matcher = definition
            .matcher
            .as_deref()
            .map(Regex::new)
            .transpose()
            .map_err(|error| {
                CommandHookError::new(format!(
                    "Ignoring {event} hook {command:?}: invalid matcher: {error}"
                ))
            })?;
        let name = definition
            .name
            .map(|name| name.trim().to_string())
            .filter(|name| !name.is_empty())
            .unwrap_or_else(|| fallback_hook_name(&command));
        Ok(Self {
            name,
            events: vec![event],
            matcher,
            command,
            timeout: Duration::from_secs(definition.timeout_seconds),
            source,
        })
    }

    #[must_use]
    pub fn source(&self) -> Option<&str> {
        self.source.as_deref()
    }

    fn matches_context(&self, ctx: &HookContext) -> bool {
        self.matcher
            .as_ref()
            .is_none_or(|matcher| matcher.is_match(ctx.matcher_value()))
    }

    async fn execute(&self, ctx: &HookContext) -> Result<HookOutcome, CommandHookRunError> {
        let output = tokio::time::timeout(self.timeout, self.execute_once(ctx))
            .await
            .map_err(|_| CommandHookRunError::Timeout)?
            .map_err(CommandHookRunError::Io)?;
        Ok(self.outcome_from_output(output.status, &output.stdout, &output.stderr))
    }

    async fn execute_once(&self, ctx: &HookContext) -> std::io::Result<std::process::Output> {
        let mut command = tokio::process::Command::new(shell_program());
        command
            .args(shell_args(&self.command))
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        if let Some(cwd) = &ctx.cwd {
            command.current_dir(cwd);
        }
        apply_env(ctx, &mut command);

        let mut child = command.spawn()?;
        if let Some(mut stdin) = child.stdin.take() {
            let payload_context = command_payload_context(ctx);
            let payload = serde_json::to_vec(&payload_context).map_err(std::io::Error::other)?;
            stdin.write_all(&payload).await?;
        }
        child.wait_with_output().await
    }

    fn outcome_from_output(&self, status: ExitStatus, stdout: &[u8], stderr: &[u8]) -> HookOutcome {
        if status.success() {
            return parse_command_hook_stdout(&self.name, stdout);
        }

        let reason = hook_output_body(stdout, stderr);
        if status.code() == Some(DENY_EXIT_CODE) {
            return HookOutcome::deny(reason.unwrap_or_else(|| format!("Denied by {}", self.name)));
        }

        tracing::warn!(
            hook = %self.name,
            command = %self.command,
            status = ?status.code(),
            body = %reason.as_deref().unwrap_or_default(),
            "Command hook returned non-zero status"
        );
        HookOutcome::no_op()
    }
}

fn command_payload_context(ctx: &HookContext) -> HookContext {
    let mut ctx = ctx.clone();
    if ctx.file_path.is_none() {
        ctx.file_path = ctx
            .tool_input
            .as_ref()
            .and_then(tool_input_file_path)
            .map(str::to_string);
    }
    ctx
}

fn apply_env(ctx: &HookContext, command: &mut tokio::process::Command) {
    command
        .env("MIMIR", "1")
        .env("AGENT", "mimir")
        .env("AI_AGENT", "mimir")
        .env("MIMIR_HOOK_EVENT", ctx.event.as_str());
    if let Some(session_id) = &ctx.session_id {
        command.env("MIMIR_HOOK_SESSION_ID", session_id);
    }
    if let Some(cwd) = &ctx.cwd {
        command.env("MIMIR_HOOK_CWD", cwd);
    }
    if let Some(tool_name) = &ctx.tool_name {
        command.env("MIMIR_HOOK_TOOL_NAME", tool_name);
    }
    if let Some(command_text) = ctx
        .tool_input
        .as_ref()
        .and_then(|input| input.get("command"))
        .and_then(Value::as_str)
    {
        command.env("MIMIR_HOOK_TOOL_INPUT_COMMAND", command_text);
    }
    if let Some(file_path) = ctx.tool_input.as_ref().and_then(tool_input_file_path) {
        command.env("MIMIR_HOOK_TOOL_INPUT_FILE_PATH", file_path);
    }
}

fn fallback_hook_name(command: &str) -> String {
    let mut preview = command.chars().take(40).collect::<String>();
    if command.chars().count() > 40 {
        preview.push('…');
    }
    format!("command:{preview}")
}

fn tool_input_file_path(input: &Value) -> Option<&str> {
    direct_tool_input_file_path(input).or_else(|| {
        input
            .get("files")
            .and_then(Value::as_array)
            .and_then(|files| files.iter().find_map(direct_tool_input_file_path))
    })
}

fn direct_tool_input_file_path(input: &Value) -> Option<&str> {
    input
        .get("path")
        .or_else(|| input.get("file_path"))
        .or_else(|| input.get("path_abs"))
        .and_then(Value::as_str)
}

#[derive(Debug)]
enum CommandHookRunError {
    Timeout,
    Io(std::io::Error),
}

#[async_trait]
impl Hook for CommandHook {
    fn events(&self) -> &[HookEvent] {
        &self.events
    }

    fn name(&self) -> &str {
        &self.name
    }

    async fn on_event(&self, ctx: &HookContext) -> HookOutcome {
        if !self.matches_context(ctx) {
            return HookOutcome::no_op();
        }
        match self.execute(ctx).await {
            Ok(outcome) => outcome,
            Err(CommandHookRunError::Timeout) => {
                tracing::warn!(hook = %self.name, command = %self.command, "Command hook timed out");
                HookOutcome::no_op()
            }
            Err(CommandHookRunError::Io(error)) => {
                tracing::warn!(hook = %self.name, command = %self.command, error = %error, "Command hook failed");
                HookOutcome::no_op()
            }
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct CommandHookOutput {
    decision: Option<String>,
    reason: Option<String>,
    #[serde(default)]
    updated_input: Option<Value>,
    context: Option<HookContextOutput>,
    #[serde(default)]
    additional_context: Option<String>,
    #[serde(default)]
    hook_specific_output: Option<HookSpecificOutput>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct HookSpecificOutput {
    #[serde(default)]
    additional_context: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum HookContextOutput {
    One(String),
    Many(Vec<String>),
}

fn parse_command_hook_stdout(hook_name: &str, stdout: &[u8]) -> HookOutcome {
    let text = String::from_utf8_lossy(stdout);
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return HookOutcome::no_op();
    }

    let output = match serde_json::from_str::<CommandHookOutput>(trimmed) {
        Ok(output) => output,
        Err(error) => {
            tracing::warn!(hook = %hook_name, error = %error, "Ignoring command hook stdout because it is not a valid outcome envelope");
            return HookOutcome::no_op();
        }
    };

    let mut outcome = decision_from_output(hook_name, output.decision.as_deref(), output.reason);
    if let Some(updated_input) = output.updated_input {
        outcome.updated_input = Some(updated_input);
    }
    if let Some(context) = output.additional_context {
        push_context(&mut outcome.context, &context);
    }
    if let Some(context) = output
        .hook_specific_output
        .and_then(|output| output.additional_context)
    {
        push_context(&mut outcome.context, &context);
    }
    if let Some(context) = output.context {
        match context {
            HookContextOutput::One(context) => push_context(&mut outcome.context, &context),
            HookContextOutput::Many(contexts) => {
                for context in contexts {
                    push_context(&mut outcome.context, &context);
                }
            }
        }
    }
    outcome
}

fn decision_from_output(
    hook_name: &str,
    decision: Option<&str>,
    reason: Option<String>,
) -> HookOutcome {
    let Some(decision) = decision else {
        return HookOutcome::no_op();
    };
    match decision.trim().to_ascii_lowercase().as_str() {
        "allow" => HookOutcome::allow(),
        "deny" | "block" => {
            HookOutcome::deny(reason.unwrap_or_else(|| format!("Denied by {hook_name}")))
        }
        "continue" | "none" | "noop" | "no_op" => HookOutcome::no_op(),
        other => {
            tracing::warn!(hook = %hook_name, decision = other, "Ignoring unknown command hook decision");
            HookOutcome::no_op()
        }
    }
}

fn hook_output_body(stdout: &[u8], stderr: &[u8]) -> Option<String> {
    let stderr = String::from_utf8_lossy(stderr);
    let stderr = stderr.trim();
    if !stderr.is_empty() {
        return Some(stderr.to_string());
    }
    let stdout = String::from_utf8_lossy(stdout);
    let stdout = stdout.trim();
    (!stdout.is_empty()).then(|| stdout.to_string())
}

fn shell_program() -> &'static str {
    if cfg!(windows) { "cmd" } else { "sh" }
}

fn shell_args(command: &str) -> [&str; 2] {
    if cfg!(windows) {
        ["/C", command]
    } else {
        ["-c", command]
    }
}

// ─── Hook runner ─────────────────────────────────────────────────────────────

/// Executes all matching hooks for an event and aggregates outcomes in order.
pub async fn run_hooks(hooks: &[Arc<dyn Hook>], ctx: &HookContext) -> HookOutcome {
    let mut outcome = HookOutcome::no_op();
    for hook in hooks {
        if hook.events().contains(&ctx.event) {
            outcome.merge(hook.on_event(ctx).await);
        }
    }
    outcome
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::sync::Arc;

    #[test]
    fn hook_event_accepts_common_spellings() {
        assert_eq!(
            serde_json::from_str::<HookEvent>(r#""pre_tool_use""#).unwrap(),
            HookEvent::PreToolUse
        );
        assert_eq!(
            serde_json::from_str::<HookEvent>(r#""POST-TOOL-BATCH""#).unwrap(),
            HookEvent::PostToolBatch
        );
    }

    #[test]
    fn input_updates_are_shallow_merged() {
        let original = json!({ "command": "echo old", "timeout_seconds": 10 });
        let update = json!({ "command": "echo new" });

        assert_eq!(
            apply_input_update(&original, update),
            json!({ "command": "echo new", "timeout_seconds": 10 })
        );
    }

    #[test]
    fn command_payload_context_exposes_first_file_path() {
        let mut ctx = HookContext::new(HookEvent::PostToolUse, 1, 0.0, 1);

        ctx.tool_id = Some("call-1".to_string());
        ctx.tool_name = Some("edit_file".to_string());
        ctx.tool_input = Some(json!({
            "files": [
                { "path": "src/App.tsx" },
                { "path": "src/App.css" }
            ]
        }));

        let payload = serde_json::to_value(command_payload_context(&ctx)).unwrap();
        assert_eq!(payload["tool_id"], "call-1");

        assert_eq!(payload["file_path"], "src/App.tsx");
    }

    #[tokio::test]
    async fn outcomes_aggregate_in_registration_order() {
        struct StaticHook {
            event: HookEvent,
            outcome: HookOutcome,
        }

        #[async_trait]
        impl Hook for StaticHook {
            fn events(&self) -> &[HookEvent] {
                std::slice::from_ref(&self.event)
            }

            async fn on_event(&self, _: &HookContext) -> HookOutcome {
                self.outcome.clone()
            }
        }

        let hooks: Vec<Arc<dyn Hook>> = vec![
            Arc::new(StaticHook {
                event: HookEvent::PreToolUse,
                outcome: HookOutcome::allow()
                    .with_updated_input(json!({ "a": 1 }))
                    .with_context("first"),
            }),
            Arc::new(StaticHook {
                event: HookEvent::PreToolUse,
                outcome: HookOutcome::deny("blocked")
                    .with_updated_input(json!({ "b": 2 }))
                    .with_context("second"),
            }),
        ];
        let outcome = run_hooks(&hooks, &HookContext::new(HookEvent::PreToolUse, 1, 0.0, 1)).await;

        assert_eq!(
            outcome.decision,
            HookDecision::Deny {
                reason: "blocked".to_string()
            }
        );
        assert_eq!(outcome.updated_input, Some(json!({ "a": 1, "b": 2 })));
        assert_eq!(outcome.context, vec!["first", "second"]);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn command_hook_can_deny_with_exit_code() {
        let hook = CommandHook::from_definition(
            HookEvent::PreToolUse,
            CommandHookDefinition {
                name: Some("deny-test".to_string()),
                matcher: Some("^shell$".to_string()),
                command: "cat >/dev/null; echo blocked >&2; exit 2".to_string(),
                timeout_seconds: 5,
            },
        )
        .unwrap();
        let mut ctx = HookContext::new(HookEvent::PreToolUse, 1, 0.0, 1);
        ctx.tool_name = Some("shell".to_string());
        ctx.tool_input = Some(json!({ "command": "vllm serve" }));

        let outcome = hook.on_event(&ctx).await;

        assert_eq!(
            outcome.decision,
            HookDecision::Deny {
                reason: "blocked".to_string()
            }
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn command_hook_parses_json_envelope() {
        let hook = CommandHook::from_definition(
            HookEvent::PreToolUse,
            CommandHookDefinition {
                name: Some("rewrite-test".to_string()),
                matcher: None,
                command: r#"cat >/dev/null; printf '%s' '{"decision":"allow","updatedInput":{"command":"echo safe"},"context":["note"]}'"#.to_string(),
                timeout_seconds: 5,
            },
        )
        .unwrap();
        let outcome = hook
            .on_event(&HookContext::new(HookEvent::PreToolUse, 1, 0.0, 1))
            .await;

        assert_eq!(outcome.decision, HookDecision::Allow);
        assert_eq!(
            outcome.updated_input,
            Some(json!({ "command": "echo safe" }))
        );
        assert_eq!(outcome.context, vec!["note"]);
    }
    #[test]
    fn command_hook_context_envelopes_matrix() {
        let cases = [
            (
                "command_hook_parses_chatgpt_context_envelope",
                br#"{"hookSpecificOutput":{"hookEventName":"PostToolUse","additionalContext":"fix spacing"}}"#.as_slice(),
                vec!["fix spacing"],
            ),
            (
                "command_hook_parses_flat_additional_context_envelope",
                br#"{"additionalContext":"fix contrast"}"#.as_slice(),
                vec!["fix contrast"],
            ),
        ];

        for (label, stdout, expected_context) in cases {
            let outcome = parse_command_hook_stdout("impeccable", stdout);
            assert_eq!(outcome.context, expected_context, "{label}");
            assert_eq!(
                outcome.decision,
                HookDecision::NoOpinion,
                "{label}: decision"
            );
            assert_eq!(outcome.updated_input, None, "{label}: input");
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn command_hook_timeout_is_no_op() {
        let hook = CommandHook::from_definition(
            HookEvent::PreToolUse,
            CommandHookDefinition {
                name: Some("slow-test".to_string()),
                matcher: None,
                command: "sleep 2".to_string(),
                timeout_seconds: 1,
            },
        )
        .unwrap();
        let outcome = hook
            .on_event(&HookContext::new(HookEvent::PreToolUse, 1, 0.0, 1))
            .await;

        assert_eq!(outcome, HookOutcome::no_op());
    }
}
