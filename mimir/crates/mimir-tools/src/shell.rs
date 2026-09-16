//! Unified retained shell execution.

use std::collections::{HashMap, HashSet};
use std::fs::OpenOptions;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::{Duration, Instant};

use base64::{Engine as _, engine::general_purpose::STANDARD};

use async_trait::async_trait;
use serde::Deserialize;
use serde_json::Value;
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWriteExt};

use crate::retained_terminal::{RetainedShellState, RetainedTerminal, RetainedTerminalTimeout};

use crate::runtime_state::unix_time_millis;
use crate::tool_primitives::process_control;
use crate::tool_primitives::shell::{
    DetectedShell, STATE_FILE_ENV, ShellKind, ShellStatePayload, default_shell,
    parse_state_payload, wrap_state_command,
};
use crate::{
    PermissionLevel, RetainedTerminalStatus, ShellOutputStream, ShellProcessAdapterHandle,
    ShellProcessLaunch, ShellState, ShellWaitOutcome, Tool, ToolContext, ToolContract,
    ToolDisplayKind, ToolPresentation, ToolResult, ToolUpdateEmitter,
};

/// Model-facing shell tool.
pub struct ShellTool;

const MAX_TERMINAL_READ_BYTES: u64 = 64 * 1024;
const MAX_TERMINAL_LOG_BYTES: u64 = 8 * 1024 * 1024;
const TERMINAL_LOG_TRUNCATION_MARKER: &[u8] = b"\n...[terminal output truncated]...\n";
const DEFAULT_RUN_YIELD_MS: u64 = 10_000;
const MIN_RUN_YIELD_MS: u64 = 250;
const MAX_RUN_YIELD_MS: u64 = 30_000;
const DEFAULT_INSPECT_YIELD_MS: u64 = 10_000;
const MIN_INSPECT_YIELD_MS: u64 = 5_000;
const MAX_INSPECT_YIELD_MS: u64 = 300_000;

const NON_INTERACTIVE_ENV: &[(&str, &str)] = &[
    ("NO_COLOR", "1"),
    ("CI", "1"),
    ("TERM", "dumb"),
    ("PAGER", "cat"),
    ("GIT_PAGER", "cat"),
    ("GIT_TERMINAL_PROMPT", "0"),
    ("GIT_OPTIONAL_LOCKS", "0"),
    ("DEBIAN_FRONTEND", "noninteractive"),
    ("PIP_NO_INPUT", "1"),
    ("PIP_DISABLE_PIP_VERSION_CHECK", "1"),
    ("HOMEBREW_NO_AUTO_UPDATE", "1"),
    ("NPM_CONFIG_YES", "true"),
];
#[cfg(not(windows))]
const NON_INTERACTIVE_ASKPASS_ENV: &[(&str, &str)] =
    &[("GIT_ASKPASS", "/bin/false"), ("SSH_ASKPASS", "/bin/false")];
#[cfg(windows)]
const NON_INTERACTIVE_ASKPASS_ENV: &[(&str, &str)] = &[("GIT_ASKPASS", ""), ("SSH_ASKPASS", "")];

#[derive(Debug, Clone, Copy)]
enum ShellWaitKind {
    Run,
    Inspect,
}

#[derive(Debug, Clone, Copy)]
struct ShellWaitInfo {
    kind: ShellWaitKind,
    requested_ms: u64,
    effective_ms: u64,
}

#[derive(Debug, Clone, Copy, Default, Deserialize)]
#[serde(rename_all = "snake_case")]
enum ShellAction {
    #[default]
    Run,
    Inspect,
    Terminate,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ShellInput {
    #[serde(default)]
    action: ShellAction,
    #[serde(default)]
    command: String,
    timeout_seconds: Option<u64>,
    session_id: Option<u32>,
    yield_time_ms: Option<u64>,
}

#[async_trait]
impl Tool for ShellTool {
    fn name(&self) -> &str {
        crate::tool_names::SHELL
    }

    fn presentation(&self, input: &Value) -> ToolPresentation {
        let (title, running_title) = match input.get("action").and_then(Value::as_str) {
            Some("inspect") => ("Inspect command", "Inspecting command"),
            Some("terminate") => ("Stop command", "Stopping command"),
            _ => ("Run command", "Running command"),
        };
        let title = match input.get("action").and_then(Value::as_str) {
            Some("inspect" | "terminate") => input
                .get("session_id")
                .and_then(Value::as_u64)
                .map_or_else(|| title.to_string(), |id| format!("{title} {id}")),
            _ => title.to_string(),
        };
        ToolPresentation::new(ToolDisplayKind::Shell, title).with_running_title(running_title)
    }

    fn permission_level(&self) -> PermissionLevel {
        PermissionLevel::Execute
    }

    fn input_schema(&self) -> Value {
        serde_json::json!({
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["run", "inspect", "terminate"],
                    "description": "Operation to perform (default run)."
                },
                "command": {
                    "type": "string",
                    "description": "Command to execute for action=run."
                },
                "timeout_seconds": {
                    "type": "integer",
                    "description": "Total command lifetime in seconds (default 120, max 600)."
                },
                "session_id": {
                    "type": "integer",
                    "description": "Numeric retained-session identifier for inspect or terminate."
                },
                "yield_time_ms": {
                    "type": "integer",
                    "minimum": 0,
                    "maximum": 300_000,
                    "description": "Wait before yielding. Run uses 250-30000 ms (default 10000); inspect uses 5000-300000 ms (default 10000), collects output for the full effective wait, and returns early when the process exits."
                }
            }
        })
    }

    fn contract(&self) -> ToolContract {
        let usage = shell_contract_usage();
        crate::explicit_contract(
            self,
            "Execute standard non-interactive terminal commands and manage retained sessions.",
            usage,
            &[
                r#"{"command":"pwd"}"#,
                r#"{"command":"cargo test --workspace","timeout_seconds":600,"yield_time_ms":30000}"#,
                r#"{"action":"inspect","session_id":1234,"yield_time_ms":10000}"#,
                r#"{"action":"terminate","session_id":1234}"#,
            ],
            "Keep the returned session_id. Inspect without a cursor to atomically drain only unread output. Inspection waits for its effective 5-300 second window while collecting output and returns early when the process exits; responses report requested and effective waits. Terminate sessions that are no longer needed. Session teardown cleans up retained process trees and logs.",
        )
    }

    async fn execute(&self, input: Value, ctx: &ToolContext) -> ToolResult {
        let input: ShellInput = match serde_json::from_value(input) {
            Ok(input) => input,
            Err(error) => return ToolResult::error(format!("Invalid input: {error}")),
        };
        match input.action {
            ShellAction::Run => run_command(&input, ctx).await,
            ShellAction::Inspect => inspect_session(&input, ctx).await,
            ShellAction::Terminate => terminate_session(&input, ctx).await,
        }
    }
}

pub(crate) fn shell_contract_usage() -> String {
    let mut usage = "Capability: runs commands through retained sessions. The shell remains brave-by-default, with no built-in command allowlist or mandatory confirmation round. Every launch receives a non-interactive environment and disconnected stdin; commands that may prompt must still use non-interactive flags. A run that finishes within its effective 250-30000 ms yield window returns its final result; otherwise it returns a short numeric session_id. Inspect atomically drains only unread output and waits for its effective 5000-300000 ms window while collecting new output, returning early only when the process exits or the call is cancelled. Responses report requested and effective waits, and always distinguish wait expiry from terminal process state. Treat every response's terminal status as authoritative. The model never manages byte cursors. Terminate stops the retained process tree. Total timeout_seconds remains independent of yield windows.".to_string();
    usage.push_str(" For quiet or long-running commands, prefer a longer inspect wait (for example 30000-60000 ms) rather than repeated short empty polls. Do independent work between inspections when possible; inspect when new output or completion matters.");
    if cfg!(windows) {
        usage.push_str(" On Windows, prefer PowerShell cmdlets with -LiteralPath for user paths and verify absolute targets before recursive delete or move operations.");
    }
    usage
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct ShellStateChange {
    pub new_cwd: Option<String>,
    pub env_changed_keys: Vec<String>,
    pub env_removed: Vec<String>,
}

struct PreparedShellCommand {
    command: String,
    shell: DetectedShell,
    cwd: PathBuf,
    env: Vec<(String, String)>,
    state_path: PathBuf,
    state_sequence: u64,
}

impl PreparedShellCommand {
    #[expect(
        clippy::result_large_err,
        reason = "failure returns the complete owned outcome for diagnostics or rollback without an additional error-path allocation"
    )]
    fn new(input: &ShellInput, ctx: &ToolContext, session_id: u32) -> Result<Self, ToolResult> {
        if input.command.trim().is_empty() {
            return Err(ToolResult::error("action=run requires a non-empty command"));
        }

        let shell = default_shell();
        let (state_sequence, shell_state) = ctx.tool_runtime.begin_shell_execution();
        let (cwd, mut env, env_remove) = shell_state_snapshot(&shell, &shell_state, ctx);
        let state_path = retained_log_path(&ctx.session_id, session_id).with_extension("state");
        create_private_state_file(&state_path).map_err(|error| {
            ToolResult::error(format!(
                "Failed to create private shell-state file: {error}"
            ))
        })?;
        env.insert(
            STATE_FILE_ENV.to_string(),
            state_path.to_string_lossy().into_owned(),
        );
        let command = wrap_state_command(
            shell.kind,
            &command_with_env_removals(shell.kind, &env_remove, &input.command),
        );
        Ok(Self {
            command,
            shell,
            cwd,
            env: env.into_iter().collect(),
            state_path,
            state_sequence,
        })
    }

    #[must_use]
    fn frontend_program_and_args(&self) -> (String, Vec<String>) {
        disconnected_frontend_command(&self.shell, &self.command)
    }

    #[must_use]
    fn cwd(&self) -> &Path {
        &self.cwd
    }

    #[must_use]
    fn env(&self) -> &[(String, String)] {
        &self.env
    }

    /// Applies final cwd/environment state captured by the wrapped command.
    fn complete(&mut self, ctx: &ToolContext) -> ShellStateChange {
        let mut change = ShellStateChange::default();
        if let Ok(payload) = std::fs::read_to_string(&self.state_path)
            && let Some(payload) = parse_state_payload(&payload)
        {
            let state = shell_state_from_payload(
                &payload,
                matches!(self.shell.kind, ShellKind::PowerShell | ShellKind::Cmd),
            );
            change.new_cwd = state.cwd.as_ref().map(|cwd| cwd.display().to_string());
            change.env_changed_keys = state.env_vars.keys().cloned().collect();
            change.env_changed_keys.sort_unstable();
            change.env_removed = state.removed_env_vars.iter().cloned().collect();
            change.env_removed.sort_unstable();
            ctx.tool_runtime
                .persist_shell_state_if_latest(self.state_sequence, state);
        }
        let _ = std::fs::remove_file(&self.state_path);
        change
    }
}

impl Drop for PreparedShellCommand {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.state_path);
    }
}
fn disconnected_frontend_command(shell: &DetectedShell, command: &str) -> (String, Vec<String>) {
    match shell.kind {
        ShellKind::Sh | ShellKind::Bash | ShellKind::Zsh => (
            shell.path_display(),
            shell.command_args(&format!("exec </dev/null\n{command}")),
        ),
        ShellKind::Cmd => (
            shell.path_display(),
            shell.command_args(&format!("({command}) <NUL")),
        ),
        ShellKind::PowerShell => {
            let encoded = STANDARD.encode(
                command
                    .encode_utf16()
                    .flat_map(u16::to_le_bytes)
                    .collect::<Vec<_>>(),
            );
            let command_line = format!(
                "\"{}\" -NoLogo -NoProfile -NonInteractive -EncodedCommand {encoded} <NUL",
                shell.path_display()
            );
            (
                std::env::var("COMSPEC").unwrap_or_else(|_| "cmd.exe".to_string()),
                vec![
                    "/D".to_string(),
                    "/S".to_string(),
                    "/C".to_string(),
                    command_line,
                ],
            )
        }
    }
}

fn command_with_env_removals(kind: ShellKind, removed: &[String], command: &str) -> String {
    if removed.is_empty() {
        return command.to_string();
    }
    let mut prefix = String::new();
    match kind {
        ShellKind::Sh | ShellKind::Bash | ShellKind::Zsh => {
            prefix.push_str("unset --");
            for key in removed {
                prefix.push(' ');
                prefix.push('\'');
                prefix.push_str(&key.replace('\'', "'\"'\"'"));
                prefix.push('\'');
            }
            prefix.push('\n');
        }
        ShellKind::PowerShell => {
            for key in removed {
                prefix.push_str("Remove-Item -LiteralPath 'Env:");
                prefix.push_str(&key.replace('\'', "''"));
                prefix.push_str("' -ErrorAction SilentlyContinue\n");
            }
        }
        ShellKind::Cmd => {
            for key in removed {
                prefix.push_str("set \"");
                prefix.push_str(&key.replace('"', "\"\""));
                prefix.push_str("=\"\r\n");
            }
        }
    }
    prefix.push_str(command);
    prefix
}
fn process_adapter(ctx: &ToolContext) -> Option<ShellProcessAdapterHandle> {
    ctx.extensions
        .get::<ShellProcessAdapterHandle>()
        .map(|adapter| std::sync::Arc::clone(adapter.as_ref()))
}

fn create_retained_log(
    runtime_session_id: &str,
    process_session_id: u32,
) -> std::io::Result<PathBuf> {
    let path = retained_log_path(runtime_session_id, process_session_id);
    OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(&path)?;
    Ok(path)
}

fn prepare_frontend_command(
    input: &ShellInput,
    ctx: &ToolContext,
) -> Result<(u32, PreparedShellCommand, PathBuf), Box<ToolResult>> {
    let Some(session_id) = ctx.tool_runtime.allocate_terminal_session_id() else {
        return Err(Box::new(ToolResult::error(
            "Retained terminal capacity reached",
        )));
    };
    let prepared = PreparedShellCommand::new(input, ctx, session_id).map_err(|result| {
        ctx.tool_runtime.release_terminal_session_id(session_id);
        Box::new(result)
    })?;
    let log_path = create_retained_log(&ctx.session_id, session_id).map_err(|error| {
        ctx.tool_runtime.release_terminal_session_id(session_id);
        Box::new(ToolResult::error(format!(
            "Failed to open retained log: {error}"
        )))
    })?;
    Ok((session_id, prepared, log_path))
}

async fn start_frontend_command(
    input: &ShellInput,
    ctx: &ToolContext,
    adapter: ShellProcessAdapterHandle,
    timeout: RetainedTerminalTimeout,
) -> Result<RetainedTerminal, Box<ToolResult>> {
    let (session_id, mut prepared, log_path) = prepare_frontend_command(input, ctx)?;
    let (program, args) = prepared.frontend_program_and_args();
    let launch = ShellProcessLaunch {
        program,
        args,
        cwd: prepared.cwd().to_path_buf(),
        env: prepared.env().to_vec(),
        output_byte_limit: MAX_TERMINAL_LOG_BYTES,
    };
    let process = match adapter.start(launch, ctx).await {
        Ok(process) => process,
        Err(error) => {
            ctx.tool_runtime.release_terminal_session_id(session_id);
            let _ = std::fs::remove_file(&log_path);
            return Err(Box::new(ToolResult::error(error)));
        }
    };
    let started_at_ms = unix_time_millis();
    let terminal = RetainedTerminal {
        session_id,
        launch_id: uuid::Uuid::new_v4(),
        started_at_ms,
        pid: None,
        process: Some(process.clone()),
        drain_lock: std::sync::Arc::default(),
        cwd: prepared.cwd().display().to_string(),
        command: input.command.clone(),
        log_path: log_path.clone(),
        read_offset: 0,
        status: RetainedTerminalStatus::Running,
        exit_code: None,
        duration_ms: None,
        shell_state: RetainedShellState::default(),
        termination_reason: None,
        timeout,
    };
    if !ctx.tool_runtime.track_retained_terminal(terminal.clone()) {
        ctx.tool_runtime.release_terminal_session_id(session_id);
        process.retire();
        let _ = std::fs::remove_file(&log_path);
        return Err(Box::new(ToolResult::error(
            "Failed to register retained terminal",
        )));
    }

    let runtime = ctx.tool_runtime.clone();
    let state_ctx = ctx.clone();
    let monitored = terminal.clone();
    tokio::spawn(async move {
        let started = Instant::now();
        let deadline = tokio::time::Instant::now() + timeout.granted_duration();
        let (status, exit_code, reason) =
            match tokio::time::timeout_at(deadline, process.wait()).await {
                Ok(Ok(Some(0))) => (RetainedTerminalStatus::Completed, Some(0), "completed"),
                Ok(Ok(exit_code)) => (RetainedTerminalStatus::Failed, exit_code, "failed"),
                Ok(Err(_)) => (RetainedTerminalStatus::Failed, None, "wait_failed"),
                Err(_) => {
                    let _ = process.kill().await;
                    (RetainedTerminalStatus::Terminated, None, "timeout")
                }
            };
        let _ = sync_frontend_output(&state_ctx, &monitored).await;
        let state = prepared.complete(&state_ctx);
        runtime.update_retained_terminal_shell_state(
            &monitored,
            RetainedShellState {
                new_cwd: state.new_cwd,
                env_changed_keys: state.env_changed_keys,
                env_removed: state.env_removed,
            },
        );
        if runtime
            .retained_terminal_state(&monitored)
            .is_some_and(|terminal| terminal.status == RetainedTerminalStatus::Running)
        {
            runtime.finish_retained_terminal(
                &monitored,
                status,
                exit_code,
                u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX),
                reason,
            );
        }
    });
    Ok(terminal)
}

async fn sync_frontend_output(
    ctx: &ToolContext,
    terminal: &RetainedTerminal,
) -> Result<(), String> {
    let Some(process) = &terminal.process else {
        return Ok(());
    };
    let output = process.output().await?;
    if output.output.is_empty() {
        return Ok(());
    }
    let terminal = ctx
        .tool_runtime
        .retained_terminal_state(terminal)
        .ok_or_else(|| format!("Retained session {} has retired", terminal.session_id))?;
    let current = std::fs::metadata(&terminal.log_path)
        .map(|metadata| metadata.len())
        .unwrap_or(0);
    if current >= MAX_TERMINAL_LOG_BYTES {
        return Ok(());
    }
    let data_limit =
        MAX_TERMINAL_LOG_BYTES.saturating_sub(TERMINAL_LOG_TRUNCATION_MARKER.len() as u64);
    let available = data_limit.saturating_sub(current);
    let bytes = output.output.as_bytes();
    let retained = bytes
        .len()
        .min(usize::try_from(available).unwrap_or(usize::MAX));
    let mut log = OpenOptions::new()
        .append(true)
        .open(&terminal.log_path)
        .map_err(|error| format!("Failed to open retained output: {error}"))?;
    if retained > 0 {
        log.write_all(&bytes[..retained])
            .map_err(|error| format!("Failed to retain terminal output: {error}"))?;
    }
    if retained < bytes.len() {
        log.write_all(TERMINAL_LOG_TRUNCATION_MARKER)
            .map_err(|error| format!("Failed to retain terminal output: {error}"))?;
    }
    ctx.tool_runtime.notify_terminal_output(terminal.session_id);
    Ok(())
}

async fn terminate_retained_process(terminal: &RetainedTerminal) -> Result<(), String> {
    if let Some(pid) = terminal.pid {
        process_control::terminate_process_tree(pid).await;
        Ok(())
    } else if let Some(process) = &terminal.process {
        process.kill().await
    } else {
        Err(format!(
            "Retained session {} has no process adapter",
            terminal.session_id
        ))
    }
}

async fn run_command(input: &ShellInput, ctx: &ToolContext) -> ToolResult {
    if input.command.trim().is_empty() {
        return ToolResult::error("action=run requires a non-empty command");
    }
    let requested_timeout_seconds = input.timeout_seconds.unwrap_or(120).min(600);
    let requested_timeout = Duration::from_secs(requested_timeout_seconds);
    let granted_timeout = ctx
        .invocation_deadline
        .map_or(requested_timeout, crate::InvocationDeadline::remaining)
        .min(requested_timeout);

    let deadline_limited = granted_timeout < requested_timeout;
    let timeout = RetainedTerminalTimeout {
        requested_seconds: requested_timeout_seconds,
        granted_ms: u64::try_from(granted_timeout.as_millis()).unwrap_or(u64::MAX),
        deadline_limited,
    };
    if granted_timeout.is_zero() {
        return ToolResult::error("Command lifetime is exhausted before launch");
    }

    let launched = if let Some(adapter) = process_adapter(ctx) {
        match start_frontend_command(input, ctx, adapter, timeout).await {
            Ok(terminal) => terminal,
            Err(result) => return *result,
        }
    } else {
        let shell = default_shell();
        let (state_sequence, shell_state) = ctx.tool_runtime.begin_shell_execution();
        let (cwd, env_vars, env_remove) = shell_state_snapshot(&shell, &shell_state, ctx);
        match start_retained_command(
            input,
            ctx,
            &shell,
            state_sequence,
            cwd,
            env_vars,
            env_remove,
            timeout,
        ) {
            Ok(terminal) => terminal,
            Err(result) => return result,
        }
    };

    let requested_yield_ms = input.yield_time_ms.unwrap_or(DEFAULT_RUN_YIELD_MS);
    let effective_yield_ms = requested_yield_ms.clamp(MIN_RUN_YIELD_MS, MAX_RUN_YIELD_MS);
    let yield_time = Duration::from_millis(effective_yield_ms);
    let deadline = Instant::now() + yield_time;
    loop {
        let Some(terminal) = ctx.tool_runtime.retained_terminal_state(&launched) else {
            return ToolResult::error(format!(
                "Retained session {} has retired",
                launched.session_id
            ));
        };
        if terminal.status != RetainedTerminalStatus::Running || Instant::now() >= deadline {
            break;
        }
        tokio::select! {
            () = tokio::time::sleep(Duration::from_millis(20)) => {}
            () = ctx.cancel_token.cancelled() => {
                if let Err(error) = terminate_retained_process(&terminal).await {
                    return ToolResult::error(error);
                }
                ctx.tool_runtime.finish_retained_terminal(
                    &terminal,
                    RetainedTerminalStatus::Terminated,
                    None,
                    unix_time_millis().saturating_sub(terminal.started_at_ms),
                    "cancelled",
                );
                break;
            }
        }
    }
    drain_session(
        ctx,
        &launched,
        Duration::ZERO,
        true,
        Some(ShellWaitInfo {
            kind: ShellWaitKind::Run,
            requested_ms: requested_yield_ms,
            effective_ms: effective_yield_ms,
        }),
    )
    .await
}

#[expect(clippy::too_many_arguments)]
#[expect(
    clippy::too_many_lines,
    reason = "process startup keeps pipe ownership and cleanup paths together"
)]
#[expect(
    clippy::result_large_err,
    reason = "failure returns the complete owned outcome for diagnostics or rollback without an additional error-path allocation"
)]
fn start_retained_command(
    input: &ShellInput,
    ctx: &ToolContext,
    shell: &DetectedShell,
    state_sequence: u64,
    cwd: PathBuf,
    env_vars: HashMap<String, String>,
    env_remove: Vec<String>,
    timeout: RetainedTerminalTimeout,
) -> Result<RetainedTerminal, ToolResult> {
    let Some(session_id) = ctx.tool_runtime.allocate_terminal_session_id() else {
        return Err(ToolResult::error("Retained terminal capacity reached"));
    };
    let log_path = retained_log_path(&ctx.session_id, session_id);
    let log_file = match OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(&log_path)
    {
        Ok(file) => file,
        Err(error) => {
            ctx.tool_runtime.release_terminal_session_id(session_id);
            return Err(ToolResult::error(format!(
                "Failed to open retained log: {error}"
            )));
        }
    };
    let state_path = log_path.with_extension("state");
    if let Err(error) = create_private_state_file(&state_path) {
        ctx.tool_runtime.release_terminal_session_id(session_id);
        let _ = std::fs::remove_file(&log_path);
        return Err(ToolResult::error(format!(
            "Failed to create private shell-state file: {error}"
        )));
    }

    let wrapped_command = wrap_state_command(shell.kind, &input.command);
    let mut process_env = env_vars.clone();
    process_env.insert(
        STATE_FILE_ENV.to_string(),
        state_path.to_string_lossy().into_owned(),
    );
    let mut command = tokio::process::Command::new(&shell.path);
    command.kill_on_drop(true);
    for key in &env_remove {
        command.env_remove(key);
    }
    command
        .args(shell.command_args(&wrapped_command))
        .current_dir(&cwd)
        .envs(process_env)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    process_control::configure_shell_command(&mut command);
    let mut child = match command.spawn() {
        Ok(child) => child,
        Err(error) => {
            ctx.tool_runtime.release_terminal_session_id(session_id);
            let _ = std::fs::remove_file(&log_path);
            let _ = std::fs::remove_file(&state_path);
            return Err(ToolResult::error(format!("Failed to execute: {error}")));
        }
    };
    let Some(pid) = child.id() else {
        ctx.tool_runtime.release_terminal_session_id(session_id);
        let _ = child.start_kill();
        let _ = std::fs::remove_file(&log_path);
        let _ = std::fs::remove_file(&state_path);
        return Err(ToolResult::error(
            "Shell process did not expose a process ID",
        ));
    };

    let runtime = ctx.tool_runtime.clone();
    let terminal = RetainedTerminal {
        session_id,
        launch_id: uuid::Uuid::new_v4(),
        started_at_ms: unix_time_millis(),
        pid: Some(pid),
        process: None,
        drain_lock: std::sync::Arc::default(),
        cwd: cwd.display().to_string(),
        command: input.command.clone(),
        log_path: log_path.clone(),
        read_offset: 0,
        status: RetainedTerminalStatus::Running,
        exit_code: None,
        duration_ms: None,
        shell_state: RetainedShellState::default(),
        termination_reason: None,
        timeout,
    };
    if !runtime.track_retained_terminal(terminal.clone()) {
        runtime.release_terminal_session_id(session_id);
        let _ = child.start_kill();
        let _ = std::fs::remove_file(&log_path);
        let _ = std::fs::remove_file(&state_path);
        return Err(ToolResult::error("Failed to register retained terminal"));
    }

    let log = std::sync::Arc::new(tokio::sync::Mutex::new(BoundedTerminalLog {
        file: tokio::fs::File::from_std(log_file),
        written: 0,
        limit: MAX_TERMINAL_LOG_BYTES,
        truncated: false,
    }));
    let emitter = ctx.extensions.get::<ToolUpdateEmitter>();
    let mut reader_tasks = tokio::task::JoinSet::new();
    if let Some(stdout) = child.stdout.take() {
        reader_tasks.spawn(read_terminal_stream(
            stdout,
            std::sync::Arc::clone(&log),
            runtime.clone(),
            session_id,
            emitter.clone(),
            ShellOutputStream::Stdout,
        ));
    }
    if let Some(stderr) = child.stderr.take() {
        reader_tasks.spawn(read_terminal_stream(
            stderr,
            std::sync::Arc::clone(&log),
            runtime.clone(),
            session_id,
            emitter,
            ShellOutputStream::Stderr,
        ));
    }

    let shell_kind = shell.kind;
    let monitored = terminal.clone();
    tokio::spawn(async move {
        let started = Instant::now();
        let deadline = tokio::time::Instant::now() + timeout.granted_duration();
        let (mut status, mut exit_code, mut reason) =
            match tokio::time::timeout_at(deadline, child.wait()).await {
                Ok(Ok(exit)) if exit.success() => {
                    (RetainedTerminalStatus::Completed, exit.code(), "completed")
                }
                Ok(Ok(exit)) => (RetainedTerminalStatus::Failed, exit.code(), "failed"),
                Ok(Err(_)) => (RetainedTerminalStatus::Failed, None, "wait_failed"),
                Err(_) => {
                    process_control::terminate_process_tree(pid).await;
                    let exit = child.wait().await.ok();
                    (
                        RetainedTerminalStatus::Terminated,
                        exit.and_then(|exit| exit.code()),
                        "timeout",
                    )
                }
            };

        let reader_deadline = if reason == "timeout" {
            tokio::time::Instant::now() + Duration::from_secs(1)
        } else {
            deadline
        };
        let readers_drained = tokio::time::timeout_at(reader_deadline, async {
            while reader_tasks.join_next().await.is_some() {}
        })
        .await
        .is_ok();
        if !readers_drained {
            process_control::terminate_process_tree(pid).await;
            let exit = child.wait().await.ok();
            reader_tasks.abort_all();
            while reader_tasks.join_next().await.is_some() {}
            status = RetainedTerminalStatus::Terminated;
            exit_code = exit.and_then(|exit| exit.code()).or(exit_code);
            reason = "timeout";
        }
        drop(log);
        if let Ok(payload) = std::fs::read_to_string(&state_path)
            && let Some(payload) = parse_state_payload(&payload)
        {
            let state = shell_state_from_payload(
                &payload,
                matches!(shell_kind, ShellKind::PowerShell | ShellKind::Cmd),
            );
            let mut env_changed_keys = state.env_vars.keys().cloned().collect::<Vec<_>>();
            env_changed_keys.sort_unstable();
            let mut env_removed = state.removed_env_vars.iter().cloned().collect::<Vec<_>>();
            env_removed.sort_unstable();
            runtime.update_retained_terminal_shell_state(
                &monitored,
                RetainedShellState {
                    new_cwd: state.cwd.as_ref().map(|cwd| cwd.display().to_string()),
                    env_changed_keys,
                    env_removed,
                },
            );
            runtime.persist_shell_state_if_latest(state_sequence, state);
        }
        let _ = std::fs::remove_file(state_path);
        if runtime
            .retained_terminal_state(&monitored)
            .is_some_and(|terminal| terminal.status == RetainedTerminalStatus::Running)
        {
            runtime.finish_retained_terminal(
                &monitored,
                status,
                exit_code,
                u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX),
                reason,
            );
        }
    });
    Ok(terminal)
}

async fn inspect_session(input: &ShellInput, ctx: &ToolContext) -> ToolResult {
    let Some(session_id) = input.session_id else {
        return ToolResult::error("session_id is required for action=inspect");
    };
    let Some(terminal) = ctx.tool_runtime.retained_terminal(session_id) else {
        return ToolResult::error(format!("Unknown retained session: {session_id}"));
    };
    let requested_ms = input.yield_time_ms.unwrap_or(DEFAULT_INSPECT_YIELD_MS);
    let bounded_wait =
        Duration::from_millis(requested_ms.clamp(MIN_INSPECT_YIELD_MS, MAX_INSPECT_YIELD_MS));
    let wait = ctx.invocation_deadline.map_or(bounded_wait, |deadline| {
        bounded_wait.min(deadline.remaining())
    });
    let effective_ms = u64::try_from(wait.as_millis()).unwrap_or(u64::MAX);
    drain_session(
        ctx,
        &terminal,
        wait,
        false,
        Some(ShellWaitInfo {
            kind: ShellWaitKind::Inspect,
            requested_ms,
            effective_ms,
        }),
    )
    .await
}

async fn terminate_session(input: &ShellInput, ctx: &ToolContext) -> ToolResult {
    let Some(session_id) = input.session_id else {
        return ToolResult::error("session_id is required for action=terminate");
    };
    let Some(terminal) = ctx.tool_runtime.retained_terminal(session_id) else {
        return ToolResult::error(format!("Unknown retained session: {session_id}"));
    };
    if terminal.status == RetainedTerminalStatus::Running {
        if let Err(error) = terminate_retained_process(&terminal).await {
            return ToolResult::error(error);
        }
        ctx.tool_runtime.finish_retained_terminal(
            &terminal,
            RetainedTerminalStatus::Terminated,
            None,
            unix_time_millis().saturating_sub(terminal.started_at_ms),
            "user_terminated",
        );
    }
    drain_session(ctx, &terminal, Duration::ZERO, false, None).await
}

async fn drain_session(
    ctx: &ToolContext,
    original: &RetainedTerminal,
    wait: Duration,
    initial_response: bool,
    wait_info: Option<ShellWaitInfo>,
) -> ToolResult {
    let session_id = original.session_id;
    let drain_lock = &original.drain_lock;
    let deadline = Instant::now() + wait;
    let deadline_aware = wait_info.is_some_and(|info| matches!(info.kind, ShellWaitKind::Inspect));
    let mut early_wait_outcome = None;
    let drain_guard = if deadline_aware {
        tokio::select! {
            guard = drain_lock.lock() => Some(guard),
            () = tokio::time::sleep_until(deadline.into()) => {
                early_wait_outcome = Some(ShellWaitOutcome::WaitExpired);
                None
            }
            () = ctx.cancel_token.cancelled() => {
                early_wait_outcome = Some(ShellWaitOutcome::Cancelled);
                None
            }
        }
    } else {
        Some(drain_lock.lock().await)
    };

    if drain_guard.is_some() {
        loop {
            let Some(signal) = ctx.tool_runtime.terminal_output_signal(session_id) else {
                return ToolResult::error(format!("Unknown retained session: {session_id}"));
            };
            let notified = signal.notified();
            let Some(terminal) = ctx.tool_runtime.retained_terminal_state(original) else {
                return ToolResult::error(format!("Unknown retained session: {session_id}"));
            };
            if terminal.status != RetainedTerminalStatus::Running || Instant::now() >= deadline {
                break;
            }
            tokio::select! {
                () = notified => {}
                () = tokio::time::sleep_until(deadline.into()) => break,
                () = ctx.cancel_token.cancelled() => break,
            }
        }
    }

    let output = if drain_guard.is_some() {
        if let Err(error) = sync_frontend_output(ctx, original).await {
            return ToolResult::error(error);
        }
        match drain_available_output(ctx, original) {
            Ok(output) => output,
            Err(error) => return ToolResult::error(error),
        }
    } else {
        String::new()
    };

    terminal_result(
        ctx,
        original,
        output,
        initial_response,
        wait_info,
        early_wait_outcome,
    )
}

fn terminal_result(
    ctx: &ToolContext,
    original: &RetainedTerminal,
    output: String,
    initial_response: bool,
    wait_info: Option<ShellWaitInfo>,
    early_wait_outcome: Option<ShellWaitOutcome>,
) -> ToolResult {
    let session_id = original.session_id;
    let Some(terminal) = ctx.tool_runtime.retained_terminal_state(original) else {
        return ToolResult::error(format!("Unknown retained session: {session_id}"));
    };
    let has_unread_output = terminal.read_offset < terminal_log_len(&terminal);
    let status = terminal.status.as_str();
    let wait_outcome = if terminal.status == RetainedTerminalStatus::Running {
        early_wait_outcome.unwrap_or_else(|| {
            if ctx.cancel_token.is_cancelled() {
                ShellWaitOutcome::Cancelled
            } else if wait_info.is_some_and(|info| matches!(info.kind, ShellWaitKind::Inspect)) {
                ShellWaitOutcome::WaitExpired
            } else {
                ShellWaitOutcome::Yielded
            }
        })
    } else {
        ShellWaitOutcome::ProcessExited
    };
    let duration_ms = terminal
        .duration_ms
        .unwrap_or_else(|| unix_time_millis().saturating_sub(terminal.started_at_ms));
    let retain_completed_output = initial_response && has_unread_output;
    let retained_session_id = (!initial_response
        || terminal.status == RetainedTerminalStatus::Running
        || retain_completed_output)
        .then_some(session_id);
    let output_empty = output.is_empty();
    let content = terminal_result_content(&terminal, retained_session_id, output, wait_outcome);
    let mut metadata = serde_json::json!({
        "command": terminal.command,
        "cwd": terminal.cwd,
        "newCwd": terminal.shell_state.new_cwd,
        "envChangedKeys": terminal.shell_state.env_changed_keys,
        "envRemoved": terminal.shell_state.env_removed,
        "sessionId": retained_session_id,
        "launchId": terminal.launch_id,
        "outputEmpty": output_empty,
        "status": status,
        "exitCode": terminal.exit_code,
        "duration_ms": duration_ms,
        "terminationReason": terminal.termination_reason,
        "hasUnreadOutput": has_unread_output,
        "timedOut": terminal.termination_reason.as_deref() == Some("timeout"),
        "requestedTimeoutSeconds": terminal.timeout.requested_seconds,
        "grantedTimeoutSeconds": std::time::Duration::from_millis(terminal.timeout.granted_ms).as_secs_f64(),
        "deadlineLimited": terminal.timeout.deadline_limited,
    });
    if let Some(wait_info) = wait_info
        && let Some(map) = metadata.as_object_mut()
    {
        map.insert(
            "requestedYieldTimeMs".to_string(),
            wait_info.requested_ms.into(),
        );
        map.insert(
            "effectiveYieldTimeMs".to_string(),
            wait_info.effective_ms.into(),
        );
        map.insert("waitOutcome".to_string(), wait_outcome.as_str().into());
    }
    if initial_response && terminal.status != RetainedTerminalStatus::Running && !has_unread_output
    {
        let _ = ctx.tool_runtime.remove_retained_terminal(original);
    }
    let result = if matches!(
        terminal.status,
        RetainedTerminalStatus::Failed | RetainedTerminalStatus::Terminated
    ) {
        ToolResult::error(content)
    } else {
        ToolResult::success(content)
    };
    let display = vec![mimir_types::DisplayContent::text(&result.content)];
    let result = result.with_display_content(display);
    result.with_shell_metadata(metadata).with_model_guidance(format!(
        "Retained terminal status:\n- session_id: {:?}\n- status: {status}\n- wait_outcome: {}\n- requested_yield_time_ms: {:?}\n- effective_yield_time_ms: {:?}\n- exit_code: {:?}\n- process_duration_ms: {duration_ms}\n- termination_reason: {:?}\n- has_unread_output: {has_unread_output}",
        retained_session_id,
        wait_outcome.as_str(),
        wait_info.map(|wait| wait.requested_ms),
        wait_info.map(|wait| wait.effective_ms),
        terminal.exit_code,
        terminal.termination_reason
    ))
}

fn terminal_result_content(
    terminal: &RetainedTerminal,
    retained_session_id: Option<u32>,
    output: String,
    wait_outcome: ShellWaitOutcome,
) -> String {
    let rendered_output = if output.is_empty() {
        match (terminal.status, wait_outcome) {
            (RetainedTerminalStatus::Running, ShellWaitOutcome::WaitExpired) => {
                "(Background terminal still running; no new output)".to_string()
            }
            (RetainedTerminalStatus::Running, ShellWaitOutcome::Cancelled) => {
                "(Inspection cancelled; background terminal still running; no new output)"
                    .to_string()
            }
            (RetainedTerminalStatus::Completed, _) => {
                "(Background terminal completed with no new output)".to_string()
            }
            (RetainedTerminalStatus::Terminated, _)
                if terminal.termination_reason.as_deref() == Some("timeout") =>
            {
                "(Background terminal timed out with no new output)".to_string()
            }
            (RetainedTerminalStatus::Terminated, _) => {
                "(Background terminal terminated with no new output)".to_string()
            }
            _ => "(No new terminal output)".to_string(),
        }
    } else {
        output
    };
    let identity =
        retained_session_id.map_or_else(String::new, |id| format!(" with session ID {id}"));
    let exit = terminal
        .exit_code
        .map_or_else(String::new, |code| format!(", exit code {code}"));
    format!(
        "Process {}{identity}{exit}\n{rendered_output}",
        terminal.status.as_str()
    )
}

fn drain_available_output(
    ctx: &ToolContext,
    original: &RetainedTerminal,
) -> Result<String, String> {
    let session_id = original.session_id;
    let Some(initial) = ctx.tool_runtime.retained_terminal_state(original) else {
        return Err(format!("Unknown retained session: {session_id}"));
    };
    let log_len = terminal_log_len(&initial);
    let read_budget = MAX_TERMINAL_READ_BYTES.saturating_add(3);
    let Some((window_terminal, start, read_len)) =
        ctx.tool_runtime
            .terminal_output_window(original, log_len, read_budget)
    else {
        return Err(format!("Unknown retained session: {session_id}"));
    };
    let (output, consumed) = read_terminal_output(
        &window_terminal.log_path,
        start,
        read_len,
        window_terminal.status != RetainedTerminalStatus::Running,
        MAX_TERMINAL_READ_BYTES,
    )
    .map_err(|error| format!("Failed to read retained output: {error}"))?;
    if !ctx
        .tool_runtime
        .advance_terminal_output(original, start, consumed)
    {
        return Err(format!(
            "Retained session {session_id} changed during inspection"
        ));
    }
    Ok(output)
}

fn terminal_log_len(terminal: &RetainedTerminal) -> u64 {
    std::fs::metadata(&terminal.log_path)
        .map(|metadata| metadata.len())
        .unwrap_or(0)
}

fn read_terminal_output(
    path: &Path,
    start: u64,
    len: u64,
    terminal: bool,
    output_limit: u64,
) -> std::io::Result<(String, u64)> {
    if len == 0 {
        return Ok((String::new(), 0));
    }
    let mut file = OpenOptions::new().read(true).open(path)?;
    file.seek(SeekFrom::Start(start))?;
    let mut bytes = vec![0; usize::try_from(len).unwrap_or(64 * 1024 + 3)];
    file.read_exact(&mut bytes)?;
    let output_limit = usize::try_from(output_limit).unwrap_or(64 * 1024);
    let candidate = bytes.len().min(output_limit);
    let mut consumed = match std::str::from_utf8(&bytes[..candidate]) {
        Err(error) if error.error_len().is_none() => error.valid_up_to(),
        Ok(_) | Err(_) => candidate,
    };
    if !terminal {
        consumed = bytes[..consumed]
            .iter()
            .rposition(|byte| *byte == b'\n')
            .map_or_else(
                || usize::from(bytes.len() > output_limit) * consumed,
                |index| index + 1,
            );
    }
    let consumed_bytes = &bytes[..consumed];
    let output = normalize_terminal_output(&String::from_utf8_lossy(consumed_bytes));
    Ok((output, u64::try_from(consumed).unwrap_or(u64::MAX)))
}

fn normalize_terminal_output(text: &str) -> String {
    let mut output = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '\u{1b}' && chars.peek() == Some(&'[') {
            let _ = chars.next();
            for code in chars.by_ref() {
                if ('@'..='~').contains(&code) {
                    break;
                }
            }
            continue;
        }
        if ch == '\r' {
            let line_start = output.rfind('\n').map_or(0, |index| index + 1);
            output.truncate(line_start);
            continue;
        }
        output.push(ch);
    }
    output
}

struct BoundedTerminalLog {
    file: tokio::fs::File,
    written: u64,
    limit: u64,
    truncated: bool,
}

async fn read_terminal_stream<R>(
    mut reader: R,
    log: std::sync::Arc<tokio::sync::Mutex<BoundedTerminalLog>>,
    runtime: crate::ToolRuntimeState,
    session_id: u32,
    emitter: Option<std::sync::Arc<ToolUpdateEmitter>>,
    stream: ShellOutputStream,
) -> std::io::Result<()>
where
    R: AsyncRead + Unpin + Send + 'static,
{
    let mut chunk = vec![0_u8; 64 * 1024];
    loop {
        let mut read = reader.read(&mut chunk).await?;
        if read == 0 {
            log.lock().await.file.flush().await?;
            runtime.notify_terminal_output(session_id);
            return Ok(());
        }
        let deadline = tokio::time::Instant::now() + Duration::from_millis(16);
        let mut read_error = None;
        while read < chunk.len() {
            match tokio::time::timeout_at(deadline, reader.read(&mut chunk[read..])).await {
                Ok(Ok(0)) | Err(_) => break,
                Ok(Ok(count)) => read += count,
                Ok(Err(error)) => {
                    read_error = Some(error);
                    break;
                }
            }
        }
        let mut log = log.lock().await;
        if !log.truncated {
            let data_limit = log
                .limit
                .saturating_sub(TERMINAL_LOG_TRUNCATION_MARKER.len() as u64);
            let available = data_limit.saturating_sub(log.written);
            let retained = read.min(usize::try_from(available).unwrap_or(usize::MAX));
            if retained > 0 {
                log.file.write_all(&chunk[..retained]).await?;
                log.written = log.written.saturating_add(retained as u64);
            }
            if retained < read {
                log.file.write_all(TERMINAL_LOG_TRUNCATION_MARKER).await?;
                log.written = log
                    .written
                    .saturating_add(TERMINAL_LOG_TRUNCATION_MARKER.len() as u64);
                log.truncated = true;
            }
            log.file.flush().await?;
        }
        drop(log);
        runtime.notify_terminal_output(session_id);
        if let Some(emitter) = &emitter {
            emitter.emit(crate::ToolUpdate::Output {
                stream,
                bytes: chunk[..read].to_vec(),
            });
        }
        if let Some(error) = read_error {
            return Err(error);
        }
    }
}

fn shell_state_snapshot(
    shell: &DetectedShell,
    shell_state: &ShellState,
    ctx: &ToolContext,
) -> (PathBuf, HashMap<String, String>, Vec<String>) {
    let mut env_vars = shell_state.env_vars.clone();
    apply_non_interactive_env(&mut env_vars);
    if cfg!(windows)
        && shell.kind == ShellKind::PowerShell
        && shell
            .path
            .file_stem()
            .and_then(|name| name.to_str())
            .is_some_and(|name| name.eq_ignore_ascii_case("powershell"))
        && lookup_env_value(&env_vars, "PSModulePath", true).is_none()
    {
        // An intermediate process inherits PS7's module paths without its PS5 isolation.
        // Empty lets PS5 use default module discovery through ACP's env-only interface.
        // Explicit session overrides remain authoritative.
        env_vars.insert("PSModulePath".to_string(), String::new());
    }
    let removed_env_vars = shell_state
        .removed_env_vars
        .iter()
        .filter(|key| !is_non_interactive_env_key(key, cfg!(windows)))
        .cloned()
        .collect();
    (
        shell_state
            .cwd
            .clone()
            .unwrap_or_else(|| ctx.working_dir.clone()),
        env_vars,
        removed_env_vars,
    )
}

fn create_private_state_file(path: &Path) -> std::io::Result<()> {
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        options.mode(0o600);
    }
    options.open(path).map(drop)
}

fn shell_state_from_payload(payload: &ShellStatePayload, case_insensitive: bool) -> ShellState {
    let path = PathBuf::from(&payload.cwd);
    ShellState {
        cwd: path.exists().then_some(path),
        env_vars: persistent_env_overrides(payload, case_insensitive),
        removed_env_vars: persistent_env_removals(payload, case_insensitive),
    }
}

fn persistent_env_overrides(
    payload: &ShellStatePayload,
    case_insensitive: bool,
) -> HashMap<String, String> {
    let baseline = std::env::vars().collect::<HashMap<_, _>>();
    payload
        .env
        .iter()
        .filter(|(key, value)| {
            !is_non_interactive_env_key(key, case_insensitive)
                && lookup_env_value(&baseline, key, case_insensitive) != Some(value)
        })
        .map(|(key, value)| (key.clone(), value.clone()))
        .collect()
}

fn persistent_env_removals(payload: &ShellStatePayload, case_insensitive: bool) -> HashSet<String> {
    std::env::vars()
        .map(|(key, _)| key)
        .filter(|key| !is_non_interactive_env_key(key, case_insensitive))
        .filter(|key| {
            !payload.env.iter().any(|(candidate, _)| {
                if case_insensitive {
                    candidate.eq_ignore_ascii_case(key)
                } else {
                    candidate == key
                }
            })
        })
        .collect()
}

fn apply_non_interactive_env(env: &mut HashMap<String, String>) {
    for &(key, value) in NON_INTERACTIVE_ENV
        .iter()
        .chain(NON_INTERACTIVE_ASKPASS_ENV)
    {
        if cfg!(windows) {
            env.retain(|candidate, _| !candidate.eq_ignore_ascii_case(key));
        }
        env.insert(key.to_string(), value.to_string());
    }
}

fn is_non_interactive_env_key(key: &str, case_insensitive: bool) -> bool {
    let matches = |candidate: &str| {
        if case_insensitive {
            candidate.eq_ignore_ascii_case(key)
        } else {
            candidate == key
        }
    };
    if NON_INTERACTIVE_ENV
        .iter()
        .chain(NON_INTERACTIVE_ASKPASS_ENV)
        .any(|(candidate, _)| matches(candidate))
    {
        return true;
    }
    false
}

fn lookup_env_value<'a>(
    env: &'a HashMap<String, String>,
    key: &str,
    case_insensitive: bool,
) -> Option<&'a String> {
    if case_insensitive {
        env.iter()
            .find(|(candidate, _)| candidate.eq_ignore_ascii_case(key))
            .map(|(_, value)| value)
    } else {
        env.get(key)
    }
}

fn retained_log_path(runtime_session_id: &str, process_session_id: u32) -> PathBuf {
    let safe_session = runtime_session_id
        .chars()
        .map(|ch| if ch.is_ascii_alphanumeric() { ch } else { '-' })
        .collect::<String>();
    std::env::temp_dir().join(format!(
        "mimir-shell-{safe_session}-{process_session_id}-{}.log",
        uuid::Uuid::new_v4()
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn streamed_batches_preserve_bytes_through_deadline_eof_and_log_truncation() {
        let file = tempfile::NamedTempFile::new().unwrap();
        let log = std::sync::Arc::new(tokio::sync::Mutex::new(BoundedTerminalLog {
            file: tokio::fs::File::from_std(file.reopen().unwrap()),
            written: 0,
            limit: 128,
            truncated: false,
        }));
        let (mut writer, reader) = tokio::io::duplex(128 * 1024);
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        let emitter = ToolUpdateEmitter::new(move |update| {
            let crate::ToolUpdate::Output { stream, bytes } = update else {
                panic!("shell emitted a non-output update");
            };
            tx.send((stream, bytes)).unwrap();
        });
        let task = tokio::spawn(read_terminal_stream(
            reader,
            log,
            crate::ToolRuntimeState::default(),
            1,
            Some(std::sync::Arc::new(emitter)),
            ShellOutputStream::Stderr,
        ));

        // Tiny writes are collected without waiting for EOF; split UTF-8 is unchanged.
        for byte in "€ hello".as_bytes() {
            writer.write_all(&[*byte]).await.unwrap();
        }
        let first = tokio::time::timeout(Duration::from_secs(1), rx.recv())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(first.1, "€ hello".as_bytes());
        assert_eq!(first.0, ShellOutputStream::Stderr);
        assert_eq!(std::fs::read(file.path()).unwrap(), first.1);

        // A full batch publishes immediately, and the final partial batch flushes at EOF.
        let burst = vec![b'x'; 64 * 1024];
        writer.write_all(&burst).await.unwrap();
        let full = tokio::time::timeout(Duration::from_secs(1), rx.recv())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(full.1, burst);
        writer.write_all(b"last bytes").await.unwrap();
        drop(writer);
        task.await.unwrap().unwrap();
        assert_eq!(rx.recv().await.unwrap().1, b"last bytes");
        assert!(rx.recv().await.is_none());
        let retained = std::fs::read(file.path()).unwrap();
        assert_eq!(retained.len(), 128);
        assert!(retained.ends_with(TERMINAL_LOG_TRUNCATION_MARKER));
    }

    fn test_ctx(name: &str) -> ToolContext {
        ToolContext {
            session_id: name.to_string(),
            ..crate::test_support::tool_context(std::env::temp_dir())
        }
    }

    #[derive(Default)]
    struct LocalProcessAdapter {
        launches: std::sync::Mutex<Vec<ShellProcessLaunch>>,
    }

    struct LocalProcessResult {
        output: std::sync::Mutex<String>,
        exit_code: Option<i32>,
    }

    #[async_trait::async_trait]
    impl crate::ShellProcessAdapter for LocalProcessAdapter {
        async fn start(
            &self,
            launch: ShellProcessLaunch,
            _ctx: &ToolContext,
        ) -> Result<crate::ShellProcessHandle, String> {
            self.launches
                .lock()
                .expect("launches mutex")
                .push(launch.clone());
            let output = tokio::process::Command::new(&launch.program)
                .args(&launch.args)
                .current_dir(&launch.cwd)
                .envs(launch.env)
                .output()
                .await
                .map_err(|error| error.to_string())?;
            let mut text = String::from_utf8_lossy(&output.stdout).into_owned();
            text.push_str(&String::from_utf8_lossy(&output.stderr));
            Ok(std::sync::Arc::new(LocalProcessResult {
                output: std::sync::Mutex::new(text),
                exit_code: output.status.code(),
            }))
        }
    }

    #[async_trait::async_trait]
    impl crate::ShellProcess for LocalProcessResult {
        async fn wait(&self) -> Result<Option<i32>, String> {
            Ok(self.exit_code)
        }

        async fn output(&self) -> Result<crate::ShellProcessOutput, String> {
            Ok(crate::ShellProcessOutput {
                output: std::mem::take(&mut *self.output.lock().unwrap()),
                truncated: false,
            })
        }

        async fn kill(&self) -> Result<(), String> {
            Ok(())
        }

        fn retire(&self) {}
    }

    #[derive(Default)]
    struct GatedProcess {
        finished: tokio_util::sync::CancellationToken,
        kills: std::sync::atomic::AtomicUsize,
        retirements: std::sync::atomic::AtomicUsize,
    }

    #[async_trait::async_trait]
    impl crate::ShellProcess for GatedProcess {
        async fn wait(&self) -> Result<Option<i32>, String> {
            self.finished.cancelled().await;
            Ok(Some(0))
        }
        async fn output(&self) -> Result<crate::ShellProcessOutput, String> {
            Ok(crate::ShellProcessOutput::default())
        }
        async fn kill(&self) -> Result<(), String> {
            self.kills.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            self.finished.cancel();
            Ok(())
        }
        fn retire(&self) {
            self.retirements
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            self.finished.cancel();
        }
    }

    struct GatedProcessAdapter {
        process: std::sync::Arc<GatedProcess>,
        rollback: bool,
    }

    #[async_trait::async_trait]
    impl crate::ShellProcessAdapter for GatedProcessAdapter {
        async fn start(
            &self,
            _launch: ShellProcessLaunch,
            ctx: &ToolContext,
        ) -> Result<crate::ShellProcessHandle, String> {
            if self.rollback {
                ctx.tool_runtime.clear_shell_state();
            }
            Ok(self.process.clone())
        }
    }

    #[tokio::test]
    async fn retained_operations_keep_the_launch_handle_after_adapter_replacement_and_removal() {
        use std::sync::{Arc, atomic::Ordering};
        let ctx = test_ctx("immutable-launch-handle");
        let original = Arc::new(GatedProcess::default());
        let adapter: crate::ShellProcessAdapterHandle = Arc::new(GatedProcessAdapter {
            process: original.clone(),
            rollback: false,
        });
        ctx.extensions.insert(adapter);
        let result = ShellTool
            .execute(
                serde_json::json!({"command":"held", "yield_time_ms":250}),
                &ctx,
            )
            .await;
        let session_id = result.metadata.as_ref().unwrap()["sessionId"]
            .as_u64()
            .unwrap();
        let replacement = Arc::new(GatedProcess::default());
        let adapter: crate::ShellProcessAdapterHandle = Arc::new(GatedProcessAdapter {
            process: replacement.clone(),
            rollback: false,
        });
        ctx.extensions.insert(adapter);
        ShellTool
            .execute(
                serde_json::json!({"action":"terminate", "session_id":session_id}),
                &ctx,
            )
            .await;
        assert_eq!(original.kills.load(Ordering::SeqCst), 1);
        assert_eq!(replacement.kills.load(Ordering::SeqCst), 0);
        ctx.extensions.remove::<crate::ShellProcessAdapterHandle>();
        let inspected = ShellTool
            .execute(
                serde_json::json!({"action":"inspect", "session_id":session_id}),
                &ctx,
            )
            .await;
        assert!(
            inspected.metadata.is_some(),
            "inspection must not require an ambient adapter"
        );
        ctx.tool_runtime.clear_shell_state();
        assert_eq!(original.retirements.load(Ordering::SeqCst), 1);
        assert_eq!(replacement.retirements.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn failed_frontend_registration_retires_the_created_launch() {
        use std::sync::{Arc, atomic::Ordering};
        let ctx = test_ctx("launch-registration-rollback");
        let process = Arc::new(GatedProcess::default());
        let adapter: crate::ShellProcessAdapterHandle = Arc::new(GatedProcessAdapter {
            process: process.clone(),
            rollback: true,
        });
        ctx.extensions.insert(adapter);
        let result = ShellTool
            .execute(serde_json::json!({"command":"rollback"}), &ctx)
            .await;
        assert!(result.is_error);
        assert_eq!(process.retirements.load(Ordering::SeqCst), 1);
        assert!(ctx.tool_runtime.retained_terminals().is_empty());
        for _ in 0..32 {
            assert!(
                ctx.tool_runtime.allocate_terminal_session_id().is_some(),
                "rollback must release its reservation"
            );
        }
    }

    #[test]
    fn frontend_shell_commands_disconnect_stdin_on_every_platform() {
        let posix = DetectedShell::new(ShellKind::Bash, "/bin/bash");
        let (program, args) = disconnected_frontend_command(&posix, "echo ready");
        assert_eq!(program, "/bin/bash");
        assert_eq!(args, ["-c", "exec </dev/null\necho ready"]);

        let cmd = DetectedShell::new(ShellKind::Cmd, r"C:\Windows\System32\cmd.exe");
        let (program, args) = disconnected_frontend_command(&cmd, "echo ready");
        assert_eq!(program, r"C:\Windows\System32\cmd.exe");
        assert_eq!(args, ["/V:ON", "/C", "(echo ready) <NUL"]);

        let powershell = DetectedShell::new(
            ShellKind::PowerShell,
            r"C:\Program Files\PowerShell\7\pwsh.exe",
        );
        let (_, args) = disconnected_frontend_command(&powershell, "Write-Output ready");
        assert_eq!(&args[..3], ["/D", "/S", "/C"]);
        assert!(args[3].contains("-EncodedCommand"));
        assert!(args[3].ends_with(" <NUL"));
        assert!(!args[3].contains("Write-Output ready"));
    }

    #[cfg(windows)]
    #[test]
    fn windows_powershell_module_path_isolation() {
        let ctx = test_ctx("windows-powershell-modules");
        let shell = DetectedShell::new(ShellKind::PowerShell, "powershell.exe");
        let state = ShellState::default();
        let (_, env, _) = shell_state_snapshot(&shell, &state, &ctx);
        assert_eq!(env.get("PSModulePath").map(String::as_str), Some(""));
        for shell in [
            DetectedShell::new(ShellKind::PowerShell, "pwsh.exe"),
            DetectedShell::new(ShellKind::Cmd, "cmd.exe"),
        ] {
            let (_, env, _) = shell_state_snapshot(&shell, &state, &ctx);
            assert!(!env.contains_key("PSModulePath"));
        }
        let mut state = state;
        state
            .env_vars
            .insert("psmodulepath".into(), r"C:\Custom modules".into());
        let (_, env, _) = shell_state_snapshot(&shell, &state, &ctx);
        assert_eq!(env.get("psmodulepath"), state.env_vars.get("psmodulepath"));
        assert!(!env.contains_key("PSModulePath"));
    }

    #[cfg(windows)]
    #[test]
    fn windows_powershell_cmdlets_work_through_intermediate_process() {
        // Capture PS7's environment as a Rust/ACP parent would inherit it.
        let Ok(inherited) = std::process::Command::new("pwsh")
            .args([
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                "[Console]::Write($env:PSModulePath)",
            ])
            .output()
        else {
            return; // PowerShell 7 is optional locally; release CI runs this from pwsh.
        };
        assert!(inherited.status.success());
        let inherited = String::from_utf8(inherited.stdout).unwrap();
        let shell = DetectedShell::new(ShellKind::PowerShell, "powershell.exe");
        let script = "$ErrorActionPreference = 'Stop'; Get-Acl -LiteralPath $env:TEMP | Out-Null; Write-Output 'acl-ok'";
        let broken = std::process::Command::new(&shell.path)
            .args(shell.command_args(script))
            .env("PSModulePath", &inherited)
            .output()
            .unwrap();
        assert!(
            !broken.status.success(),
            "unisolated PS7 module path should reproduce the cmdlet failure"
        );

        let ctx = test_ctx("windows-powershell-parent");
        let (_, env, _) = shell_state_snapshot(&shell, &ShellState::default(), &ctx);
        for frontend in [false, true] {
            let state_file = tempfile::NamedTempFile::new().unwrap().into_temp_path();
            let wrapped = wrap_state_command(shell.kind, script);
            let (program, args) = if frontend {
                disconnected_frontend_command(&shell, &wrapped)
            } else {
                (shell.path_display(), shell.command_args(&wrapped))
            };
            let mut command = std::process::Command::new(program);
            if frontend {
                use std::os::windows::process::CommandExt;
                // cmd /C parses shell syntax, not C-runtime escaped arguments.
                command.args(&args[..3]).raw_arg(format!("\"{}\"", args[3]));
            } else {
                command.args(args);
            }
            let output = command
                .env("PSModulePath", &inherited)
                .envs(&env)
                .env(STATE_FILE_ENV, &state_file)
                .output()
                .unwrap();
            assert!(
                output.status.success(),
                "{}",
                String::from_utf8_lossy(&output.stderr)
            );
            assert!(String::from_utf8_lossy(&output.stdout).contains("acl-ok"));
            let payload =
                parse_state_payload(&std::fs::read_to_string(&state_file).unwrap()).unwrap();
            assert_eq!(payload.exit_code, 0);
        }
    }

    #[test]
    fn non_interactive_environment_is_transient_and_platform_aware() {
        let ctx = test_ctx("non-interactive-env-policy");
        let mut state = ShellState::default();
        state.env_vars.insert("CI".to_string(), "0".to_string());
        state.removed_env_vars.insert("TERM".to_string());
        let (_, env, removed) = shell_state_snapshot(&default_shell(), &state, &ctx);

        for &(key, value) in NON_INTERACTIVE_ENV {
            assert_eq!(env.get(key).map(String::as_str), Some(value), "{key}");
        }
        assert!(!removed.iter().any(|key| key == "TERM"));
        for &(key, value) in NON_INTERACTIVE_ASKPASS_ENV {
            assert_eq!(env.get(key).map(String::as_str), Some(value), "{key}");
        }

        let mut captured = NON_INTERACTIVE_ENV
            .iter()
            .chain(NON_INTERACTIVE_ASKPASS_ENV)
            .map(|&(key, value)| (key.to_string(), value.to_string()))
            .collect::<Vec<_>>();
        captured.push(("MIMIR_SHELL_POLICY_TEST".to_string(), "ready".to_string()));
        let payload =
            ShellStatePayload::new(std::env::temp_dir().display().to_string(), captured, 0);
        let persisted = shell_state_from_payload(&payload, cfg!(windows));
        assert_eq!(
            persisted
                .env_vars
                .get("MIMIR_SHELL_POLICY_TEST")
                .map(String::as_str),
            Some("ready")
        );
        assert!(
            persisted
                .env_vars
                .keys()
                .all(|key| !is_non_interactive_env_key(key, cfg!(windows)))
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn native_and_frontend_shells_receive_policy_and_eof_stdin() {
        let command = r#"printf '%s\n' "$NO_COLOR|$CI|$TERM|$PAGER|$GIT_PAGER|$GIT_TERMINAL_PROMPT|$GIT_OPTIONAL_LOCKS|$GIT_ASKPASS|$SSH_ASKPASS|$DEBIAN_FRONTEND|$PIP_NO_INPUT|$PIP_DISABLE_PIP_VERSION_CHECK|$HOMEBREW_NO_AUTO_UPDATE|$NPM_CONFIG_YES"; if IFS= read -r value; then printf 'stdin=open\n'; else printf 'stdin=eof\n'; fi"#;
        let expected = "1|1|dumb|cat|cat|0|0|/bin/false|/bin/false|noninteractive|1|1|1|true";

        let native_ctx = test_ctx("native-non-interactive-shell");
        let native = ShellTool
            .execute(serde_json::json!({"command": command}), &native_ctx)
            .await;
        assert!(!native.is_error, "{}", native.content);
        assert!(native.content.contains(expected), "{}", native.content);
        assert!(native.content.contains("stdin=eof"), "{}", native.content);
        assert!(
            native_ctx
                .tool_runtime
                .shell_state_snapshot()
                .env_vars
                .keys()
                .all(|key| !is_non_interactive_env_key(key, false))
        );

        let frontend_ctx = test_ctx("frontend-non-interactive-shell");
        let adapter = std::sync::Arc::new(LocalProcessAdapter::default());
        let handle: crate::ShellProcessAdapterHandle = adapter.clone();
        frontend_ctx.extensions.insert(handle);
        let frontend = ShellTool
            .execute(serde_json::json!({"command": command}), &frontend_ctx)
            .await;
        assert!(!frontend.is_error, "{}", frontend.content);
        assert!(frontend.content.contains(expected), "{}", frontend.content);
        assert!(
            frontend.content.contains("stdin=eof"),
            "{}",
            frontend.content
        );
        let launches = adapter.launches.lock().expect("launches mutex");
        let launch = launches.last().expect("frontend launch");
        for &(key, value) in NON_INTERACTIVE_ENV {
            assert!(
                launch
                    .env
                    .iter()
                    .any(|(name, actual)| name == key && actual == value)
            );
        }
    }

    #[test]
    fn contract_uses_cursor_free_numeric_sessions() {
        let schema = ShellTool.input_schema().to_string();
        let contract = ShellTool.contract();
        assert!(schema.contains("session_id"));
        assert!(schema.contains("yield_time_ms"));
        assert!(!schema.contains("terminal_id"));
        assert!(!schema.contains("cursor"));
        assert!(!schema.contains("background"));
        assert!(contract.usage.contains("drains only unread output"));
        assert!(
            contract
                .examples
                .iter()
                .all(|example| !example.contains("cursor"))
        );
    }

    #[test]
    fn redraw_and_ansi_output_is_normalized() {
        assert_eq!(
            normalize_terminal_output("old\rnew\n\u{1b}[2Kdone\n"),
            "new\ndone\n"
        );
    }

    #[test]
    fn redraw_frames_wait_for_line_end_across_drains() {
        let file = tempfile::NamedTempFile::new().expect("terminal log");
        std::fs::write(file.path(), b"old").expect("seed log");
        let (output, consumed) =
            read_terminal_output(file.path(), 0, 3, false, MAX_TERMINAL_READ_BYTES)
                .expect("partial read");
        assert_eq!((output, consumed), (String::new(), 0));

        std::fs::write(file.path(), b"old\rnew\n").expect("replace log");
        let (output, consumed) =
            read_terminal_output(file.path(), 0, 8, false, MAX_TERMINAL_READ_BYTES)
                .expect("completed redraw read");
        assert_eq!(output, "new\n");
        assert_eq!(consumed, 8);
    }

    #[test]
    fn terminal_reads_respect_utf8_boundaries_and_response_cap() {
        let file = tempfile::NamedTempFile::new().expect("terminal log");
        let mut bytes = vec![b'x'; usize::try_from(MAX_TERMINAL_READ_BYTES).unwrap() - 1];
        bytes.extend_from_slice("🙂".as_bytes());
        std::fs::write(file.path(), &bytes).expect("write utf8 log");
        let (first, consumed) = read_terminal_output(
            file.path(),
            0,
            MAX_TERMINAL_READ_BYTES + 3,
            true,
            MAX_TERMINAL_READ_BYTES,
        )
        .expect("bounded utf8 read");
        assert_eq!(first.len() as u64, MAX_TERMINAL_READ_BYTES - 1);
        assert_eq!(consumed, MAX_TERMINAL_READ_BYTES - 1);
        let (second, consumed) =
            read_terminal_output(file.path(), consumed, 4, true, 4).expect("remaining utf8 read");
        assert_eq!(second, "🙂");
        assert_eq!(consumed, 4);

        std::fs::write(
            file.path(),
            vec![b'a'; usize::try_from(MAX_TERMINAL_READ_BYTES + 3).unwrap()],
        )
        .expect("write capped log");
        let (output, consumed) = read_terminal_output(
            file.path(),
            0,
            MAX_TERMINAL_READ_BYTES + 3,
            true,
            MAX_TERMINAL_READ_BYTES,
        )
        .expect("capped read");
        assert_eq!(output.len() as u64, MAX_TERMINAL_READ_BYTES);
        assert_eq!(consumed, MAX_TERMINAL_READ_BYTES);
    }

    #[tokio::test]
    async fn terminal_log_is_bounded_and_marks_truncation() {
        let file = tempfile::NamedTempFile::new().expect("terminal log");
        let writer = tokio::fs::OpenOptions::new()
            .write(true)
            .truncate(true)
            .open(file.path())
            .await
            .expect("open log");
        let limit = TERMINAL_LOG_TRUNCATION_MARKER.len() as u64 + 8;
        let log = std::sync::Arc::new(tokio::sync::Mutex::new(BoundedTerminalLog {
            file: writer,
            written: 0,
            limit,
            truncated: false,
        }));
        let (mut input, output) = tokio::io::duplex(128);
        let reader = tokio::spawn(read_terminal_stream(
            output,
            log,
            crate::ToolRuntimeState::new(),
            1234,
            None,
            ShellOutputStream::Stdout,
        ));
        input
            .write_all(&vec![b'x'; 256])
            .await
            .expect("write output");
        input.shutdown().await.expect("close output");
        reader.await.expect("reader task").expect("reader result");
        let retained = std::fs::read(file.path()).expect("read retained log");
        assert!(retained.ends_with(TERMINAL_LOG_TRUNCATION_MARKER));
        assert!(retained.len() as u64 <= limit);
    }

    #[tokio::test]
    async fn short_command_returns_terminal_state_without_session_retention() {
        let ctx = test_ctx("short-retained-shell");
        let result = ShellTool
            .execute(serde_json::json!({"command": "printf hello"}), &ctx)
            .await;
        assert!(!result.is_error, "{}", result.content);
        assert_eq!(result.content, "Process completed, exit code 0\nhello");
        assert_eq!(
            result.display_content,
            vec![mimir_types::DisplayContent::text(&result.content)]
        );
        assert!(ctx.tool_runtime.retained_terminals().is_empty());
        assert_eq!(result.metadata.as_ref().unwrap()["status"], "completed");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn nonzero_exit_reports_failed_terminal_state() {
        let ctx = test_ctx("failed-retained-shell");
        let result = ShellTool
            .execute(
                serde_json::json!({"command": "printf failure; exit 7"}),
                &ctx,
            )
            .await;
        assert!(result.is_error);
        assert!(result.content.contains("failure"));
        assert_eq!(result.metadata.as_ref().unwrap()["status"], "failed");
        assert_eq!(result.metadata.as_ref().unwrap()["exitCode"], 7);
        assert!(ctx.tool_runtime.retained_terminals().is_empty());
    }

    #[test]
    fn shell_titles_identify_operations_without_repeating_commands() {
        assert_eq!(
            ShellTool
                .presentation(&serde_json::json!({"command": "first\nsecond"}))
                .title,
            "Run command"
        );
        for (action, title) in [
            ("inspect", "Inspect command 1234"),
            ("terminate", "Stop command 1234"),
        ] {
            assert_eq!(
                ShellTool
                    .presentation(&serde_json::json!({"action": action, "session_id": 1234}))
                    .title,
                title
            );
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn completed_large_output_remains_inspectable_until_fully_drained() {
        let ctx = test_ctx("large-completed-output");
        let started = ShellTool
            .execute(
                serde_json::json!({
                    "command": "yes 1234567890 | head -n 7000",
                    "yield_time_ms": 30_000
                }),
                &ctx,
            )
            .await;
        assert!(!started.is_error, "{}", started.content);
        assert_eq!(started.metadata.as_ref().unwrap()["status"], "completed");
        assert_eq!(started.metadata.as_ref().unwrap()["hasUnreadOutput"], true);
        let session_id = u32::try_from(
            started.metadata.as_ref().unwrap()["sessionId"]
                .as_u64()
                .expect("completed output session"),
        )
        .expect("value is within the supported range");

        let mut output = started.content;
        loop {
            let result = ShellTool
                .execute(
                    serde_json::json!({"action": "inspect", "session_id": session_id}),
                    &ctx,
                )
                .await;
            output.push_str(&result.content);
            if result.metadata.as_ref().unwrap()["hasUnreadOutput"] == false {
                break;
            }
        }
        assert!(output.len() > 70_000);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn retained_inspection_drains_without_a_model_cursor() {
        let ctx = test_ctx("draining-retained-shell");
        let started = ShellTool
            .execute(
                serde_json::json!({
                    "command": "printf 'first\\n'; sleep 1; printf second",
                    "yield_time_ms": 250
                }),
                &ctx,
            )
            .await;
        assert!(!started.is_error, "{}", started.content);
        let session_id = u32::try_from(
            started.metadata.as_ref().unwrap()["sessionId"]
                .as_u64()
                .expect("numeric session"),
        )
        .expect("value is within the supported range");
        assert!((1_000..100_000).contains(&session_id));
        assert!(started.content.contains("first"));

        let mut finished = ShellTool
            .execute(
                serde_json::json!({"action": "inspect", "session_id": session_id}),
                &ctx,
            )
            .await;
        let mut inspected_output = finished.content.clone();
        while finished.metadata.as_ref().unwrap()["status"] == "running" {
            finished = ShellTool
                .execute(
                    serde_json::json!({"action": "inspect", "session_id": session_id}),
                    &ctx,
                )
                .await;
            inspected_output.push_str(&finished.content);
        }
        assert!(!finished.is_error, "{}", finished.content);
        assert!(inspected_output.contains("second"));
        assert!(!inspected_output.contains("first"));
        assert_eq!(finished.metadata.as_ref().unwrap()["status"], "completed");
        assert!(ctx.tool_runtime.retained_terminal(session_id).is_some());
        let repeated = ShellTool
            .execute(
                serde_json::json!({"action": "inspect", "session_id": session_id}),
                &ctx,
            )
            .await;
        assert_eq!(repeated.metadata.as_ref().unwrap()["status"], "completed");
        assert!(repeated.content.contains("completed with no new output"));
        assert_eq!(
            repeated.display_content,
            vec![mimir_types::DisplayContent::text(&repeated.content)]
        );
        assert!(
            repeated
                .content
                .contains(&format!("session ID {session_id}"))
        );
        assert!(repeated.content.contains("exit code 0"));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn retained_process_outlives_the_launch_run_token() {
        let ctx = test_ctx("retained-after-run-cancel");
        let started = ShellTool
            .execute(
                serde_json::json!({
                    "command": "sleep 1; printf 'survived\\n'",
                    "yield_time_ms": 250
                }),
                &ctx,
            )
            .await;
        let session_id = u32::try_from(
            started.metadata.as_ref().unwrap()["sessionId"]
                .as_u64()
                .expect("numeric session"),
        )
        .expect("value is within the supported range");
        assert_eq!(started.metadata.as_ref().unwrap()["status"], "running");

        ctx.cancel_token.cancel();
        let mut inspected = String::new();
        loop {
            let result = ShellTool
                .execute(
                    serde_json::json!({"action": "inspect", "session_id": session_id}),
                    &ctx,
                )
                .await;
            inspected.push_str(&result.content);
            if result.metadata.as_ref().unwrap()["status"] != "running" {
                assert_eq!(result.metadata.as_ref().unwrap()["status"], "completed");
                break;
            }
        }
        assert!(inspected.contains("survived"));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn inspect_collects_output_for_the_full_wait_window() {
        let ctx = test_ctx("full-window-long-poll");
        let started = ShellTool
            .execute(
                serde_json::json!({
                    "command": "sleep 1; printf 'tick\n'; sleep 5; printf 'finished\n'",
                    "yield_time_ms": 250
                }),
                &ctx,
            )
            .await;
        let session_id = u32::try_from(
            started.metadata.as_ref().unwrap()["sessionId"]
                .as_u64()
                .expect("numeric session"),
        )
        .expect("value is within the supported range");

        let before = Instant::now();
        let waiting = ShellTool
            .execute(
                serde_json::json!({
                    "action": "inspect",
                    "session_id": session_id,
                    "yield_time_ms": 5_000
                }),
                &ctx,
            )
            .await;
        assert!(before.elapsed() >= Duration::from_millis(4_500));
        assert_eq!(waiting.metadata.as_ref().unwrap()["status"], "running");

        let wait_metadata = waiting.metadata.as_ref().unwrap();
        assert_eq!(wait_metadata["requestedYieldTimeMs"], 5_000);
        assert_eq!(wait_metadata["effectiveYieldTimeMs"], 5_000);
        assert_eq!(wait_metadata["waitOutcome"], "wait_expired");
        assert!(waiting.content.contains("tick"));

        let completed = ShellTool
            .execute(
                serde_json::json!({
                    "action": "inspect",
                    "session_id": session_id,
                    "yield_time_ms": 5_000
                }),
                &ctx,
            )
            .await;
        assert_eq!(completed.metadata.as_ref().unwrap()["status"], "completed");

        assert_eq!(
            completed.metadata.as_ref().unwrap()["waitOutcome"],
            "process_exited"
        );
        assert!(completed.content.contains("finished"));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn timeout_preserves_partial_output_and_reports_terminal_state() {
        let ctx = test_ctx("retained-timeout-output");
        let result = ShellTool
            .execute(
                serde_json::json!({
                    "command": "printf 'before-timeout\\n'; sleep 30",
                    "timeout_seconds": 1,
                    "yield_time_ms": 1500
                }),
                &ctx,
            )
            .await;
        assert!(result.is_error);
        assert!(result.content.contains("before-timeout"));
        assert_eq!(result.metadata.as_ref().unwrap()["status"], "terminated");
        assert_eq!(result.metadata.as_ref().unwrap()["timedOut"], true);
        assert!(ctx.tool_runtime.retained_terminals().is_empty());
    }
    #[cfg(unix)]
    #[tokio::test]
    async fn inherited_output_pipes_cannot_outlive_the_total_timeout() {
        let ctx = test_ctx("inherited-output-timeout");
        let before = Instant::now();
        let result = ShellTool
            .execute(
                serde_json::json!({
                    "command": "sleep 30 & printf 'leader-finished\\n'",
                    "timeout_seconds": 1,
                    "yield_time_ms": 2_000
                }),
                &ctx,
            )
            .await;
        assert!(before.elapsed() < Duration::from_secs(4));
        assert!(result.is_error);
        assert!(result.content.contains("leader-finished"));
        assert_eq!(result.metadata.as_ref().unwrap()["status"], "terminated");
        assert_eq!(result.metadata.as_ref().unwrap()["timedOut"], true);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn completed_commands_persist_cwd_and_environment_state() {
        let workspace = tempfile::tempdir().expect("workspace");
        let destination = workspace.path().join("nested");
        std::fs::create_dir(&destination).expect("nested directory");
        let mut ctx = test_ctx("retained-shell-state");
        ctx.working_dir = workspace.path().to_path_buf();
        let command = format!(
            "cd '{}'; export MIMIR_RETAINED_ENV=ready",
            destination.display()
        );
        let result = ShellTool
            .execute(serde_json::json!({"command": command}), &ctx)
            .await;
        assert!(!result.is_error, "{}", result.content);
        let state = ctx.tool_runtime.shell_state_snapshot();
        assert_eq!(state.cwd.as_deref(), Some(destination.as_path()));
        assert_eq!(
            state.env_vars.get("MIMIR_RETAINED_ENV").map(String::as_str),
            Some("ready")
        );
    }
    #[cfg(unix)]
    #[tokio::test]
    async fn frontend_adapter_uses_canonical_cwd_environment_and_state_persistence() {
        let workspace = tempfile::tempdir().expect("workspace");
        let destination = workspace.path().join("nested");
        std::fs::create_dir(&destination).expect("nested directory");
        let mut ctx = test_ctx("frontend-shell-state");
        ctx.working_dir = workspace.path().to_path_buf();
        let adapter = std::sync::Arc::new(LocalProcessAdapter::default());
        let handle: crate::ShellProcessAdapterHandle = adapter.clone();
        ctx.extensions.insert(handle);

        let command = format!(
            "cd '{}'; export MIMIR_FRONTEND_ENV=ready",
            destination.display()
        );
        let first = ShellTool
            .execute(serde_json::json!({"command": command}), &ctx)
            .await;
        assert!(!first.is_error, "{}", first.content);

        let second = ShellTool
            .execute(
                serde_json::json!({"command": "printf '%s\\n' \"$MIMIR_FRONTEND_ENV\"; pwd"}),
                &ctx,
            )
            .await;
        assert!(!second.is_error, "{}", second.content);
        assert!(second.content.contains("ready"));
        assert!(second.content.contains(&destination.display().to_string()));

        let launches = adapter.launches.lock().expect("launches mutex");
        assert_eq!(launches.len(), 2);
        assert_eq!(launches[1].cwd, destination);
        assert!(
            launches[1]
                .env
                .iter()
                .any(|(name, value)| name == "MIMIR_FRONTEND_ENV" && value == "ready")
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn retained_inspection_honors_active_cancellation() {
        let ctx = test_ctx("cancel-retained-inspection");
        let started = ShellTool
            .execute(
                serde_json::json!({"command": "sleep 30", "yield_time_ms": 250}),
                &ctx,
            )
            .await;
        let session_id = u32::try_from(
            started.metadata.as_ref().unwrap()["sessionId"]
                .as_u64()
                .expect("numeric session"),
        )
        .expect("u32 session");
        let inspect_ctx = ctx.clone();
        let cancel = inspect_ctx.cancel_token.clone();
        let inspection = tokio::spawn(async move {
            ShellTool
                .execute(
                    serde_json::json!({
                        "action": "inspect",
                        "session_id": session_id,
                        "yield_time_ms": 300_000
                    }),
                    &inspect_ctx,
                )
                .await
        });
        tokio::time::sleep(Duration::from_millis(50)).await;
        cancel.cancel();
        let result = tokio::time::timeout(Duration::from_secs(1), inspection)
            .await
            .expect("inspection should cancel promptly")
            .expect("inspection task");
        assert_eq!(result.metadata.as_ref().unwrap()["status"], "running");

        assert_eq!(
            result.metadata.as_ref().unwrap()["waitOutcome"],
            "cancelled"
        );

        let terminated = ShellTool
            .execute(
                serde_json::json!({"action": "terminate", "session_id": session_id}),
                &ctx,
            )
            .await;
        assert_eq!(
            terminated.metadata.as_ref().unwrap()["status"],
            "terminated"
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn concurrent_inspectors_return_when_process_exits() {
        let ctx = test_ctx("concurrent-inspection-exit");
        let started = ShellTool
            .execute(
                serde_json::json!({"command": "sleep 1", "yield_time_ms": 250}),
                &ctx,
            )
            .await;
        let session_id = u32::try_from(
            started.metadata.as_ref().unwrap()["sessionId"]
                .as_u64()
                .expect("numeric session"),
        )
        .expect("value is within the supported range");

        let first_ctx = ctx.clone();
        let first = tokio::spawn(async move {
            ShellTool
                .execute(
                    serde_json::json!({
                        "action": "inspect",
                        "session_id": session_id,
                        "yield_time_ms": 300_000
                    }),
                    &first_ctx,
                )
                .await
        });
        tokio::time::sleep(Duration::from_millis(50)).await;
        let second_ctx = ctx.clone();
        let second = tokio::spawn(async move {
            ShellTool
                .execute(
                    serde_json::json!({
                        "action": "inspect",
                        "session_id": session_id,
                        "yield_time_ms": 300_000
                    }),
                    &second_ctx,
                )
                .await
        });

        for inspection in [first, second] {
            let result = tokio::time::timeout(Duration::from_secs(3), inspection)
                .await
                .expect("inspection should return on process exit")
                .expect("inspection task");
            assert_eq!(result.metadata.as_ref().unwrap()["status"], "completed");
            assert_eq!(
                result.metadata.as_ref().unwrap()["waitOutcome"],
                "process_exited"
            );
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn inspection_cancellation_includes_drain_lock_wait() {
        let ctx = test_ctx("cancel-drain-lock-wait");
        let started = ShellTool
            .execute(
                serde_json::json!({"command": "sleep 30", "yield_time_ms": 250}),
                &ctx,
            )
            .await;
        let session_id = u32::try_from(
            started.metadata.as_ref().unwrap()["sessionId"]
                .as_u64()
                .expect("numeric session"),
        )
        .expect("value is within the supported range");
        let drain_lock = ctx
            .tool_runtime
            .retained_terminal(session_id)
            .expect("retained terminal")
            .drain_lock;
        let _held = drain_lock.lock().await;

        let inspect_ctx = ctx.clone();
        let cancel = inspect_ctx.cancel_token.clone();
        let inspection = tokio::spawn(async move {
            ShellTool
                .execute(
                    serde_json::json!({
                        "action": "inspect",
                        "session_id": session_id,
                        "yield_time_ms": 300_000
                    }),
                    &inspect_ctx,
                )
                .await
        });
        tokio::time::sleep(Duration::from_millis(50)).await;
        cancel.cancel();
        let result = tokio::time::timeout(Duration::from_secs(1), inspection)
            .await
            .expect("lock wait should cancel promptly")
            .expect("inspection task");
        assert_eq!(result.metadata.as_ref().unwrap()["status"], "running");
        assert_eq!(
            result.metadata.as_ref().unwrap()["waitOutcome"],
            "cancelled"
        );
        ctx.tool_runtime.terminate_shell_processes().await;
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn terminate_reports_authoritative_terminal_state() {
        let ctx = test_ctx("terminate-retained-shell");
        let started = ShellTool
            .execute(
                serde_json::json!({"command": "sleep 30", "yield_time_ms": 250}),
                &ctx,
            )
            .await;
        let session_id = u32::try_from(
            started.metadata.as_ref().unwrap()["sessionId"]
                .as_u64()
                .unwrap(),
        )
        .expect("value is within the supported range");
        let result = ShellTool
            .execute(
                serde_json::json!({"action": "terminate", "session_id": session_id}),
                &ctx,
            )
            .await;
        assert!(result.is_error);
        assert_eq!(result.metadata.as_ref().unwrap()["status"], "terminated");
    }
}
