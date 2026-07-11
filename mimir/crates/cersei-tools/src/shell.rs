//! Unified shell tool adapter.
//!
//! Shell detection, state wrapping, process control, and lifecycle cleanup live in focused
//! runtime primitives under `tool_primitives` and `runtime_state`.

use crate::tool_primitives::process::{
    self as pproc, ActiveProcessRegistration, ExecOptions, ExecOutput,
};
use crate::tool_primitives::process_control;
use crate::tool_primitives::shell::{
    DetectedShell, ShellKind, ShellStatePayload, default_shell, strip_state_block,
    wrap_state_command,
};
use async_trait::async_trait;
use serde::Deserialize;
use serde_json::Value;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt::Write as _;
use std::fs::OpenOptions;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use crate::{
    PermissionLevel, ShellState, Tool, ToolContext, ToolContract, ToolDisplayKind,
    ToolDisplayLabels, ToolPresentation, ToolResult,
};

/// Model-facing shell tool.
pub struct ShellTool;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ShellInput {
    command: String,
    timeout_seconds: Option<u64>,
    #[serde(default)]
    background: bool,
}

#[async_trait]
impl Tool for ShellTool {
    fn name(&self) -> &str {
        crate::tool_names::SHELL
    }

    fn display_kind(&self) -> ToolDisplayKind {
        ToolDisplayKind::Shell
    }

    fn presentation(&self, _input: &Value) -> ToolPresentation {
        ToolPresentation::new(self.display_kind()).with_labels(
            ToolDisplayLabels::new()
                .success("Ran command")
                .error("Command failed"),
        )
    }

    fn description(&self) -> &str {
        "Execute standard non-interactive terminal commands."
    }

    fn permission_level(&self) -> PermissionLevel {
        PermissionLevel::Execute
    }

    fn input_schema(&self) -> Value {
        serde_json::json!({
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "The shell command to execute"
                },
                "timeout_seconds": {
                    "type": "integer",
                    "description": "Optional timeout in seconds (default 120, max 600)"
                },
                "background": {
                    "type": "boolean",
                    "description": "Start the command and return immediately without collecting output."
                }
            },
            "required": ["command"]
        })
    }

    fn contract(&self) -> ToolContract {
        let mut usage = "Capability: executes standard non-interactive terminal commands in the session shell. The shell is brave-by-default: it has no built-in command allowlist or mandatory confirmation round, while the active mode's behavioral scope still applies. Shell cwd and exported environment changes persist across calls. Output includes stdout/stderr, exit status, duration, environment/cwd deltas, and model-only terminal status; treat terminal status as authoritative before deciding the command or a background process completed. Choose timeouts from realistic estimates instead of defaulting to the maximum.".to_string();
        if cfg!(windows) {
            usage.push_str(" On Windows, prefer PowerShell cmdlets with -LiteralPath for paths supplied by the user. Do not compose destructive filesystem commands across shells; use one shell end-to-end and verify absolute targets before recursive delete or move operations.");
        }
        crate::explicit_contract(
            self,
            "Execute standard non-interactive terminal commands.",
            usage,
            &[
                r#"{"command":"pwd"}"#,
                r#"{"command":"cargo test -p cersei-tools shell::tests","timeout_seconds":120}"#,
            ],
            "For long-running services, set background=true instead of shell background syntax. Tracked processes are listed in terminal status and cleaned up at session end; inspect that state rather than assuming a process exited.",
        )
    }

    async fn execute(&self, input: Value, ctx: &ToolContext) -> ToolResult {
        let input: ShellInput = match serde_json::from_value(input) {
            Ok(input) => input,
            Err(error) => return ToolResult::error(format!("Invalid input: {error}")),
        };
        let shell = default_shell();
        let shell_state = ctx.tool_runtime.session_shell_state(&ctx.session_id);
        let (cwd, env_vars, env_remove) = shell_state_snapshot(&shell_state, ctx);
        let timeout_seconds = input.timeout_seconds.unwrap_or(120).min(600);

        if input.background {
            start_background_command(&input.command, &cwd, &env_vars, &env_remove, &shell, ctx)
        } else {
            execute_foreground_command(
                &input,
                timeout_seconds,
                cwd,
                env_vars,
                env_remove,
                &shell_state,
                &shell,
                ctx,
            )
            .await
        }
    }
}

fn shell_state_snapshot(
    shell_state: &std::sync::Arc<parking_lot::Mutex<ShellState>>,
    ctx: &ToolContext,
) -> (PathBuf, HashMap<String, String>, Vec<String>) {
    let state = shell_state.lock();
    (
        state.cwd.clone().unwrap_or_else(|| ctx.working_dir.clone()),
        state.env_vars.clone(),
        state.removed_env_vars.iter().cloned().collect(),
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "foreground shell execution threads runtime state explicitly across async boundaries"
)]
async fn execute_foreground_command(
    input: &ShellInput,
    timeout_seconds: u64,
    cwd: PathBuf,
    env_vars: HashMap<String, String>,
    env_remove: Vec<String>,
    shell_state: &std::sync::Arc<parking_lot::Mutex<ShellState>>,
    shell: &DetectedShell,
    ctx: &ToolContext,
) -> ToolResult {
    let (wrapped_command, marker) = wrap_state_command(shell.kind, &input.command);
    let opts = ExecOptions {
        cwd: Some(cwd.clone()),
        env: env_vars.clone(),
        env_remove: env_remove.clone(),
        timeout: Some(std::time::Duration::from_secs(timeout_seconds)),
        shell: shell.clone(),
        cancel_token: ctx.cancel_token.clone(),
        active_process: Some(ActiveProcessRegistration {
            runtime: ctx.tool_runtime.clone(),
            session_id: ctx.session_id.clone(),
            command: input.command.clone(),
            cwd: cwd.clone(),
        }),
    };

    let started_at = Instant::now();
    match pproc::exec(&wrapped_command, opts).await {
        Ok(output) => {
            let duration_ms = u64::try_from(started_at.elapsed().as_millis()).unwrap_or(u64::MAX);
            let context = ForegroundContext {
                input,
                timeout_seconds,
                cwd: &cwd,
                env_vars: &env_vars,
                env_remove: &env_remove,
                shell_state,
                shell,
                tool_ctx: ctx,
                state_marker: &marker,
            };
            foreground_result(&context, &output, duration_ms)
        }
        Err(error) => ToolResult::error(format!("Failed to execute: {error}")).with_shell_metadata(
            shell_metadata(
                shell,
                input.command.as_str(),
                timeout_seconds,
                &cwd,
                None,
                None,
                false,
                false,
                None,
                BTreeMap::new(),
                Vec::new(),
                ctx,
            ),
        ),
    }
}

struct ForegroundContext<'a> {
    input: &'a ShellInput,
    timeout_seconds: u64,
    cwd: &'a Path,
    env_vars: &'a HashMap<String, String>,
    env_remove: &'a [String],
    shell_state: &'a std::sync::Arc<parking_lot::Mutex<ShellState>>,
    shell: &'a DetectedShell,
    tool_ctx: &'a ToolContext,
    state_marker: &'a str,
}

#[expect(
    clippy::too_many_lines,
    reason = "foreground result rendering coordinates output, state deltas, artifacts, and process bookkeeping"
)]
fn foreground_result(
    context: &ForegroundContext<'_>,
    output: &ExecOutput,
    duration_ms: u64,
) -> ToolResult {
    let (user_output, state_payload) = strip_state_block(&output.stdout, context.state_marker);
    let exit_code = state_payload
        .as_ref()
        .map_or(output.exit_code, |payload| payload.exit_code);
    let case_insensitive_env = matches!(context.shell.kind, ShellKind::PowerShell | ShellKind::Cmd);
    let env_delta = state_payload
        .as_ref()
        .map(|payload| {
            env_delta(
                payload,
                context.env_vars,
                context.env_remove,
                case_insensitive_env,
            )
        })
        .unwrap_or_default();
    let env_removed = state_payload
        .as_ref()
        .map(|payload| {
            env_removals(
                payload,
                context.env_vars,
                context.env_remove,
                case_insensitive_env,
            )
        })
        .unwrap_or_default();
    if let Some(payload) = state_payload.as_ref() {
        persist_state_payload(context.shell_state, payload, case_insensitive_env);
    }
    let tracked_processes = context
        .tool_ctx
        .tool_runtime
        .background_processes(&context.tool_ctx.session_id);

    if output.timed_out {
        let timeout_seconds = context.timeout_seconds;

        let display_cwd = state_payload
            .as_ref()
            .map(|payload| payload.cwd.clone())
            .unwrap_or_else(|| context.cwd.display().to_string());
        let terminal_status = terminal_status_text(&TerminalStatus {
            cwd: &display_cwd,
            exit_code: Some(exit_code),
            timed_out: true,
            duration_ms,
            env_delta: &env_delta,
            env_removed: &env_removed,
            background_processes: &tracked_processes,
        });
        return ToolResult::error(format!("Command timed out after {timeout_seconds}s"))
            .with_shell_metadata(shell_metadata(
                context.shell,
                context.input.command.as_str(),
                timeout_seconds,
                context.cwd,
                None,
                Some(exit_code),
                true,
                false,
                Some(duration_ms),
                env_delta,
                env_removed,
                context.tool_ctx,
            ))
            .with_model_guidance(terminal_status);
    }

    let mut visible_output = user_output;
    if !output.stderr.is_empty() {
        if !visible_output.is_empty() {
            visible_output.push('\n');
        }
        visible_output.push_str(&output.stderr);
    }
    let display_cwd = state_payload
        .as_ref()
        .map(|payload| payload.cwd.clone())
        .unwrap_or_else(|| context.cwd.display().to_string());
    let rendered_output = if visible_output.is_empty() {
        "(Shell completed with no output)".to_string()
    } else {
        visible_output
    };
    let terminal_status = terminal_status_text(&TerminalStatus {
        cwd: &display_cwd,
        exit_code: Some(exit_code),
        timed_out: false,
        duration_ms,
        env_delta: &env_delta,
        env_removed: &env_removed,
        background_processes: &tracked_processes,
    });

    let details = shell_metadata(
        context.shell,
        context.input.command.as_str(),
        context.timeout_seconds,
        context.cwd,
        state_payload.as_ref().map(|payload| payload.cwd.as_str()),
        Some(exit_code),
        false,
        false,
        Some(duration_ms),
        env_delta,
        env_removed,
        context.tool_ctx,
    );

    let result = if exit_code == 0 {
        ToolResult::success(rendered_output)
    } else {
        ToolResult::error(format!("Exit code {exit_code}\n{rendered_output}"))
    };
    result
        .with_shell_metadata(details)
        .with_model_guidance(terminal_status)
}

fn start_background_command(
    command: &str,
    cwd: &Path,
    env_vars: &HashMap<String, String>,
    env_remove: &[String],
    shell: &DetectedShell,
    ctx: &ToolContext,
) -> ToolResult {
    let log_path = background_log_path(&ctx.session_id);
    let stdout = match OpenOptions::new().create(true).append(true).open(&log_path) {
        Ok(file) => file,
        Err(error) => {
            return ToolResult::error(format!("Failed to open background log: {error}"));
        }
    };
    let stderr = match stdout.try_clone() {
        Ok(file) => file,
        Err(error) => {
            return ToolResult::error(format!("Failed to open background log: {error}"));
        }
    };
    let mut child = tokio::process::Command::new(&shell.path);
    for key in env_remove {
        child.env_remove(key);
    }
    child
        .args(shell.command_args(command))
        .current_dir(cwd)
        .envs(env_vars)
        .stdin(Stdio::null())
        .stdout(Stdio::from(stdout))
        .stderr(Stdio::from(stderr));

    process_control::configure_shell_command(&mut child);

    match child.spawn() {
        Ok(mut child) => {
            let pid = child.id();
            if let Some(pid) = pid {
                ctx.tool_runtime.track_background_process(
                    &ctx.session_id,
                    crate::BackgroundProcess {
                        pid,
                        cwd: cwd.display().to_string(),
                        command: command.to_string(),
                        log_path: log_path.clone(),
                    },
                );
                let runtime = ctx.tool_runtime.clone();
                let session_id = ctx.session_id.clone();
                tokio::spawn(async move {
                    let _ = child.wait().await;
                    runtime.untrack_background_process(&session_id, pid);
                });
            }
            let tracked_processes = ctx.tool_runtime.background_processes(&ctx.session_id);
            ToolResult::success(format!(
                "Started background command{}",
                pid.map_or_else(String::new, |pid| format!(" with pid {pid}"))
            ))
            .with_shell_metadata(serde_json::json!({
                "shell": shell.kind.as_str(),
                "shellPath": shell.path_display(),
                "command": command,
                "cwd": cwd.display().to_string(),
                "pid": pid,
                "logPath": log_path.display().to_string(),
                "background": true,
                "backgroundProcesses": tracked_processes,
            }))
        }
        Err(error) => ToolResult::error(format!("Failed to start background command: {error}"))
            .with_shell_metadata(serde_json::json!({
                "shell": shell.kind.as_str(),
                "shellPath": shell.path_display(),
                "command": command,
                "cwd": cwd.display().to_string(),
                "pid": null,
                "logPath": log_path.display().to_string(),
                "background": true,
            })),
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "shell metadata is a flat model-facing runtime contract"
)]
fn shell_metadata(
    shell: &DetectedShell,
    command: &str,
    timeout_seconds: u64,
    cwd: &Path,
    new_cwd: Option<&str>,
    exit_code: Option<i32>,
    timed_out: bool,
    background: bool,
    duration_ms: Option<u64>,
    env_delta: BTreeMap<String, String>,
    env_removed: Vec<String>,
    ctx: &ToolContext,
) -> Value {
    serde_json::json!({
        "shell": shell.kind.as_str(),
        "shellPath": shell.path_display(),
        "command": command,
        "timeoutSeconds": timeout_seconds,
        "cwd": cwd.display().to_string(),
        "newCwd": new_cwd,
        "exitCode": exit_code,
        "timedOut": timed_out,
        "background": background,
        "duration_ms": duration_ms,
        "envDelta": env_delta,
        "envRemoved": env_removed,
        "backgroundProcesses": ctx.tool_runtime.background_processes(&ctx.session_id),
    })
}

fn env_delta(
    payload: &ShellStatePayload,
    prior_overrides: &HashMap<String, String>,
    prior_removals: &[String],
    case_insensitive: bool,
) -> BTreeMap<String, String> {
    let baseline = effective_env_baseline(prior_overrides, prior_removals, case_insensitive);
    payload
        .env
        .iter()
        .filter(|(key, value)| lookup_env_value(&baseline, key, case_insensitive) != Some(value))
        .map(|(key, value)| (key.clone(), value.clone()))
        .collect()
}

fn env_removals(
    payload: &ShellStatePayload,
    prior_overrides: &HashMap<String, String>,
    prior_removals: &[String],
    case_insensitive: bool,
) -> Vec<String> {
    let baseline = inherited_env_baseline(prior_overrides);
    let mut removals = baseline
        .keys()
        .filter(|key| !payload_has_env(payload, key, case_insensitive))
        .cloned()
        .collect::<Vec<_>>();
    removals.extend(
        prior_removals
            .iter()
            .filter(|key| !payload_has_env(payload, key, case_insensitive))
            .cloned(),
    );
    removals.sort();
    removals.dedup_by(|left, right| env_key_eq(left, right, case_insensitive));
    removals
}

fn persist_state_payload(
    shell_state: &std::sync::Arc<parking_lot::Mutex<ShellState>>,
    payload: &ShellStatePayload,
    case_insensitive: bool,
) {
    let path = PathBuf::from(&payload.cwd);
    let mut state = shell_state.lock();
    if path.exists() {
        state.cwd = Some(path);
    }
    state.env_vars = persistent_env_overrides(payload, case_insensitive);
    state.removed_env_vars = persistent_env_removals(payload, case_insensitive);
}

fn persistent_env_overrides(
    payload: &ShellStatePayload,
    case_insensitive: bool,
) -> HashMap<String, String> {
    let baseline = std::env::vars().collect::<HashMap<_, _>>();
    payload
        .env
        .iter()
        .filter(|(key, value)| lookup_env_value(&baseline, key, case_insensitive) != Some(value))
        .map(|(key, value)| (key.clone(), value.clone()))
        .collect()
}

fn persistent_env_removals(payload: &ShellStatePayload, case_insensitive: bool) -> HashSet<String> {
    std::env::vars()
        .map(|(key, _)| key)
        .filter(|key| !payload_has_env(payload, key, case_insensitive))
        .collect()
}

fn inherited_env_baseline(prior_overrides: &HashMap<String, String>) -> HashMap<String, String> {
    let mut baseline = std::env::vars().collect::<HashMap<_, _>>();
    baseline.extend(prior_overrides.clone());
    baseline
}

fn effective_env_baseline(
    prior_overrides: &HashMap<String, String>,
    prior_removals: &[String],
    case_insensitive: bool,
) -> HashMap<String, String> {
    let mut baseline = inherited_env_baseline(prior_overrides);
    for key in prior_removals {
        remove_env_key(&mut baseline, key, case_insensitive);
    }
    baseline
}

fn remove_env_key(env: &mut HashMap<String, String>, key: &str, case_insensitive: bool) {
    if !case_insensitive {
        env.remove(key);
        return;
    }
    if let Some(existing) = env
        .keys()
        .find(|candidate| candidate.eq_ignore_ascii_case(key))
        .cloned()
    {
        env.remove(&existing);
    }
}

fn payload_has_env(payload: &ShellStatePayload, key: &str, case_insensitive: bool) -> bool {
    payload
        .env
        .iter()
        .any(|(candidate, _)| env_key_eq(candidate, key, case_insensitive))
}

fn env_key_eq(left: &str, right: &str, case_insensitive: bool) -> bool {
    if case_insensitive {
        left.eq_ignore_ascii_case(right)
    } else {
        left == right
    }
}

fn lookup_env_value<'a>(
    env: &'a HashMap<String, String>,
    key: &str,
    case_insensitive: bool,
) -> Option<&'a String> {
    if !case_insensitive {
        return env.get(key);
    }
    env.iter()
        .find(|(candidate, _)| candidate.eq_ignore_ascii_case(key))
        .map(|(_, value)| value)
}

struct TerminalStatus<'a> {
    cwd: &'a str,
    exit_code: Option<i32>,
    timed_out: bool,
    duration_ms: u64,
    env_delta: &'a BTreeMap<String, String>,
    env_removed: &'a [String],
    background_processes: &'a [crate::BackgroundProcess],
}

fn terminal_status_text(status: &TerminalStatus<'_>) -> String {
    let mut content = "Terminal status:".to_string();
    let _ = write!(content, "\n- cwd: {}", status.cwd);
    if let Some(exit_code) = status.exit_code {
        let _ = write!(content, "\n- exit: {exit_code}");
    }
    let _ = write!(content, "\n- timed_out: {}", status.timed_out);
    let _ = write!(content, "\n- duration_ms: {}", status.duration_ms);
    if status.env_delta.is_empty() && status.env_removed.is_empty() {
        content.push_str("\n- env_delta: none");
    } else {
        let mut changes = status.env_delta.keys().cloned().collect::<Vec<_>>();
        changes.extend(
            status
                .env_removed
                .iter()
                .map(|key| format!("{key} (unset)")),
        );
        let _ = write!(content, "\n- env_delta: {}", changes.join(", "));
    }
    if status.background_processes.is_empty() {
        content.push_str("\n- background_processes: none");
    } else {
        content.push_str("\n- background_processes:");
        for process in status.background_processes {
            let _ = write!(
                content,
                "\n  - pid={} cwd={} log={} command={}",
                process.pid,
                process.cwd,
                process.log_path.display(),
                process.command
            );
        }
    }
    content
}

fn background_log_path(session_id: &str) -> PathBuf {
    let safe_session = session_id
        .chars()
        .map(|ch| if ch.is_ascii_alphanumeric() { ch } else { '-' })
        .collect::<String>();
    let millis = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_millis())
        .unwrap_or_default();
    std::env::temp_dir().join(format!("mimir-shell-{safe_session}-{millis}.log"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_ctx(session_id: &str) -> ToolContext {
        ToolContext {
            session_id: session_id.to_string(),
            ..crate::test_support::tool_context(std::env::temp_dir())
        }
    }

    #[test]
    fn shell_contract_states_brave_default_and_terminal_state_invariants() {
        let contract = ShellTool.contract();

        assert!(contract.usage.contains("brave-by-default"));
        assert!(contract.usage.contains("no built-in command allowlist"));
        assert!(contract.usage.contains("active mode's behavioral scope"));
        assert!(contract.usage.contains("terminal status as authoritative"));
        assert!(contract.recovery.contains("background=true"));
        assert!(
            contract
                .recovery
                .contains("rather than assuming a process exited")
        );
    }

    #[tokio::test]
    async fn shell_returns_model_terminal_status_and_persists_env_delta() {
        let ctx = test_ctx("shell-env-test");
        let tool = ShellTool;

        let result = tool
            .execute(
                serde_json::json!({
                    "command": "export CERSEI_SHELL_TEST_FLAG=ok; printf hi"
                }),
                &ctx,
            )
            .await;

        assert!(!result.is_error, "{}", result.content);
        assert!(result.content.contains("hi"));
        assert!(!result.content.contains("Terminal status:"));
        let model_guidance = result
            .model_guidance
            .as_deref()
            .expect("terminal status should be model guidance");
        assert!(model_guidance.contains("Terminal status:"));
        assert!(model_guidance.contains("env_delta: CERSEI_SHELL_TEST_FLAG"));
        assert_eq!(result.details()["model_guidance"], model_guidance);
        assert_eq!(
            result
                .metadata
                .as_ref()
                .and_then(|metadata| metadata.get("exitCode"))
                .and_then(Value::as_i64),
            Some(0)
        );
        assert_eq!(
            result
                .metadata
                .as_ref()
                .and_then(|metadata| metadata.get("envDelta"))
                .and_then(|delta| delta.get("CERSEI_SHELL_TEST_FLAG"))
                .and_then(Value::as_str),
            Some("ok")
        );

        let follow_up = tool
            .execute(
                serde_json::json!({
                    "command": "printf \"$CERSEI_SHELL_TEST_FLAG\""
                }),
                &ctx,
            )
            .await;

        assert!(!follow_up.is_error, "{}", follow_up.content);
        assert!(follow_up.content.contains("ok"));
    }

    #[tokio::test]
    async fn shell_uses_current_dir_without_shell_quoting_cd() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let quoted = temp.path().join("quote'dir");
        std::fs::create_dir(&quoted).expect("quoted directory should be created");
        let ctx = test_ctx("shell-quote-test");
        ctx.tool_runtime
            .session_shell_state(&ctx.session_id)
            .lock()
            .cwd = Some(quoted.clone());

        let result = ShellTool
            .execute(serde_json::json!({ "command": "pwd" }), &ctx)
            .await;

        assert!(!result.is_error, "{}", result.content);
        assert!(result.content.contains(&quoted.display().to_string()));
    }

    #[tokio::test]
    async fn shell_allows_redirection_and_discovery_commands() {
        let ctx = test_ctx("shell-policy-test");
        let tool = ShellTool;

        let write = tool
            .execute(
                serde_json::json!({
                    "command": "tmp=$(mktemp); printf hi > \"$tmp\"; cat \"$tmp\"; rm -f \"$tmp\""
                }),
                &ctx,
            )
            .await;
        assert!(!write.is_error, "{}", write.content);
        assert!(write.content.contains("hi"));
        assert!(!write.content.contains("file writes"));

        let discovery = tool
            .execute(
                serde_json::json!({ "command": "printf 'needle\\n' | grep needle" }),
                &ctx,
            )
            .await;
        assert!(!discovery.is_error, "{}", discovery.content);
        assert!(discovery.content.contains("needle"));
    }

    #[tokio::test]
    async fn shell_tracks_background_processes_and_cleans_session() {
        let ctx = test_ctx("shell-background-test");
        let result = ShellTool
            .execute(
                serde_json::json!({
                    "command": "sleep 5",
                    "background": true
                }),
                &ctx,
            )
            .await;

        assert!(!result.is_error, "{}", result.content);
        assert!(result.content.contains("Started background command"));
        assert_eq!(
            ctx.tool_runtime.background_processes(&ctx.session_id).len(),
            1
        );
        assert!(
            result
                .metadata
                .as_ref()
                .and_then(|metadata| metadata.get("logPath"))
                .and_then(Value::as_str)
                .is_some()
        );

        ctx.tool_runtime.clear_session_shell_state(&ctx.session_id);
        assert!(
            ctx.tool_runtime
                .background_processes(&ctx.session_id)
                .is_empty()
        );
    }

    #[tokio::test]
    async fn shell_untracks_background_process_after_exit() {
        let ctx = test_ctx("shell-background-exit-test");
        let result = ShellTool
            .execute(
                serde_json::json!({
                    "command": "echo done",
                    "background": true
                }),
                &ctx,
            )
            .await;

        assert!(!result.is_error, "{}", result.content);
        for _ in 0..20 {
            if ctx
                .tool_runtime
                .background_processes(&ctx.session_id)
                .is_empty()
            {
                return;
            }
            tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        }
        assert!(
            ctx.tool_runtime
                .background_processes(&ctx.session_id)
                .is_empty(),
            "background process should be removed after natural exit"
        );
    }

    #[test]
    fn persistent_env_overrides_are_case_insensitive_for_windows_shells() {
        let payload = ShellStatePayload::new(
            std::env::temp_dir().display().to_string(),
            vec![("Path".to_string(), "custom".to_string())],
            0,
        );
        let overrides = persistent_env_overrides(&payload, true);
        assert_eq!(overrides.get("Path"), Some(&"custom".to_string()));
    }

    #[test]
    fn env_removals_are_persisted_as_tombstones() {
        let payload =
            ShellStatePayload::new(std::env::temp_dir().display().to_string(), Vec::new(), 0);
        let prior_overrides = HashMap::from([("MIMIR_REMOVED_ENV".to_string(), "set".to_string())]);

        let removals = env_removals(&payload, &prior_overrides, &[], false);

        assert!(removals.contains(&"MIMIR_REMOVED_ENV".to_string()));
    }
}
