//! Bash tool: execute shell commands with persistent shell state.
//!
//! Uses sentinel markers to capture pwd after each command execution,
//! persisting the working directory across calls.

use super::*;
use crate::tool_primitives::bash_safety::{BashAnalysis, BashCommandInvocation, analyze_command};
use crate::tool_primitives::process::{self as pproc, ExecOptions, ExecOutput, Shell};
use serde::Deserialize;
use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;
use std::fs::OpenOptions;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

const SENTINEL: &str = "__CERSEI_STATE_7f2a9b__";
const ENV_SENTINEL: &str = "__CERSEI_ENV_7f2a9b__";
const FILE_WRITE_DENIAL: &str =
    "bash is not for file writes. Use write_to_file, edit_file, or replace_symbol.";
const FILE_DELETE_DENIAL: &str = concat!(
    "bash only allows simple exact file deletes under the working directory or /tmp. ",
    "Use exact file paths with no globs, or leave optional cleanup in place and finish."
);
const FILE_MOVE_DENIAL: &str = concat!(
    "bash only allows simple exact file moves under the working directory or /tmp. ",
    "Use mv SOURCE DEST with no globs, or use dedicated file tools instead."
);
const FILE_READ_GUIDANCE: &str = concat!(
    "Prefer open or the dedicated file-read tools for source files and large file reads; ",
    "they provide bounded output and anchors. Use cat/head/tail/sed only for short ",
    "terminal-oriented checks."
);

/// Parse stdout to separate user output from sentinel-captured state.
/// Returns `user_visible_output`, optional `new_cwd`, and optional `env_after`.
fn parse_sentinel_output(
    stdout: &str,
    state_sentinel: &str,
    env_sentinel: &str,
) -> (String, Option<String>, Option<HashMap<String, String>>) {
    if let Some(pos) = stdout.rfind(state_sentinel) {
        let user_output = stdout[..pos].trim_end_matches('\n').to_string();
        let state_section = stdout[pos + state_sentinel.len()..].trim_start_matches('\n');
        let (cwd_section, env_section) =
            state_section
                .find(env_sentinel)
                .map_or((state_section, None), |env_pos| {
                    (
                        &state_section[..env_pos],
                        Some(&state_section[env_pos + env_sentinel.len()..]),
                    )
                });
        let new_cwd = cwd_section
            .trim()
            .lines()
            .next()
            .map(|s| s.trim().to_string());
        let env_after = env_section.map(parse_env_output);
        (user_output, new_cwd, env_after)
    } else {
        // Sentinel not found (command may have failed before reaching it)
        (stdout.to_string(), None, None)
    }
}

fn parse_env_output(output: &str) -> HashMap<String, String> {
    output
        .trim_start_matches('\n')
        .lines()
        .filter_map(|line| line.split_once('='))
        .map(|(key, value)| (key.to_string(), value.to_string()))
        .collect()
}

pub struct BashTool;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct BashInput {
    command: String,
    timeout_seconds: Option<u64>,
    #[serde(default)]
    background: bool,
}

#[async_trait]
impl Tool for BashTool {
    fn name(&self) -> &str {
        crate::tool_names::BASH
    }

    fn display_kind(&self) -> ToolDisplayKind {
        ToolDisplayKind::Shell
    }

    fn presentation(&self) -> ToolPresentation {
        ToolPresentation::new(self.display_kind()).with_labels(
            ToolDisplayLabels::new()
                .running("Running command")
                .success("Ran command")
                .error("Command failed"),
        )
    }

    #[expect(
        clippy::unnecessary_literal_bound,
        reason = "Tool trait requires borrowed string descriptions"
    )]
    fn description(&self) -> &str {
        "Execute standard non-interactive terminal commands. Use dedicated file and search tools instead of shell commands for file content operations and code discovery."
    }

    fn permission_level(&self) -> PermissionLevel {
        PermissionLevel::Execute
    }
    fn category(&self) -> ToolCategory {
        ToolCategory::Shell
    }

    fn permission_targets(
        &self,
        input: &Value,
        _ctx: &ToolContext,
    ) -> Vec<crate::permissions::PermissionTarget> {
        input.get("command").and_then(Value::as_str).map_or_else(
            || {
                vec![crate::permissions::PermissionTarget::category(
                    ToolCategory::Shell,
                )]
            },
            |command| vec![crate::permissions::PermissionTarget::command(command)],
        )
    }

    fn input_schema(&self) -> Value {
        serde_json::json!({
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "The bash command to execute"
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
        crate::explicit_contract(
            self,
            "Execute standard non-interactive terminal commands.",
            "Terminal state: every result includes Terminal status with cwd, exit/timing, added environment variables, and all active agent-started background processes. Rules: do not use terminal commands like cat or echo to create or open files; use designated file tools instead. Do not use grep, find, fd, or glob-style shell commands for searching; use designated search tools instead. Do not combine other tool work inside command. Do not run interactive commands. Choose timeouts greedily from realistic estimates instead of defaulting to the maximum. In Plan Mode, bash is read-only inspection only.",
            &[
                r#"{"command":"pwd"}"#,
                r#"{"command":"cargo test -p cersei-tools bash::tests","timeout_seconds":120}"#,
            ],
            "If denied for file viewing, writes, or discovery, use open, edit, or search tools. For long-running services, set background=true instead of shell background syntax; tracked processes are listed in Terminal status and cleaned up at session end.",
        )
    }

    async fn execute(&self, input: Value, ctx: &ToolContext) -> ToolResult {
        let input: BashInput = match serde_json::from_value(input) {
            Ok(i) => i,
            Err(e) => return ToolResult::error(format!("Invalid input: {e}")),
        };
        let shell_state = ctx.tool_runtime.session_shell_state(&ctx.session_id);
        let (cwd, env_vars) = shell_state_snapshot(&shell_state, ctx);
        if let Some(denial) = dedicated_tool_denial(&input.command, &cwd) {
            return ToolResult::error(denial);
        }
        let model_guidance = bash_model_guidance(&input.command);
        let timeout_seconds = input.timeout_seconds.unwrap_or(120).min(600);

        let result = if input.background {
            start_background_command(&input.command, &cwd, &env_vars, ctx)
        } else {
            execute_foreground_command(&input, timeout_seconds, cwd, env_vars, &shell_state, ctx)
                .await
        };

        if let Some(guidance) = model_guidance {
            result.with_model_guidance(guidance)
        } else {
            result
        }
    }
}

fn shell_state_snapshot(
    shell_state: &std::sync::Arc<parking_lot::Mutex<ShellState>>,
    ctx: &ToolContext,
) -> (PathBuf, HashMap<String, String>) {
    let state = shell_state.lock();
    (
        state.cwd.clone().unwrap_or_else(|| ctx.working_dir.clone()),
        state.env_vars.clone(),
    )
}

async fn execute_foreground_command(
    input: &BashInput,
    timeout_seconds: u64,
    cwd: PathBuf,
    env_vars: HashMap<String, String>,
    shell_state: &std::sync::Arc<parking_lot::Mutex<ShellState>>,
    ctx: &ToolContext,
) -> ToolResult {
    let wrapped_command = wrapped_state_command(&input.command);
    let opts = ExecOptions {
        cwd: Some(cwd.clone()),
        env: env_vars.clone(),
        timeout: Some(std::time::Duration::from_secs(timeout_seconds)),
        shell: Shell::Sh,
        cancel_token: ctx.cancel_token.clone(),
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
                shell_state,
                tool_ctx: ctx,
            };
            foreground_result(&context, &output, duration_ms)
        }
        Err(e) => {
            ToolResult::error(format!("Failed to execute: {e}")).with_metadata(serde_json::json!({
                "shell": "bash",
                "command": input.command.as_str(),
                "timeoutSeconds": timeout_seconds,
                "cwd": cwd.display().to_string(),
                "newCwd": null,
                "exitCode": null,
                "timedOut": false,
                "background": false,
                "duration_ms": null,
                "envDelta": {},
                "backgroundProcesses": ctx.tool_runtime.background_processes(&ctx.session_id),
            }))
        }
    }
}

fn wrapped_state_command(command: &str) -> String {
    format!(
        "{command}\n__cersei_exit=$?\nprintf '\\n{SENTINEL}\\n'\npwd\nprintf '{ENV_SENTINEL}\\n'\nenv\nexit $__cersei_exit"
    )
}

struct ForegroundContext<'a> {
    input: &'a BashInput,
    timeout_seconds: u64,
    cwd: &'a Path,
    env_vars: &'a HashMap<String, String>,
    shell_state: &'a std::sync::Arc<parking_lot::Mutex<ShellState>>,
    tool_ctx: &'a ToolContext,
}

fn foreground_result(
    context: &ForegroundContext<'_>,
    output: &ExecOutput,
    duration_ms: u64,
) -> ToolResult {
    let exit_code = output.exit_code;
    let (user_output, new_cwd, env_after) =
        parse_sentinel_output(&output.stdout, SENTINEL, ENV_SENTINEL);
    let env_delta = env_after
        .as_ref()
        .map(|env| env_delta(env, context.env_vars))
        .unwrap_or_default();
    persist_env_delta(context.shell_state, &env_delta);
    let tracked_processes = context
        .tool_ctx
        .tool_runtime
        .background_processes(&context.tool_ctx.session_id);

    if output.timed_out {
        let timeout_seconds = context.timeout_seconds;
        return ToolResult::error(format!("Command timed out after {timeout_seconds}s"))
            .with_metadata(serde_json::json!({
                "shell": "bash",
                "command": context.input.command.as_str(),
                "timeoutSeconds": timeout_seconds,
                "cwd": context.cwd.display().to_string(),
                "newCwd": null,
                "exitCode": exit_code,
                "timedOut": true,
                "background": false,
                "duration_ms": duration_ms,
                "envDelta": env_delta,
                "backgroundProcesses": tracked_processes,
            }));
    }

    let new_cwd_for_details = new_cwd.clone();
    if let Some(new_dir) = new_cwd {
        let path = PathBuf::from(&new_dir);
        if path.exists() {
            context.shell_state.lock().cwd = Some(path);
        }
    }

    let mut visible_output = user_output;
    if !output.stderr.is_empty() {
        if !visible_output.is_empty() {
            visible_output.push('\n');
        }
        visible_output.push_str(&output.stderr);
    }
    let display_new_cwd = new_cwd_for_details
        .as_deref()
        .unwrap_or_else(|| context.cwd.to_str().unwrap_or(""));
    let rendered_output = with_terminal_status(
        if visible_output.is_empty() {
            "(Bash completed with no output)".to_string()
        } else {
            visible_output
        },
        &TerminalStatus {
            cwd: display_new_cwd,
            exit_code: Some(exit_code),
            timed_out: false,
            duration_ms,
            env_delta: &env_delta,
            background_processes: &tracked_processes,
        },
    );

    let details = serde_json::json!({
        "shell": "bash",
        "command": context.input.command.as_str(),
        "timeoutSeconds": context.timeout_seconds,
        "cwd": context.cwd.display().to_string(),
        "newCwd": new_cwd_for_details,
        "exitCode": exit_code,
        "timedOut": false,
        "background": false,
        "duration_ms": duration_ms,
        "envDelta": env_delta,
        "backgroundProcesses": tracked_processes,
    });

    if exit_code == 0 {
        ToolResult::success(rendered_output).with_metadata(details)
    } else {
        ToolResult::error(format!("Exit code {exit_code}\n{rendered_output}"))
            .with_metadata(details)
    }
}

fn dedicated_tool_denial(command: &str, cwd: &Path) -> Option<String> {
    let trimmed = command.trim();
    if trimmed.is_empty() {
        return Some("bash requires a non-empty command".to_string());
    }
    let analysis = analyze_command(trimmed);
    if !analysis.write_paths.is_empty() && !write_paths_are_allowed_file_mutations(&analysis, cwd) {
        if analysis.invocations.iter().any(removes_file) {
            return Some(FILE_DELETE_DENIAL.to_string());
        } else if analysis.invocations.iter().any(moves_file) {
            return Some(FILE_MOVE_DENIAL.to_string());
        }
        return Some(FILE_WRITE_DENIAL.to_string());
    }

    for invocation in &analysis.invocations {
        if should_use_discovery_tool(invocation) {
            return Some(
                "bash is not for file or content discovery. Use the active code discovery tools instead."
                    .to_string(),
            );
        }
        if writes_file(invocation) {
            return Some(FILE_WRITE_DENIAL.to_string());
        }
    }

    None
}

fn bash_model_guidance(command: &str) -> Option<&'static str> {
    let analysis = analyze_command(command);
    analysis
        .invocations
        .iter()
        .any(reads_file)
        .then_some(FILE_READ_GUIDANCE)
}

fn start_background_command(
    command: &str,
    cwd: &std::path::Path,
    env_vars: &HashMap<String, String>,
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
    let mut child = tokio::process::Command::new("sh");
    child
        .arg("-c")
        .arg(command)
        .current_dir(cwd)
        .envs(env_vars)
        .stdin(Stdio::null())
        .stdout(Stdio::from(stdout))
        .stderr(Stdio::from(stderr));

    match child.spawn() {
        Ok(child) => {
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
            }
            let tracked_processes = ctx.tool_runtime.background_processes(&ctx.session_id);
            ToolResult::success(format!(
                "Started background command{}",
                pid.map_or_else(String::new, |pid| format!(" with pid {pid}"))
            ))
            .with_metadata(serde_json::json!({
                "shell": "bash",
                "command": command,
                "cwd": cwd.display().to_string(),
                "pid": pid,
                "logPath": log_path.display().to_string(),
                "background": true,
                "backgroundProcesses": tracked_processes,
            }))
        }
        Err(error) => ToolResult::error(format!("Failed to start background command: {error}"))
            .with_metadata(serde_json::json!({
                "shell": "bash",
                "command": command,
                "cwd": cwd.display().to_string(),
                "pid": null,
                "logPath": log_path.display().to_string(),
                "background": true,
            })),
    }
}

fn reads_file(invocation: &BashCommandInvocation) -> bool {
    matches!(
        invocation.name.as_str(),
        "cat" | "less" | "more" | "head" | "tail" | "sed"
    ) && invocation.has_specific_read_scope()
}

fn writes_file(invocation: &BashCommandInvocation) -> bool {
    matches!(invocation.name.as_str(), "touch" | "tee")
}

fn removes_file(invocation: &BashCommandInvocation) -> bool {
    matches!(invocation.name.as_str(), "rm" | "rmdir")
}

fn moves_file(invocation: &BashCommandInvocation) -> bool {
    invocation.name == "mv"
}

fn write_paths_are_allowed_file_mutations(analysis: &BashAnalysis, cwd: &Path) -> bool {
    if contains_cwd_change(analysis) {
        return false;
    }

    let mut allowed_paths = Vec::new();
    for invocation in &analysis.invocations {
        if removes_file(invocation) {
            if !delete_invocation_uses_simple_flags(invocation) {
                return false;
            }
            allowed_paths.extend(delete_target_args(invocation));
        } else if moves_file(invocation) {
            if !move_invocation_uses_simple_flags(invocation) {
                return false;
            }
            let targets = move_target_args(invocation).collect::<Vec<_>>();
            if targets.len() != 2 {
                return false;
            }
            allowed_paths.extend(targets);
        }
    }

    !allowed_paths.is_empty()
        && allowed_paths
            .iter()
            .all(|target| simple_mutation_target(target, cwd))
        && analysis
            .write_paths
            .iter()
            .all(|path| allowed_paths.iter().any(|target| target == path))
}

fn contains_cwd_change(analysis: &BashAnalysis) -> bool {
    analysis.invocations.iter().any(|invocation| {
        matches!(
            invocation.name.rsplit(['/', '\\']).next(),
            Some("cd" | "pushd" | "popd")
        )
    })
}

fn delete_target_args(invocation: &BashCommandInvocation) -> impl Iterator<Item = &str> {
    invocation
        .args
        .iter()
        .map(String::as_str)
        .filter(|arg| !arg.starts_with('-'))
}

fn delete_invocation_uses_simple_flags(invocation: &BashCommandInvocation) -> bool {
    invocation
        .args
        .iter()
        .all(|arg| !arg.starts_with('-') || delete_flag_is_allowed(invocation.name.as_str(), arg))
}

fn delete_flag_is_allowed(command: &str, arg: &str) -> bool {
    match command {
        "rm" => {
            matches!(arg, "--" | "-f" | "--force" | "-r" | "-R" | "--recursive")
                || arg.strip_prefix('-').is_some_and(|flags| {
                    !flags.is_empty() && flags.chars().all(|ch| matches!(ch, 'f' | 'r' | 'R'))
                })
        }
        "rmdir" => arg == "--",
        _ => false,
    }
}

fn move_target_args(invocation: &BashCommandInvocation) -> impl Iterator<Item = &str> {
    invocation
        .args
        .iter()
        .map(String::as_str)
        .filter(|arg| !arg.starts_with('-'))
}

fn move_invocation_uses_simple_flags(invocation: &BashCommandInvocation) -> bool {
    invocation.args.iter().all(|arg| {
        !arg.starts_with('-')
            || matches!(
                arg.as_str(),
                "--" | "-f" | "--force" | "-n" | "--no-clobber" | "-T" | "--no-target-directory"
            )
    })
}

fn simple_mutation_target(path: &str, cwd: &Path) -> bool {
    let path = path.trim();
    if path.is_empty()
        || matches!(path, "/" | "/*" | "." | "./")
        || path.starts_with('$')
        || path.contains(['*', '?', '[', ']', '{', '}'])
    {
        return false;
    }

    let target = Path::new(path);
    if target
        .components()
        .any(|component| matches!(component, std::path::Component::ParentDir))
    {
        return false;
    }

    !target.is_absolute() || absolute_mutation_target_is_allowed(target, cwd)
}

fn absolute_mutation_target_is_allowed(target: &Path, cwd: &Path) -> bool {
    let under_cwd = cwd != Path::new("/") && target.starts_with(cwd);
    target != Path::new("/tmp") && target != cwd && (under_cwd || target.starts_with("/tmp"))
}

fn should_use_discovery_tool(invocation: &BashCommandInvocation) -> bool {
    let name = invocation
        .name
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or(invocation.name.as_str());
    matches!(name, "rg" | "grep" | "ag" | "find" | "fd")
        || name == "git" && invocation.args.first().is_some_and(|arg| arg == "grep")
}

fn env_delta(
    env_after: &HashMap<String, String>,
    prior_overrides: &HashMap<String, String>,
) -> BTreeMap<String, String> {
    let mut baseline = std::env::vars().collect::<HashMap<_, _>>();
    baseline.extend(prior_overrides.clone());
    env_after
        .iter()
        .filter(|(key, value)| baseline.get(*key) != Some(*value))
        .map(|(key, value)| (key.clone(), value.clone()))
        .collect()
}

fn persist_env_delta(
    shell_state: &std::sync::Arc<parking_lot::Mutex<ShellState>>,
    env_delta: &BTreeMap<String, String>,
) {
    if env_delta.is_empty() {
        return;
    }
    let mut state = shell_state.lock();
    for (key, value) in env_delta {
        state.env_vars.insert(key.clone(), value.clone());
    }
}

struct TerminalStatus<'a> {
    cwd: &'a str,
    exit_code: Option<i32>,
    timed_out: bool,
    duration_ms: u64,
    env_delta: &'a BTreeMap<String, String>,
    background_processes: &'a [crate::BackgroundProcess],
}

fn with_terminal_status(mut content: String, status: &TerminalStatus<'_>) -> String {
    content.push_str("\n\nTerminal status:");
    let _ = write!(content, "\n- cwd: {}", status.cwd);
    if let Some(exit_code) = status.exit_code {
        let _ = write!(content, "\n- exit: {exit_code}");
    }
    let _ = write!(content, "\n- timed_out: {}", status.timed_out);
    let _ = write!(content, "\n- duration_ms: {}", status.duration_ms);
    if status.env_delta.is_empty() {
        content.push_str("\n- env_delta: none");
    } else {
        let keys = status
            .env_delta
            .keys()
            .cloned()
            .collect::<Vec<_>>()
            .join(", ");
        let _ = write!(content, "\n- env_delta: {keys}");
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

fn background_log_path(session_id: &str) -> std::path::PathBuf {
    let safe_session = session_id
        .chars()
        .map(|ch| if ch.is_ascii_alphanumeric() { ch } else { '-' })
        .collect::<String>();
    let millis = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_millis())
        .unwrap_or_default();
    std::env::temp_dir().join(format!("mimir-bash-{safe_session}-{millis}.log"))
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

    #[tokio::test]
    async fn bash_returns_terminal_status_and_persists_env_delta() {
        let ctx = test_ctx("bash-env-test");
        let tool = BashTool;

        let result = tool
            .execute(
                serde_json::json!({
                    "command": "export CERSEI_BASH_TEST_FLAG=ok; printf hi"
                }),
                &ctx,
            )
            .await;

        assert!(!result.is_error);
        assert!(result.content.contains("hi"));
        assert!(result.content.contains("Terminal status:"));
        assert!(result.content.contains("env_delta: CERSEI_BASH_TEST_FLAG"));
        assert_eq!(
            result
                .metadata
                .as_ref()
                .and_then(|metadata| metadata.get("envDelta"))
                .and_then(|delta| delta.get("CERSEI_BASH_TEST_FLAG"))
                .and_then(Value::as_str),
            Some("ok")
        );

        let follow_up = tool
            .execute(
                serde_json::json!({
                    "command": "printf \"$CERSEI_BASH_TEST_FLAG\""
                }),
                &ctx,
            )
            .await;

        assert!(!follow_up.is_error);
        assert!(follow_up.content.contains("ok"));
    }

    #[tokio::test]
    async fn bash_uses_current_dir_without_shell_quoting_cd() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let quoted = temp.path().join("quote'dir");
        std::fs::create_dir(&quoted).expect("quoted directory should be created");
        let ctx = test_ctx("bash-quote-test");
        ctx.tool_runtime
            .session_shell_state(&ctx.session_id)
            .lock()
            .cwd = Some(quoted.clone());

        let result = BashTool
            .execute(serde_json::json!({ "command": "pwd" }), &ctx)
            .await;

        assert!(!result.is_error);
        assert!(result.content.contains(&quoted.display().to_string()));
    }

    #[tokio::test]
    async fn bash_denial_uses_parsed_command_analysis() {
        let ctx = test_ctx("bash-denial-test");
        let tool = BashTool;
        let cwd = Path::new("/workspace");

        let write = tool
            .execute(
                serde_json::json!({ "command": "printf hi > out.txt" }),
                &ctx,
            )
            .await;
        assert!(write.is_error);
        assert!(write.content.contains("file writes"));

        assert!(dedicated_tool_denial("rm debug.log", cwd).is_none());
        assert!(dedicated_tool_denial("rm -f debug.log", cwd).is_none());
        assert!(dedicated_tool_denial("rm -rf debug", cwd).is_none());
        assert!(dedicated_tool_denial("rm -rf /tmp/cersei-debug", cwd).is_none());
        assert!(dedicated_tool_denial("mv debug.log /tmp/debug.log", cwd).is_none());
        assert!(dedicated_tool_denial("mv -f debug.log renamed.log", cwd).is_none());
        assert!(
            dedicated_tool_denial("cd .. && rm -rf debug", cwd)
                .is_some_and(|denial| denial.contains("exact file deletes"))
        );
        assert!(
            dedicated_tool_denial("pushd .. && mv debug.log renamed.log", cwd)
                .is_some_and(|denial| denial.contains("exact file moves"))
        );
        assert!(dedicated_tool_denial("cat README.md", cwd).is_none());
        assert!(
            dedicated_tool_denial("rm -rf /", cwd)
                .is_some_and(|denial| denial.contains("exact file deletes"))
        );
        assert!(
            dedicated_tool_denial("rm debug.log > out.txt", cwd)
                .is_some_and(|denial| denial.contains("exact file paths"))
        );
        assert!(
            dedicated_tool_denial("mv a b c", cwd)
                .is_some_and(|denial| denial.contains("exact file moves"))
        );
        assert!(
            dedicated_tool_denial("mv a ../b", cwd)
                .is_some_and(|denial| denial.contains("exact file moves"))
        );

        let discovery = tool
            .execute(serde_json::json!({ "command": "rg needle" }), &ctx)
            .await;
        assert!(discovery.is_error);
        assert!(discovery.content.contains("active code discovery tools"));
        assert!(!discovery.content.contains("search_paths_by_glob"));

        assert!(
            dedicated_tool_denial(
                r#"ls -la /tmp/missing-file 2>&1 || echo "File not found""#,
                cwd
            )
            .is_none()
        );
    }

    #[test]
    fn bash_cat_uses_guidance_instead_of_denial() {
        let guidance =
            bash_model_guidance("cat README.md").expect("cat should trigger read guidance");

        assert!(guidance.contains("dedicated file-read tools"));
        assert!(dedicated_tool_denial("cat README.md", Path::new("/workspace")).is_none());
    }

    #[tokio::test]
    async fn bash_tracks_background_processes_and_cleans_session() {
        let ctx = test_ctx("bash-background-test");
        let result = BashTool
            .execute(
                serde_json::json!({
                    "command": "sleep 5",
                    "background": true
                }),
                &ctx,
            )
            .await;

        assert!(!result.is_error);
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
}
