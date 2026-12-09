//! Execution facts carried in the retained runtime context.

use std::fmt::Write as _;
use std::path::Path;

use mimir_tools::status_update::{StatusItemStatus, StatusSnapshot};
use mimir_tools::{RuntimeObservation, RuntimeObservationKind, ToolOutputProfile};
use mimir_types::{Message, text::truncate_middle_with_marker};

use crate::{Agent, ExecutionController, contract::ContractBlock, execution::ExecutionSnapshot};

const RETAINED_TERMINAL_LIMIT: usize = 4;
const WORKSPACE_FACT_LIMIT: usize = 6;
const RUNTIME_TEXT_CHAR_LIMIT: usize = 320;
const TERMINAL_COMMAND_CHAR_LIMIT: usize = 120;
const RUNTIME_TRUNCATION_MARKER: &str = " ... [truncated] ... ";

/// Assembles current execution facts for one provider request, one retained
/// section (`execution_state/<fact>`) per fact. Only facts the model cannot
/// read from its own tool results belong here, each coarse enough to change
/// rarely: an unchanged section is not resent, and a changed fact resends
/// only its own section.
pub(super) fn assemble(
    agent: &Agent,
    execution: &ExecutionController,
    request_messages: &[Message],
) -> Vec<ContractBlock> {
    let goal = agent
        .runtime
        .tool_extensions
        .get::<mimir_types::GoalContext>()
        .is_some();
    [
        ("time", time_fact(&execution.snapshot(), goal)),
        (
            "git",
            (!agent.runtime.tools.is_git_worktree)
                .then(|| "Git: working directory is not in a Git worktree".to_string()),
        ),
        ("status", status_fact(agent, request_messages)),
        ("context", context_fact(agent, request_messages)),
        ("shell", shell_fact(agent)),
        ("terminals", terminals_fact(agent)),
        ("validation", validation_fact(agent)),
    ]
    .into_iter()
    .filter_map(|(name, fact)| {
        fact.map(|text| ContractBlock::new(format!("execution_state/{name}"), text))
    })
    .collect()
}

fn time_fact(snapshot: &ExecutionSnapshot, goal: bool) -> Option<String> {
    let mut lines = Vec::new();
    if let Some(remaining_ms) = snapshot.remaining_ms {
        lines.push(format!("Time: {}", remaining_band(remaining_ms)));
    }
    if goal {
        lines.push(format!(
            "Goal budget: {:?}; finalization reserve {}",
            snapshot.budget_source,
            if snapshot.finalization_reserve_active {
                "active"
            } else {
                "inactive"
            }
        ));
    }
    (!lines.is_empty()).then(|| lines.join("\n"))
}

/// Remaining time in bands that narrow toward the deadline: ten-minute steps
/// above an hour, five-minute steps above ten minutes, then one-minute and
/// half-minute steps into the finalization reserve. A deadline run (headless
/// timeout, timed goal, or a subagent inheriting its parent's deadline) would
/// otherwise resend this fact on every request.
fn remaining_band(remaining_ms: u64) -> String {
    if remaining_ms == 0 {
        return "deadline reached".to_string();
    }
    let remaining = remaining_ms / 1_000;
    let step = match remaining {
        3_600.. => 600,
        600.. => 300,
        60.. => 60,
        _ => 30,
    };
    let lower = remaining / step * step;
    if lower == 0 {
        format!("under {} remaining", format_duration(step))
    } else {
        format!(
            "between {} and {} remaining",
            format_duration(lower),
            format_duration(lower + step)
        )
    }
}

fn format_duration(seconds: u64) -> String {
    let (hours, minutes, seconds) = (seconds / 3_600, seconds % 3_600 / 60, seconds % 60);
    let mut parts = Vec::new();
    if hours > 0 {
        parts.push(format!("{hours}h"));
    }
    if minutes > 0 {
        parts.push(format!("{minutes}m"));
    }
    if seconds > 0 || parts.is_empty() {
        parts.push(format!("{seconds}s"));
    }
    parts.join(" ")
}

/// The work status, only while no `update_status` result in the request
/// reports it: after a checkpoint drops that tool round, or when the host
/// seeded it. Otherwise the tool result already shows it to the model, and
/// repeating it here would resend this fact after every update.
fn status_fact(agent: &Agent, request_messages: &[Message]) -> Option<String> {
    let snapshot = agent.runtime.tools.tool_runtime.get_status_update()?;
    let reported = mimir_tools::status_update::latest_reported_status(request_messages);
    (reported.as_ref() != Some(&snapshot)).then(|| render_status(&snapshot))
}

fn render_status(snapshot: &StatusSnapshot) -> String {
    let mut text = String::new();
    let count = |status| {
        snapshot
            .items
            .iter()
            .filter(|item| item.status == status)
            .count()
    };
    let terminal = snapshot.items.iter().all(|item| item.status.is_terminal());
    let _ = write!(
        text,
        "Work status: {}; {} completed, {} in progress, {} pending, {} failed, {} cancelled",
        if terminal { "terminal" } else { "active" },
        count(StatusItemStatus::Completed),
        count(StatusItemStatus::InProgress),
        count(StatusItemStatus::Pending),
        count(StatusItemStatus::Failed),
        count(StatusItemStatus::Cancelled),
    );
    let active = snapshot
        .items
        .iter()
        .enumerate()
        .filter(|(_, item)| item.status == StatusItemStatus::InProgress)
        .map(|(index, item)| format!("#{} {}", index + 1, bounded_runtime_text(&item.active_form)))
        .collect::<Vec<_>>();
    if !active.is_empty() {
        let _ = write!(text, "; active: {}", active.join(" | "));
    }
    let blocked = snapshot
        .items
        .iter()
        .enumerate()
        .filter(|(_, item)| !item.blocked_by.is_empty())
        .map(|(index, item)| {
            let blockers = item
                .blocked_by
                .iter()
                .map(|blocker| format!("#{blocker}"))
                .collect::<Vec<_>>()
                .join(",");
            format!("#{}<-{blockers}", index + 1)
        })
        .collect::<Vec<_>>();
    if !blocked.is_empty() {
        let _ = write!(text, "; blocked: {}", blocked.join(" | "));
    }
    if let Some(next) = snapshot.next_step.as_deref() {
        let _ = write!(text, "; next: {}", bounded_runtime_text(next));
    }
    let pending = snapshot
        .items
        .iter()
        .enumerate()
        .filter(|(_, item)| item.status == StatusItemStatus::Pending)
        .map(|(index, item)| format!("#{} {}", index + 1, bounded_runtime_text(&item.step)))
        .collect::<Vec<_>>();
    if !pending.is_empty() {
        let _ = write!(
            text,
            "; pending: {}",
            bounded_runtime_text(&pending.join(" | "))
        );
    }
    text
}

pub(super) fn observation_from_tool_result(
    tool_name: &str,
    command: Option<&str>,
    shell_execution: Option<&mimir_tools::ShellExecutionMetadata>,
    output_profile: &ToolOutputProfile,
    is_error: bool,
    retry_policy: Option<&str>,
    duration_millis: Option<u64>,
) -> RuntimeObservation {
    let (kind, summary, paths) = match output_profile {
        ToolOutputProfile::FileRead(profile) => {
            let file_count = profile.files.len();
            let lines = profile
                .files
                .iter()
                .map(|file| file.lines_returned)
                .sum::<u64>();
            (
                RuntimeObservationKind::FileRead,
                format!("read {file_count} file(s), {lines} line(s) returned"),
                profile.files.iter().map(|file| file.path.clone()).collect(),
            )
        }
        ToolOutputProfile::FileChange(profile) => {
            let additions = profile
                .files
                .iter()
                .map(|file| file.additions)
                .sum::<Option<u64>>()
                .map_or_else(|| "unknown".to_string(), |n| n.to_string());
            let deletions = profile
                .files
                .iter()
                .map(|file| file.deletions)
                .sum::<Option<u64>>()
                .map_or_else(|| "unknown".to_string(), |n| n.to_string());
            (
                RuntimeObservationKind::FileChange,
                format!(
                    "changed {} file(s), +{additions}/-{deletions}",
                    profile.files.len()
                ),
                profile.files.iter().map(|file| file.path.clone()).collect(),
            )
        }
        ToolOutputProfile::Retrieval(profile) => {
            let counts = match (profile.shown, profile.total) {
                (Some(shown), Some(total)) => format!("shown {shown}/{total}"),
                (Some(shown), None) => format!("shown {shown}"),
                (None, Some(total)) => format!("total {total}"),
                (None, None) => "completed".to_string(),
            };
            let subject = profile.subject.trim();
            let summary = if subject.is_empty() {
                format!("retrieval completed; {counts}")
            } else {
                format!("retrieval for {subject}; {counts}")
            };
            (
                RuntimeObservationKind::Retrieval,
                summary,
                profile
                    .anchors
                    .iter()
                    .filter_map(|anchor| anchor.read_path.clone())
                    .collect(),
            )
        }
        ToolOutputProfile::Generic if tool_name == mimir_tools::tool_names::SHELL => (
            RuntimeObservationKind::Shell,
            shell_observation_summary(command, shell_execution, is_error),
            Vec::new(),
        ),
        ToolOutputProfile::Generic if is_error => (
            RuntimeObservationKind::ToolError,
            format!(
                "tool failed with retry_policy={}",
                retry_policy.unwrap_or("retryable")
            ),
            Vec::new(),
        ),
        ToolOutputProfile::Generic => (
            RuntimeObservationKind::Tool,
            "tool completed".to_string(),
            Vec::new(),
        ),
    };

    let mut observation = RuntimeObservation::new(kind, tool_name, summary).with_error(is_error);
    if let Some(duration_millis) = duration_millis {
        observation = observation.with_duration_millis(duration_millis);
    }
    if let Some(session_id) = shell_execution.and_then(|execution| execution.session_id) {
        observation = observation.with_shell_session_id(session_id);
    }
    observation.with_paths(paths)
}
pub(super) fn is_validation_command(command: &str) -> bool {
    if command.contains([';', '\n', '|']) {
        return false;
    }
    command
        .rsplit("&&")
        .next()
        .map(str::trim)
        .is_some_and(is_validation_invocation)
}

fn is_validation_invocation(command: &str) -> bool {
    let words = command.split_whitespace().collect::<Vec<_>>();
    let executable = words
        .iter()
        .position(|word| !word.contains('='))
        .map_or(&[][..], |start| &words[start..]);
    matches!(
        executable,
        ["cargo", "test" | "check" | "clippy" | "build", ..]
    ) || matches!(executable, ["cargo", "fmt", rest @ ..] if rest.contains(&"--check"))
        || matches!(
            executable,
            ["pytest", ..]
                | ["python" | "python3", "-m", "pytest" | "unittest", ..]
                | ["go", "test", ..]
                | ["dotnet", "test" | "build", ..]
                | [
                    "npm" | "pnpm" | "yarn" | "bun",
                    "test" | "lint" | "check" | "build",
                    ..
                ]
                | [
                    "npm" | "pnpm" | "yarn" | "bun",
                    "run",
                    "test" | "lint" | "check" | "build" | "typecheck",
                    ..
                ]
                | ["mvn" | "mvnw", "test" | "verify" | "package", ..]
                | ["gradle" | "gradlew", "test" | "check" | "build", ..]
                | ["make", "test" | "check" | "lint", ..]
        )
}

pub(super) fn display_path(path: &Path, working_dir: &Path) -> String {
    let display = path
        .strip_prefix(working_dir)
        .unwrap_or(path)
        .to_string_lossy()
        .replace('\\', "/");
    if display.is_empty() {
        ".".to_string()
    } else {
        display
    }
}

/// The context band, when the window is known. Each band spans a tenth of
/// the window, so this changes a handful of times per session.
fn context_fact(agent: &Agent, messages: &[Message]) -> Option<String> {
    let used =
        crate::context_analyzer::reconcile_projected_prompt_tokens(messages).used_prompt_tokens;
    let model = agent.model.model.as_deref().unwrap_or("claude-sonnet-4-6");
    let context_window = agent.model_context_window(model);
    (used > 0 && context_window > 0).then(|| {
        let band = used.saturating_mul(10) / context_window * 10;
        format!("Context: about {band}% of the {context_window}-token window used")
    })
}

fn shell_fact(agent: &Agent) -> Option<String> {
    let shell = agent.runtime.tools.tool_runtime.shell_state_snapshot();
    let cwd = shell
        .cwd
        .as_deref()
        .map(|cwd| display_path(cwd, &agent.runtime.tools.working_dir));
    (cwd.is_some() || !shell.env_vars.is_empty() || !shell.removed_env_vars.is_empty()).then(|| {
        format!(
            "Shell: cwd {}; exported env {}; removed env {}",
            cwd.as_deref().unwrap_or("<workspace>"),
            shell.env_vars.len(),
            shell.removed_env_vars.len()
        )
    })
}

/// Retained terminals by status. Unread output is left to the shell tool,
/// which reports it on every poll; here it would flip with each read.
fn terminals_fact(agent: &Agent) -> Option<String> {
    let terminals = agent
        .runtime
        .tools
        .tool_runtime
        .retained_terminal_snapshots(RETAINED_TERMINAL_LIMIT);
    if terminals.is_empty() {
        return None;
    }
    let mut text = String::from("Background terminals:");
    for terminal in terminals {
        let status =
            if terminal.termination_reason == Some(mimir_tools::TerminationReason::StoppedByUser) {
                "terminated by the user"
            } else {
                terminal.status.as_str()
            };
        let _ = write!(text, "\n- session {} {status}", terminal.session_id);
        if let Some(exit_code) = terminal.exit_code {
            let _ = write!(text, " exit={exit_code}");
        }
        let command = terminal.command.lines().next().unwrap_or_default();
        let _ = write!(
            text,
            ": {}",
            truncate_middle_with_marker(
                command.trim(),
                TERMINAL_COMMAND_CHAR_LIMIT,
                RUNTIME_TRUNCATION_MARKER
            )
        );
    }
    Some(text)
}

/// Which validation runs still describe the current workspace: a later edit
/// makes an earlier pass stale, which no single tool result shows.
fn validation_fact(agent: &Agent) -> Option<String> {
    let state = agent.runtime.tools.tool_runtime.workspace_runtime_state();
    if state.validations.is_empty() {
        return None;
    }
    let current = state
        .validations
        .iter()
        .filter(|validation| validation.revision == state.revision)
        .count();
    let outdated = state.validations.len().saturating_sub(current);
    let mut text = format!("Validation: {current} current, {outdated} stale");
    for validation in state
        .validations
        .iter()
        .rev()
        .take(WORKSPACE_FACT_LIMIT)
        .rev()
    {
        let freshness = if validation.revision == state.revision {
            "current"
        } else {
            "stale"
        };
        let outcome = if validation.succeeded {
            "passed"
        } else {
            "failed"
        };
        let _ = write!(
            text,
            "\n- {freshness} {outcome}: {}",
            bounded_runtime_text(&validation.command)
        );
    }
    Some(text)
}

fn shell_observation_summary(
    command: Option<&str>,
    shell_execution: Option<&mimir_tools::ShellExecutionMetadata>,
    is_error: bool,
) -> String {
    let command = command
        .or_else(|| shell_execution.map(|execution| execution.command.as_str()))
        .unwrap_or("<unknown command>");
    let state = match shell_execution {
        Some(execution) if execution.timed_out => "timed out".to_string(),
        Some(execution)
            if execution.status == Some(mimir_tools::RetainedTerminalStatus::Running) =>
        {
            execution.session_id.map_or_else(
                || "running".to_string(),
                |id| format!("running as session {id}"),
            )
        }
        Some(execution) => execution.exit_code.map_or_else(
            || {
                execution
                    .status
                    .map_or_else(
                        || {
                            if is_error { "failed" } else { "completed" }
                        },
                        mimir_tools::RetainedTerminalStatus::as_str,
                    )
                    .to_string()
            },
            |exit_code| format!("exited {exit_code}"),
        ),
        None if is_error => "failed".to_string(),
        None => "completed".to_string(),
    };
    format!("shell {state}: {command}")
}

fn bounded_runtime_text(text: &str) -> String {
    truncate_middle_with_marker(text, RUNTIME_TEXT_CHAR_LIMIT, RUNTIME_TRUNCATION_MARKER)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ExecutionBudgetSource, ExecutionWindow};
    use std::time::Duration;

    fn agent() -> Agent {
        Agent::builder()
            .provider(
                mimir_test_support::NoopProvider::unreachable(
                    "render tests do not call the provider",
                )
                .with_context_window(100_000),
            )
            .build()
            .expect("agent")
    }

    /// Facts by name, without the `execution_state/` section prefix.
    fn facts(
        agent: &Agent,
        execution: &ExecutionController,
        messages: &[Message],
    ) -> std::collections::BTreeMap<String, String> {
        assemble(agent, execution, messages)
            .into_iter()
            .map(|block| {
                let name = block
                    .name
                    .strip_prefix("execution_state/")
                    .expect("execution facts share one section prefix")
                    .to_string();
                (name, block.content)
            })
            .collect()
    }

    fn render(agent: &Agent, execution: &ExecutionController, messages: &[Message]) -> String {
        facts(agent, execution, messages)
            .into_values()
            .collect::<Vec<_>>()
            .join("\n")
    }

    #[test]
    fn workspace_path_has_a_visible_label() {
        assert_eq!(display_path(Path::new("/repo"), Path::new("/repo")), ".");
    }

    #[tokio::test(start_paused = true)]
    async fn bounded_state_renders_only_factual_deadline_progress() {
        let window = ExecutionWindow::new(
            Duration::from_secs(100),
            ExecutionBudgetSource::ConfiguredRoot,
        );
        let execution = ExecutionController::new(Some(&window));
        tokio::time::advance(Duration::from_secs(65)).await;

        let facts = facts(&agent(), &execution, &[]);

        assert_eq!(facts["time"], "Time: between 30s and 1m remaining");
        let rendered = facts.into_values().collect::<String>();
        assert!(!rendered.contains("elapsed"));
        assert!(!rendered.contains("model call(s)"));
        assert!(!rendered.contains("phase "));
        assert!(!rendered.contains("Policy now"));
        assert!(!rendered.contains("stop broad exploration"));
    }

    #[test]
    fn deadline_time_changes_only_at_band_boundaries() {
        let band = |seconds: u64| remaining_band(seconds * 1_000);
        assert_eq!(band(7_200), "between 2h and 2h 10m remaining");
        assert_eq!(band(3_599), "between 55m and 1h remaining");
        assert_eq!(band(599), "between 9m and 10m remaining");
        assert_eq!(band(59), "between 30s and 1m remaining");
        assert_eq!(band(29), "under 30s remaining");
        assert_eq!(remaining_band(0), "deadline reached");

        // A two-hour run sampled every second renders 7,200 distinct
        // second-resolution times but only 29 bands.
        let mut changes = 0;
        let mut previous = band(7_200);
        for seconds in (0..7_200).rev() {
            let current = if seconds == 0 {
                remaining_band(0)
            } else {
                band(seconds)
            };
            if current != previous {
                changes += 1;
                previous = current;
            }
        }
        assert_eq!(changes, 28);
    }

    #[tokio::test(start_paused = true)]
    async fn unbounded_state_does_not_change_with_the_clock() {
        let agent = agent();
        let execution = ExecutionController::new(None);
        let before = assemble(&agent, &execution, &[]);
        tokio::time::advance(Duration::from_secs(7)).await;
        execution.record_tool_calls(3);

        let after = assemble(&agent, &execution, &[]);

        assert_eq!(before, after);
        let rendered = render(&agent, &execution, &[]);
        assert!(!rendered.contains("elapsed"));
        assert!(!rendered.contains("remaining"));
    }

    #[test]
    fn each_fact_is_its_own_section() {
        let agent = agent();
        agent
            .runtime
            .tools
            .tool_runtime
            .record_validation("cargo test", true);
        let messages = [Message::user("x".repeat(90_000))];
        let before = facts(&agent, &ExecutionController::new(None), &messages);

        agent
            .runtime
            .tools
            .tool_runtime
            .record_workspace_mutation("edit_file", ["src/lib.rs".to_string()]);
        let after = facts(&agent, &ExecutionController::new(None), &messages);

        let changed = after
            .iter()
            .filter(|(name, content)| before.get(*name) != Some(*content))
            .map(|(name, _)| name.as_str())
            .collect::<Vec<_>>();
        assert_eq!(changed, ["validation"]);
        assert!(after.contains_key("context"));
    }

    #[test]
    fn context_usage_is_reported_in_bands() {
        let messages = [Message::user("x".repeat(90_000))];

        let facts = facts(&agent(), &ExecutionController::new(None), &messages);

        assert_eq!(
            facts["context"],
            "Context: about 20% of the 100000-token window used"
        );
    }

    fn status_snapshot() -> StatusSnapshot {
        use mimir_tools::status_update::StatusItem;

        StatusSnapshot {
            analysis: Some("internal detail omitted from execution facts".to_string()),
            items: vec![
                StatusItem {
                    step: "Inspect runner".to_string(),
                    active_form: "Inspecting the runner".to_string(),
                    status: StatusItemStatus::Completed,
                    blocked_by: vec![],
                },
                StatusItem {
                    step: "Implement cadence".to_string(),
                    active_form: "Implementing cadence".to_string(),
                    status: StatusItemStatus::InProgress,
                    blocked_by: vec![],
                },
                StatusItem {
                    step: "Draft docs".to_string(),
                    active_form: "Drafting docs".to_string(),
                    status: StatusItemStatus::InProgress,
                    blocked_by: vec![],
                },
                StatusItem {
                    step: "Run tests".to_string(),
                    active_form: "Running tests".to_string(),
                    status: StatusItemStatus::Pending,
                    blocked_by: vec![2, 3],
                },
            ],
            next_step: Some("Patch the run loop".to_string()),
        }
    }

    fn status_result(snapshot: &StatusSnapshot) -> Message {
        Message::tool_result_with_details(
            "status-1",
            mimir_tools::tool_names::UPDATE_STATUS,
            mimir_types::ToolResultContent::Text("Status updated".to_string()),
            false,
            serde_json::json!({
                "tool": mimir_tools::tool_names::UPDATE_STATUS,
                "analysis": snapshot.analysis,
                "items": snapshot.items,
                "next_step": snapshot.next_step,
            }),
        )
    }

    #[test]
    fn work_status_reported_by_its_tool_result_is_not_repeated() {
        let agent = agent();
        let current = status_snapshot();
        agent
            .runtime
            .tools
            .tool_runtime
            .set_status_update(current.clone());
        let status_is_fact = |messages: &[Message]| {
            facts(&agent, &ExecutionController::new(None), messages).contains_key("status")
        };

        assert!(!status_is_fact(&[status_result(&current)]));
        // The host changed the status after the model's last report, or a
        // checkpoint dropped that tool round: only this fact can show it.
        let mut earlier = current;
        earlier.items.truncate(1);
        assert!(status_is_fact(&[status_result(&earlier)]));
        assert!(status_is_fact(&[]));
    }

    #[test]
    fn unreported_work_status_is_a_compact_fact() {
        let agent = agent();
        agent
            .runtime
            .tools
            .tool_runtime
            .set_status_update(status_snapshot());

        let rendered = &facts(&agent, &ExecutionController::new(None), &[])["status"];

        assert!(rendered.contains(
            "Work status: active; 1 completed, 2 in progress, 1 pending, 0 failed, 0 cancelled"
        ));
        assert!(rendered.contains("active: #2 Implementing cadence | #3 Drafting docs"));
        assert!(rendered.contains("blocked: #4<-#2,#3"));
        assert!(!rendered.contains("current: Implement cadence"));
        assert!(rendered.contains("Patch the run loop"));
        assert!(rendered.contains("pending: #4 Run tests"));
        assert!(!rendered.contains("internal detail omitted"));
    }

    #[test]
    fn execution_state_omits_absent_status_snapshot() {
        let rendered = render(&agent(), &ExecutionController::new(None), &[]);

        assert!(!rendered.contains("Work status:"));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn retained_terminal_state_remains_dynamic_after_checkpoint_history() {
        let agent = Agent::builder()
            .provider(
                mimir_test_support::NoopProvider::unreachable(
                    "render tests do not call the provider",
                )
                .with_context_window(100_000),
            )
            .tool(mimir_tools::shell::ShellTool)
            .build()
            .expect("agent");
        let launched = super::super::execute_tool_once(
            &agent,
            mimir_tools::tool_names::SHELL.to_string(),
            serde_json::json!({
                "command": "sleep 1",
                "yield_time_ms": 250
            }),
        )
        .await
        .expect("retained shell should launch");
        let execution = mimir_tools::ShellExecutionMetadata::from_details(&launched.details)
            .expect("shell execution metadata");
        let session_id = execution.session_id.expect("running shell session");
        assert_eq!(
            execution.status,
            Some(mimir_tools::RetainedTerminalStatus::Running)
        );
        let checkpoint = Message::user(
            "History processor:\nDeterministic facts checkpointed during the active task.",
        );

        let running = render(
            &agent,
            &ExecutionController::new(None),
            std::slice::from_ref(&checkpoint),
        );
        assert!(running.contains(&format!("session {session_id} running: sleep 1")));

        tokio::time::sleep(std::time::Duration::from_millis(1_100)).await;
        let completed = render(
            &agent,
            &ExecutionController::new(None),
            std::slice::from_ref(&checkpoint),
        );
        assert!(completed.contains(&format!("session {session_id} completed exit=0: sleep 1")));
    }

    #[test]
    fn validation_command_detection_is_narrow_and_outcome_agnostic() {
        for command in [
            "cargo test -p mimir-agent",
            "RUSTFLAGS=-Dwarnings cargo clippy --workspace",
            "cargo fmt --all -- --check && cargo test",
            "python3 -m pytest tests/unit",
            "npm test",
        ] {
            assert!(is_validation_command(command), "{command}");
        }
        for command in [
            "cargo run",
            "printf cargo test",
            "npm install",
            "git status",
            "cargo test -p broken; echo done",
            "cargo test || true",
            "cargo test | tee output.log",
            "cargo test\necho done",
        ] {
            assert!(!is_validation_command(command), "{command}");
        }
    }

    #[test]
    fn execution_state_marks_validation_freshness_without_repeating_edits() {
        let agent = agent();
        for index in 0..8 {
            agent.runtime.tools.tool_runtime.record_workspace_mutation(
                "edit_file",
                (0..6).map(|path| format!("src/{index}-{path}.rs")),
            );
        }
        agent
            .runtime
            .tools
            .tool_runtime
            .record_validation("cargo test before-edit", true);
        agent
            .runtime
            .tools
            .tool_runtime
            .record_workspace_mutation("edit_file", ["src/latest.rs".to_string()]);
        agent
            .runtime
            .tools
            .tool_runtime
            .record_validation("cargo test after-edit", false);

        let rendered = render(&agent, &ExecutionController::new(None), &[]);

        assert!(rendered.contains("Validation: 1 current, 1 stale"));
        assert!(rendered.contains("stale passed: cargo test before-edit"));
        assert!(rendered.contains("current failed: cargo test after-edit"));
        assert!(!rendered.contains("src/latest.rs"));
        assert!(!rendered.contains("revision"));
    }
}
