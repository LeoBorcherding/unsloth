//! Request-local execution-state assembly for model context.

use std::fmt::Write as _;
use std::path::Path;

use cersei_tools::status_update::StatusItemStatus;
use cersei_tools::{RuntimeObservation, RuntimeObservationKind, ToolOutputProfile};
use cersei_types::{Message, text::truncate_middle_with_marker};

use crate::{Agent, ExecutionController, ExecutionPhase};

const RECENT_OBSERVATION_LIMIT: usize = 8;
const RETAINED_TERMINAL_LIMIT: usize = 4;
const WORKSPACE_FACT_LIMIT: usize = 6;
const WORKSPACE_PATH_LIMIT: usize = 4;
const RUNTIME_TEXT_CHAR_LIMIT: usize = 320;
const RUNTIME_PATH_CHAR_LIMIT: usize = 240;
const RUNTIME_TRUNCATION_MARKER: &str = " ... [truncated] ... ";

/// Assembles current execution facts for one provider request.
pub(super) fn assemble(
    agent: &Agent,
    execution: &ExecutionController,
    request_messages: &[Message],
) -> String {
    let snapshot = execution.snapshot();
    let mut text = String::new();

    if let Some(remaining_ms) = snapshot.remaining_ms {
        let _ = writeln!(
            text,
            "- Time: {} elapsed; {} remaining; phase {}",
            coarse_duration(snapshot.elapsed_ms),
            coarse_duration(remaining_ms),
            phase_label(snapshot.phase)
        );
        let _ = writeln!(text, "- Policy now: {}", phase_guidance(snapshot.phase));
    } else {
        let _ = writeln!(
            text,
            "- Time: {} elapsed; unbounded run",
            coarse_duration(snapshot.elapsed_ms)
        );
    }
    let _ = writeln!(
        text,
        "- Progress: {} model call(s); {} tool call(s)",
        snapshot.model_calls, snapshot.tool_calls
    );

    if !agent.runtime.is_git_worktree {
        text.push_str("- Git: working directory is not in a Git worktree\n");
    }
    append_status_fact(&mut text, agent);

    append_context_fact(&mut text, agent, request_messages);
    append_shell_facts(&mut text, agent);
    append_workspace_facts(&mut text, agent);
    append_observations(&mut text, agent, request_messages);
    text.trim_end().to_string()
}

fn append_status_fact(text: &mut String, agent: &Agent) {
    let Some(snapshot) = agent.runtime.tool_runtime.get_status_update() else {
        return;
    };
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
        "- Work status: {}; {} completed, {} in progress, {} pending, {} failed, {} cancelled",
        if terminal { "terminal" } else { "active" },
        count(StatusItemStatus::Completed),
        count(StatusItemStatus::InProgress),
        count(StatusItemStatus::Pending),
        count(StatusItemStatus::Failed),
        count(StatusItemStatus::Cancelled),
    );
    if let Some(active) = snapshot
        .items
        .iter()
        .find(|item| item.status == StatusItemStatus::InProgress)
    {
        let _ = write!(
            text,
            "; current: {}",
            bounded_runtime_text(&active.active_form)
        );
        if !active.blocked_by.is_empty() {
            let blockers = active
                .blocked_by
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(", ");
            let _ = write!(text, "; blocked by tasks {blockers}");
        }
    }
    text.push('\n');
}

pub(super) fn observation_from_tool_result(
    tool_name: &str,
    command: Option<&str>,
    shell_execution: Option<&cersei_tools::ShellExecutionMetadata>,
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
            let anchored = profile.includes_anchors();
            (
                RuntimeObservationKind::FileRead,
                format!("read {file_count} file(s), {lines} line(s) returned, anchors={anchored}"),
                profile.files.iter().map(|file| file.path.clone()).collect(),
            )
        }
        ToolOutputProfile::FileChange(profile) => {
            let additions = profile.files.iter().map(|file| file.additions).sum::<u64>();
            let deletions = profile.files.iter().map(|file| file.deletions).sum::<u64>();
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
        ToolOutputProfile::Generic if tool_name == cersei_tools::tool_names::SHELL => (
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

fn phase_label(phase: ExecutionPhase) -> &'static str {
    match phase {
        ExecutionPhase::Unbounded => "unbounded",
        ExecutionPhase::Explore => "explore",
        ExecutionPhase::Implement => "implement",
        ExecutionPhase::Validate => "validate",
        ExecutionPhase::Reserve => "reserve",
    }
}

fn phase_guidance(phase: ExecutionPhase) -> &'static str {
    match phase {
        ExecutionPhase::Explore => {
            "inspect the relevant path, establish acceptance criteria, and identify costly work"
        }
        ExecutionPhase::Implement => {
            "focus on the requested result using established evidence; keep further investigation targeted"
        }
        ExecutionPhase::Validate => {
            "stop broad exploration; check the highest-value acceptance criteria and report or address observed gaps as requested"
        }
        ExecutionPhase::Reserve => {
            "preserve the best result and provide an honest concise completion now"
        }
        ExecutionPhase::Unbounded => "continue proportionately toward the requested result",
    }
}

fn coarse_duration(milliseconds: u64) -> String {
    let seconds = milliseconds / 1_000;
    if seconds < 60 {
        format!("{seconds}s")
    } else {
        let minutes = seconds / 60;
        let remainder = seconds % 60;
        if remainder == 0 {
            format!("{minutes}m")
        } else {
            format!("{minutes}m {remainder}s")
        }
    }
}

fn append_context_fact(text: &mut String, agent: &Agent, messages: &[Message]) {
    let observed = messages.iter().rev().find_map(|message| match message {
        Message::Assistant(assistant) => assistant
            .usage
            .as_ref()
            .map(cersei_types::Usage::observed_input_tokens)
            .filter(|tokens| *tokens > 0),
        Message::User(_) | Message::System(_) | Message::ToolResult(_) => None,
    });
    let model = agent.model.model.as_deref().unwrap_or("claude-sonnet-4-6");
    let context_window = agent.provider.context_window(model);
    match (observed, context_window) {
        (Some(tokens), window) if window > 0 => {
            let percent = tokens.saturating_mul(100) / window;
            let _ = writeln!(
                text,
                "- Context: latest provider input {tokens}/{window} tokens ({percent}%)"
            );
        }
        _ => {
            let _ = writeln!(text, "- Context: {} message(s) assembled", messages.len());
        }
    }
}

fn append_shell_facts(text: &mut String, agent: &Agent) {
    let shell = agent.runtime.tool_runtime.shell_state_snapshot();
    let cwd = shell
        .cwd
        .as_deref()
        .map(|cwd| display_path(cwd, &agent.runtime.working_dir));
    if cwd.is_some() || !shell.env_vars.is_empty() || !shell.removed_env_vars.is_empty() {
        let _ = writeln!(
            text,
            "- Shell: cwd {}; exported env {}; removed env {}",
            cwd.as_deref().unwrap_or("<workspace>"),
            shell.env_vars.len(),
            shell.removed_env_vars.len()
        );
    }

    let terminals = agent
        .runtime
        .tool_runtime
        .retained_terminal_snapshots(RETAINED_TERMINAL_LIMIT);
    if !terminals.is_empty() {
        text.push_str("- Retained terminals:");
        for terminal in terminals {
            let _ = write!(
                text,
                "\n  - session {} {} unread={} duration_ms={} cwd {} command: {}",
                terminal.session_id,
                terminal.status.as_str(),
                terminal.has_unread_output,
                terminal.duration_ms,
                bounded_runtime_path(Path::new(&terminal.cwd), &agent.runtime.working_dir),
                bounded_runtime_text(&terminal.command),
            );
            if let Some(exit_code) = terminal.exit_code {
                let _ = write!(text, " exit={exit_code}");
            }
            if let Some(reason) = terminal.termination_reason {
                let _ = write!(text, " reason={}", bounded_runtime_text(&reason));
            }
        }
        text.push('\n');
    }
}
fn append_workspace_facts(text: &mut String, agent: &Agent) {
    let state = agent.runtime.tool_runtime.workspace_runtime_state();
    if state.revision == 0 && state.mutations.is_empty() && state.validations.is_empty() {
        return;
    }

    let _ = writeln!(text, "- Workspace revision: {}", state.revision);
    if !state.mutations.is_empty() {
        text.push_str("- Recent mutations:");
        for mutation in state
            .mutations
            .iter()
            .rev()
            .take(WORKSPACE_FACT_LIMIT)
            .rev()
        {
            let shown = mutation
                .paths
                .iter()
                .take(WORKSPACE_PATH_LIMIT)
                .map(|path| bounded_runtime_path(Path::new(path), &agent.runtime.working_dir))
                .collect::<Vec<_>>();
            let hidden = mutation.paths.len().saturating_sub(shown.len());
            let _ = write!(
                text,
                "\n  - r{} {}: {}",
                mutation.revision,
                bounded_runtime_text(&mutation.tool_name),
                shown.join(", ")
            );
            if hidden > 0 {
                let _ = write!(text, " (+{hidden} more)");
            }
        }
        text.push('\n');
    }

    if !state.validations.is_empty() {
        let current = state
            .validations
            .iter()
            .filter(|validation| validation.revision == state.revision)
            .count();
        let stale = state.validations.len().saturating_sub(current);
        let _ = write!(text, "- Validation: {current} current, {stale} stale");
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
                "\n  - {freshness} r{} {outcome}: {}",
                validation.revision,
                bounded_runtime_text(&validation.command)
            );
        }
        text.push('\n');
    }
}

fn append_observations(text: &mut String, agent: &Agent, _messages: &[Message]) {
    let observations = agent
        .runtime
        .tool_runtime
        .runtime_observations(RECENT_OBSERVATION_LIMIT);
    if observations.is_empty() {
        return;
    }

    text.push_str("- Recent evidence:");
    for observation in observations {
        let error = if observation.is_error { " error" } else { "" };
        let duration = observation
            .duration_millis
            .map(|duration| format!(" {duration}ms"))
            .unwrap_or_default();
        let _ = write!(
            text,
            "\n  - #{} r{} {}:{}{}{} — {}",
            observation.sequence,
            observation.workspace_revision,
            observation.kind.label(),
            observation.tool_name,
            duration,
            error,
            observation.summary
        );
        let paths = observation
            .paths
            .into_iter()
            .map(|path| display_path(Path::new(&path), &agent.runtime.working_dir))
            .collect::<Vec<_>>();
        if !paths.is_empty() {
            let _ = write!(text, " paths: {}", paths.join(", "));
        }
    }
    text.push('\n');
}

fn shell_observation_summary(
    command: Option<&str>,
    shell_execution: Option<&cersei_tools::ShellExecutionMetadata>,
    is_error: bool,
) -> String {
    let command = command
        .or_else(|| shell_execution.map(|execution| execution.command.as_str()))
        .unwrap_or("<unknown command>");
    let state = match shell_execution {
        Some(execution) if execution.timed_out => "timed out".to_string(),
        Some(execution)
            if execution.status == Some(cersei_tools::RetainedTerminalStatus::Running) =>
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
                        cersei_tools::RetainedTerminalStatus::as_str,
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

fn bounded_runtime_path(path: &Path, working_dir: &Path) -> String {
    truncate_middle_with_marker(
        &display_path(path, working_dir),
        RUNTIME_PATH_CHAR_LIMIT,
        RUNTIME_TRUNCATION_MARKER,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ExecutionBudgetSource, ExecutionWindow};
    use cersei_provider::{CompletionRequest, CompletionStream, Provider, ProviderCapabilities};
    use std::time::Duration;

    #[derive(Debug)]
    struct NoopProvider;

    #[async_trait::async_trait]
    impl Provider for NoopProvider {
        fn name(&self) -> &'static str {
            "noop"
        }
        fn context_window(&self, _: &str) -> u64 {
            100_000
        }
        fn capabilities(&self, _: &str) -> ProviderCapabilities {
            ProviderCapabilities::default()
        }
        async fn complete(&self, _: CompletionRequest) -> cersei_types::Result<CompletionStream> {
            unreachable!("render tests do not call the provider")
        }
    }

    fn agent() -> Agent {
        Agent::builder()
            .provider(NoopProvider)
            .build()
            .expect("agent")
    }

    #[test]
    fn workspace_path_has_a_visible_label() {
        assert_eq!(display_path(Path::new("/repo"), Path::new("/repo")), ".");
    }

    #[tokio::test(start_paused = true)]
    async fn bounded_state_renders_time_progress_and_phase_guidance() {
        let window = ExecutionWindow::new(
            Duration::from_secs(100),
            ExecutionBudgetSource::ConfiguredRoot,
        );
        let execution = ExecutionController::new(Some(&window));
        tokio::time::advance(Duration::from_secs(65)).await;

        let rendered = assemble(&agent(), &execution, &[]);

        assert!(rendered.contains("1m 5s elapsed; 35s remaining; phase validate"));
        assert!(rendered.contains("stop broad exploration"));
        assert!(rendered.contains("0 model call(s); 0 tool call(s)"));
    }

    #[tokio::test(start_paused = true)]
    async fn semantic_phase_guidance_is_early_and_mode_neutral() {
        let window = ExecutionWindow::new(
            Duration::from_secs(100),
            ExecutionBudgetSource::ConfiguredRoot,
        );
        let execution = ExecutionController::new(Some(&window));
        execution.promote_to_implement();

        let implement = assemble(&agent(), &execution, &[]);
        assert!(implement.contains("0s elapsed; 1m 40s remaining; phase implement"));
        assert!(implement.contains("focus on the requested result using established evidence"));
        assert!(!implement.contains("write code"));
        assert!(!implement.contains("viable implementation"));

        execution.promote_to_validate();
        let validate = assemble(&agent(), &execution, &[]);
        assert!(validate.contains("0s elapsed; 1m 40s remaining; phase validate"));
        assert!(validate.contains("report or address observed gaps as requested"));
        assert!(!validate.contains("run the highest-value"));
        assert!(!validate.contains("repair observed failures"));
    }

    #[tokio::test(start_paused = true)]
    async fn unbounded_state_has_elapsed_progress_without_phase_or_deadline() {
        let execution = ExecutionController::new(None);
        tokio::time::advance(Duration::from_secs(7)).await;

        let rendered = assemble(&agent(), &execution, &[]);

        assert!(rendered.contains("7s elapsed; unbounded run"));
        assert!(!rendered.contains("phase "));
        assert!(!rendered.contains("remaining"));
        assert!(!rendered.contains("Policy now"));
    }

    #[test]
    fn every_bounded_phase_has_distinct_guidance() {
        let guidance = [
            phase_guidance(ExecutionPhase::Explore),
            phase_guidance(ExecutionPhase::Implement),
            phase_guidance(ExecutionPhase::Validate),
            phase_guidance(ExecutionPhase::Reserve),
        ];
        for (index, item) in guidance.iter().enumerate() {
            assert!(guidance[..index].iter().all(|earlier| earlier != item));
        }
    }

    #[test]
    fn execution_state_includes_compact_live_status_facts() {
        use cersei_tools::status_update::{StatusItem, StatusSnapshot};

        let agent = agent();
        agent
            .runtime
            .tool_runtime
            .set_status_update(StatusSnapshot {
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
                        blocked_by: vec![1],
                    },
                    StatusItem {
                        step: "Run tests".to_string(),
                        active_form: "Running tests".to_string(),
                        status: StatusItemStatus::Pending,
                        blocked_by: vec![2],
                    },
                ],
                next_step: Some("Patch the run loop".to_string()),
            });

        let rendered = assemble(&agent, &ExecutionController::new(None), &[]);

        assert!(rendered.contains(
            "Work status: active; 1 completed, 1 in progress, 1 pending, 0 failed, 0 cancelled"
        ));
        assert!(rendered.contains("current: Implementing cadence; blocked by tasks 1"));
        assert!(!rendered.contains("current: Implement cadence"));
        assert!(!rendered.contains("blocked by tasks 2"));
        assert!(!rendered.contains("Patch the run loop"));
        assert!(!rendered.contains("internal detail omitted"));
    }

    #[test]
    fn execution_state_omits_absent_status_snapshot() {
        let rendered = assemble(&agent(), &ExecutionController::new(None), &[]);

        assert!(!rendered.contains("Work status:"));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn retained_terminal_state_remains_dynamic_after_checkpoint_history() {
        let agent = Agent::builder()
            .provider(NoopProvider)
            .tool(cersei_tools::shell::ShellTool)
            .build()
            .expect("agent");
        let launched = super::super::execute_tool_once(
            &agent,
            cersei_tools::tool_names::SHELL.to_string(),
            serde_json::json!({
                "command": "sleep 1",
                "yield_time_ms": 250
            }),
            None,
        )
        .await
        .expect("retained shell should launch");
        let execution = cersei_tools::ShellExecutionMetadata::from_details(&launched.details)
            .expect("shell execution metadata");
        let session_id = execution.session_id.expect("running shell session");
        assert_eq!(
            execution.status,
            Some(cersei_tools::RetainedTerminalStatus::Running)
        );
        let checkpoint = Message::user(
            "History processor:\nDeterministic facts checkpointed during the active task.",
        );

        let running = assemble(
            &agent,
            &ExecutionController::new(None),
            std::slice::from_ref(&checkpoint),
        );
        assert!(running.contains(&format!("session {session_id} running")));
        assert!(running.contains("command: sleep 1"));

        tokio::time::sleep(std::time::Duration::from_millis(1_100)).await;
        let completed = assemble(
            &agent,
            &ExecutionController::new(None),
            std::slice::from_ref(&checkpoint),
        );
        assert!(completed.contains(&format!("session {session_id} completed")));
        assert!(completed.contains("duration_ms="));
        assert!(completed.contains("exit=0"));
        assert!(!completed.contains(&format!("session {session_id} running")));
    }

    #[test]
    fn validation_command_detection_is_narrow_and_outcome_agnostic() {
        for command in [
            "cargo test -p cersei-agent",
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
    fn execution_state_bounds_mutations_and_marks_validation_freshness() {
        let agent = agent();
        for index in 0..8 {
            agent.runtime.tool_runtime.record_workspace_mutation(
                "edit_file",
                (0..6).map(|path| format!("src/{index}-{path}.rs")),
            );
        }
        agent
            .runtime
            .tool_runtime
            .record_validation("cargo test before-edit", true);
        agent
            .runtime
            .tool_runtime
            .record_workspace_mutation("edit_file", ["src/latest.rs".to_string()]);
        agent
            .runtime
            .tool_runtime
            .record_validation("cargo test after-edit", false);

        let rendered = assemble(&agent, &ExecutionController::new(None), &[]);

        assert!(rendered.contains("Workspace revision: 9"));
        assert!(rendered.contains("Validation: 1 current, 1 stale"));
        assert!(rendered.contains("stale r8 passed: cargo test before-edit"));
        assert!(rendered.contains("current r9 failed: cargo test after-edit"));
        assert!(rendered.contains("src/latest.rs"));
        assert!(rendered.contains("(+2 more)"));
        assert!(!rendered.contains("src/0-0.rs"));
        assert_eq!(rendered.matches("\n  - r").count(), WORKSPACE_FACT_LIMIT);
    }
}
