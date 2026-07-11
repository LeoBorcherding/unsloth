//! Runtime-awareness snapshot assembly for request-local prompt context.

use std::path::Path;

use cersei_tools::{RuntimeObservation, RuntimeObservationKind, ToolOutputProfile};
use cersei_types::{Message, text::truncate_middle_with_marker};

use crate::branch_summary;

use crate::Agent;
use crate::TurnLimit;
use crate::contract::{
    RuntimeAwarenessObservation, RuntimeAwarenessSnapshot, RuntimeBackgroundProcess,
    RuntimeShellAwareness, RuntimeTurnBudget,
};

use super::context::DURATION_MS_DETAILS_KEY;

const RECENT_OBSERVATION_LIMIT: usize = 8;
const BACKGROUND_PROCESS_LIMIT: usize = 4;
// Runtime facts repeat on every model request, so keep individual values small
// enough to remain useful without displacing conversation history.
const RUNTIME_TEXT_CHAR_LIMIT: usize = 320;
const RUNTIME_PATH_CHAR_LIMIT: usize = 240;
const RUNTIME_PATH_LIMIT: usize = 8;
const RUNTIME_TRUNCATION_MARKER: &str = " ... [truncated] ... ";

/// Request-local execution context used to build runtime awareness.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct RuntimePromptContext {
    pub(super) current_turn: u32,
    pub(super) turn_limit: Option<TurnLimit>,
}

impl RuntimePromptContext {
    /// Creates request-local execution context.
    #[must_use]
    pub(super) const fn new(current_turn: u32, turn_limit: Option<TurnLimit>) -> Self {
        Self {
            current_turn,
            turn_limit,
        }
    }

    fn turn_budget(self) -> Option<RuntimeTurnBudget> {
        self.turn_limit.map(|limit| RuntimeTurnBudget {
            soft_limit: limit.soft_limit(),
            grace_turns: limit.grace_turns(),
        })
    }
}

pub(super) fn snapshot(
    agent: &Agent,
    context: RuntimePromptContext,
    request_messages: &[Message],
) -> RuntimeAwarenessSnapshot {
    let session_id = agent.session_id();
    let tool_runtime = &agent.runtime.tool_runtime;
    let observations = observations_for_prompt(agent, session_id, request_messages);

    RuntimeAwarenessSnapshot {
        current_turn: context.current_turn,
        turn_budget: context.turn_budget(),
        shell: shell_snapshot(agent, session_id),
        background_processes: tool_runtime
            .background_processes(session_id)
            .into_iter()
            .take(BACKGROUND_PROCESS_LIMIT)
            .map(|process| RuntimeBackgroundProcess {
                pid: process.pid,
                cwd: bounded_runtime_path(Path::new(&process.cwd), &agent.runtime.working_dir),
                command: bounded_runtime_text(&process.command),
                log_path: bounded_runtime_path(&process.log_path, &agent.runtime.working_dir),
            })
            .collect(),
        observations: observations
            .into_iter()
            .map(|observation| RuntimeAwarenessObservation {
                sequence: observation.sequence,
                kind: observation.kind.label().to_string(),
                tool_name: observation.tool_name,
                summary: bounded_runtime_text(&observation.summary),
                is_error: observation.is_error,
                duration_millis: observation.duration_millis,
                paths: bounded_runtime_paths(observation.paths, &agent.runtime.working_dir),
            })
            .collect(),
    }
}

pub(super) fn observation_from_tool_result(
    tool_name: &str,
    command: Option<&str>,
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
            shell_observation_summary(command, is_error),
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
    observation.with_paths(paths)
}

pub(super) fn display_path(path: &Path, working_dir: &Path) -> String {
    path.strip_prefix(working_dir)
        .unwrap_or(path)
        .to_string_lossy()
        .replace('\\', "/")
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

fn bounded_runtime_paths(paths: Vec<String>, working_dir: &Path) -> Vec<String> {
    let omitted = paths.len().saturating_sub(RUNTIME_PATH_LIMIT);
    let mut paths = paths
        .into_iter()
        .take(RUNTIME_PATH_LIMIT)
        .map(|path| bounded_runtime_path(Path::new(&path), working_dir))
        .collect::<Vec<_>>();
    if omitted > 0 {
        paths.push(format!("[{omitted} additional path(s) omitted]"));
    }
    paths
}

fn observations_for_prompt(
    agent: &Agent,
    session_id: &str,
    request_messages: &[Message],
) -> Vec<RuntimeObservation> {
    observations_for_request(
        agent
            .runtime
            .tool_runtime
            .runtime_observations(session_id, RECENT_OBSERVATION_LIMIT),
        request_messages,
    )
}

fn observations_for_request(
    observations: Vec<RuntimeObservation>,
    request_messages: &[Message],
) -> Vec<RuntimeObservation> {
    if request_messages
        .iter()
        .any(|message| branch_summary::is_checkpoint_summary(&message.model_text()))
    {
        return Vec::new();
    }

    let represented = reconstructed_observations(request_messages);
    unrepresented_observations(observations, &represented)
}

fn unrepresented_observations(
    observations: Vec<RuntimeObservation>,
    represented: &[RuntimeObservation],
) -> Vec<RuntimeObservation> {
    observations
        .into_iter()
        .filter(|observation| {
            !represented
                .iter()
                .any(|existing| same_observation(existing, observation))
        })
        .collect()
}

fn same_observation(left: &RuntimeObservation, right: &RuntimeObservation) -> bool {
    left.kind == right.kind
        && left.tool_name == right.tool_name
        && left.summary == right.summary
        && left.is_error == right.is_error
        && left.duration_millis == right.duration_millis
        && left.paths == right.paths
}

fn reconstructed_observations(messages: &[Message]) -> Vec<RuntimeObservation> {
    messages
        .iter()
        .filter_map(Message::as_tool_result)
        .filter_map(|message| {
            let output_profile = ToolOutputProfile::from_details(&message.details)?;
            let command = message
                .details
                .get("command")
                .and_then(serde_json::Value::as_str);
            let retry_policy = message
                .details
                .get("retry_policy")
                .and_then(serde_json::Value::as_str);
            let duration_millis = message
                .details
                .get(DURATION_MS_DETAILS_KEY)
                .and_then(serde_json::Value::as_u64);
            Some(
                observation_from_tool_result(
                    &message.tool_name,
                    command,
                    &output_profile,
                    message.is_error,
                    retry_policy,
                    duration_millis,
                )
                .normalized(),
            )
        })
        .collect()
}

fn shell_observation_summary(command: Option<&str>, is_error: bool) -> String {
    let command = command.unwrap_or("<unknown command>");
    let state = if is_error { "failed" } else { "completed" };
    format!("shell {state}: {command}")
}

fn shell_snapshot(agent: &Agent, session_id: &str) -> Option<RuntimeShellAwareness> {
    let shell = agent
        .runtime
        .tool_runtime
        .shell_state_snapshot(session_id)?;
    let cwd = shell
        .cwd
        .as_deref()
        .map(|cwd| display_path(cwd, &agent.runtime.working_dir));
    let exported_env_vars = shell.env_vars.len();
    let removed_env_vars = shell.removed_env_vars.len();
    (cwd.is_some() || exported_env_vars > 0 || removed_env_vars > 0).then_some(
        RuntimeShellAwareness {
            cwd,
            exported_env_vars,
            removed_env_vars,
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use cersei_tools::{RetrievalProfile, ToolOutputProfile};

    #[test]
    fn display_path_prefers_workspace_relative_paths() {
        let working_dir = Path::new("/repo");

        assert_eq!(
            display_path(Path::new("/repo/src/lib.rs"), working_dir),
            "src/lib.rs"
        );
        assert_eq!(
            display_path(Path::new("/tmp/file"), working_dir),
            "/tmp/file"
        );
    }

    #[test]
    fn repeated_runtime_values_are_bounded_with_omission_markers() {
        let long_text = "command-fragment ".repeat(40);
        let bounded = bounded_runtime_text(&long_text);
        assert_eq!(bounded.chars().count(), RUNTIME_TEXT_CHAR_LIMIT);
        assert!(bounded.contains("[truncated]"));

        let paths = (0..12)
            .map(|index| format!("/repo/src/{index}-{}.rs", "segment".repeat(40)))
            .collect();
        let bounded_paths = bounded_runtime_paths(paths, Path::new("/repo"));

        assert_eq!(bounded_paths.len(), RUNTIME_PATH_LIMIT + 1);
        assert_eq!(
            bounded_paths.last().unwrap(),
            "[4 additional path(s) omitted]"
        );
        assert!(
            bounded_paths[..RUNTIME_PATH_LIMIT]
                .iter()
                .all(|path| path.chars().count() <= RUNTIME_PATH_CHAR_LIMIT)
        );
    }

    #[test]
    fn retrieval_observation_handles_empty_subject() {
        let observation = observation_from_tool_result(
            "search",
            None,
            &ToolOutputProfile::Retrieval(RetrievalProfile {
                subject: String::new(),
                total: None,
                shown: None,
                anchors: Vec::new(),
            }),
            false,
            None,
            None,
        );

        assert_eq!(observation.summary, "retrieval completed; completed");
    }

    #[test]
    fn turn_budget_reports_the_soft_boundary_and_grace_policy() {
        let limit = TurnLimit::new(std::num::NonZeroU32::new(10).expect("nonzero"), 5);
        let context = RuntimePromptContext::new(3, Some(limit));
        let budget = context.turn_budget().expect("budget");

        assert_eq!(budget.soft_limit, 10);
        assert_eq!(budget.grace_turns, 5);
    }

    #[test]
    fn prompt_omits_runtime_facts_already_visible_in_tool_results() {
        let visible = RuntimeObservation::new(
            RuntimeObservationKind::FileChange,
            "edit_file",
            "changed 1 file(s), +2/-1",
        )
        .with_paths(["src/lib.rs".to_string()]);
        let missing = RuntimeObservation::new(
            RuntimeObservationKind::Shell,
            "shell",
            "shell completed: cargo test",
        );

        let observations =
            unrepresented_observations(vec![visible.clone(), missing.clone()], &[visible]);

        assert_eq!(observations, vec![missing]);
    }

    #[test]
    fn checkpoint_represents_retained_runtime_observations() {
        let compacted = RuntimeObservation::new(
            RuntimeObservationKind::Shell,
            "shell",
            "shell completed: cargo test",
        );
        let recent = RuntimeObservation::new(
            RuntimeObservationKind::FileChange,
            "edit_file",
            "changed 1 file(s), +2/-1",
        );
        let messages = vec![
            Message::user(branch_summary::format_checkpoint_summary(
                "## Commands and results\n- `cargo test` passed.",
            )),
            Message::tool_result_with_details(
                "edit-1",
                "edit_file",
                cersei_types::ToolResultContent::Text("changed 1 file(s), +2/-1".to_string()),
                false,
                cersei_tools::ToolResult::success("changed 1 file(s), +2/-1").details(),
            ),
        ];

        let visible = observations_for_request(vec![compacted, recent], &messages);

        assert!(visible.is_empty());
    }
}
