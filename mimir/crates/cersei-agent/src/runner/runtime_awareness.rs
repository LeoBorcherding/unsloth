//! Runtime-awareness snapshot assembly for request-local prompt context.

use std::path::Path;
use std::time::Duration;

use cersei_tools::{RuntimeObservation, RuntimeObservationKind, ToolOutputProfile};
use cersei_types::Message;

use crate::Agent;
use crate::contract::{
    RuntimeAwarenessObservation, RuntimeAwarenessSnapshot, RuntimeBackgroundProcess,
    RuntimeShellAwareness,
};

use super::context::DURATION_MS_DETAILS_KEY;

const RECENT_OBSERVATION_LIMIT: usize = 8;
const BACKGROUND_PROCESS_LIMIT: usize = 4;

/// Request-local execution context used to build runtime awareness.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct RuntimePromptContext {
    pub(super) current_turn: u32,
    pub(super) max_turns: Option<u32>,
    pub(super) elapsed: Duration,
}

impl RuntimePromptContext {
    /// Creates request-local execution context.
    #[must_use]
    pub(super) const fn new(current_turn: u32, max_turns: Option<u32>, elapsed: Duration) -> Self {
        Self {
            current_turn,
            max_turns,
            elapsed,
        }
    }

    fn turns_after_current(self) -> Option<u32> {
        self.max_turns
            .map(|max_turns| max_turns.saturating_sub(self.current_turn))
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
        max_turns: context.max_turns,
        turns_after_current: context.turns_after_current(),
        elapsed_seconds: context.elapsed.as_secs(),
        shell: shell_snapshot(agent, session_id),
        background_processes: tool_runtime
            .background_processes(session_id)
            .into_iter()
            .take(BACKGROUND_PROCESS_LIMIT)
            .map(|process| RuntimeBackgroundProcess {
                pid: process.pid,
                cwd: display_path(Path::new(&process.cwd), &agent.runtime.working_dir),
                command: process.command,
                log_path: display_path(&process.log_path, &agent.runtime.working_dir),
            })
            .collect(),
        observations: observations
            .into_iter()
            .map(|observation| RuntimeAwarenessObservation {
                sequence: observation.sequence,
                kind: observation.kind.label().to_string(),
                tool_name: observation.tool_name,
                summary: observation.summary,
                is_error: observation.is_error,
                duration_millis: observation.duration_millis,
                paths: observation
                    .paths
                    .into_iter()
                    .map(|path| display_path(Path::new(&path), &agent.runtime.working_dir))
                    .collect(),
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

fn observations_for_prompt(
    agent: &Agent,
    session_id: &str,
    request_messages: &[Message],
) -> Vec<RuntimeObservation> {
    let mut observations = reconstructed_observations(request_messages);
    for observation in agent
        .runtime
        .tool_runtime
        .runtime_observations(session_id, RECENT_OBSERVATION_LIMIT)
    {
        if !observations
            .iter()
            .any(|existing| same_observation(existing, &observation))
        {
            observations.push(observation);
        }
    }

    let start = observations.len().saturating_sub(RECENT_OBSERVATION_LIMIT);
    observations.drain(..start);
    for (index, observation) in observations.iter_mut().enumerate() {
        observation.sequence = u64::try_from(index + 1).unwrap_or(u64::MAX);
    }
    observations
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
}
