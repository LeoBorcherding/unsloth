use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::tool_primitives::process_control;

use crate::file_context::{FileContextRecord, FileContextSource};

use crate::runtime_observation::{MAX_RUNTIME_OBSERVATIONS, RuntimeObservation};
use crate::{ask_user, file_context, line_anchors, status_update};

// ─── Runtime state ───────────────────────────────────────────────────────────

#[derive(Debug, Clone, Default)]
pub struct ShellState {
    pub cwd: Option<PathBuf>,
    pub env_vars: HashMap<String, String>,
    pub removed_env_vars: HashSet<String>,
}

/// Owned state shared by tools in one agent runtime.
#[derive(Clone, Default)]
pub struct ToolRuntimeState {
    planning: PlanningRuntimeState,
    shell_state: Arc<dashmap::DashMap<String, Arc<parking_lot::Mutex<ShellState>>>>,
    background_processes: Arc<dashmap::DashMap<String, Vec<BackgroundProcess>>>,

    active_shell_processes: Arc<dashmap::DashMap<String, Vec<ActiveShellProcess>>>,
    ask_user_requests: Arc<dashmap::DashMap<String, Arc<AskUserPending>>>,
    line_anchor_state: line_anchors::LineAnchorStore,
    file_context: file_context::FileContextStore,
    read_file_hashes: Arc<dashmap::DashMap<String, String>>,

    runtime_observations: Arc<dashmap::DashMap<String, Vec<RuntimeObservation>>>,

    runtime_observation_sequences: Arc<dashmap::DashMap<String, u64>>,
}

/// Background process started by an agent shell tool.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BackgroundProcess {
    pub pid: u32,
    pub cwd: String,
    pub command: String,
    pub log_path: PathBuf,
}

/// Foreground shell process currently owned by this runtime.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ActiveShellProcess {
    pub pid: u32,
    pub cwd: String,
    pub command: String,
}

#[derive(Clone, Default)]
struct PlanningRuntimeState {
    status_updates: Arc<dashmap::DashMap<String, status_update::StatusSnapshot>>,
    plan_modes: Arc<dashmap::DashMap<String, bool>>,
    plan_files: Arc<dashmap::DashMap<String, PlanFileArtifact>>,
}

/// The saved plan artifact currently owned by a planning session.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlanFileArtifact {
    path: PathBuf,
    name: Option<String>,
}

impl PlanFileArtifact {
    /// Creates a saved plan artifact reference.
    #[must_use]
    pub fn new(path: impl Into<PathBuf>, name: Option<String>) -> Self {
        Self {
            path: path.into(),
            name: name.and_then(|name| {
                let name = name.trim().to_string();
                (!name.is_empty()).then_some(name)
            }),
        }
    }

    /// Returns the artifact path.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Returns the display/fallback plan name, when known.
    #[must_use]
    pub fn name(&self) -> Option<&str> {
        self.name.as_deref()
    }
}

struct AskUserPending {
    questions: Vec<ask_user::AskUserQuestion>,
    response_tx: parking_lot::Mutex<Option<tokio::sync::oneshot::Sender<String>>>,
}

impl ToolRuntimeState {
    /// Creates empty tool runtime state.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Records a bounded runtime observation for later prompt awareness.
    pub fn record_runtime_observation(
        &self,
        session_id: &str,
        mut observation: RuntimeObservation,
    ) {
        observation.normalize();
        let mut observations = self
            .runtime_observations
            .entry(session_id.to_string())
            .or_default();
        let mut sequence = self
            .runtime_observation_sequences
            .entry(session_id.to_string())
            .or_default();
        *sequence = sequence.saturating_add(1);
        observation.sequence = *sequence;
        observations.push(observation);
        let overflow = observations.len().saturating_sub(MAX_RUNTIME_OBSERVATIONS);
        if overflow > 0 {
            observations.drain(..overflow);
        }
    }

    /// Returns recent runtime observations for a session.
    #[must_use]
    pub fn runtime_observations(&self, session_id: &str, limit: usize) -> Vec<RuntimeObservation> {
        if limit == 0 {
            return Vec::new();
        }
        let Some(observations) = self.runtime_observations.get(session_id) else {
            return Vec::new();
        };
        let start = observations.len().saturating_sub(limit);
        observations[start..].to_vec()
    }

    /// Returns the highest runtime observation sequence assigned to a session.
    #[must_use]
    pub fn latest_runtime_observation_sequence(&self, session_id: &str) -> Option<u64> {
        self.runtime_observation_sequences
            .get(session_id)
            .map(|sequence| *sequence)
    }

    /// Clears runtime observations through an included checkpoint sequence.
    pub fn clear_runtime_observations_through(&self, session_id: &str, sequence: u64) {
        let Some(mut observations) = self.runtime_observations.get_mut(session_id) else {
            return;
        };
        observations.retain(|observation| observation.sequence > sequence);
        let empty = observations.is_empty();
        drop(observations);
        if empty {
            self.runtime_observations.remove(session_id);
        }
    }

    /// Clears prompt-only runtime observations for a session.
    pub fn clear_session_runtime_observations(&self, session_id: &str) {
        self.runtime_observations.remove(session_id);
        self.runtime_observation_sequences.remove(session_id);
    }

    /// Starts a pending `ask_user` request for a session.
    ///
    /// # Errors
    ///
    /// Returns an error when the session is already awaiting a user response.
    pub fn begin_ask_user(
        &self,
        session_id: &str,
        questions: Vec<ask_user::AskUserQuestion>,
    ) -> std::result::Result<tokio::sync::oneshot::Receiver<String>, String> {
        if self.ask_user_requests.contains_key(session_id) {
            return Err("ask_user is already awaiting a response for this session".to_string());
        }
        let (response_tx, response_rx) = tokio::sync::oneshot::channel();
        self.ask_user_requests.insert(
            session_id.to_string(),
            Arc::new(AskUserPending {
                questions,
                response_tx: parking_lot::Mutex::new(Some(response_tx)),
            }),
        );
        Ok(response_rx)
    }

    /// Answers the pending `ask_user` request for a session.
    ///
    /// Returns `false` when no request is pending or the waiter was cancelled.
    pub fn answer_ask_user(&self, session_id: &str, response: impl Into<String>) -> bool {
        let Some((_, pending)) = self.ask_user_requests.remove(session_id) else {
            return false;
        };
        let Some(response_tx) = pending.response_tx.lock().take() else {
            return false;
        };
        response_tx.send(response.into()).is_ok()
    }

    /// Returns the currently pending `ask_user` questions for a session.
    #[must_use]
    pub fn pending_ask_user_questions(
        &self,
        session_id: &str,
    ) -> Option<Vec<ask_user::AskUserQuestion>> {
        self.ask_user_requests
            .get(session_id)
            .map(|pending| pending.questions.clone())
    }

    /// Clears a pending `ask_user` request without sending a response.
    pub fn clear_ask_user(&self, session_id: &str) {
        self.ask_user_requests.remove(session_id);
    }

    /// Replaces the status snapshot for a session.
    pub fn set_status_update(&self, session_id: &str, snapshot: status_update::StatusSnapshot) {
        self.planning
            .status_updates
            .insert(session_id.to_string(), snapshot);
    }

    /// Returns the status snapshot for a session.
    #[must_use]
    pub fn get_status_update(&self, session_id: &str) -> Option<status_update::StatusSnapshot> {
        self.planning
            .status_updates
            .get(session_id)
            .map(|snapshot| snapshot.clone())
    }

    /// Clears the status snapshot for a session.
    pub fn clear_status_update(&self, session_id: &str) {
        self.planning.status_updates.remove(session_id);
    }

    /// Records the saved plan file for a planning session.
    pub fn set_plan_file(&self, session_id: &str, artifact: PlanFileArtifact) {
        self.planning
            .plan_files
            .insert(session_id.to_string(), artifact);
    }

    /// Returns the saved plan file for a planning session.
    #[must_use]
    pub fn plan_file(&self, session_id: &str) -> Option<PlanFileArtifact> {
        self.planning
            .plan_files
            .get(session_id)
            .map(|artifact| artifact.clone())
    }

    /// Clears the saved plan file for a planning session.
    pub fn clear_plan_file(&self, session_id: &str) {
        self.planning.plan_files.remove(session_id);
    }

    /// Reconciles model-visible line anchors for a file in this session.
    ///
    /// # Errors
    ///
    /// Returns an error when the file is too large for anchored tracking.
    pub fn reconcile_line_anchors(
        &self,
        session_id: &str,
        path: &std::path::Path,
        lines: &[String],
    ) -> Result<Vec<String>, line_anchors::AnchorStateError> {
        self.line_anchor_state.reconcile(session_id, path, lines)
    }

    /// Returns true when line anchors exist for the file in this session.
    #[must_use]
    pub fn has_line_anchor_state(&self, session_id: &str, path: &std::path::Path) -> bool {
        self.line_anchor_state.has_document(session_id, path)
    }

    /// Records the latest full-content hash observed by `read_file`.
    pub fn record_read_file_hash(
        &self,
        session_id: &str,
        path: &Path,
        include_anchors: bool,
        hash: impl Into<String>,
    ) {
        self.read_file_hashes.insert(
            Self::read_file_cache_key(session_id, path, include_anchors),
            hash.into(),
        );
    }

    /// Returns the previous `read_file` hash for this session/path/mode.
    #[must_use]
    pub fn read_file_hash(
        &self,
        session_id: &str,
        path: &Path,
        include_anchors: bool,
    ) -> Option<String> {
        let key = Self::read_file_cache_key(session_id, path, include_anchors);
        self.read_file_hashes.get(&key).map(|hash| hash.clone())
    }

    /// Clears model-visible file state that is invalidated by context compaction.
    pub fn clear_session_file_state(&self, session_id: &str) {
        let prefix = format!("{session_id}\0");
        self.read_file_hashes
            .retain(|key, _hash| !key.starts_with(&prefix));
        self.line_anchor_state.clear_session(session_id);
    }

    /// Returns the session/path/mode cache key for `read_file` hash state.
    #[must_use]
    pub fn read_file_cache_key(session_id: &str, path: &Path, include_anchors: bool) -> String {
        let path = path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
        let mode = if include_anchors { "anchored" } else { "plain" };
        format!("{session_id}\0{}#{mode}", path.display())
    }

    /// Records the latest file content that was visible to or written by tools.
    pub fn record_file_context(
        &self,
        session_id: &str,
        path: &Path,
        content: &str,
        source: FileContextSource,
    ) {
        self.file_context
            .record_content(session_id, path, content, source);
    }

    /// Marks an in-flight file write as Mimir-owned for watcher reconciliation.
    #[must_use]
    pub fn begin_mimir_file_write(
        &self,
        session_id: &str,
        path: &Path,
    ) -> file_context::MimirFileWriteGuard {
        self.file_context.begin_mimir_write(session_id, path)
    }

    /// Records the latest file context from a precomputed fingerprint.
    pub fn record_file_context_fingerprint(
        &self,
        session_id: &str,
        path: &Path,
        content_fingerprint: String,
        source: FileContextSource,
    ) {
        self.file_context
            .record_fingerprint(session_id, path, content_fingerprint, source, false);
    }

    /// Rebuilds tracked file context for a session from persisted records.
    pub fn restore_file_contexts(
        &self,
        session_id: &str,
        records: impl IntoIterator<Item = FileContextRecord>,
    ) {
        self.file_context.restore_session(session_id, records);
    }

    /// Detects tracked files whose on-disk content changed since last observation.
    pub fn refresh_file_context_staleness(&self, session_id: &str) {
        self.file_context.refresh_stale_files(session_id);
    }

    /// Returns latest tracked file context records for snapshotting.
    #[must_use]
    pub fn file_context_snapshot(&self, session_id: &str) -> Vec<FileContextRecord> {
        self.file_context.snapshot(session_id)
    }

    /// Drains newly observed file context records for persistence.
    #[must_use]
    pub fn drain_file_context_records(&self, session_id: &str) -> Vec<FileContextRecord> {
        self.file_context.drain_pending(session_id)
    }

    /// Requeues file context records that could not be persisted.
    pub fn requeue_file_context_records(&self, session_id: &str, records: Vec<FileContextRecord>) {
        self.file_context.requeue_pending_front(session_id, records);
    }

    /// Returns tracked files whose on-disk content no longer matches tool context.
    #[must_use]
    pub fn stale_file_context_paths(&self, session_id: &str) -> Vec<PathBuf> {
        self.file_context.stale_paths(session_id)
    }

    /// Sets plan-mode state for a session.
    pub fn set_plan_mode(&self, session_id: &str, active: bool) {
        if active {
            self.planning
                .plan_modes
                .insert(session_id.to_string(), true);
        } else {
            self.planning.plan_modes.remove(session_id);
        }
    }

    /// Returns whether plan mode is active for a session.
    #[must_use]
    pub fn is_plan_mode(&self, session_id: &str) -> bool {
        self.planning
            .plan_modes
            .get(session_id)
            .is_some_and(|active| *active)
    }

    /// Returns shell state for a session.
    #[must_use]
    pub fn session_shell_state(&self, session_id: &str) -> Arc<parking_lot::Mutex<ShellState>> {
        self.shell_state
            .entry(session_id.to_string())
            .or_insert_with(|| Arc::new(parking_lot::Mutex::new(ShellState::default())))
            .clone()
    }

    /// Returns shell state for a session without creating it.
    #[must_use]
    pub fn shell_state_snapshot(&self, session_id: &str) -> Option<ShellState> {
        self.shell_state
            .get(session_id)
            .map(|state| state.lock().clone())
    }

    /// Tracks a background process started by this runtime.
    pub fn track_background_process(&self, session_id: &str, process: BackgroundProcess) {
        self.background_processes
            .entry(session_id.to_string())
            .or_default()
            .push(process);
    }

    /// Stops tracking a background process after it exits normally.
    pub fn untrack_background_process(&self, session_id: &str, pid: u32) {
        let Some(mut processes) = self.background_processes.get_mut(session_id) else {
            return;
        };
        processes.retain(|process| process.pid != pid);
        let empty = processes.is_empty();
        drop(processes);
        if empty {
            self.background_processes.remove(session_id);
        }
    }

    /// Tracks an active foreground shell process for cancellation cleanup.
    pub fn track_active_shell_process(&self, session_id: &str, process: ActiveShellProcess) {
        self.active_shell_processes
            .entry(session_id.to_string())
            .or_default()
            .push(process);
    }

    /// Stops tracking a foreground shell process after normal completion.
    pub fn untrack_active_shell_process(&self, session_id: &str, pid: u32) {
        let Some(mut processes) = self.active_shell_processes.get_mut(session_id) else {
            return;
        };
        processes.retain(|process| process.pid != pid);
        let empty = processes.is_empty();
        drop(processes);
        if empty {
            self.active_shell_processes.remove(session_id);
        }
    }

    /// Terminates active foreground shell processes for a session.
    pub async fn cancel_active_shell_executions(&self, session_id: &str) {
        let Some((_, processes)) = self.active_shell_processes.remove(session_id) else {
            return;
        };
        for process in processes {
            process_control::terminate_process_tree(process.pid).await;
        }
    }

    /// Terminates tracked foreground and background shell process trees.
    ///
    /// Persistent cwd and environment state remain available for later runs.
    pub async fn terminate_shell_processes(&self, session_id: &str) {
        let active = self
            .active_shell_processes
            .remove(session_id)
            .map_or_else(Vec::new, |(_, processes)| processes);
        let background = self
            .background_processes
            .remove(session_id)
            .map_or_else(Vec::new, |(_, processes)| processes);
        let process_ids = active
            .into_iter()
            .map(|process| process.pid)
            .chain(background.into_iter().map(|process| process.pid));
        let mut terminations = tokio::task::JoinSet::new();
        for pid in process_ids {
            terminations.spawn(process_control::terminate_process_tree(pid));
        }
        while terminations.join_next().await.is_some() {}
    }

    /// Returns background processes started by this runtime.
    #[must_use]
    pub fn background_processes(&self, session_id: &str) -> Vec<BackgroundProcess> {
        self.background_processes
            .get(session_id)
            .map(|processes| processes.clone())
            .unwrap_or_default()
    }

    /// Clears shell state for a session.
    pub fn clear_session_shell_state(&self, session_id: &str) {
        self.shell_state.remove(session_id);

        if let Some((_, processes)) = self.active_shell_processes.remove(session_id) {
            cleanup_active_shell_processes(&processes);
        }
        if let Some((_, processes)) = self.background_processes.remove(session_id) {
            cleanup_background_processes(&processes);
        }
    }
}

fn cleanup_active_shell_processes(processes: &[ActiveShellProcess]) {
    for process in processes {
        process_control::terminate_process_tree_blocking(process.pid);
    }
}

fn cleanup_background_processes(processes: &[BackgroundProcess]) {
    for process in processes {
        process_control::terminate_process_tree_blocking(process.pid);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::RuntimeObservationKind;

    #[test]
    fn runtime_observations_are_bounded_and_session_scoped() {
        let state = ToolRuntimeState::new();
        for index in 0..(MAX_RUNTIME_OBSERVATIONS + 3) {
            state.record_runtime_observation(
                "session-a",
                RuntimeObservation::new(
                    RuntimeObservationKind::Tool,
                    "tool",
                    format!("observation {index}"),
                ),
            );
        }
        state.record_runtime_observation(
            "session-b",
            RuntimeObservation::new(RuntimeObservationKind::Shell, "shell", "other session"),
        );

        let observations = state.runtime_observations("session-a", MAX_RUNTIME_OBSERVATIONS);
        assert_eq!(observations.len(), MAX_RUNTIME_OBSERVATIONS);
        assert_eq!(
            observations.first().map(|observation| observation.sequence),
            Some(4)
        );
        assert_eq!(
            observations.last().map(|observation| observation.sequence),
            Some(19)
        );
        assert_eq!(state.runtime_observations("session-b", 8).len(), 1);
    }

    #[test]
    fn runtime_observations_respect_snapshot_limit() {
        let state = ToolRuntimeState::new();
        for index in 0..5 {
            state.record_runtime_observation(
                "session-a",
                RuntimeObservation::new(
                    RuntimeObservationKind::Tool,
                    "tool",
                    format!("observation {index}"),
                ),
            );
        }

        let observations = state.runtime_observations("session-a", 2);

        assert_eq!(observations.len(), 2);
        assert_eq!(observations[0].sequence, 4);
        assert_eq!(observations[1].sequence, 5);
    }

    #[test]
    fn observation_sequences_remain_monotonic_after_checkpoint_clear() {
        let state = ToolRuntimeState::new();
        for detail in ["before", "during", "after"] {
            state.record_runtime_observation(
                "session-a",
                RuntimeObservation::new(RuntimeObservationKind::Tool, "tool", detail),
            );
        }
        state.clear_runtime_observations_through("session-a", 2);
        let retained = state.runtime_observations("session-a", 8);
        assert_eq!(
            retained
                .iter()
                .map(|value| value.sequence)
                .collect::<Vec<_>>(),
            vec![3]
        );

        state.clear_runtime_observations_through("session-a", 3);
        state.record_runtime_observation(
            "session-a",
            RuntimeObservation::new(RuntimeObservationKind::Tool, "tool", "new"),
        );
        assert_eq!(state.runtime_observations("session-a", 8)[0].sequence, 4);
    }
}
