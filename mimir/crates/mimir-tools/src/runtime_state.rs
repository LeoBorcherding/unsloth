use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::file_context::{FileContextRecord, FileContextSource};

use crate::runtime_observation::{MAX_RUNTIME_OBSERVATIONS, RuntimeObservation};
use crate::{ask_user, file_context, line_anchors, status_update};
const WORKSPACE_TEXT_LIMIT: usize = 512;
const WORKSPACE_TOOL_NAME_LIMIT: usize = 160;

const WORKSPACE_MUTATION_PATH_LIMIT: usize = 16;
const WORKSPACE_TRUNCATION_MARKER: &str = " ... [truncated] ... ";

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
    planning: Arc<parking_lot::Mutex<PlanningRuntimeState>>,
    shell_state: Arc<parking_lot::Mutex<ShellState>>,

    shell_execution_sequence: Arc<AtomicU64>,
    shell_state_sequence: Arc<AtomicU64>,
    pub(crate) retained_terminals: Arc<crate::retained_terminal::RetainedTerminalStore>,
    ask_user_request: Arc<parking_lot::Mutex<Option<AskUserPending>>>,
    line_anchor_state: line_anchors::LineAnchorStore,
    file_context: file_context::FileContextStore,
    read_file_hashes: Arc<dashmap::DashMap<String, String>>,
    runtime_observations: Arc<parking_lot::Mutex<RuntimeObservations>>,
    workspace: Arc<parking_lot::Mutex<mimir_types::WorkspaceRuntimeState>>,
}

fn trim_workspace_facts<T>(facts: &mut Vec<T>) {
    let overflow = facts.len().saturating_sub(mimir_types::MAX_WORKSPACE_FACTS);
    if overflow > 0 {
        facts.drain(..overflow);
    }
}

#[derive(Default)]
struct PlanningRuntimeState {
    status_update: Option<status_update::StatusSnapshot>,
    plan_file: Option<PlanFileArtifact>,
}

#[derive(Default)]
struct RuntimeObservations {
    sequence: u64,
    values: Vec<RuntimeObservation>,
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
    request: ask_user::UserRequest,
    response_tx: tokio::sync::oneshot::Sender<ask_user::AskUserResponse>,
}

/// An owned wait for one question request. Dropping it cancels only that request.
pub struct AskUserWait {
    request: ask_user::UserRequest,
    runtime: ToolRuntimeState,
    response_rx: tokio::sync::oneshot::Receiver<ask_user::AskUserResponse>,
}

impl AskUserWait {
    #[must_use]
    pub fn request(&self) -> &ask_user::UserRequest {
        &self.request
    }
}

impl std::future::Future for AskUserWait {
    type Output = Result<ask_user::AskUserResponse, tokio::sync::oneshot::error::RecvError>;
    fn poll(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Self::Output> {
        std::pin::Pin::new(&mut self.response_rx).poll(cx)
    }
}

impl Drop for AskUserWait {
    fn drop(&mut self) {
        self.runtime.cancel_user_request(&self.request.id);
    }
}

impl ToolRuntimeState {
    /// Creates empty tool runtime state.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the current monotonic workspace revision.
    #[must_use]
    pub fn workspace_revision(&self) -> u64 {
        self.workspace.lock().revision
    }

    /// Returns the persistable deterministic workspace facts.
    #[must_use]
    pub fn workspace_runtime_state(&self) -> mimir_types::WorkspaceRuntimeState {
        self.workspace.lock().clone()
    }

    /// Replaces deterministic workspace facts from a persisted session projection.
    pub fn restore_workspace_runtime_state(&self, state: mimir_types::WorkspaceRuntimeState) {
        *self.workspace.lock() = state;
    }

    /// Records one declared workspace mutation and returns its resulting revision.
    pub fn record_workspace_mutation(
        &self,
        tool_name: impl Into<String>,
        paths: impl IntoIterator<Item = String>,
    ) -> u64 {
        let paths = paths
            .into_iter()
            .filter(|path| !path.is_empty())
            .map(|path| {
                mimir_types::text::truncate_middle_with_marker(
                    &path,
                    WORKSPACE_TEXT_LIMIT,
                    WORKSPACE_TRUNCATION_MARKER,
                )
            })
            .take(WORKSPACE_MUTATION_PATH_LIMIT)
            .collect::<Vec<_>>();
        if paths.is_empty() {
            return self.workspace_revision();
        }
        let mut workspace = self.workspace.lock();
        workspace.revision = workspace.revision.saturating_add(1);
        let revision = workspace.revision;
        let tool_name = mimir_types::text::truncate_middle_with_marker(
            &tool_name.into(),
            WORKSPACE_TOOL_NAME_LIMIT,
            WORKSPACE_TRUNCATION_MARKER,
        );
        workspace.mutations.push(mimir_types::WorkspaceMutation {
            revision,
            tool_name,
            paths,
        });
        trim_workspace_facts(&mut workspace.mutations);
        revision
    }

    /// Records a validation outcome at the current workspace revision.
    pub fn record_validation(&self, command: impl Into<String>, succeeded: bool) {
        let command = mimir_types::text::truncate_middle_with_marker(
            &command.into(),
            WORKSPACE_TEXT_LIMIT,
            WORKSPACE_TRUNCATION_MARKER,
        );
        let mut workspace = self.workspace.lock();
        let revision = workspace.revision;
        workspace.validations.push(mimir_types::ValidationOutcome {
            revision,
            command,
            succeeded,
        });
        trim_workspace_facts(&mut workspace.validations);
    }

    /// Records a bounded runtime observation for later prompt awareness.
    /// The observation is tagged with the current workspace revision.
    pub fn record_runtime_observation(&self, mut observation: RuntimeObservation) {
        observation.workspace_revision = self.workspace_revision();
        observation.normalize();
        let shell_session_id = observation.shell_session_id;
        let mut observations = self.runtime_observations.lock();
        if let Some(shell_session_id) = shell_session_id {
            observations
                .values
                .retain(|existing| existing.shell_session_id != Some(shell_session_id));
        }

        observations.sequence = observations.sequence.saturating_add(1);
        observation.sequence = observations.sequence;
        observations.values.push(observation);
        let overflow = observations
            .values
            .len()
            .saturating_sub(MAX_RUNTIME_OBSERVATIONS);
        if overflow > 0 {
            observations.values.drain(..overflow);
        }
    }

    /// Returns recent runtime observations.
    #[must_use]
    pub fn runtime_observations(&self, limit: usize) -> Vec<RuntimeObservation> {
        if limit == 0 {
            return Vec::new();
        }
        let observations = self.runtime_observations.lock();
        let start = observations.values.len().saturating_sub(limit);
        observations.values[start..].to_vec()
    }

    /// Returns the highest assigned runtime observation sequence.
    #[must_use]
    pub fn latest_runtime_observation_sequence(&self) -> Option<u64> {
        let sequence = self.runtime_observations.lock().sequence;
        (sequence > 0).then_some(sequence)
    }

    /// Clears runtime observations through an included checkpoint sequence.
    pub fn clear_runtime_observations_through(&self, sequence: u64) {
        self.runtime_observations
            .lock()
            .values
            .retain(|observation| observation.sequence > sequence);
    }

    /// Clears prompt-only runtime observations.
    pub fn clear_runtime_observations(&self) {
        let mut observations = self.runtime_observations.lock();
        observations.values.clear();
        observations.sequence = 0;
    }

    /// Starts a pending `ask_user` request for a session.
    ///
    /// # Errors
    ///
    /// Returns an error when the session is already awaiting a user response.
    pub fn begin_ask_user(
        &self,
        questions: Vec<ask_user::AskUserQuestion>,
    ) -> std::result::Result<AskUserWait, String> {
        let mut pending = self.ask_user_request.lock();
        if pending.is_some() {
            return Err("ask_user is already awaiting a response for this session".to_string());
        }
        let (response_tx, response_rx) = tokio::sync::oneshot::channel();
        let request = ask_user::UserRequest {
            id: uuid::Uuid::new_v4().to_string(),
            questions,
        };
        *pending = Some(AskUserPending {
            request: request.clone(),
            response_tx,
        });
        Ok(AskUserWait {
            request,
            runtime: self.clone(),
            response_rx,
        })
    }

    /// Answers this exact request. A stale response never consumes a newer request.
    pub fn answer_ask_user(&self, id: &str, response: ask_user::AskUserResponse) -> bool {
        self.ask_user_request
            .lock()
            .take_if(|pending| pending.request.id == id)
            .is_some_and(|pending| pending.response_tx.send(response).is_ok())
    }

    /// Returns the current question request, including its host-assigned identity.
    #[must_use]
    pub fn pending_user_request(&self) -> Option<ask_user::UserRequest> {
        self.ask_user_request
            .lock()
            .as_ref()
            .map(|pending| pending.request.clone())
    }

    /// Cancels this request, leaving any later request intact.
    pub fn cancel_user_request(&self, id: &str) {
        let mut pending = self.ask_user_request.lock();
        if pending
            .as_ref()
            .is_some_and(|pending| pending.request.id == id)
        {
            pending.take();
        }
    }

    /// Replaces the status snapshot.
    pub fn set_status_update(&self, snapshot: status_update::StatusSnapshot) {
        self.planning.lock().status_update = Some(snapshot);
    }

    /// Returns the status snapshot.
    #[must_use]
    pub fn get_status_update(&self) -> Option<status_update::StatusSnapshot> {
        self.planning.lock().status_update.clone()
    }

    /// Clears the status snapshot.
    pub fn clear_status_update(&self) {
        self.planning.lock().status_update = None;
    }

    /// Records the saved plan file for this planning runtime.
    pub fn set_plan_file(&self, artifact: PlanFileArtifact) {
        self.planning.lock().plan_file = Some(artifact);
    }

    /// Returns the saved plan file for this planning runtime.
    #[must_use]
    pub fn plan_file(&self) -> Option<PlanFileArtifact> {
        self.planning.lock().plan_file.clone()
    }

    /// Clears the saved plan file for a planning session.
    pub fn clear_plan_file(&self) {
        self.planning.lock().plan_file = None;
    }

    /// Reconciles model-visible line anchors for a file in this session.
    ///
    /// # Errors
    ///
    /// Returns an error when the file is too large for anchored tracking.
    pub fn reconcile_line_anchors(
        &self,
        path: &std::path::Path,
        lines: &[String],
    ) -> Result<Vec<String>, line_anchors::AnchorStateError> {
        self.line_anchor_state.reconcile(path, lines)
    }

    /// Returns true when line anchors exist for the file.
    #[must_use]
    pub fn has_line_anchor_state(&self, path: &std::path::Path) -> bool {
        self.line_anchor_state.has_document(path)
    }

    /// Records the latest full-content hash observed by `read_file`.
    pub fn record_read_file_hash(
        &self,
        path: &Path,
        include_anchors: bool,
        hash: impl Into<String>,
    ) {
        self.read_file_hashes.insert(
            Self::read_file_cache_key(path, include_anchors),
            hash.into(),
        );
    }

    /// Returns the previous `read_file` hash for this path and mode.
    #[must_use]
    pub fn read_file_hash(&self, path: &Path, include_anchors: bool) -> Option<String> {
        let key = Self::read_file_cache_key(path, include_anchors);
        self.read_file_hashes.get(&key).map(|hash| hash.clone())
    }

    /// Clears model-visible file state that is invalidated by context compaction.
    pub fn clear_file_state(&self) {
        self.read_file_hashes.clear();
        self.line_anchor_state.clear();
    }

    /// Returns the session/path/mode cache key for `read_file` hash state.
    #[must_use]
    pub fn read_file_cache_key(path: &Path, include_anchors: bool) -> String {
        let path = path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
        let mode = if include_anchors { "anchored" } else { "plain" };
        format!("{}#{mode}", path.display())
    }

    /// Records the latest file content that was visible to or written by tools.
    pub fn record_file_context(&self, path: &Path, content: &str, source: FileContextSource) {
        self.file_context.record_content(path, content, source);
    }

    /// Marks an in-flight file write as Mimir-owned for watcher reconciliation.
    #[must_use]
    pub fn begin_mimir_file_write(&self, path: &Path) -> file_context::MimirFileWriteGuard {
        self.file_context.begin_mimir_write(path)
    }

    /// Records the latest file context from a precomputed fingerprint.
    pub fn record_file_context_fingerprint(
        &self,
        path: &Path,
        content_fingerprint: String,
        source: FileContextSource,
    ) {
        self.file_context
            .record_fingerprint(path, content_fingerprint, source, false);
    }

    /// Rebuilds tracked file context for a session from persisted records.
    pub fn restore_file_contexts(&self, records: impl IntoIterator<Item = FileContextRecord>) {
        self.file_context.restore(records);
    }

    /// Detects tracked files whose on-disk content changed since last observation.
    pub fn refresh_file_context_staleness(&self) -> Vec<PathBuf> {
        self.file_context.refresh_stale_files()
    }

    /// Returns latest tracked file context records for snapshotting.
    #[must_use]
    pub fn file_context_snapshot(&self) -> Vec<FileContextRecord> {
        self.file_context.snapshot()
    }

    /// Drains newly observed file context records for persistence.
    #[must_use]
    pub fn drain_file_context_records(&self) -> Vec<FileContextRecord> {
        self.file_context.drain_pending()
    }

    /// Requeues file context records that could not be persisted.
    pub fn requeue_file_context_records(&self, records: Vec<FileContextRecord>) {
        self.file_context.requeue_pending_front(records);
    }

    /// Returns tracked files whose on-disk content no longer matches tool context.
    #[must_use]
    pub fn stale_file_context_paths(&self) -> Vec<PathBuf> {
        self.file_context.stale_paths()
    }

    /// Returns shell state for this runtime.
    #[must_use]
    pub fn shell_state(&self) -> Arc<parking_lot::Mutex<ShellState>> {
        Arc::clone(&self.shell_state)
    }

    /// Starts one shell execution with a deterministic state-update sequence.
    #[must_use]
    pub fn begin_shell_execution(&self) -> (u64, ShellState) {
        let sequence = self
            .shell_execution_sequence
            .fetch_add(1, Ordering::Relaxed)
            .saturating_add(1);
        (sequence, self.shell_state.lock().clone())
    }

    /// Applies a completed shell state unless a later-launched command already won.
    pub fn persist_shell_state_if_latest(&self, sequence: u64, state: ShellState) -> bool {
        let mut shell_state = self.shell_state.lock();
        if self.shell_state_sequence.load(Ordering::Acquire) > sequence {
            return false;
        }
        self.shell_state_sequence.store(sequence, Ordering::Release);
        *shell_state = state;
        true
    }

    /// Returns a shell state snapshot.
    #[must_use]
    pub fn shell_state_snapshot(&self) -> ShellState {
        self.shell_state.lock().clone()
    }

    /// Clears shell state and terminates any remaining processes.
    pub fn clear_shell_state(&self) {
        let mut shell_state = self.shell_state.lock();
        self.shell_execution_sequence.store(0, Ordering::Release);
        self.shell_state_sequence.store(0, Ordering::Release);
        *shell_state = ShellState::default();
        drop(shell_state);
        self.clear_retained_terminals();
    }
}
pub(crate) fn unix_time_millis() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| {
            u64::try_from(duration.as_millis()).unwrap_or(u64::MAX)
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::RuntimeObservationKind;

    #[test]
    fn later_shell_launch_prevents_stale_state_overwrite() {
        let state = ToolRuntimeState::new();
        let (first, _) = state.begin_shell_execution();
        let (second, _) = state.begin_shell_execution();
        let latest = ShellState {
            cwd: Some(PathBuf::from("/latest")),
            ..ShellState::default()
        };
        assert!(state.persist_shell_state_if_latest(second, latest.clone()));
        assert!(!state.persist_shell_state_if_latest(
            first,
            ShellState {
                cwd: Some(PathBuf::from("/stale")),
                ..ShellState::default()
            }
        ));
        assert_eq!(state.shell_state_snapshot().cwd, latest.cwd);
    }

    #[test]
    fn correlated_observations_supersede_stale_lifecycle_state() {
        let state = ToolRuntimeState::new();
        state.record_runtime_observation(
            RuntimeObservation::new(RuntimeObservationKind::Shell, "shell", "running")
                .with_shell_session_id(1234),
        );
        state.record_runtime_observation(
            RuntimeObservation::new(RuntimeObservationKind::Shell, "shell", "completed")
                .with_shell_session_id(1234),
        );
        let observations = state.runtime_observations(8);
        assert_eq!(observations.len(), 1);
        assert_eq!(observations[0].summary, "completed");
        assert_eq!(observations[0].sequence, 2);
    }

    #[test]
    fn runtime_observations_are_bounded() {
        let state = ToolRuntimeState::new();
        for index in 0..(MAX_RUNTIME_OBSERVATIONS + 3) {
            state.record_runtime_observation(RuntimeObservation::new(
                RuntimeObservationKind::Tool,
                "tool",
                format!("observation {index}"),
            ));
        }
        let observations = state.runtime_observations(MAX_RUNTIME_OBSERVATIONS);
        assert_eq!(observations.len(), MAX_RUNTIME_OBSERVATIONS);
        assert_eq!(
            observations.first().map(|observation| observation.sequence),
            Some(4)
        );
        assert_eq!(
            observations.last().map(|observation| observation.sequence),
            Some(19)
        );
    }

    #[test]
    fn runtime_observations_respect_snapshot_limit() {
        let state = ToolRuntimeState::new();
        for index in 0..5 {
            state.record_runtime_observation(RuntimeObservation::new(
                RuntimeObservationKind::Tool,
                "tool",
                format!("observation {index}"),
            ));
        }

        let observations = state.runtime_observations(2);

        assert_eq!(observations.len(), 2);
        assert_eq!(observations[0].sequence, 4);
        assert_eq!(observations[1].sequence, 5);
    }

    #[test]
    fn observation_sequences_remain_monotonic_after_checkpoint_clear() {
        let state = ToolRuntimeState::new();
        for detail in ["before", "during", "after"] {
            state.record_runtime_observation(RuntimeObservation::new(
                RuntimeObservationKind::Tool,
                "tool",
                detail,
            ));
        }
        state.clear_runtime_observations_through(2);
        let retained = state.runtime_observations(8);
        assert_eq!(
            retained
                .iter()
                .map(|value| value.sequence)
                .collect::<Vec<_>>(),
            vec![3]
        );

        state.clear_runtime_observations_through(3);
        state.record_runtime_observation(RuntimeObservation::new(
            RuntimeObservationKind::Tool,
            "tool",
            "new",
        ));
        assert_eq!(state.runtime_observations(8)[0].sequence, 4);
    }

    #[test]
    fn mutations_advance_revision_and_invalidate_earlier_validations() {
        let state = ToolRuntimeState::new();
        assert_eq!(state.workspace_revision(), 0);

        assert_eq!(
            state.record_workspace_mutation("create", ["src/new.rs".to_string()]),
            1
        );
        state.record_validation("cargo test -p demo", true);
        state.record_validation("cargo test -p demo", false);
        let same_revision = state.workspace_runtime_state();
        assert_eq!(same_revision.revision, 1);
        assert!(
            same_revision
                .validations
                .iter()
                .all(|validation| validation.revision == same_revision.revision)
        );

        assert_eq!(
            state.record_workspace_mutation("edit", ["src/lib.rs".to_string()]),
            2
        );
        let changed = state.workspace_runtime_state();
        assert_eq!(changed.revision, 2);
        assert!(
            changed
                .validations
                .iter()
                .all(|validation| validation.revision < changed.revision)
        );
        assert_eq!(changed.mutations[0].paths, ["src/new.rs"]);
        assert_eq!(changed.mutations[1].paths, ["src/lib.rs"]);
    }

    #[test]
    fn workspace_facts_are_bounded_and_restore_deterministically() {
        let state = ToolRuntimeState::new();
        for index in 0..(mimir_types::MAX_WORKSPACE_FACTS + 3) {
            state.record_workspace_mutation("edit_file", [format!("src/{index}.rs")]);
            state.record_validation(format!("cargo test test_{index}"), index % 2 == 0);
        }
        let snapshot = state.workspace_runtime_state();
        assert_eq!(snapshot.mutations.len(), mimir_types::MAX_WORKSPACE_FACTS);
        assert_eq!(snapshot.validations.len(), mimir_types::MAX_WORKSPACE_FACTS);
        assert_eq!(snapshot.revision, 19);
        assert_eq!(snapshot.mutations[0].paths, ["src/3.rs"]);

        let restored = ToolRuntimeState::new();
        restored.restore_workspace_runtime_state(snapshot.clone());
        assert_eq!(restored.workspace_runtime_state(), snapshot);
        restored.record_runtime_observation(RuntimeObservation::new(
            RuntimeObservationKind::Tool,
            "tool",
            "after restore",
        ));
        assert_eq!(restored.runtime_observations(1)[0].workspace_revision, 19);
    }
}
