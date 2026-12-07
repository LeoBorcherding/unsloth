use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::file_context::{FileContextRecord, FileContextSource};

use crate::runtime_observation::{MAX_RUNTIME_OBSERVATIONS, RuntimeObservation};
use crate::{ask_user, file_access, file_context, status_update};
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
    pub(crate) web: Arc<crate::web::WebState>,
    status_update: Arc<parking_lot::Mutex<Option<status_update::StatusSnapshot>>>,
    shell_state: Arc<parking_lot::Mutex<ShellState>>,

    shell_execution_sequence: Arc<AtomicU64>,
    shell_state_sequence: Arc<AtomicU64>,
    pub(crate) retained_terminals: Arc<crate::retained_terminal::RetainedTerminalStore>,
    ask_user_request: Arc<parking_lot::Mutex<Option<AskUserPending>>>,
    question_epoch: Arc<AtomicU64>,
    file_access: file_access::FileAccess,
    file_context: file_context::FileContextStore,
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
struct RuntimeObservations {
    sequence: u64,
    values: Vec<RuntimeObservation>,
}

struct AskUserPending {
    request: ask_user::UserRequest,
    response_tx: tokio::sync::oneshot::Sender<(Option<String>, ask_user::AskUserResponse)>,
}

/// An owned wait for one question request. Dropping it cancels only that request.
pub struct AskUserWait {
    request: ask_user::UserRequest,
    runtime: ToolRuntimeState,
    response_rx: tokio::sync::oneshot::Receiver<(Option<String>, ask_user::AskUserResponse)>,
    accepted_request_id: Option<String>,
}

impl AskUserWait {
    #[must_use]
    pub fn request(&self) -> &ask_user::UserRequest {
        &self.request
    }

    #[must_use]
    pub fn accepted_request_id(&self) -> Option<&str> {
        self.accepted_request_id.as_deref()
    }
}

impl std::future::Future for AskUserWait {
    type Output = Result<ask_user::AskUserResponse, tokio::sync::oneshot::error::RecvError>;
    fn poll(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Self::Output> {
        std::pin::Pin::new(&mut self.response_rx)
            .poll(cx)
            .map(|result| {
                result.map(|(request_id, response)| {
                    self.accepted_request_id = request_id;
                    response
                })
            })
    }
}

impl Drop for AskUserWait {
    fn drop(&mut self) {
        self.runtime.cancel_user_request(&self.request.id);
    }
}

/// Runtime access for a retained process's background work. It never keeps the
/// retained-terminal store alive, so dropping the last owner still runs the
/// store's retirement instead of forming a cycle through the supervisor.
#[derive(Clone)]
pub(crate) struct WeakToolRuntimeState {
    retained_terminals: std::sync::Weak<crate::retained_terminal::RetainedTerminalStore>,
    /// Every other field; its own store is an unused empty placeholder.
    rest: ToolRuntimeState,
}

impl WeakToolRuntimeState {
    pub(crate) fn upgrade(&self) -> Option<ToolRuntimeState> {
        Some(ToolRuntimeState {
            retained_terminals: self.retained_terminals.upgrade()?,
            ..self.rest.clone()
        })
    }
}

impl ToolRuntimeState {
    /// Creates empty tool runtime state.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub(crate) fn downgrade(&self) -> WeakToolRuntimeState {
        WeakToolRuntimeState {
            retained_terminals: Arc::downgrade(&self.retained_terminals),
            rest: Self {
                retained_terminals: Arc::default(),
                ..self.clone()
            },
        }
    }

    /// Shares another runtime's file access, so reads and writes exclude each
    /// other across a parent and its children.
    #[must_use]
    pub fn with_file_access(mut self, file_access: file_access::FileAccess) -> Self {
        self.file_access = file_access;
        self
    }

    /// Returns the file access shared by this runtime's agent tree.
    #[must_use]
    pub fn file_access(&self) -> &file_access::FileAccess {
        &self.file_access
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
        self.begin_user_request(questions, None)
    }

    /// Starts a waiter carrying the host's exact proposed action.
    ///
    /// # Errors
    /// Returns an error when the session already has a pending request.
    pub fn begin_tool_approval(
        &self,
        questions: Vec<ask_user::AskUserQuestion>,
        approval: ask_user::ToolApprovalDetails,
    ) -> std::result::Result<AskUserWait, String> {
        self.begin_user_request(questions, Some(approval))
    }

    fn begin_user_request(
        &self,
        questions: Vec<ask_user::AskUserQuestion>,
        approval: Option<ask_user::ToolApprovalDetails>,
    ) -> std::result::Result<AskUserWait, String> {
        let mut pending = self.ask_user_request.lock();
        if pending.is_some() {
            return Err("ask_user is already awaiting a response for this session".to_string());
        }
        let (response_tx, response_rx) = tokio::sync::oneshot::channel();
        let request = ask_user::UserRequest {
            id: uuid::Uuid::new_v4().to_string(),
            questions,
            approval,
        };
        self.question_epoch.fetch_add(1, Ordering::SeqCst);
        *pending = Some(AskUserPending {
            request: request.clone(),
            response_tx,
        });
        Ok(AskUserWait {
            request,
            runtime: self.clone(),
            response_rx,
            accepted_request_id: None,
        })
    }

    /// Answers this exact request. Invalid or stale responses leave it pending.
    pub fn answer_ask_user(&self, id: &str, response: ask_user::AskUserResponse) -> bool {
        self.answer_ask_user_for_request(id, None, response)
    }

    /// Correlates an accepted answer with its host-owned execution request.
    pub fn answer_ask_user_for_request(
        &self,
        id: &str,
        request_id: Option<String>,
        response: ask_user::AskUserResponse,
    ) -> bool {
        self.ask_user_request
            .lock()
            .take_if(|pending| {
                pending.request.id == id
                    && ask_user::validate_response(&pending.request.questions, &response).is_ok()
            })
            .is_some_and(|pending| pending.response_tx.send((request_id, response)).is_ok())
    }

    /// Returns the current question request, including its host-assigned identity.
    #[must_use]
    pub fn question_epoch(&self) -> u64 {
        self.question_epoch.load(Ordering::SeqCst)
    }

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
        *self.status_update.lock() = Some(snapshot);
    }

    /// Returns the status snapshot.
    #[must_use]
    pub fn get_status_update(&self) -> Option<status_update::StatusSnapshot> {
        self.status_update.lock().clone()
    }

    /// Clears the status snapshot.
    pub fn clear_status_update(&self) {
        *self.status_update.lock() = None;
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

    /// How this agent's last observation of `path` compares with content
    /// whose fingerprint is `content_fingerprint`.
    pub(crate) fn observed_file_content(
        &self,
        path: &Path,
        content_fingerprint: &str,
    ) -> file_context::ObservedContent {
        self.file_context.observed(path, content_fingerprint)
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

    /// Clears shell state and terminates any remaining processes. Supervisors
    /// still running are stopped; use [`Self::settle_shell`] to await them.
    pub fn clear_shell_state(&self) {
        drop(self.reset_shell_state());
    }

    /// Terminates retained processes, clears shell state and awaits every
    /// launch's supervisor, so nothing a launch owns outlives settlement.
    pub async fn settle_shell(&self) {
        self.terminate_shell_processes().await;
        for supervisor in self.reset_shell_state() {
            // Stopped supervisors end at their next await point.
            let _ = supervisor.await;
        }
    }

    fn reset_shell_state(&self) -> Vec<tokio::task::JoinHandle<()>> {
        let mut shell_state = self.shell_state.lock();
        // The clear takes a sequence of its own: every command launched before
        // it is older, so a late completion can no longer persist its state.
        let fence = self
            .shell_execution_sequence
            .fetch_add(1, Ordering::AcqRel)
            .saturating_add(1);
        self.shell_state_sequence.store(fence, Ordering::Release);
        *shell_state = ShellState::default();
        drop(shell_state);
        self.clear_retained_terminals()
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
    fn a_clear_rejects_late_state_from_earlier_launches() {
        let state = ToolRuntimeState::new();
        let state_at = |cwd: &str| ShellState {
            cwd: Some(PathBuf::from(cwd)),
            ..ShellState::default()
        };
        let (earlier, _) = state.begin_shell_execution();
        let (last, _) = state.begin_shell_execution();
        state.clear_shell_state();
        assert!(!state.persist_shell_state_if_latest(last, state_at("/stale")));
        assert!(!state.persist_shell_state_if_latest(earlier, state_at("/stale")));
        assert_eq!(state.shell_state_snapshot().cwd, None);

        let (next, snapshot) = state.begin_shell_execution();
        assert_eq!(snapshot.cwd, None);
        assert!(state.persist_shell_state_if_latest(next, state_at("/next")));
        assert_eq!(state.shell_state_snapshot().cwd, state_at("/next").cwd);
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
            state.record_workspace_mutation("write_file", ["src/new.rs".to_string()]),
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
