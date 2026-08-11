//! Session-scoped subagent execution and lifecycle state.

use std::{
    collections::{BTreeSet, HashMap, VecDeque},
    future::Future,
    num::NonZeroU64,
    pin::Pin,
    sync::{Arc, Mutex, RwLock},
    time::Duration,
};

use cersei_agent::{
    Agent, ExecutionBudgetSource, ExecutionWindow, PromptCommandSubagentCompletion, RunEvent,
    RunInput, RunSkill, SessionEvent, SubagentRunStatus,
};
use cersei_types::{ModeCandidates, StopReason, SubagentRunPresentation, TaskIntent};
use tokio::{
    sync::{mpsc, oneshot, watch},
    time::Instant,
};
use tokio_util::sync::CancellationToken;

use crate::llm::connection::Connection;

/// Default number of subagents that may run concurrently.
pub(crate) const DEFAULT_MAX_CONCURRENT: usize = 4;

/// Default autonomous child allocation: 30 minutes for substantial implementation work.
pub(crate) const DEFAULT_TIMEOUT_SECONDS: u64 = 30 * 60;

/// Minimum ordinary-work time retained after a child deadline for parent integration.
pub(crate) const PARENT_INTEGRATION_RESERVE: Duration = Duration::from_secs(10);

/// Maximum completion preview retained in an automatic parent turn.
pub(crate) const COMPLETION_PREVIEW_CHARS: usize = 4_000;
/// Maximum completions coalesced into one automatic parent turn.
///
/// Four matches the default concurrency while bounding one hidden follow-up to
/// at most 16,000 preview characters plus structured metadata.
pub(crate) const COMPLETION_FOLLOW_UP_MAX_ITEMS: usize = 4;
const CHANGED_FILE_LIMIT: usize = 32;
const COMPLETION_CHANGED_FILE_LIMIT: usize = 8;
const FAILED_OUTPUT_PREVIEW_CHARS: usize = 1_000;

/// Absolute child budget derived from a trusted ceiling and the parent invocation.

#[derive(Debug, Clone)]
pub(crate) struct SubagentAllocation {
    window: ExecutionWindow,
}

impl SubagentAllocation {
    pub(crate) fn new(
        trusted_ceiling: NonZeroU64,
        parent_deadline: Option<cersei_tools::InvocationDeadline>,
    ) -> Result<Self, String> {
        let requested = Duration::from_secs(trusted_ceiling.get());
        let granted = if let Some(parent_deadline) = parent_deadline {
            let available = parent_deadline.remaining();
            if available <= PARENT_INTEGRATION_RESERVE {
                return Err(
                    "Not enough parent execution time remains to launch a useful subagent"
                        .to_string(),
                );
            }
            requested.min(available.saturating_sub(PARENT_INTEGRATION_RESERVE))
        } else {
            requested
        };
        Ok(Self {
            window: ExecutionWindow::new(granted, ExecutionBudgetSource::SubagentAllocation),
        })
    }

    pub(crate) fn window(&self) -> &ExecutionWindow {
        &self.window
    }

    pub(crate) const fn timeout(&self) -> Duration {
        self.window.total()
    }
}

type AgentFuture = Pin<Box<dyn Future<Output = Result<Arc<Agent>, String>> + Send>>;
type AgentBuilder = dyn Fn(SubagentBuildRequest) -> AgentFuture + Send + Sync;
type LaunchResolver = dyn Fn(SubagentRequest) -> Result<SubagentLaunch, String> + Send + Sync;
type CompletionSink = dyn Fn(SubagentCompletion) + Send + Sync;

/// Model-facing request before catalog and model resolution.
#[derive(Debug, Clone)]
pub(crate) struct SubagentRequest {
    pub agent: String,
    pub task: String,
    pub description: String,
    pub run_in_background: bool,
    pub parent_invocation_deadline: Option<cersei_tools::InvocationDeadline>,
    pub parent_tool_call_id: Option<String>,
    pub plan_mode: bool,
}

/// Fully resolved inputs required to construct one fresh-conversation child agent.
#[derive(Debug, Clone)]
pub(crate) struct SubagentLaunch {
    pub agent: String,
    pub task: String,
    pub description: String,
    pub role_prompt: String,
    pub mode_selection: ModeCandidates,
    pub connection: Connection,
    pub effective_tools: Vec<String>,
    pub mcp_servers: super::definition::McpServerScope,
    pub preloaded_skills: Vec<RunSkill>,
    pub reasoning_level: Option<String>,
    pub allocation: SubagentAllocation,
    pub run_in_background: bool,
    pub parent_tool_call_id: Option<String>,
}

/// Stable run identity paired with the resolved child launch inputs.
#[derive(Debug, Clone)]
pub(crate) struct SubagentBuildRequest {
    pub run_id: String,
    pub launch: SubagentLaunch,
}

/// Stable lifecycle status for a subagent run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SubagentStatus {
    Queued,
    Running,
    Completed,
    Failed,
    Deadline,
    Stopped,
}

impl SubagentStatus {
    pub(crate) const fn is_terminal(self) -> bool {
        matches!(
            self,
            Self::Completed | Self::Failed | Self::Deadline | Self::Stopped
        )
    }

    pub(crate) const fn label(self) -> &'static str {
        match self {
            Self::Queued => "queued",
            Self::Running => "running",
            Self::Completed => "completed",
            Self::Failed => "failed",
            Self::Deadline => "deadline",
            Self::Stopped => "stopped",
        }
    }
}

/// Immutable state used by tools and the TUI.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct SubagentSnapshot {
    pub id: String,
    pub agent: String,
    pub description: String,
    pub status: SubagentStatus,
    pub background: bool,
    pub parent_tool_call_id: Option<String>,
    pub turns: u32,
    pub timeout: Duration,
    pub remaining: Duration,
    pub phase: String,
    pub tool_uses: u32,
    pub tokens: u64,
    pub context_percent: f64,
    pub compactions: u32,
    pub elapsed: Duration,
    pub activity: String,
}

impl SubagentSnapshot {
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "the finite context percentage is rounded and clamped to the u8 range"
    )]
    pub(crate) fn presentation(&self) -> SubagentRunPresentation {
        SubagentRunPresentation {
            agent_id: self.id.clone(),
            agent: self.agent.clone(),
            description: self.description.clone(),
            status: self.status.into(),
            background: self.background,
            turns: self.turns,
            timeout_ms: u64::try_from(self.timeout.as_millis()).unwrap_or(u64::MAX),
            remaining_ms: u64::try_from(self.remaining.as_millis()).unwrap_or(u64::MAX),
            phase: self.phase.clone(),
            tool_uses: self.tool_uses,
            tokens: self.tokens,
            context_percent: (self.tokens > 0)
                .then(|| self.context_percent.round().clamp(0.0, 100.0) as u8),
            compactions: self.compactions,
            elapsed_ms: u64::try_from(self.elapsed.as_millis()).unwrap_or(u64::MAX),
        }
    }
}

/// Terminal output retained for the lifetime of the parent session.
#[derive(Debug, Clone)]
pub(crate) struct SubagentOutcome {
    pub snapshot: SubagentSnapshot,
    pub result: Option<String>,
    pub error: Option<String>,
    pub changed_files: Vec<String>,
}

/// Completion signal delivered to the parent application.
#[derive(Debug, Clone)]
pub(crate) struct SubagentCompletion {
    pub session_id: String,
    pub run_id: String,
}

/// Catalog row exposed to prompt and management UI surfaces.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SubagentType {
    pub name: String,
    pub description: String,
    pub plan_eligible: bool,
    pub built_in: bool,
    pub source: Option<String>,
    pub effective_tools: Vec<String>,
    pub warning: Option<String>,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SubagentRunScope {
    All,
    Background,
}

impl SubagentRunScope {
    const fn includes(self, background: bool) -> bool {
        match self {
            Self::All => true,
            Self::Background => background,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct SubagentLiveQuery {
    snapshot_scope: SubagentRunScope,
    snapshot_terminal_retention: Duration,
    presence: Option<(SubagentRunScope, Duration, Duration)>,
}

impl SubagentLiveQuery {
    pub(crate) const fn snapshots(
        snapshot_scope: SubagentRunScope,
        snapshot_terminal_retention: Duration,
    ) -> Self {
        Self {
            snapshot_scope,
            snapshot_terminal_retention,
            presence: None,
        }
    }

    pub(crate) const fn with_presence(
        mut self,
        scope: SubagentRunScope,
        terminal_retention: Duration,
        animation_retention: Duration,
    ) -> Self {
        self.presence = Some((scope, terminal_retention, animation_retention));
        self
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct SubagentLivePresence {
    pub(crate) visible: bool,
    pub(crate) animating: bool,
}

#[derive(Debug, Clone, Default)]
pub(crate) struct SubagentLiveSnapshots {
    pub(crate) snapshots: Vec<SubagentSnapshot>,
    pub(crate) presence: SubagentLivePresence,
}

/// Session-owned collection of queued, active, and completed subagents.
#[derive(Clone)]
pub(crate) struct SubagentRuns {
    inner: Arc<SubagentRunsInner>,
}

impl std::fmt::Debug for SubagentRuns {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("SubagentRuns")
            .finish_non_exhaustive()
    }
}

struct SubagentRunsInner {
    state: Mutex<RunsState>,
    builder: RwLock<Option<Arc<AgentBuilder>>>,
    resolver: RwLock<Option<Arc<LaunchResolver>>>,
    types: RwLock<Vec<SubagentType>>,
    catalog_warnings: RwLock<Vec<String>>,
    completion_sink: Arc<CompletionSink>,
}

struct RunsState {
    session_id: String,
    generation: u64,
    next_ordinal: u64,
    max_concurrent: usize,
    running: usize,
    queued: VecDeque<String>,
    pending_completions: BTreeSet<String>,
    records: HashMap<String, RunRecord>,
}

struct RunRecord {
    snapshot: StoredSnapshot,
    result: Option<String>,
    error: Option<String>,
    changed_files: BTreeSet<String>,
    changes: watch::Sender<()>,
    commands: mpsc::UnboundedSender<RunCommand>,
    cancel: CancellationToken,
    start: Option<oneshot::Sender<()>>,
}

struct StoredSnapshot {
    ordinal: u64,
    id: String,
    agent: String,
    description: String,
    status: SubagentStatus,
    background: bool,
    parent_tool_call_id: Option<String>,
    turns: u32,
    allocation: SubagentAllocation,
    remaining_after: Option<Duration>,
    phase: String,
    tool_uses: u32,
    tokens: u64,
    context_percent: f64,
    compactions: u32,
    queued_at: Instant,
    started_at: Option<Instant>,
    finished_after: Option<Duration>,

    finished_at: Option<Instant>,
    activity: String,
}

enum RunCommand {
    Steer(String),
}

struct RunExecution {
    session_id: String,
    generation: u64,
    run_id: String,
    launch: SubagentLaunch,
    builder: Arc<AgentBuilder>,
    commands: mpsc::UnboundedReceiver<RunCommand>,
    cancel: CancellationToken,
    start: oneshot::Receiver<()>,
}

struct WaitRegistration {
    outcome: Option<SubagentOutcome>,
    changes: watch::Receiver<()>,
}

impl SubagentRuns {
    pub(crate) fn new(
        session_id: impl Into<String>,
        max_concurrent: usize,
        completion_sink: impl Fn(SubagentCompletion) + Send + Sync + 'static,
    ) -> Self {
        Self {
            inner: Arc::new(SubagentRunsInner {
                state: Mutex::new(RunsState {
                    session_id: session_id.into(),
                    generation: 0,
                    next_ordinal: 0,
                    max_concurrent: max_concurrent.max(1),
                    running: 0,
                    queued: VecDeque::new(),
                    pending_completions: BTreeSet::new(),
                    records: HashMap::new(),
                }),
                builder: RwLock::new(None),
                resolver: RwLock::new(None),
                types: RwLock::new(Vec::new()),
                catalog_warnings: RwLock::new(Vec::new()),
                completion_sink: Arc::new(completion_sink),
            }),
        }
    }

    pub(crate) fn set_builder<F, Fut>(&self, builder: F)
    where
        F: Fn(SubagentBuildRequest) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<Arc<Agent>, String>> + Send + 'static,
    {
        let builder = move |launch| -> AgentFuture { Box::pin(builder(launch)) };
        *self
            .inner
            .builder
            .write()
            .expect("subagent builder lock poisoned") = Some(Arc::new(builder));
    }

    pub(crate) fn set_resolver(
        &self,
        resolver: impl Fn(SubagentRequest) -> Result<SubagentLaunch, String> + Send + Sync + 'static,
    ) {
        *self
            .inner
            .resolver
            .write()
            .expect("subagent resolver lock poisoned") = Some(Arc::new(resolver));
    }

    pub(crate) fn set_types(&self, types: Vec<SubagentType>) {
        *self
            .inner
            .types
            .write()
            .expect("subagent types lock poisoned") = types;
    }

    pub(crate) fn types(&self) -> Vec<SubagentType> {
        self.inner
            .types
            .read()
            .expect("subagent types lock poisoned")
            .clone()
    }

    pub(crate) fn set_catalog_warnings(&self, warnings: Vec<String>) {
        *self
            .inner
            .catalog_warnings
            .write()
            .expect("subagent catalog warnings lock poisoned") = warnings;
    }

    pub(crate) fn catalog_warnings(&self) -> Vec<String> {
        self.inner
            .catalog_warnings
            .read()
            .expect("subagent catalog warnings lock poisoned")
            .clone()
    }

    pub(crate) fn set_max_concurrent(&self, max_concurrent: usize) -> Result<(), String> {
        if max_concurrent == 0 {
            return Err("Subagent concurrency must be greater than zero".to_string());
        }

        let completions = {
            let mut state = self
                .inner
                .state
                .lock()
                .expect("subagent state lock poisoned");
            state.max_concurrent = max_concurrent;
            state.admit_queued()
        };
        self.notify_completions(completions);
        Ok(())
    }

    pub(crate) fn launch_request(&self, request: SubagentRequest) -> Result<String, String> {
        let resolver = self
            .inner
            .resolver
            .read()
            .expect("subagent resolver lock poisoned")
            .clone()
            .ok_or_else(|| "No subagent catalog is connected".to_string())?;
        self.launch(resolver(request)?)
    }

    pub(crate) fn reset(&self, session_id: impl Into<String>) {
        let mut state = self
            .inner
            .state
            .lock()
            .expect("subagent state lock poisoned");
        for record in state.records.values() {
            record.cancel.cancel();
        }
        state.records.clear();
        state.queued.clear();
        state.pending_completions.clear();
        state.running = 0;
        state.next_ordinal = 0;
        state.session_id = session_id.into();
        state.generation = state.generation.saturating_add(1);
        drop(state);
        self.inner
            .types
            .write()
            .expect("subagent types lock poisoned")
            .clear();
        self.inner
            .catalog_warnings
            .write()
            .expect("subagent catalog warnings lock poisoned")
            .clear();
        *self
            .inner
            .resolver
            .write()
            .expect("subagent resolver lock poisoned") = None;
        *self
            .inner
            .builder
            .write()
            .expect("subagent builder lock poisoned") = None;
    }

    pub(crate) fn launch(&self, launch: SubagentLaunch) -> Result<String, String> {
        let builder = self
            .inner
            .builder
            .read()
            .expect("subagent builder lock poisoned")
            .clone()
            .ok_or_else(|| "No subagent runtime is connected".to_string())?;
        let run_id = format!("agent-{}", cersei_memory::new_session_id());
        let (commands, command_rx) = mpsc::unbounded_channel();
        let (start_tx, start_rx) = oneshot::channel();
        let cancel = CancellationToken::new();
        let (changes, _changes_rx) = watch::channel(());
        let (session_id, generation, completions) = {
            let mut state = self
                .inner
                .state
                .lock()
                .expect("subagent state lock poisoned");
            let session_id = state.session_id.clone();
            let generation = state.generation;
            let ordinal = state.next_ordinal;
            state.next_ordinal = state.next_ordinal.saturating_add(1);
            state.records.insert(
                run_id.clone(),
                RunRecord {
                    snapshot: StoredSnapshot {
                        ordinal,
                        id: run_id.clone(),
                        agent: launch.agent.clone(),
                        description: launch.description.clone(),
                        status: SubagentStatus::Queued,
                        background: launch.run_in_background,
                        parent_tool_call_id: launch.parent_tool_call_id.clone(),
                        turns: 0,
                        allocation: launch.allocation.clone(),
                        remaining_after: None,
                        phase: "queued".to_string(),
                        tool_uses: 0,
                        tokens: 0,
                        context_percent: 0.0,
                        compactions: 0,
                        queued_at: Instant::now(),
                        started_at: None,
                        finished_after: None,

                        finished_at: None,
                        activity: "queued".to_string(),
                    },
                    result: None,
                    error: None,
                    changed_files: BTreeSet::new(),
                    changes,
                    commands,
                    cancel: cancel.clone(),
                    start: Some(start_tx),
                },
            );
            state.queued.push_back(run_id.clone());
            let completions = state.admit_queued();
            (session_id, generation, completions)
        };
        self.notify_completions(completions);

        let runs = self.clone();
        let task_run_id = run_id.clone();
        tokio::spawn(async move {
            runs.run_one(RunExecution {
                session_id,
                generation,
                run_id: task_run_id,
                launch,
                builder,
                commands: command_rx,
                cancel,
                start: start_rx,
            })
            .await;
        });
        Ok(run_id)
    }

    pub(crate) async fn wait(&self, run_id: &str) -> Result<SubagentOutcome, String> {
        loop {
            let mut registration = self.register_wait(run_id)?;
            if let Some(outcome) = registration.outcome {
                return Ok(outcome);
            }
            let _changed = registration.changes.changed().await;
        }
    }

    fn register_wait(&self, run_id: &str) -> Result<WaitRegistration, String> {
        let state = self
            .inner
            .state
            .lock()
            .expect("subagent state lock poisoned");
        let record = state
            .records
            .get(run_id)
            .ok_or_else(|| format!("Unknown subagent '{run_id}'"))?;
        Ok(WaitRegistration {
            outcome: record
                .snapshot
                .status
                .is_terminal()
                .then(|| record.outcome()),
            changes: record.changes.subscribe(),
        })
    }

    pub(crate) fn outcome(&self, run_id: &str) -> Result<Option<SubagentOutcome>, String> {
        let state = self
            .inner
            .state
            .lock()
            .expect("subagent state lock poisoned");
        let record = state
            .records
            .get(run_id)
            .ok_or_else(|| format!("Unknown subagent '{run_id}'"))?;
        Ok(record
            .snapshot
            .status
            .is_terminal()
            .then(|| record.outcome()))
    }

    pub(crate) fn snapshot(&self, run_id: &str) -> Option<SubagentSnapshot> {
        self.inner
            .state
            .lock()
            .expect("subagent state lock poisoned")
            .records
            .get(run_id)
            .map(|record| record.snapshot.snapshot())
    }

    pub(crate) fn steer(&self, run_id: &str, message: impl Into<String>) -> Result<(), String> {
        let message = message.into();
        if message.trim().is_empty() {
            return Err("Subagent guidance must not be empty".to_string());
        }
        let state = self
            .inner
            .state
            .lock()
            .expect("subagent state lock poisoned");
        let record = state
            .records
            .get(run_id)
            .ok_or_else(|| format!("Unknown subagent '{run_id}'"))?;
        if record.snapshot.status != SubagentStatus::Running {
            return Err(format!("Subagent '{run_id}' is not running"));
        }
        if record.snapshot.allocation.window().remaining().is_zero() {
            return Err(format!(
                "Subagent '{run_id}' has exhausted its execution timeout"
            ));
        }
        record
            .commands
            .send(RunCommand::Steer(message))
            .map_err(|_| format!("Subagent '{run_id}' is no longer accepting messages"))
    }

    pub(crate) fn stop(&self, run_id: &str) -> Result<(), String> {
        let state = self
            .inner
            .state
            .lock()
            .expect("subagent state lock poisoned");
        let record = state
            .records
            .get(run_id)
            .ok_or_else(|| format!("Unknown subagent '{run_id}'"))?;
        if record.snapshot.status.is_terminal() {
            return Ok(());
        }
        record.cancel.cancel();
        Ok(())
    }

    /// Stops every queued or running child while retaining its lifecycle record.
    pub(crate) fn stop_all(&self) -> usize {
        let state = self
            .inner
            .state
            .lock()
            .expect("subagent state lock poisoned");
        let mut stopped = 0;
        for record in state.records.values() {
            if !record.snapshot.status.is_terminal() {
                record.cancel.cancel();
                stopped += 1;
            }
        }
        stopped
    }

    pub(crate) fn query_live(&self, query: SubagentLiveQuery) -> SubagentLiveSnapshots {
        let state = self
            .inner
            .state
            .lock()
            .expect("subagent state lock poisoned");
        let now = Instant::now();
        let mut result = SubagentLiveSnapshots::default();
        let mut snapshots = Vec::new();
        for record in state.records.values() {
            let is_terminal = record.snapshot.status.is_terminal();
            let age = record
                .snapshot
                .finished_at
                .map(|finished_at| now.saturating_duration_since(finished_at));
            if query.snapshot_scope.includes(record.snapshot.background)
                && (!is_terminal || age.is_some_and(|age| age < query.snapshot_terminal_retention))
            {
                snapshots.push((record.snapshot.ordinal, record.snapshot.snapshot()));
            }
            if let Some((scope, terminal_retention, animation_retention)) = query.presence
                && scope.includes(record.snapshot.background)
            {
                result.presence.visible |=
                    !is_terminal || age.is_some_and(|age| age < terminal_retention);
                result.presence.animating |=
                    !is_terminal || age.is_some_and(|age| age < animation_retention);
            }
        }
        snapshots.sort_by_key(|(ordinal, _)| *ordinal);
        result.snapshots = snapshots
            .into_iter()
            .map(|(_, snapshot)| snapshot)
            .collect();
        result
    }

    pub(crate) fn snapshots(&self) -> Vec<SubagentSnapshot> {
        let state = self
            .inner
            .state
            .lock()
            .expect("subagent state lock poisoned");
        let mut snapshots = state
            .records
            .values()
            .map(|record| {
                (
                    status_rank(record.snapshot.status),
                    record.snapshot.ordinal,
                    record.snapshot.snapshot(),
                )
            })
            .collect::<Vec<_>>();
        snapshots.sort_by_key(|(status, ordinal, _)| (*status, *ordinal));
        snapshots
            .into_iter()
            .map(|(_, _, snapshot)| snapshot)
            .collect()
    }

    pub(crate) fn active_background_presentations(&self) -> Vec<SubagentRunPresentation> {
        self.snapshots()
            .into_iter()
            .filter(|snapshot| {
                snapshot.background
                    && matches!(
                        snapshot.status,
                        SubagentStatus::Queued | SubagentStatus::Running
                    )
            })
            .map(|snapshot| snapshot.presentation())
            .collect()
    }

    pub(crate) fn has_background_work(&self) -> bool {
        let state = self
            .inner
            .state
            .lock()
            .expect("subagent state lock poisoned");
        !state.pending_completions.is_empty()
            || state.records.values().any(|record| {
                record.snapshot.background
                    && matches!(
                        record.snapshot.status,
                        SubagentStatus::Queued | SubagentStatus::Running
                    )
            })
    }

    pub(crate) fn has_active_work(&self) -> bool {
        let state = self
            .inner
            .state
            .lock()
            .expect("subagent state lock poisoned");
        state.records.values().any(|record| {
            matches!(
                record.snapshot.status,
                SubagentStatus::Queued | SubagentStatus::Running
            )
        })
    }

    /// Claims a pending background completion for exactly one parent delivery path.
    pub(crate) fn claim_completion(&self, run_id: &str) -> bool {
        self.inner
            .state
            .lock()
            .expect("subagent state lock poisoned")
            .pending_completions
            .remove(run_id)
    }

    pub(crate) fn completion_is_pending(&self, run_id: &str) -> bool {
        self.inner
            .state
            .lock()
            .expect("subagent state lock poisoned")
            .pending_completions
            .contains(run_id)
    }

    #[cfg(test)]
    pub(crate) fn age_terminal_snapshots_for_test(&self, age: Duration) {
        let now = Instant::now();
        let finished_at = now.checked_sub(age).unwrap_or(now);
        for record in self
            .inner
            .state
            .lock()
            .expect("subagent state lock poisoned")
            .records
            .values_mut()
            .filter(|record| record.snapshot.status.is_terminal())
        {
            record.snapshot.finished_at = Some(finished_at);
        }
    }

    #[cfg(test)]
    pub(crate) fn insert_snapshot_for_test(&self, snapshot: SubagentSnapshot) {
        let (commands, _receiver) = mpsc::unbounded_channel();
        let (changes, _changes_rx) = watch::channel(());
        let now = Instant::now();
        let queued_at = now.checked_sub(snapshot.elapsed).unwrap_or(now);
        let mut state = self
            .inner
            .state
            .lock()
            .expect("subagent state lock poisoned");
        let ordinal = state.next_ordinal;
        state.next_ordinal = state.next_ordinal.saturating_add(1);
        let pending_completion = snapshot.background && snapshot.status.is_terminal();
        let run_id = snapshot.id.clone();
        state.records.insert(
            snapshot.id.clone(),
            RunRecord {
                snapshot: StoredSnapshot {
                    ordinal,
                    id: snapshot.id,
                    agent: snapshot.agent,
                    description: snapshot.description,
                    status: snapshot.status,
                    background: snapshot.background,
                    parent_tool_call_id: snapshot.parent_tool_call_id,
                    turns: snapshot.turns,
                    allocation: SubagentAllocation::new(
                        NonZeroU64::new(snapshot.timeout.as_secs().max(1))
                            .expect("test snapshot timeout is positive"),
                        None,
                    )
                    .expect("test snapshot allocation should succeed"),
                    remaining_after: Some(snapshot.remaining),
                    phase: snapshot.phase,
                    tool_uses: snapshot.tool_uses,
                    tokens: snapshot.tokens,
                    context_percent: snapshot.context_percent,
                    compactions: snapshot.compactions,
                    queued_at,
                    started_at: Some(queued_at),
                    finished_after: snapshot.status.is_terminal().then_some(snapshot.elapsed),

                    finished_at: snapshot.status.is_terminal().then(Instant::now),
                    activity: snapshot.activity,
                },
                result: None,
                error: None,
                changed_files: BTreeSet::new(),
                changes,
                commands,
                cancel: CancellationToken::new(),
                start: None,
            },
        );
        if pending_completion {
            state.pending_completions.insert(run_id);
        }
    }

    #[cfg(test)]
    pub(crate) fn set_outcome_for_test(
        &self,
        run_id: &str,
        result: Option<String>,
        error: Option<String>,
    ) {
        let mut state = self
            .inner
            .state
            .lock()
            .expect("subagent state lock poisoned");
        let record = state
            .records
            .get_mut(run_id)
            .expect("test subagent record should exist");
        record.result = result;
        record.error = error;
    }

    async fn run_one(&self, execution: RunExecution) {
        let RunExecution {
            session_id,
            generation,
            run_id,
            launch,
            builder,
            mut commands,
            cancel,
            start,
        } = execution;
        let deadline = launch.allocation.window().deadline();
        let admitted = tokio::select! {
            biased;
            () = tokio::time::sleep_until(deadline) => false,
            result = start => result.is_ok(),
            () = cancel.cancelled() => false,
        };
        if !admitted {
            if launch.allocation.window().remaining().is_zero() {
                self.finish_expired(
                    generation,
                    &run_id,
                    launch.run_in_background,
                    &session_id,
                    "while queued",
                );
            } else {
                self.finish_stopped(generation, &run_id, launch.run_in_background, &session_id);
            }
            return;
        }

        let agent = tokio::select! {
            biased;
            () = tokio::time::sleep_until(deadline) => {
                self.finish_expired(
                    generation,
                    &run_id,
                    launch.run_in_background,
                    &session_id,
                    "while building",
                );
                return;
            }
            result = builder(SubagentBuildRequest {
                run_id: run_id.clone(),
                launch: launch.clone(),
            }) => result,
            () = cancel.cancelled() => {
                self.finish_stopped(
                    generation,
                    &run_id,
                    launch.run_in_background,
                    &session_id,
                );
                return;
            }
        };
        let agent = match agent {
            Ok(agent) => agent,
            Err(error) => {
                self.finish_failed(
                    generation,
                    &run_id,
                    error,
                    launch.run_in_background,
                    &session_id,
                );
                return;
            }
        };

        let result = self
            .drive_agent(generation, &run_id, &agent, &launch, &mut commands, &cancel)
            .await;
        let mut cleanup_failure = None;
        for attempt in 1..=2 {
            let cleanup = agent
                .shutdown_for_host(std::time::Duration::from_secs(5))
                .await;
            match cleanup.cleanup {
                cersei_agent::HostCleanupStatus::Completed => {
                    cleanup_failure = None;
                    break;
                }
                cersei_agent::HostCleanupStatus::TimedOut if attempt < 2 => {
                    tokio::task::yield_now().await;
                }
                cersei_agent::HostCleanupStatus::TimedOut => {
                    cleanup_failure =
                        Some("Subagent runtime cleanup exceeded two bounded attempts".to_string());
                }
                cersei_agent::HostCleanupStatus::Failed(error) => {
                    cleanup_failure = Some(format!(
                        "Subagent runtime cleanup failed after attempt {attempt}: {error}"
                    ));
                }
            }
        }
        let result = cleanup_failure.map_or(result, DriveResult::Failed);
        self.finish_run(generation, &run_id, result, &launch, &session_id);
    }

    fn finish_run(
        &self,
        generation: u64,
        run_id: &str,
        result: DriveResult,
        launch: &SubagentLaunch,
        session_id: &str,
    ) {
        match result {
            DriveResult::Completed(output) => {
                self.finish_completed(
                    generation,
                    run_id,
                    output,
                    launch.run_in_background,
                    session_id,
                );
            }
            DriveResult::Failed(error) => {
                self.finish_failed(
                    generation,
                    run_id,
                    error,
                    launch.run_in_background,
                    session_id,
                );
            }
            DriveResult::Deadline(error) => {
                self.finish_deadline(
                    generation,
                    run_id,
                    error,
                    launch.run_in_background,
                    session_id,
                );
            }
            DriveResult::Stopped => {
                self.finish_stopped(generation, run_id, launch.run_in_background, session_id);
            }
        }
    }

    async fn drive_agent(
        &self,
        generation: u64,
        run_id: &str,
        agent: &Arc<Agent>,
        launch: &SubagentLaunch,
        commands: &mut mpsc::UnboundedReceiver<RunCommand>,
        cancel: &CancellationToken,
    ) -> DriveResult {
        let task_intent = launch
            .mode_selection
            .single_mode()
            .map_or(TaskIntent::CodeTask, |mode| TaskIntent::Mode { mode });
        let input = RunInput::new(&launch.task)
            .with_task_intent(task_intent)
            .with_skills(launch.preloaded_skills.iter().cloned())
            .with_execution_window(launch.allocation.window().clone());
        let mut stream = agent.run_stream(input);
        let deadline = launch.allocation.window().deadline();
        loop {
            tokio::select! {
                biased;
                () = cancel.cancelled() => {
                    stream.cancel();
                    return DriveResult::Stopped;
                }
                () = tokio::time::sleep_until(deadline) => {
                    stream.cancel();
                    return DriveResult::Deadline(
                        "Subagent execution allocation reached its deadline".to_string(),
                    );
                }
                command = commands.recv() => {
                    if let Some(RunCommand::Steer(message)) = command
                        && stream.steer(message)
                    {
                        self.update(generation, run_id, |record| {
                            record.snapshot.activity = "guidance queued".to_string();
                        });
                    }
                }
                event = stream.next() => {
                    let Some(event) = event else {
                        return DriveResult::Failed("Subagent stream ended without a result".to_string());
                    };
                    self.observe_event(generation, run_id, &event);
                    match event {
                        SessionEvent::Run(RunEvent::Complete(output)) => {
                            if output.stop_reason == StopReason::EndTurn {
                                let result = output.message.display_text();
                                if result.trim().is_empty() {
                                    return DriveResult::Failed(
                                        "Subagent returned an empty final answer".to_string(),
                                    );
                                }
                                if contains_textual_tool_call(&result) {
                                    return DriveResult::Failed(
                                        "Subagent returned textual tool-call markup instead of a final answer"
                                            .to_string(),
                                    );
                                }
                                return DriveResult::Completed(result);
                            }
                            if output.stop_reason == StopReason::Deadline {
                                return DriveResult::Deadline(
                                    "Subagent execution allocation reached its deadline".to_string(),
                                );
                            }

                            let partial = output.message.display_text();
                            let partial = if partial.trim().is_empty()
                                || contains_textual_tool_call(&partial)
                            {
                                String::new()
                            } else {
                                let partial = cersei_types::text::truncate_end_with_marker(
                                    &partial,
                                    FAILED_OUTPUT_PREVIEW_CHARS,
                                    "\n[partial output truncated]",
                                );
                                format!("\nPartial output:\n{partial}")
                            };
                            return DriveResult::Failed(format!(
                                "Subagent ended with {} before returning a final result.{partial}",
                                stop_reason_label(&output.stop_reason)
                            ));
                        }
                        SessionEvent::Run(RunEvent::Error(error)) => {
                            return DriveResult::Failed(error);
                        }
                        _ => {}
                    }
                }
            }
        }
    }

    fn observe_event(&self, generation: u64, run_id: &str, event: &SessionEvent) {
        self.update(generation, run_id, |record| match event {
            SessionEvent::Turn(cersei_agent::TurnEvent::Started { .. }) => {
                record.snapshot.turns = record.snapshot.turns.saturating_add(1);
                record.snapshot.activity = "thinking".to_string();
            }
            SessionEvent::Turn(cersei_agent::TurnEvent::ModelRequestStarted { .. }) => {
                record.snapshot.activity = "waiting for model".to_string();
            }
            SessionEvent::Turn(cersei_agent::TurnEvent::ModelResponseStarted { .. }) => {
                record.snapshot.activity = "model responding".to_string();
            }
            SessionEvent::Tool(cersei_agent::ToolEvent::Started {
                input,
                presentation,
                ..
            }) => {
                record.snapshot.tool_uses = record.snapshot.tool_uses.saturating_add(1);
                record.snapshot.activity =
                    presentation.display_kind.active_summary(input).into_owned();
            }
            SessionEvent::Tool(cersei_agent::ToolEvent::Finished(tool))
                if !tool.is_error
                    && matches!(
                        &tool.output_profile,
                        cersei_tools::ToolOutputProfile::FileChange(_)
                    ) =>
            {
                let cersei_tools::ToolOutputProfile::FileChange(profile) = &tool.output_profile
                else {
                    unreachable!()
                };
                for file in &profile.files {
                    if record.changed_files.len() >= CHANGED_FILE_LIMIT
                        && !record.changed_files.contains(&file.path)
                    {
                        break;
                    }
                    record.changed_files.insert(file.path.clone());
                }
            }
            SessionEvent::Tool(cersei_agent::ToolEvent::Progress { text, .. }) => {
                record.snapshot.activity.clone_from(text);
            }
            SessionEvent::Usage(cersei_agent::UsageEvent::Cumulative {
                input_tokens,
                output_tokens,
                reasoning_tokens,
                ..
            }) => {
                record.snapshot.tokens = input_tokens
                    .saturating_add(*output_tokens)
                    .saturating_add(*reasoning_tokens);
            }
            SessionEvent::Context(cersei_agent::ContextEvent::Snapshot(snapshot)) => {
                record.snapshot.context_percent =
                    context_percent(snapshot.usage.used_prompt_tokens, snapshot.context_window);
            }
            SessionEvent::Context(cersei_agent::ContextEvent::Checkpoint(checkpoint)) => {
                if checkpoint.phase == cersei_agent::HistoryCheckpointPhase::Applied {
                    record.snapshot.compactions = record.snapshot.compactions.saturating_add(1);
                }
                record.snapshot.activity = format!("{:?}", checkpoint.phase).to_lowercase();
            }

            SessionEvent::Run(
                RunEvent::ExecutionStarted(snapshot) | RunEvent::ExecutionPhaseChanged(snapshot),
            ) => {
                record.snapshot.phase = format!("{:?}", snapshot.phase).to_lowercase();
                record.snapshot.activity = format!("execution {:?}", snapshot.phase).to_lowercase();
            }
            SessionEvent::Run(RunEvent::ExecutionFinished(summary)) => {
                record.snapshot.remaining_after = summary
                    .budget_limit_ms
                    .map(|limit| Duration::from_millis(limit.saturating_sub(summary.consumed_ms)));
                record.snapshot.phase = format!("{:?}", summary.final_phase).to_lowercase();
                record.snapshot.activity =
                    format!("finished {:?}", summary.terminal_cause).to_lowercase();
            }

            SessionEvent::Run(RunEvent::Status(status)) => {
                record.snapshot.activity.clone_from(status);
            }
            SessionEvent::Run(RunEvent::ModelRetryScheduled(retry)) => {
                record.snapshot.activity =
                    format!("model retry {}/{}", retry.attempt, retry.max_attempts);
            }
            _ => {}
        });
    }

    fn update(&self, generation: u64, run_id: &str, update: impl FnOnce(&mut RunRecord)) -> bool {
        let mut state = self
            .inner
            .state
            .lock()
            .expect("subagent state lock poisoned");
        if state.generation != generation {
            return false;
        }
        let Some(record) = state.records.get_mut(run_id) else {
            return false;
        };
        update(record);
        true
    }

    fn finish_completed(
        &self,
        generation: u64,
        run_id: &str,
        output: String,
        background: bool,
        session_id: &str,
    ) {
        self.finish(generation, run_id, background, session_id, |record| {
            record.snapshot.status = SubagentStatus::Completed;
            record.snapshot.activity = "completed".to_string();
            record.result = Some(output);
        });
    }

    fn finish_failed(
        &self,
        generation: u64,
        run_id: &str,
        error: String,
        background: bool,
        session_id: &str,
    ) {
        self.finish(generation, run_id, background, session_id, |record| {
            record.snapshot.status = SubagentStatus::Failed;
            record.snapshot.activity = "failed".to_string();
            record.error = Some(error);
        });
    }

    fn finish_deadline(
        &self,
        generation: u64,
        run_id: &str,
        error: String,
        background: bool,
        session_id: &str,
    ) {
        self.finish(generation, run_id, background, session_id, |record| {
            record.snapshot.status = SubagentStatus::Deadline;
            if !record.snapshot.activity.contains("deadline") {
                record.snapshot.activity = "deadline".to_string();
            }
            record.error = Some(error);
        });
    }

    fn finish_stopped(&self, generation: u64, run_id: &str, background: bool, session_id: &str) {
        self.finish(generation, run_id, background, session_id, |record| {
            record.snapshot.status = SubagentStatus::Stopped;
            record.snapshot.activity = "stopped".to_string();
        });
    }
    fn finish_expired(
        &self,
        generation: u64,
        run_id: &str,
        background: bool,
        session_id: &str,
        stage: &str,
    ) {
        self.finish(generation, run_id, background, session_id, |record| {
            mark_expired(record, stage);
        });
    }

    fn finish(
        &self,
        generation: u64,
        run_id: &str,
        notify_parent: bool,
        session_id: &str,
        update: impl FnOnce(&mut RunRecord),
    ) {
        let mut state = self
            .inner
            .state
            .lock()
            .expect("subagent state lock poisoned");
        if state.generation != generation {
            return;
        }
        let Some(record) = state.records.get_mut(run_id) else {
            return;
        };
        if record.snapshot.status.is_terminal() {
            return;
        }
        let occupied_slot = record.snapshot.status == SubagentStatus::Running;
        let elapsed = record
            .snapshot
            .started_at
            .unwrap_or(record.snapshot.queued_at)
            .elapsed();
        record.snapshot.remaining_after = Some(record.snapshot.allocation.window().remaining());

        update(record);
        record.snapshot.finished_after = Some(elapsed);

        record.snapshot.finished_at = Some(Instant::now());
        record.start.take();
        record.changes.send_replace(());
        if occupied_slot {
            state.running = state.running.saturating_sub(1);
        }
        if notify_parent {
            state.pending_completions.insert(run_id.to_string());
        }
        state.queued.retain(|queued_id| queued_id != run_id);
        let completions = state.admit_queued();
        drop(state);
        if notify_parent {
            (self.inner.completion_sink)(SubagentCompletion {
                session_id: session_id.to_string(),
                run_id: run_id.to_string(),
            });
        }
        self.notify_completions(completions);
    }

    fn notify_completions(&self, completions: Vec<SubagentCompletion>) {
        for completion in completions {
            (self.inner.completion_sink)(completion);
        }
    }
}

impl RunsState {
    fn admit_queued(&mut self) -> Vec<SubagentCompletion> {
        let mut completions = Vec::new();
        while self.running < self.max_concurrent {
            let Some(run_id) = self.queued.pop_front() else {
                break;
            };
            let Some(record) = self.records.get_mut(&run_id) else {
                continue;
            };
            if record.snapshot.status != SubagentStatus::Queued {
                continue;
            }
            if record.snapshot.allocation.window().remaining().is_zero() {
                mark_expired(record, "while queued");
                record.snapshot.finished_after = Some(record.snapshot.queued_at.elapsed());
                record.snapshot.finished_at = Some(Instant::now());
                record.start.take();
                record.changes.send_replace(());
                if record.snapshot.background && self.pending_completions.insert(run_id.clone()) {
                    completions.push(SubagentCompletion {
                        session_id: self.session_id.clone(),
                        run_id,
                    });
                }
                continue;
            }
            let Some(start) = record.start.take() else {
                continue;
            };
            record.snapshot.status = SubagentStatus::Running;
            record.snapshot.started_at = Some(Instant::now());
            record.snapshot.activity = "starting".to_string();
            self.running = self.running.saturating_add(1);
            let _ = start.send(());
        }
        completions
    }
}

fn mark_expired(record: &mut RunRecord, stage: &str) {
    record.snapshot.status = SubagentStatus::Deadline;
    record.snapshot.remaining_after = Some(Duration::ZERO);
    record.snapshot.activity = format!("deadline expired {stage}");
    record.error = Some(format!("Subagent allocation expired {stage}"));
}

const fn status_rank(status: SubagentStatus) -> u8 {
    match status {
        SubagentStatus::Running => 0,
        SubagentStatus::Queued => 1,
        SubagentStatus::Completed
        | SubagentStatus::Failed
        | SubagentStatus::Deadline
        | SubagentStatus::Stopped => 2,
    }
}

fn context_percent(token_estimate: u64, context_window: u64) -> f64 {
    if context_window == 0 {
        return 0.0;
    }

    let basis_points =
        (u128::from(token_estimate) * 10_000 / u128::from(context_window)).min(10_000);
    let basis_points =
        u16::try_from(basis_points).expect("clamped context basis points fit in u16");
    f64::from(basis_points) / 100.0
}

pub(crate) fn completion_context(
    outcome: &SubagentOutcome,
    preview_chars: usize,
) -> Option<PromptCommandSubagentCompletion> {
    match outcome.snapshot.status {
        SubagentStatus::Completed
        | SubagentStatus::Failed
        | SubagentStatus::Deadline
        | SubagentStatus::Stopped => {}
        SubagentStatus::Queued | SubagentStatus::Running => return None,
    }
    let full = outcome
        .result
        .as_deref()
        .or(outcome.error.as_deref())
        .unwrap_or_default();
    let preview = cersei_types::text::take_chars(full, preview_chars);
    let truncated = preview.chars().count() < full.chars().count();
    let changed_files = outcome
        .changed_files
        .iter()
        .take(COMPLETION_CHANGED_FILE_LIMIT)
        .cloned()
        .collect::<Vec<_>>();
    let omitted_changed_files = outcome
        .changed_files
        .len()
        .saturating_sub(changed_files.len());

    Some(
        PromptCommandSubagentCompletion::from_run(outcome.snapshot.presentation(), preview)
            .with_changed_files(changed_files, omitted_changed_files)
            .with_result_truncated(truncated),
    )
}

impl RunRecord {
    fn outcome(&self) -> SubagentOutcome {
        SubagentOutcome {
            snapshot: self.snapshot.snapshot(),
            result: self.result.clone(),
            error: self.error.clone(),
            changed_files: self.changed_files.iter().cloned().collect(),
        }
    }
}

impl StoredSnapshot {
    fn snapshot(&self) -> SubagentSnapshot {
        let elapsed = display_duration(
            self.finished_after
                .unwrap_or_else(|| self.started_at.unwrap_or(self.queued_at).elapsed()),
        );
        SubagentSnapshot {
            id: self.id.clone(),
            agent: self.agent.clone(),
            description: self.description.clone(),
            status: self.status,
            background: self.background,
            parent_tool_call_id: self.parent_tool_call_id.clone(),
            turns: self.turns,
            timeout: self.allocation.timeout(),
            remaining: display_duration(
                self.remaining_after
                    .unwrap_or_else(|| self.allocation.window().remaining()),
            ),
            phase: self.phase.clone(),
            tool_uses: self.tool_uses,
            tokens: self.tokens,
            context_percent: self.context_percent,
            compactions: self.compactions,
            elapsed,
            activity: self.activity.clone(),
        }
    }
}

fn display_duration(value: Duration) -> Duration {
    let milliseconds = u64::try_from(value.as_millis()).unwrap_or(u64::MAX);
    Duration::from_millis(milliseconds / 100 * 100)
}

impl From<SubagentStatus> for SubagentRunStatus {
    fn from(status: SubagentStatus) -> Self {
        match status {
            SubagentStatus::Queued => Self::Queued,
            SubagentStatus::Running => Self::Running,
            SubagentStatus::Completed => Self::Completed,
            SubagentStatus::Failed => Self::Failed,
            SubagentStatus::Deadline => Self::Deadline,
            SubagentStatus::Stopped => Self::Stopped,
        }
    }
}

enum DriveResult {
    Completed(String),
    Failed(String),
    Deadline(String),
    Stopped,
}

fn contains_textual_tool_call(text: &str) -> bool {
    let text = text.to_ascii_lowercase();
    [
        "]<]minimax[>[",
        "<tool_call",
        "<tool_use",
        "<tool-use",
        "<function_call",
        "<antml:function_calls",
        "<function=",
        "<function ",
        "<invoke",
    ]
    .iter()
    .any(|marker| text.contains(marker))
}

const fn stop_reason_label(reason: &StopReason) -> &'static str {
    match reason {
        StopReason::EndTurn => "end_turn",
        StopReason::MaxTokens => "max_tokens",
        StopReason::ToolUse => "tool_use",
        StopReason::StopSequence => "stop_sequence",
        StopReason::ContentFilter => "content_filter",
        StopReason::Cancelled => "cancelled",
        StopReason::Deadline => "deadline",
        StopReason::Error => "error",
    }
}

#[cfg(test)]
#[path = "runs_tests.rs"]
mod tests;
