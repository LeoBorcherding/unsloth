//! Session-scoped subagent execution and lifecycle state.

use std::{
    collections::{BTreeSet, HashMap, VecDeque},
    future::Future,
    num::NonZeroU64,
    pin::Pin,
    sync::{Arc, Mutex, RwLock},
    time::Duration,
};

use mimir_agent::{
    Agent, ExecutionBudgetSource, ExecutionWindow, PromptCommandSubagentCompletion, RunEvent,
    RunInput, RunSkill, SessionEvent, SubagentRunStatus,
};
use mimir_types::{ModeCandidates, StopReason, SubagentRunPresentation, TaskIntent};
use tokio::{
    sync::{mpsc, oneshot, watch},
    time::Instant,
};
use tokio_util::sync::CancellationToken;

use crate::llm::connection::Connection;

use super::assignment::{
    AssignmentLedger, AttemptHandoff, DelegationOperation, DelegationRelations,
};
/// Default number of subagents that may run concurrently.
pub(crate) const DEFAULT_MAX_CONCURRENT: usize = 4;

const MIN_WARM_AGENTS: usize = 8;
const MAX_WARM_AGENTS: usize = 16;

fn warm_agent_limit(max_concurrent: usize) -> usize {
    max_concurrent
        .saturating_mul(2)
        .clamp(MIN_WARM_AGENTS, MAX_WARM_AGENTS)
}

/// Maximum silence tolerated from an otherwise-unbounded child after admission.
pub(crate) const UNBOUNDED_WATCHDOG_TIMEOUT: Duration = Duration::from_mins(30);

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

fn resolve_execution_window(
    definition_timeout: Option<NonZeroU64>,
    parent_deadline: Option<mimir_tools::InvocationDeadline>,
) -> Result<Option<ExecutionWindow>, String> {
    let now = Instant::now();
    let parent_deadline = parent_deadline.map(mimir_tools::InvocationDeadline::instant);
    if parent_deadline.is_some_and(|deadline| deadline <= now) {
        return Err(
            "Not enough parent execution time remains to launch a useful subagent".to_string(),
        );
    }
    let definition_deadline =
        definition_timeout.map(|seconds| now + Duration::from_secs(seconds.get()));
    let deadline = match (parent_deadline, definition_deadline) {
        (None, None) => return Ok(None),
        (Some(parent), None) => parent,
        (None, Some(definition)) => definition,
        (Some(parent), Some(definition)) => parent.min(definition),
    };
    ExecutionWindow::ending_at(deadline, ExecutionBudgetSource::SubagentAllocation)
        .map(Some)
        .ok_or_else(|| {
            "Not enough parent execution time remains to launch a useful subagent".to_string()
        })
}

type AgentFuture = Pin<Box<dyn Future<Output = Result<Arc<Agent>, String>> + Send>>;
type AgentBuilder = dyn Fn(SubagentBuildRequest) -> AgentFuture + Send + Sync;
type LaunchResolver = dyn Fn(SubagentRequest) -> Result<SubagentLaunch, String> + Send + Sync;

type TypeProjector = dyn Fn() -> Vec<SubagentType> + Send + Sync;
type CompletionSink = dyn Fn(SubagentCompletion) + Send + Sync;

/// Optional model configuration for a fresh launch or replacement.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct SubagentLaunchOverrides {
    pub model: Option<String>,
    pub reasoning_level: Option<crate::session::ThinkingEffort>,
}

/// Model-facing request before catalog and model resolution.
#[derive(Debug, Clone)]
pub(crate) struct SubagentRequest {
    pub agent: String,
    pub launch_overrides: SubagentLaunchOverrides,
    pub attempt: SubagentAttemptRequest,
    pub plan_mode: bool,
}

/// Request-local values supplied atomically for a fresh or continued attempt.
#[derive(Debug, Clone)]
pub(crate) struct SubagentAttemptRequest {
    pub brief: mimir_types::SubagentBrief,
    pub parent_context: mimir_agent::DelegationContextSnapshot,
    pub description: String,

    pub operation: DelegationOperation,
    pub relations: DelegationRelations,
    pub run_in_background: bool,
    pub parent_invocation_deadline: Option<mimir_tools::InvocationDeadline>,
    pub parent_invocation_id: Option<String>,
}

impl SubagentAttemptRequest {
    pub(crate) fn resolve(
        self,
        definition_timeout: Option<NonZeroU64>,
    ) -> Result<SubagentAttemptInput, String> {
        Ok(SubagentAttemptInput {
            brief: self.brief,
            parent_context: self.parent_context,

            operation: self.operation,
            relations: self.relations,
            handoff: None,
            description: self.description,
            execution_window: resolve_execution_window(
                definition_timeout,
                self.parent_invocation_deadline,
            )?,
            run_in_background: self.run_in_background,
            parent_invocation_id: self.parent_invocation_id,
        })
    }
}

/// Request-local values refreshed for every attempt on a retained child.
#[derive(Debug, Clone)]
pub(crate) struct SubagentAttemptInput {
    pub brief: mimir_types::SubagentBrief,
    pub parent_context: mimir_agent::DelegationContextSnapshot,
    pub description: String,

    pub operation: DelegationOperation,
    pub relations: DelegationRelations,
    pub handoff: Option<AttemptHandoff>,
    pub execution_window: Option<ExecutionWindow>,
    pub run_in_background: bool,
    pub parent_invocation_id: Option<String>,
}

/// Fully resolved inputs required to construct one fresh-conversation child agent.
#[derive(Debug, Clone)]
pub(crate) struct SubagentLaunch {
    pub agent: String,
    pub role: Option<mimir_types::SubagentRole>,
    pub _profile: Option<mimir_agent::profiles::PinnedAgentProfile>,

    pub report_sink: Option<mimir_tools::subagent_report::SubagentReportSink>,
    pub attempt: SubagentAttemptInput,

    pub role_context: Option<String>,
    pub working_dir: std::path::PathBuf,
    pub role_prompt: String,
    pub mode_selection: ModeCandidates,
    pub connection: Connection,
    pub effective_tools: Vec<String>,
    pub mcp_servers: super::definition::McpServerScope,
    pub preloaded_skills: Vec<RunSkill>,
    pub reasoning_level: Option<String>,

    pub definition_timeout: Option<NonZeroU64>,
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

    Interrupted,
}

impl SubagentStatus {
    pub(crate) const fn is_terminal(self) -> bool {
        matches!(
            self,
            Self::Completed | Self::Failed | Self::Deadline | Self::Stopped | Self::Interrupted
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

            Self::Interrupted => "interrupted",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum GuidanceNotDeliveredReason {
    AttemptChanged,
    Terminal,
    Finalizing,
}

#[derive(Debug)]
pub(crate) struct GuidanceDelivery {
    pub snapshot: SubagentSnapshot,
    pub not_delivered: Option<GuidanceNotDeliveredReason>,
}

/// Immutable state used by tools and the TUI.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct SubagentSnapshot {
    pub attempt: u32,
    pub id: String,
    pub agent: String,
    pub model: Option<String>,
    pub description: String,
    pub continued: bool,
    pub status: SubagentStatus,
    pub background: bool,
    pub parent_invocation_id: Option<String>,
    pub turns: u32,
    pub timeout: Option<Duration>,
    pub remaining: Option<Duration>,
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
            attempt: Some(self.attempt),
            agent_id: self.id.clone(),
            agent: self.agent.clone(),
            model: self.model.clone(),
            description: self.description.clone(),
            status: self.status.into(),
            continued: self.continued,
            background: self.background,
            turns: self.turns,
            timeout_ms: self
                .timeout
                .map(|timeout| u64::try_from(timeout.as_millis()).unwrap_or(u64::MAX)),
            remaining_ms: self
                .remaining
                .map(|remaining| u64::try_from(remaining.as_millis()).unwrap_or(u64::MAX)),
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
    pub usage: mimir_types::Usage,
    pub result: Option<String>,
    pub error: Option<String>,
    pub changed_files: Vec<String>,
    pub report: Option<mimir_types::SubagentReport>,
}

#[derive(Default)]
struct Admission {
    changed: bool,
    completions: Vec<SubagentCompletion>,
    terminalized: Vec<String>,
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

#[cfg(test)]
#[derive(Clone, Default)]
pub(crate) struct CleanupBarrier {
    pub(crate) entered: CancellationToken,
    pub(crate) release: CancellationToken,
}

#[cfg(test)]
pub(crate) struct MemoryOwnershipProbe {
    inner: std::sync::Weak<SubagentRunsInner>,
}

#[cfg(test)]
impl MemoryOwnershipProbe {
    pub(crate) fn is_reclaimed(&self) -> bool {
        self.inner.upgrade().is_none()
    }
}

struct SubagentRunsInner {
    state: Mutex<RunsState>,
    #[cfg(test)]
    cleanup_barrier: Mutex<Option<CleanupBarrier>>,
    changes: watch::Sender<()>,
    builder: RwLock<Option<Arc<AgentBuilder>>>,
    resolver: RwLock<Option<Arc<LaunchResolver>>>,
    types: RwLock<Vec<SubagentType>>,

    type_projector: RwLock<Option<Arc<TypeProjector>>>,
    catalog_warnings: RwLock<Vec<String>>,

    profiles: mimir_agent::profiles::AgentProfileCatalog,
    completion_sink: Arc<CompletionSink>,
    journal: RwLock<Option<mimir_memory::DelegationStore>>,
}

struct RunsState {
    inherited_reasoning: Option<crate::session::ThinkingEffort>,
    session_id: String,

    next_ordinal: u64,
    max_concurrent: usize,
    running: usize,
    queued: VecDeque<String>,
    pending_completions: BTreeSet<String>,
    records: HashMap<String, RunRecord>,

    assignments: AssignmentLedger,
}

struct RunRecord {
    snapshot: StoredSnapshot,
    result: Option<String>,
    error: Option<String>,
    changed_files: BTreeSet<String>,
    report: Option<mimir_types::SubagentReport>,

    dependency_results: Vec<super::prompt::DependencyResult>,

    prior_attempt: Option<super::assignment::DelegationAttemptSnapshot>,
    review_target: Option<super::assignment::DelegationAttemptSnapshot>,
    attempt_start_usage: mimir_types::Usage,
    carried_usage: mimir_types::Usage,

    completion_suppressed: bool,
    cache_retired: bool,

    retained: Option<RetainedChild>,
    changes: watch::Sender<()>,
    commands: mpsc::UnboundedSender<RunCommand>,
    cancel: CancellationToken,
    start: Option<oneshot::Sender<Instant>>,
}
struct RetainedChild {
    launch: SubagentLaunch,
    agent: Option<Arc<Agent>>,
}

struct StoredSnapshot {
    attempt: u32,
    ordinal: u64,
    id: String,
    agent: String,
    model: Option<String>,
    description: String,
    continued: bool,
    status: SubagentStatus,
    background: bool,
    parent_invocation_id: Option<String>,

    goal_owner: Option<mimir_types::GoalId>,
    turns: u32,
    execution_window: Option<ExecutionWindow>,
    remaining_after: Option<Duration>,
    phase: String,
    tool_uses: u32,
    tokens: u64,
    usage: mimir_types::Usage,
    context_percent: f64,
    compactions: u32,
    queued_at: Instant,
    started_at: Option<Instant>,
    finished_after: Option<Duration>,

    finished_at: Option<Instant>,
    activity: String,
}

enum RunCommand {
    Steer {
        message: String,
        accepted_at: Instant,
    },
}

struct RunExecution {
    session_id: String,

    run_id: String,
    launch: SubagentLaunch,

    continuation: bool,
    builder: Arc<AgentBuilder>,
    commands: mpsc::UnboundedReceiver<RunCommand>,
    cancel: CancellationToken,
    start: oneshot::Receiver<Instant>,

    retained_agent: Option<Arc<Agent>>,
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
        Self::with_profiles(
            session_id,
            max_concurrent,
            completion_sink,
            mimir_agent::profiles::AgentProfileCatalog::new(),
        )
    }

    pub(crate) fn with_profiles(
        session_id: impl Into<String>,
        max_concurrent: usize,
        completion_sink: impl Fn(SubagentCompletion) + Send + Sync + 'static,
        profiles: mimir_agent::profiles::AgentProfileCatalog,
    ) -> Self {
        Self {
            inner: Arc::new(SubagentRunsInner {
                state: Mutex::new(RunsState {
                    inherited_reasoning: None,
                    session_id: session_id.into(),

                    next_ordinal: 0,
                    max_concurrent: max_concurrent.max(1),
                    running: 0,
                    queued: VecDeque::new(),
                    pending_completions: BTreeSet::new(),
                    records: HashMap::new(),

                    assignments: AssignmentLedger::default(),
                }),
                #[cfg(test)]
                cleanup_barrier: Mutex::new(None),
                builder: RwLock::new(None),
                changes: watch::channel(()).0,
                resolver: RwLock::new(None),
                types: RwLock::new(Vec::new()),

                type_projector: RwLock::new(None),
                catalog_warnings: RwLock::new(Vec::new()),

                profiles,
                journal: RwLock::new(None),

                completion_sink: Arc::new(completion_sink),
            }),
        }
    }

    /// Coalesced child-driven invalidations. Subscribe before reading snapshots;
    /// after `changed()` resolves, read the latest snapshots rather than counting ticks.
    pub(crate) fn subscribe(&self) -> watch::Receiver<()> {
        self.inner.changes.subscribe()
    }

    pub(crate) fn set_inherited_reasoning(&self, effort: crate::session::ThinkingEffort) {
        self.inner
            .state
            .lock()
            .expect("subagent state lock poisoned")
            .inherited_reasoning = Some(effort);
    }

    pub(crate) fn profiles(&self) -> mimir_agent::profiles::AgentProfileCatalog {
        self.inner.profiles.clone()
    }

    pub(crate) fn set_journal(&self, journal: mimir_memory::DelegationStore) {
        *self
            .inner
            .journal
            .write()
            .expect("subagent journal lock poisoned") = Some(journal);
    }

    pub(crate) fn restore(&self, records: Vec<mimir_types::DelegationAttemptRecord>) {
        let records = records
            .into_iter()
            .map(mimir_types::DelegationAttemptRecord::interrupt_after_restart)
            .collect::<Vec<_>>();
        let mut worker_order = Vec::new();
        let mut latest = HashMap::new();
        for record in &records {
            worker_order.retain(|worker| worker != &record.worker_id);
            worker_order.push(record.worker_id.clone());
            latest.insert(record.worker_id.clone(), record.clone());
        }
        let mut state = self
            .inner
            .state
            .lock()
            .expect("subagent state lock poisoned");
        state.assignments.restore(records);
        for worker in worker_order {
            let record = latest
                .remove(&worker)
                .expect("first-seen worker remains in latest recovery map");
            let (commands, _command_rx) = mpsc::unbounded_channel();
            let (changes, _changes_rx) = watch::channel(());
            let status = match record.status {
                mimir_types::DelegationAttemptStatus::Completed => SubagentStatus::Completed,
                mimir_types::DelegationAttemptStatus::Failed => SubagentStatus::Failed,
                mimir_types::DelegationAttemptStatus::Deadline => SubagentStatus::Deadline,
                mimir_types::DelegationAttemptStatus::Stopped => SubagentStatus::Stopped,
                mimir_types::DelegationAttemptStatus::Interrupted
                | mimir_types::DelegationAttemptStatus::Queued
                | mimir_types::DelegationAttemptStatus::Running => SubagentStatus::Interrupted,
            };
            let ordinal = state.next_ordinal;
            state.next_ordinal = state.next_ordinal.saturating_add(1);
            let now = Instant::now();
            state.records.insert(
                record.worker_id.clone(),
                RunRecord {
                    snapshot: StoredSnapshot {
                        attempt: record.attempt,
                        ordinal,
                        id: record.worker_id,
                        agent: record.agent,
                        model: None,
                        description: record.description,
                        continued: record.attempt > 1,
                        status,
                        background: false,
                        parent_invocation_id: None,
                        goal_owner: None,
                        turns: 0,
                        execution_window: None,
                        remaining_after: None,
                        phase: "recovered".to_string(),
                        tool_uses: 0,
                        tokens: record.usage.total(),
                        usage: record.usage,
                        context_percent: 0.0,
                        compactions: 0,
                        queued_at: now,
                        started_at: Some(now),
                        finished_after: Some(Duration::ZERO),
                        finished_at: Some(now),
                        activity: status.label().to_string(),
                    },
                    result: record.result,
                    error: record.error,
                    changed_files: record.changed_files.into_iter().collect(),
                    report: record.report,

                    dependency_results: Vec::new(),

                    prior_attempt: None,
                    review_target: None,
                    attempt_start_usage: mimir_types::Usage::default(),
                    carried_usage: mimir_types::Usage::default(),
                    completion_suppressed: true,
                    cache_retired: true,
                    retained: None,
                    changes,
                    commands,
                    cancel: CancellationToken::new(),
                    start: None,
                },
            );
        }
    }

    /// Recover presentation-only parent linkage from accepted durable launch results.
    /// Retrieval/steering cards and previous attempts cannot become launch owners.
    pub(crate) fn restore_parent_links(
        &self,
        projection: &mimir_memory::SessionProjectionSnapshot,
    ) {
        let mut state = self
            .inner
            .state
            .lock()
            .expect("subagent state lock poisoned");
        for entry in projection.display_items.iter().rev() {
            let mimir_memory::SessionDisplayItem::Message(mimir_types::Message::ToolResult(result)) =
                &entry.item
            else {
                continue;
            };
            if result.tool_name != "agent" {
                continue;
            }
            let (Some(invocation), Some(run)) = (
                result.invocation_id.as_ref(),
                result
                    .presentation
                    .as_ref()
                    .and_then(|presentation| presentation.subagent.as_ref()),
            ) else {
                continue;
            };
            let Some(record) = state.records.get_mut(&run.agent_id) else {
                continue;
            };
            if record.snapshot.parent_invocation_id.is_none()
                && run.attempt == Some(record.snapshot.attempt)
            {
                record.snapshot.parent_invocation_id = Some(invocation.clone());
            }
        }
    }

    fn persist_attempt(&self, run_id: &str) {
        let record = self
            .inner
            .state
            .lock()
            .expect("subagent state lock poisoned")
            .assignments
            .durable(run_id);
        let journal = self
            .inner
            .journal
            .read()
            .expect("subagent journal lock poisoned")
            .clone();
        if let (Some(record), Some(journal)) = (record, journal) {
            tokio::spawn(async move {
                if let Err(error) = journal.append(&record).await {
                    tracing::warn!(target: "mimir_cli", %error, "failed to persist delegation attempt");
                }
            });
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

    /// Retires session-only execution resources after every accepted run has settled.
    ///
    /// Durable run records and continuation metadata remain available until the
    /// owning session is dropped, but builders and warm agents must not outlive
    /// a completed host shutdown because their tool catalogs point back here.
    pub(crate) async fn retire_session_runtime(&self) {
        let inner = Arc::clone(&self.inner);
        tokio::task::spawn_blocking(move || {
            let builder = inner
                .builder
                .write()
                .expect("subagent builder lock poisoned")
                .take();
            let resolver = inner
                .resolver
                .write()
                .expect("subagent resolver lock poisoned")
                .take();
            let type_projector = inner
                .type_projector
                .write()
                .expect("subagent type projector lock poisoned")
                .take();
            let final_types = type_projector.as_ref().map(|projector| projector());
            if let Some(final_types) = final_types {
                *inner.types.write().expect("subagent types lock poisoned") = final_types;
            }
            let retained_agents = inner
                .state
                .lock()
                .expect("subagent state lock poisoned")
                .records
                .values_mut()
                .filter_map(|record| {
                    record.cache_retired = true;
                    record.retained.as_mut()?.agent.take()
                })
                .collect::<Vec<_>>();

            // Native catalogs point back to `inner`; destroy their potentially
            // large Agent histories off the async scheduler and outside locks.
            drop((builder, resolver, type_projector, retained_agents));
        })
        .await
        .expect("subagent retirement worker panicked");
    }

    #[cfg(test)]
    pub(crate) fn memory_ownership_probe(&self) -> MemoryOwnershipProbe {
        MemoryOwnershipProbe {
            inner: Arc::downgrade(&self.inner),
        }
    }

    #[cfg(test)]
    pub(crate) fn session_runtime_is_retired(&self) -> bool {
        self.inner
            .builder
            .read()
            .expect("subagent builder lock poisoned")
            .is_none()
            && self
                .inner
                .resolver
                .read()
                .expect("subagent resolver lock poisoned")
                .is_none()
            && self
                .inner
                .type_projector
                .read()
                .expect("subagent type projector lock poisoned")
                .is_none()
            && self
                .inner
                .state
                .lock()
                .expect("subagent state lock poisoned")
                .records
                .values()
                .all(|record| {
                    record
                        .retained
                        .as_ref()
                        .is_none_or(|retained| retained.agent.is_none())
                })
    }

    #[cfg(test)]
    pub(crate) fn retained_agent_probe_for_memory_diagnostic(
        &self,
        run_id: &str,
    ) -> Option<std::sync::Weak<Agent>> {
        self.inner
            .state
            .lock()
            .expect("subagent state lock poisoned")
            .records
            .get(run_id)?
            .retained
            .as_ref()?
            .agent
            .as_ref()
            .map(Arc::downgrade)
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

    pub(crate) fn set_type_projector(
        &self,
        projector: impl Fn() -> Vec<SubagentType> + Send + Sync + 'static,
    ) {
        *self
            .inner
            .type_projector
            .write()
            .expect("subagent type projector lock poisoned") = Some(Arc::new(projector));
    }

    pub(crate) fn set_types(&self, types: Vec<SubagentType>) {
        *self
            .inner
            .types
            .write()
            .expect("subagent types lock poisoned") = types;
    }

    pub(crate) fn types(&self) -> Vec<SubagentType> {
        if let Some(projector) = self
            .inner
            .type_projector
            .read()
            .expect("subagent type projector lock poisoned")
            .as_ref()
            .cloned()
        {
            return projector();
        }
        self.inner
            .types
            .read()
            .expect("subagent types lock poisoned")
            .clone()
    }

    #[cfg(test)]
    pub(crate) fn shares_runtime_with(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }

    pub(crate) fn max_concurrent(&self) -> usize {
        self.inner
            .state
            .lock()
            .expect("subagent state lock poisoned")
            .max_concurrent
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

    /// Commits staged launch bindings without replacing run history.
    pub(crate) fn install_runtime_from(&self, staged: &Self) {
        let reasoning = staged
            .inner
            .state
            .lock()
            .expect("subagent state lock poisoned")
            .inherited_reasoning;
        if let Some(reasoning) = reasoning {
            self.set_inherited_reasoning(reasoning);
        }
        let builder = staged
            .inner
            .builder
            .read()
            .expect("staged subagent builder lock poisoned")
            .clone();
        let resolver = staged
            .inner
            .resolver
            .read()
            .expect("staged subagent resolver lock poisoned")
            .clone();

        let type_projector = staged
            .inner
            .type_projector
            .read()
            .expect("staged subagent type projector lock poisoned")
            .clone();
        let types = staged
            .inner
            .types
            .read()
            .expect("staged subagent types lock poisoned")
            .clone();
        let catalog_warnings = staged
            .inner
            .catalog_warnings
            .read()
            .expect("staged subagent catalog warnings lock poisoned")
            .clone();

        *self
            .inner
            .builder
            .write()
            .expect("subagent builder lock poisoned") = builder;
        *self
            .inner
            .resolver
            .write()
            .expect("subagent resolver lock poisoned") = resolver;

        *self
            .inner
            .type_projector
            .write()
            .expect("subagent type projector lock poisoned") = type_projector;
        *self
            .inner
            .types
            .write()
            .expect("subagent types lock poisoned") = types;
        *self
            .inner
            .catalog_warnings
            .write()
            .expect("subagent catalog warnings lock poisoned") = catalog_warnings;
    }

    pub(crate) fn set_max_concurrent(&self, max_concurrent: usize) -> Result<(), String> {
        if max_concurrent == 0 {
            return Err("Subagent concurrency must be greater than zero".to_string());
        }

        let admission = {
            let mut state = self
                .inner
                .state
                .lock()
                .expect("subagent state lock poisoned");
            state.max_concurrent = max_concurrent;
            state.prune_warm_agents();
            state.admit_queued()
        };
        self.complete_admission(admission);
        Ok(())
    }

    pub(crate) fn launch_request(
        &self,
        request: SubagentRequest,
    ) -> Result<SubagentSnapshot, String> {
        let resolver = self
            .inner
            .resolver
            .read()
            .expect("subagent resolver lock poisoned")
            .clone()
            .ok_or_else(|| "No subagent catalog is connected".to_string())?;
        self.launch(resolver(request)?)
    }

    #[cfg(test)]
    pub(crate) fn launch_with_cleanup_barrier(&self, barrier: CleanupBarrier) -> String {
        *self.inner.cleanup_barrier.lock().unwrap() = Some(barrier);
        self.launch(tests::launch("controlled cleanup", true, 30))
            .unwrap()
            .id
    }

    #[expect(
        clippy::too_many_lines,
        reason = "subagent admission keeps allocation, persistence, and task launch in one lifecycle boundary"
    )]
    pub(crate) fn launch(&self, mut launch: SubagentLaunch) -> Result<SubagentSnapshot, String> {
        let builder = self
            .inner
            .builder
            .read()
            .expect("subagent builder lock poisoned")
            .clone()
            .ok_or_else(|| "No subagent runtime is connected".to_string())?;
        let run_id = format!("agent-{:016x}", rand::random::<u64>());
        let (commands, command_rx) = mpsc::unbounded_channel();
        let (start_tx, start_rx) = oneshot::channel();
        let cancel = CancellationToken::new();
        let (changes, _changes_rx) = watch::channel(());
        let (session_id, admission, admitted) = {
            let mut state = self
                .inner
                .state
                .lock()
                .expect("subagent state lock poisoned");
            let session_id = state.session_id.clone();

            if launch.reasoning_level.is_none() {
                launch.reasoning_level = state
                    .inherited_reasoning
                    .map(|effort| effort.as_str().to_string());
            }
            let ordinal = state.next_ordinal;
            state.next_ordinal = state.next_ordinal.saturating_add(1);

            let handoff = state.assignments.begin(
                &run_id,
                &launch.agent,
                &launch.attempt.description,
                &launch.attempt.brief,
                launch.attempt.operation.clone(),
                launch.attempt.relations.clone(),
            )?;
            launch.attempt.handoff = Some(handoff);

            if let DelegationOperation::Replace { worker } = &launch.attempt.operation
                && let Some(predecessor) = state.records.get_mut(worker)
            {
                predecessor.cache_retired = true;
                if let Some(retained) = &mut predecessor.retained {
                    retained.agent = None;
                }
            }

            let review_target = state.assignments.review_target(&run_id);
            state.records.insert(
                run_id.clone(),
                RunRecord {
                    snapshot: StoredSnapshot {
                        attempt: launch
                            .attempt
                            .handoff
                            .as_ref()
                            .expect("registered attempt")
                            .attempt,
                        ordinal,
                        id: run_id.clone(),
                        agent: launch.agent.clone(),
                        model: Some(launch.connection.display_label()),
                        description: launch.attempt.description.clone(),
                        continued: false,
                        status: SubagentStatus::Queued,
                        background: launch.attempt.run_in_background,
                        parent_invocation_id: launch.attempt.parent_invocation_id.clone(),

                        goal_owner: goal_owner(&launch.attempt.parent_context.task_intent),
                        turns: 0,
                        execution_window: launch.attempt.execution_window.clone(),
                        remaining_after: None,
                        phase: "queued".to_string(),
                        tool_uses: 0,
                        tokens: 0,
                        usage: mimir_types::Usage::default(),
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
                    report: None,

                    dependency_results: Vec::new(),

                    prior_attempt: None,
                    review_target,
                    attempt_start_usage: mimir_types::Usage::default(),
                    carried_usage: mimir_types::Usage::default(),

                    completion_suppressed: false,
                    cache_retired: false,

                    retained: Some(RetainedChild {
                        launch: launch.clone(),
                        agent: None,
                    }),
                    changes,
                    commands,
                    cancel: cancel.clone(),
                    start: Some(start_tx),
                },
            );
            state.queued.push_back(run_id.clone());
            let mut admission = state.admit_queued();
            admission.changed = true;
            // Bind the receipt before another attempt can replace this record.
            let admitted = state.records[&run_id].snapshot.snapshot();
            (session_id, admission, admitted)
        };
        self.persist_attempt(&run_id);
        self.complete_admission(admission);

        let runs = self.clone();
        let task_run_id = run_id.clone();
        tokio::spawn(async move {
            runs.run_one(RunExecution {
                session_id,

                run_id: task_run_id,

                continuation: false,
                launch,
                builder,
                commands: command_rx,
                cancel,
                start: start_rx,

                retained_agent: None,
            })
            .await;
        });
        Ok(admitted)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "continuation admission keeps immutable attempt identity and predecessor ownership together"
    )]
    pub(crate) fn continue_handle(
        &self,
        run_id: &str,
        attempt: SubagentAttemptRequest,
    ) -> Result<SubagentSnapshot, String> {
        let mut attempt = attempt;
        let plan_mode =
            attempt.parent_context.parent_session_mode == mimir_agent::SessionMode::Plan;
        attempt.operation = DelegationOperation::Continue {
            worker: run_id.to_string(),
        };
        let builder = self
            .inner
            .builder
            .read()
            .expect("subagent builder lock poisoned")
            .clone()
            .ok_or_else(|| "No subagent runtime is connected".to_string())?;
        let resolver = self
            .inner
            .resolver
            .read()
            .expect("subagent resolver lock poisoned")
            .clone();
        let (commands, command_rx) = mpsc::unbounded_channel();
        let (start_tx, start_rx) = oneshot::channel();
        let cancel = CancellationToken::new();
        let (session_id, launch, agent, admission, admitted) = {
            let mut state = self
                .inner
                .state
                .lock()
                .expect("subagent state lock poisoned");
            let session_id = state.session_id.clone();

            let (mut launch, agent) = {
                let record = state
                    .records
                    .get(run_id)
                    .ok_or_else(|| format!("Unknown subagent '{run_id}'"))?;
                if !record.snapshot.status.is_terminal() {
                    return Err(format!(
                        "Subagent '{run_id}' is queued or running; use send_subagent_message to steer it"
                    ));
                }
                if let Some(retained) = record.retained.as_ref() {
                    if plan_mode
                        && retained.launch.mode_selection.single_mode()
                            != Some(mimir_types::TurnMode::Build(
                                mimir_types::BuildSubmode::Investigate,
                            ))
                    {
                        return Err(format!(
                            "Subagent '{}' is not Plan-eligible and cannot run in Plan Mode",
                            record.snapshot.agent
                        ));
                    }
                    (
                        retained.launch.clone(),
                        retained.agent.as_ref().map(Arc::clone),
                    )
                } else {
                    let resolver = resolver.as_ref().ok_or_else(|| {
                        "No subagent catalog is connected for cold continuation".to_string()
                    })?;
                    let request = SubagentRequest {
                        agent: record.snapshot.agent.clone(),
                        launch_overrides: SubagentLaunchOverrides::default(),
                        attempt: attempt.clone(),
                        plan_mode,
                    };
                    (resolver(request)?, None)
                }
            };
            if launch.reasoning_level.is_none() {
                launch.reasoning_level = state
                    .inherited_reasoning
                    .map(|effort| effort.as_str().to_string());
            }
            launch.attempt = attempt.resolve(launch.definition_timeout)?;
            let pending_completion = state.pending_completions.remove(run_id);

            let prior_attempt = agent
                .is_none()
                .then(|| state.assignments.current_snapshot(run_id))
                .flatten();

            let review_target = state.assignments.review_target(run_id);
            let handoff = state.assignments.begin(
                run_id,
                &launch.agent,
                &launch.attempt.description,
                &launch.attempt.brief,
                launch.attempt.operation.clone(),
                launch.attempt.relations.clone(),
            )?;
            launch.attempt.handoff = Some(handoff);
            let record = state
                .records
                .get_mut(run_id)
                .expect("validated subagent remains present while locked");
            record.attempt_start_usage = agent
                .as_ref()
                .map_or_else(mimir_types::Usage::default, |agent| agent.usage());
            if pending_completion {
                record.carried_usage.merge(&record.snapshot.usage);
            }
            record.snapshot.attempt = launch
                .attempt
                .handoff
                .as_ref()
                .expect("registered attempt")
                .attempt;
            record.snapshot.continued = true;
            record.snapshot.model = Some(launch.connection.display_label());
            record
                .snapshot
                .description
                .clone_from(&launch.attempt.description);
            record.snapshot.status = SubagentStatus::Queued;
            record.snapshot.background = launch.attempt.run_in_background;
            record
                .snapshot
                .parent_invocation_id
                .clone_from(&launch.attempt.parent_invocation_id);
            record.snapshot.goal_owner = goal_owner(&launch.attempt.parent_context.task_intent);
            record.snapshot.turns = 0;
            record
                .snapshot
                .execution_window
                .clone_from(&launch.attempt.execution_window);
            record.snapshot.remaining_after = None;
            record.snapshot.phase = "queued".to_string();
            record.snapshot.tool_uses = 0;
            record.snapshot.tokens = 0;
            record.snapshot.context_percent = 0.0;
            record.snapshot.compactions = 0;
            record.snapshot.queued_at = Instant::now();
            record.snapshot.started_at = None;
            record.snapshot.finished_after = None;
            record.snapshot.finished_at = None;
            record.snapshot.activity = "queued".to_string();
            record.result = None;
            record.error = None;
            record.changed_files.clear();
            record.report = None;

            record.dependency_results.clear();

            record.prior_attempt = prior_attempt;
            record.review_target = review_target;
            record.completion_suppressed = false;
            record.cache_retired = false;
            record.changes.send_replace(());
            record.commands = commands;
            record.cancel = cancel.clone();
            record.start = Some(start_tx);
            record.retained = Some(RetainedChild {
                launch: launch.clone(),
                agent: agent.as_ref().map(Arc::clone),
            });
            state.queued.push_back(run_id.to_string());
            let mut admission = state.admit_queued();
            admission.changed = true;
            let admitted = state.records[run_id].snapshot.snapshot();
            (session_id, launch, agent, admission, admitted)
        };
        self.persist_attempt(run_id);
        self.complete_admission(admission);

        let runs = self.clone();
        let continued_id = run_id.to_string();
        tokio::spawn(async move {
            runs.run_one(RunExecution {
                session_id,

                run_id: continued_id,
                continuation: true,
                launch,
                builder,
                commands: command_rx,
                cancel,
                start: start_rx,
                retained_agent: agent,
            })
            .await;
        });
        Ok(admitted)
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

    /// Join cancellation already requested by this session without stopping
    /// unrelated work. Terminal publication follows each child's resource cleanup.
    pub(crate) async fn wait_for_stopped(&self) -> Result<(), String> {
        let stopped = {
            let state = self
                .inner
                .state
                .lock()
                .expect("subagent state lock poisoned");
            state
                .records
                .iter()
                .filter(|(_, record)| {
                    record.cancel.is_cancelled() && !record.snapshot.status.is_terminal()
                })
                .map(|(id, _)| id.clone())
                .collect::<Vec<_>>()
        };
        for id in stopped {
            self.wait(&id).await?;
        }
        Ok(())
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

    #[cfg(test)]
    pub(crate) fn assignment(&self, run_id: &str) -> Option<super::assignment::AssignmentRecord> {
        self.inner
            .state
            .lock()
            .expect("subagent state lock poisoned")
            .assignments
            .assignment(run_id)
    }

    pub(crate) fn steer(
        &self,
        run_id: &str,
        attempt: u32,
        message: impl Into<String>,
    ) -> Result<GuidanceDelivery, String> {
        let message = message.into();
        if message.trim().is_empty() {
            return Err("Subagent guidance must not be empty".to_string());
        }
        if attempt == 0 {
            return Err("Subagent attempt must be positive".to_string());
        }
        let mut state = self
            .inner
            .state
            .lock()
            .expect("subagent state lock poisoned");
        let record = state
            .records
            .get_mut(run_id)
            .ok_or_else(|| format!("Unknown subagent '{run_id}'"))?;
        // Attempt comparison and enqueue share the admission lock. A delayed
        // call can never send guidance into a subsequently continued attempt.
        let not_delivered = if record.snapshot.attempt != attempt {
            Some(GuidanceNotDeliveredReason::AttemptChanged)
        } else if record.snapshot.status.is_terminal() {
            Some(GuidanceNotDeliveredReason::Terminal)
        } else if record
            .snapshot
            .execution_window
            .as_ref()
            .is_some_and(|window| window.remaining().is_zero())
            || record
                .commands
                .send(RunCommand::Steer {
                    message,
                    accepted_at: Instant::now(),
                })
                .is_err()
        {
            Some(GuidanceNotDeliveredReason::Finalizing)
        } else {
            if record.snapshot.activity != "guidance queued" {
                record.snapshot.activity = "guidance queued".to_string();
                self.inner.changes.send_replace(());
            }
            None
        };
        Ok(GuidanceDelivery {
            snapshot: record.snapshot.snapshot(),
            not_delivered,
        })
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

    pub(crate) fn incomplete_goal_runs(&self, goal_id: &mimir_types::GoalId) -> Vec<String> {
        let state = self
            .inner
            .state
            .lock()
            .expect("subagent state lock poisoned");
        state
            .records
            .iter()
            .filter(|(_, record)| {
                record.snapshot.goal_owner.as_ref() == Some(goal_id)
                    && !record.snapshot.status.is_terminal()
            })
            .map(|(run_id, _)| run_id.clone())
            .collect()
    }

    /// Cancels active work owned by one goal and suppresses its unclaimed completions.
    pub(crate) fn settle_goal(&self, goal_id: &mimir_types::GoalId) -> usize {
        let mut state = self
            .inner
            .state
            .lock()
            .expect("subagent state lock poisoned");
        let owned = state
            .records
            .iter()
            .filter(|(_, record)| record.snapshot.goal_owner.as_ref() == Some(goal_id))
            .map(|(run_id, _)| run_id.clone())
            .collect::<Vec<_>>();
        let mut stopped = 0;
        for run_id in &owned {
            let record = state
                .records
                .get_mut(run_id)
                .expect("goal-owned subagent remains present while locked");
            record.completion_suppressed = true;
            record.cache_retired = true;

            if let Some(retained) = &mut record.retained {
                retained.agent = None;
            }
            if !record.snapshot.status.is_terminal() {
                record.cancel.cancel();
                stopped += 1;
            }
        }
        for run_id in owned {
            state.pending_completions.remove(&run_id);
        }
        stopped
    }

    pub(crate) fn live_snapshots(
        &self,
        scope: SubagentRunScope,
        terminal_retention: Duration,
    ) -> Vec<SubagentSnapshot> {
        let state = self
            .inner
            .state
            .lock()
            .expect("subagent state lock poisoned");
        let now = Instant::now();
        let mut snapshots = Vec::new();
        for record in state.records.values() {
            let is_terminal = record.snapshot.status.is_terminal();
            let age = record
                .snapshot
                .finished_at
                .map(|finished_at| now.saturating_duration_since(finished_at));
            if scope.includes(record.snapshot.background)
                && (!is_terminal || age.is_some_and(|age| age < terminal_retention))
            {
                snapshots.push((record.snapshot.ordinal, record.snapshot.snapshot()));
            }
        }
        snapshots.sort_by_key(|(ordinal, _)| *ordinal);
        snapshots
            .into_iter()
            .map(|(_, snapshot)| snapshot)
            .collect()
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

    pub(crate) fn session_worker_presentations(&self) -> Vec<SubagentRunPresentation> {
        let state = self
            .inner
            .state
            .lock()
            .expect("subagent state lock poisoned");
        let mut records = state.records.values().collect::<Vec<_>>();
        records.sort_by_key(|record| {
            (
                record.snapshot.status.is_terminal(),
                std::cmp::Reverse(record.snapshot.finished_at),
                std::cmp::Reverse(record.snapshot.ordinal),
            )
        });
        records
            .into_iter()
            .map(|record| record.snapshot.snapshot().presentation())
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

    /// Pulls a bounded batch at a parent model boundary. Claim and outcome capture
    /// share the state lock, so continuation cannot substitute another attempt.
    pub(crate) fn take_pending_completion_input(&self) -> Option<RunInput> {
        let completions = {
            let mut state = self
                .inner
                .state
                .lock()
                .expect("subagent state lock poisoned");
            let ids = state
                .pending_completions
                .iter()
                .take(COMPLETION_FOLLOW_UP_MAX_ITEMS)
                .cloned()
                .collect::<Vec<_>>();
            let mut completions = Vec::new();
            for id in ids {
                if let Some(record) = state.records.get(&id)
                    && let Some(completion) =
                        completion_context(&record.outcome(), COMPLETION_PREVIEW_CHARS)
                {
                    state.pending_completions.remove(&id);
                    completions.push(completion);
                }
            }
            completions
        };
        if completions.is_empty() {
            None
        } else {
            Some(
                RunInput::subagent_completion_follow_up(completions)
                    .with_session_workers(self.session_worker_presentations()),
            )
        }
    }

    /// Completion signals are wakeups, not authoritative snapshots. Capture the
    /// currently pending terminal attempt atomically instead of claiming an ID
    /// and reading a potentially continued worker in a separate lock acquisition.
    pub(crate) fn claim_completion_context(
        &self,
        run_id: &str,
    ) -> Option<PromptCommandSubagentCompletion> {
        let mut state = self
            .inner
            .state
            .lock()
            .expect("subagent state lock poisoned");
        if !state.pending_completions.contains(run_id) {
            return None;
        }
        let completion = completion_context(
            &state.records.get(run_id)?.outcome(),
            COMPLETION_PREVIEW_CHARS,
        )?;
        state.pending_completions.remove(run_id);
        Some(completion)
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
    pub(crate) fn complete_snapshot_for_test(&self, snapshot: SubagentSnapshot) {
        let run_id = snapshot.id.clone();
        self.insert_snapshot_for_test(snapshot);
        let session_id = self.inner.state.lock().unwrap().session_id.clone();
        (self.inner.completion_sink)(SubagentCompletion { session_id, run_id });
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
                    attempt: snapshot.attempt,
                    ordinal,
                    id: snapshot.id,
                    agent: snapshot.agent,
                    model: snapshot.model,
                    description: snapshot.description,
                    continued: snapshot.continued,
                    status: snapshot.status,
                    background: snapshot.background,
                    parent_invocation_id: snapshot.parent_invocation_id,

                    goal_owner: None,
                    turns: snapshot.turns,
                    execution_window: snapshot.timeout.map(|timeout| {
                        ExecutionWindow::new(timeout, ExecutionBudgetSource::SubagentAllocation)
                    }),
                    remaining_after: snapshot.remaining,
                    phase: snapshot.phase,
                    tool_uses: snapshot.tool_uses,
                    tokens: snapshot.tokens,
                    usage: mimir_types::Usage::default(),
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
                report: None,

                dependency_results: Vec::new(),

                prior_attempt: None,
                review_target: None,
                attempt_start_usage: mimir_types::Usage::default(),
                carried_usage: mimir_types::Usage::default(),

                completion_suppressed: false,
                cache_retired: false,

                retained: None,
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

    #[expect(
        clippy::too_many_lines,
        reason = "subagent execution keeps setup, terminal publication, and resource settlement ordered"
    )]
    async fn run_one(&self, execution: RunExecution) {
        let RunExecution {
            session_id,

            run_id,
            mut launch,

            continuation,
            builder,
            mut commands,
            cancel,
            start,
            retained_agent,
        } = execution;
        let semantic_deadline = launch
            .attempt
            .execution_window
            .as_ref()
            .map(ExecutionWindow::deadline);
        let admitted_at = tokio::select! {
            biased;
            () = sleep_until(semantic_deadline) => None,
            result = start => result.ok(),
            () = cancel.cancelled() => None,
        };
        let Some(admitted_at) = admitted_at else {
            if semantic_deadline.is_some_and(|deadline| deadline <= Instant::now()) {
                self.finish_expired(
                    &run_id,
                    launch.attempt.run_in_background,
                    &session_id,
                    "while queued",
                );
            } else {
                self.finish_stopped(&run_id, launch.attempt.run_in_background, &session_id);
            }
            return;
        };

        let (mut supervision_deadline, watchdog) =
            supervision_deadline(semantic_deadline, admitted_at);
        let mut pending_steering = VecDeque::new();
        let role_context = super::roles::role_context(&launch.working_dir, launch.role);
        tokio::pin!(role_context);
        let role_context = loop {
            tokio::select! {
                biased;
                Some(command) = commands.recv() => {
                    self.queue_setup_steering(

                        &run_id,
                        command,
                        &mut pending_steering,
                        watchdog,
                        &mut supervision_deadline,
                    );
                }
                () = tokio::time::sleep_until(supervision_deadline) => {
                    self.finish_limit_reached(

                        &run_id,
                        launch.attempt.run_in_background,
                        &session_id,
                        watchdog,
                        "while loading role context",
                    );
                    return;
                }
                result = &mut role_context => break result,
                () = cancel.cancelled() => {
                    self.finish_stopped(

                        &run_id,
                        launch.attempt.run_in_background,
                        &session_id,
                    );
                    return;
                }
            }
        };
        launch.role_context = match role_context {
            Ok(context) => context,
            Err(error) => {
                self.finish_failed(
                    &run_id,
                    error,
                    launch.attempt.run_in_background,
                    &session_id,
                );
                return;
            }
        };

        self.update(&run_id, |record| {
            if let Some(retained) = &mut record.retained {
                retained.launch = launch.clone();
            }
        });

        let agent = if let Some(agent) = retained_agent {
            agent
        } else {
            let built = builder(SubagentBuildRequest {
                run_id: run_id.clone(),
                launch: launch.clone(),
            });
            tokio::pin!(built);
            let built = loop {
                tokio::select! {
                    biased;
                    Some(command) = commands.recv() => {
                        self.queue_setup_steering(

                            &run_id,
                            command,
                            &mut pending_steering,
                            watchdog,
                            &mut supervision_deadline,
                        );
                    }
                    () = tokio::time::sleep_until(supervision_deadline) => {
                        self.finish_limit_reached(

                            &run_id,
                            launch.attempt.run_in_background,
                            &session_id,
                            watchdog,
                            "while building",
                        );
                        return;
                    }
                    result = &mut built => break result,
                    () = cancel.cancelled() => {
                        self.finish_stopped(

                            &run_id,
                            launch.attempt.run_in_background,
                            &session_id,
                        );
                        return;
                    }
                }
            };
            match built {
                Ok(agent) => agent,
                Err(error) => {
                    self.finish_failed(
                        &run_id,
                        error,
                        launch.attempt.run_in_background,
                        &session_id,
                    );
                    return;
                }
            }
        };

        self.update(&run_id, |record| {
            if let Some(retained) = &mut record.retained {
                retained.launch = launch.clone();
                if !record.cache_retired {
                    retained.agent = Some(Arc::clone(&agent));
                }
            }
        });

        let result = self
            .drive_agent(
                &run_id,
                &agent,
                &launch,
                continuation,
                &mut commands,
                &cancel,
                supervision_deadline,
                watchdog,
                pending_steering,
            )
            .await;
        // No safe guidance boundary remains once the driver exits. Closing the
        // receiver atomically rejects sends throughout accounting and cleanup,
        // even while the run still has nonterminal status.
        commands.close();
        let attempt_start_usage = self
            .inner
            .state
            .lock()
            .expect("subagent state lock poisoned")
            .records
            .get(&run_id)
            .map_or_else(mimir_types::Usage::default, |record| {
                record.attempt_start_usage.clone()
            });
        let mut usage = agent.usage().saturating_difference(&attempt_start_usage);
        self.update(&run_id, |record| {
            usage.merge(&record.carried_usage);
            record.carried_usage = mimir_types::Usage::default();
            record.snapshot.tokens = usage.total();
            record.snapshot.usage = usage;
        });
        #[cfg(test)]
        {
            let barrier = self.inner.cleanup_barrier.lock().unwrap().take();
            if let Some(barrier) = barrier {
                // Pause the real child driver before its resource cleanup, not
                // after terminal publication or in a replacement drain routine.
                barrier.entered.cancel();
                barrier.release.cancelled().await;
            }
        }
        let mut cleanup_failure = None;
        for attempt in 1..=2 {
            let cleanup = agent
                .shutdown_for_host(std::time::Duration::from_secs(5))
                .await;
            match cleanup.cleanup {
                mimir_agent::HostCleanupStatus::Completed => {
                    cleanup_failure = None;
                    break;
                }
                mimir_agent::HostCleanupStatus::TimedOut if attempt < 2 => {
                    tokio::task::yield_now().await;
                }
                mimir_agent::HostCleanupStatus::TimedOut => {
                    cleanup_failure =
                        Some("Subagent runtime cleanup exceeded two bounded attempts".to_string());
                }
                mimir_agent::HostCleanupStatus::Failed(error) => {
                    cleanup_failure = Some(format!(
                        "Subagent runtime cleanup failed after attempt {attempt}: {error}"
                    ));
                }
            }
        }
        let cleanup_succeeded = cleanup_failure.is_none();
        let result = cleanup_failure.map_or(result, DriveResult::Failed);
        if !cleanup_succeeded {
            self.update(&run_id, |record| {
                record.cache_retired = true;
                if let Some(retained) = &mut record.retained {
                    retained.agent = None;
                }
            });
        }
        self.finish_run(&run_id, result, &launch, &session_id);
    }

    fn finish_run(
        &self,

        run_id: &str,
        result: DriveResult,
        launch: &SubagentLaunch,
        session_id: &str,
    ) {
        match result {
            DriveResult::Completed { output, report } => {
                self.finish_completed(
                    run_id,
                    output,
                    report,
                    launch.attempt.run_in_background,
                    session_id,
                );
            }
            DriveResult::Failed(error) => {
                self.finish_failed(run_id, error, launch.attempt.run_in_background, session_id);
            }
            DriveResult::Deadline(error) => {
                self.finish_deadline(run_id, error, launch.attempt.run_in_background, session_id);
            }
            DriveResult::Stopped => {
                self.finish_stopped(run_id, launch.attempt.run_in_background, session_id);
            }
        }
    }

    fn queue_setup_steering(
        &self,

        run_id: &str,
        command: RunCommand,
        pending: &mut VecDeque<RunCommand>,
        watchdog: bool,
        supervision_deadline: &mut Instant,
    ) {
        let RunCommand::Steer { accepted_at, .. } = &command;
        refresh_inactivity_deadline(watchdog, supervision_deadline, *accepted_at);
        pending.push_back(command);
        self.update(run_id, |record| {
            record.snapshot.activity = "guidance queued".to_string();
        });
    }

    #[expect(
        clippy::too_many_lines,
        reason = "the child event loop keeps command, cancellation, and completion transitions together"
    )]
    #[expect(
        clippy::too_many_arguments,
        reason = "the orchestration boundary names each service, policy input, and lifecycle authority explicitly"
    )]
    async fn drive_agent(
        &self,

        run_id: &str,
        agent: &Arc<Agent>,
        launch: &SubagentLaunch,

        continuation: bool,
        commands: &mut mpsc::UnboundedReceiver<RunCommand>,
        cancel: &CancellationToken,
        mut supervision_deadline: Instant,
        watchdog: bool,

        mut pending_steering: VecDeque<RunCommand>,
    ) -> DriveResult {
        let task_intent = launch
            .mode_selection
            .single_mode()
            .map_or(TaskIntent::CodeTask, |mode| TaskIntent::Mode { mode });
        let (dependency_results, prior_attempt, review_target) = self
            .inner
            .state
            .lock()
            .expect("subagent state lock poisoned")
            .records
            .get(run_id)
            .map(|record| {
                (
                    record.dependency_results.clone(),
                    record.prior_attempt.clone(),
                    record.review_target.clone(),
                )
            })
            .unwrap_or_default();
        let mut context = super::prompt::assemble(
            &launch.attempt.brief,
            &launch.attempt.parent_context,
            launch.attempt.handoff.as_ref(),
            prior_attempt.as_ref(),
            review_target.as_ref(),
            &dependency_results,
        );
        // Keep guidance accepted before startup in the initial request. Sending it
        // after run_stream spawns races the first model call on multithread runtimes.
        while let Ok(command) = commands.try_recv() {
            pending_steering.push_back(command);
        }
        for RunCommand::Steer {
            message,
            accepted_at,
        } in pending_steering
        {
            refresh_inactivity_deadline(watchdog, &mut supervision_deadline, accepted_at);
            context.visible_prompt.push_str("\n\n<parent_guidance>\n");
            context.visible_prompt.push_str(&message);
            context.visible_prompt.push_str("\n</parent_guidance>");
        }
        let skills = super::roles::merge_skills(&context.skills, &launch.preloaded_skills);
        let input = if continuation {
            RunInput::continue_task(context.visible_prompt)
        } else {
            RunInput::new(context.visible_prompt)
        }
        .with_task_intent(task_intent)
        .with_references(context.references)
        .with_skills(skills);
        let input = if let Some(window) = &launch.attempt.execution_window {
            input.with_execution_window(window.clone())
        } else {
            input
        };
        let input = if let Some(role_context) = &launch.role_context {
            input.with_subagent_role_context(role_context.clone())
        } else {
            input
        };
        launch.report_sink.as_ref().inspect(|sink| sink.clear());

        let mut first_unstructured_response = None;

        let mut stream = agent.run_stream(input);

        loop {
            tokio::select! {
                biased;
                () = cancel.cancelled() => {
                    stream.control().cancel();
                    return DriveResult::Stopped;
                }
                () = tokio::time::sleep_until(supervision_deadline) => {
                    stream.control().cancel();
                    return if watchdog {
                        DriveResult::Failed(
                            "Subagent stalled after 30 minutes without activity".to_string(),
                        )
                    } else {
                        DriveResult::Deadline(
                            "Subagent execution window reached its deadline".to_string(),
                        )
                    };
                }
                command = commands.recv() => {
                    if let Some(RunCommand::Steer {
                        message,
                        accepted_at,
                    }) = command
                    {
                        let _accepted = stream.control().steer(mimir_agent::RunInput::new(message));
                        self.update(run_id, |record| {
                            record.snapshot.activity = "guidance queued".to_string();
                        });
                        refresh_inactivity_deadline(
                            watchdog,
                            &mut supervision_deadline,
                            accepted_at,
                        );
                    }
                }
                event = stream.next() => {
                    let Some(event) = event else {
                        return DriveResult::Failed("Subagent stream ended without a result".to_string());
                    };

                    if event_resets_watchdog(&event) {
                        refresh_inactivity_deadline(
                            watchdog,
                            &mut supervision_deadline,
                            Instant::now(),
                        );
                    }
                    self.observe_event(run_id, &event);
                    match event {
                        SessionEvent::Run(RunEvent::Complete(output)) => {

                            if let Some(report) = launch
                                .report_sink
                                .as_ref()
                                .and_then(mimir_tools::subagent_report::SubagentReportSink::report)
                            {
                                let summary = report.summary.clone();
                                return DriveResult::Completed {
                                    output: summary,
                                    report: Some(report),
                                };
                            }
                            if launch.role.is_some() {
                                let partial = output.message.display_text();
                                if first_unstructured_response.is_none() {
                                    first_unstructured_response = Some(partial);
                                    let correction = RunInput::continue_task(
                                        "Your response did not submit the required typed report. Call report_subagent_result now with the complete role-specific report; do not return prose.",
                                    );
                                    let correction = if let Some(window) = &launch.attempt.execution_window {
                                        correction.with_execution_window(window.clone())
                                    } else {
                                        correction
                                    };
                                    stream = agent.run_stream(correction);
                                    continue;
                                }
                                let first = first_unstructured_response.as_deref().unwrap_or_default();
                                let diagnostic = format!(
                                    "Initial response:\n{first}\n\nCorrective response:\n{partial}"
                                );
                                let diagnostic = mimir_types::text::truncate_end_with_marker(
                                    &diagnostic,
                                    FAILED_OUTPUT_PREVIEW_CHARS,
                                    "\n[partial output truncated]",
                                );
                                return DriveResult::Failed(format!(
                                    "Built-in subagent did not submit report_subagent_result after one corrective continuation.\nPartial output:\n{diagnostic}"
                                ));
                            }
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
                                return DriveResult::Completed { output: result, report: None };
                            }
                            if output.stop_reason == StopReason::Deadline {
                                return DriveResult::Deadline(
                                    "Subagent execution window reached its deadline".to_string(),
                                );
                            }

                            let partial = output.message.display_text();
                            let partial = if partial.trim().is_empty()
                                || contains_textual_tool_call(&partial)
                            {
                                String::new()
                            } else {
                                let partial = mimir_types::text::truncate_end_with_marker(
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

    fn observe_event(&self, run_id: &str, event: &SessionEvent) {
        self.update(run_id, |record| {
            if record.snapshot.status.is_terminal() {
                return;
            }
            match event {
                SessionEvent::Turn(mimir_agent::TurnEvent::Started { .. }) => {
                    record.snapshot.turns = record.snapshot.turns.saturating_add(1);
                    record.snapshot.activity = "thinking".to_string();
                }
                SessionEvent::Turn(mimir_agent::TurnEvent::ModelRequestStarted { .. }) => {
                    record.snapshot.activity = "waiting for model".to_string();
                }
                SessionEvent::Turn(mimir_agent::TurnEvent::ModelResponseStarted { .. }) => {
                    record.snapshot.activity = "model responding".to_string();
                }
                SessionEvent::Stream(mimir_agent::StreamEvent::TextDelta { text, .. }) => {
                    let text = text.trim();
                    if !text.is_empty() {
                        record.snapshot.activity =
                            mimir_types::text::truncate_end_with_marker(text, 120, "…");
                    }
                }
                SessionEvent::Tool(mimir_agent::ToolEvent::Started { presentation, .. }) => {
                    record.snapshot.tool_uses = record.snapshot.tool_uses.saturating_add(1);
                    record.snapshot.activity.clone_from(&presentation.title);
                }
                SessionEvent::Tool(mimir_agent::ToolEvent::Finished(tool)) if tool.is_error => {
                    record.snapshot.activity = format!("failed: {}", tool.presentation.title);
                }

                SessionEvent::Tool(mimir_agent::ToolEvent::Finished(tool))
                    if !tool.is_error
                        && matches!(
                            &tool.output_profile,
                            mimir_tools::ToolOutputProfile::FileChange(_)
                        ) =>
                {
                    let mimir_tools::ToolOutputProfile::FileChange(profile) = &tool.output_profile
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
                SessionEvent::Tool(mimir_agent::ToolEvent::Progress { text, .. }) => {
                    record.snapshot.activity.clone_from(text);
                }
                SessionEvent::Usage(mimir_agent::UsageEvent::Cumulative { cumulative, .. }) => {
                    record.snapshot.usage.clone_from(cumulative);
                    record.snapshot.tokens = record.snapshot.usage.total();
                }
                SessionEvent::Context(mimir_agent::ContextEvent::Snapshot(snapshot)) => {
                    record.snapshot.context_percent =
                        context_percent(snapshot.usage.used_prompt_tokens, snapshot.context_window);
                }
                SessionEvent::Context(mimir_agent::ContextEvent::Checkpoint(checkpoint)) => {
                    if checkpoint.phase == mimir_agent::HistoryCheckpointPhase::Applied {
                        record.snapshot.compactions = record.snapshot.compactions.saturating_add(1);
                    }
                    record.snapshot.activity = format!("{:?}", checkpoint.phase).to_lowercase();
                }

                SessionEvent::Run(RunEvent::ExecutionStarted(_)) => {
                    record.snapshot.remaining_after = None;
                    record.snapshot.activity = "execution started".to_string();
                }
                SessionEvent::Run(RunEvent::ExecutionFinished(summary)) => {
                    record.snapshot.remaining_after = summary.budget_limit_ms.map(|limit| {
                        Duration::from_millis(limit.saturating_sub(summary.consumed_ms))
                    });
                    record.snapshot.phase = "finished".to_string();
                    record.snapshot.activity =
                        format!("finished {:?}", summary.terminal_cause).to_lowercase();
                }

                SessionEvent::Run(RunEvent::Status(status)) => {
                    record.snapshot.activity.clone_from(status);
                }
                SessionEvent::Run(RunEvent::ModelAttemptReset(_)) => {
                    record.snapshot.activity = "reconnecting model stream".to_string();
                }

                SessionEvent::Run(RunEvent::ModelRetryScheduled(retry)) => {
                    record.snapshot.activity =
                        format!("model retry {}/{}", retry.attempt, retry.max_attempts);
                }
                _ => {}
            }
        });
    }

    fn update(&self, run_id: &str, update: impl FnOnce(&mut RunRecord)) -> bool {
        let mut state = self
            .inner
            .state
            .lock()
            .expect("subagent state lock poisoned");
        let Some(record) = state.records.get_mut(run_id) else {
            return false;
        };
        let before = record.snapshot.snapshot();
        update(record);
        let mut after = record.snapshot.snapshot();
        // Clock movement alone is not progress. Consumers sample timing when they render.
        after.elapsed = before.elapsed;
        after.remaining = before.remaining;
        if before != after {
            self.inner.changes.send_replace(());
        }
        true
    }

    fn finish_completed(
        &self,

        run_id: &str,
        output: String,

        report: Option<mimir_types::SubagentReport>,
        background: bool,
        session_id: &str,
    ) {
        self.finish(run_id, background, session_id, |record| {
            record.snapshot.status = SubagentStatus::Completed;
            let summary = output
                .lines()
                .find(|line| !line.trim().is_empty())
                .unwrap_or("completed");
            record.snapshot.activity =
                mimir_types::text::truncate_end_with_marker(summary, 120, "…");
            record.result = Some(output);

            record.report = report;
        });
    }

    fn finish_failed(&self, run_id: &str, error: String, background: bool, session_id: &str) {
        self.finish(run_id, background, session_id, |record| {
            record.snapshot.status = SubagentStatus::Failed;
            record.snapshot.activity =
                mimir_types::text::truncate_end_with_marker(&error, 120, "…");
            record.error = Some(error);
        });
    }

    fn finish_deadline(&self, run_id: &str, error: String, background: bool, session_id: &str) {
        self.finish(run_id, background, session_id, |record| {
            record.snapshot.status = SubagentStatus::Deadline;
            if !record.snapshot.activity.contains("deadline") {
                record.snapshot.activity = "deadline".to_string();
            }
            record.error = Some(error);
        });
    }

    fn finish_stopped(&self, run_id: &str, background: bool, session_id: &str) {
        self.finish(run_id, background, session_id, |record| {
            record.snapshot.status = SubagentStatus::Stopped;
            record.snapshot.activity = "stopped".to_string();
        });
    }
    fn finish_expired(&self, run_id: &str, background: bool, session_id: &str, stage: &str) {
        self.finish(run_id, background, session_id, |record| {
            mark_expired(record, stage);
        });
    }

    fn finish_limit_reached(
        &self,

        run_id: &str,
        background: bool,
        session_id: &str,
        watchdog: bool,
        stage: &str,
    ) {
        if watchdog {
            self.finish_failed(
                run_id,
                format!("Subagent stalled after 30 minutes without activity {stage}"),
                background,
                session_id,
            );
        } else {
            self.finish_expired(run_id, background, session_id, stage);
        }
    }

    fn finish(
        &self,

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
        record.snapshot.remaining_after = record
            .snapshot
            .execution_window
            .as_ref()
            .map(ExecutionWindow::remaining);

        update(record);
        record.snapshot.finished_after = Some(elapsed);
        record.snapshot.finished_at = Some(Instant::now());
        record.start.take();
        record.changes.send_replace(());

        let notify_parent = notify_parent && !record.completion_suppressed;

        let assignment_status = record.snapshot.status;
        let assignment_report = record.report.clone();

        let assignment_result = record.result.clone();
        let assignment_changed_files = record.changed_files.iter().cloned().collect();
        let assignment_usage = record.snapshot.usage.clone();
        let assignment_error = record.error.clone();
        state.assignments.finish(
            run_id,
            assignment_status,
            assignment_report,
            assignment_result,
            assignment_changed_files,
            assignment_usage,
            assignment_error,
        );
        if occupied_slot {
            state.running = state.running.saturating_sub(1);
        }
        if notify_parent {
            state.pending_completions.insert(run_id.to_string());
        }
        state.queued.retain(|queued_id| queued_id != run_id);
        state.prune_warm_agents();

        let mut admission = state.admit_queued();
        admission.changed = true;
        if notify_parent {
            admission.completions.insert(
                0,
                SubagentCompletion {
                    session_id: session_id.to_string(),
                    run_id: run_id.to_string(),
                },
            );
        }
        drop(state);

        self.persist_attempt(run_id);
        self.complete_admission(admission);
    }

    fn complete_admission(&self, admission: Admission) {
        for run_id in admission.terminalized {
            self.persist_attempt(&run_id);
        }
        self.notify_completions(admission.completions);
        if admission.changed {
            self.inner.changes.send_replace(());
        }
    }

    fn notify_completions(&self, completions: Vec<SubagentCompletion>) {
        for completion in completions {
            (self.inner.completion_sink)(completion);
        }
    }
}
fn supervision_deadline(
    semantic_deadline: Option<Instant>,
    admitted_at: Instant,
) -> (Instant, bool) {
    semantic_deadline.map_or_else(
        || (admitted_at + UNBOUNDED_WATCHDOG_TIMEOUT, true),
        |deadline| (deadline, false),
    )
}

fn refresh_inactivity_deadline(watchdog: bool, deadline: &mut Instant, activity_at: Instant) {
    if watchdog {
        *deadline = (*deadline).max(activity_at + UNBOUNDED_WATCHDOG_TIMEOUT);
    }
}

fn event_resets_watchdog(event: &SessionEvent) -> bool {
    !matches!(
        event,
        SessionEvent::Cache(_) | SessionEvent::Lifecycle(_) | SessionEvent::Usage(_)
    )
}

async fn sleep_until(deadline: Option<Instant>) {
    match deadline {
        Some(deadline) => tokio::time::sleep_until(deadline).await,
        None => std::future::pending().await,
    }
}

fn goal_owner(task_intent: &TaskIntent) -> Option<mimir_types::GoalId> {
    match task_intent {
        TaskIntent::Goal { goal } => Some(goal.id.clone()),
        _ => None,
    }
}

impl RunsState {
    fn prune_warm_agents(&mut self) {
        let limit = warm_agent_limit(self.max_concurrent);
        let mut warm = self
            .records
            .iter()
            .filter(|&(_run_id, record)| {
                record.snapshot.status.is_terminal()
                    && record
                        .retained
                        .as_ref()
                        .is_some_and(|retained| retained.agent.is_some())
            })
            .map(|(run_id, record)| {
                (
                    record
                        .snapshot
                        .finished_at
                        .unwrap_or(record.snapshot.queued_at),
                    run_id.clone(),
                )
            })
            .collect::<Vec<_>>();
        if warm.len() <= limit {
            return;
        }
        warm.sort_unstable();
        let evict = warm.len() - limit;
        for (_, run_id) in warm.into_iter().take(evict) {
            if let Some(retained) = self
                .records
                .get_mut(&run_id)
                .and_then(|record| record.retained.as_mut())
            {
                retained.agent = None;
            }
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "queued admission applies capacity and ownership policy in one scheduler transition"
    )]
    fn admit_queued(&mut self) -> Admission {
        let mut admission = Admission::default();
        let mut remaining = self.queued.len();
        while self.running < self.max_concurrent && remaining > 0 {
            remaining -= 1;
            let Some(run_id) = self.queued.pop_front() else {
                break;
            };
            let Some(record) = self.records.get(&run_id) else {
                continue;
            };
            if record.snapshot.status != SubagentStatus::Queued {
                continue;
            }
            if record
                .snapshot
                .execution_window
                .as_ref()
                .is_some_and(|window| window.remaining().is_zero())
            {
                let record = self
                    .records
                    .get_mut(&run_id)
                    .expect("queued subagent remains present while locked");
                mark_expired(record, "while queued");
                self.terminalize_queued(run_id, &mut admission);
                continue;
            }

            let dependencies = self.assignments.dependencies(&run_id);
            let dependency_attempts = dependencies
                .iter()
                .filter_map(|dependency| self.assignments.relation(dependency))
                .collect::<Vec<_>>();
            let blocked = dependency_attempts.iter().find_map(|dependency| {
                (dependency.status.is_terminal() && dependency.status != SubagentStatus::Completed)
                    .then(|| {
                        (
                            dependency.reference.worker_id.clone(),
                            format!("ended {}", dependency.status.label()),
                        )
                    })
            });
            if dependency_attempts.len() != dependencies.len() {
                let missing = dependencies
                    .iter()
                    .find(|dependency| self.assignments.relation(dependency).is_none())
                    .expect("dependency count differs only when one is unavailable");
                let error = format!(
                    "Subagent {run_id} was blocked because dependency '{} attempt {}' is unavailable",
                    missing.worker_id, missing.attempt
                );
                let record = self
                    .records
                    .get_mut(&run_id)
                    .expect("queued subagent remains present while locked");
                record.snapshot.status = SubagentStatus::Failed;
                record.snapshot.activity = "blocked by dependency".to_string();
                record.error = Some(error);
                self.terminalize_queued(run_id, &mut admission);
                continue;
            }
            if let Some((dependency, reason)) = blocked {
                let error = format!(
                    "Subagent {run_id} was blocked because dependency '{dependency}' {reason}"
                );
                let record = self
                    .records
                    .get_mut(&run_id)
                    .expect("queued subagent remains present while locked");
                record.snapshot.status = SubagentStatus::Failed;
                record.snapshot.activity = "blocked by dependency".to_string();
                record.snapshot.remaining_after = record
                    .snapshot
                    .execution_window
                    .as_ref()
                    .map(ExecutionWindow::remaining);
                record.error = Some(error);
                self.terminalize_queued(run_id, &mut admission);
                continue;
            }
            if dependency_attempts
                .iter()
                .any(|dependency| dependency.status != SubagentStatus::Completed)
            {
                self.queued.push_back(run_id);
                continue;
            }

            let dependency_results = dependency_attempts
                .into_iter()
                .map(|attempt| super::prompt::DependencyResult {
                    handle: attempt.reference.worker_id,
                    attempt: attempt.reference.attempt,
                    agent: attempt.agent,
                    description: attempt.description,
                    report: attempt.report,
                    result: attempt.result,
                    changed_files: attempt.changed_files,
                })
                .collect();
            let record = self
                .records
                .get_mut(&run_id)
                .expect("queued subagent remains present while locked");
            let Some(start) = record.start.take() else {
                continue;
            };
            record.dependency_results = dependency_results;
            record.snapshot.status = SubagentStatus::Running;
            self.assignments
                .set_status(&run_id, SubagentStatus::Running);
            let admitted_at = Instant::now();
            record.snapshot.started_at = Some(admitted_at);
            record.snapshot.activity = "starting".to_string();
            admission.changed = true;
            self.running = self.running.saturating_add(1);
            let _ = start.send(admitted_at);
        }
        admission
    }
}

impl RunsState {
    fn terminalize_queued(&mut self, run_id: String, admission: &mut Admission) {
        let (
            status,
            report,
            result,
            changed_files,
            usage,
            error,
            background,
            completion_suppressed,
        ) = {
            let record = self
                .records
                .get_mut(&run_id)
                .expect("queued subagent remains present while terminalizing");
            record.snapshot.finished_after = Some(record.snapshot.queued_at.elapsed());
            record.snapshot.finished_at = Some(Instant::now());
            record.start.take();
            record.changes.send_replace(());
            (
                record.snapshot.status,
                record.report.clone(),
                record.result.clone(),
                record.changed_files.iter().cloned().collect(),
                record.snapshot.usage.clone(),
                record.error.clone(),
                record.snapshot.background,
                record.completion_suppressed,
            )
        };
        self.assignments
            .finish(&run_id, status, report, result, changed_files, usage, error);
        if background && !completion_suppressed && self.pending_completions.insert(run_id.clone()) {
            admission.completions.push(SubagentCompletion {
                session_id: self.session_id.clone(),
                run_id: run_id.clone(),
            });
        }
        admission.terminalized.push(run_id);
        admission.changed = true;
        self.prune_warm_agents();
    }
}

fn mark_expired(record: &mut RunRecord, stage: &str) {
    record.snapshot.status = SubagentStatus::Deadline;
    record.snapshot.remaining_after = Some(Duration::ZERO);
    record.snapshot.activity = format!("deadline expired {stage}");
    record.error = Some(format!("Subagent execution window expired {stage}"));
}

const fn status_rank(status: SubagentStatus) -> u8 {
    match status {
        SubagentStatus::Running => 0,
        SubagentStatus::Queued => 1,
        SubagentStatus::Completed
        | SubagentStatus::Failed
        | SubagentStatus::Deadline
        | SubagentStatus::Stopped
        | SubagentStatus::Interrupted => 2,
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
        | SubagentStatus::Stopped
        | SubagentStatus::Interrupted => {}
        SubagentStatus::Queued | SubagentStatus::Running => return None,
    }
    let full = outcome
        .result
        .as_deref()
        .or(outcome.error.as_deref())
        .unwrap_or_default();
    let preview = mimir_types::text::take_chars(full, preview_chars);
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

    let mut completion =
        PromptCommandSubagentCompletion::from_run(outcome.snapshot.presentation(), preview)
            .with_changed_files(changed_files, omitted_changed_files)
            .with_result_truncated(truncated)
            .with_usage(outcome.usage.clone());
    if let Some(report) = outcome.report.clone() {
        completion = completion.with_report(report);
    }
    Some(completion)
}

impl RunRecord {
    fn outcome(&self) -> SubagentOutcome {
        SubagentOutcome {
            snapshot: self.snapshot.snapshot(),
            usage: self.snapshot.usage.clone(),
            result: self.result.clone(),
            error: self.error.clone(),
            changed_files: self.changed_files.iter().cloned().collect(),
            report: self.report.clone(),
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
            attempt: self.attempt,
            id: self.id.clone(),
            agent: self.agent.clone(),
            model: self.model.clone(),
            continued: self.continued,
            description: self.description.clone(),
            status: self.status,
            background: self.background,
            parent_invocation_id: self.parent_invocation_id.clone(),
            turns: self.turns,
            timeout: self.execution_window.as_ref().map(ExecutionWindow::total),
            remaining: self
                .remaining_after
                .or_else(|| {
                    self.execution_window
                        .as_ref()
                        .map(ExecutionWindow::remaining)
                })
                .map(display_duration),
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
            SubagentStatus::Interrupted => Self::Interrupted,
        }
    }
}

enum DriveResult {
    Completed {
        output: String,
        report: Option<mimir_types::SubagentReport>,
    },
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
