//! Session-scoped compression coordination and optimistic application.

#[cfg(test)]
use std::sync::atomic::{AtomicBool, AtomicUsize};
use std::sync::{
    Arc,
    atomic::{AtomicU64, Ordering},
};

use cersei_memory::{
    CompressionIntentStatus, RunLifecycleStatus, SessionAppendItem, SessionCompaction,
    SessionCompactionDetails, SessionCompactionOrigin, SessionCompressionIntent,
    SessionCompressionIntentTransitionOutcome, SessionProjectionSnapshot, SessionRevision,
    SessionRevisionAppendOutcome, SessionStore,
};
#[cfg(test)]
use cersei_provider::Provider;
use cersei_types::{CerseiError, Result};
use parking_lot::Mutex;
use tokio::{sync::mpsc, task::JoinHandle};
use tokio_util::sync::CancellationToken;

use crate::{
    Agent,
    events::{
        ContextEvent, HistoryCheckpointEvent, HistoryCheckpointOrder, HistoryCheckpointPhase,
        SessionEvent,
    },
};

const HARD_INTENT_CAS_ATTEMPTS: usize = 32;

static NEXT_COORDINATOR_EPOCH: AtomicU64 = AtomicU64::new(1);

use super::{
    policy::{
        CompressionPolicy, PreparedCheckpoint, automatic_fingerprint, fingerprint,
        prepare_checkpoint,
    },
    tool_summaries::ToolSummarySlots,
};

#[derive(Default)]
struct CoordinatorState {
    prepared: Option<PreparationJob>,
    hard_intent: Option<(String, HistoryCheckpointOrder)>,
}

struct PreparationJob {
    cancel: CancellationToken,
    handle: JoinHandle<Result<PreparedCheckpoint>>,

    intent_id: String,

    ordering: HistoryCheckpointOrder,
    source_run_id: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CheckpointApplyOutcome {
    Applied,
    Skipped,
    Cancelled,
    Stale,
}

/// Result of durably queueing manual history compression.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HardCompressionQueueOutcome {
    pub intent_id: String,

    pub ordering: HistoryCheckpointOrder,
    pub newly_queued: bool,
}

/// Owns one coalescing prepared checkpoint and per-tool summary slots.
pub(crate) struct HistoryCompressionCoordinator {
    execution_provider_id: String,
    execution_model: String,
    summary: Arc<crate::summary_runtime::SummaryRuntime>,
    epoch: u64,
    next_lifecycle: AtomicU64,
    state: Mutex<CoordinatorState>,
    tool_summaries: Arc<ToolSummarySlots>,
    #[cfg(test)]
    force_stale_apply_once: AtomicBool,

    #[cfg(test)]
    force_spurious_stale_attempts: AtomicUsize,
}

impl HistoryCompressionCoordinator {
    pub(crate) fn new(
        execution_provider_id: String,
        execution_model: String,
        summary: Arc<crate::summary_runtime::SummaryRuntime>,
    ) -> Self {
        Self {
            execution_provider_id,
            execution_model,
            summary,
            epoch: NEXT_COORDINATOR_EPOCH
                .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |epoch| {
                    epoch.checked_add(1)
                })
                .expect("history checkpoint coordinator epoch exhausted"),
            next_lifecycle: AtomicU64::new(1),
            state: Mutex::new(CoordinatorState::default()),
            tool_summaries: Arc::new(ToolSummarySlots::default()),
            #[cfg(test)]
            force_stale_apply_once: AtomicBool::new(false),

            #[cfg(test)]
            force_spurious_stale_attempts: AtomicUsize::new(0),
        }
    }
    fn next_ordering(&self) -> HistoryCheckpointOrder {
        let lifecycle = self
            .next_lifecycle
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |next| {
                next.checked_add(1)
            })
            .expect("history checkpoint lifecycle ordering exhausted");
        HistoryCheckpointOrder::live(self.epoch, lifecycle)
    }

    fn hard_intent_ordering(&self, intent_id: &str) -> HistoryCheckpointOrder {
        let mut state = self.state.lock();
        if let Some((tracked_id, ordering)) = state.hard_intent.as_ref()
            && tracked_id == intent_id
        {
            return *ordering;
        }
        let ordering = self.next_ordering();
        state.hard_intent = Some((intent_id.to_string(), ordering));
        ordering
    }

    #[cfg(test)]
    fn force_stale_apply_once(&self) {
        self.force_stale_apply_once.store(true, Ordering::SeqCst);
    }

    #[cfg(test)]
    fn force_spurious_stale_attempts(&self, attempts: usize) {
        self.force_spurious_stale_attempts
            .store(attempts, Ordering::SeqCst);
    }

    pub(crate) fn schedule_tool_summary(
        &self,
        tool_call_id: String,
        tool_name: String,
        projection: &crate::ToolOutputProjection,
    ) {
        self.tool_summaries.schedule(
            tool_call_id,
            tool_name,
            projection,
            Arc::clone(&self.summary),
        );
    }

    pub(crate) async fn prepare_after_completed_run(
        &self,
        memory: Arc<dyn SessionStore>,
        session_id: String,
        source_run_id: String,
    ) -> Result<()> {
        loop {
            let revision = memory.session_revision(&session_id).await?;
            let snapshot = memory
                .project_session(&session_id, revision.active_leaf.to_target())
                .await?;
            if !snapshot.run_lifecycles.iter().any(|run| {
                run.run_id == source_run_id && run.status == RunLifecycleStatus::Completed
            }) || automatic_disposition(&snapshot, &source_run_id).is_some()
            {
                return Ok(());
            }

            let intent_id = format!("automatic-compression-{}", uuid::Uuid::new_v4());
            let queued = SessionCompressionIntent::automatic_queued(
                intent_id.clone(),
                source_run_id.clone(),
                revision.clone(),
                revision.active_leaf.clone(),
            );
            match memory
                .append_entries_if_revision(
                    &session_id,
                    &revision,
                    &[SessionAppendItem::CompressionIntent(queued)],
                )
                .await
                .map_err(CerseiError::from)?
            {
                SessionRevisionAppendOutcome::Stale { .. } => continue,
                SessionRevisionAppendOutcome::Appended(_) => {
                    let revision = memory.session_revision(&session_id).await?;
                    let snapshot = memory
                        .project_session(&session_id, revision.active_leaf.to_target())
                        .await?;
                    self.launch_automatic_preparation(snapshot, intent_id, source_run_id);
                    return Ok(());
                }
            }
        }
    }

    fn launch_automatic_preparation(
        &self,
        snapshot: Arc<SessionProjectionSnapshot>,
        intent_id: String,
        source_run_id: String,
    ) {
        let mut state = self.state.lock();
        if state
            .prepared
            .as_ref()
            .is_some_and(|job| job.intent_id == intent_id)
        {
            return;
        }
        if let Some(job) = state.prepared.take() {
            job.cancel.cancel();
            job.handle.abort();
        }
        let cancel = CancellationToken::new();
        let task_cancel = cancel.clone();
        let ordering = self.next_ordering();
        let fingerprint = automatic_fingerprint(
            &self.execution_provider_id,
            &self.execution_model,
            self.summary.provider_id(),
            self.summary.model(),
        );
        let summary = Arc::clone(&self.summary);
        let preparation_source_run_id = source_run_id.clone();
        let tool_summaries = Arc::clone(&self.tool_summaries);
        let handle = tokio::spawn(async move {
            if task_cancel.is_cancelled() {
                return Err(CerseiError::Cancelled);
            }
            let summaries = tool_summaries
                .collect_for_preparation(&snapshot, summary, &task_cancel)
                .await
                .ok_or(CerseiError::Cancelled)?;
            let mut prepared = prepare_checkpoint(
                &snapshot,
                preparation_source_run_id,
                CompressionPolicy::Normal,
                fingerprint,
                &summaries,
            );
            prepared.ordering = ordering;
            if task_cancel.is_cancelled() {
                return Err(CerseiError::Cancelled);
            }
            Ok(prepared)
        });
        state.prepared = Some(PreparationJob {
            cancel,
            handle,
            intent_id,
            ordering,
            source_run_id,
        });
    }

    pub(crate) fn cancel_preparation(&self) {
        if let Some(job) = self.state.lock().prepared.take() {
            job.cancel.cancel();
            job.handle.abort();
        }
    }

    pub(crate) fn cancel_all(&self) {
        self.cancel_preparation();
        self.tool_summaries.cancel_all();
    }

    pub(crate) async fn queue_hard_intent(
        &self,
        memory: &Arc<dyn SessionStore>,
        session_id: &str,
    ) -> Result<HardCompressionQueueOutcome> {
        loop {
            let revision = memory.session_revision(session_id).await?;
            let snapshot = memory
                .project_session(session_id, revision.active_leaf.to_target())
                .await?;

            if snapshot.revision() != revision {
                continue;
            }
            if let Some(intent) = pending_hard_intent(&snapshot) {
                let ordering = self.hard_intent_ordering(&intent.intent_id);
                return Ok(HardCompressionQueueOutcome {
                    intent_id: intent.intent_id.clone(),
                    ordering,
                    newly_queued: false,
                });
            }
            if let Some(intent) = pending_automatic_intent(&snapshot) {
                self.cancel_preparation();
                let terminal = SessionCompressionIntent::cancelled(
                    intent.intent_id.clone(),
                    Some("superseded by queued hard compression".to_string()),
                );
                let _ = memory
                    .terminalize_compression_intent(session_id, &terminal)
                    .await
                    .map_err(CerseiError::from)?;
                continue;
            }
            self.cancel_preparation();
            let intent_id = format!("compression-{}", uuid::Uuid::new_v4());
            let entries = [SessionAppendItem::CompressionIntent(
                SessionCompressionIntent::queued(
                    intent_id.clone(),
                    revision.clone(),
                    revision.active_leaf.clone(),
                ),
            )];
            match memory
                .append_entries_if_revision(session_id, &revision, &entries)
                .await
                .map_err(CerseiError::from)?
            {
                SessionRevisionAppendOutcome::Appended(_) => {
                    let ordering = self.hard_intent_ordering(&intent_id);
                    return Ok(HardCompressionQueueOutcome {
                        intent_id,
                        ordering,
                        newly_queued: true,
                    });
                }
                SessionRevisionAppendOutcome::Stale { .. } => continue,
            }
        }
    }

    pub(crate) async fn cancel_hard_intent(
        &self,
        memory: &Arc<dyn SessionStore>,
        session_id: &str,
    ) -> Result<bool> {
        let revision = memory.session_revision(session_id).await?;
        let snapshot = memory
            .project_session(session_id, revision.active_leaf.to_target())
            .await?;
        let Some(intent) = pending_hard_intent(&snapshot) else {
            return Ok(false);
        };
        self.cancel_preparation();
        let terminal = SessionCompressionIntent::cancelled(
            intent.intent_id.clone(),
            Some("cancelled before the next task".to_string()),
        );
        match memory
            .terminalize_compression_intent(session_id, &terminal)
            .await
            .map_err(CerseiError::from)?
        {
            SessionCompressionIntentTransitionOutcome::Appended(_) => Ok(true),
            SessionCompressionIntentTransitionOutcome::AlreadyResolved(_)
            | SessionCompressionIntentTransitionOutcome::NotActive => Ok(false),
        }
    }

    pub(crate) async fn synchronize_before_task(
        &self,
        agent: &Agent,
        event_tx: &mpsc::Sender<SessionEvent>,
        run_cancel: &CancellationToken,
        graceful_cancel: &CancellationToken,
    ) -> Result<()> {
        let Some(memory) = agent.integrations.memory.as_ref() else {
            return Ok(());
        };
        let session_id = agent.session_id();

        let mut saw_hard_intent = false;
        let mut hard_intent_attempts = 0usize;
        loop {
            let revision = memory.session_revision(session_id).await?;
            let snapshot = memory
                .project_session(session_id, revision.active_leaf.to_target())
                .await?;
            let Some(intent) = pending_hard_intent(&snapshot) else {
                if saw_hard_intent {
                    return Ok(());
                }
                break;
            };

            let ordering = self.hard_intent_ordering(&intent.intent_id);
            emit_checkpoint(
                agent,
                event_tx,
                CompressionPolicy::Hard.origin(),
                HistoryCheckpointPhase::Synchronizing,
                ordering,
                None,
                Some(intent.intent_id.clone()),
                None,
            )
            .await;

            if !hard_intent_is_immediate(&snapshot, intent) {
                let terminal = SessionCompressionIntent::skipped(
                    intent.intent_id.clone(),
                    "session changed after hard compression was queued",
                );
                let _ = memory
                    .terminalize_compression_intent(session_id, &terminal)
                    .await
                    .map_err(CerseiError::from)?;
                emit_checkpoint(
                    agent,
                    event_tx,
                    CompressionPolicy::Hard.origin(),
                    HistoryCheckpointPhase::Skipped,
                    ordering,
                    None,
                    Some(intent.intent_id.clone()),
                    Some("session changed after hard compression was queued".to_string()),
                )
                .await;
                return Ok(());
            }
            saw_hard_intent = true;
            self.cancel_preparation();
            emit_checkpoint(
                agent,
                event_tx,
                CompressionPolicy::Hard.origin(),
                HistoryCheckpointPhase::Preparing,
                ordering,
                None,
                Some(intent.intent_id.clone()),
                None,
            )
            .await;
            let source_run_id = latest_completed_run_id(&snapshot).unwrap_or_default();
            let mut prepared = prepare_checkpoint(
                &snapshot,
                source_run_id.clone(),
                CompressionPolicy::Hard,
                fingerprint(
                    agent.provider.name(),
                    agent.model.model.as_deref().unwrap_or("default"),
                    CompressionPolicy::Hard,
                ),
                &std::collections::HashMap::new(),
            );
            prepared.ordering = ordering;
            emit_checkpoint(
                agent,
                event_tx,
                CompressionPolicy::Hard.origin(),
                HistoryCheckpointPhase::Running,
                ordering,
                Some(source_run_id.clone()),
                Some(intent.intent_id.clone()),
                None,
            )
            .await;

            let outcome = self
                .apply_with_cancellation(
                    agent,
                    event_tx,
                    prepared,
                    Some(intent.intent_id.clone()),
                    run_cancel,
                    graceful_cancel,
                )
                .await?;
            match outcome {
                CheckpointApplyOutcome::Applied | CheckpointApplyOutcome::Skipped => return Ok(()),
                CheckpointApplyOutcome::Cancelled => return Err(CerseiError::Cancelled),
                CheckpointApplyOutcome::Stale => {
                    hard_intent_attempts = hard_intent_attempts.saturating_add(1);
                    if hard_intent_attempts >= HARD_INTENT_CAS_ATTEMPTS {
                        let reason = format!(
                            "hard compression intent retry limit ({HARD_INTENT_CAS_ATTEMPTS}) exceeded before the task boundary"
                        );
                        let terminal = SessionCompressionIntent::failed(
                            intent.intent_id.clone(),
                            reason.clone(),
                        );
                        match memory
                            .terminalize_compression_intent(session_id, &terminal)
                            .await
                            .map_err(CerseiError::from)?
                        {
                            SessionCompressionIntentTransitionOutcome::Appended(_)
                            | SessionCompressionIntentTransitionOutcome::NotActive => {
                                emit_checkpoint(
                                    agent,
                                    event_tx,
                                    CompressionPolicy::Hard.origin(),
                                    HistoryCheckpointPhase::Failed,
                                    ordering,
                                    Some(source_run_id.clone()),
                                    Some(intent.intent_id.clone()),
                                    Some(reason.clone()),
                                )
                                .await;
                                return Err(CerseiError::Config(reason));
                            }
                            SessionCompressionIntentTransitionOutcome::AlreadyResolved(status) => {
                                let phase = match status {
                                    CompressionIntentStatus::Applied => {
                                        HistoryCheckpointPhase::Applied
                                    }
                                    CompressionIntentStatus::Skipped => {
                                        HistoryCheckpointPhase::Skipped
                                    }
                                    CompressionIntentStatus::Cancelled => {
                                        HistoryCheckpointPhase::Cancelled
                                    }
                                    CompressionIntentStatus::Failed => {
                                        HistoryCheckpointPhase::Failed
                                    }
                                    CompressionIntentStatus::Queued => {
                                        HistoryCheckpointPhase::Failed
                                    }
                                };
                                emit_checkpoint(
                                    agent,
                                    event_tx,
                                    CompressionPolicy::Hard.origin(),
                                    phase,
                                    ordering,
                                    Some(source_run_id.clone()),
                                    Some(intent.intent_id.clone()),
                                    Some(reason.clone()),
                                )
                                .await;
                                return resolved_intent_result(status, &reason);
                            }
                        }
                    }
                    tokio::task::yield_now().await;
                }
            }
        }

        if self.state.lock().prepared.is_none() {
            let revision = memory.session_revision(session_id).await?;
            let snapshot = memory
                .project_session(session_id, revision.active_leaf.to_target())
                .await?;
            if let Some(intent) = pending_automatic_intent(&snapshot) {
                let source_run_id = intent.source_run_id.clone().unwrap_or_default();
                if automatic_intent_is_immediate(&snapshot, intent)
                    && latest_completed_run_id(&snapshot).as_deref() == Some(&source_run_id)
                {
                    self.launch_automatic_preparation(
                        Arc::clone(&snapshot),
                        intent.intent_id.clone(),
                        source_run_id,
                    );
                } else {
                    let terminal = SessionCompressionIntent::skipped(
                        intent.intent_id.clone(),
                        "session changed after automatic compression was prepared",
                    );
                    let _ = memory
                        .terminalize_compression_intent(session_id, &terminal)
                        .await
                        .map_err(CerseiError::from)?;
                    return Ok(());
                }
            } else if let Some(source_run_id) = automatic_checkpoint_due(&snapshot) {
                self.prepare_after_completed_run(
                    Arc::clone(memory),
                    session_id.to_string(),
                    source_run_id,
                )
                .await?;
            }
        }

        let Some(job) = self.state.lock().prepared.take() else {
            return Ok(());
        };
        emit_checkpoint(
            agent,
            event_tx,
            CompressionPolicy::Normal.origin(),
            HistoryCheckpointPhase::Synchronizing,
            job.ordering,
            Some(job.source_run_id.clone()),
            Some(job.intent_id.clone()),
            None,
        )
        .await;
        emit_checkpoint(
            agent,
            event_tx,
            CompressionPolicy::Normal.origin(),
            HistoryCheckpointPhase::Waiting,
            job.ordering,
            Some(job.source_run_id.clone()),
            Some(job.intent_id.clone()),
            None,
        )
        .await;
        let prepared_result: Result<PreparedCheckpoint> = tokio::select! {
            result = job.handle => result
                .map_err(|error| CerseiError::Config(format!("history preparation task failed: {error}")))
                .and_then(std::convert::identity),
            () = graceful_cancel.cancelled() => {
                job.cancel.cancel();
                emit_checkpoint(
                    agent,
                    event_tx,
                    CompressionPolicy::Normal.origin(),
                    HistoryCheckpointPhase::Cancelled,

                    job.ordering,
                    Some(job.source_run_id.clone()),
                    Some(job.intent_id.clone()),
                    Some("cancelled while waiting for checkpoint preparation".to_string()),
                ).await;
                terminalize_automatic(
                    agent,
                    &job.intent_id,
                    CompressionIntentStatus::Cancelled,
                    "cancelled while waiting for checkpoint preparation",
                ).await?;
                return Err(CerseiError::Cancelled);
            }
            () = run_cancel.cancelled() => {
                job.cancel.cancel();
                emit_checkpoint(
                    agent,
                    event_tx,
                    CompressionPolicy::Normal.origin(),
                    HistoryCheckpointPhase::Cancelled,

                    job.ordering,
                    Some(job.source_run_id.clone()),
                    Some(job.intent_id.clone()),
                    Some("cancelled while waiting for checkpoint preparation".to_string()),
                ).await;
                terminalize_automatic(
                    agent,
                    &job.intent_id,
                    CompressionIntentStatus::Cancelled,
                    "cancelled while waiting for checkpoint preparation",
                ).await?;
                return Err(CerseiError::Cancelled);
            }
            () = agent.runtime.cancel_token.cancelled() => {
                job.cancel.cancel();
                emit_checkpoint(
                    agent,
                    event_tx,
                    CompressionPolicy::Normal.origin(),
                    HistoryCheckpointPhase::Cancelled,

                    job.ordering,
                    Some(job.source_run_id.clone()),
                    Some(job.intent_id.clone()),
                    Some("cancelled while waiting for checkpoint preparation".to_string()),
                ).await;
                terminalize_automatic(
                    agent,
                    &job.intent_id,
                    CompressionIntentStatus::Cancelled,
                    "cancelled while waiting for checkpoint preparation",
                ).await?;
                return Err(CerseiError::Cancelled);
            }
        };
        let prepared = match prepared_result {
            Ok(prepared) => prepared,
            Err(error) => {
                emit_checkpoint(
                    agent,
                    event_tx,
                    CompressionPolicy::Normal.origin(),
                    HistoryCheckpointPhase::Failed,
                    job.ordering,
                    Some(job.source_run_id.clone()),
                    Some(job.intent_id.clone()),
                    Some(error.to_string()),
                )
                .await;
                terminalize_automatic(
                    agent,
                    &job.intent_id,
                    CompressionIntentStatus::Failed,
                    &error.to_string(),
                )
                .await?;
                return Err(error);
            }
        };
        emit_checkpoint(
            agent,
            event_tx,
            CompressionPolicy::Normal.origin(),
            HistoryCheckpointPhase::Running,
            prepared.ordering,
            Some(prepared.source_run_id.clone()),
            Some(job.intent_id.clone()),
            None,
        )
        .await;

        let outcome = self
            .apply_with_cancellation(
                agent,
                event_tx,
                prepared,
                Some(job.intent_id),
                run_cancel,
                graceful_cancel,
            )
            .await?;
        if outcome == CheckpointApplyOutcome::Cancelled {
            return Err(CerseiError::Cancelled);
        }
        Ok(())
    }

    pub(crate) async fn recover_overflow(
        &self,
        agent: &Agent,
        event_tx: &mpsc::Sender<SessionEvent>,
        run_cancel: &CancellationToken,
        graceful_cancel: &CancellationToken,
    ) -> Result<bool> {
        let Some(memory) = agent.integrations.memory.as_ref() else {
            return Ok(false);
        };

        let ordering = self.next_ordering();
        let session_id = agent.session_id();
        let revision = memory.session_revision(session_id).await?;
        let snapshot = memory
            .project_session(session_id, revision.active_leaf.to_target())
            .await?;
        let Some(source_run_id) = latest_run_id(&snapshot) else {
            emit_checkpoint_without_source(
                agent,
                event_tx,
                CompressionPolicy::Overflow.origin(),
                HistoryCheckpointPhase::Skipped,
                ordering,
                Some("no persisted conversation boundary is available".to_string()),
            )
            .await;
            return Ok(false);
        };
        emit_checkpoint(
            agent,
            event_tx,
            CompressionPolicy::Overflow.origin(),
            HistoryCheckpointPhase::Synchronizing,
            ordering,
            Some(source_run_id.clone()),
            None,
            None,
        )
        .await;

        emit_checkpoint(
            agent,
            event_tx,
            CompressionPolicy::Overflow.origin(),
            HistoryCheckpointPhase::Preparing,
            ordering,
            Some(source_run_id.clone()),
            None,
            None,
        )
        .await;
        let summaries = self.tool_summaries.collect_ready(&snapshot);
        let mut prepared = prepare_checkpoint(
            &snapshot,
            source_run_id,
            CompressionPolicy::Overflow,
            fingerprint(
                agent.provider.name(),
                agent.model.model.as_deref().unwrap_or("default"),
                CompressionPolicy::Overflow,
            ),
            &summaries,
        );
        prepared.ordering = ordering;
        emit_checkpoint(
            agent,
            event_tx,
            CompressionPolicy::Overflow.origin(),
            HistoryCheckpointPhase::Running,
            ordering,
            Some(prepared.source_run_id.clone()),
            None,
            None,
        )
        .await;

        let outcome = self
            .apply_with_cancellation(agent, event_tx, prepared, None, run_cancel, graceful_cancel)
            .await?;
        Ok(outcome == CheckpointApplyOutcome::Applied)
    }

    async fn apply_with_cancellation(
        &self,
        agent: &Agent,
        event_tx: &mpsc::Sender<SessionEvent>,
        prepared: PreparedCheckpoint,
        intent_id: Option<String>,
        run_cancel: &CancellationToken,
        graceful_cancel: &CancellationToken,
    ) -> Result<CheckpointApplyOutcome> {
        if !prepared.effective {
            return terminal_without_compaction(
                agent,
                event_tx,
                &prepared.source_revision,
                prepared.origin,
                prepared.ordering,
                prepared.source_run_id,
                intent_id,
                CompressionIntentStatus::Skipped,
                "prepared checkpoint would not reduce history",
            )
            .await;
        }
        let policy = match prepared.origin {
            SessionCompactionOrigin::AutomaticTaskBoundary => CompressionPolicy::Normal,
            SessionCompactionOrigin::ManualQueued => CompressionPolicy::Hard,
            SessionCompactionOrigin::OverflowGuard => CompressionPolicy::Overflow,
        };
        let live_fingerprint = if policy == CompressionPolicy::Normal {
            automatic_fingerprint(
                &self.execution_provider_id,
                &self.execution_model,
                self.summary.provider_id(),
                self.summary.model(),
            )
        } else {
            fingerprint(&self.execution_provider_id, &self.execution_model, policy)
        };
        if prepared.fingerprint != live_fingerprint {
            return terminal_without_compaction(
                agent,
                event_tx,
                &prepared.source_revision,
                prepared.origin,
                prepared.ordering,
                prepared.source_run_id,
                intent_id,
                CompressionIntentStatus::Skipped,
                "provider/model/policy fingerprint changed",
            )
            .await;
        }
        if run_cancel.is_cancelled()
            || graceful_cancel.is_cancelled()
            || agent.runtime.cancel_token.is_cancelled()
        {
            return terminal_without_compaction(
                agent,
                event_tx,
                &prepared.source_revision,
                prepared.origin,
                prepared.ordering,
                prepared.source_run_id,
                intent_id,
                CompressionIntentStatus::Cancelled,
                "cancelled before checkpoint application",
            )
            .await;
        }

        let Some(memory) = agent.integrations.memory.as_ref() else {
            return Ok(CheckpointApplyOutcome::Skipped);
        };
        let details = SessionCompactionDetails {
            origin: Some(prepared.origin),
            source_run_id: Some(prepared.source_run_id.clone()),
            source_revision: Some(prepared.source_revision.clone()),
            source_boundary: Some(prepared.source_boundary.clone()),
            policy_fingerprint: Some(prepared.fingerprint.clone()),
            output_retention: Some(prepared.retention),
            ..SessionCompactionDetails::default()
        };
        let mut entries = vec![SessionAppendItem::Compaction(SessionCompaction {
            summary: prepared.summary,
            first_kept_entry_id: prepared.first_kept_entry_id,
            tokens_before: prepared.tokens_before,
            details: Some(details),
        })];
        if let Some(intent_id) = intent_id.as_ref() {
            entries.push(SessionAppendItem::CompressionIntent(
                SessionCompressionIntent::applied(intent_id.clone()),
            ));
        }
        #[cfg(test)]
        if self.force_stale_apply_once.swap(false, Ordering::SeqCst) {
            memory
                .append_entries(
                    agent.session_id(),
                    cersei_memory::SessionAppendParent::Active,
                    &[SessionAppendItem::Message(
                        cersei_types::Message::assistant("concurrent completed-task update"),
                    )],
                )
                .await
                .map_err(CerseiError::from)?;
        }

        #[cfg(test)]
        if self
            .force_spurious_stale_attempts
            .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |attempts| {
                attempts.checked_sub(1)
            })
            .is_ok()
        {
            return Ok(CheckpointApplyOutcome::Stale);
        }

        let outcome = memory
            .append_entries_if_revision(agent.session_id(), &prepared.source_revision, &entries)
            .await
            .map_err(CerseiError::from)?;
        match outcome {
            SessionRevisionAppendOutcome::Stale { .. } => {
                if prepared.origin == SessionCompactionOrigin::AutomaticTaskBoundary
                    && let Some(intent_id) = intent_id.as_ref()
                {
                    terminalize_automatic(
                        agent,
                        intent_id,
                        CompressionIntentStatus::Skipped,
                        "session revision or active leaf changed",
                    )
                    .await?;
                }
                emit_checkpoint(
                    agent,
                    event_tx,
                    prepared.origin,
                    HistoryCheckpointPhase::Skipped,
                    prepared.ordering,
                    Some(prepared.source_run_id),
                    intent_id,
                    Some("session revision or active leaf changed".to_string()),
                )
                .await;
                Ok(CheckpointApplyOutcome::Stale)
            }
            SessionRevisionAppendOutcome::Appended(_) => {
                debug_assert!(
                    prepared
                        .rendered_tool_summary_ids
                        .iter()
                        .all(|id| prepared.compacted_tool_result_ids.contains(id))
                );
                self.tool_summaries
                    .finalize_checkpoint(&prepared.compacted_tool_result_ids);
                let target = memory.active_leaf_target(agent.session_id()).await?;
                let projection = memory.project_session(agent.session_id(), target).await?;
                agent
                    .conversation
                    .messages
                    .lock()
                    .clone_from(&projection.model_messages);
                *agent.conversation.cumulative_usage.lock() =
                    crate::conversation::persisted_usage_from_messages(&projection.model_messages);
                agent.restore_status_state(&projection.model_messages);
                crate::runner::history::restore_session_projection(agent, &projection).await?;
                agent
                    .runtime
                    .tool_runtime
                    .clear_session_file_state(agent.session_id());
                emit_checkpoint(
                    agent,
                    event_tx,
                    prepared.origin,
                    HistoryCheckpointPhase::Applied,
                    prepared.ordering,
                    Some(prepared.source_run_id),
                    intent_id,
                    None,
                )
                .await;
                emit(
                    agent,
                    event_tx,
                    SessionEvent::Context(ContextEvent::Projection(projection)),
                )
                .await;
                Ok(CheckpointApplyOutcome::Applied)
            }
        }
    }
}

fn latest_completed_run_id(snapshot: &SessionProjectionSnapshot) -> Option<String> {
    snapshot
        .run_lifecycles
        .iter()
        .rev()
        .find(|run| run.status == RunLifecycleStatus::Completed)
        .map(|run| run.run_id.clone())
}
fn latest_run_id(snapshot: &SessionProjectionSnapshot) -> Option<String> {
    snapshot.run_lifecycles.last().map(|run| run.run_id.clone())
}

fn pending_hard_intent(snapshot: &SessionProjectionSnapshot) -> Option<&SessionCompressionIntent> {
    snapshot
        .pending_compression_intents
        .iter()
        .rev()
        .find(|intent| {
            intent
                .origin
                .unwrap_or(SessionCompactionOrigin::ManualQueued)
                == SessionCompactionOrigin::ManualQueued
        })
}

fn pending_automatic_intent(
    snapshot: &SessionProjectionSnapshot,
) -> Option<&SessionCompressionIntent> {
    snapshot
        .pending_compression_intents
        .iter()
        .rev()
        .find(|intent| intent.origin == Some(SessionCompactionOrigin::AutomaticTaskBoundary))
}

fn automatic_disposition<'a>(
    snapshot: &'a SessionProjectionSnapshot,
    source_run_id: &str,
) -> Option<&'a SessionCompressionIntent> {
    snapshot.compression_intents.iter().rev().find(|intent| {
        intent.origin == Some(SessionCompactionOrigin::AutomaticTaskBoundary)
            && intent.source_run_id.as_deref() == Some(source_run_id)
    })
}

fn automatic_checkpoint_due(snapshot: &SessionProjectionSnapshot) -> Option<String> {
    let source_run_id = latest_completed_run_id(snapshot)?;
    if automatic_disposition(snapshot, &source_run_id).is_some() {
        return None;
    }
    let checkpoint_covers_run = snapshot.projected_entries.iter().rev().find_map(|entry| {
        let cersei_memory::ProjectedSessionEntry::Compaction(compaction) = entry else {
            return None;
        };
        compaction
            .compaction
            .details
            .as_ref()
            .and_then(|details| details.source_run_id.as_deref())
    }) == Some(source_run_id.as_str());
    (!checkpoint_covers_run).then_some(source_run_id)
}

fn automatic_intent_is_immediate(
    snapshot: &SessionProjectionSnapshot,
    intent: &SessionCompressionIntent,
) -> bool {
    hard_intent_is_immediate(snapshot, intent)
}

async fn terminalize_automatic(
    agent: &Agent,
    intent_id: &str,
    status: CompressionIntentStatus,
    reason: &str,
) -> Result<()> {
    let Some(memory) = agent.integrations.memory.as_ref() else {
        return Ok(());
    };
    let terminal = match status {
        CompressionIntentStatus::Skipped => SessionCompressionIntent::skipped(intent_id, reason),
        CompressionIntentStatus::Failed => SessionCompressionIntent::failed(intent_id, reason),
        CompressionIntentStatus::Cancelled => {
            SessionCompressionIntent::cancelled(intent_id, Some(reason.to_string()))
        }
        CompressionIntentStatus::Applied | CompressionIntentStatus::Queued => return Ok(()),
    };
    let _ = memory
        .terminalize_compression_intent(agent.session_id(), &terminal)
        .await
        .map_err(CerseiError::from)?;
    Ok(())
}
fn hard_intent_is_immediate(
    snapshot: &SessionProjectionSnapshot,
    intent: &SessionCompressionIntent,
) -> bool {
    let (Some(source_revision), Some(source_boundary)) =
        (&intent.source_revision, &intent.source_boundary)
    else {
        return false;
    };
    source_revision.active_leaf == *source_boundary
        && source_revision.generation.checked_add(1) == Some(snapshot.generation)
}

fn resolved_intent_result(status: CompressionIntentStatus, failure_reason: &str) -> Result<()> {
    match status {
        CompressionIntentStatus::Applied | CompressionIntentStatus::Skipped => Ok(()),
        CompressionIntentStatus::Cancelled => Err(CerseiError::Cancelled),
        CompressionIntentStatus::Failed => Err(CerseiError::Config(failure_reason.to_string())),
        CompressionIntentStatus::Queued => Err(CerseiError::Config(
            "hard compression intent remained queued after atomic terminalization".to_string(),
        )),
    }
}

async fn terminal_without_compaction(
    agent: &Agent,
    event_tx: &mpsc::Sender<SessionEvent>,
    _source_revision: &SessionRevision,
    origin: SessionCompactionOrigin,

    ordering: HistoryCheckpointOrder,
    source_run_id: String,
    intent_id: Option<String>,
    status: CompressionIntentStatus,
    reason: &str,
) -> Result<CheckpointApplyOutcome> {
    let phase = match status {
        CompressionIntentStatus::Skipped => HistoryCheckpointPhase::Skipped,
        CompressionIntentStatus::Failed => HistoryCheckpointPhase::Failed,
        CompressionIntentStatus::Cancelled => HistoryCheckpointPhase::Cancelled,
        CompressionIntentStatus::Applied => HistoryCheckpointPhase::Applied,
        CompressionIntentStatus::Queued => HistoryCheckpointPhase::Preparing,
    };
    let outcome = match status {
        CompressionIntentStatus::Cancelled => CheckpointApplyOutcome::Cancelled,
        CompressionIntentStatus::Skipped | CompressionIntentStatus::Failed => {
            CheckpointApplyOutcome::Skipped
        }
        CompressionIntentStatus::Applied | CompressionIntentStatus::Queued => {
            CheckpointApplyOutcome::Skipped
        }
    };
    if let Some(intent_id) = intent_id.as_ref()
        && let Some(memory) = agent.integrations.memory.as_ref()
    {
        let intent = match status {
            CompressionIntentStatus::Skipped => {
                SessionCompressionIntent::skipped(intent_id.clone(), reason)
            }
            CompressionIntentStatus::Failed => {
                SessionCompressionIntent::failed(intent_id.clone(), reason)
            }
            CompressionIntentStatus::Cancelled => {
                SessionCompressionIntent::cancelled(intent_id.clone(), Some(reason.to_string()))
            }
            CompressionIntentStatus::Applied | CompressionIntentStatus::Queued => {
                return Ok(outcome);
            }
        };
        let _ = memory
            .terminalize_compression_intent(agent.session_id(), &intent)
            .await
            .map_err(CerseiError::from)?;
    }
    emit_checkpoint(
        agent,
        event_tx,
        origin,
        phase,
        ordering,
        Some(source_run_id),
        intent_id,
        Some(reason.to_string()),
    )
    .await;
    Ok(outcome)
}

async fn emit_checkpoint(
    agent: &Agent,
    event_tx: &mpsc::Sender<SessionEvent>,
    origin: SessionCompactionOrigin,
    phase: HistoryCheckpointPhase,

    ordering: HistoryCheckpointOrder,
    source_run_id: Option<String>,
    intent_id: Option<String>,
    reason: Option<String>,
) {
    emit(
        agent,
        event_tx,
        SessionEvent::Context(ContextEvent::Checkpoint(HistoryCheckpointEvent {
            origin,
            phase,

            ordering,
            source_run_id,
            intent_id,
            checkpoint_id: None,
            reason,
        })),
    )
    .await;
}

async fn emit_checkpoint_without_source(
    agent: &Agent,
    event_tx: &mpsc::Sender<SessionEvent>,
    origin: SessionCompactionOrigin,
    phase: HistoryCheckpointPhase,

    ordering: HistoryCheckpointOrder,
    reason: Option<String>,
) {
    emit(
        agent,
        event_tx,
        SessionEvent::Context(ContextEvent::Checkpoint(HistoryCheckpointEvent {
            origin,
            phase,

            ordering,
            source_run_id: None,
            intent_id: None,
            checkpoint_id: Some(format!("checkpoint-{}", uuid::Uuid::new_v4())),
            reason,
        })),
    )
    .await;
}

async fn emit(agent: &Agent, event_tx: &mpsc::Sender<SessionEvent>, event: SessionEvent) {
    let _ = event_tx.send(event.clone()).await;
    agent.emit(&event);
}

#[cfg(test)]
mod tests {

    use super::*;
    use crate::{
        ToolDisplayAvailability, ToolDisplayProjection, ToolFailureFacts, ToolOutputProjection,
        ToolRetentionFacts, ToolSummaryEligibility,
    };
    use async_trait::async_trait;
    use cersei_memory::{InMemorySessionStore, SessionAppendParent, SessionRunLifecycle};
    use cersei_provider::{CompletionRequest, CompletionStream, ProviderCapabilities};
    use cersei_types::{
        Message, StopReason, StreamEvent, ToolResultContent, ToolResultMessage, Usage,
    };
    use std::collections::HashMap;

    #[derive(Clone)]
    struct NoopProvider;

    #[async_trait]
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

        async fn complete(&self, _: CompletionRequest) -> Result<CompletionStream> {
            Err(CerseiError::Provider("summary should not run".to_string()))
        }
    }

    #[derive(Clone, Default)]
    struct ReadySummaryProvider {
        requests: Arc<Mutex<Vec<(String, u32)>>>,
    }

    #[async_trait]
    impl Provider for ReadySummaryProvider {
        fn name(&self) -> &'static str {
            "ready-summary"
        }

        fn context_window(&self, _: &str) -> u64 {
            100_000
        }

        fn capabilities(&self, _: &str) -> ProviderCapabilities {
            ProviderCapabilities::default()
        }

        async fn complete(&self, request: CompletionRequest) -> Result<CompletionStream> {
            self.requests
                .lock()
                .push((request.model, request.max_tokens));
            let (tx, rx) = mpsc::channel(8);
            tokio::spawn(async move {
                let _ = tx
                    .send(StreamEvent::MessageStart {
                        id: "summary".to_string(),
                        model: "model".to_string(),
                    })
                    .await;
                let _ = tx
                    .send(StreamEvent::ContentBlockStart {
                        index: 0,
                        block_type: "text".to_string(),
                        id: None,
                        name: None,
                        provider_data: serde_json::Value::Null,
                    })
                    .await;
                let _ = tx
                    .send(StreamEvent::TextDelta {
                        index: 0,
                        text: "semantic summary".to_string(),
                    })
                    .await;
                let _ = tx.send(StreamEvent::ContentBlockStop { index: 0 }).await;
                let _ = tx
                    .send(StreamEvent::MessageDelta {
                        stop_reason: Some(StopReason::EndTurn),
                        usage: Some(Usage::default()),
                    })
                    .await;
                let _ = tx.send(StreamEvent::MessageStop).await;
            });
            Ok(CompletionStream::new(rx))
        }
    }

    fn eligible_tool_result(id: &str) -> (Message, ToolOutputProjection) {
        let model_text = "eligible tool output ".repeat(500);
        let projection = ToolOutputProjection {
            display: ToolDisplayProjection {
                text: model_text.clone(),
                availability: ToolDisplayAvailability::CanonicalMessage,
            },
            model_text: model_text.clone(),
            raw_artifact: None,
            reductions: Vec::new(),
            retention: ToolRetentionFacts {
                shell: None,
                source_reads: Vec::new(),
                file_changes: Vec::new(),
                retrieval: None,
                failure: ToolFailureFacts {
                    is_error: false,
                    retry_policy: "none".to_string(),
                    critical_lines: Vec::new(),
                },
                summary_eligibility: ToolSummaryEligibility::Eligible,
            },
        };
        let mut details = serde_json::Value::Null;
        projection.write_to_details(&mut details);
        (
            Message::ToolResult(ToolResultMessage {
                tool_call_id: id.to_string(),
                tool_name: "custom_tool".to_string(),
                content: ToolResultContent::Text(model_text),
                is_error: false,
                details,
            }),
            projection,
        )
    }

    #[derive(Clone, Default)]
    struct CountingFailingProvider {
        calls: Arc<AtomicUsize>,
    }

    #[async_trait]
    impl Provider for CountingFailingProvider {
        fn name(&self) -> &'static str {
            "counting-failing"
        }

        fn context_window(&self, _: &str) -> u64 {
            100_000
        }

        fn capabilities(&self, _: &str) -> ProviderCapabilities {
            ProviderCapabilities::default()
        }

        async fn complete(&self, _: CompletionRequest) -> Result<CompletionStream> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            Err(CerseiError::Provider(
                "hard synchronization must not call the provider".to_string(),
            ))
        }
    }

    async fn completed_session(memory: &InMemorySessionStore, session_id: &str, run_id: &str) {
        memory
            .append_entries(
                session_id,
                SessionAppendParent::Active,
                &[
                    SessionAppendItem::Message(Message::user("task ".repeat(2_000))),
                    SessionAppendItem::Message(Message::assistant("outcome ".repeat(1_000))),
                    SessionAppendItem::RunLifecycle(SessionRunLifecycle {
                        run_id: run_id.to_string(),
                        status: RunLifecycleStatus::Completed,
                        prompt_command_id: None,
                        started_at: None,
                        cancelled_at: None,
                        completed_at: Some("2026-07-10T00:00:00.000Z".to_string()),
                    }),
                ],
            )
            .await
            .expect("completed session should append");
    }

    fn agent(memory: InMemorySessionStore, session_id: &str) -> Agent {
        Agent::builder()
            .provider(NoopProvider)
            .memory(memory)
            .session_id(session_id)
            .model("model")
            .build()
            .expect("agent should build")
    }

    #[test]
    fn fresh_coordinator_epoch_supersedes_prior_live_ordering_without_collision() {
        let first_agent = agent(InMemorySessionStore::new(), "epoch-first");
        let restarted_agent = agent(InMemorySessionStore::new(), "epoch-restarted");
        let first = first_agent.runtime.history_compression.next_ordering();
        let restarted = restarted_agent.runtime.history_compression.next_ordering();
        assert!(restarted > first);
    }

    #[test]
    fn fingerprints_separate_normal_hard_and_overflow_policies() {
        let normal = fingerprint("provider", "model", CompressionPolicy::Normal);
        let hard = fingerprint("provider", "model", CompressionPolicy::Hard);
        let overflow = fingerprint("provider", "model", CompressionPolicy::Overflow);
        assert_ne!(normal, hard);
        assert_ne!(normal, overflow);
        assert_ne!(hard, overflow);
    }

    #[test]
    fn automatic_fingerprint_includes_summary_identity() {
        let first = automatic_fingerprint("main", "main-model", "summary-a", "summary-model");
        let provider_changed =
            automatic_fingerprint("main", "main-model", "summary-b", "summary-model");
        let model_changed = automatic_fingerprint("main", "main-model", "summary-a", "other-model");
        assert_ne!(first, provider_changed);
        assert_ne!(first, model_changed);
        assert_eq!(first.summary_provider.as_deref(), Some("summary-a"));
        assert_eq!(first.summary_model.as_deref(), Some("summary-model"));
    }

    #[tokio::test]
    async fn completed_run_prepares_and_applies_with_revision_cas() {
        let memory = InMemorySessionStore::new();
        completed_session(&memory, "session", "run-1").await;
        let agent = agent(memory.clone(), "session");
        agent
            .runtime
            .history_compression
            .prepare_after_completed_run(
                Arc::new(memory.clone()),
                "session".to_string(),
                "run-1".to_string(),
            )
            .await
            .expect("preparation should launch");
        let (tx, _rx) = mpsc::channel(16);
        agent
            .runtime
            .history_compression
            .synchronize_before_task(
                &agent,
                &tx,
                &CancellationToken::new(),
                &CancellationToken::new(),
            )
            .await
            .expect("prepared checkpoint should apply");

        let transcript = memory
            .load_transcript("session")
            .expect("transcript should load");
        let compaction = transcript
            .entries
            .iter()
            .find_map(cersei_memory::SessionEntry::compaction)
            .expect("applied checkpoint should persist");
        let details = compaction.details.expect("checkpoint should carry details");
        assert_eq!(details.source_run_id.as_deref(), Some("run-1"));
        assert_eq!(
            details.origin,
            Some(SessionCompactionOrigin::AutomaticTaskBoundary)
        );
    }

    #[tokio::test]
    async fn restart_recovers_queued_automatic_checkpoint_before_next_task_append() {
        let memory = InMemorySessionStore::new();
        completed_session(&memory, "restart", "run-1").await;
        let exiting = agent(memory.clone(), "restart");
        exiting
            .runtime
            .history_compression
            .prepare_after_completed_run(
                Arc::new(memory.clone()),
                "restart".to_string(),
                "run-1".to_string(),
            )
            .await
            .expect("automatic lifecycle should queue");
        exiting.runtime.history_compression.cancel_preparation();

        let restarted = agent(memory.clone(), "restart");
        let (tx, _rx) = mpsc::channel(16);
        restarted
            .runtime
            .history_compression
            .synchronize_before_task(
                &restarted,
                &tx,
                &CancellationToken::new(),
                &CancellationToken::new(),
            )
            .await
            .expect("restart should recover automatic preparation");
        memory
            .append_entries(
                "restart",
                SessionAppendParent::Active,
                &[SessionAppendItem::Message(Message::user(
                    "incoming next task",
                ))],
            )
            .await
            .expect("next task should append after synchronization");

        let transcript = memory.load_transcript("restart").unwrap();
        let compaction_index = transcript
            .entries
            .iter()
            .position(|entry| entry.compaction().is_some())
            .expect("recovered checkpoint should persist");
        let incoming_index = transcript
            .entries
            .iter()
            .position(|entry| {
                entry
                    .message()
                    .is_some_and(|message| message.display_text() == "incoming next task")
            })
            .expect("incoming task should persist");
        assert!(compaction_index < incoming_index);
        let projection = memory
            .project_session("restart", cersei_memory::SessionLeafTarget::Default)
            .await
            .unwrap();
        let lifecycle = projection
            .compression_intents
            .iter()
            .find(|intent| intent.origin == Some(SessionCompactionOrigin::AutomaticTaskBoundary))
            .expect("automatic lifecycle should project");
        assert_eq!(lifecycle.status, CompressionIntentStatus::Applied);
    }

    #[tokio::test]
    async fn applied_and_terminal_automatic_lifecycles_do_not_relaunch_after_restart() {
        for (name, terminal) in [
            (
                "ineffective",
                SessionCompressionIntent::skipped("placeholder", "ineffective"),
            ),
            (
                "failed",
                SessionCompressionIntent::failed("placeholder", "summary failure"),
            ),
            (
                "cancelled",
                SessionCompressionIntent::cancelled("placeholder", Some("cancelled".to_string())),
            ),
        ] {
            let memory = InMemorySessionStore::new();
            completed_session(&memory, name, "run-1").await;
            let first = agent(memory.clone(), name);
            first
                .runtime
                .history_compression
                .prepare_after_completed_run(
                    Arc::new(memory.clone()),
                    name.to_string(),
                    "run-1".to_string(),
                )
                .await
                .unwrap();
            first.runtime.history_compression.cancel_preparation();
            let projection = memory
                .project_session(name, cersei_memory::SessionLeafTarget::Default)
                .await
                .unwrap();
            let intent_id = pending_automatic_intent(&projection)
                .unwrap()
                .intent_id
                .clone();
            let mut terminal = terminal;
            terminal.intent_id = intent_id;
            memory
                .terminalize_compression_intent(name, &terminal)
                .await
                .unwrap();
            let before = memory.load_transcript(name).unwrap().entries.len();

            let restarted = agent(memory.clone(), name);
            let (tx, _rx) = mpsc::channel(8);
            restarted
                .runtime
                .history_compression
                .synchronize_before_task(
                    &restarted,
                    &tx,
                    &CancellationToken::new(),
                    &CancellationToken::new(),
                )
                .await
                .unwrap();
            assert_eq!(memory.load_transcript(name).unwrap().entries.len(), before);
        }
    }

    #[tokio::test]
    async fn concurrent_live_and_recovered_sync_persists_one_automatic_checkpoint() {
        let memory = InMemorySessionStore::new();
        completed_session(&memory, "automatic-race", "run-1").await;
        let live = agent(memory.clone(), "automatic-race");
        live.runtime
            .history_compression
            .prepare_after_completed_run(
                Arc::new(memory.clone()),
                "automatic-race".to_string(),
                "run-1".to_string(),
            )
            .await
            .unwrap();
        let recovered = agent(memory.clone(), "automatic-race");
        let (tx, _rx) = mpsc::channel(32);
        let live_run_cancel = CancellationToken::new();
        let live_graceful_cancel = CancellationToken::new();
        let recovered_run_cancel = CancellationToken::new();
        let recovered_graceful_cancel = CancellationToken::new();
        let (live_result, recovered_result) = tokio::join!(
            live.runtime.history_compression.synchronize_before_task(
                &live,
                &tx,
                &live_run_cancel,
                &live_graceful_cancel,
            ),
            recovered
                .runtime
                .history_compression
                .synchronize_before_task(
                    &recovered,
                    &tx,
                    &recovered_run_cancel,
                    &recovered_graceful_cancel,
                )
        );
        live_result.unwrap();
        recovered_result.unwrap();
        let transcript = memory.load_transcript("automatic-race").unwrap();
        assert_eq!(
            transcript
                .entries
                .iter()
                .filter(|entry| entry.compaction().is_some())
                .count(),
            1
        );
        assert_eq!(
            transcript
                .entries
                .iter()
                .filter_map(cersei_memory::SessionEntry::compression_intent)
                .filter(|intent| intent.status.is_terminal())
                .count(),
            1
        );
    }

    #[tokio::test]
    async fn stale_preparation_leaves_projection_unmodified() {
        let memory = InMemorySessionStore::new();
        completed_session(&memory, "stale", "run-1").await;
        let agent = agent(memory.clone(), "stale");
        agent
            .runtime
            .history_compression
            .prepare_after_completed_run(
                Arc::new(memory.clone()),
                "stale".to_string(),
                "run-1".to_string(),
            )
            .await
            .expect("preparation should launch");
        memory
            .append_entries(
                "stale",
                SessionAppendParent::Active,
                &[SessionAppendItem::Message(Message::user("concurrent task"))],
            )
            .await
            .expect("concurrent append should succeed");

        let before_sync = memory
            .load("stale")
            .await
            .expect("pre-sync projection should load");
        let (tx, _rx) = mpsc::channel(16);
        agent
            .runtime
            .history_compression
            .synchronize_before_task(
                &agent,
                &tx,
                &CancellationToken::new(),
                &CancellationToken::new(),
            )
            .await
            .expect("stale preparation should be skipped");

        assert!(
            memory
                .load_transcript("stale")
                .expect("transcript should load")
                .entries
                .iter()
                .all(|entry| entry.compaction().is_none())
        );

        let after_sync = memory
            .load("stale")
            .await
            .expect("post-sync projection should load");
        assert_eq!(after_sync, before_sync);
    }

    #[tokio::test]
    async fn ineffective_automatic_preparation_preserves_model_projection() {
        let memory = InMemorySessionStore::new();
        memory
            .append_entries(
                "ineffective",
                SessionAppendParent::Active,
                &[
                    SessionAppendItem::Message(Message::user("tiny task")),
                    SessionAppendItem::Message(Message::assistant("tiny outcome")),
                    SessionAppendItem::RunLifecycle(SessionRunLifecycle {
                        run_id: "run-1".to_string(),
                        status: RunLifecycleStatus::Completed,
                        prompt_command_id: None,
                        started_at: None,
                        cancelled_at: None,
                        completed_at: Some("2026-07-10T00:00:00.000Z".to_string()),
                    }),
                ],
            )
            .await
            .expect("small completed session should append");
        let before = memory
            .load("ineffective")
            .await
            .expect("history should load");
        let agent = agent(memory.clone(), "ineffective");
        agent
            .runtime
            .history_compression
            .prepare_after_completed_run(
                Arc::new(memory.clone()),
                "ineffective".to_string(),
                "run-1".to_string(),
            )
            .await
            .expect("preparation should launch");
        let (tx, _rx) = mpsc::channel(16);
        agent
            .runtime
            .history_compression
            .synchronize_before_task(
                &agent,
                &tx,
                &CancellationToken::new(),
                &CancellationToken::new(),
            )
            .await
            .expect("ineffective preparation should skip");

        assert_eq!(memory.load("ineffective").await.unwrap(), before);
    }

    #[tokio::test]
    async fn cancelled_automatic_application_preserves_model_projection() {
        let memory = InMemorySessionStore::new();
        completed_session(&memory, "automatic-cancel", "run-1").await;
        let before = memory
            .load("automatic-cancel")
            .await
            .expect("history should load");
        let agent = agent(memory.clone(), "automatic-cancel");
        agent
            .runtime
            .history_compression
            .prepare_after_completed_run(
                Arc::new(memory.clone()),
                "automatic-cancel".to_string(),
                "run-1".to_string(),
            )
            .await
            .expect("preparation should launch");
        let cancelled = CancellationToken::new();
        cancelled.cancel();
        let (tx, _rx) = mpsc::channel(16);
        let error = agent
            .runtime
            .history_compression
            .synchronize_before_task(&agent, &tx, &cancelled, &CancellationToken::new())
            .await
            .expect_err("cancelled application should abort");

        assert!(matches!(error, CerseiError::Cancelled));
        assert_eq!(memory.load("automatic-cancel").await.unwrap(), before);
    }

    #[tokio::test]
    async fn queued_hard_synchronization_makes_zero_provider_calls() {
        let memory = InMemorySessionStore::new();
        completed_session(&memory, "hard-zero-provider", "run-1").await;
        let provider = CountingFailingProvider::default();
        let calls = Arc::clone(&provider.calls);
        let agent = Agent::builder()
            .provider(provider)
            .memory(memory.clone())
            .session_id("hard-zero-provider")
            .model("model")
            .build()
            .expect("agent should build");

        agent
            .queue_hard_compression()
            .await
            .expect("hard intent should queue");
        let (tx, _rx) = mpsc::channel(16);
        agent
            .runtime
            .history_compression
            .synchronize_before_task(
                &agent,
                &tx,
                &CancellationToken::new(),
                &CancellationToken::new(),
            )
            .await
            .expect("hard synchronization should be deterministic");

        assert_eq!(calls.load(Ordering::SeqCst), 0);
        let projection = memory
            .project_session(
                "hard-zero-provider",
                cersei_memory::SessionLeafTarget::Default,
            )
            .await
            .expect("compressed projection should load");
        assert!(
            projection.model_messages[0]
                .display_text()
                .contains("Deterministic context from previous tasks")
        );
    }

    #[tokio::test]
    async fn overflow_does_not_launch_missing_summary_jobs() {
        let memory = InMemorySessionStore::new();
        completed_session(&memory, "overflow-zero-provider", "run-1").await;
        let (tool_result, _) = eligible_tool_result("overflow-tool");
        memory
            .append_entries(
                "overflow-zero-provider",
                SessionAppendParent::Active,
                &[SessionAppendItem::Message(tool_result)],
            )
            .await
            .expect("eligible tool result should append");
        let provider = CountingFailingProvider::default();
        let calls = Arc::clone(&provider.calls);
        let agent = Agent::builder()
            .provider(provider)
            .memory(memory)
            .session_id("overflow-zero-provider")
            .model("model")
            .build()
            .expect("agent should build");
        let (tx, _rx) = mpsc::channel(16);

        let _ = agent
            .runtime
            .history_compression
            .recover_overflow(
                &agent,
                &tx,
                &CancellationToken::new(),
                &CancellationToken::new(),
            )
            .await
            .expect("overflow recovery should remain deterministic");

        assert_eq!(calls.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn overflow_compacts_an_active_first_run() {
        let memory = InMemorySessionStore::new();
        let mut entries = vec![
            SessionAppendItem::Message(Message::user("active task ".repeat(2_000))),
            SessionAppendItem::RunLifecycle(SessionRunLifecycle {
                run_id: "run-active".to_string(),
                status: RunLifecycleStatus::Started,
                prompt_command_id: None,
                started_at: Some("2026-07-10T00:00:00.000Z".to_string()),
                cancelled_at: None,
                completed_at: None,
            }),
        ];
        for index in 0..4 {
            entries.push(SessionAppendItem::Message(Message::assistant(format!(
                "observation-{index} {}",
                "detail ".repeat(500)
            ))));
        }
        memory
            .append_entries("active-overflow", SessionAppendParent::Active, &entries)
            .await
            .expect("active run should append");
        let agent = agent(memory.clone(), "active-overflow");
        let (tx, _rx) = mpsc::channel(16);

        let applied = agent
            .runtime
            .history_compression
            .recover_overflow(
                &agent,
                &tx,
                &CancellationToken::new(),
                &CancellationToken::new(),
            )
            .await
            .expect("active-run overflow should recover");

        assert!(applied);
        let target = memory
            .active_leaf_target("active-overflow")
            .await
            .expect("active leaf should load");
        let projection = memory
            .project_session("active-overflow", target)
            .await
            .expect("compacted active run should project");
        assert!(matches!(
            projection.projected_entries.first(),
            Some(cersei_memory::ProjectedSessionEntry::Compaction(_))
        ));
        assert!(
            projection
                .model_messages
                .iter()
                .any(|message| { message.display_text().contains("observation-3") })
        );
    }

    #[tokio::test]
    async fn hard_intent_queue_is_idempotent_and_restorable() {
        let memory = InMemorySessionStore::new();
        completed_session(&memory, "hard", "run-1").await;
        let first_agent = agent(memory.clone(), "hard");
        let first = first_agent
            .queue_hard_compression()
            .await
            .expect("first queue should persist");
        let second = first_agent
            .queue_hard_compression()
            .await
            .expect("second queue should coalesce");
        assert!(first.newly_queued);
        assert!(!second.newly_queued);
        assert_eq!(first.intent_id, second.intent_id);

        let restarted = agent(memory.clone(), "hard");
        let (tx, _rx) = mpsc::channel(16);
        restarted
            .runtime
            .history_compression
            .synchronize_before_task(
                &restarted,
                &tx,
                &CancellationToken::new(),
                &CancellationToken::new(),
            )
            .await
            .expect("restored hard intent should apply");
        let transcript = memory
            .load_transcript("hard")
            .expect("transcript should load");
        assert!(transcript.entries.iter().any(|entry| {
            entry.compaction().is_some_and(|compaction| {
                compaction.details.is_some_and(|details| {
                    details.origin == Some(SessionCompactionOrigin::ManualQueued)
                })
            })
        }));
    }

    #[tokio::test]
    async fn stale_hard_apply_terminally_skips_without_summarizing_intervening_task() {
        let memory = InMemorySessionStore::new();
        completed_session(&memory, "hard-stale-retry", "run-1").await;
        let agent = agent(memory.clone(), "hard-stale-retry");
        let intent_id = agent
            .queue_hard_compression()
            .await
            .expect("hard intent should queue");

        let intent_id = intent_id.intent_id;
        agent.runtime.history_compression.force_stale_apply_once();
        let (tx, _rx) = mpsc::channel(16);

        agent
            .runtime
            .history_compression
            .synchronize_before_task(
                &agent,
                &tx,
                &CancellationToken::new(),
                &CancellationToken::new(),
            )
            .await
            .expect("stale hard apply should terminally skip");
        memory
            .append_entries(
                "hard-stale-retry",
                SessionAppendParent::Active,
                &[SessionAppendItem::Message(Message::user(
                    "CURRENT TASK MUST NOT BE SUMMARIZED",
                ))],
            )
            .await
            .expect("current task should append after synchronization");

        let transcript = memory
            .load_transcript("hard-stale-retry")
            .expect("transcript should load");
        assert!(
            transcript
                .entries
                .iter()
                .all(|entry| entry.compaction().is_none())
        );
        let terminal = transcript
            .entries
            .iter()
            .filter_map(cersei_memory::SessionEntry::compression_intent)
            .find(|intent| intent.intent_id == intent_id && intent.status.is_terminal())
            .expect("stale intent should become terminal");
        assert_eq!(terminal.status, CompressionIntentStatus::Skipped);
        assert_eq!(
            terminal.reason.as_deref(),
            Some("session changed after hard compression was queued")
        );
    }

    #[tokio::test]
    async fn hard_retry_exhaustion_atomically_fails_pending_intent() {
        let memory = InMemorySessionStore::new();
        completed_session(&memory, "hard-exhaustion", "run-1").await;
        let agent = agent(memory.clone(), "hard-exhaustion");
        let intent_id = agent
            .queue_hard_compression()
            .await
            .expect("hard intent should queue");

        let intent_id = intent_id.intent_id;
        agent
            .runtime
            .history_compression
            .force_spurious_stale_attempts(HARD_INTENT_CAS_ATTEMPTS);
        let (tx, mut rx) = mpsc::channel(128);

        let error = agent
            .runtime
            .history_compression
            .synchronize_before_task(
                &agent,
                &tx,
                &CancellationToken::new(),
                &CancellationToken::new(),
            )
            .await
            .expect_err("retry exhaustion must abort the task");
        assert!(error.to_string().contains("retry limit (32) exceeded"));

        let phases = std::iter::from_fn(|| rx.try_recv().ok())
            .filter_map(|event| match event {
                SessionEvent::Context(ContextEvent::Checkpoint(event)) => Some(event.phase),
                _ => None,
            })
            .collect::<Vec<_>>();
        assert_eq!(phases.last(), Some(&HistoryCheckpointPhase::Failed));

        let target = memory.active_leaf_target("hard-exhaustion").await.unwrap();
        let projection = memory
            .project_session("hard-exhaustion", target)
            .await
            .unwrap();
        assert!(projection.pending_compression_intents.is_empty());
        let terminal = projection
            .latest_compression_intent
            .as_ref()
            .expect("failed intent should be projected");
        assert_eq!(terminal.intent_id, intent_id);
        assert_eq!(terminal.status, CompressionIntentStatus::Failed);
        assert!(
            terminal
                .error
                .as_deref()
                .is_some_and(|reason| reason.contains("retry limit (32) exceeded"))
        );
    }

    #[tokio::test]
    async fn concurrent_hard_queue_across_agents_persists_one_intent() {
        let memory = InMemorySessionStore::new();
        completed_session(&memory, "concurrent-hard", "run-1").await;
        let first = agent(memory.clone(), "concurrent-hard");
        let second = agent(memory.clone(), "concurrent-hard");

        let (first_id, second_id) = tokio::join!(
            first.queue_hard_compression(),
            second.queue_hard_compression()
        );
        let first_id = first_id.expect("first queue should succeed").intent_id;
        let second_id = second_id.expect("second queue should succeed").intent_id;
        assert_eq!(first_id, second_id);

        let transcript = memory
            .load_transcript("concurrent-hard")
            .expect("transcript should load");
        let queued = transcript
            .entries
            .iter()
            .filter_map(cersei_memory::SessionEntry::compression_intent)
            .filter(|intent| intent.status == CompressionIntentStatus::Queued)
            .collect::<Vec<_>>();
        assert_eq!(queued.len(), 1);
        assert_eq!(queued[0].intent_id, first_id);
    }

    #[tokio::test]
    async fn concurrent_explicit_cancellation_has_one_winner() {
        let memory = InMemorySessionStore::new();
        completed_session(&memory, "cancel-race", "run-1").await;
        let queued = agent(memory.clone(), "cancel-race");
        queued
            .queue_hard_compression()
            .await
            .expect("hard intent should queue");
        let first = agent(memory.clone(), "cancel-race");
        let second = agent(memory, "cancel-race");

        let (left, right) = tokio::join!(
            first.cancel_hard_compression(),
            second.cancel_hard_compression(),
        );
        let outcomes = [left.unwrap(), right.unwrap()];
        assert_eq!(outcomes.iter().filter(|won| **won).count(), 1);
        assert_eq!(outcomes.iter().filter(|won| !**won).count(), 1);
    }

    #[tokio::test]
    async fn cancel_and_sync_race_persists_one_terminal_intent() {
        let memory = InMemorySessionStore::new();
        completed_session(&memory, "cancel-sync", "run-1").await;
        let queued = agent(memory.clone(), "cancel-sync");
        let intent_id = queued
            .queue_hard_compression()
            .await
            .expect("hard intent should queue");

        let intent_id = intent_id.intent_id;
        let syncing = agent(memory.clone(), "cancel-sync");
        let cancelling = agent(memory.clone(), "cancel-sync");
        let (tx, _rx) = mpsc::channel(16);

        let run_cancel = CancellationToken::new();
        let graceful_cancel = CancellationToken::new();

        let (sync_result, cancel_result) = tokio::join!(
            syncing.runtime.history_compression.synchronize_before_task(
                &syncing,
                &tx,
                &run_cancel,
                &graceful_cancel,
            ),
            cancelling.cancel_hard_compression(),
        );
        sync_result.expect("a stale sync must not fail the next task");
        cancel_result.expect("cancellation should not fail");

        let transcript = memory
            .load_transcript("cancel-sync")
            .expect("transcript should load");
        let terminal = transcript
            .entries
            .iter()
            .filter_map(cersei_memory::SessionEntry::compression_intent)
            .filter(|intent| intent.intent_id == intent_id && intent.status.is_terminal())
            .collect::<Vec<_>>();
        assert_eq!(terminal.len(), 1);
    }

    #[tokio::test]
    async fn stale_apply_retains_matched_ready_summary_until_success() {
        let memory = InMemorySessionStore::new();
        completed_session(&memory, "summary-cas", "run-1").await;
        let (tool_result, projection) = eligible_tool_result("tool-1");
        memory
            .append_entries(
                "summary-cas",
                SessionAppendParent::Active,
                &[SessionAppendItem::Message(tool_result)],
            )
            .await
            .expect("eligible tool result should append");
        let summary = Arc::new(ReadySummaryProvider::default());
        let provider: Arc<dyn Provider> = summary.clone();
        let main: Arc<dyn Provider> = Arc::new(NoopProvider);
        let agent = Agent::builder()
            .shared_provider(main)
            .execution_provider_id("main-provider")
            .shared_summary_provider(
                Arc::clone(&provider),
                "summary-provider",
                "summary-model",
                Some(128),
            )
            .memory(memory.clone())
            .session_id("summary-cas")
            .model("main-model")
            .build()
            .expect("agent should build");
        assert_eq!(agent.model.model.as_deref(), Some("main-model"));
        assert_eq!(agent.runtime.summary.model(), "summary-model");
        let coordinator = &agent.runtime.history_compression;
        coordinator.schedule_tool_summary("tool-1".to_string(), "shell".to_string(), &projection);
        let revision = memory
            .session_revision("summary-cas")
            .await
            .expect("revision should load");
        let snapshot = memory
            .project_session("summary-cas", revision.active_leaf.to_target())
            .await
            .expect("snapshot should load");
        let summaries = coordinator
            .tool_summaries
            .collect_for_preparation(
                &snapshot,
                Arc::clone(&coordinator.summary),
                &CancellationToken::new(),
            )
            .await
            .expect("summary collection should finish");
        assert_eq!(
            summary.requests.lock().as_slice(),
            &[("summary-model".to_string(), 128)]
        );
        let stale = prepare_checkpoint(
            &snapshot,
            "run-1".to_string(),
            CompressionPolicy::Normal,
            automatic_fingerprint(
                "main-provider",
                "main-model",
                "summary-provider",
                "summary-model",
            ),
            &summaries,
        );
        assert_eq!(stale.rendered_tool_summary_ids, ["tool-1"]);
        memory
            .append_entries(
                "summary-cas",
                SessionAppendParent::Active,
                &[SessionAppendItem::Message(Message::assistant(
                    "concurrent write",
                ))],
            )
            .await
            .expect("concurrent write should append");
        let (tx, _rx) = mpsc::channel(16);
        let outcome = coordinator
            .apply_with_cancellation(
                &agent,
                &tx,
                stale,
                None,
                &CancellationToken::new(),
                &CancellationToken::new(),
            )
            .await
            .expect("stale apply should be live-only");
        assert_eq!(outcome, CheckpointApplyOutcome::Stale);
        assert_eq!(coordinator.tool_summaries.collect_ready(&snapshot).len(), 1);

        let revision = memory
            .session_revision("summary-cas")
            .await
            .expect("fresh revision should load");
        let snapshot = memory
            .project_session("summary-cas", revision.active_leaf.to_target())
            .await
            .expect("fresh snapshot should load");
        let summaries = coordinator
            .tool_summaries
            .collect_for_preparation(
                &snapshot,
                Arc::clone(&coordinator.summary),
                &CancellationToken::new(),
            )
            .await
            .expect("ready summary should remain reusable");
        let fresh = prepare_checkpoint(
            &snapshot,
            "run-1".to_string(),
            CompressionPolicy::Normal,
            automatic_fingerprint(
                "main-provider",
                "main-model",
                "summary-provider",
                "summary-model",
            ),
            &summaries,
        );
        let outcome = coordinator
            .apply_with_cancellation(
                &agent,
                &tx,
                fresh,
                None,
                &CancellationToken::new(),
                &CancellationToken::new(),
            )
            .await
            .expect("fresh apply should succeed");
        assert_eq!(outcome, CheckpointApplyOutcome::Applied);
        assert!(
            coordinator
                .tool_summaries
                .collect_ready(&snapshot)
                .is_empty()
        );
    }

    #[tokio::test]
    async fn hard_cancel_before_persistence_records_only_cancelled_intent() {
        let memory = InMemorySessionStore::new();
        completed_session(&memory, "hard-cancel", "run-1").await;
        let agent = agent(memory.clone(), "hard-cancel");
        let intent_id = agent
            .queue_hard_compression()
            .await
            .expect("hard intent should queue");

        let intent_id = intent_id.intent_id;
        let revision = memory
            .session_revision("hard-cancel")
            .await
            .expect("revision should load");
        let snapshot = memory
            .project_session("hard-cancel", revision.active_leaf.to_target())
            .await
            .expect("snapshot should load");
        let prepared = prepare_checkpoint(
            &snapshot,
            "run-1".to_string(),
            CompressionPolicy::Hard,
            fingerprint("noop", "model", CompressionPolicy::Hard),
            &HashMap::new(),
        );
        let cancelled = CancellationToken::new();
        cancelled.cancel();
        let (tx, _rx) = mpsc::channel(16);
        let outcome = agent
            .runtime
            .history_compression
            .apply_with_cancellation(
                &agent,
                &tx,
                prepared,
                Some(intent_id.clone()),
                &cancelled,
                &CancellationToken::new(),
            )
            .await
            .expect("cancellation should persist atomically");
        assert_eq!(outcome, CheckpointApplyOutcome::Cancelled);

        let transcript = memory
            .load_transcript("hard-cancel")
            .expect("transcript should load");
        assert!(
            transcript
                .entries
                .iter()
                .all(|entry| entry.compaction().is_none())
        );
        let terminal = transcript
            .entries
            .iter()
            .filter_map(cersei_memory::SessionEntry::compression_intent)
            .filter(|intent| intent.intent_id == intent_id && intent.status.is_terminal())
            .collect::<Vec<_>>();
        assert_eq!(terminal.len(), 1);
        assert_eq!(terminal[0].status, CompressionIntentStatus::Cancelled);
    }

    #[tokio::test]
    async fn tree_move_makes_manual_terminal_transition_live_only() {
        let memory = InMemorySessionStore::new();
        completed_session(&memory, "tree-stale", "run-1").await;
        let agent = agent(memory.clone(), "tree-stale");
        let intent_id = agent
            .queue_hard_compression()
            .await
            .expect("hard intent should queue");

        let intent_id = intent_id.intent_id;
        let revision = memory
            .session_revision("tree-stale")
            .await
            .expect("revision should load");
        let snapshot = memory
            .project_session("tree-stale", revision.active_leaf.to_target())
            .await
            .expect("snapshot should load");
        let prepared = prepare_checkpoint(
            &snapshot,
            "run-1".to_string(),
            CompressionPolicy::Hard,
            fingerprint("noop", "model", CompressionPolicy::Hard),
            &HashMap::new(),
        );
        let transcript = memory
            .load_transcript("tree-stale")
            .expect("transcript should load");
        let older_leaf = transcript.entries[0].id().to_string();
        memory
            .set_active_leaf_target(
                "tree-stale",
                cersei_memory::SessionLeafTarget::entry(older_leaf),
            )
            .await
            .expect("tree move should succeed");
        let (tx, _rx) = mpsc::channel(16);
        let outcome = agent
            .runtime
            .history_compression
            .apply_with_cancellation(
                &agent,
                &tx,
                prepared,
                Some(intent_id),
                &CancellationToken::new(),
                &CancellationToken::new(),
            )
            .await
            .expect("stale tree application should be live-only");
        assert_eq!(outcome, CheckpointApplyOutcome::Stale);

        let active = memory
            .active_leaf_target("tree-stale")
            .await
            .expect("active leaf should load");
        let projection = memory
            .project_session("tree-stale", active)
            .await
            .expect("moved projection should load");
        assert!(projection.latest_compression_intent.is_none());
        assert!(
            projection
                .projected_entries
                .iter()
                .all(|entry| !matches!(entry, cersei_memory::ProjectedSessionEntry::Compaction(_)))
        );
    }
}
