//! Background preparation and stable-revision session history processing.

use std::{sync::Arc, time::Duration};

use futures::{StreamExt, TryStreamExt, stream};
use mimir_memory::{
    CompletedRun, JsonlSessionStore, ProjectedSessionEntry, RunLifecycleStatus, SessionAppendItem,
    SessionCompaction, SessionCompactionMeasurement, SessionCompactionMeasurementBasis,
    SessionCompactionTrigger, SessionProjectionSnapshot, SessionRevision,
    SessionRevisionAppendOutcome,
};

use mimir_provider::{CompletionRequest, ProviderOptions};
use mimir_types::{Message, MimirError, Result, SubagentRunPresentation, SubagentRunStatus, Usage};
use serde::{Deserialize, Serialize};
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;

use crate::{
    Agent, ExecutionController, ToolOutputProjection,
    events::{
        ContextEvent, HistoryCheckpointEvent, HistoryCheckpointMeasurement, HistoryCheckpointPhase,
        SessionEvent,
    },
    execution::CheckpointAdmission,
    summary_runtime::SummaryRuntime,
};

const CHECKPOINT_HEADER: &str = "History processor:";
const SUBAGENTS: usize = 8;
const COMMANDS: usize = 30;
const VIEWED_FILES: usize = 10;
const VIEWED_LINES: u64 = 3_000;
const VIEWED_CHARS: usize = 60_000;
const MANUAL_TASK_DESCRIPTIONS: usize = 10;
const MANUAL_FULL_TASKS: usize = 5;
const CHANGE_BLOCKS: usize = 5;
const ARTIFACTS: usize = 50;
const TOOL_RESULTS: usize = 8;
const FIELD_CHARS: usize = 4_000;
const TASK_CHARS: usize = 1_500;
const COMMAND_CHARS: usize = 500;
const TOOL_RESULT_CHARS: usize = 1_400;
const TOOL_SUMMARY_MAX_TOKENS: u32 = 512;

const TOOL_SUMMARY_CONCURRENCY: usize = 4;
const TOOL_SUMMARY_TIMEOUT: Duration = Duration::from_secs(30);
const TOOL_SUMMARY_MAX_CHARS: usize = 2_000;
const TASK_SECTION_CHARS: usize = 40_000;

// Keeps one verbose task record from crowding out more recent actionable tasks.
const TASK_RECORD_CHARS: usize = 4_000;
const COMMAND_SECTION_CHARS: usize = 40_000;
const VIEWED_SECTION_CHARS: usize = 60_000;
const CHANGE_SECTION_CHARS: usize = 12_000;
const ARTIFACT_SECTION_CHARS: usize = 8_000;
const SUBAGENT_SECTION_CHARS: usize = 12_000;

const TOOL_SECTION_CHARS: usize = 10_000;
const TOOL_SUMMARY_SYSTEM_PROMPT: &str = "Compress only the observed tool response for later continuation. For tests or scripts, report success/failure and exact failing cases or reasons; for installations, report software and version or the failure reason; otherwise preserve the few facts useful later. Do not repeat or explain the tool call, speculate, or draw conclusions. Keep exact diagnostics, paths, artifact references, and unresolved actions when they matter. Return one compact line without labels such as command, response, or summary.";
const TRUNCATION_MARKER: &str = "...[truncated]";

pub(crate) const CHECKPOINT_ISSUE_UPDATES_KEY: &str = "checkpoint_issue_updates";
const UNRESOLVED_FOOTER: &str = "\n## UNRESOLVED WORK\nPreserve explicit pending items, failures, constraints, and user decisions shown above. Verify current files before editing.\n";
const ACTIVE_CHECKPOINT_FOOTER: &str = "Unchanged anchors in retained visible tool output remain usable. Checkpoint summaries are not anchor sources; if exact anchors are no longer visible, reread the affected path/range with include_anchors=true.\n";
const ACTIVE_RECENT_TOOL_ROUNDS: usize = 1;

/// Prepares completed history in the background and applies it at a stable revision.
#[derive(Debug, Default)]
pub(crate) struct HistoryProcessor {
    preparation: parking_lot::Mutex<Option<PreparationTask>>,
}

pub(crate) struct ActiveCheckpointContext<'a> {
    pub(crate) event_tx: &'a crate::SessionEventEmitter,
    pub(crate) run_cancel: &'a CancellationToken,
    pub(crate) graceful_cancel: &'a CancellationToken,
    pub(crate) execution: &'a ExecutionController,
    pub(crate) cause: &'a str,
}

#[derive(Debug)]
struct PreparationTask {
    handle: JoinHandle<Result<PreparedCheckpoint>>,
}

impl PreparationTask {
    fn new(handle: JoinHandle<Result<PreparedCheckpoint>>) -> Self {
        Self { handle }
    }
}

impl Drop for PreparationTask {
    fn drop(&mut self) {
        self.handle.abort();
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CheckpointKind {
    CompletedRun,
    ActiveRun,
}

#[derive(Debug)]
struct PreparedCheckpoint {
    source_revision: SessionRevision,
    source_boundary: String,
    observation_messages: Vec<Message>,
    facts: CheckpointFacts,
    usage: Usage,
    kind: CheckpointKind,
    represented_observation_sequence: Option<u64>,
    status: Option<mimir_tools::status_update::StatusSnapshot>,
}

#[derive(Clone)]
struct CompressionCancellation {
    hard: CancellationToken,
    graceful: CancellationToken,
    shutdown: CancellationToken,
}

impl CompressionCancellation {
    fn new(
        hard: &CancellationToken,
        graceful: &CancellationToken,
        shutdown: &CancellationToken,
    ) -> Self {
        Self {
            hard: hard.clone(),
            graceful: graceful.clone(),
            shutdown: shutdown.clone(),
        }
    }

    fn is_cancelled(&self) -> bool {
        self.hard.is_cancelled() || self.graceful.is_cancelled() || self.shutdown.is_cancelled()
    }

    async fn cancelled(&self) {
        tokio::select! {
            () = self.hard.cancelled() => {}
            () = self.graceful.cancelled() => {}
            () = self.shutdown.cancelled() => {}
        }
    }

    fn check(&self) -> Result<()> {
        if self.is_cancelled() {
            Err(MimirError::Cancelled)
        } else {
            Ok(())
        }
    }
}

async fn prepare_checkpoint(
    snapshot: Arc<SessionProjectionSnapshot>,
    completed_run: CompletedRun,
    summary: &SummaryRuntime,
    cancellation: &CompressionCancellation,
) -> Result<PreparedCheckpoint> {
    let (facts, usage) = CheckpointFacts::from_snapshot(&snapshot, summary, cancellation).await?;
    cancellation.check()?;
    Ok(PreparedCheckpoint {
        source_revision: snapshot.revision(),
        source_boundary: completed_run.source_boundary,
        observation_messages: completed_run.observation_messages,
        facts,
        usage,
        kind: CheckpointKind::CompletedRun,
        status: mimir_tools::status_update::latest_status_from_messages(&snapshot.model_messages),
        represented_observation_sequence: None,
    })
}

async fn prepare_active_checkpoint(
    snapshot: Arc<SessionProjectionSnapshot>,
    summary: &SummaryRuntime,
    cancellation: &CompressionCancellation,
    represented_observation_sequence: Option<u64>,
) -> Result<Option<PreparedCheckpoint>> {
    let (mut facts, raw_entries) = recover_checkpoint(&snapshot.projected_entries);
    let raw_start = snapshot
        .projected_entries
        .len()
        .saturating_sub(raw_entries.len());
    let checkpoint_follow_ups = retained_follow_ups(&snapshot.projected_entries[..raw_start]);
    facts.merge_retained_follow_ups(&checkpoint_follow_ups);
    let Some(cut_index) = active_tool_round_cut(raw_entries) else {
        return Ok(None);
    };
    let usage = facts
        .ingest_messages(&raw_entries[..=cut_index], summary, cancellation)
        .await?;

    let retained_tail = &raw_entries[cut_index.saturating_add(1)..];
    let retained_tail_follow_ups = retained_follow_ups(retained_tail);
    facts.merge_retained_follow_ups(&retained_tail_follow_ups);
    facts.ingest_subagents(&snapshot);
    facts.limit();

    let mut observation_messages = preserved_active_observations(
        &snapshot.projected_entries[..raw_start],
        &checkpoint_follow_ups,
    );
    observation_messages.extend(
        retained_tail
            .iter()
            .enumerate()
            .filter(|(index, _)| {
                !retained_tail_follow_ups
                    .iter()
                    .any(|follow_up| follow_up.removable_indices.contains(index))
            })
            .map(|(_, entry)| entry.message()),
    );
    let candidate_chars = message_chars(
        std::iter::once(Message::user(facts.render_for(
            SessionCompactionTrigger::Automatic,
            CheckpointKind::ActiveRun,
        )))
        .chain(observation_messages.iter().cloned()),
    );
    let current_chars = message_chars(snapshot.model_messages.iter().cloned());
    if candidate_chars >= current_chars {
        return Ok(None);
    }
    cancellation.check()?;
    Ok(Some(PreparedCheckpoint {
        source_revision: snapshot.revision(),
        source_boundary: raw_entries[cut_index].entry_id().to_string(),
        observation_messages,
        facts,
        usage,
        kind: CheckpointKind::ActiveRun,
        status: mimir_tools::status_update::latest_status_from_messages(
            &snapshot.projected_entries[..=raw_start + cut_index]
                .iter()
                .map(ProjectedSessionEntry::message)
                .collect::<Vec<_>>(),
        ),
        represented_observation_sequence,
    }))
}

fn active_tool_round_cut(entries: &[ProjectedSessionEntry]) -> Option<usize> {
    let complete_rounds = complete_tool_rounds(entries);
    let default_cut = complete_rounds
        .len()
        .checked_sub(ACTIVE_RECENT_TOOL_ROUNDS.saturating_add(1))?;
    let cut_round = complete_rounds
        .iter()
        .rposition(|(start, end)| round_has_images(entries, *start, *end))
        .filter(|visual_round| *visual_round <= default_cut)
        .and_then(|visual_round| visual_round.checked_sub(1))
        .unwrap_or(default_cut);
    complete_rounds.get(cut_round).map(|(_, end)| *end)
}

fn round_has_images(entries: &[ProjectedSessionEntry], start: usize, end: usize) -> bool {
    entries
        .iter()
        .take(end.saturating_add(1))
        .skip(start)
        .any(|entry| {
            matches!(
                entry.message(),
                Message::ToolResult(result) if result.has_model_images()
            )
        })
}

fn complete_tool_rounds(entries: &[ProjectedSessionEntry]) -> Vec<(usize, usize)> {
    let mut complete_rounds = Vec::new();
    let mut index = 0usize;
    while index < entries.len() {
        let message = entries[index].message();
        let Message::Assistant(_) = &message else {
            index = index.saturating_add(1);
            continue;
        };
        let calls = message
            .get_tool_call_blocks()
            .into_iter()
            .filter_map(|block| match block {
                mimir_types::ContentBlock::ToolCall { id, name, .. } => {
                    Some((id.as_str(), name.as_str()))
                }
                _ => None,
            })
            .collect::<Vec<_>>();
        if calls.is_empty() {
            index = index.saturating_add(1);
            continue;
        }
        let mut end = index;
        while let Some(Message::ToolResult(_)) = entries
            .get(end.saturating_add(1))
            .map(ProjectedSessionEntry::message)
        {
            end = end.saturating_add(1);
        }
        let results = entries
            .iter()
            .take(end.saturating_add(1))
            .skip(index.saturating_add(1))
            .filter_map(|entry| match entry.message() {
                Message::ToolResult(result) => Some((result.tool_call_id, result.tool_name)),
                Message::User(_) | Message::Assistant(_) | Message::System(_) => None,
            })
            .collect::<Vec<_>>();
        if calls.len() == results.len()
            && calls.iter().all(|call| {
                results
                    .iter()
                    .filter(|result| result.0 == call.0 && result.1 == call.1)
                    .count()
                    == 1
            })
        {
            complete_rounds.push((index, end));
        }
        index = end.saturating_add(1);
    }
    complete_rounds
}

#[derive(Debug)]
struct RetainedFollowUp {
    fact: FollowUpFact,
    removable_indices: Vec<usize>,
}

fn bounded_follow_up_prompt(prompt: &str, max_chars: usize) -> String {
    if prompt.chars().count() <= max_chars {
        return prompt.to_string();
    }
    let Some(delegated_task) = extract_last_tag(prompt, "delegated_task") else {
        return bounded(prompt, max_chars);
    };
    let open = "<delegated_task>\n";
    let close = "\n</delegated_task>";
    let wrapper_chars = open.chars().count() + close.chars().count();
    if max_chars <= wrapper_chars + TRUNCATION_MARKER.chars().count() {
        return bounded(prompt, max_chars);
    }
    let body_chars = max_chars - wrapper_chars;
    let delegated_task = mimir_types::text::truncate_middle_with_marker(
        delegated_task.trim(),
        body_chars,
        TRUNCATION_MARKER,
    );
    format!("{open}{delegated_task}{close}")
}

fn retained_follow_ups(entries: &[ProjectedSessionEntry]) -> Vec<RetainedFollowUp> {
    let mut retained = Vec::<RetainedFollowUp>::new();
    let mut pending = None;
    for (index, entry) in entries.iter().enumerate() {
        let message = entry.message();
        match &message {
            Message::User(_) => {
                pending = None;
                if let SemanticUserTurn::FollowUp(prompt) =
                    semantic_user_turn(&message.model_text())
                    && !prompt.is_empty()
                {
                    retained.push(RetainedFollowUp {
                        fact: FollowUpFact {
                            prompt: bounded_follow_up_prompt(&prompt, TASK_CHARS),
                            response: None,
                        },
                        removable_indices: vec![index],
                    });
                    pending = retained.len().checked_sub(1);
                }
            }
            Message::Assistant(_) => {
                let text = message.display_text();
                if !text.trim().is_empty()
                    && let Some(pending_index) = pending.take()
                {
                    retained[pending_index].fact.response =
                        Some(bounded(&sanitize_factual_text(text.trim()), TASK_CHARS));
                    if message.get_tool_call_blocks().is_empty() {
                        retained[pending_index].removable_indices.push(index);
                    }
                }
            }
            Message::ToolResult(_) | Message::System(_) => {}
        }
    }
    retained
}

fn preserved_active_observations(
    entries: &[ProjectedSessionEntry],
    retained_follow_ups: &[RetainedFollowUp],
) -> Vec<Message> {
    let complete_rounds = complete_tool_rounds(entries);
    let retained_rounds = complete_rounds
        .len()
        .saturating_sub(ACTIVE_RECENT_TOOL_ROUNDS);
    let retained_rounds = &complete_rounds[retained_rounds..];
    entries
        .iter()
        .enumerate()
        .filter(|(index, _)| {
            !retained_follow_ups
                .iter()
                .any(|follow_up| follow_up.removable_indices.contains(index))
        })
        .filter_map(|(index, entry)| {
            retained_rounds
                .iter()
                .any(|(start, end)| (*start..=*end).contains(&index))
                .then(|| entry.message())
                .or_else(|| preserved_active_user_message(entry))
        })
        .collect()
}

fn preserved_active_user_message(entry: &ProjectedSessionEntry) -> Option<Message> {
    let message = entry.message();
    let Message::User(user) = &message else {
        return None;
    };
    if message.model_text().starts_with(CHECKPOINT_HEADER) {
        return None;
    }
    ToolOutputProjection::from_details(&user.details, message.model_text())
        .is_none()
        .then_some(message)
}

fn message_chars(messages: impl IntoIterator<Item = Message>) -> usize {
    messages
        .into_iter()
        .map(|message| message.model_text().chars().count())
        .sum()
}

impl HistoryProcessor {
    pub(crate) const fn new() -> Self {
        Self {
            preparation: parking_lot::Mutex::new(None),
        }
    }

    /// Starts preparation after a completed run is durably recorded.
    pub(crate) async fn prepare_after_run(&self, agent: &Agent) -> Result<()> {
        let Some(memory) = agent.integrations.memory.as_ref() else {
            return Ok(());
        };
        let snapshot = load_snapshot(memory, agent.session_id()).await?;
        if !crate::history_compression::checkpoint_input_pressure(
            projected_prompt_tokens(&snapshot),
            agent.model_context_window(agent.model.model.as_deref().unwrap_or_default()),
        ) {
            return Ok(());
        }
        let Some(completed_run) =
            checkpoint_eligible(&snapshot, SessionCompactionTrigger::Automatic)
        else {
            return Ok(());
        };

        let mut preparation = self.preparation.lock();
        if preparation.is_some() {
            return Ok(());
        }
        let summary = Arc::clone(&agent.runtime.summary);
        let shutdown = agent.runtime.cancel_token.clone();
        *preparation = Some(PreparationTask::new(tokio::spawn(async move {
            let cancellation = CompressionCancellation::new(&shutdown, &shutdown, &shutdown);
            prepare_checkpoint(snapshot, completed_run, &summary, &cancellation).await
        })));
        Ok(())
    }

    /// Applies prepared completed history before the next persisted input.
    pub(crate) async fn process_before_run(
        &self,
        agent: &Agent,
        event_tx: &crate::SessionEventEmitter,
        run_cancel: &CancellationToken,
        graceful_cancel: &CancellationToken,
        execution: &ExecutionController,
        prospective_user_message: &Message,
    ) -> Result<()> {
        let Some(memory) = agent.integrations.memory.as_ref() else {
            return Ok(());
        };
        let snapshot = load_snapshot(memory, agent.session_id()).await?;
        let prospective_tokens = crate::context_analyzer::analyze_context(
            None,
            None,
            std::slice::from_ref(prospective_user_message),
        )
        .total_tokens;
        if !crate::history_compression::checkpoint_input_pressure(
            projected_prompt_tokens(&snapshot).saturating_add(prospective_tokens),
            agent.model_context_window(agent.model.model.as_deref().unwrap_or_default()),
        ) {
            return Ok(());
        }
        let cancellation =
            CompressionCancellation::new(run_cancel, graceful_cancel, &agent.runtime.cancel_token);
        if run_cancel.is_cancelled() || agent.runtime.cancel_token.is_cancelled() {
            return Err(MimirError::Cancelled);
        }
        if graceful_cancel.is_cancelled() {
            return Ok(());
        }
        let deadline = match execution.checkpoint_grant() {
            CheckpointAdmission::Unbounded => None,
            CheckpointAdmission::Granted(grant) => Some(grant.deadline),
            CheckpointAdmission::InsufficientTime => return Ok(()),
        };
        let processing = async {
            let Some(prepared) = self
                .prepared_checkpoint(agent, SessionCompactionTrigger::Automatic, &cancellation)
                .await?
            else {
                return Ok(());
            };
            match self
                .apply(
                    agent,
                    event_tx,
                    prepared,
                    SessionCompactionTrigger::Automatic,
                    &cancellation,
                    None,
                    None,
                )
                .await
            {
                Ok(_) => Ok(()),
                Err(MimirError::Cancelled)
                    if graceful_cancel.is_cancelled()
                        && !run_cancel.is_cancelled()
                        && !agent.runtime.cancel_token.is_cancelled() =>
                {
                    Ok(())
                }
                Err(error) => Err(error),
            }
        };
        if let Some(deadline) = deadline {
            let Ok(result) = tokio::time::timeout_at(deadline, processing).await else {
                emit_checkpoint_now(
                    agent,
                    event_tx,
                    SessionCompactionTrigger::Automatic,
                    HistoryCheckpointPhase::Skipped,
                    Some("checkpoint reached the hard deadline before the run".to_string()),
                    None,
                    true,
                );
                return Ok(());
            };
            result
        } else {
            processing.await
        }
    }

    /// Applies a reducing checkpoint at a persisted complete tool-round boundary.
    pub(crate) async fn process_active_run(
        &self,
        agent: &Agent,
        context: ActiveCheckpointContext<'_>,
    ) -> Result<crate::HistoryCompressionOutcome> {
        let started = tokio::time::Instant::now();
        let diagnostics = ActiveCheckpointDiagnostics {
            started,
            execution: context.execution,
        };
        let deadline = match context.execution.checkpoint_grant() {
            CheckpointAdmission::Unbounded => None,
            CheckpointAdmission::Granted(grant) => Some(grant.deadline),
            CheckpointAdmission::InsufficientTime => {
                emit_checkpoint_with_diagnostics(
                    agent,
                    context.event_tx,
                    SessionCompactionTrigger::Automatic,
                    HistoryCheckpointPhase::Skipped,
                    Some(format!(
                        "{}: insufficient time before the hard deadline for a useful checkpoint",
                        context.cause
                    )),
                    Some(&diagnostics),
                    true,
                );
                return Ok(crate::HistoryCompressionOutcome::TimeUnavailable);
            }
        };
        let processing = self.process_active_run_inner(agent, &context, &diagnostics);
        if let Some(deadline) = deadline {
            let Ok(result) = tokio::time::timeout_at(deadline, processing).await else {
                emit_checkpoint_now(
                    agent,
                    context.event_tx,
                    SessionCompactionTrigger::Automatic,
                    HistoryCheckpointPhase::Skipped,
                    Some(format!(
                        "{}: checkpoint reached the hard deadline",
                        context.cause
                    )),
                    Some(&diagnostics),
                    true,
                );
                return Ok(crate::HistoryCompressionOutcome::TimeUnavailable);
            };
            result
        } else {
            processing.await
        }
    }

    async fn process_active_run_inner(
        &self,
        agent: &Agent,
        context: &ActiveCheckpointContext<'_>,
        diagnostics: &ActiveCheckpointDiagnostics<'_>,
    ) -> Result<crate::HistoryCompressionOutcome> {
        let Some(memory) = agent.integrations.memory.as_ref() else {
            return Ok(crate::HistoryCompressionOutcome::NoCompletedHistory);
        };
        let cancellation = CompressionCancellation::new(
            context.run_cancel,
            context.graceful_cancel,
            &agent.runtime.cancel_token,
        );
        cancellation.check()?;
        let represented_observation_sequence = agent
            .runtime
            .tools
            .tool_runtime
            .latest_runtime_observation_sequence();
        let preparation = async {
            let snapshot = load_snapshot(memory, agent.session_id()).await?;
            if !snapshot
                .run_lifecycle
                .as_ref()
                .is_some_and(|run| run.status == RunLifecycleStatus::Started)
            {
                return Ok(None);
            }
            prepare_active_checkpoint(
                snapshot,
                &agent.runtime.summary,
                &cancellation,
                represented_observation_sequence,
            )
            .await
        };
        let prepared = preparation.await?;
        let Some(prepared) = prepared else {
            emit_checkpoint_with_diagnostics(
                agent,
                context.event_tx,
                SessionCompactionTrigger::Automatic,
                HistoryCheckpointPhase::Skipped,
                Some(format!(
                    "{}: no legal reducing complete tool-round cut",
                    context.cause
                )),
                Some(diagnostics),
                true,
            );
            return Ok(crate::HistoryCompressionOutcome::NoCompletedHistory);
        };
        self.apply(
            agent,
            context.event_tx,
            prepared,
            SessionCompactionTrigger::Automatic,
            &cancellation,
            Some(context.cause.to_string()),
            Some(diagnostics),
        )
        .await
    }

    /// Persists and emits token counts measured after a checkpoint rebuild.
    pub(crate) async fn record_measurement(
        agent: &Agent,
        event_tx: &crate::SessionEventEmitter,
        projection: &Arc<SessionProjectionSnapshot>,
        basis: SessionCompactionMeasurementBasis,
        cause: &str,
        request_tokens: (u64, u64),
        execution: Option<&ExecutionController>,
    ) -> Result<Arc<SessionProjectionSnapshot>> {
        let (before_request_tokens, after_request_tokens) = request_tokens;
        let checkpoint = projection.latest_compaction.as_ref().ok_or_else(|| {
            MimirError::Config(
                "Applied checkpoint projection has no checkpoint identity".to_string(),
            )
        })?;
        let checkpoint_id = checkpoint.entry_id.clone();
        let trigger = checkpoint.compaction.trigger;
        let measurement = SessionCompactionMeasurement {
            checkpoint_id: checkpoint_id.clone(),
            basis,
            before_tokens: before_request_tokens,
            after_tokens: after_request_tokens,
        };
        let memory = memory(agent)?;
        let outcome = match memory
            .append_entries_if_revision(
                agent.session_id(),
                &projection.revision(),
                &[SessionAppendItem::CompactionMeasurement(measurement)],
            )
            .await
        {
            Ok(outcome) => outcome,
            Err(error) => {
                tracing::warn!(
                    target: "mimir_agent",
                    session_id = agent.session_id(),
                    checkpoint_id,
                    error = %error,
                    "failed to persist checkpoint token measurement"
                );
                return Ok(Arc::clone(projection));
            }
        };
        if matches!(outcome, SessionRevisionAppendOutcome::Stale { .. }) {
            tracing::warn!(
                target: "mimir_agent",
                session_id = agent.session_id(),
                checkpoint_id,
                "session changed before checkpoint token measurement could be persisted"
            );
            return Ok(Arc::clone(projection));
        }
        let refreshed_projection = match load_snapshot(memory, agent.session_id()).await {
            Ok(projection) => projection,
            Err(error) => {
                tracing::warn!(
                    target: "mimir_agent",
                    session_id = agent.session_id(),
                    checkpoint_id,
                    error = %error,
                    "checkpoint token measurement persisted but refreshed projection could not be loaded"
                );
                Arc::clone(projection)
            }
        };
        if let Some(execution) = execution {
            emit(
                agent,
                event_tx,
                &SessionEvent::Context(ContextEvent::CheckpointMeasurement(
                    HistoryCheckpointMeasurement {
                        checkpoint_id,
                        basis,
                        trigger,
                        cause: cause.to_string(),
                        before_request_tokens,
                        after_request_tokens,
                        execution: execution.snapshot(),
                    },
                )),
            );
        }
        Ok(refreshed_projection)
    }

    /// Immediately compresses completed work while the agent is idle.
    pub(crate) async fn process_manual(
        &self,
        agent: &Agent,
        cancel: &CancellationToken,
    ) -> Result<crate::HistoryCompressionOutcome> {
        let cancellation =
            CompressionCancellation::new(cancel, cancel, &agent.runtime.cancel_token);
        cancellation.check()?;
        let before = load_snapshot(memory(agent)?, agent.session_id()).await?;
        let before_tokens = projected_prompt_tokens(&before);
        let Some(prepared) = self
            .prepared_checkpoint(agent, SessionCompactionTrigger::Manual, &cancellation)
            .await?
        else {
            return Ok(crate::HistoryCompressionOutcome::NoCompletedHistory);
        };
        let event_tx = agent.event_emitter().new_activity();
        let outcome = self
            .apply(
                agent,
                &event_tx,
                prepared,
                SessionCompactionTrigger::Manual,
                &cancellation,
                None,
                None,
            )
            .await?;
        let crate::HistoryCompressionOutcome::Applied {
            projection,
            used_prompt_tokens,
        } = outcome
        else {
            return Ok(outcome);
        };
        let projection = Self::record_measurement(
            agent,
            &event_tx,
            &projection,
            SessionCompactionMeasurementBasis::ProjectedMessages,
            "manual projected messages",
            (before_tokens, used_prompt_tokens),
            None,
        )
        .await?;

        let usage = projected_prompt_usage(&projection);
        let context_window =
            agent.model_context_window(agent.model.model.as_deref().unwrap_or_default());
        emit(
            agent,
            &event_tx,
            &SessionEvent::Context(ContextEvent::Projection {
                projection: Arc::clone(&projection),
                usage,
                context_window,
            }),
        );
        Ok(crate::HistoryCompressionOutcome::Applied {
            used_prompt_tokens: projected_prompt_tokens(&projection),
            projection,
        })
    }

    async fn prepared_checkpoint(
        &self,
        agent: &Agent,
        trigger: SessionCompactionTrigger,
        cancellation: &CompressionCancellation,
    ) -> Result<Option<PreparedCheckpoint>> {
        let task = self.preparation.lock().take();
        if let Some(mut task) = task {
            let joined = tokio::select! {
                result = &mut task.handle => result,
                () = cancellation.cancelled() => {
                    let mut preparation = self.preparation.lock();
                    if preparation.is_none() {
                        *preparation = Some(task);
                    }
                    return Err(MimirError::Cancelled);
                }
            };
            let result = joined
                .map_err(|error| {
                    MimirError::Other(anyhow::anyhow!("history preparation task failed: {error}"))
                })
                .and_then(std::convert::identity);
            return match result {
                Ok(prepared) => Ok(Some(prepared)),
                Err(MimirError::Cancelled) => Err(MimirError::Cancelled),
                Err(_) if trigger == SessionCompactionTrigger::Automatic => Ok(None),
                Err(error) => Err(error),
            };
        }

        cancellation.check()?;
        let snapshot = load_snapshot(memory(agent)?, agent.session_id()).await?;
        cancellation.check()?;
        let Some(completed_run) = checkpoint_eligible(&snapshot, trigger) else {
            return Ok(None);
        };
        prepare_checkpoint(
            snapshot,
            completed_run,
            &agent.runtime.summary,
            cancellation,
        )
        .await
        .map(Some)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "checkpoint commit orchestration keeps lifecycle diagnostics adjacent"
    )]
    async fn apply(
        &self,
        agent: &Agent,
        event_tx: &crate::SessionEventEmitter,
        prepared: PreparedCheckpoint,
        trigger: SessionCompactionTrigger,
        cancellation: &CompressionCancellation,
        cause: Option<String>,
        diagnostics: Option<&ActiveCheckpointDiagnostics<'_>>,
    ) -> Result<crate::HistoryCompressionOutcome> {
        emit_checkpoint_with_diagnostics(
            agent,
            event_tx,
            trigger,
            HistoryCheckpointPhase::Running,
            cause,
            diagnostics,
            false,
        );
        let result: Result<crate::HistoryCompressionOutcome> = async {
            cancellation.check()?;
            let PreparedCheckpoint {
                source_revision,
                source_boundary,
                observation_messages,
                facts,
                usage,
                kind,
                represented_observation_sequence,
                status,
            } = prepared;
            let checkpoint_text = facts.render_for(trigger, kind);
            let mut checkpoint_details =
                crate::runner::tool_output::checkpoint_artifact_details(&facts.artifacts);
            checkpoint_details["history_checkpoint"] = serde_json::Value::Bool(true);
            checkpoint_details[mimir_tools::status_update::STATUS_SNAPSHOT_DETAILS_KEY] =
                serde_json::json!(status);

            checkpoint_details[CHECKPOINT_ISSUE_UPDATES_KEY] =
                serde_json::json!(facts.issue_updates(trigger));
            let mut messages = vec![Message::user_with_details(
                checkpoint_text,
                checkpoint_details,
            )];
            if trigger == SessionCompactionTrigger::Automatic {
                messages.extend(observation_messages);
            }
            let entry = SessionAppendItem::Compaction(SessionCompaction {
                trigger,
                source_revision: source_revision.clone(),
                source_boundary,
                usage,
                messages,
            });

            cancellation.check()?;

            let outcome = memory(agent)?
                .append_entries_if_revision(agent.session_id(), &source_revision, &[entry])
                .await
                .map_err(MimirError::from)?;
            if matches!(outcome, SessionRevisionAppendOutcome::Stale { .. }) {
                emit_checkpoint_with_diagnostics(
                    agent,
                    event_tx,
                    trigger,
                    HistoryCheckpointPhase::Skipped,
                    Some("session revision or active leaf changed".to_string()),
                    diagnostics,
                    true,
                );
                return Ok(crate::HistoryCompressionOutcome::SessionChanged);
            }
            let projection = load_snapshot(memory(agent)?, agent.session_id()).await?;
            agent
                .conversation
                .messages
                .lock()
                .clone_from(&projection.model_messages);
            agent.restore_status_state(&projection.model_messages);
            crate::runner::history::restore_session_projection(agent, &projection).await?;
            agent.runtime.tools.tool_runtime.clear_read_hashes();

            if let Some(sequence) = represented_observation_sequence {
                agent
                    .runtime
                    .tools
                    .tool_runtime
                    .clear_runtime_observations_through(sequence);
            }
            Ok(finish_applied_checkpoint(
                agent,
                event_tx,
                trigger,
                diagnostics,
                projection,
            ))
        }
        .await;
        if let Err(error) = &result {
            emit_checkpoint_with_diagnostics(
                agent,
                event_tx,
                trigger,
                HistoryCheckpointPhase::Failed,
                Some(error.to_string()),
                diagnostics,
                true,
            );
        }
        result
    }
}

fn finish_applied_checkpoint(
    agent: &Agent,
    event_tx: &crate::SessionEventEmitter,
    trigger: SessionCompactionTrigger,
    diagnostics: Option<&ActiveCheckpointDiagnostics<'_>>,
    projection: Arc<SessionProjectionSnapshot>,
) -> crate::HistoryCompressionOutcome {
    let duration_ms = diagnostics.map(|diagnostics| {
        u64::try_from(diagnostics.started.elapsed().as_millis()).unwrap_or(u64::MAX)
    });
    let checkpoint_id = projection
        .latest_compaction
        .as_ref()
        .map(|checkpoint| checkpoint.entry_id.clone());
    emit(
        agent,
        event_tx,
        &SessionEvent::Context(ContextEvent::Checkpoint(HistoryCheckpointEvent {
            checkpoint_id,
            trigger,
            phase: HistoryCheckpointPhase::Applied,
            reason: None,
            duration_ms,
            execution: diagnostics.map(|value| value.execution.snapshot()),
        })),
    );
    let usage = projected_prompt_usage(&projection);
    let context_window =
        agent.model_context_window(agent.model.model.as_deref().unwrap_or_default());
    emit(
        agent,
        event_tx,
        &SessionEvent::Context(ContextEvent::Projection {
            projection: Arc::clone(&projection),
            usage,
            context_window,
        }),
    );

    crate::HistoryCompressionOutcome::Applied {
        projection,
        used_prompt_tokens: usage.used_prompt_tokens,
    }
}

fn projected_prompt_usage(
    snapshot: &SessionProjectionSnapshot,
) -> crate::context_analyzer::PromptTokenUsage {
    crate::context_analyzer::reconcile_projected_prompt_tokens(&snapshot.model_messages)
}

fn projected_prompt_tokens(snapshot: &SessionProjectionSnapshot) -> u64 {
    projected_prompt_usage(snapshot).used_prompt_tokens
}

fn checkpoint_eligible(
    snapshot: &SessionProjectionSnapshot,
    trigger: SessionCompactionTrigger,
) -> Option<CompletedRun> {
    let completed_run = snapshot.latest_completed_run.clone()?;
    let latest_checkpoint = snapshot
        .latest_compaction
        .as_ref()
        .map(|entry| &entry.compaction);
    match latest_checkpoint {
        Some(checkpoint)
            if checkpoint.source_boundary == completed_run.source_boundary
                && (trigger == SessionCompactionTrigger::Automatic
                    || checkpoint.trigger == SessionCompactionTrigger::Manual) =>
        {
            None
        }
        _ => Some(completed_run),
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct CheckpointFacts {
    tasks: Vec<TaskFact>,

    issue_updates: Vec<String>,
    commands: Vec<CommandFact>,
    viewed_code: Vec<ViewedCodeFact>,
    changes: Vec<ChangeFact>,
    artifacts: Vec<crate::RawOutputArtifact>,
    subagents: Vec<SubagentFact>,
    tool_outcomes: Vec<ToolOutcomeFact>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
struct TaskFact {
    request: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    follow_ups: Vec<FollowUpFact>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    outcome: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
struct FollowUpFact {
    prompt: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    response: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
struct CommandFact {
    command: String,
    count: usize,
    exit_code: Option<i32>,
    timed_out: bool,
    outcome: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    failures: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
struct ViewedCodeFact {
    path: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    start_line: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    end_line: Option<u64>,
    lines: u64,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    content: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
struct ChangeFact {
    path: String,
    status: String,
    additions: u64,
    deletions: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
struct SubagentFact {
    agent_id: String,
    agent: String,
    description: String,
    status: SubagentRunStatus,
    #[serde(default, skip_serializing_if = "is_false")]
    continued: bool,
    result_preview: String,
    result_truncated: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    changed_files: Vec<String>,
    #[serde(default, skip_serializing_if = "is_zero")]
    omitted_changed_files: usize,
}

impl SubagentFact {
    fn from_run(run: &SubagentRunPresentation) -> Self {
        Self {
            agent_id: bounded(&run.agent_id, FIELD_CHARS),
            agent: bounded(&run.agent, FIELD_CHARS),
            description: bounded(&run.description, FIELD_CHARS),
            status: run.status,

            continued: run.continued,
            result_preview: String::new(),
            result_truncated: false,
            changed_files: Vec::new(),
            omitted_changed_files: 0,
        }
    }

    fn from_completion(completion: &mimir_types::PromptCommandSubagentCompletion) -> Self {
        Self {
            agent_id: bounded(completion.agent_id(), FIELD_CHARS),
            agent: bounded(completion.agent(), FIELD_CHARS),
            description: bounded(completion.description(), FIELD_CHARS),
            status: completion.status(),
            continued: completion.run.continued,
            result_preview: bounded(
                &sanitize_factual_text(completion.result_preview()),
                FIELD_CHARS,
            ),
            result_truncated: completion.result_truncated(),
            changed_files: completion
                .changed_files()
                .iter()
                .map(|path| bounded(path, FIELD_CHARS))
                .collect(),
            omitted_changed_files: completion.omitted_changed_files(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
struct ToolOutcomeFact {
    tool: String,
    failed: bool,
    outcome: String,
}

#[expect(
    clippy::trivially_copy_pass_by_ref,
    reason = "Serde skip predicates require a borrowed field"
)]
fn is_zero(value: &usize) -> bool {
    *value == 0
}

#[expect(
    clippy::trivially_copy_pass_by_ref,
    reason = "Serde skip predicates require a borrowed field"
)]
const fn is_false(value: &bool) -> bool {
    !*value
}

impl CheckpointFacts {
    fn issue_updates(&self, trigger: SessionCompactionTrigger) -> Vec<String> {
        if !self.issue_updates.is_empty() {
            return crate::history_compression::bounded_issue_updates(self.issue_updates.clone());
        }
        crate::history_compression::bounded_issue_updates(
            selected_tasks(&self.tasks, trigger)
                .into_iter()
                .flat_map(|task| {
                    std::iter::once(task.request).chain(
                        task.follow_ups
                            .into_iter()
                            .map(|follow_up| follow_up.prompt),
                    )
                }),
        )
    }

    async fn from_snapshot(
        snapshot: &SessionProjectionSnapshot,
        summary: &SummaryRuntime,
        cancellation: &CompressionCancellation,
    ) -> Result<(Self, Usage)> {
        let (mut facts, raw_entries) = recover_checkpoint(&snapshot.projected_entries);
        let usage = facts
            .ingest_messages(raw_entries, summary, cancellation)
            .await?;
        facts.ingest_subagents(snapshot);
        facts.limit();
        Ok((facts, usage))
    }

    async fn ingest_messages(
        &mut self,
        entries: &[ProjectedSessionEntry],
        summary: &SummaryRuntime,
        cancellation: &CompressionCancellation,
    ) -> Result<Usage> {
        let jobs = entries
            .iter()
            .filter_map(|entry| {
                let message = entry.message();
                let (text, projection) = match &message {
                    Message::User(user) => {
                        let text = sanitize_factual_text(&message.model_text());
                        let projection =
                            ToolOutputProjection::from_details(&user.details, text.clone())?;
                        (text, Some(projection))
                    }
                    Message::ToolResult(result) => {
                        let text = sanitize_factual_text(&result.display_content_text());
                        let projection =
                            ToolOutputProjection::from_details(&result.details, text.clone());
                        (text, projection)
                    }
                    Message::Assistant(_) | Message::System(_) => return None,
                };
                let eligible = projection.as_ref().is_some_and(summary_eligible);
                Some((text, eligible))
            })
            .collect::<Vec<_>>();
        let summaries = summarize_jobs(summary, jobs, TOOL_SUMMARY_TIMEOUT, cancellation).await?;
        let mut usage = Usage::default();
        let mut summaries = summaries.into_iter().map(|(summary, call_usage)| {
            usage.merge(&call_usage);
            summary
        });

        for entry in entries {
            let message = entry.message();
            match &message {
                Message::User(user) => {
                    let text = sanitize_factual_text(&message.model_text());
                    if let Some(projection) =
                        ToolOutputProjection::from_details(&user.details, text.clone())
                    {
                        let outcome = summaries.next().flatten();
                        self.ingest_tool(
                            mimir_tools::tool_names::SHELL,
                            &text,
                            Some(&projection),
                            outcome.as_deref(),
                        );
                    } else if !message.display_text().trim().is_empty() {
                        self.ingest_user(&message.model_text());
                    }
                }
                Message::Assistant(_) => self.ingest_assistant(&message.display_text()),
                Message::ToolResult(result) => {
                    let text = sanitize_factual_text(&result.display_content_text());
                    let projection =
                        ToolOutputProjection::from_details(&result.details, text.clone());
                    let outcome = summaries.next().flatten();
                    let tool_label = result
                        .presentation
                        .as_ref()
                        .and_then(|presentation| presentation.summary.as_deref())
                        .filter(|summary| !summary.trim().is_empty())
                        .unwrap_or(&result.tool_name);
                    self.ingest_tool(tool_label, &text, projection.as_ref(), outcome.as_deref());
                }
                Message::System(_) => {}
            }
        }
        cancellation.check()?;
        Ok(usage)
    }

    fn merge_retained_follow_ups(&mut self, retained: &[RetainedFollowUp]) {
        let Some(task) = self.tasks.last_mut() else {
            return;
        };
        task.follow_ups
            .extend(retained.iter().map(|retained| retained.fact.clone()));
    }

    fn ingest_user(&mut self, text: &str) {
        if text.starts_with(CHECKPOINT_HEADER) {
            return;
        }
        match semantic_user_turn(text) {
            SemanticUserTurn::Request(request) if !request.is_empty() => {
                if !self.issue_updates.is_empty() {
                    self.issue_updates.push(request.clone());
                }
                self.tasks.push(TaskFact {
                    request,
                    follow_ups: Vec::new(),
                    outcome: None,
                });
            }
            SemanticUserTurn::FollowUp(prompt) if !prompt.is_empty() => {
                if !self.issue_updates.is_empty() {
                    self.issue_updates.push(prompt.clone());
                }
                if let Some(task) = self.tasks.last_mut() {
                    task.follow_ups.push(FollowUpFact {
                        prompt,
                        response: None,
                    });
                } else {
                    self.tasks.push(TaskFact {
                        request: prompt,
                        follow_ups: Vec::new(),
                        outcome: None,
                    });
                }
            }
            SemanticUserTurn::Request(_) | SemanticUserTurn::FollowUp(_) => {}
        }
    }

    fn ingest_assistant(&mut self, text: &str) {
        let text = text.trim();
        if text.is_empty() {
            return;
        }
        let text = bounded(&sanitize_factual_text(text), TASK_CHARS);
        let Some(task) = self.tasks.last_mut() else {
            return;
        };
        if let Some(follow_up) = task
            .follow_ups
            .iter_mut()
            .rev()
            .find(|follow_up| follow_up.response.is_none())
        {
            follow_up.response = Some(text);
        } else {
            task.outcome = Some(text);
        }
    }

    fn ingest_tool(
        &mut self,
        name: &str,
        text: &str,
        projection: Option<&ToolOutputProjection>,
        summary: Option<&str>,
    ) {
        let Some(projection) = projection else { return };
        if let Some(shell) = projection.retention.shell.as_ref() {
            let command = normalize_command(&shell.command);
            if !command.is_empty() {
                self.merge_command(CommandFact {
                    command: bounded(&command, COMMAND_CHARS),
                    count: 1,
                    exit_code: shell.exit_code,
                    timed_out: shell.timed_out,
                    outcome: summary
                        .map_or_else(|| deterministic_response_summary(text), ToOwned::to_owned),
                    failures: projection
                        .retention
                        .failure
                        .critical_lines
                        .iter()
                        .take(10)
                        .map(|line| bounded(&sanitize_factual_text(line), 250))
                        .collect(),
                });
            }
        }
        for read in &projection.retention.source_reads {
            let lines = viewed_line_count(read.start_line, read.end_line, read.total_lines);
            self.merge_viewed(ViewedCodeFact {
                path: bounded(&read.path, FIELD_CHARS),
                start_line: read.start_line,
                end_line: read.end_line,
                lines,
                content: sanitize_read_content(&read_content(
                    text,
                    &read.path,
                    projection.retention.source_reads.len(),
                )),
            });
        }
        for change in &projection.retention.file_changes {
            self.merge_change(ChangeFact {
                path: bounded(&change.path, FIELD_CHARS),
                status: format!("{:?}", change.status),
                additions: change.additions,
                deletions: change.deletions,
            });
        }
        if let Some(artifact) = projection.raw_artifact.as_ref()
            && !self
                .artifacts
                .iter()
                .any(|existing| existing.path == artifact.path)
        {
            self.artifacts.push(artifact.clone());
        }
        if projection.retention.shell.is_none()
            && projection.retention.file_changes.is_empty()
            && projection.retention.source_reads.is_empty()
        {
            self.tool_outcomes.push(ToolOutcomeFact {
                tool: bounded(name, COMMAND_CHARS),
                failed: projection.retention.failure.is_error,
                outcome: summary
                    .map_or_else(|| deterministic_response_summary(text), ToOwned::to_owned),
            });
        }
    }

    fn ingest_subagents(&mut self, snapshot: &SessionProjectionSnapshot) {
        for fact in snapshot.projected_entries.iter().filter_map(|entry| {
            let Message::ToolResult(result) = entry.message() else {
                return None;
            };
            let run = result.presentation.as_ref()?.subagent.as_ref()?;
            if result.tool_name == "agent" && run.background && !run.status.is_terminal() {
                return Some(SubagentFact::from_run(run));
            }
            if !run.status.is_terminal()
                || !matches!(result.tool_name.as_str(), "agent" | "get_subagent_result")
            {
                return None;
            }
            let result_preview = sanitize_factual_text(&result.display_content_text());
            let result_truncated = result_preview.chars().count() > FIELD_CHARS;
            let mut fact = SubagentFact::from_run(run);
            fact.result_preview = bounded(&result_preview, FIELD_CHARS);
            fact.result_truncated = result_truncated;

            Some(fact)
        }) {
            self.upsert_subagent(fact);
        }

        for completion in snapshot
            .prompt_commands
            .iter()
            .flat_map(|command| &command.subagent_completions)
        {
            let fact = SubagentFact::from_completion(completion);
            self.upsert_subagent(fact);
        }
    }

    fn upsert_subagent(&mut self, incoming: SubagentFact) {
        if let Some(index) = self
            .subagents
            .iter()
            .position(|existing| existing.agent_id == incoming.agent_id)
        {
            self.subagents.remove(index);
        }
        self.subagents.push(incoming);
    }

    fn merge_command(&mut self, incoming: CommandFact) {
        if let Some(existing) = self
            .commands
            .iter_mut()
            .find(|existing| existing.command == incoming.command)
        {
            existing.count = existing.count.saturating_add(incoming.count);
            existing.exit_code = incoming.exit_code;
            existing.timed_out = incoming.timed_out;
            existing.outcome = incoming.outcome;
            existing.failures = incoming.failures;
        } else {
            self.commands.push(incoming);
        }
    }

    fn merge_viewed(&mut self, incoming: ViewedCodeFact) {
        if let Some(index) = self
            .viewed_code
            .iter()
            .position(|old| old.path == incoming.path)
        {
            self.viewed_code.remove(index);
        }
        self.viewed_code.push(incoming);
    }

    fn merge_change(&mut self, incoming: ChangeFact) {
        if let Some(index) = self
            .changes
            .iter()
            .position(|old| old.path == incoming.path)
        {
            self.changes.remove(index);
        }
        self.changes.push(incoming);
    }

    fn limit(&mut self) {
        retain_tail(&mut self.commands, COMMANDS);
        retain_tail(&mut self.viewed_code, VIEWED_FILES);
        retain_tail(&mut self.changes, CHANGE_BLOCKS);
        retain_tail(&mut self.artifacts, ARTIFACTS);
        self.limit_subagents();
        retain_tail(&mut self.tool_outcomes, TOOL_RESULTS);
    }

    fn limit_subagents(&mut self) {
        let (mut active, terminal): (Vec<_>, Vec<_>) = std::mem::take(&mut self.subagents)
            .into_iter()
            .partition(|fact| !fact.status.is_terminal());
        active.truncate(SUBAGENTS);
        let remaining = SUBAGENTS.saturating_sub(active.len());
        let terminal_start = terminal.len().saturating_sub(remaining);
        active.extend(terminal.into_iter().skip(terminal_start));
        self.subagents = active;
    }

    #[cfg(test)]
    fn render(&self, trigger: SessionCompactionTrigger) -> String {
        self.render_for(trigger, CheckpointKind::CompletedRun)
    }

    fn render_for(&self, trigger: SessionCompactionTrigger, kind: CheckpointKind) -> String {
        let mut output = String::from(CHECKPOINT_HEADER);
        match kind {
            CheckpointKind::CompletedRun => output.push_str("\nDeterministic facts from completed tasks. Continue from them without treating this as a new user request.\n"),
            CheckpointKind::ActiveRun => output.push_str("\nDeterministic facts checkpointed during the active task. Continue the same task from these facts and the retained recent tool rounds.\n"),
        }
        let tasks = selected_tasks(&self.tasks, trigger);
        push_task_section(&mut output, &tasks, TASK_SECTION_CHARS);
        push_json_section(
            &mut output,
            "COMMANDS AND RESULTS",
            self.commands.iter(),
            COMMAND_SECTION_CHARS,
        );
        let mut viewed = self.viewed_code.clone();
        let include_content = viewed.len() <= VIEWED_FILES
            && viewed.iter().map(|read| read.lines).sum::<u64>() <= VIEWED_LINES
            && viewed
                .iter()
                .map(|read| read.content.chars().count())
                .sum::<usize>()
                <= VIEWED_CHARS;
        if !include_content {
            for read in &mut viewed {
                read.content.clear();
            }
        }
        push_json_section(
            &mut output,
            "VIEWED CODE",
            viewed.iter(),
            VIEWED_SECTION_CHARS,
        );
        push_json_section(
            &mut output,
            "CHANGES",
            self.changes.iter(),
            CHANGE_SECTION_CHARS,
        );
        push_json_section(
            &mut output,
            "RAW ARTIFACTS",
            self.artifacts.iter(),
            ARTIFACT_SECTION_CHARS,
        );
        push_subagent_section(&mut output, &self.subagents);
        push_json_section(
            &mut output,
            "TOOL RESULTS",
            self.tool_outcomes.iter(),
            TOOL_SECTION_CHARS,
        );
        output.push_str(UNRESOLVED_FOOTER);
        if kind == CheckpointKind::ActiveRun {
            output.push_str(ACTIVE_CHECKPOINT_FOOTER);
        }
        strip_anchor_tokens(&output)
    }

    fn recover(text: &str) -> Self {
        let mut facts = Self::default();
        let mut section = "";
        for line in text.lines() {
            if let Some(heading) = line.strip_prefix("## ") {
                section = heading;
                continue;
            }
            if line.is_empty() || (!line.starts_with('{') && !line.starts_with('"')) {
                continue;
            }
            match section {
                "PREVIOUS TASKS" => parse_push(line, &mut facts.tasks),
                "COMMANDS AND RESULTS" => parse_push(line, &mut facts.commands),
                "VIEWED CODE" => parse_push(line, &mut facts.viewed_code),
                "CHANGES" => parse_push(line, &mut facts.changes),
                "RAW ARTIFACTS" => parse_push(line, &mut facts.artifacts),
                "SUBAGENTS" => parse_push(line, &mut facts.subagents),
                "TOOL RESULTS" => parse_push(line, &mut facts.tool_outcomes),
                _ => {}
            }
        }
        facts
    }
}

fn recover_checkpoint(
    entries: &[ProjectedSessionEntry],
) -> (CheckpointFacts, &[ProjectedSessionEntry]) {
    let Some(checkpoint) = entries.iter().rev().find_map(|entry| {
        let ProjectedSessionEntry::Compaction(compaction) = entry else {
            return None;
        };
        compaction
            .message
            .model_text()
            .starts_with(CHECKPOINT_HEADER)
            .then_some(compaction)
    }) else {
        return (CheckpointFacts::default(), entries);
    };
    let mut facts = CheckpointFacts::recover(&checkpoint.message.model_text());
    if let Message::User(user) = &checkpoint.message {
        facts.issue_updates = user
            .details
            .get(CHECKPOINT_ISSUE_UPDATES_KEY)
            .and_then(serde_json::Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(serde_json::Value::as_str)
            .map(str::to_string)
            .collect();
    }
    let raw_start = entries
        .iter()
        .rposition(|entry| entry.entry_id() == checkpoint.entry_id)
        .map_or(entries.len(), |index| index.saturating_add(1));
    (facts, &entries[raw_start..])
}

fn parse_push<T: for<'de> Deserialize<'de>>(line: &str, output: &mut Vec<T>) {
    if let Ok(value) = serde_json::from_str(line) {
        output.push(value);
    }
}

fn push_task_section(output: &mut String, tasks: &[TaskFact], max_chars: usize) {
    let mut lines = Vec::new();
    let mut used = 0usize;
    for task in tasks.iter().rev() {
        let task = bounded_task_record(task);
        let Ok(line) = serde_json::to_string(&task) else {
            continue;
        };
        let needed = line.chars().count().saturating_add(1);
        if used.saturating_add(needed) <= max_chars {
            used = used.saturating_add(needed);
            lines.push(line);
        }
    }
    if lines.is_empty() {
        return;
    }
    output.push_str("\n## PREVIOUS TASKS\n");
    for line in lines.into_iter().rev() {
        output.push_str(&line);
        output.push('\n');
    }
}

fn bounded_task_record(task: &TaskFact) -> TaskFact {
    let mut task = task.clone();
    while task_record_chars(&task) > TASK_RECORD_CHARS {
        if task.follow_ups.len() > 1 {
            task.follow_ups.remove(0);
        } else if !shorten_longest_task_field(&mut task) {
            break;
        }
    }
    task
}

fn task_record_chars(task: &TaskFact) -> usize {
    serde_json::to_string(task).map_or(usize::MAX, |record| record.chars().count())
}

fn shorten_longest_task_field(task: &mut TaskFact) -> bool {
    let mut longest = (0usize, task.request.chars().count());
    if task
        .outcome
        .as_ref()
        .map_or(0, |outcome| outcome.chars().count())
        > longest.1
    {
        longest = (
            1,
            task.outcome
                .as_ref()
                .map_or(0, |outcome| outcome.chars().count()),
        );
    }
    for (index, follow_up) in task.follow_ups.iter().enumerate() {
        let prompt_slot = index.saturating_mul(2).saturating_add(2);
        if follow_up.prompt.chars().count() > longest.1 {
            longest = (prompt_slot, follow_up.prompt.chars().count());
        }
        let response_chars = follow_up
            .response
            .as_ref()
            .map_or(0, |response| response.chars().count());
        if response_chars > longest.1 {
            longest = (prompt_slot.saturating_add(1), response_chars);
        }
    }
    let is_follow_up_prompt = longest.0 >= 2 && (longest.0 - 2).is_multiple_of(2);

    let text = match longest.0 {
        0 => &mut task.request,
        1 => match task.outcome.as_mut() {
            Some(outcome) => outcome,
            None => return false,
        },
        slot => {
            let offset = slot.saturating_sub(2);
            let Some(follow_up) = task.follow_ups.get_mut(offset / 2) else {
                return false;
            };
            if offset.is_multiple_of(2) {
                &mut follow_up.prompt
            } else {
                match follow_up.response.as_mut() {
                    Some(response) => response,
                    None => return false,
                }
            }
        }
    };
    let chars = text.chars().count();
    if chars == 0 {
        return false;
    }
    if chars <= TRUNCATION_MARKER.chars().count().saturating_add(1) {
        text.clear();
    } else {
        *text = if is_follow_up_prompt {
            bounded_follow_up_prompt(text, chars / 2)
        } else {
            bounded(text, chars / 2)
        };
    }
    true
}

fn push_json_section<'a, T: Serialize + 'a>(
    output: &mut String,
    heading: &str,
    values: impl IntoIterator<Item = &'a T>,
    max_chars: usize,
) {
    let lines = values
        .into_iter()
        .filter_map(|value| serde_json::to_string(value).ok())
        .collect::<Vec<_>>();
    let mut selected = Vec::new();
    let mut used = 0usize;
    for line in lines.into_iter().rev() {
        let needed = line.chars().count().saturating_add(1);
        if used.saturating_add(needed) > max_chars {
            break;
        }
        used = used.saturating_add(needed);
        selected.push(line);
    }
    let mut body = String::new();
    for line in selected.into_iter().rev() {
        body.push_str(&line);
        body.push('\n');
    }
    if !body.is_empty() {
        output.push_str("\n## ");
        output.push_str(heading);
        output.push('\n');
        output.push_str(&body);
    }
}

fn push_subagent_section(output: &mut String, subagents: &[SubagentFact]) {
    let candidates = subagents
        .iter()
        .filter(|fact| !fact.status.is_terminal())
        .chain(
            subagents
                .iter()
                .rev()
                .filter(|fact| fact.status.is_terminal()),
        );
    let mut lines = Vec::new();
    let mut used = 0usize;
    for fact in candidates {
        let Ok(line) = serde_json::to_string(fact) else {
            continue;
        };
        let needed = line.chars().count().saturating_add(1);
        if used.saturating_add(needed) > SUBAGENT_SECTION_CHARS {
            break;
        }
        used = used.saturating_add(needed);
        lines.push(line);
    }
    if lines.is_empty() {
        return;
    }
    output.push_str("\n## SUBAGENTS\n");
    for line in lines {
        output.push_str(&line);
        output.push('\n');
    }
}

fn selected_tasks(tasks: &[TaskFact], trigger: SessionCompactionTrigger) -> Vec<TaskFact> {
    if trigger == SessionCompactionTrigger::Automatic {
        return tasks.to_vec();
    }
    let keep_from = tasks.len().saturating_sub(MANUAL_TASK_DESCRIPTIONS);
    let full_from = tasks.len().saturating_sub(MANUAL_FULL_TASKS).max(keep_from);
    tasks[keep_from..]
        .iter()
        .enumerate()
        .map(|(offset, task)| {
            let mut task = task.clone();
            if keep_from.saturating_add(offset) < full_from {
                task.follow_ups.clear();
                task.outcome = None;
            }
            task
        })
        .collect()
}

enum SemanticUserTurn {
    Request(String),
    FollowUp(String),
}

fn semantic_user_turn(text: &str) -> SemanticUserTurn {
    if let Some(update) = extract_tag(text, "issue_update") {
        return SemanticUserTurn::FollowUp(
            extract_tag(update, "real_time_follow_up")
                .unwrap_or(update)
                .trim()
                .to_string(),
        );
    }
    if let Some(update) = extract_tag(text, "real_time_follow_up") {
        return SemanticUserTurn::FollowUp(update.trim().to_string());
    }
    if let Some(description) = extract_tag(text, "issue_description") {
        return SemanticUserTurn::Request(description.trim().to_string());
    }
    SemanticUserTurn::Request(text.trim().to_string())
}

fn extract_tag<'a>(text: &'a str, tag: &str) -> Option<&'a str> {
    let open = format!("<{tag}>");
    let close = format!("</{tag}>");
    let start = text.find(&open)?.saturating_add(open.len());
    let end = text[start..].find(&close)?.saturating_add(start);
    Some(text[start..end].trim_matches('\n'))
}

fn extract_last_tag<'a>(text: &'a str, tag: &str) -> Option<&'a str> {
    let open = format!("<{tag}>");
    let close = format!("</{tag}>");
    let start = text.rfind(&open)?.saturating_add(open.len());
    let end = text[start..].find(&close)?.saturating_add(start);
    Some(text[start..end].trim_matches('\n'))
}

fn normalize_command(command: &str) -> String {
    command.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn summary_eligible(projection: &ToolOutputProjection) -> bool {
    projection.retention.shell.is_some()
        || (projection.retention.file_changes.is_empty()
            && projection.retention.source_reads.is_empty())
}

async fn summarize_jobs(
    summary: &SummaryRuntime,
    jobs: Vec<(String, bool)>,
    timeout: Duration,
    cancellation: &CompressionCancellation,
) -> Result<Vec<(Option<String>, Usage)>> {
    stream::iter(jobs.into_iter().map(|(text, eligible)| {
        let cancellation = cancellation.clone();
        async move {
            if eligible {
                summarize_tool_response(Some(summary), &text, timeout, &cancellation)
                    .await
                    .map(|(text, usage)| (Some(text), usage))
            } else {
                Ok((None, Usage::default()))
            }
        }
    }))
    .buffered(TOOL_SUMMARY_CONCURRENCY)
    .try_collect()
    .await
}

async fn summarize_tool_response(
    summary: Option<&SummaryRuntime>,
    response: &str,
    timeout: Duration,
    cancellation: &CompressionCancellation,
) -> Result<(String, Usage)> {
    cancellation.check()?;
    if short_response(response) {
        return Ok((response.to_string(), Usage::default()));
    }
    let fallback = deterministic_response_summary(response);
    let Some(summary) = summary else {
        return Ok((fallback, Usage::default()));
    };
    let response = clip_summary_input(response, summary.input_char_budget(TOOL_SUMMARY_MAX_TOKENS));
    let request = CompletionRequest {
        model: String::new(),
        messages: vec![Message::user(format!("Response:\n{response}"))],
        instructions: mimir_provider::CompletionInstructions {
            stable: Some(TOOL_SUMMARY_SYSTEM_PROMPT.to_string()),
            request_local: None,
        },
        tools: Vec::new(),
        max_tokens: TOOL_SUMMARY_MAX_TOKENS,
        temperature: Some(0.0),
        stop_sequences: Vec::new(),
        options: ProviderOptions::default(),
    };
    let completion = tokio::select! {
        biased;
        result = summary.complete_with_timeout(request, timeout) => result,
        () = cancellation.cancelled() => return Err(MimirError::Cancelled),
    };
    let completion = match completion {
        crate::summary_runtime::TimedSummaryCompletion::Completed(completion) => {
            summary
                .record_usage(mimir_memory::UsageSource::Compaction, &completion.usage)
                .await?;
            completion
        }
        crate::summary_runtime::TimedSummaryCompletion::Failed(failure) => {
            let usage = match failure.usage {
                Some(usage) => {
                    summary
                        .record_usage(mimir_memory::UsageSource::Compaction, &usage)
                        .await?;
                    usage
                }
                None => Usage::default(),
            };
            return Ok((fallback, usage));
        }
        crate::summary_runtime::TimedSummaryCompletion::TimedOut(usage) => {
            let usage = match usage {
                Some(usage) => {
                    summary
                        .record_usage(mimir_memory::UsageSource::Compaction, &usage)
                        .await?;
                    usage
                }
                None => Usage::default(),
            };
            return Ok((fallback, usage));
        }
    };
    cancellation.check()?;
    let usage = completion.usage;
    let summary = one_line(completion.message.display_text().trim());
    if summary.is_empty() {
        Ok((fallback, usage))
    } else {
        Ok((bounded_one_line(&summary, TOOL_SUMMARY_MAX_CHARS), usage))
    }
}

fn clip_summary_input(text: &str, max_chars: usize) -> String {
    if text.chars().count() <= max_chars {
        return text.to_string();
    }
    if max_chars <= TRUNCATION_MARKER.chars().count() {
        return text.chars().take(max_chars).collect();
    }
    let keep = max_chars.saturating_sub(TRUNCATION_MARKER.chars().count());
    format!(
        "{}{TRUNCATION_MARKER}",
        text.chars().take(keep).collect::<String>()
    )
}

fn short_response(response: &str) -> bool {
    response.chars().count() <= 100 && response.lines().count() <= 3
}

fn deterministic_response_summary(response: &str) -> String {
    bounded_one_line(&one_line(response), TOOL_RESULT_CHARS)
}

fn bounded_one_line(text: &str, max_chars: usize) -> String {
    if text.chars().count() <= max_chars {
        return text.to_string();
    }
    let keep = max_chars.saturating_sub(TRUNCATION_MARKER.chars().count());
    format!(
        "{}{TRUNCATION_MARKER}",
        text.chars().take(keep).collect::<String>()
    )
}

fn one_line(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn viewed_line_count(start: Option<u64>, end: Option<u64>, total_lines: u64) -> u64 {
    match (start, end) {
        (Some(start), Some(end)) => end.saturating_sub(start).saturating_add(1),
        _ => total_lines,
    }
}

fn read_content(text: &str, path: &str, read_count: usize) -> String {
    if read_count == 1 {
        return text.to_string();
    }
    let marker = format!("--- {path} ---");
    let Some(start) = text.find(&marker) else {
        return String::new();
    };
    let rest = &text[start..];
    let end = rest[marker.len()..]
        .find("\n--- ")
        .map_or(rest.len(), |offset| marker.len().saturating_add(offset));
    rest[..end].trim_end().to_string()
}

fn sanitize_read_content(text: &str) -> String {
    text.lines()
        .filter(|line| !line.trim_start().starts_with("[File Hash:"))
        .map(strip_anchor_tokens)
        .collect::<Vec<_>>()
        .join("\n")
}

fn sanitize_factual_text(text: &str) -> String {
    text.lines()
        .filter(|line| {
            let lower = line.to_ascii_lowercase();
            !lower.contains("content_fingerprint")
                && !lower.contains("content fingerprint")
                && !lower.trim_start().starts_with("[file hash:")
        })
        .map(strip_anchor_tokens)
        .collect::<Vec<_>>()
        .join("\n")
}

fn strip_anchor_tokens(line: &str) -> String {
    let mut output = String::with_capacity(line.len());
    let mut rest = line;
    while let Some(marker) = rest.find('§') {
        let (before, after_marker) = rest.split_at(marker);
        let token_start = before
            .char_indices()
            .rev()
            .take_while(|(_, character)| character.is_ascii_alphabetic())
            .last()
            .map_or(before.len(), |(index, _)| index);
        let token = &before[token_start..];
        if token.starts_with(|character: char| character.is_ascii_uppercase())
            && token
                .chars()
                .all(|character| character.is_ascii_alphabetic())
        {
            output.push_str(&before[..token_start]);
        } else {
            output.push_str(before);
            output.push('§');
        }
        rest = &after_marker['§'.len_utf8()..];
    }
    output.push_str(rest);
    output
}

fn bounded(text: &str, max_chars: usize) -> String {
    if text.chars().count() <= max_chars {
        return text.to_string();
    }
    let kept = text
        .chars()
        .take(max_chars.saturating_sub(TRUNCATION_MARKER.chars().count()))
        .collect::<String>();
    format!("{kept}{TRUNCATION_MARKER}")
}

fn retain_tail<T>(values: &mut Vec<T>, limit: usize) {
    if values.len() > limit {
        values.drain(..values.len().saturating_sub(limit));
    }
}

fn memory(agent: &Agent) -> Result<&Arc<JsonlSessionStore>> {
    agent.integrations.memory.as_ref().ok_or_else(|| {
        MimirError::Config("History compression requires an ordered session store".to_string())
    })
}

async fn load_snapshot(
    memory: &JsonlSessionStore,
    session_id: &str,
) -> Result<Arc<SessionProjectionSnapshot>> {
    let revision = memory.session_revision(session_id).await?;
    memory
        .project_session(session_id, revision.active_leaf.to_target())
        .await
}

struct ActiveCheckpointDiagnostics<'a> {
    started: tokio::time::Instant,
    execution: &'a ExecutionController,
}

fn emit_checkpoint_with_diagnostics(
    agent: &Agent,
    event_tx: &crate::SessionEventEmitter,
    trigger: SessionCompactionTrigger,
    phase: HistoryCheckpointPhase,
    reason: Option<String>,
    diagnostics: Option<&ActiveCheckpointDiagnostics<'_>>,
    finished: bool,
) {
    let duration_ms = diagnostics.filter(|_| finished).map(|diagnostics| {
        u64::try_from(diagnostics.started.elapsed().as_millis()).unwrap_or(u64::MAX)
    });
    emit(
        agent,
        event_tx,
        &SessionEvent::Context(ContextEvent::Checkpoint(HistoryCheckpointEvent {
            checkpoint_id: None,
            trigger,
            phase,
            reason,
            duration_ms,
            execution: diagnostics.map(|value| value.execution.snapshot()),
        })),
    );
}
fn emit_checkpoint_now(
    _agent: &Agent,
    event_tx: &crate::SessionEventEmitter,
    trigger: SessionCompactionTrigger,
    phase: HistoryCheckpointPhase,
    reason: Option<String>,
    diagnostics: Option<&ActiveCheckpointDiagnostics<'_>>,
    finished: bool,
) {
    let duration_ms = diagnostics.filter(|_| finished).map(|diagnostics| {
        u64::try_from(diagnostics.started.elapsed().as_millis()).unwrap_or(u64::MAX)
    });
    let event = SessionEvent::Context(ContextEvent::Checkpoint(HistoryCheckpointEvent {
        checkpoint_id: None,
        trigger,
        phase,
        reason,
        duration_ms,
        execution: diagnostics.map(|value| value.execution.snapshot()),
    }));
    event_tx.emit(event);
}

fn emit(_agent: &Agent, event_tx: &crate::SessionEventEmitter, event: &SessionEvent) {
    event_tx.emit(event.clone());
}

#[cfg(test)]
mod tests {
    use super::*;

    use tokio::sync::mpsc;

    use crate::history_compression::{CHECKPOINT_ISSUE_UPDATE_CHARS, CHECKPOINT_ISSUE_UPDATES};

    use std::sync::{
        Mutex,
        atomic::{AtomicUsize, Ordering},
    };

    use async_trait::async_trait;
    use mimir_provider::{CompletionStream, Provider, ProviderCapabilities};
    use mimir_types::{ContentBlock, ProviderMetadata, StopReason, StreamEvent};

    #[derive(Clone)]
    #[expect(
        clippy::struct_excessive_bools,
        reason = "these flags represent independent capabilities or concurrent state, not mutually exclusive alternatives"
    )]
    struct SummaryCapture {
        requests: Arc<Mutex<Vec<CompletionRequest>>>,
        active: Arc<AtomicUsize>,
        max_active: Arc<AtomicUsize>,
        delay: Duration,
        text: &'static str,
        echo_request: bool,
        fail: bool,
        stream_failure: bool,
        stall_after_usage: bool,
    }

    #[async_trait]
    impl Provider for SummaryCapture {
        fn name(&self) -> &'static str {
            "summary-capture"
        }
        fn context_window(&self, _: &str) -> u64 {
            1_024
        }
        fn capabilities(&self, _: &str) -> ProviderCapabilities {
            ProviderCapabilities::default()
        }
        async fn complete(&self, request: CompletionRequest) -> Result<CompletionStream> {
            let text = if self.echo_request {
                request.messages[0].model_text().clone()
            } else {
                self.text.to_string()
            };
            self.requests.lock().expect("capture lock").push(request);
            if self.fail {
                return Err(MimirError::Provider("summary provider failed".to_string()));
            }
            let active = self.active.fetch_add(1, Ordering::SeqCst) + 1;
            self.max_active.fetch_max(active, Ordering::SeqCst);
            tokio::time::sleep(self.delay).await;
            self.active.fetch_sub(1, Ordering::SeqCst);
            let (tx, rx) = mpsc::channel(8);
            tx.send(StreamEvent::MessageStart {
                id: "summary-1".to_string(),
                model: "summary-model".to_string(),
            })
            .await
            .expect("summary stream receiver");
            tx.send(StreamEvent::ContentBlockStart {
                index: 0,
                block_type: "text".to_string(),
                id: None,
                name: None,
                provider_data: serde_json::Value::Null,
            })
            .await
            .expect("summary stream receiver");
            if !text.is_empty() {
                tx.send(StreamEvent::TextDelta { index: 0, text })
                    .await
                    .expect("summary stream receiver");
            }
            tx.send(StreamEvent::ContentBlockStop { index: 0 })
                .await
                .expect("summary stream receiver");
            tx.send(StreamEvent::MessageDelta {
                stop_reason: Some(StopReason::EndTurn),
                usage: Some(Usage {
                    input_tokens: 7,
                    output_tokens: 3,
                    ..Usage::default()
                }),
            })
            .await
            .expect("summary stream receiver");
            if self.stream_failure {
                tx.send(StreamEvent::Error {
                    failure: mimir_types::classify_provider_stream_failure(
                        "summary stream failed after usage",
                        false,
                        None,
                    ),
                })
                .await
                .expect("summary stream receiver");
                drop(tx);
            } else if self.stall_after_usage {
                tokio::spawn(async move {
                    std::future::pending::<()>().await;
                    drop(tx);
                });
            } else {
                tx.send(StreamEvent::MessageStop)
                    .await
                    .expect("summary stream receiver");
                drop(tx);
            }

            Ok(CompletionStream::new(rx))
        }
    }

    fn summary_capture(delay: Duration, text: &'static str) -> (SummaryRuntime, SummaryCapture) {
        let provider = SummaryCapture {
            requests: Arc::new(Mutex::new(Vec::new())),
            active: Arc::new(AtomicUsize::new(0)),
            max_active: Arc::new(AtomicUsize::new(0)),
            delay,
            text,
            echo_request: false,
            fail: false,
            stream_failure: false,
            stall_after_usage: false,
        };
        (
            SummaryRuntime::new(
                Arc::new(provider.clone()),
                "summary-model",
                Some(512),
                ProviderOptions::default(),
                "cache-scope".to_string(),
                "session".to_string(),
            ),
            provider,
        )
    }

    fn test_cancellation() -> CompressionCancellation {
        let token = CancellationToken::new();
        CompressionCancellation::new(&token, &token, &token)
    }

    async fn measurement_test_projection(
        memory: &JsonlSessionStore,
        session_id: &str,
    ) -> Arc<SessionProjectionSnapshot> {
        let root = memory
            .append_entries(
                session_id,
                mimir_memory::SessionAppendParent::Active,
                &[SessionAppendItem::Message(Message::user("old request"))],
            )
            .await
            .unwrap()
            .entry_ids
            .into_iter()
            .next()
            .unwrap();
        let revision = memory.session_revision(session_id).await.unwrap();
        memory
            .append_entries(
                session_id,
                mimir_memory::SessionAppendParent::Active,
                &[SessionAppendItem::Compaction(SessionCompaction {
                    trigger: SessionCompactionTrigger::Automatic,
                    source_revision: revision,
                    source_boundary: root,
                    usage: Usage::default(),
                    messages: vec![Message::user("checkpoint summary")],
                })],
            )
            .await
            .unwrap();
        memory
            .project_session(session_id, mimir_memory::SessionLeafTarget::Default)
            .await
            .unwrap()
    }

    #[tokio::test]
    async fn stale_measurement_append_preserves_applied_checkpoint() {
        let memory = Arc::new(JsonlSessionStore::temporary());
        let projection = measurement_test_projection(&memory, "measurement-stale").await;
        memory
            .append_entries(
                "measurement-stale",
                mimir_memory::SessionAppendParent::Active,
                &[SessionAppendItem::Message(Message::assistant("advanced"))],
            )
            .await
            .unwrap();
        let (_, provider) = summary_capture(Duration::ZERO, "unused");
        let agent = Agent::builder()
            .provider(provider)
            .shared_memory(Arc::clone(&memory))
            .session_id("measurement-stale")
            .build()
            .unwrap();

        let returned = HistoryProcessor::record_measurement(
            &agent,
            &agent.event_emitter(),
            &projection,
            SessionCompactionMeasurementBasis::AssembledRequest,
            "test",
            (100, 10),
            None,
        )
        .await
        .expect("stale diagnostic append must not fail successful compression");

        assert!(Arc::ptr_eq(&returned, &projection));
        let current = memory
            .project_session(
                "measurement-stale",
                mimir_memory::SessionLeafTarget::Default,
            )
            .await
            .unwrap();
        assert!(
            current
                .display_items
                .iter()
                .filter_map(|entry| match &entry.item {
                    mimir_memory::SessionDisplayItem::Compaction(value) => Some(value),
                    _ => None,
                })
                .all(|value| value.measurement.is_none())
        );
    }

    #[tokio::test]
    async fn measurement_io_failure_preserves_applied_checkpoint() {
        let healthy = JsonlSessionStore::temporary();
        let projection = measurement_test_projection(&healthy, "measurement-io").await;
        let temp = tempfile::tempdir().unwrap();
        let blocked = temp.path().join("not-a-directory");
        std::fs::write(&blocked, b"block session root creation").unwrap();
        let broken = JsonlSessionStore::with_cwd(blocked.join("sessions"), "/workspace/app");
        let (_, provider) = summary_capture(Duration::ZERO, "unused");
        let agent = Agent::builder()
            .provider(provider)
            .memory(broken)
            .session_id("measurement-io")
            .build()
            .unwrap();

        let returned = HistoryProcessor::record_measurement(
            &agent,
            &agent.event_emitter(),
            &projection,
            SessionCompactionMeasurementBasis::AssembledRequest,
            "test",
            (100, 10),
            None,
        )
        .await
        .expect("measurement I/O failure must not fail successful compression");

        assert!(Arc::ptr_eq(&returned, &projection));
    }

    #[test]
    fn checkpoint_issue_updates_keep_the_origin_and_latest_user_decisions() {
        let mut facts = CheckpointFacts::default();
        facts.ingest_user("<issue_description>Original task</issue_description>");
        for index in 0..10 {
            facts.ingest_user(&format!("<issue_update>Decision {index}</issue_update>"));
        }

        let updates = facts.issue_updates(SessionCompactionTrigger::Automatic);

        assert_eq!(updates.len(), CHECKPOINT_ISSUE_UPDATES);
        assert_eq!(updates[0], "Original task");
        assert_eq!(updates.last().map(String::as_str), Some("Decision 9"));
        assert!(!updates.iter().any(|update| update == "Decision 0"));
        assert!(
            updates
                .iter()
                .map(|update| update.chars().count())
                .sum::<usize>()
                <= CHECKPOINT_ISSUE_UPDATE_CHARS
        );
    }

    #[test]
    fn preserved_issue_chain_uses_full_budget_after_task_summary_compaction() {
        let origin = format!("ORIGIN-{}-END", "x".repeat(7_000));
        let latest = format!("LATEST-{}-END", "y".repeat(7_000));
        let facts = CheckpointFacts {
            issue_updates: vec![origin.clone(), latest.clone()],
            tasks: vec![TaskFact {
                request: mimir_types::text::take_chars(&origin, TASK_CHARS),
                follow_ups: vec![FollowUpFact {
                    prompt: mimir_types::text::take_chars(&latest, TASK_CHARS),
                    response: None,
                }],
                outcome: None,
            }],
            ..CheckpointFacts::default()
        };

        let updates = facts.issue_updates(SessionCompactionTrigger::Automatic);

        assert_eq!(updates.len(), 2);
        assert!(updates[0].chars().count() > TASK_CHARS);
        assert!(updates[1].ends_with("-END"));
    }

    #[test]
    fn subagent_checkpoint_upserts_terminal_records_and_preserves_ids_and_truncation() {
        let mut replaced = SubagentRunPresentation::new(
            "agent-replaced",
            "explore",
            "Trace auth",
            SubagentRunStatus::Running,
        );
        replaced.background = true;
        let mut active = SubagentRunPresentation::new(
            "agent-active",
            "agent",
            "Edit router",
            SubagentRunStatus::Queued,
        );
        active.background = true;
        let entries = [replaced, active]
            .into_iter()
            .enumerate()
            .map(|(index, run)| {
                let presentation = mimir_types::ToolPresentation::new(
                    mimir_tools::ToolDisplayKind::Agent,
                    "Run agent",
                )
                .with_subagent(run);
                ProjectedSessionEntry::Message(mimir_memory::ProjectedMessage {
                    entry_id: format!("launch-{index}"),
                    message: Message::ToolResult(mimir_types::ToolResultMessage {
                        tool_call_id: format!("call-{index}"),
                        tool_name: "agent".into(),
                        invocation_id: Some(format!("invocation-{index}")),
                        presentation: Some(presentation),
                        display_content: vec![],
                        content: mimir_types::ToolResultContent::Text("started".into()),
                        is_error: false,
                        details: serde_json::Value::Null,
                    }),
                })
            })
            .collect::<Vec<_>>();
        let mut terminal = SubagentRunPresentation::new(
            "agent-replaced",
            "explore",
            "Trace auth",
            SubagentRunStatus::Completed,
        );

        terminal.continued = true;
        terminal.background = true;
        let completion =
            mimir_types::PromptCommandSubagentCompletion::from_run(terminal, "Found auth callers")
                .with_changed_files(["src/auth.rs".to_string()], 2)
                .with_result_truncated(true);
        let command = crate::RunInput::subagent_completion_follow_up([completion])
            .prompt_command("completion", mimir_memory::PromptCommandStatus::Completed);
        let model_messages = entries.iter().map(ProjectedSessionEntry::message).collect();
        let snapshot = SessionProjectionSnapshot {
            session_id: "subagents".to_string(),
            generation: 1,
            active_leaf: mimir_memory::SessionLeafTarget::Entry("launch-1".to_string()),
            projected_entries: entries,
            latest_compaction: None,
            model_messages,
            display_items: Vec::new(),
            selected_mode: None,

            branch_state: None,
            plan_lifecycle: None,
            latest_plan_lifecycle: None,
            pending_prompt_commands: Vec::new(),

            goal: None,
            prompt_commands: vec![command],
            run_lifecycles: Vec::new(),
            latest_completed_run: None,
            run_lifecycle: None,
            file_context_records: Vec::new(),
            workspace_runtime_state: mimir_types::WorkspaceRuntimeState::default(),
            transcript_counts: mimir_memory::SessionTranscriptCounts::default(),
            usage: mimir_types::Usage::default(),
        };
        let mut facts = CheckpointFacts::default();

        facts.ingest_subagents(&snapshot);
        facts.limit();

        assert_eq!(facts.subagents.len(), 2);
        assert_eq!(facts.subagents[0].agent_id, "agent-active");
        assert_eq!(facts.subagents[0].status, SubagentRunStatus::Queued);
        assert_eq!(facts.subagents[1].agent_id, "agent-replaced");
        assert_eq!(facts.subagents[1].status, SubagentRunStatus::Completed);
        assert_eq!(facts.subagents[1].agent, "explore");
        assert_eq!(facts.subagents[1].result_preview, "Found auth callers");
        assert!(facts.subagents[1].result_truncated);
        assert_eq!(facts.subagents[1].changed_files, ["src/auth.rs"]);
        assert_eq!(facts.subagents[1].omitted_changed_files, 2);

        assert!(facts.subagents[1].continued);
        let serialized = serde_json::to_value(&facts.subagents[1]).expect("plain completion");
        assert_eq!(serialized["result_preview"], "Found auth callers");
        assert!(serialized.get("report").is_none());

        let rendered = facts.render(SessionCompactionTrigger::Automatic);
        assert!(rendered.contains("## SUBAGENTS"));
        assert!(!rendered.contains("SUBAGENT OUTCOMES"));
        let recovered = CheckpointFacts::recover(&rendered);
        assert_eq!(recovered.subagents, facts.subagents);
    }

    #[test]
    fn explicitly_retrieved_terminal_subagent_replaces_stale_active_checkpoint_fact() {
        let mut active = SubagentRunPresentation::new(
            "agent-retrieved",
            "explore",
            "Trace routing",
            SubagentRunStatus::Running,
        );
        active.background = true;
        let mut terminal = active.clone();
        terminal.status = SubagentRunStatus::Completed;
        let entries = [
            ("agent", active, "started".to_string()),
            ("get_subagent_result", terminal, "x".repeat(FIELD_CHARS + 1)),
        ]
        .into_iter()
        .enumerate()
        .map(|(index, (tool_name, run, content))| {
            let presentation = mimir_types::ToolPresentation::new(
                mimir_tools::ToolDisplayKind::Agent,
                "Run agent",
            )
            .with_subagent(run);
            ProjectedSessionEntry::Message(mimir_memory::ProjectedMessage {
                entry_id: format!("retrieval-{index}"),
                message: Message::ToolResult(mimir_types::ToolResultMessage {
                    tool_call_id: format!("call-{index}"),
                    tool_name: tool_name.into(),
                    invocation_id: Some(format!("invocation-{index}")),
                    presentation: Some(presentation),
                    display_content: vec![],
                    content: mimir_types::ToolResultContent::Text(content),
                    is_error: false,
                    details: serde_json::Value::Null,
                }),
            })
        })
        .collect::<Vec<_>>();
        let model_messages = entries.iter().map(ProjectedSessionEntry::message).collect();
        let snapshot = SessionProjectionSnapshot {
            session_id: "subagent-retrieval".to_string(),
            generation: 1,
            active_leaf: mimir_memory::SessionLeafTarget::Entry("retrieval-1".to_string()),
            projected_entries: entries,
            latest_compaction: None,
            model_messages,
            display_items: Vec::new(),
            selected_mode: None,

            branch_state: None,
            plan_lifecycle: None,
            latest_plan_lifecycle: None,
            pending_prompt_commands: Vec::new(),

            goal: None,
            prompt_commands: Vec::new(),
            run_lifecycles: Vec::new(),
            latest_completed_run: None,
            run_lifecycle: None,
            file_context_records: Vec::new(),
            workspace_runtime_state: mimir_types::WorkspaceRuntimeState::default(),
            transcript_counts: mimir_memory::SessionTranscriptCounts::default(),
            usage: mimir_types::Usage::default(),
        };
        let mut facts = CheckpointFacts::default();

        facts.ingest_subagents(&snapshot);
        facts.limit();

        assert_eq!(facts.subagents.len(), 1);
        assert_eq!(facts.subagents[0].agent_id, "agent-retrieved");
        assert_eq!(facts.subagents[0].status, SubagentRunStatus::Completed);
        assert!(facts.subagents[0].result_truncated);
        assert_eq!(
            facts.subagents[0].result_preview.chars().count(),
            FIELD_CHARS
        );
    }

    #[test]
    fn subagent_checkpoint_keeps_active_records_before_recent_terminal_records() {
        let mut facts = CheckpointFacts::default();
        for index in 0..3 {
            facts
                .subagents
                .push(SubagentFact::from_run(&SubagentRunPresentation::new(
                    format!("active-{index}"),
                    "explore",
                    "Active work",
                    SubagentRunStatus::Running,
                )));
        }
        for index in 0..8 {
            let mut fact = SubagentFact::from_run(&SubagentRunPresentation::new(
                format!("terminal-{index}"),
                "explore",
                "Finished work",
                SubagentRunStatus::Completed,
            ));
            fact.result_preview = "x".repeat(FIELD_CHARS);
            facts.subagents.push(fact);
        }

        facts.limit();

        assert_eq!(facts.subagents.len(), SUBAGENTS);
        assert_eq!(facts.subagents[0].agent_id, "active-0");
        assert_eq!(facts.subagents[2].agent_id, "active-2");
        assert_eq!(facts.subagents[3].agent_id, "terminal-3");
        assert_eq!(facts.subagents[7].agent_id, "terminal-7");
        let rendered = facts.render(SessionCompactionTrigger::Automatic);
        assert!(rendered.contains("\"agent_id\":\"active-0\""));
        assert!(rendered.contains("\"agent_id\":\"active-2\""));
        assert!(rendered.contains("\"agent_id\":\"terminal-7\""));
        assert!(!rendered.contains("\"agent_id\":\"terminal-3\""));
    }

    #[tokio::test]
    async fn hidden_subagent_context_does_not_become_task_history() {
        let message = Message::user_blocks(vec![
            ContentBlock::DisplayText {
                text: String::new(),
            },
            ContentBlock::ModelContext {
                text: "<subagent_completions><subagent_completion>done</subagent_completion></subagent_completions><session_workers_snapshot>running</session_workers_snapshot>".to_string(),
            },
        ]);
        let entry = ProjectedSessionEntry::Message(mimir_memory::ProjectedMessage {
            entry_id: "hidden-completion".to_string(),
            message,
        });
        let (summary, _) = summary_capture(Duration::ZERO, "unused");
        let mut facts = CheckpointFacts::default();

        facts
            .ingest_messages(&[entry], &summary, &test_cancellation())
            .await
            .expect("hidden subagent context should be ignored");

        assert!(facts.tasks.is_empty());
    }

    #[tokio::test]
    async fn checkpoint_diagnostics_publish_through_the_broker() {
        let (_, provider) = summary_capture(Duration::ZERO, "unused");
        let agent = Agent::builder()
            .provider(provider)
            .build()
            .expect("agent should build");
        let event_tx = agent.event_emitter();
        let observed = Arc::new(std::sync::Mutex::new(Vec::new()));
        let sink = Arc::clone(&observed);
        let _registration = agent.observation_broker().observe(
            crate::ObservationOwner::native("checkpoint-diagnostic"),
            move |observation| {
                let sink = Arc::clone(&sink);
                async move {
                    sink.lock().unwrap().push(observation.event);
                    Ok(())
                }
            },
        );

        emit(
            &agent,
            &event_tx,
            &SessionEvent::Context(ContextEvent::Checkpoint(HistoryCheckpointEvent {
                checkpoint_id: None,
                trigger: SessionCompactionTrigger::Automatic,
                phase: HistoryCheckpointPhase::Running,
                reason: None,
                duration_ms: None,
                execution: None,
            })),
        );

        agent.observation_broker().drain().await;
        assert!(observed.lock().unwrap().iter().any(|event| matches!(
            event,
            SessionEvent::Context(ContextEvent::Checkpoint(checkpoint))
                if checkpoint.phase == HistoryCheckpointPhase::Running
        )));
    }

    #[tokio::test]
    async fn direct_shell_projection_on_user_message_becomes_facts_not_a_task() {
        let projection = ToolOutputProjection {
            display: crate::ToolDisplayProjection {
                text: "command failed".to_string(),
                availability: crate::ToolDisplayAvailability::CanonicalMessage,
            },
            model_text: "command failed".to_string(),
            raw_artifact: Some(crate::RawOutputArtifact {
                path: "artifacts/tool-output/ab/output.txt".to_string(),
                sha256: "a".repeat(64),
                bytes: 14,
                publication_id: "artifact-1".to_string(),
            }),
            reductions: Vec::new(),
            retention: crate::ToolRetentionFacts {
                shell: Some(crate::RetainedShellFacts {
                    command: "false".to_string(),
                    exit_code: Some(1),
                    timed_out: false,
                    timeout_seconds: None,
                    cwd: None,
                    new_cwd: None,
                    duration_ms: 0,
                }),
                source_reads: Vec::new(),
                file_changes: Vec::new(),
                retrieval: None,
                failure: crate::ToolFailureFacts {
                    is_error: true,
                    retry_policy: "none".to_string(),
                    critical_lines: vec!["command exited with status 1".to_string()],
                },
            },
        };
        let mut details = serde_json::Value::Null;
        projection.write_to_details(&mut details);
        let entry = ProjectedSessionEntry::Message(mimir_memory::ProjectedMessage {
            entry_id: "direct-shell".to_string(),
            message: Message::user_with_details(projection.model_text, details),
        });
        let (summary, _) = summary_capture(Duration::ZERO, "failed");
        let mut facts = CheckpointFacts::default();

        facts
            .ingest_messages(&[entry], &summary, &test_cancellation())
            .await
            .expect("direct shell projection should ingest");

        assert!(facts.tasks.is_empty());
        assert_eq!(facts.commands.len(), 1);
        assert_eq!(facts.commands[0].command, "false");
        assert_eq!(facts.commands[0].exit_code, Some(1));
        assert_eq!(facts.commands[0].failures, ["command exited with status 1"]);
        assert_eq!(facts.artifacts.len(), 1);
        assert_eq!(
            facts.artifacts[0].path,
            "artifacts/tool-output/ab/output.txt"
        );
        assert_eq!(facts.artifacts[0].bytes, 14);
        assert_eq!(facts.artifacts[0].publication_id, "artifact-1");
    }

    #[tokio::test]
    async fn checkpoint_uses_persisted_tool_summary_as_semantic_identity() {
        let projection = ToolOutputProjection {
            display: crate::ToolDisplayProjection {
                text: "completed".to_string(),
                availability: crate::ToolDisplayAvailability::CanonicalMessage,
            },
            model_text: "completed".to_string(),
            raw_artifact: None,
            reductions: Vec::new(),
            retention: crate::ToolRetentionFacts {
                shell: None,
                source_reads: Vec::new(),
                file_changes: Vec::new(),
                retrieval: None,
                failure: crate::ToolFailureFacts {
                    is_error: false,
                    retry_policy: "retryable".to_string(),
                    critical_lines: Vec::new(),
                },
            },
        };
        let entries = ["ue.blueprint", "ue.level"]
            .into_iter()
            .enumerate()
            .map(|(index, summary)| {
                let mut details = serde_json::Value::Null;
                projection.write_to_details(&mut details);
                let presentation = mimir_types::ToolPresentation::new(
                    mimir_tools::ToolDisplayKind::Mcp,
                    "Call remote tool",
                )
                .with_summary(summary);
                ProjectedSessionEntry::Message(mimir_memory::ProjectedMessage {
                    entry_id: format!("result-{index}"),
                    message: Message::ToolResult(mimir_types::ToolResultMessage {
                        tool_call_id: format!("call-{index}"),
                        tool_name: "mcp".into(),
                        invocation_id: Some(format!("invocation-{index}")),
                        presentation: Some(presentation),
                        display_content: vec![],
                        content: mimir_types::ToolResultContent::Text("completed".into()),
                        is_error: false,
                        details,
                    }),
                })
            })
            .collect::<Vec<_>>();
        let (summary, _) = summary_capture(Duration::ZERO, "remote call completed");
        let mut facts = CheckpointFacts::default();

        facts
            .ingest_messages(&entries, &summary, &test_cancellation())
            .await
            .expect("gateway results should ingest");

        assert_eq!(facts.tool_outcomes.len(), 2);
        assert_eq!(facts.tool_outcomes[0].tool, "ue.blueprint");
        assert_eq!(facts.tool_outcomes[1].tool, "ue.level");
    }

    #[tokio::test]
    async fn summary_requests_use_model_clip_inputs_and_bound_concurrency() {
        let (runtime, provider) = summary_capture(Duration::from_millis(10), "captured facts");
        let jobs = (0..8).map(|_| ("x".repeat(2_000), true)).collect();
        let results = summarize_jobs(&runtime, jobs, Duration::from_secs(1), &test_cancellation())
            .await
            .expect("summaries should complete");
        assert!(
            results
                .iter()
                .all(|(result, _)| result.as_deref() == Some("captured facts"))
        );
        assert!(
            results
                .iter()
                .all(|(_, usage)| { usage.input_tokens == 7 && usage.output_tokens == 3 })
        );
        assert_eq!(
            provider.max_active.load(Ordering::SeqCst),
            TOOL_SUMMARY_CONCURRENCY
        );
        let requests = provider.requests.lock().expect("capture lock");
        assert_eq!(requests.len(), 8);
        assert!(
            requests
                .iter()
                .all(|request| request.model == "summary-model")
        );
        assert!(
            requests
                .iter()
                .all(|request| request.messages[0].model_text().chars().count() <= 522)
        );
    }

    #[tokio::test]
    async fn concurrent_summary_results_preserve_job_order() {
        let (_, provider) = summary_capture(Duration::ZERO, "");
        let provider = SummaryCapture {
            echo_request: true,
            ..provider
        };
        let runtime = SummaryRuntime::new(
            Arc::new(provider.clone()),
            "summary-model",
            Some(512),
            ProviderOptions::default(),
            "cache-scope".to_string(),
            "session".to_string(),
        );
        let jobs = (0..8)
            .map(|index| (format!("job-{index} {}", "x".repeat(200)), true))
            .collect();
        let results = summarize_jobs(&runtime, jobs, Duration::from_secs(1), &test_cancellation())
            .await
            .expect("summaries should complete");
        for (index, (result, _)) in results.iter().enumerate() {
            assert!(
                result
                    .as_deref()
                    .is_some_and(|result| result.contains(&format!("job-{index}")))
            );
        }
    }

    #[tokio::test]
    async fn provider_error_uses_deterministic_fallback() {
        let (_, provider) = summary_capture(Duration::ZERO, "unused");
        let provider = SummaryCapture {
            fail: true,
            ..provider
        };
        let runtime = SummaryRuntime::new(
            Arc::new(provider),
            "summary-model",
            Some(512),
            ProviderOptions::default(),
            "cache-scope".to_string(),
            "session".to_string(),
        );
        let response = "provider failure detail ".repeat(100);
        assert_eq!(
            summarize_tool_response(
                Some(&runtime),
                &response,
                Duration::from_secs(1),
                &test_cancellation()
            )
            .await
            .expect("provider failures fall back"),
            (deterministic_response_summary(&response), Usage::default())
        );
    }

    #[tokio::test]
    async fn stream_failure_and_timeout_preserve_observed_summary_usage() {
        let temp = tempfile::tempdir().expect("usage journal tempdir");
        let journal = Arc::new(mimir_memory::UsageJournal::new(
            temp.path().join("usage.jsonl"),
        ));
        let response = "provider failure detail ".repeat(100);
        let fallback = deterministic_response_summary(&response);
        let expected_usage = Usage {
            input_tokens: 7,
            output_tokens: 3,
            total_tokens: 10,
            ..Usage::default()
        };

        for (stream_failure, stall_after_usage) in [(true, false), (false, true)] {
            let (_, provider) = summary_capture(Duration::ZERO, "unused");
            let provider = SummaryCapture {
                stream_failure,
                stall_after_usage,
                ..provider
            };
            let runtime = SummaryRuntime::new(
                Arc::new(provider),
                "summary-model",
                Some(512),
                ProviderOptions::default(),
                "cache-scope".to_string(),
                "session".to_string(),
            )
            .with_usage_recorder(crate::UsageRecorder::new(
                Some(Arc::clone(&journal)),
                "root-session".to_string(),
                "compaction-session".to_string(),
            ));

            assert_eq!(
                summarize_tool_response(
                    Some(&runtime),
                    &response,
                    Duration::from_millis(10),
                    &test_cancellation(),
                )
                .await
                .expect("summary failure should fall back"),
                (fallback.clone(), expected_usage.clone())
            );
        }

        let records = journal.load().await.expect("usage journal should load");
        assert_eq!(records.len(), 2);
        assert!(records.iter().all(|record| {
            record.source == mimir_memory::UsageSource::Compaction && record.usage == expected_usage
        }));
    }

    #[tokio::test]
    async fn in_flight_cancellation_wakes_for_every_signal() {
        for signal in 0..3 {
            let hard = CancellationToken::new();
            let graceful = CancellationToken::new();
            let shutdown = CancellationToken::new();
            let cancellation = CompressionCancellation::new(&hard, &graceful, &shutdown);
            let waiting = tokio::spawn(async move {
                cancellation.cancelled().await;
                cancellation.check()
            });
            tokio::task::yield_now().await;
            match signal {
                0 => hard.cancel(),
                1 => graceful.cancel(),
                _ => shutdown.cancel(),
            }
            assert!(matches!(waiting.await, Ok(Err(MimirError::Cancelled))));
        }
    }

    #[tokio::test(start_paused = true)]
    async fn before_run_checkpoint_uses_existing_hard_deadline() {
        let (_, provider) = summary_capture(Duration::ZERO, "unused");
        let agent = Agent::builder()
            .provider(provider)
            .memory(mimir_memory::JsonlSessionStore::temporary())
            .session_id("before-run-deadline")
            .build()
            .expect("agent should build");
        let processor = &agent.runtime.history_compression;
        *processor.preparation.lock() =
            Some(PreparationTask::new(tokio::spawn(std::future::pending::<
                Result<PreparedCheckpoint>,
            >())));
        let run_cancel = CancellationToken::new();
        let graceful_cancel = CancellationToken::new();
        let event_tx = agent.event_emitter();
        let observed = Arc::new(std::sync::Mutex::new(Vec::new()));
        let sink = Arc::clone(&observed);
        let _registration = agent.observation_broker().observe(
            crate::ObservationOwner::native("before-run-deadline"),
            move |observation| {
                let sink = Arc::clone(&sink);
                async move {
                    sink.lock().unwrap().push(observation.event);
                    Ok(())
                }
            },
        );
        let window = crate::ExecutionWindow::new(
            Duration::from_secs(10),
            crate::ExecutionBudgetSource::ConfiguredRoot,
        );
        let execution = ExecutionController::new(Some(&window));

        processor
            .process_before_run(
                &agent,
                &event_tx,
                &run_cancel,
                &graceful_cancel,
                &execution,
                &Message::user("next ".repeat(100_000)),
            )
            .await
            .expect("deadline exhaustion should skip prior checkpoint work");

        agent.observation_broker().drain().await;

        assert_eq!(execution.snapshot().elapsed_ms, 10_000);
        assert!(matches!(
            observed.lock().unwrap().iter().find(|event| matches!(
                event,
                SessionEvent::Context(ContextEvent::Checkpoint(_))
            )),
            Some(SessionEvent::Context(ContextEvent::Checkpoint(event)))
                if event.phase == HistoryCheckpointPhase::Skipped
                    && event.reason.as_deref().is_some_and(|reason| reason.contains("before the run"))
        ));
    }

    #[tokio::test]
    async fn failed_background_preparation_does_not_reject_automatic_processing() {
        let (_, provider) = summary_capture(Duration::ZERO, "unused");
        let agent = Agent::builder()
            .provider(provider)
            .memory(mimir_memory::JsonlSessionStore::temporary())
            .session_id("failed-background-preparation")
            .build()
            .expect("agent should build");
        let processor = &agent.runtime.history_compression;
        *processor.preparation.lock() = Some(PreparationTask::new(tokio::spawn(async {
            Err(MimirError::Config("background failure".to_string()))
        })));
        let cancellation = test_cancellation();

        assert!(
            processor
                .prepared_checkpoint(&agent, SessionCompactionTrigger::Automatic, &cancellation,)
                .await
                .expect("automatic preparation failures should be discarded")
                .is_none()
        );
        assert!(
            processor
                .prepared_checkpoint(&agent, SessionCompactionTrigger::Automatic, &cancellation,)
                .await
                .expect("the next automatic processing attempt should proceed")
                .is_none()
        );
    }

    #[tokio::test]
    async fn panicked_background_preparation_does_not_reject_automatic_processing() {
        let (_, provider) = summary_capture(Duration::ZERO, "unused");
        let agent = Agent::builder()
            .provider(provider)
            .memory(mimir_memory::JsonlSessionStore::temporary())
            .session_id("panicked-background-preparation")
            .build()
            .expect("agent should build");
        let processor = &agent.runtime.history_compression;
        *processor.preparation.lock() = Some(PreparationTask::new(tokio::spawn(async {
            panic!("background preparation panic");
            #[expect(unreachable_code, reason = "the task intentionally panics")]
            Err(MimirError::Config("unreachable".to_string()))
        })));

        assert!(
            processor
                .prepared_checkpoint(
                    &agent,
                    SessionCompactionTrigger::Automatic,
                    &test_cancellation(),
                )
                .await
                .expect("automatic preparation panics should be discarded")
                .is_none()
        );
    }

    #[tokio::test]
    async fn manual_processing_reports_background_preparation_failure() {
        let (_, provider) = summary_capture(Duration::ZERO, "unused");
        let agent = Agent::builder()
            .provider(provider)
            .memory(mimir_memory::JsonlSessionStore::temporary())
            .session_id("manual-background-failure")
            .build()
            .expect("agent should build");
        let processor = &agent.runtime.history_compression;
        *processor.preparation.lock() = Some(PreparationTask::new(tokio::spawn(async {
            Err(MimirError::Config("background failure".to_string()))
        })));

        assert!(matches!(
            processor
                .prepared_checkpoint(
                    &agent,
                    SessionCompactionTrigger::Manual,
                    &test_cancellation(),
                )
                .await,
            Err(MimirError::Config(message)) if message == "background failure"
        ));
    }

    #[tokio::test]
    async fn dropping_agent_aborts_background_preparation() {
        struct DropSignal(Option<tokio::sync::oneshot::Sender<()>>);

        impl Drop for DropSignal {
            fn drop(&mut self) {
                if let Some(tx) = self.0.take() {
                    let _ = tx.send(());
                }
            }
        }

        let (_, provider) = summary_capture(Duration::ZERO, "unused");
        let agent = Agent::builder()
            .provider(provider)
            .memory(mimir_memory::JsonlSessionStore::temporary())
            .session_id("agent-drop-preparation")
            .build()
            .expect("agent should build");
        let (started_tx, started_rx) = tokio::sync::oneshot::channel();
        let (dropped_tx, dropped_rx) = tokio::sync::oneshot::channel();
        *agent.runtime.history_compression.preparation.lock() =
            Some(PreparationTask::new(tokio::spawn(async move {
                let _drop_signal = DropSignal(Some(dropped_tx));
                let _ = started_tx.send(());
                std::future::pending::<Result<PreparedCheckpoint>>().await
            })));
        started_rx
            .await
            .expect("background preparation should start");

        drop(agent);

        tokio::time::timeout(Duration::from_secs(1), dropped_rx)
            .await
            .expect("dropping the agent should promptly abort preparation")
            .expect("background preparation should be dropped");
    }

    #[tokio::test]
    async fn cancelled_wait_preserves_background_preparation_for_retry() {
        let (_, provider) = summary_capture(Duration::ZERO, "unused");
        let agent = Agent::builder()
            .provider(provider)
            .memory(mimir_memory::JsonlSessionStore::temporary())
            .session_id("preparation-cancellation")
            .build()
            .expect("agent should build");
        let processor = &agent.runtime.history_compression;
        *processor.preparation.lock() =
            Some(PreparationTask::new(tokio::spawn(std::future::pending::<
                Result<PreparedCheckpoint>,
            >())));
        let cancel = CancellationToken::new();
        cancel.cancel();
        let cancellation = CompressionCancellation::new(&cancel, &cancel, &cancel);

        assert!(matches!(
            processor
                .prepared_checkpoint(&agent, SessionCompactionTrigger::Automatic, &cancellation,)
                .await,
            Err(MimirError::Cancelled)
        ));
        let task = processor
            .preparation
            .lock()
            .take()
            .expect("cancelled wait should preserve preparation");
        task.handle.abort();
    }

    #[tokio::test]
    async fn timeout_empty_and_cancellation_are_deterministic() {
        let response = "failure detail ".repeat(200);
        let fallback = deterministic_response_summary(&response);
        let (slow, _) = summary_capture(Duration::from_millis(30), "late");
        assert_eq!(
            summarize_tool_response(
                Some(&slow),
                &response,
                Duration::from_millis(1),
                &test_cancellation()
            )
            .await
            .expect("timeout falls back"),
            (fallback.clone(), Usage::default())
        );
        let temp = tempfile::tempdir().expect("usage journal tempdir");
        let journal = Arc::new(mimir_memory::UsageJournal::new(
            temp.path().join("usage.jsonl"),
        ));
        let (empty, _) = summary_capture(Duration::ZERO, "");
        let empty = empty.with_usage_recorder(crate::UsageRecorder::new(
            Some(Arc::clone(&journal)),
            "root-session".to_string(),
            "compaction-session".to_string(),
        ));
        assert_eq!(
            summarize_tool_response(
                Some(&empty),
                &response,
                Duration::from_secs(1),
                &test_cancellation()
            )
            .await
            .expect("empty falls back"),
            (
                fallback,
                Usage {
                    input_tokens: 7,
                    output_tokens: 3,
                    total_tokens: 10,
                    ..Usage::default()
                }
            )
        );
        let token = CancellationToken::new();
        token.cancel();
        let cancelled = CompressionCancellation::new(&token, &token, &token);
        assert!(matches!(
            summarize_tool_response(Some(&empty), &response, Duration::from_secs(1), &cancelled)
                .await,
            Err(MimirError::Cancelled)
        ));

        let after_response_token = CancellationToken::new();
        let after_response_cancel = CompressionCancellation::new(
            &after_response_token,
            &after_response_token,
            &after_response_token,
        );
        let usage_observed = Arc::new(tokio::sync::Notify::new());
        let resume_completion = Arc::new(tokio::sync::Notify::new());
        let (after_response, _) = summary_capture(Duration::ZERO, "");
        let after_response = after_response
            .with_usage_recorder(crate::UsageRecorder::new(
                Some(Arc::clone(&journal)),
                "root-session".to_string(),
                "compaction-session".to_string(),
            ))
            .with_usage_observation_handshake(
                Arc::clone(&usage_observed),
                Arc::clone(&resume_completion),
            );
        let completion = summarize_tool_response(
            Some(&after_response),
            &response,
            Duration::from_secs(1),
            &after_response_cancel,
        );
        tokio::pin!(completion);
        tokio::select! {
            () = usage_observed.notified() => {}
            result = &mut completion => {
                panic!("summary completed before the usage observation handshake: {result:?}");
            }
        }
        after_response_token.cancel();
        resume_completion.notify_one();
        assert!(matches!(completion.await, Err(MimirError::Cancelled)));

        let records = journal.load().await.expect("usage journal should load");
        assert_eq!(records.len(), 2);
        assert!(
            records
                .iter()
                .all(|record| record.source == mimir_memory::UsageSource::Compaction)
        );
        assert_eq!(records[0].usage.total_tokens, 10);
        assert_eq!(records[1].usage.total_tokens, 10);
    }

    fn task(index: usize) -> TaskFact {
        TaskFact {
            request: format!("task-{index}"),
            follow_ups: vec![FollowUpFact {
                prompt: format!("update-{index}"),
                response: Some(format!("update-answer-{index}")),
            }],
            outcome: Some(format!("answer-{index}")),
        }
    }

    #[test]
    fn two_checkpoint_cycles_keep_older_actionable_facts_and_normalized_command() {
        let mut facts = CheckpointFacts::default();
        facts.tasks.push(TaskFact {
            request: "older task".to_string(),
            follow_ups: Vec::new(),
            outcome: Some("older actionable outcome".to_string()),
        });
        facts.merge_command(CommandFact {
            command: normalize_command("cargo   test -p demo"),
            count: 1,
            exit_code: Some(0),
            timed_out: false,
            outcome: "tests passed".to_string(),
            failures: Vec::new(),
        });
        let mut recovered =
            CheckpointFacts::recover(&facts.render(SessionCompactionTrigger::Automatic));
        recovered.tasks.push(TaskFact {
            request: "later task".to_string(),
            follow_ups: Vec::new(),
            outcome: Some("later outcome".to_string()),
        });
        recovered.merge_command(CommandFact {
            command: normalize_command(" cargo test   -p demo "),
            count: 1,
            exit_code: Some(0),
            timed_out: false,
            outcome: "tests passed again".to_string(),
            failures: Vec::new(),
        });
        let final_facts =
            CheckpointFacts::recover(&recovered.render(SessionCompactionTrigger::Automatic));
        assert_eq!(final_facts.tasks.len(), 2);
        assert_eq!(
            final_facts.tasks[0].outcome.as_deref(),
            Some("older actionable outcome")
        );
        assert_eq!(final_facts.commands[0].command, "cargo test -p demo");
        assert_eq!(final_facts.commands[0].count, 2);
        assert_eq!(final_facts.commands[0].outcome, "tests passed again");
    }

    #[test]
    fn checkpoint_recovery_skips_every_embedded_compaction_message() {
        let summary = Message::user(
            CheckpointFacts {
                tasks: vec![task(0)],
                ..CheckpointFacts::default()
            }
            .render(SessionCompactionTrigger::Automatic),
        );
        let entries = vec![
            ProjectedSessionEntry::Compaction(mimir_memory::ProjectedMessage {
                entry_id: "checkpoint".to_string(),
                message: summary,
            }),
            ProjectedSessionEntry::Compaction(mimir_memory::ProjectedMessage {
                entry_id: "checkpoint".to_string(),
                message: Message::assistant("raw observation"),
            }),
            ProjectedSessionEntry::Message(mimir_memory::ProjectedMessage {
                entry_id: "incoming".to_string(),
                message: Message::user("incoming task"),
            }),
        ];

        let (facts, raw) = recover_checkpoint(&entries);

        assert_eq!(facts.tasks, [task(0)]);
        assert_eq!(raw.len(), 1);
        assert_eq!(raw[0].message(), Message::user("incoming task"));
    }

    #[test]
    fn manual_checkpoint_keeps_ten_descriptions_and_five_full_tasks() {
        let facts = CheckpointFacts {
            tasks: (0..12).map(task).collect(),
            ..CheckpointFacts::default()
        };
        let recovered = CheckpointFacts::recover(&facts.render(SessionCompactionTrigger::Manual));
        assert_eq!(recovered.tasks.len(), MANUAL_TASK_DESCRIPTIONS);
        assert_eq!(recovered.tasks[0].request, "task-2");
        assert!(
            recovered.tasks[..5]
                .iter()
                .all(|task| task.outcome.is_none())
        );
        assert!(
            recovered.tasks[5..]
                .iter()
                .all(|task| task.outcome.is_some())
        );
    }

    #[test]
    fn rendered_checkpoint_omits_persistence_metadata_and_keeps_footer() {
        let facts = CheckpointFacts {
            viewed_code: vec![ViewedCodeFact {
                path: "src/lib.rs".to_string(),
                start_line: Some(1),
                end_line: Some(2),
                lines: 2,
                content: sanitize_read_content("[File Hash: deadbeef]\nAnchor§let value = 1;"),
            }],
            changes: vec![ChangeFact {
                path: "src/lib.rs".to_string(),
                status: "Modified".to_string(),
                additions: 1,
                deletions: 0,
            }],
            ..CheckpointFacts::default()
        };
        let rendered = facts.render(SessionCompactionTrigger::Automatic);
        for forbidden in [
            "checkpoint_id",
            "source_revision",
            "run_id",
            "fingerprint",
            "duration_ms",
            "cwd",
            "include_anchors",
            "replacements",
            "deadbeef",
            "Anchor§",
        ] {
            assert!(!rendered.contains(forbidden), "rendered {forbidden}");
        }
        assert!(rendered.ends_with(UNRESOLVED_FOOTER));
    }

    #[test]
    fn previous_tasks_keep_newest_records_in_chronological_order_under_pressure() {
        let facts = CheckpointFacts {
            tasks: (0..20)
                .map(|index| TaskFact {
                    request: format!("task-{index}-{}", "x".repeat(TASK_RECORD_CHARS)),
                    follow_ups: Vec::new(),
                    outcome: None,
                })
                .collect(),
            ..CheckpointFacts::default()
        };
        let recovered =
            CheckpointFacts::recover(&facts.render(SessionCompactionTrigger::Automatic));
        assert!(recovered.tasks.len() < 20);
        assert!(
            !recovered
                .tasks
                .iter()
                .any(|task| task.request.starts_with("task-0"))
        );
        assert!(
            recovered
                .tasks
                .last()
                .is_some_and(|task| task.request.starts_with("task-19"))
        );
        let indexes = recovered
            .tasks
            .iter()
            .map(|task| {
                task.request
                    .strip_prefix("task-")
                    .and_then(|request| request.split_once('-'))
                    .and_then(|(index, _)| index.parse::<usize>().ok())
                    .expect("task index should remain intact")
            })
            .collect::<Vec<_>>();
        assert!(indexes.windows(2).all(|pair| pair[0] < pair[1]));
    }

    #[test]
    fn oversized_previous_task_record_is_bounded() {
        let facts = CheckpointFacts {
            tasks: vec![TaskFact {
                request: "request".repeat(TASK_RECORD_CHARS),
                follow_ups: (0..3)
                    .map(|_| FollowUpFact {
                        prompt: "update".repeat(TASK_RECORD_CHARS),
                        response: None,
                    })
                    .collect(),
                outcome: Some("answer".repeat(TASK_RECORD_CHARS)),
            }],
            ..CheckpointFacts::default()
        };
        let rendered = facts.render(SessionCompactionTrigger::Automatic);
        let record = rendered
            .lines()
            .find(|line| line.starts_with('{'))
            .expect("task record should render");
        assert!(record.chars().count() <= TASK_RECORD_CHARS);
        serde_json::from_str::<TaskFact>(record).expect("bounded task record remains valid JSON");
    }
    #[test]
    fn oversized_sections_keep_newest_failures_changes_and_footer() {
        let facts = CheckpointFacts {
            commands: (0..COMMANDS)
                .map(|index| CommandFact {
                    command: format!("command-{index}"),
                    count: 1,
                    exit_code: Some(1),
                    timed_out: false,
                    outcome: format!("outcome-{index}-{}", "x".repeat(3_500)),
                    failures: vec![format!("failure-{index}")],
                })
                .collect(),
            changes: (0..CHANGE_BLOCKS)
                .map(|index| ChangeFact {
                    path: format!("newest-{index}.rs"),
                    status: format!("modified-{index}-{}", "x".repeat(3_500)),
                    additions: index as u64,
                    deletions: 0,
                })
                .collect(),
            ..CheckpointFacts::default()
        };

        let rendered = facts.render(SessionCompactionTrigger::Automatic);
        let recovered = CheckpointFacts::recover(&rendered);

        assert!(rendered.ends_with(UNRESOLVED_FOOTER));
        assert!(recovered.commands.last().is_some_and(|command| {
            command.command == format!("command-{}", COMMANDS - 1)
                && command.failures == [format!("failure-{}", COMMANDS - 1)]
        }));
        assert_eq!(
            recovered.changes.last().map(|change| change.path.as_str()),
            Some("newest-4.rs")
        );
    }
    fn projected_message(id: &str, message: Message) -> ProjectedSessionEntry {
        ProjectedSessionEntry::Message(mimir_memory::ProjectedMessage {
            entry_id: id.to_string(),
            message,
        })
    }

    fn active_snapshot(
        session_id: &str,
        entries: Vec<ProjectedSessionEntry>,
    ) -> Arc<SessionProjectionSnapshot> {
        let model_messages = entries.iter().map(ProjectedSessionEntry::message).collect();
        Arc::new(SessionProjectionSnapshot {
            session_id: session_id.to_string(),
            generation: 1,
            active_leaf: mimir_memory::SessionLeafTarget::Entry(
                entries
                    .last()
                    .map_or_else(|| "root".to_string(), |entry| entry.entry_id().to_string()),
            ),
            projected_entries: entries,
            latest_compaction: None,
            model_messages,
            display_items: Vec::new(),
            selected_mode: None,

            branch_state: None,
            plan_lifecycle: None,
            latest_plan_lifecycle: None,
            pending_prompt_commands: Vec::new(),

            goal: None,
            prompt_commands: Vec::new(),
            run_lifecycles: Vec::new(),
            latest_completed_run: None,
            run_lifecycle: None,
            file_context_records: Vec::new(),
            workspace_runtime_state: mimir_types::WorkspaceRuntimeState::default(),
            transcript_counts: mimir_memory::SessionTranscriptCounts::default(),
            usage: mimir_types::Usage::default(),
        })
    }

    fn append_large_tool_rounds(
        entries: &mut Vec<ProjectedSessionEntry>,
        indexes: std::ops::Range<usize>,
        label: &str,
    ) {
        for index in indexes {
            let call_id = format!("call-{index}");
            entries.push(projected_message(
                &call_id,
                tool_call_message(&call_id, "shell"),
            ));
            entries.push(projected_message(
                &format!("result-{index}"),
                Message::tool_result(
                    &call_id,
                    "shell",
                    format!("{label} {index} {}", "x".repeat(12_000)),
                    false,
                ),
            ));
        }
    }

    fn active_checkpoint_entries(prepared: PreparedCheckpoint) -> Vec<ProjectedSessionEntry> {
        let checkpoint_message = Message::user(prepared.facts.render_for(
            SessionCompactionTrigger::Automatic,
            CheckpointKind::ActiveRun,
        ));
        let checkpoint_messages = std::iter::once(checkpoint_message)
            .chain(prepared.observation_messages)
            .collect::<Vec<_>>();
        checkpoint_messages
            .into_iter()
            .map(|message| {
                ProjectedSessionEntry::Compaction(mimir_memory::ProjectedMessage {
                    entry_id: "checkpoint-1".to_string(),
                    message,
                })
            })
            .collect()
    }

    fn assert_answered_follow_up(facts: &CheckpointFacts, prompt: &str, response: &str) {
        assert_eq!(
            facts.tasks[0].follow_ups,
            [FollowUpFact {
                prompt: prompt.to_string(),
                response: Some(response.to_string()),
            }]
        );
    }

    #[tokio::test]
    async fn answered_realtime_follow_up_survives_two_active_checkpoints_for_finalization() {
        let prompt = "does the env flag affect clipboard access?";
        let response = "No, it only affects WebKit rendering.";
        let mut entries = vec![projected_message(
            "task",
            Message::user("<issue_description>fix clipboard paste</issue_description>"),
        )];
        append_large_tool_rounds(&mut entries, 0..2, "tool output");
        entries.extend([
            projected_message(
                "steering",
                Message::user(format!(
                    "<issue_update><real_time_follow_up>{prompt}</real_time_follow_up></issue_update>"
                )),
            ),
            projected_message(
                "steering-answer",
                Message::assistant_blocks(vec![
                    ContentBlock::Text {
                        text: response.to_string(),
                        provider_metadata: ProviderMetadata::default(),
                    },
                    ContentBlock::ToolCall {
                        invocation: None,
                        id: "call-2".to_string(),
                        name: "shell".to_string(),
                        arguments: serde_json::Value::Null,
                        provider_data: serde_json::Value::Null,
                        provider_metadata: ProviderMetadata::default(),
                    },
                ]),
            ),
            projected_message(
                "result-2",
                Message::tool_result(
                    "call-2",
                    "shell",
                    format!("tool output 2 {}", "x".repeat(12_000)),
                    false,
                ),
            ),
        ]);
        let (summary, _) = summary_capture(Duration::ZERO, "");

        let first = prepare_active_checkpoint(
            active_snapshot("steering-first", entries),
            &summary,
            &test_cancellation(),
            None,
        )
        .await
        .expect("first active checkpoint should prepare")
        .expect("first active checkpoint should reduce history");
        assert_answered_follow_up(&first.facts, prompt, response);
        let first_context = first
            .observation_messages
            .iter()
            .map(Message::model_text)
            .collect::<Vec<_>>()
            .join("\n");
        assert!(!first_context.contains("<real_time_follow_up>"));
        assert!(first_context.contains(response));
        let first_finalization_context = format!(
            "{}\n{first_context}",
            first.facts.render_for(
                SessionCompactionTrigger::Automatic,
                CheckpointKind::ActiveRun,
            )
        );
        assert_eq!(first_finalization_context.matches(prompt).count(), 1);
        assert_eq!(first_finalization_context.matches(response).count(), 2);
        assert!(!first_finalization_context.contains("<real_time_follow_up>"));

        let mut second_entries = active_checkpoint_entries(first);
        append_large_tool_rounds(&mut second_entries, 3..5, "later output");

        let second = prepare_active_checkpoint(
            active_snapshot("steering-second", second_entries),
            &summary,
            &test_cancellation(),
            None,
        )
        .await
        .expect("second active checkpoint should prepare")
        .expect("second active checkpoint should reduce history");
        assert_answered_follow_up(&second.facts, prompt, response);

        let finalization_context = std::iter::once(Message::user(second.facts.render_for(
            SessionCompactionTrigger::Automatic,
            CheckpointKind::ActiveRun,
        )))
        .chain(second.observation_messages)
        .map(|message| message.model_text())
        .collect::<Vec<_>>()
        .join("\n");
        assert_eq!(finalization_context.matches(prompt).count(), 1);
        assert_eq!(finalization_context.matches(response).count(), 2);
        assert!(!finalization_context.contains("<real_time_follow_up>"));
        assert!(finalization_context.contains("\"follow_ups\""));
    }
    #[test]
    fn retained_delegated_follow_up_preserves_authoritative_mandate_after_long_prior_attempt() {
        let mandate = format!(
            "## Objective\nImplement the current delegated assignment.\n{}\n## Constraints\n- Preserve existing edits.\n- Do not modify mimir-zg.",
            "supporting context ".repeat(200),
        );
        let prior_attempt = format!(
            "<delegated_task>stale delegated mandate</delegated_task>{}",
            "stale prior work ".repeat(400)
        );
        let prompt = format!(
            "<issue_update>\n<continuation_handoff>\n<prior_attempt>{prior_attempt}</prior_attempt>\n<delegated_task>{mandate}</delegated_task>\n</continuation_handoff>\n</issue_update>",
        );
        let entries = [projected_message("continuation", Message::user(prompt))];

        let retained = retained_follow_ups(&entries);

        assert_eq!(retained.len(), 1);
        let retained_prompt = &retained[0].fact.prompt;
        assert!(retained_prompt.contains("Implement the current delegated assignment."));
        assert!(retained_prompt.contains("- Preserve existing edits."));
        assert!(retained_prompt.contains("- Do not modify mimir-zg."));
        assert!(!retained_prompt.contains("stale prior work"));

        assert!(!retained_prompt.contains("stale delegated mandate"));

        assert!(retained_prompt.chars().count() <= TASK_CHARS);

        let facts = CheckpointFacts {
            tasks: vec![TaskFact {
                request: "r".repeat(1_300),
                follow_ups: vec![retained[0].fact.clone()],
                outcome: Some("o".repeat(1_300)),
            }],
            ..CheckpointFacts::default()
        };
        let recovered =
            CheckpointFacts::recover(&facts.render(SessionCompactionTrigger::Automatic));
        let rendered_prompt = &recovered.tasks[0].follow_ups[0].prompt;
        assert!(rendered_prompt.chars().count() < retained_prompt.chars().count());
        assert!(rendered_prompt.contains("Implement the current delegated assignment."));
        assert!(rendered_prompt.contains("- Preserve existing edits."));
        assert!(rendered_prompt.contains("- Do not modify mimir-zg."));
    }

    #[test]
    fn oversized_ordinary_follow_up_keeps_existing_prefix_bounding() {
        let prompt = format!(
            "keep this current instruction {}",
            "details ".repeat(TASK_CHARS)
        );

        assert_eq!(
            bounded_follow_up_prompt(&prompt, TASK_CHARS),
            bounded(&prompt, TASK_CHARS)
        );
    }

    #[test]
    fn retained_identical_follow_ups_preserve_chronological_responses() {
        let mut facts = CheckpointFacts {
            tasks: vec![TaskFact {
                request: "active task".to_string(),
                follow_ups: Vec::new(),
                outcome: None,
            }],
            ..CheckpointFacts::default()
        };
        let retained = ["first answer", "newer answer"].map(|response| RetainedFollowUp {
            fact: FollowUpFact {
                prompt: "same question".to_string(),
                response: Some(response.to_string()),
            },
            removable_indices: Vec::new(),
        });

        facts.merge_retained_follow_ups(&retained);

        assert_eq!(facts.tasks[0].follow_ups.len(), 2);
        assert_eq!(
            facts.tasks[0].follow_ups[1].response.as_deref(),
            Some("newer answer")
        );
    }

    #[tokio::test]
    async fn handled_realtime_follow_up_is_rendered_as_answered_chronology() {
        let entries = vec![
            projected_message(
                "task",
                Message::user("<issue_description>fix clipboard paste</issue_description>"),
            ),
            projected_message(
                "steering",
                Message::user(
                    "<issue_update><real_time_follow_up>does the env flag affect clipboard access?</real_time_follow_up></issue_update>",
                ),
            ),
            projected_message(
                "steering-answer",
                Message::assistant("No, it only affects WebKit rendering."),
            ),
            projected_message(
                "final-answer",
                Message::assistant("Clipboard paste is fixed and verified."),
            ),
        ];
        let (summary, _) = summary_capture(Duration::ZERO, "");
        let mut facts = CheckpointFacts::default();

        facts
            .ingest_messages(&entries, &summary, &test_cancellation())
            .await
            .expect("answered steering should checkpoint");

        let rendered = facts.render(SessionCompactionTrigger::Automatic);
        assert!(rendered.contains("\"follow_ups\":[{\"prompt\":\"does the env flag affect clipboard access?\",\"response\":\"No, it only affects WebKit rendering.\"}]"));
        assert!(rendered.contains("\"outcome\":\"Clipboard paste is fixed and verified.\""));
        assert!(!rendered.contains("\"updates\""));
        assert_eq!(
            CheckpointFacts::recover(&rendered).render(SessionCompactionTrigger::Automatic),
            rendered,
            "repeated checkpoints must preserve handled steering chronology",
        );
    }

    #[tokio::test]
    async fn pasted_user_image_checkpoint_keeps_request_and_result_text() {
        use mimir_types::ImageSource;

        let entries = vec![
            projected_message(
                "task",
                Message::user_blocks(vec![
                    ContentBlock::Text {
                        text: "inspect [Image #1] for the layout bug".to_string(),
                        provider_metadata: ProviderMetadata::default(),
                    },
                    ContentBlock::Image {
                        source: ImageSource::session_artifact(
                            "artifacts/images/screenshot.png",
                            None,
                        ),
                    },
                ]),
            ),
            projected_message(
                "answer",
                Message::assistant("The screenshot shows an extra blank prompt row."),
            ),
        ];
        let (summary, _) = summary_capture(Duration::ZERO, "");
        let mut facts = CheckpointFacts::default();

        facts
            .ingest_messages(&entries, &summary, &test_cancellation())
            .await
            .expect("image-bearing history should checkpoint");

        assert_eq!(
            facts.tasks,
            [TaskFact {
                request: "inspect [Image #1] for the layout bug".to_string(),
                follow_ups: Vec::new(),
                outcome: Some("The screenshot shows an extra blank prompt row.".to_string()),
            }]
        );
        assert!(
            !facts
                .render(SessionCompactionTrigger::Automatic)
                .contains("artifacts/images/screenshot.png")
        );
    }

    fn tool_call_message(id: &str, name: &str) -> Message {
        Message::assistant_blocks(vec![ContentBlock::ToolCall {
            invocation: None,
            id: id.to_string(),
            name: name.to_string(),
            arguments: serde_json::Value::Null,
            provider_data: serde_json::Value::Null,
            provider_metadata: ProviderMetadata::default(),
        }])
    }

    #[test]
    fn active_cut_skips_incomplete_tail_and_keeps_recent_complete_round() {
        let mut entries = vec![
            projected_message("task", Message::user("active task")),
            projected_message("call-1", tool_call_message("tool-1", "read_file")),
            projected_message(
                "result-1",
                Message::tool_result("tool-1", "read_file", "old result", false),
            ),
            projected_message("call-2", tool_call_message("tool-2", "shell")),
            projected_message(
                "result-2",
                Message::tool_result("tool-2", "shell", "recent result", false),
            ),
        ];
        assert_eq!(active_tool_round_cut(&entries), Some(2));

        entries.push(projected_message(
            "call-3",
            tool_call_message("tool-3", "read_file"),
        ));
        assert_eq!(active_tool_round_cut(&entries), Some(2));

        entries[2] = projected_message(
            "wrong-result",
            Message::tool_result("other-call", "read_file", "mismatched", false),
        );
        assert_eq!(active_tool_round_cut(&entries), None);
    }
    fn early_image_checkpoint_fixture() -> (Arc<SessionProjectionSnapshot>, crate::RawOutputArtifact)
    {
        use mimir_memory::{SessionLeafTarget, SessionTranscriptCounts};
        use mimir_types::{ImageSource, ToolResultContent};

        let artifact = crate::RawOutputArtifact {
            path: "artifacts/tool-output/ab/image-observation.txt".to_string(),
            sha256: "a".repeat(64),
            bytes: 20_000,
            publication_id: "image-observation".to_string(),
        };
        let projection = ToolOutputProjection {
            display: crate::ToolDisplayProjection {
                text: "image evidence ".repeat(1_000),
                availability: crate::ToolDisplayAvailability::CanonicalMessage,
            },
            model_text: "image evidence ".repeat(1_000),
            raw_artifact: Some(artifact.clone()),
            reductions: Vec::new(),
            retention: crate::ToolRetentionFacts {
                shell: None,
                source_reads: Vec::new(),
                file_changes: Vec::new(),
                retrieval: None,
                failure: crate::ToolFailureFacts {
                    is_error: false,
                    retry_policy: "none".to_string(),
                    critical_lines: Vec::new(),
                },
            },
        };
        let mut details = serde_json::Value::Null;
        projection.write_to_details(&mut details);
        let image_result = Message::tool_result_with_details(
            "tool-0",
            mimir_tools::tool_names::VIEW_IMAGE,
            ToolResultContent::Blocks(vec![
                ContentBlock::Text {
                    text: projection.model_text.clone(),
                    provider_metadata: ProviderMetadata::default(),
                },
                ContentBlock::Image {
                    source: ImageSource::local_path("artifacts/screenshot.png", None),
                },
            ]),
            false,
            details,
        );
        let mut entries = vec![
            projected_message("task", Message::user("inspect the screenshot")),
            projected_message(
                "call-0",
                tool_call_message("tool-0", mimir_tools::tool_names::VIEW_IMAGE),
            ),
            projected_message("result-0", image_result),
        ];
        for index in 1..5 {
            let call_id = format!("tool-{index}");
            entries.push(projected_message(
                &format!("call-{index}"),
                tool_call_message(&call_id, "shell"),
            ));
            entries.push(projected_message(
                &format!("result-{index}"),
                Message::tool_result(
                    &call_id,
                    "shell",
                    format!("textual observation {index} {}", "x".repeat(4_000)),
                    false,
                ),
            ));
        }
        let model_messages = entries.iter().map(ProjectedSessionEntry::message).collect();
        let snapshot = Arc::new(SessionProjectionSnapshot {
            session_id: "early-image".to_string(),
            generation: 1,
            active_leaf: SessionLeafTarget::Entry("result-4".to_string()),
            projected_entries: entries,
            latest_compaction: None,
            model_messages,
            display_items: Vec::new(),
            selected_mode: None,

            branch_state: None,
            plan_lifecycle: None,
            latest_plan_lifecycle: None,
            pending_prompt_commands: Vec::new(),

            goal: None,
            prompt_commands: Vec::new(),
            run_lifecycles: Vec::new(),
            latest_completed_run: None,
            run_lifecycle: None,
            file_context_records: Vec::new(),
            workspace_runtime_state: mimir_types::WorkspaceRuntimeState::default(),
            transcript_counts: SessionTranscriptCounts::default(),
            usage: mimir_types::Usage::default(),
        });
        (snapshot, artifact)
    }

    #[tokio::test]
    async fn early_image_round_prepares_reducing_checkpoint_with_recovery_artifact() {
        let (snapshot, artifact) = early_image_checkpoint_fixture();
        let current_chars = message_chars(snapshot.model_messages.iter().cloned());
        let (summary, _) = summary_capture(Duration::ZERO, "image evidence retained");

        let prepared = prepare_active_checkpoint(snapshot, &summary, &test_cancellation(), None)
            .await
            .expect("active checkpoint preparation should succeed")
            .expect("the early image must not permanently block a legal checkpoint");
        let checkpoint_text = prepared.facts.render_for(
            SessionCompactionTrigger::Automatic,
            CheckpointKind::ActiveRun,
        );
        let recovery_details =
            crate::runner::tool_output::checkpoint_artifact_details(&prepared.facts.artifacts);
        let candidate_chars = message_chars(
            std::iter::once(Message::user_with_details(
                checkpoint_text,
                recovery_details.clone(),
            ))
            .chain(prepared.observation_messages.iter().cloned()),
        );

        assert!(candidate_chars < current_chars);
        assert_eq!(prepared.source_boundary, "result-3");
        assert_eq!(prepared.facts.artifacts, [artifact]);
        assert_eq!(
            recovery_details["checkpoint_artifacts"][0]["publication_id"],
            "image-observation"
        );
        assert!(prepared.facts.tool_outcomes.iter().any(|outcome| {
            outcome.tool == mimir_tools::tool_names::VIEW_IMAGE
                && outcome.outcome.contains("image evidence")
        }));
    }

    #[test]
    fn repeated_active_checkpoint_retains_only_previous_recent_tool_round() {
        let summary = Message::user(CheckpointFacts::default().render_for(
            SessionCompactionTrigger::Automatic,
            CheckpointKind::ActiveRun,
        ));
        let messages = vec![
            summary,
            Message::user("active task"),
            tool_call_message("tool-1", "read_file"),
            Message::tool_result("tool-1", "read_file", "older result", false),
            tool_call_message("tool-2", "shell"),
            Message::tool_result("tool-2", "shell", "previous recent result", false),
        ];
        let entries = messages
            .into_iter()
            .map(|message| {
                ProjectedSessionEntry::Compaction(mimir_memory::ProjectedMessage {
                    entry_id: "checkpoint-1".to_string(),
                    message,
                })
            })
            .collect::<Vec<_>>();

        let follow_ups = retained_follow_ups(&entries);
        let retained = preserved_active_observations(&entries, &follow_ups);
        let retained_text = retained
            .iter()
            .map(Message::display_text)
            .collect::<Vec<_>>();

        assert_eq!(retained_text, ["active task", "", "previous recent result"]);
        assert!(matches!(retained[1], Message::Assistant(_)));
    }

    #[test]
    fn active_checkpoint_facts_remove_stale_anchors_and_require_reread() {
        let facts = CheckpointFacts {
            viewed_code: vec![ViewedCodeFact {
                path: "src/lib.rs".to_string(),
                start_line: Some(10),
                end_line: Some(20),
                lines: 11,
                content: sanitize_read_content("Cedar§let value = 1;"),
            }],
            tool_outcomes: vec![ToolOutcomeFact {
                tool: "search".to_string(),
                failed: false,
                outcome: sanitize_factual_text("Beacon§src/lib.rs:10-20"),
            }],
            ..CheckpointFacts::default()
        };

        let rendered = facts.render_for(
            SessionCompactionTrigger::Automatic,
            CheckpointKind::ActiveRun,
        );

        assert!(rendered.contains("src/lib.rs"));
        assert!(rendered.contains("10"));
        assert!(rendered.contains("20"));
        assert!(!rendered.contains("Cedar§"));
        assert!(!rendered.contains("Beacon§"));
        assert!(rendered.contains("include_anchors=true"));
    }

    #[test]
    fn short_response_boundaries_are_preserved() {
        assert!(short_response(&"x".repeat(100)));
        assert!(!short_response(&"x".repeat(101)));
        assert!(short_response("a\nb\nc"));
        assert!(!short_response("a\nb\nc\nd"));
    }
}
