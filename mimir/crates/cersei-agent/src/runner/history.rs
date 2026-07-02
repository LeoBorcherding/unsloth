use tokio::sync::mpsc;

use crate::{
    Agent,
    events::{LifecycleEvent, SessionEvent},
};
use cersei_memory::{
    SessionFileContextRecord, SessionFileContextSource, SessionLeafTarget, SessionTranscript,
};
use cersei_tools::{FileContextRecord, FileContextSource, ToolOutputProfile};
use cersei_types::{Message, Result};
use std::path::{Path, PathBuf};

pub(super) async fn load_session_history(
    agent: &Agent,
    event_tx: &mpsc::Sender<SessionEvent>,
) -> Result<()> {
    let Some((session_id, count)) = load_persisted_session_history(agent).await? else {
        return Ok(());
    };
    let event = SessionEvent::Lifecycle(LifecycleEvent::Loaded {
        session_id,
        message_count: count,
    });
    let _ = event_tx.send(event.clone()).await;
    agent.emit(&event);
    Ok(())
}

pub(super) async fn load_session_history_silent(agent: &Agent) -> Result<()> {
    load_persisted_session_history(agent).await?;
    Ok(())
}

async fn load_persisted_session_history(agent: &Agent) -> Result<Option<(String, usize)>> {
    if !agent.conversation.messages.lock().is_empty() {
        return Ok(None);
    }

    let (Some(memory), Some(session_id)) =
        (&agent.integrations.memory, &agent.conversation.session_id)
    else {
        return Ok(None);
    };

    let mut history = memory.load(session_id).await?;
    if history.is_empty() {
        restore_persisted_mode_selection(agent).await?;
        return Ok(None);
    }

    crate::conversation::normalize_cancelled_tool_call_artifacts(&mut history);
    let count = history.len();
    agent.restore_status_state(&history);
    *agent.conversation.cumulative_usage.lock() =
        crate::conversation::persisted_usage_from_messages(&history);
    restore_read_file_hashes(agent, session_id, &history);
    agent.conversation.messages.lock().extend(history);
    restore_persisted_mode_selection(agent).await?;
    Ok(Some((session_id.clone(), count)))
}

fn restore_read_file_hashes(agent: &Agent, session_id: &str, messages: &[Message]) {
    for result in messages.iter().filter_map(Message::as_tool_result) {
        if result.tool_name != cersei_tools::tool_names::READ_FILE || result.is_error {
            continue;
        }
        let Some(ToolOutputProfile::FileRead(profile)) =
            ToolOutputProfile::from_details(&result.details)
        else {
            continue;
        };
        for file in profile.files {
            if file.requested_start_line.is_some() || file.requested_end_line.is_some() {
                continue;
            }
            agent.runtime.tool_runtime.record_read_file_hash(
                session_id,
                Path::new(&file.path),
                file.include_anchors,
                file.file_hash,
            );
        }
    }
}

pub(super) async fn emit_session_saved(
    agent: &Agent,
    event_tx: &mpsc::Sender<SessionEvent>,
) -> Result<()> {
    let Some(session_id) = &agent.conversation.session_id else {
        return Ok(());
    };

    let event = SessionEvent::Lifecycle(LifecycleEvent::Saved {
        session_id: session_id.clone(),
    });
    let _ = event_tx.send(event.clone()).await;
    agent.emit(&event);
    Ok(())
}

pub(super) async fn checkpoint_session_history(agent: &Agent) -> Result<()> {
    let messages = agent.conversation.messages.lock().clone();
    checkpoint_session_snapshot(agent, &messages).await
}

pub(super) async fn checkpoint_session_snapshot(agent: &Agent, messages: &[Message]) -> Result<()> {
    checkpoint_with_pending_file_contexts(agent, messages, true).await
}

async fn checkpoint_pending_file_contexts(agent: &Agent) -> Result<()> {
    let messages = agent.conversation.messages.lock().clone();
    checkpoint_with_pending_file_contexts(agent, &messages, false).await
}

async fn checkpoint_with_pending_file_contexts(
    agent: &Agent,
    messages: &[Message],
    persist_messages: bool,
) -> Result<()> {
    let (Some(memory), Some(session_id)) =
        (&agent.integrations.memory, &agent.conversation.session_id)
    else {
        return Ok(());
    };

    let records = agent
        .runtime
        .tool_runtime
        .drain_file_context_records(session_id);
    if records.is_empty() && !persist_messages {
        return Ok(());
    }
    let file_contexts = records
        .iter()
        .cloned()
        .map(session_file_context_record)
        .collect::<Vec<_>>();
    match memory
        .checkpoint(session_id, messages, &file_contexts)
        .await
    {
        Ok(_) => Ok(()),
        Err(error) => {
            let suffix_start = error.appended_file_contexts.min(records.len());
            agent
                .runtime
                .tool_runtime
                .requeue_file_context_records(session_id, records[suffix_start..].to_vec());
            Err(error.source)
        }
    }
}

pub(super) async fn restore_persisted_mode_selection(agent: &Agent) -> Result<()> {
    let (Some(memory), Some(session_id)) =
        (&agent.integrations.memory, &agent.conversation.session_id)
    else {
        return Ok(());
    };

    let target = memory.active_leaf_target(session_id).await?;
    let transcript = memory.load_transcript(session_id).await?;
    restore_mode_selection_from_transcript(agent, &transcript, &target)?;
    restore_file_context_from_transcript(agent, &transcript, &target)?;
    agent
        .runtime
        .tool_runtime
        .refresh_file_context_staleness(session_id);
    checkpoint_pending_file_contexts(agent).await?;
    Ok(())
}

pub(super) fn restore_mode_selection_from_transcript(
    agent: &Agent,
    transcript: &cersei_memory::SessionTranscript,
    target: &SessionLeafTarget,
) -> Result<()> {
    match transcript.active_mode_selection(target)? {
        Some(selection) => {
            agent.set_mode(selection.session_mode());
            agent.remember_mode_selection(selection);
        }
        None => agent.clear_mode_selection(),
    }
    Ok(())
}

pub(super) fn restore_file_context_from_transcript(
    agent: &Agent,
    transcript: &SessionTranscript,
    target: &SessionLeafTarget,
) -> Result<()> {
    let records = active_file_context_records(transcript, target)?
        .into_iter()
        .map(runtime_file_context_record);
    agent
        .runtime
        .tool_runtime
        .restore_file_contexts(agent.session_id(), records);
    Ok(())
}

pub(super) fn session_file_context_record(record: FileContextRecord) -> SessionFileContextRecord {
    SessionFileContextRecord {
        path: record.path.to_string_lossy().replace('\\', "/"),
        content_fingerprint: record.content_fingerprint,
        source: session_file_context_source(record.source),
        observed_at: record.observed_at,
        requires_reread: record.requires_reread,
    }
}

pub(super) fn runtime_file_context_record(record: SessionFileContextRecord) -> FileContextRecord {
    FileContextRecord {
        path: PathBuf::from(record.path),
        content_fingerprint: record.content_fingerprint,
        source: runtime_file_context_source(record.source),
        observed_at: record.observed_at,
        requires_reread: record.requires_reread,
    }
}

fn active_file_context_records(
    transcript: &SessionTranscript,
    target: &SessionLeafTarget,
) -> Result<Vec<SessionFileContextRecord>> {
    let path = transcript.active_path_entries(target)?;
    let mut records = Vec::new();
    let mut replay_start = 0usize;
    if let Some((index, compaction)) = path
        .iter()
        .enumerate()
        .rev()
        .find_map(|(index, entry)| entry.compaction().map(|compaction| (index, compaction)))
        && let Some(details) = compaction.details
    {
        records.extend(details.file_context.iter().cloned());
        replay_start = index.saturating_add(1);
    }

    for entry in &path[replay_start..] {
        if let Some(context) = entry.file_context() {
            records.push(context.clone());
        }
    }
    Ok(records)
}

fn session_file_context_source(source: FileContextSource) -> SessionFileContextSource {
    match source {
        FileContextSource::ReadTool => SessionFileContextSource::ReadTool,
        FileContextSource::MimirEdited => SessionFileContextSource::MimirEdited,
        FileContextSource::UserEdited => SessionFileContextSource::UserEdited,
        FileContextSource::FileMentioned => SessionFileContextSource::FileMentioned,
    }
}

fn runtime_file_context_source(source: SessionFileContextSource) -> FileContextSource {
    match source {
        SessionFileContextSource::ReadTool => FileContextSource::ReadTool,
        SessionFileContextSource::MimirEdited => FileContextSource::MimirEdited,
        SessionFileContextSource::UserEdited => FileContextSource::UserEdited,
        SessionFileContextSource::FileMentioned => FileContextSource::FileMentioned,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use async_trait::async_trait;
    use cersei_memory::{
        InMemory, Memory, SessionBranchSummary, SessionCheckpointError, SessionCheckpointResult,
        SessionCompaction, SessionCompactionDetails, SessionEntry, SessionPlanLifecycle,
        SessionPromptCommand, SessionRunLifecycle, SessionTranscript,
    };
    use cersei_provider::{CompletionRequest, CompletionStream, Provider, ProviderCapabilities};
    use cersei_types::{CerseiError, MemoryEntry, Message, SessionInfo};
    use std::{path::Path, sync::Arc};

    #[derive(Clone)]
    struct PartialCheckpointMemory {
        inner: InMemory,
        fail_after_file_contexts: usize,
    }

    struct NoopProvider;

    #[async_trait]
    impl Provider for NoopProvider {
        fn name(&self) -> &'static str {
            "noop"
        }

        fn capabilities(&self, _: &str) -> ProviderCapabilities {
            ProviderCapabilities::default()
        }

        fn context_window(&self, _: &str) -> u64 {
            4096
        }

        async fn complete(&self, _: CompletionRequest) -> cersei_types::Result<CompletionStream> {
            Err(CerseiError::Provider("noop provider should not run".into()))
        }
    }

    impl PartialCheckpointMemory {
        fn new(fail_after_file_contexts: usize) -> Self {
            Self {
                inner: InMemory::new(),
                fail_after_file_contexts,
            }
        }
    }

    #[async_trait]
    impl Memory for PartialCheckpointMemory {
        async fn checkpoint(
            &self,
            session_id: &str,
            messages: &[Message],
            file_contexts: &[SessionFileContextRecord],
        ) -> SessionCheckpointResult {
            let persisted_contexts =
                &file_contexts[..self.fail_after_file_contexts.min(file_contexts.len())];
            let outcome = self
                .inner
                .checkpoint(session_id, messages, persisted_contexts)
                .await?;
            Err(SessionCheckpointError {
                appended_messages: outcome.appended_messages,
                appended_file_contexts: outcome.appended_file_contexts,
                source: CerseiError::Config("forced checkpoint failure".to_string()),
            })
        }

        async fn load(&self, session_id: &str) -> cersei_types::Result<Vec<Message>> {
            self.inner.load(session_id).await
        }

        async fn append_compaction(
            &self,
            session_id: &str,
            compaction: SessionCompaction,
        ) -> cersei_types::Result<String> {
            self.inner.append_compaction(session_id, compaction).await
        }

        async fn append_branch_summary(
            &self,
            session_id: &str,
            summary: SessionBranchSummary,
            parent: SessionLeafTarget,
        ) -> cersei_types::Result<String> {
            self.inner
                .append_branch_summary(session_id, summary, parent)
                .await
        }

        async fn append_mode_selection(
            &self,
            session_id: &str,
            selection: cersei_types::ModeSelection,
        ) -> cersei_types::Result<String> {
            self.inner
                .append_mode_selection(session_id, selection)
                .await
        }

        async fn append_prompt_command(
            &self,
            session_id: &str,
            command: SessionPromptCommand,
        ) -> cersei_types::Result<String> {
            self.inner.append_prompt_command(session_id, command).await
        }

        async fn append_run_lifecycle(
            &self,
            session_id: &str,
            lifecycle: SessionRunLifecycle,
        ) -> cersei_types::Result<String> {
            self.inner.append_run_lifecycle(session_id, lifecycle).await
        }

        async fn append_plan_lifecycle(
            &self,
            session_id: &str,
            lifecycle: SessionPlanLifecycle,
        ) -> cersei_types::Result<String> {
            self.inner
                .append_plan_lifecycle(session_id, lifecycle)
                .await
        }

        async fn active_leaf_target(
            &self,
            session_id: &str,
        ) -> cersei_types::Result<SessionLeafTarget> {
            self.inner.active_leaf_target(session_id).await
        }

        async fn set_active_leaf_target(
            &self,
            session_id: &str,
            target: SessionLeafTarget,
        ) -> cersei_types::Result<()> {
            self.inner.set_active_leaf_target(session_id, target).await
        }

        async fn load_transcript(
            &self,
            session_id: &str,
        ) -> cersei_types::Result<SessionTranscript> {
            self.inner.load_transcript(session_id).await
        }

        async fn search(
            &self,
            query: &str,
            limit: usize,
        ) -> cersei_types::Result<Vec<MemoryEntry>> {
            self.inner.search(query, limit).await
        }

        async fn sessions(&self) -> cersei_types::Result<Vec<SessionInfo>> {
            self.inner.sessions().await
        }

        async fn delete(&self, session_id: &str) -> cersei_types::Result<()> {
            self.inner.delete(session_id).await
        }
    }

    fn file_context(path: &str, source: SessionFileContextSource) -> SessionFileContextRecord {
        SessionFileContextRecord {
            path: path.to_string(),
            content_fingerprint: format!("hash-{path}"),
            source,
            observed_at: "2026-06-24T12:01:00.000Z".to_string(),
            requires_reread: false,
        }
    }

    #[tokio::test]
    async fn checkpoint_failure_requeues_only_unpersisted_file_context_suffix() {
        let memory = PartialCheckpointMemory::new(1);
        let inner = memory.inner.clone();
        let agent = Arc::new(
            Agent::builder()
                .provider(NoopProvider)
                .memory(memory)
                .session_id("session-a")
                .build_sync()
                .expect("agent should build"),
        );
        agent
            .conversation
            .messages
            .lock()
            .push(Message::user("hello"));
        for path in ["first.rs", "second.rs", "third.rs"] {
            agent.runtime.tool_runtime.record_file_context_fingerprint(
                "session-a",
                Path::new(path),
                format!("hash-{path}"),
                FileContextSource::ReadTool,
            );
        }

        let error = checkpoint_session_history(&agent)
            .await
            .expect_err("checkpoint should fail after one file context");

        assert!(error.to_string().contains("forced checkpoint failure"));
        let pending = agent
            .runtime
            .tool_runtime
            .drain_file_context_records("session-a");
        let pending_names = pending
            .iter()
            .map(|record| {
                record
                    .path
                    .file_name()
                    .unwrap()
                    .to_string_lossy()
                    .into_owned()
            })
            .collect::<Vec<_>>();
        let transcript = inner
            .load_transcript("session-a")
            .await
            .expect("partial checkpoint should be inspectable");
        let file_context_count = transcript
            .entries
            .iter()
            .filter(|entry| entry.file_context().is_some())
            .count();

        assert_eq!(pending_names, ["second.rs", "third.rs"]);
        assert_eq!(file_context_count, 1);
    }

    #[test]
    fn compacted_rebuild_uses_snapshot_plus_later_file_context_entries() {
        let transcript = SessionTranscript {
            header: None,
            entries: vec![
                SessionEntry::new_message(
                    "root".to_string(),
                    None,
                    "2026-06-24T12:00:00.000Z".to_string(),
                    Message::user("root"),
                ),
                SessionEntry::new_file_context(
                    "old-context".to_string(),
                    Some("root".to_string()),
                    "2026-06-24T12:00:01.000Z".to_string(),
                    file_context("old.rs", SessionFileContextSource::ReadTool),
                ),
                SessionEntry::new_message(
                    "kept".to_string(),
                    Some("old-context".to_string()),
                    "2026-06-24T12:00:02.000Z".to_string(),
                    Message::assistant("kept"),
                ),
                SessionEntry::new_compaction(
                    "compact".to_string(),
                    Some("kept".to_string()),
                    "2026-06-24T12:00:03.000Z".to_string(),
                    SessionCompaction {
                        summary: "summary".to_string(),
                        first_kept_entry_id: Some("kept".to_string()),
                        tokens_before: 100,
                        details: Some(SessionCompactionDetails {
                            file_context: vec![file_context(
                                "snapshot.rs",
                                SessionFileContextSource::MimirEdited,
                            )],
                            ..Default::default()
                        }),
                    },
                ),
                SessionEntry::new_file_context(
                    "later-context".to_string(),
                    Some("compact".to_string()),
                    "2026-06-24T12:00:04.000Z".to_string(),
                    file_context("later.rs", SessionFileContextSource::UserEdited),
                ),
            ],
            path: None,
        };

        let records = active_file_context_records(
            &transcript,
            &SessionLeafTarget::Entry("later-context".to_string()),
        )
        .expect("file context should rebuild");

        assert_eq!(
            records
                .iter()
                .map(|record| (record.path.as_str(), record.source))
                .collect::<Vec<_>>(),
            vec![
                ("snapshot.rs", SessionFileContextSource::MimirEdited),
                ("later.rs", SessionFileContextSource::UserEdited),
            ]
        );
    }
}
