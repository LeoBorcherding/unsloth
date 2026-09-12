use crate::{
    Agent,
    events::{LifecycleEvent, SessionEvent},
};
use mimir_memory::{
    SessionAppendItem, SessionAppendParent, SessionFileContextRecord, SessionFileContextSource,
    SessionProjectionSnapshot,
};
use mimir_tools::{FileContextRecord, FileContextSource, ToolOutputProfile};
use mimir_types::{ContentBlock, Message, MessageContent, MimirError, Result};
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
};

pub(super) async fn load_session_history(
    agent: &Agent,
    event_tx: &crate::SessionEventEmitter,
) -> Result<()> {
    let Some((session_id, count)) = load_persisted_session_history(agent).await? else {
        return Ok(());
    };
    let event = SessionEvent::Lifecycle(LifecycleEvent::Loaded {
        session_id,
        message_count: count,
    });
    event_tx.emit(event);
    Ok(())
}

#[cfg(test)]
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

    if let Err(error) = agent.cleanup_tool_output_artifacts().await {
        tracing::warn!(
            target: "mimir_agent",
            session_id,
            error = %error,
            "raw tool-output artifact cleanup failed"
        );
    }
    if history.is_empty() {
        restore_persisted_mode_selection(agent).await?;
        return Ok(None);
    }

    crate::conversation::normalize_cancelled_tool_call_artifacts(&mut history);
    let count = history.len();
    agent.restore_status_state(&history);
    restore_read_file_hashes(agent, &history);
    agent.conversation.messages.lock().extend(history);
    restore_persisted_mode_selection(agent).await?;
    Ok(Some((session_id.clone(), count)))
}

fn restore_read_file_hashes(agent: &Agent, messages: &[Message]) {
    for result in messages.iter().filter_map(Message::as_tool_result) {
        if result.tool_name != mimir_tools::tool_names::READ_FILE || result.is_error {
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
            agent.runtime.tools.tool_runtime.record_read_file_hash(
                Path::new(&file.path),
                file.include_anchors,
                file.file_hash,
            );
        }
    }
}

pub(super) fn emit_session_saved(agent: &Agent, event_tx: &crate::SessionEventEmitter) {
    let Some(session_id) = &agent.conversation.session_id else {
        return;
    };

    let event = SessionEvent::Lifecycle(LifecycleEvent::Saved {
        session_id: session_id.clone(),
    });
    event_tx.emit(event);
}
pub(super) async fn revise_latest_tool_call_inputs(
    agent: &Agent,
    effective_inputs: impl IntoIterator<Item = (String, serde_json::Value)>,
) -> Result<()> {
    let effective_inputs = effective_inputs.into_iter().collect::<BTreeMap<_, _>>();
    let mut messages = agent.conversation.messages.lock().clone();
    let Some(Message::Assistant(assistant)) = messages.last_mut() else {
        return Ok(());
    };
    if let MessageContent::Blocks(blocks) = &mut assistant.content {
        for block in blocks {
            let ContentBlock::ToolCall { id, arguments, .. } = block else {
                continue;
            };
            let Some(effective) = effective_inputs.get(id) else {
                continue;
            };
            *arguments = effective.clone();
        }
    }

    // Effective inputs are already durable in admission records. Rewriting
    // this assistant entry would change its committed public identity.
    *agent.conversation.messages.lock() = messages;
    Ok(())
}

/// Accept and publish through the store's serialized goal transaction. Existing
/// answers are already durable and must not receive another message identity.
pub(super) async fn commit_goal_completion(
    agent: &Agent,
    event_tx: &crate::SessionEventEmitter,
    goal: &mimir_types::GoalContext,
    checked_revision: u64,
    held_answer: Option<&Message>,
) -> Result<bool> {
    if let Some(memory) = &agent.integrations.memory {
        let Some(outcome) = memory
            .accept_goal_completion(agent.session_id(), goal, checked_revision, held_answer)
            .await
            .map_err(MimirError::from)?
        else {
            return Ok(false);
        };
        if held_answer.is_some() {
            let entry_id = outcome.entry_ids.last().expect("held answer was appended");
            event_tx.emit(SessionEvent::Run(crate::RunEvent::MessageCommitted {
                entry_id: entry_id.clone(),
            }));
        }
    } else {
        let complete = match goal.controller.accept(checked_revision) {
            Ok(complete) => complete,
            Err(_)
                if goal
                    .controller
                    .snapshot()
                    .is_none_or(|record| record.revision != checked_revision) =>
            {
                return Ok(false);
            }
            Err(error) => return Err(MimirError::Config(error)),
        };
        goal.controller.acknowledge_through(complete.revision);
    }
    if let Some(answer) = held_answer {
        agent.conversation.messages.lock().push(answer.clone());
    }
    Ok(true)
}

pub(super) async fn append_messages_with_outcome(
    agent: &Agent,
    messages: Vec<Message>,
    event_tx: &crate::SessionEventEmitter,
) -> MessageAppendResult {
    append_messages_recorded(agent, messages, false, Some(event_tx)).await
}

pub(super) async fn append_messages_and_pending_file_contexts(
    agent: &Agent,
    messages: Vec<Message>,
) -> Result<()> {
    append_messages_recorded(agent, messages, true, None)
        .await
        .map(|_| ())
        .map_err(|error| error.source)
}

async fn append_pending_file_contexts(agent: &Agent) -> Result<()> {
    persist_messages_with_file_contexts(agent, &[], true, None)
        .await
        .map(|_| ())
        .map_err(|error| error.source)
}

pub(super) type MessageAppendResult = std::result::Result<usize, MessageAppendFailure>;

#[derive(Debug)]
pub(super) struct MessageAppendFailure {
    pub appended_messages: usize,
    pub source: MimirError,
}

async fn append_messages_recorded(
    agent: &Agent,
    messages: Vec<Message>,
    persist_file_contexts: bool,
    event_tx: Option<&crate::SessionEventEmitter>,
) -> MessageAppendResult {
    match persist_messages_with_file_contexts(agent, &messages, persist_file_contexts, event_tx)
        .await
    {
        Ok(appended_messages) => {
            let appended_messages = appended_messages.min(messages.len());
            crate::runner::tool_output::mark_artifacts_durable(
                agent,
                &messages[..appended_messages],
            )
            .await;
            crate::runner::tool_output::release_unpersisted_artifacts(
                agent,
                &messages[appended_messages..],
            )
            .await;
            record_message_prefix(agent, messages, appended_messages);
            Ok(appended_messages)
        }
        Err(error) => {
            let appended_messages = error.appended_messages.min(messages.len());
            crate::runner::tool_output::mark_artifacts_durable(
                agent,
                &messages[..appended_messages],
            )
            .await;
            crate::runner::tool_output::release_unpersisted_artifacts(
                agent,
                &messages[appended_messages..],
            )
            .await;
            record_message_prefix(agent, messages, error.appended_messages);
            Err(error)
        }
    }
}

fn record_message_prefix(agent: &Agent, messages: Vec<Message>, appended_messages: usize) {
    agent
        .conversation
        .messages
        .lock()
        .extend(messages.into_iter().take(appended_messages));
}

async fn persist_messages_with_file_contexts(
    agent: &Agent,
    messages: &[Message],
    persist_file_contexts: bool,
    event_tx: Option<&crate::SessionEventEmitter>,
) -> MessageAppendResult {
    let (Some(memory), Some(session_id)) =
        (&agent.integrations.memory, &agent.conversation.session_id)
    else {
        return Ok(messages.len());
    };

    let records = if persist_file_contexts {
        agent
            .runtime
            .tools
            .tool_runtime
            .drain_file_context_records()
    } else {
        Vec::new()
    };
    if records.is_empty() && messages.is_empty() {
        return Ok(0);
    }

    let message_count = messages.len();
    let mut entries = Vec::with_capacity(message_count.saturating_add(records.len()));
    entries.extend(messages.iter().cloned().map(SessionAppendItem::Message));
    entries.extend(
        records
            .iter()
            .cloned()
            .map(session_file_context_record)
            .map(SessionAppendItem::FileContext),
    );

    match memory
        .append_entries(session_id, SessionAppendParent::Active, &entries)
        .await
    {
        Ok(outcome) => {
            emit_committed_messages(event_tx, &outcome.entry_ids, message_count);
            Ok(message_count)
        }
        Err(error) => {
            let appended_messages = error.appended_entries.min(message_count);
            emit_committed_messages(event_tx, &error.entry_ids, appended_messages);
            let suffix_start = error
                .appended_entries
                .saturating_sub(message_count)
                .min(records.len());
            agent
                .runtime
                .tools
                .tool_runtime
                .requeue_file_context_records(records[suffix_start..].to_vec());
            Err(MessageAppendFailure {
                appended_messages,
                source: error.source,
            })
        }
    }
}

// Only model-response appends supply an emitter. Tool-result batches must wait
// for their Finished events and must not project future terminal state early.
fn emit_committed_messages(
    event_tx: Option<&crate::SessionEventEmitter>,
    entry_ids: &[String],
    message_count: usize,
) {
    if let Some(event_tx) = event_tx {
        for entry_id in entry_ids.iter().take(message_count) {
            event_tx.emit(SessionEvent::Run(crate::RunEvent::MessageCommitted {
                entry_id: entry_id.clone(),
            }));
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
    let projection = memory.project_session(session_id, target).await?;
    restore_session_projection(agent, &projection).await?;
    Ok(())
}

pub(crate) async fn restore_session_projection(
    agent: &Agent,
    projection: &SessionProjectionSnapshot,
) -> Result<()> {
    *agent.conversation.cumulative_usage.lock() = projection.usage.clone();
    if let Some(selected) = projection.selected_mode {
        agent.remember_selected_mode(selected);
    } else {
        agent.set_mode(crate::SessionMode::Build);
        agent.clear_selected_mode();
    }
    agent.restore_plan_lifecycle(projection);

    let records = projection
        .file_context_records
        .iter()
        .cloned()
        .map(runtime_file_context_record);
    agent
        .runtime
        .tools
        .tool_runtime
        .restore_workspace_runtime_state(projection.workspace_runtime_state.clone());
    agent
        .runtime
        .tools
        .tool_runtime
        .restore_file_contexts(records);
    for path in agent
        .runtime
        .tools
        .tool_runtime
        .refresh_file_context_staleness()
    {
        agent.runtime.tools.tool_runtime.record_workspace_mutation(
            "external_change",
            [path.to_string_lossy().replace('\\', "/")],
        );
    }
    append_pending_file_contexts(agent).await?;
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
    use mimir_memory::{
        JsonlSessionStore, SessionCompaction, SessionCompactionTrigger, SessionEntry,
        SessionLeafTarget, SessionProjectionSnapshot, SessionTranscript,
    };
    use mimir_provider::{CompletionRequest, CompletionStream, Provider, ProviderCapabilities};
    use mimir_types::{Message, MimirError};

    #[tokio::test]
    async fn model_commit_boundary_precedes_usage_and_future_events() {
        for pending_tools in [false, true] {
            let memory = JsonlSessionStore::temporary();
            let agent = Agent::builder()
                .provider(NoopProvider)
                .memory(memory)
                .session_id("commit-order")
                .build()
                .unwrap();
            let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
            let _observer = agent.observation_broker().observe(
                crate::ObservationOwner::native("commit-test"),
                move |event| {
                    let tx = tx.clone();
                    async move {
                        tx.send(event.event).unwrap();
                        Ok(())
                    }
                },
            );
            let emitter = agent.event_emitter();
            let response = mimir_provider::CompletionResponse {
                message: Message::assistant("same text"),
                usage: mimir_types::Usage {
                    output_tokens: 7,
                    ..Default::default()
                },
                stop_reason: if pending_tools {
                    mimir_types::StopReason::ToolUse
                } else {
                    mimir_types::StopReason::EndTurn
                },
            };
            if pending_tools {
                super::super::context_events::record_pending_tool_model_turn(
                    &agent, &emitter, 1, &response,
                )
                .await
                .unwrap();
            } else {
                super::super::context_events::record_model_response(
                    &agent, &emitter, "noop", &response,
                )
                .await
                .unwrap();
            }
            let memory = agent.integrations.memory.as_ref().unwrap();
            // Advance the journal with identical text before the consumer drains it.
            let future = memory
                .append_entries(
                    "commit-order",
                    SessionAppendParent::Active,
                    &[SessionAppendItem::Message(response.message.clone())],
                )
                .await
                .unwrap();
            emitter.emit(SessionEvent::Run(crate::RunEvent::Status(
                "future notice".into(),
            )));
            agent.observation_broker().drain().await;
            let SessionEvent::Run(crate::RunEvent::MessageCommitted { entry_id }) =
                rx.try_recv().unwrap()
            else {
                panic!("commit must precede usage, turn completion, and future notices")
            };
            let transcript = memory.load_transcript("commit-order").await.unwrap();
            assert_eq!(entry_id, transcript.entries[0].id());
            assert_ne!(entry_id, future.entry_ids[0]);
            assert!(matches!(rx.try_recv().unwrap(), SessionEvent::Usage(_)));
            let mut remaining = Vec::new();
            while let Ok(event) = rx.try_recv() {
                remaining.push(event);
            }
            assert!(
                matches!(remaining.last(), Some(SessionEvent::Run(crate::RunEvent::Status(text))) if text == "future notice")
            );
            assert!(!remaining.iter().any(|event| matches!(
                event,
                SessionEvent::Run(crate::RunEvent::MessageCommitted { .. })
            )));
            assert_eq!(agent.usage().output_tokens, 7);
            assert_eq!(agent.conversation.messages.lock().len(), 1);
        }
    }

    #[tokio::test]
    async fn commit_boundary_uses_only_acknowledged_prefix_ids() {
        let agent = Agent::builder().provider(NoopProvider).build().unwrap();
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        let _observer = agent.observation_broker().observe(
            crate::ObservationOwner::native("prefix-test"),
            move |event| {
                let tx = tx.clone();
                async move {
                    tx.send(event.event).unwrap();
                    Ok(())
                }
            },
        );
        let emitter = agent.event_emitter();
        let outcome = mimir_memory::SessionAppendOutcome {
            entry_ids: vec!["actual-message-id".into(), "file-context-id".into()],
        };
        emit_committed_messages(Some(&emitter), &outcome.entry_ids, 1);
        emit_committed_messages(Some(&emitter), &[], 0);
        emit_committed_messages(None, &outcome.entry_ids, 2);
        // In-memory-only responses retain accounting but have no durable boundary.
        assert_eq!(
            append_messages_with_outcome(&agent, vec![Message::assistant("private")], &emitter)
                .await
                .unwrap(),
            1
        );
        emitter.emit(SessionEvent::Run(crate::RunEvent::Error(
            "later failure".into(),
        )));
        agent.observation_broker().drain().await;
        assert!(
            matches!(rx.try_recv().unwrap(), SessionEvent::Run(crate::RunEvent::MessageCommitted { entry_id }) if entry_id == outcome.entry_ids[0])
        );
        assert!(matches!(
            rx.try_recv().unwrap(),
            SessionEvent::Run(crate::RunEvent::Error(_))
        ));
        assert!(rx.try_recv().is_err());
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

        async fn complete(&self, _: CompletionRequest) -> mimir_types::Result<CompletionStream> {
            Err(MimirError::Provider("noop provider should not run".into()))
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
    async fn projection_without_mode_selection_resets_runtime_mode() {
        let memory = JsonlSessionStore::temporary();
        memory
            .checkpoint("session-a", &[Message::user("hello")], &[])
            .await
            .expect("history should persist");
        let agent = Agent::builder()
            .provider(NoopProvider)
            .memory(memory)
            .session_id("session-a")
            .build()
            .expect("agent should build");
        agent.set_mode(crate::SessionMode::Plan);
        assert_eq!(agent.mode(), crate::SessionMode::Plan);

        restore_persisted_mode_selection(&agent)
            .await
            .expect("projection should restore");

        assert_eq!(agent.mode(), crate::SessionMode::Build);
    }

    #[test]
    fn compacted_rebuild_uses_raw_prefix_plus_later_file_context_entries() {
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
                        trigger: SessionCompactionTrigger::Automatic,
                        source_revision: mimir_memory::SessionRevision::new(
                            2,
                            mimir_memory::SessionRevisionLeaf::entry("kept"),
                        ),
                        source_boundary: "old-context".to_string(),
                        usage: mimir_types::Usage::default(),
                        messages: vec![Message::user("summary")],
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

        let projection = SessionProjectionSnapshot::from_transcript(
            "session-a",
            0,
            &transcript,
            &SessionLeafTarget::Entry("later-context".to_string()),
        )
        .expect("file context should rebuild from projection");

        assert_eq!(
            projection
                .file_context_records
                .iter()
                .map(|record| (record.path.as_str(), record.source))
                .collect::<Vec<_>>(),
            vec![
                ("old.rs", SessionFileContextSource::ReadTool),
                ("later.rs", SessionFileContextSource::UserEdited),
            ]
        );

        assert_eq!(projection.workspace_runtime_state.revision, 1);
        assert_eq!(projection.workspace_runtime_state.mutations.len(), 1);
        assert_eq!(
            projection.workspace_runtime_state.mutations[0].tool_name,
            "external_change"
        );
        assert_eq!(
            projection.workspace_runtime_state.mutations[0].paths,
            ["later.rs"]
        );
    }

    #[test]
    fn compaction_projection_rehydrates_workspace_runtime_state() {
        let runtime = mimir_tools::ToolRuntimeState::new();
        runtime.record_workspace_mutation("edit_file", ["src/lib.rs".to_string()]);
        runtime.record_validation("cargo test -p demo", true);
        let expected = runtime.workspace_runtime_state();
        let mut details = serde_json::Value::Null;
        expected.write_to_details(&mut details);
        let transcript = SessionTranscript {
            header: None,
            entries: vec![
                SessionEntry::new_message(
                    "root".to_string(),
                    None,
                    "2026-06-24T12:00:00.000Z".to_string(),
                    Message::user("change it"),
                ),
                SessionEntry::new_message(
                    "result".to_string(),
                    Some("root".to_string()),
                    "2026-06-24T12:00:01.000Z".to_string(),
                    Message::tool_result_with_details(
                        "edit-1",
                        "edit_file",
                        mimir_types::ToolResultContent::Text("changed".to_string()),
                        false,
                        details,
                    ),
                ),
                SessionEntry::new_compaction(
                    "compact".to_string(),
                    Some("result".to_string()),
                    "2026-06-24T12:00:02.000Z".to_string(),
                    SessionCompaction {
                        trigger: SessionCompactionTrigger::Automatic,
                        source_revision: mimir_memory::SessionRevision::new(
                            2,
                            mimir_memory::SessionRevisionLeaf::entry("result"),
                        ),
                        source_boundary: "root".to_string(),
                        usage: mimir_types::Usage::default(),
                        messages: vec![Message::user("summary")],
                    },
                ),
            ],
            path: None,
        };
        let projection = SessionProjectionSnapshot::from_transcript(
            "session-a",
            0,
            &transcript,
            &SessionLeafTarget::Entry("compact".to_string()),
        )
        .expect("compacted projection should build");

        assert_eq!(projection.workspace_runtime_state, expected);
        let agent = Agent::builder()
            .provider(NoopProvider)
            .build()
            .expect("agent should build");
        agent.restore_session_projection(&projection);
        assert_eq!(
            agent.runtime.tools.tool_runtime.workspace_runtime_state(),
            expected
        );
    }

    #[tokio::test]
    async fn jsonl_session_reload_restores_workspace_runtime_state() {
        let runtime = mimir_tools::ToolRuntimeState::new();
        runtime.record_workspace_mutation("write_file", ["src/new.rs".to_string()]);
        runtime.record_validation("cargo test -p demo", false);
        let expected = runtime.workspace_runtime_state();
        let mut details = serde_json::Value::Null;
        expected.write_to_details(&mut details);
        let messages = vec![
            Message::user("create it"),
            Message::assistant_blocks(vec![mimir_types::ContentBlock::ToolCall {
                invocation: None,
                id: "create-1".to_string(),
                name: "write_file".to_string(),
                arguments: serde_json::json!({"path": "src/new.rs"}),
                provider_data: serde_json::Value::Null,
                provider_metadata: mimir_types::ProviderMetadata::default(),
            }]),
            Message::tool_result_with_details(
                "create-1",
                "write_file",
                mimir_types::ToolResultContent::Text("created".to_string()),
                false,
                details,
            ),
            Message::assistant("done"),
        ];
        let memory = JsonlSessionStore::temporary();
        memory
            .checkpoint("session-runtime", &messages, &[])
            .await
            .expect("workspace state should persist in session details");
        let agent = Agent::builder()
            .provider(NoopProvider)
            .memory(memory)
            .session_id("session-runtime")
            .build()
            .expect("agent should build");

        load_session_history_silent(&agent)
            .await
            .expect("session should reload");

        assert_eq!(
            agent.runtime.tools.tool_runtime.workspace_runtime_state(),
            expected
        );
    }
}
