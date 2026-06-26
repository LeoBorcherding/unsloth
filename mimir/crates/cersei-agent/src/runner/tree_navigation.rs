use cersei_memory::{SessionBranchSummary, SessionLeafTarget};
use cersei_types::{CerseiError, Message, Result, StopReason, Usage};
use tokio::sync::mpsc;

use crate::{
    Agent, AgentOutput, TreeNavigationRequest, TreeSummaryMode, compact, conversation,
    events::{AgentControl, RunEvent, SessionEvent},
};

use super::{
    cancel::{self, ActiveRunGuard},
    history,
};

// Large enough to preserve useful abandoned branch detail without sending an
// unbounded transcript to the summary model.
const BRANCH_SUMMARY_INPUT_CHAR_BUDGET: usize = 80_000;
// Branch summaries are navigational context, so they should stay compact even
// when the active model allows very large responses.
const BRANCH_SUMMARY_MAX_TOKENS: u32 = 4_096;

pub(crate) async fn navigate_tree_streaming(
    agent: &Agent,
    event_tx: mpsc::Sender<SessionEvent>,
    mut control_rx: mpsc::Receiver<AgentControl>,
    request: TreeNavigationRequest,
) -> Result<AgentOutput> {
    let run_cancel = cancel::install_active_run_cancel(agent)?;
    let _active_run = ActiveRunGuard::new(agent);
    cancel::handle_control_messages(&mut control_rx, &run_cancel)?;
    if agent.runtime.cancel_token.is_cancelled() {
        return Err(CerseiError::Cancelled);
    }

    let (Some(memory), Some(session_id)) =
        (&agent.integrations.memory, &agent.conversation.session_id)
    else {
        return Err(CerseiError::Config(
            "Tree navigation requires ordered session memory".to_string(),
        ));
    };
    if !memory.supports_ordered_transcripts() {
        return Err(CerseiError::Config(
            "Tree navigation requires ordered session transcripts".to_string(),
        ));
    }

    let transcript = memory.load_transcript(session_id).await?;
    transcript.active_path_entries(&request.target)?;

    let from_target = match request.from.clone() {
        Some(target) => target,
        None => memory.active_leaf_target(session_id).await?,
    };
    let from_leaf_id = from_target.resolved_entry_id(&transcript);

    match request.summary {
        TreeSummaryMode::None => {
            set_projection_without_summary(agent, session_id, &request.target).await?;
        }
        TreeSummaryMode::Summarize {
            custom_instructions,
        } => {
            navigate_with_summary(SummaryNavigation {
                agent,
                event_tx: &event_tx,
                control_rx: &mut control_rx,
                run_cancel: &run_cancel,
                session_id,
                transcript: &transcript,
                target: request.target.clone(),
                from_leaf_id,
                custom_instructions,
            })
            .await?;
        }
    }

    Ok(empty_output())
}

struct SummaryNavigation<'a> {
    agent: &'a Agent,
    event_tx: &'a mpsc::Sender<SessionEvent>,
    control_rx: &'a mut mpsc::Receiver<AgentControl>,
    run_cancel: &'a tokio_util::sync::CancellationToken,
    session_id: &'a str,
    transcript: &'a cersei_memory::SessionTranscript,
    target: SessionLeafTarget,
    from_leaf_id: Option<String>,
    custom_instructions: Option<String>,
}

async fn navigate_with_summary(input: SummaryNavigation<'_>) -> Result<()> {
    let SummaryNavigation {
        agent,
        event_tx,
        control_rx,
        run_cancel,
        session_id,
        transcript,
        target,
        from_leaf_id,
        custom_instructions,
    } = input;

    let (Some(memory), Some(from_leaf_id)) = (&agent.integrations.memory, from_leaf_id.as_deref())
    else {
        return set_projection_without_summary(agent, session_id, &target).await;
    };
    let target_leaf_id = target.resolved_entry_id(transcript);
    if Some(from_leaf_id) == target_leaf_id.as_deref() {
        return set_projection_without_summary(agent, session_id, &target).await;
    }

    let abandoned = transcript.abandoned_branch_messages(from_leaf_id, &target)?;
    if abandoned.is_empty() {
        return set_projection_without_summary(agent, session_id, &target).await;
    }

    emit_status(event_tx, "Summarizing branch").await;
    let model = agent.model.model.as_deref().unwrap_or("default");
    let max_tokens = agent.model.max_tokens.min(BRANCH_SUMMARY_MAX_TOKENS);
    let result = compact::summarize_branch(
        agent.provider.as_ref(),
        &abandoned,
        model,
        BRANCH_SUMMARY_INPUT_CHAR_BUDGET,
        max_tokens,
        custom_instructions.as_deref(),
    )
    .await?;

    cancel::handle_control_messages(control_rx, run_cancel)?;
    if run_cancel.is_cancelled() || agent.runtime.cancel_token.is_cancelled() {
        return Err(CerseiError::Cancelled);
    }
    if result.summary.trim().is_empty() {
        return set_projection_without_summary(agent, session_id, &target).await;
    }

    let branch_summary = SessionBranchSummary {
        summary: format_branch_summary(&result),
        source_leaf_id: from_leaf_id.to_string(),
        target_leaf_id,
        message_count: result.message_count,
        custom_prompt: custom_instructions,
    };
    memory
        .append_branch_summary(session_id, branch_summary, target.clone())
        .await?;
    let messages = memory.load(session_id).await?;
    replace_agent_messages(agent, &messages);
    history::restore_persisted_mode_selection(agent).await?;
    emit_status(event_tx, "Tree branch selected").await;
    Ok(())
}

async fn set_projection_without_summary(
    agent: &Agent,
    session_id: &str,
    target: &SessionLeafTarget,
) -> Result<()> {
    let Some(memory) = &agent.integrations.memory else {
        return Ok(());
    };
    memory
        .set_active_leaf_target(session_id, target.clone())
        .await?;
    let messages = memory.load(session_id).await?;
    replace_agent_messages(agent, &messages);
    history::restore_persisted_mode_selection(agent).await?;
    Ok(())
}

fn replace_agent_messages(agent: &Agent, messages: &[Message]) {
    *agent.conversation.messages.lock() = messages.to_vec();
    *agent.conversation.cumulative_usage.lock() =
        conversation::persisted_usage_from_messages(messages);
    agent.restore_status_state(messages);
}

fn format_branch_summary(result: &compact::BranchSummaryResult) -> String {
    let mut summary = String::from("[BRANCH_SUMMARY]\n");
    summary.push_str(
        "The user left another branch of this session. Treat this as context from that abandoned \
         branch, not as a new request.\n\n",
    );
    summary.push_str(result.summary.trim());
    if let Some(file_ledger) = result.file_ledger.as_deref() {
        summary.push_str("\n\nRecorded file operations from the abandoned branch:\n");
        summary.push_str(file_ledger);
    }
    summary.push_str("\n\nAbandoned branch input estimate: ");
    summary.push_str(&result.token_estimate.to_string());
    summary.push_str(" tokens.");
    summary
}

async fn emit_status(event_tx: &mpsc::Sender<SessionEvent>, status: &'static str) {
    let _ = event_tx
        .send(SessionEvent::Run(RunEvent::Status(status.to_string())))
        .await;
}

fn empty_output() -> AgentOutput {
    AgentOutput {
        message: Message::assistant(""),
        usage: Usage::default(),
        stop_reason: StopReason::EndTurn,
        turns: 0,
        tool_calls: Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use async_trait::async_trait;
    use cersei_memory::{InMemory, Memory, SessionLeafTarget};
    use cersei_provider::{CompletionRequest, CompletionStream, Provider, ProviderCapabilities};
    use cersei_types::{StopReason, StreamEvent as ProviderStreamEvent};
    use std::sync::{Arc, Mutex};
    use tokio::sync::Notify;

    #[derive(Clone)]
    struct SummaryProvider {
        summary: String,
        requests: Arc<Mutex<Vec<String>>>,
        release: Option<Arc<Notify>>,
    }

    impl SummaryProvider {
        fn new(summary: &str) -> Self {
            Self {
                summary: summary.to_string(),
                requests: Arc::new(Mutex::new(Vec::new())),
                release: None,
            }
        }

        fn delayed(summary: &str, release: Arc<Notify>) -> Self {
            Self {
                release: Some(release),
                ..Self::new(summary)
            }
        }

        fn requests(&self) -> Vec<String> {
            self.requests
                .lock()
                .expect("request capture mutex should not be poisoned")
                .clone()
        }
    }

    #[async_trait]
    impl Provider for SummaryProvider {
        fn name(&self) -> &'static str {
            "tree-summary"
        }

        fn context_window(&self, _: &str) -> u64 {
            10_000
        }

        fn capabilities(&self, _: &str) -> ProviderCapabilities {
            ProviderCapabilities::default()
        }

        async fn complete(&self, request: CompletionRequest) -> Result<CompletionStream> {
            self.requests
                .lock()
                .expect("request capture mutex should not be poisoned")
                .push(request.messages[0].display_text());
            Ok(summary_stream(self.summary.clone(), self.release.clone()))
        }
    }

    fn summary_stream(summary: String, release: Option<Arc<Notify>>) -> CompletionStream {
        let (tx, rx) = tokio::sync::mpsc::channel(16);
        tokio::spawn(async move {
            if let Some(release) = release {
                release.notified().await;
            }
            let _ = tx
                .send(ProviderStreamEvent::MessageStart {
                    id: "summary-message".to_string(),
                    model: "tree-summary".to_string(),
                })
                .await;
            let _ = tx
                .send(ProviderStreamEvent::ContentBlockStart {
                    index: 0,
                    block_type: "text".to_string(),
                    id: None,
                    name: None,
                    provider_data: serde_json::Value::Null,
                })
                .await;
            let _ = tx
                .send(ProviderStreamEvent::TextDelta {
                    index: 0,
                    text: summary,
                })
                .await;
            let _ = tx
                .send(ProviderStreamEvent::ContentBlockStop { index: 0 })
                .await;
            let _ = tx
                .send(ProviderStreamEvent::MessageDelta {
                    stop_reason: Some(StopReason::EndTurn),
                    usage: Some(Usage::default()),
                })
                .await;
            let _ = tx.send(ProviderStreamEvent::MessageStop).await;
        });
        CompletionStream::new(rx)
    }

    async fn collect_stream(mut stream: crate::AgentStream) -> Vec<SessionEvent> {
        let mut events = Vec::new();
        while let Some(event) = stream.next().await {
            let done = matches!(
                event,
                SessionEvent::Run(RunEvent::Complete(_) | RunEvent::Error(_))
            );
            events.push(event);
            if done {
                break;
            }
        }
        events
    }

    fn complete_succeeded(events: &[SessionEvent]) -> bool {
        events
            .iter()
            .any(|event| matches!(event, SessionEvent::Run(RunEvent::Complete(_))))
    }

    fn complete_failed_cancelled(events: &[SessionEvent]) -> bool {
        events.iter().any(|event| {
            matches!(
                event,
                SessionEvent::Run(RunEvent::Error(message)) if message == "Cancelled"
            )
        })
    }

    fn build_agent(memory: InMemory, provider: SummaryProvider) -> Arc<Agent> {
        Arc::new(
            Agent::builder()
                .provider(provider)
                .memory(memory)
                .session_id("tree-session")
                .model("tree-model")
                .auto_compact(false)
                .build_sync()
                .expect("agent should build"),
        )
    }

    async fn store_linear_session(memory: &InMemory) -> (String, String) {
        memory
            .store(
                "tree-session",
                &[
                    Message::user("root prompt"),
                    Message::assistant("root answer"),
                    Message::user("branch prompt"),
                    Message::assistant("branch answer"),
                ],
            )
            .await
            .unwrap();
        let transcript = memory.load_transcript("tree-session").await.unwrap();
        (
            transcript.entries[0].id().to_string(),
            transcript.default_leaf_id().unwrap(),
        )
    }

    #[tokio::test]
    async fn no_summary_navigation_sets_active_leaf_and_reloads_projection() {
        let memory = InMemory::new();
        let (root_id, source_leaf_id) = store_linear_session(&memory).await;
        let agent = build_agent(memory.clone(), SummaryProvider::new("unused"));
        agent.runtime.tool_runtime.restore_file_contexts(
            "tree-session",
            [cersei_tools::FileContextRecord {
                path: "abandoned.rs".into(),
                content_fingerprint: "old-hash".to_string(),
                source: cersei_tools::FileContextSource::ReadTool,
                observed_at: "2026-06-26T00:00:00.000Z".to_string(),
                requires_reread: false,
            }],
        );

        let events = collect_stream(agent.navigate_tree_stream(TreeNavigationRequest {
            target: SessionLeafTarget::Entry(root_id.clone()),
            from: Some(SessionLeafTarget::Entry(source_leaf_id)),
            summary: TreeSummaryMode::None,
        }))
        .await;

        assert!(complete_succeeded(&events));
        assert_eq!(
            memory.active_leaf_target("tree-session").await.unwrap(),
            SessionLeafTarget::Entry(root_id)
        );
        let loaded = memory.load("tree-session").await.unwrap();
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].display_text(), "root prompt");
        assert_eq!(agent.messages(), loaded);
        assert!(
            agent
                .runtime
                .tool_runtime
                .file_context_snapshot("tree-session")
                .is_empty()
        );
    }

    #[tokio::test]
    async fn summarize_navigation_appends_branch_summary_with_custom_prompt() {
        let memory = InMemory::new();
        let (root_id, source_leaf_id) = store_linear_session(&memory).await;
        let provider = SummaryProvider::new("branch facts from model");
        let agent = build_agent(memory.clone(), provider.clone());

        let events = collect_stream(agent.navigate_tree_stream(TreeNavigationRequest {
            target: SessionLeafTarget::Entry(root_id.clone()),
            from: Some(SessionLeafTarget::Entry(source_leaf_id.clone())),
            summary: TreeSummaryMode::Summarize {
                custom_instructions: Some("focus on file changes".to_string()),
            },
        }))
        .await;

        assert!(complete_succeeded(&events));
        let transcript = memory.load_transcript("tree-session").await.unwrap();
        assert!(
            transcript
                .entries
                .iter()
                .all(|entry| entry.compaction().is_none())
        );
        let summary = transcript
            .entries
            .iter()
            .find_map(cersei_memory::SessionEntry::branch_summary)
            .expect("branch summary should be appended");
        assert!(summary.summary.contains("[BRANCH_SUMMARY]"));
        assert!(summary.summary.contains("branch facts from model"));
        assert_eq!(summary.source_leaf_id, source_leaf_id);
        assert_eq!(summary.target_leaf_id, Some(root_id.as_str()));
        assert_eq!(summary.message_count, 3);
        assert_eq!(summary.custom_prompt, Some("focus on file changes"));
        assert!(
            provider
                .requests()
                .iter()
                .any(|request| request.contains("focus on file changes"))
        );
        assert_eq!(agent.messages().len(), 2);
    }

    #[tokio::test]
    async fn cancelled_summary_navigation_leaves_transcript_unchanged() {
        let memory = InMemory::new();
        let (root_id, source_leaf_id) = store_linear_session(&memory).await;
        let before = memory.load_transcript("tree-session").await.unwrap();
        let release = Arc::new(Notify::new());
        let agent = build_agent(
            memory.clone(),
            SummaryProvider::delayed("late summary", Arc::clone(&release)),
        );
        let mut stream = agent.navigate_tree_stream(TreeNavigationRequest {
            target: SessionLeafTarget::Entry(root_id),
            from: Some(SessionLeafTarget::Entry(source_leaf_id)),
            summary: TreeSummaryMode::Summarize {
                custom_instructions: None,
            },
        });

        let first = stream
            .next()
            .await
            .expect("summarization should emit status before provider work");
        assert!(matches!(
            first,
            SessionEvent::Run(RunEvent::Status(ref status)) if status == "Summarizing branch"
        ));
        stream.cancel();
        release.notify_one();
        let mut events = vec![first];
        events.extend(collect_stream(stream).await);

        assert!(complete_failed_cancelled(&events));
        let after = memory.load_transcript("tree-session").await.unwrap();
        assert_eq!(after.entries.len(), before.entries.len());
        assert!(
            after
                .entries
                .iter()
                .all(|entry| entry.branch_summary().is_none())
        );
    }
}
