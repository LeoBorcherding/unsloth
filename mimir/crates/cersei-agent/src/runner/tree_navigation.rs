use cersei_memory::{SessionBranchSummary, SessionLeafTarget, SessionProjectionSnapshot};
use cersei_types::{CerseiError, Result};
use std::sync::Arc;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use crate::{
    Agent, TreeNavigationRequest, TreeSummaryMode, branch_summary,
    events::{AgentControl, RunEvent, SessionEvent, TreeNavigationOutcome},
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

#[expect(
    clippy::too_many_lines,
    reason = "tree navigation keeps cancellation gates adjacent to branch state changes"
)]
pub(crate) async fn navigate_tree_streaming(
    agent: &Agent,
    event_tx: mpsc::Sender<SessionEvent>,
    mut control_rx: mpsc::Receiver<AgentControl>,
    graceful_cancel: CancellationToken,
    request: TreeNavigationRequest,
) -> Result<TreeNavigationOutcome> {
    let run_cancel = cancel::install_active_run_cancel(agent)?;
    let _active_run = ActiveRunGuard::new(agent);
    match poll_navigation_cancellation(agent, &mut control_rx, &run_cancel, &graceful_cancel) {
        Some(cancel::CancellationKind::Graceful) => return Ok(TreeNavigationOutcome::Cancelled),
        Some(cancel::CancellationKind::Hard) => return Err(CerseiError::Cancelled),
        None => {}
    }

    let (Some(memory), Some(session_id)) =
        (&agent.integrations.memory, &agent.conversation.session_id)
    else {
        return Err(CerseiError::Config(
            "Tree navigation requires an ordered session store".to_string(),
        ));
    };

    let from_target = if let Some(target) = request.from.clone() {
        target
    } else {
        tokio::select! {
            result = memory.active_leaf_target(session_id) => result?,
            () = graceful_cancel.cancelled() => {
                if cancel::hard_cancelled(agent, &run_cancel) {
                    return Err(CerseiError::Cancelled);
                }
                return Ok(TreeNavigationOutcome::Cancelled);
            }
            () = agent.runtime.cancel_token.cancelled() => return Err(CerseiError::Cancelled),
            () = run_cancel.cancelled() => return Err(CerseiError::Cancelled),
        }
    };
    let projection = tokio::select! {
        result = memory.project_session(session_id, from_target.clone()) => result?,
        () = graceful_cancel.cancelled() => {
            if cancel::hard_cancelled(agent, &run_cancel) {
                return Err(CerseiError::Cancelled);
            }
            return Ok(TreeNavigationOutcome::Cancelled);
        }
        () = agent.runtime.cancel_token.cancelled() => return Err(CerseiError::Cancelled),
        () = run_cancel.cancelled() => return Err(CerseiError::Cancelled),
    };
    let selection = tokio::select! {
        result = memory.resolve_session_selection(session_id, &request.selected_entry_id) => result?,
        () = graceful_cancel.cancelled() => {
            if cancel::hard_cancelled(agent, &run_cancel) {
                return Err(CerseiError::Cancelled);
            }
            return Ok(TreeNavigationOutcome::Cancelled);
        }
        () = agent.runtime.cancel_token.cancelled() => return Err(CerseiError::Cancelled),
        () = run_cancel.cancelled() => return Err(CerseiError::Cancelled),
    };
    let target = selection.target_leaf;
    let editor_text = selection.editor_text;
    match poll_navigation_cancellation(agent, &mut control_rx, &run_cancel, &graceful_cancel) {
        Some(cancel::CancellationKind::Graceful) => return Ok(TreeNavigationOutcome::Cancelled),
        Some(cancel::CancellationKind::Hard) => return Err(CerseiError::Cancelled),
        None => {}
    }

    let from_leaf_id = match &projection.active_leaf {
        SessionLeafTarget::Entry(id) => Some(id.clone()),
        SessionLeafTarget::Default | SessionLeafTarget::Root => None,
    };

    let projection = match request.summary {
        TreeSummaryMode::None => {
            let result = set_projection_without_summary(
                agent,
                session_id,
                &target,
                &run_cancel,
                &graceful_cancel,
            )
            .await;
            match result {
                Ok(projection) => projection,
                Err(CerseiError::Cancelled)
                    if graceful_cancel.is_cancelled()
                        && !cancel::hard_cancelled(agent, &run_cancel) =>
                {
                    return Ok(TreeNavigationOutcome::Cancelled);
                }
                Err(error) => return Err(error),
            }
        }
        TreeSummaryMode::Summarize {
            custom_instructions,
        } => {
            let result = navigate_with_summary(SummaryNavigation {
                agent,
                event_tx: &event_tx,
                control_rx: &mut control_rx,
                run_cancel: &run_cancel,
                graceful_cancel: &graceful_cancel,
                session_id,
                target,
                from_leaf_id,
                custom_instructions,
            })
            .await;
            match result {
                Ok(projection) => projection,
                Err(CerseiError::Cancelled)
                    if graceful_cancel.is_cancelled()
                        && !cancel::hard_cancelled(agent, &run_cancel) =>
                {
                    return Ok(TreeNavigationOutcome::Cancelled);
                }
                Err(error) => return Err(error),
            }
        }
    };

    Ok(TreeNavigationOutcome::Succeeded {
        projection,
        editor_text,
    })
}

struct SummaryNavigation<'a> {
    agent: &'a Agent,
    event_tx: &'a mpsc::Sender<SessionEvent>,
    control_rx: &'a mut mpsc::Receiver<AgentControl>,
    run_cancel: &'a tokio_util::sync::CancellationToken,
    graceful_cancel: &'a CancellationToken,
    session_id: &'a str,
    target: SessionLeafTarget,
    from_leaf_id: Option<String>,
    custom_instructions: Option<String>,
}

async fn navigate_with_summary(
    input: SummaryNavigation<'_>,
) -> Result<Arc<SessionProjectionSnapshot>> {
    let SummaryNavigation {
        agent,
        event_tx,
        control_rx,
        run_cancel,
        graceful_cancel,
        session_id,
        target,
        from_leaf_id,
        custom_instructions,
    } = input;

    let (Some(memory), Some(from_leaf_id)) = (&agent.integrations.memory, from_leaf_id.as_deref())
    else {
        return set_projection_without_summary(
            agent,
            session_id,
            &target,
            run_cancel,
            graceful_cancel,
        )
        .await;
    };
    let target_leaf_id = match &target {
        SessionLeafTarget::Entry(id) => Some(id.clone()),
        SessionLeafTarget::Default | SessionLeafTarget::Root => None,
    };
    if Some(from_leaf_id) == target_leaf_id.as_deref() {
        return set_projection_without_summary(
            agent,
            session_id,
            &target,
            run_cancel,
            graceful_cancel,
        )
        .await;
    }

    let abandoned = memory
        .abandoned_branch_messages(session_id, from_leaf_id, target.clone())
        .await?;
    if abandoned.is_empty() {
        return set_projection_without_summary(
            agent,
            session_id,
            &target,
            run_cancel,
            graceful_cancel,
        )
        .await;
    }

    emit_status(event_tx, "Summarizing branch");
    let result = tokio::select! {
        result = branch_summary::summarize_branch(
            &agent.runtime.summary,
            &abandoned,
            BRANCH_SUMMARY_INPUT_CHAR_BUDGET,
            BRANCH_SUMMARY_MAX_TOKENS,
            custom_instructions.as_deref(),
        ) => result?,
        () = graceful_cancel.cancelled() => return Err(CerseiError::Cancelled),
        () = agent.runtime.cancel_token.cancelled() => return Err(CerseiError::Cancelled),
        () = run_cancel.cancelled() => return Err(CerseiError::Cancelled),
    };

    cancel::handle_control_messages(control_rx, run_cancel, graceful_cancel)?;
    if cancel::hard_cancelled(agent, run_cancel) {
        return Err(CerseiError::Cancelled);
    }
    if result.summary.trim().is_empty() {
        return set_projection_without_summary(
            agent,
            session_id,
            &target,
            run_cancel,
            graceful_cancel,
        )
        .await;
    }

    let branch_summary = SessionBranchSummary {
        summary: format_branch_summary(&result),
        source_leaf_id: from_leaf_id.to_string(),
        target_leaf_id,
        message_count: result.message_count,
        custom_prompt: custom_instructions,
    };
    let projection = tokio::select! {
        result = memory.move_active_leaf(
            session_id,
            target,
            Some(branch_summary),
        ) => result?.projection,
        () = graceful_cancel.cancelled() => return Err(CerseiError::Cancelled),
        () = agent.runtime.cancel_token.cancelled() => return Err(CerseiError::Cancelled),
        () = run_cancel.cancelled() => return Err(CerseiError::Cancelled),
    };
    replace_agent_projection(agent, &projection).await?;
    emit_status(event_tx, "Tree branch selected");
    Ok(projection)
}

async fn set_projection_without_summary(
    agent: &Agent,
    session_id: &str,
    target: &SessionLeafTarget,
    run_cancel: &CancellationToken,
    graceful_cancel: &CancellationToken,
) -> Result<Arc<SessionProjectionSnapshot>> {
    let Some(memory) = &agent.integrations.memory else {
        return Err(CerseiError::Config(
            "Tree navigation requires an ordered session store".to_string(),
        ));
    };
    if cancel::hard_cancelled(agent, run_cancel) || graceful_cancel.is_cancelled() {
        return Err(CerseiError::Cancelled);
    }
    let projection = tokio::select! {
        result = memory.move_active_leaf(session_id, target.clone(), None) => result?.projection,
        () = agent.runtime.cancel_token.cancelled() => return Err(CerseiError::Cancelled),
        () = run_cancel.cancelled() => return Err(CerseiError::Cancelled),
        () = graceful_cancel.cancelled() => return Err(CerseiError::Cancelled),
    };
    replace_agent_projection(agent, &projection).await?;
    Ok(projection)
}

fn poll_navigation_cancellation(
    agent: &Agent,
    control_rx: &mut mpsc::Receiver<AgentControl>,
    run_cancel: &CancellationToken,
    graceful_cancel: &CancellationToken,
) -> Option<cancel::CancellationKind> {
    if cancel::hard_cancelled(agent, run_cancel) {
        return Some(cancel::CancellationKind::Hard);
    }
    let cancellation = cancel::poll_cancellation(control_rx, run_cancel, graceful_cancel);
    if cancel::hard_cancelled(agent, run_cancel) {
        Some(cancel::CancellationKind::Hard)
    } else {
        cancellation
    }
}

async fn replace_agent_projection(
    agent: &Agent,
    projection: &SessionProjectionSnapshot,
) -> Result<()> {
    agent.restore_session_projection(projection);
    history::restore_session_projection(agent, projection).await
}

fn format_branch_summary(result: &branch_summary::BranchSummaryResult) -> String {
    let mut summary = String::from("[BRANCH_SUMMARY]\n");
    summary.push_str(
        "The user left another branch of this session. Treat this as context from that abandoned \
         branch, not as a new request.\n\n",
    );
    summary.push_str(result.summary.trim());
    let file_operations = result.file_operations.render();
    if !file_operations.trim().is_empty() {
        summary.push_str("\n\nRecorded file operations from the abandoned branch:\n");
        summary.push_str(&file_operations);
    }
    summary.push_str("\n\nAbandoned branch input estimate: ");
    summary.push_str(&result.token_estimate.to_string());
    summary.push_str(" tokens.");
    summary
}

fn emit_status(event_tx: &mpsc::Sender<SessionEvent>, status: &'static str) {
    let _ = event_tx.try_send(SessionEvent::Run(RunEvent::Status(status.to_string())));
}

#[cfg(test)]
mod tests {
    use super::*;
    use async_trait::async_trait;
    use cersei_memory::{JsonlSessionStore, SessionLeafTarget};
    use cersei_provider::{CompletionRequest, CompletionStream, Provider, ProviderCapabilities};
    use cersei_types::{Message, StopReason, StreamEvent as ProviderStreamEvent, Usage};
    use std::sync::{Arc, Mutex};
    use tokio::sync::Notify;

    #[test]
    fn navigation_status_does_not_block_on_a_full_event_queue() {
        let (event_tx, mut event_rx) = mpsc::channel(1);
        event_tx
            .try_send(SessionEvent::Run(RunEvent::Status("queued".to_string())))
            .expect("event queue should fill");

        emit_status(&event_tx, "Tree branch selected");

        assert!(matches!(
            event_rx.try_recv(),
            Ok(SessionEvent::Run(RunEvent::Status(status))) if status == "queued"
        ));
        assert!(event_rx.try_recv().is_err());
    }

    #[derive(Clone)]
    struct SummaryProvider {
        summary: String,
        requests: Arc<Mutex<Vec<String>>>,
        models: Arc<Mutex<Vec<String>>>,
        release: Option<Arc<Notify>>,
    }

    impl SummaryProvider {
        fn new(summary: &str) -> Self {
            Self {
                summary: summary.to_string(),
                requests: Arc::new(Mutex::new(Vec::new())),
                models: Arc::new(Mutex::new(Vec::new())),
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
            self.models
                .lock()
                .expect("model capture mutex should not be poisoned")
                .push(request.model.clone());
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
                SessionEvent::Tree(crate::TreeEvent::NavigationFinished(_))
                    | SessionEvent::Run(RunEvent::Error(_))
            );
            events.push(event);
            if done {
                break;
            }
        }
        events
    }

    fn complete_succeeded(events: &[SessionEvent]) -> bool {
        events.iter().any(|event| {
            matches!(
                event,
                SessionEvent::Tree(crate::TreeEvent::NavigationFinished(
                    TreeNavigationOutcome::Succeeded { .. }
                ))
            )
        })
    }

    fn complete_cancelled(events: &[SessionEvent]) -> bool {
        events.iter().any(|event| {
            matches!(
                event,
                SessionEvent::Tree(crate::TreeEvent::NavigationFinished(
                    TreeNavigationOutcome::Cancelled
                ))
            )
        })
    }

    fn failed_cancelled(events: &[SessionEvent]) -> bool {
        events.iter().any(|event| {
            matches!(
                event,
                SessionEvent::Tree(crate::TreeEvent::NavigationFinished(
                    TreeNavigationOutcome::Failed(message)
                )) if message == "Cancelled"
            )
        })
    }

    fn build_agent(memory: JsonlSessionStore, provider: SummaryProvider) -> Arc<Agent> {
        Arc::new(
            Agent::builder()
                .provider(provider)
                .memory(memory)
                .session_id("tree-session")
                .model("tree-model")
                .build()
                .expect("agent should build"),
        )
    }

    fn build_agent_with_summary(
        memory: JsonlSessionStore,
        main: SummaryProvider,
        summary: SummaryProvider,
    ) -> Arc<Agent> {
        Arc::new(
            Agent::builder()
                .provider(main)
                .shared_summary_provider(
                    Arc::new(summary),
                    "summary-provider",
                    "summary-model",
                    None,
                    cersei_provider::ProviderOptions::default(),
                )
                .memory(memory)
                .session_id("tree-session")
                .model("tree-model")
                .build()
                .expect("agent should build"),
        )
    }

    #[tokio::test]
    async fn immediate_cancelled_navigation_completes_cancelled() {
        let agent = build_agent(
            JsonlSessionStore::temporary(),
            SummaryProvider::new("unused"),
        );
        let (event_tx, _event_rx) = tokio::sync::mpsc::channel(8);
        let (_control_tx, control_rx) = tokio::sync::mpsc::channel(1);
        let graceful_cancel = CancellationToken::new();
        graceful_cancel.cancel();

        let outcome = crate::runner::navigate_tree_streaming(
            &agent,
            event_tx,
            control_rx,
            graceful_cancel,
            TreeNavigationRequest {
                selected_entry_id: "ignored".to_string(),
                from: None,
                summary: TreeSummaryMode::None,
            },
        )
        .await
        .expect("graceful cancel should complete successfully");

        assert!(matches!(outcome, TreeNavigationOutcome::Cancelled));
    }

    async fn checkpoint_linear_session(memory: &JsonlSessionStore) -> (String, String, String) {
        memory
            .checkpoint(
                "tree-session",
                &[
                    Message::user("root prompt"),
                    Message::assistant("root answer"),
                    Message::user("branch prompt"),
                    Message::assistant("branch answer"),
                ],
                &[],
            )
            .await
            .unwrap();
        let transcript = memory.load_transcript("tree-session").await.unwrap();
        (
            transcript.entries[0].id().to_string(),
            transcript.entries[1].id().to_string(),
            transcript.default_leaf_id().unwrap(),
        )
    }

    #[tokio::test]
    async fn user_selection_restores_prompt_and_moves_to_parent() {
        let memory = JsonlSessionStore::temporary();
        let (root_user_id, _root_assistant_id, source_leaf_id) =
            checkpoint_linear_session(&memory).await;
        let agent = build_agent(memory.clone(), SummaryProvider::new("unused"));
        agent
            .runtime
            .tool_runtime
            .restore_file_contexts([cersei_tools::FileContextRecord {
                path: "abandoned.rs".into(),
                content_fingerprint: "old-hash".to_string(),
                source: cersei_tools::FileContextSource::ReadTool,
                observed_at: "2026-06-26T00:00:00.000Z".to_string(),
                requires_reread: false,
            }]);

        let events = collect_stream(agent.navigate_tree_stream(TreeNavigationRequest {
            selected_entry_id: root_user_id.clone(),
            from: Some(SessionLeafTarget::Entry(source_leaf_id)),
            summary: TreeSummaryMode::None,
        }))
        .await;

        assert!(complete_succeeded(&events));
        let editor_text = events.iter().find_map(|event| match event {
            SessionEvent::Tree(crate::TreeEvent::NavigationFinished(
                TreeNavigationOutcome::Succeeded { editor_text, .. },
            )) => editor_text.as_deref(),
            _ => None,
        });
        assert_eq!(editor_text, Some("root prompt"));
        assert_eq!(
            memory.active_leaf_target("tree-session").await.unwrap(),
            SessionLeafTarget::Root
        );
        assert!(agent.messages().is_empty());
        assert!(
            agent
                .runtime
                .tool_runtime
                .file_context_snapshot()
                .is_empty()
        );
    }

    #[tokio::test]
    async fn assistant_selection_moves_to_the_selected_response_without_editor_text() {
        let memory = JsonlSessionStore::temporary();
        let (_root_user_id, root_assistant_id, source_leaf_id) =
            checkpoint_linear_session(&memory).await;
        let agent = build_agent(memory.clone(), SummaryProvider::new("unused"));

        let events = collect_stream(agent.navigate_tree_stream(TreeNavigationRequest {
            selected_entry_id: root_assistant_id.clone(),
            from: Some(SessionLeafTarget::Entry(source_leaf_id)),
            summary: TreeSummaryMode::None,
        }))
        .await;

        assert!(events.iter().any(|event| matches!(
            event,
            SessionEvent::Tree(crate::TreeEvent::NavigationFinished(
                TreeNavigationOutcome::Succeeded {
                    editor_text: None,
                    ..
                }
            ))
        )));
        assert_eq!(
            memory.active_leaf_target("tree-session").await.unwrap(),
            SessionLeafTarget::Entry(root_assistant_id)
        );
        assert_eq!(
            agent
                .messages()
                .iter()
                .map(Message::display_text)
                .collect::<Vec<_>>(),
            ["root prompt", "root answer"]
        );
    }

    #[tokio::test]
    async fn tool_result_selection_moves_to_the_result_without_editor_text() {
        let memory = JsonlSessionStore::temporary();
        memory
            .checkpoint(
                "tree-session",
                &[
                    Message::user("run the checks"),
                    Message::assistant("running them now"),
                    Message::tool_result("call-1", "shell", "all tests passed", false),
                    Message::user("later prompt"),
                    Message::assistant("later answer"),
                ],
                &[],
            )
            .await
            .unwrap();
        let transcript = memory.load_transcript("tree-session").await.unwrap();
        let tool_result_id = transcript.entries[2].id().to_string();
        let source_leaf_id = transcript.default_leaf_id().unwrap();
        let agent = build_agent(memory.clone(), SummaryProvider::new("unused"));

        let events = collect_stream(agent.navigate_tree_stream(TreeNavigationRequest {
            selected_entry_id: tool_result_id.clone(),
            from: Some(SessionLeafTarget::Entry(source_leaf_id)),
            summary: TreeSummaryMode::None,
        }))
        .await;

        assert!(events.iter().any(|event| matches!(
            event,
            SessionEvent::Tree(crate::TreeEvent::NavigationFinished(
                TreeNavigationOutcome::Succeeded {
                    editor_text: None,
                    ..
                }
            ))
        )));
        assert_eq!(
            memory.active_leaf_target("tree-session").await.unwrap(),
            SessionLeafTarget::Entry(tool_result_id)
        );
        assert_eq!(
            agent
                .messages()
                .iter()
                .map(Message::display_text)
                .collect::<Vec<_>>(),
            ["run the checks", "running them now", "all tests passed"]
        );
    }

    #[tokio::test]
    async fn summarize_navigation_appends_branch_summary_with_custom_prompt() {
        let memory = JsonlSessionStore::temporary();
        let (_root_user_id, root_assistant_id, source_leaf_id) =
            checkpoint_linear_session(&memory).await;
        let main = SummaryProvider::new("main provider must not summarize");
        let provider = SummaryProvider::new("branch facts from model");
        let agent = build_agent_with_summary(memory.clone(), main.clone(), provider.clone());

        let events = collect_stream(agent.navigate_tree_stream(TreeNavigationRequest {
            selected_entry_id: root_assistant_id.clone(),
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
        assert_eq!(summary.target_leaf_id, Some(root_assistant_id.as_str()));
        assert_eq!(summary.message_count, 2);
        assert_eq!(summary.custom_prompt, Some("focus on file changes"));
        assert!(
            provider
                .requests()
                .iter()
                .any(|request| request.contains("focus on file changes"))
        );
        assert!(main.requests().is_empty());
        assert_eq!(
            provider
                .models
                .lock()
                .expect("model capture mutex should not be poisoned")
                .as_slice(),
            ["summary-model"]
        );
        assert_eq!(agent.messages().len(), 3);
    }

    #[tokio::test]
    async fn cancelled_summary_navigation_leaves_transcript_unchanged() {
        let memory = JsonlSessionStore::temporary();
        let (_root_user_id, root_assistant_id, source_leaf_id) =
            checkpoint_linear_session(&memory).await;
        let before = memory.load_transcript("tree-session").await.unwrap();
        let release = Arc::new(Notify::new());
        let agent = build_agent(
            memory.clone(),
            SummaryProvider::delayed("late summary", Arc::clone(&release)),
        );
        let mut stream = agent.navigate_tree_stream(TreeNavigationRequest {
            selected_entry_id: root_assistant_id,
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

        assert!(complete_cancelled(&events));
        let after = memory.load_transcript("tree-session").await.unwrap();
        assert_eq!(after.entries.len(), before.entries.len());
        assert!(
            after
                .entries
                .iter()
                .all(|entry| entry.branch_summary().is_none())
        );
    }

    #[tokio::test]
    async fn hard_cancelled_summary_navigation_errors_after_graceful_cancel() {
        let memory = JsonlSessionStore::temporary();
        let (_root_user_id, root_assistant_id, source_leaf_id) =
            checkpoint_linear_session(&memory).await;
        let before = memory.load_transcript("tree-session").await.unwrap();
        let release = Arc::new(Notify::new());
        let agent = build_agent(
            memory.clone(),
            SummaryProvider::delayed("late summary", Arc::clone(&release)),
        );
        let mut stream = agent.navigate_tree_stream(TreeNavigationRequest {
            selected_entry_id: root_assistant_id,
            from: Some(SessionLeafTarget::Entry(source_leaf_id)),
            summary: TreeSummaryMode::Summarize {
                custom_instructions: None,
            },
        });

        let first = stream
            .next()
            .await
            .expect("summarization should emit status before provider work");
        stream.cancel();
        agent.cancel();
        release.notify_one();
        let mut events = vec![first];
        events.extend(collect_stream(stream).await);

        assert!(failed_cancelled(&events));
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
