use mimir_memory::{SessionBranchSummary, SessionLeafTarget, SessionProjectionSnapshot};
use mimir_types::{MimirError, Result};
use std::sync::Arc;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use crate::{
    Agent, TreeNavigationRequest, TreeNavigationTarget, TreeSummaryMode, branch_summary,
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
    event_tx: crate::SessionEventEmitter,
    mut control_rx: mpsc::Receiver<AgentControl>,
    graceful_cancel: CancellationToken,
    request: TreeNavigationRequest,
) -> Result<TreeNavigationOutcome> {
    let run_cancel = cancel::install_active_run_cancel(agent)?;
    let _active_run = ActiveRunGuard::new(agent);
    match poll_navigation_cancellation(agent, &mut control_rx, &run_cancel, &graceful_cancel) {
        Some(cancel::CancellationKind::Graceful) => return Ok(TreeNavigationOutcome::Cancelled),
        Some(cancel::CancellationKind::Hard) => return Err(MimirError::Cancelled),
        None => {}
    }

    let (Some(memory), Some(session_id)) =
        (&agent.integrations.memory, &agent.conversation.session_id)
    else {
        return Err(MimirError::Config(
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
                    return Err(MimirError::Cancelled);
                }
                return Ok(TreeNavigationOutcome::Cancelled);
            }
            () = agent.runtime.cancel_token.cancelled() => return Err(MimirError::Cancelled),
            () = run_cancel.cancelled() => return Err(MimirError::Cancelled),
        }
    };
    let projection = tokio::select! {
        result = memory.project_session(session_id, from_target.clone()) => result?,
        () = graceful_cancel.cancelled() => {
            if cancel::hard_cancelled(agent, &run_cancel) {
                return Err(MimirError::Cancelled);
            }
            return Ok(TreeNavigationOutcome::Cancelled);
        }
        () = agent.runtime.cancel_token.cancelled() => return Err(MimirError::Cancelled),
        () = run_cancel.cancelled() => return Err(MimirError::Cancelled),
    };
    let selection = tokio::select! {
        result = async {
            match &request.target {
                TreeNavigationTarget::Selection(entry_id) => {
                    memory.resolve_session_selection(session_id, entry_id).await
                }
                TreeNavigationTarget::ActiveRun(entry_id) => {
                    memory.resolve_stream_rewind_selection(session_id, entry_id).await
                }
            }
        } => result?,
        () = graceful_cancel.cancelled() => {
            if cancel::hard_cancelled(agent, &run_cancel) {
                return Err(MimirError::Cancelled);
            }
            return Ok(TreeNavigationOutcome::Cancelled);
        }
        () = agent.runtime.cancel_token.cancelled() => return Err(MimirError::Cancelled),
        () = run_cancel.cancelled() => return Err(MimirError::Cancelled),
    };
    let summary_boundary = if selection.editor_text.is_some() {
        SessionLeafTarget::Entry(selection.selected_entry_id)
    } else {
        selection.target_leaf.clone()
    };
    let target = selection.target_leaf;
    let editor_text = selection.editor_text;
    match poll_navigation_cancellation(agent, &mut control_rx, &run_cancel, &graceful_cancel) {
        Some(cancel::CancellationKind::Graceful) => return Ok(TreeNavigationOutcome::Cancelled),
        Some(cancel::CancellationKind::Hard) => return Err(MimirError::Cancelled),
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
                Err(MimirError::Cancelled)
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
                summary_boundary,
                from_leaf_id,
                custom_instructions,
            })
            .await;
            match result {
                Ok(projection) => projection,
                Err(MimirError::Cancelled)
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
    event_tx: &'a crate::SessionEventEmitter,
    control_rx: &'a mut mpsc::Receiver<AgentControl>,
    run_cancel: &'a tokio_util::sync::CancellationToken,
    graceful_cancel: &'a CancellationToken,
    session_id: &'a str,
    target: SessionLeafTarget,
    summary_boundary: SessionLeafTarget,
    from_leaf_id: Option<String>,
    custom_instructions: Option<String>,
}

fn concrete_entry_id(target: &SessionLeafTarget) -> Option<&str> {
    match target {
        SessionLeafTarget::Entry(id) => Some(id),
        SessionLeafTarget::Default | SessionLeafTarget::Root => None,
    }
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
        summary_boundary,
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
    let target_leaf_id = concrete_entry_id(&target).map(ToString::to_string);
    if concrete_entry_id(&summary_boundary) == Some(from_leaf_id) {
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
        .abandoned_branch_messages(session_id, from_leaf_id, summary_boundary)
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
        () = graceful_cancel.cancelled() => return Err(MimirError::Cancelled),
        () = agent.runtime.cancel_token.cancelled() => return Err(MimirError::Cancelled),
        () = run_cancel.cancelled() => return Err(MimirError::Cancelled),
    };

    cancel::handle_control_messages(control_rx, run_cancel, graceful_cancel)?;
    if cancel::hard_cancelled(agent, run_cancel) {
        return Err(MimirError::Cancelled);
    }

    let branch_summary = SessionBranchSummary {
        summary: format_branch_summary(&result),
        source_leaf_id: from_leaf_id.to_string(),
        target_leaf_id,
        message_count: result.message_count,
        custom_prompt: custom_instructions,
        usage: result.usage.clone(),
    };
    // Persistence is a short rollback-protected commit. Once it starts, let it finish so a
    // cancellation cannot report failure after durable state has moved.
    let outcome = memory
        .move_active_leaf(session_id, target, Some(branch_summary))
        .await?;
    let projection = outcome.projection;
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
        return Err(MimirError::Config(
            "Tree navigation requires an ordered session store".to_string(),
        ));
    };
    if cancel::hard_cancelled(agent, run_cancel) || graceful_cancel.is_cancelled() {
        return Err(MimirError::Cancelled);
    }
    // Do not drop the durable move after its commit has started.
    let projection = memory
        .move_active_leaf(session_id, target.clone(), None)
        .await?
        .projection;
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

fn emit_status(event_tx: &crate::SessionEventEmitter, status: &'static str) {
    event_tx.emit(SessionEvent::Run(RunEvent::Status(status.to_string())));
}

#[cfg(test)]
mod tests {
    use super::*;
    use async_trait::async_trait;
    use mimir_memory::{
        JsonlSessionStore, PromptCommandStatus, RunLifecycleStatus, SessionAppendItem,
        SessionAppendParent, SessionLeafTarget, SessionPromptCommand, SessionRunLifecycle,
    };
    use mimir_provider::{CompletionRequest, CompletionStream, Provider, ProviderCapabilities};
    use mimir_types::{
        ContentBlock, ExecutionBudgetSource, ExecutionTerminalCause, Message, PromptIntent,
        StopReason, StreamEvent as ProviderStreamEvent, TaskIntent, Usage,
    };
    use std::sync::{Arc, Mutex};
    use tokio::sync::Notify;

    #[tokio::test]
    async fn navigation_status_uses_the_no_drop_observation_source() {
        let agent = Agent::builder()
            .provider(SummaryProvider::new("unused"))
            .build()
            .expect("agent should build");

        let stale_activity = agent.event_emitter();
        stale_activity.emit(SessionEvent::Turn(crate::events::TurnEvent::Started {
            turn: 9,
        }));
        stale_activity.emit(SessionEvent::Run(RunEvent::ModelRetryScheduled(
            crate::events::ModelRetryScheduled {
                attempt: 2,
                max_attempts: 3,
                delay: std::time::Duration::ZERO,
                retry_after: None,
                reason: "stale prior run".to_string(),
            },
        )));
        agent.observation_broker().drain().await;
        let observed = Arc::new(Mutex::new(Vec::new()));
        let captured = Arc::clone(&observed);
        let _registration = agent.observation_broker().observe(
            crate::ObservationOwner::native("tree-navigation-test"),
            move |observation| {
                let captured = Arc::clone(&captured);
                async move {
                    captured
                        .lock()
                        .expect("observation capture mutex should not be poisoned")
                        .push(observation);
                    Ok(())
                }
            },
        );

        let event_tx = agent.event_emitter().new_activity();

        let activity_id = event_tx.activity_id();

        for _ in 0..600 {
            emit_status(&event_tx, "Tree branch selected");
        }
        agent.observation_broker().drain().await;

        let observed = observed
            .lock()
            .expect("observation capture mutex should not be poisoned");
        assert_eq!(observed.len(), 600);
        assert!(observed.iter().all(|observation| {
            observation.event.kind() == "status"
                && observation.source.run_id == activity_id
                && observation.source.turn.is_none()
                && observation.source.model_attempt.is_none()
        }));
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
                    usage: Some(Usage {
                        input_tokens: 4,
                        output_tokens: 2,
                        ..Usage::default()
                    }),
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
                    | SessionEvent::Run(RunEvent::Error { .. })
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

    #[tokio::test]
    async fn immediate_cancelled_navigation_completes_cancelled() {
        let agent = build_agent(
            JsonlSessionStore::temporary(),
            SummaryProvider::new("unused"),
        );
        let event_tx = agent.event_emitter();
        let (_control_tx, control_rx) = tokio::sync::mpsc::channel(1);
        let graceful_cancel = CancellationToken::new();
        graceful_cancel.cancel();

        let outcome = crate::runner::navigate_tree_streaming(
            &agent,
            event_tx,
            control_rx,
            graceful_cancel,
            TreeNavigationRequest {
                target: TreeNavigationTarget::Selection("ignored".to_string()),
                from: None,
                summary: TreeSummaryMode::None,
            },
        )
        .await
        .expect("graceful cancel should complete successfully");

        assert!(matches!(outcome, TreeNavigationOutcome::Cancelled));
    }

    fn test_prompt_command(
        command_id: &str,
        text: &str,
        status: PromptCommandStatus,
    ) -> SessionPromptCommand {
        SessionPromptCommand {
            command_id: command_id.to_string(),
            status,
            text: text.to_string(),
            references: Vec::new(),
            skills: Vec::new(),
            subagents: Vec::new(),
            subagent_completions: Vec::new(),
            plugin_notices: Vec::new(),
            images: Vec::new(),
            prompt_intent: PromptIntent::Fresh,
            task_intent: TaskIntent::AutoRoute,
            submission_key: None,
        }
    }

    fn test_run_lifecycle(
        run_id: &str,
        command_id: &str,
        status: RunLifecycleStatus,
    ) -> SessionRunLifecycle {
        let terminal = status != RunLifecycleStatus::Started;
        SessionRunLifecycle {
            run_id: run_id.to_string(),
            status,
            prompt_command_id: command_id.to_string(),
            budget_source: ExecutionBudgetSource::InteractiveUnbounded,
            budget_limit_ms: None,
            started_at: "2026-06-26T00:00:00.000Z".to_string(),
            deadline_at: None,
            finished_at: terminal.then(|| "2026-06-26T00:00:01.000Z".to_string()),
            terminal_cause: terminal.then_some(ExecutionTerminalCause::Completed),
            consumed_ms: u64::from(terminal) * 1_000,
            model_calls: u32::from(terminal),
            tool_calls: 0,
            auxiliary_usage: mimir_types::Usage::default(),
        }
    }

    async fn append_test_run(
        memory: &JsonlSessionStore,
        command_id: &str,
        run_id: &str,
        prompt: &str,
        outputs: &[Message],
    ) -> Vec<String> {
        let mut items = vec![
            SessionAppendItem::Message(Message::user(prompt)),
            SessionAppendItem::PromptCommand(test_prompt_command(
                command_id,
                prompt,
                PromptCommandStatus::Started,
            )),
            SessionAppendItem::RunLifecycle(test_run_lifecycle(
                run_id,
                command_id,
                RunLifecycleStatus::Started,
            )),
        ];
        items.extend(outputs.iter().cloned().map(SessionAppendItem::Message));
        items.extend([
            SessionAppendItem::RunLifecycle(test_run_lifecycle(
                run_id,
                command_id,
                RunLifecycleStatus::Completed,
            )),
            SessionAppendItem::PromptCommand(test_prompt_command(
                command_id,
                prompt,
                PromptCommandStatus::Completed,
            )),
        ]);
        memory
            .append_entries("tree-session", SessionAppendParent::Active, &items)
            .await
            .expect("production-shaped run should append")
            .entry_ids
    }

    async fn checkpoint_linear_session(memory: &JsonlSessionStore) -> (String, String, String) {
        let root_run = append_test_run(
            memory,
            "prompt-root",
            "run-root",
            "root prompt",
            &[Message::assistant("root answer")],
        )
        .await;
        append_test_run(
            memory,
            "prompt-branch",
            "run-branch",
            "branch prompt",
            &[Message::assistant("branch answer")],
        )
        .await;
        let transcript = memory.load_transcript("tree-session").await.unwrap();
        (
            root_run[0].clone(),
            root_run[3].clone(),
            transcript.default_leaf_id().unwrap(),
        )
    }

    async fn checkpoint_parallel_tool_session(
        memory: &JsonlSessionStore,
    ) -> (String, String, String) {
        let calls = Message::assistant_blocks(
            ["call-a", "call-b"]
                .into_iter()
                .map(|id| ContentBlock::ToolCall {
                    raw_arguments: None,
                    invocation: None,
                    id: id.to_string(),
                    name: "read_file".to_string(),
                    arguments: serde_json::json!({}),
                    provider_data: serde_json::Value::Null,
                    provider_metadata: mimir_types::ProviderMetadata::default(),
                })
                .collect(),
        );
        let tool_run = append_test_run(
            memory,
            "prompt-tool",
            "run-tool",
            "run the checks",
            &[
                calls,
                Message::tool_result("call-a", "read_file", "first output", false),
                Message::tool_result("call-b", "read_file", "second output", false),
            ],
        )
        .await;
        append_test_run(
            memory,
            "prompt-later",
            "run-later",
            "later prompt",
            &[Message::assistant("later answer")],
        )
        .await;
        let source_leaf_id = memory
            .load_transcript("tree-session")
            .await
            .unwrap()
            .default_leaf_id()
            .unwrap();
        (tool_run[4].clone(), tool_run[5].clone(), source_leaf_id)
    }

    #[tokio::test]
    async fn user_selection_restores_prompt_and_moves_to_parent() {
        let memory = JsonlSessionStore::temporary();
        let (root_user_id, _root_assistant_id, source_leaf_id) =
            checkpoint_linear_session(&memory).await;
        let agent = build_agent(memory.clone(), SummaryProvider::new("unused"));
        agent
            .runtime
            .tools
            .tool_runtime
            .restore_file_contexts([mimir_tools::FileContextRecord {
                path: "abandoned.rs".into(),
                content_fingerprint: "old-hash".to_string(),
                source: mimir_tools::FileContextSource::ReadTool,
                observed_at: "2026-06-26T00:00:00.000Z".to_string(),
                requires_reread: false,
            }]);

        let events = collect_stream(agent.navigate_tree_stream(TreeNavigationRequest {
            target: TreeNavigationTarget::Selection(root_user_id.clone()),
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
                .tools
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
            target: TreeNavigationTarget::Selection(root_assistant_id.clone()),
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
    async fn mid_round_tool_result_selection_keeps_the_complete_round() {
        let temp = tempfile::tempdir().unwrap();
        let memory =
            JsonlSessionStore::with_cwd(temp.path().canonicalize().unwrap(), "/workspace/app");
        let (selected_result_id, final_result_id, source_leaf_id) =
            checkpoint_parallel_tool_session(&memory).await;
        let agent = build_agent(memory.clone(), SummaryProvider::new("unused"));

        let events = collect_stream(agent.navigate_tree_stream(TreeNavigationRequest {
            target: TreeNavigationTarget::Selection(selected_result_id),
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
            SessionLeafTarget::Entry(final_result_id)
        );
        let messages = agent.messages();
        assert_eq!(messages.len(), 4);
        assert_eq!(messages[2].as_tool_result().unwrap().tool_call_id, "call-a");
        assert_eq!(messages[3].as_tool_result().unwrap().tool_call_id, "call-b");
    }

    #[tokio::test]
    async fn mid_round_summary_starts_after_the_complete_tool_round() {
        let temp = tempfile::tempdir().unwrap();
        let memory =
            JsonlSessionStore::with_cwd(temp.path().canonicalize().unwrap(), "/workspace/app");
        let (selected_result_id, final_result_id, source_leaf_id) =
            checkpoint_parallel_tool_session(&memory).await;
        let provider = SummaryProvider::new("later branch summary");
        let agent = build_agent(memory.clone(), provider.clone());

        let events = collect_stream(agent.navigate_tree_stream(TreeNavigationRequest {
            target: TreeNavigationTarget::Selection(selected_result_id),
            from: Some(SessionLeafTarget::Entry(source_leaf_id.clone())),
            summary: TreeSummaryMode::Summarize {
                custom_instructions: None,
            },
        }))
        .await;

        assert!(complete_succeeded(&events));
        let transcript = memory.load_transcript("tree-session").await.unwrap();
        let summary_entry = transcript
            .entries
            .iter()
            .find(|entry| entry.branch_summary().is_some())
            .unwrap();
        let summary = summary_entry.branch_summary().unwrap();
        assert_eq!(summary_entry.parent_id(), Some(final_result_id.as_str()));
        assert_eq!(summary.source_leaf_id, source_leaf_id);
        assert_eq!(summary.target_leaf_id, Some(final_result_id.as_str()));
        let requests = provider.requests();
        assert_eq!(requests.len(), 1);
        assert!(requests[0].contains("later answer"));
        assert!(!requests[0].contains("second output"));
    }

    #[tokio::test]
    async fn selecting_the_authoritative_leaf_is_generation_stable() {
        let memory = JsonlSessionStore::temporary();
        let (_root_user_id, root_assistant_id, _source_leaf_id) =
            checkpoint_linear_session(&memory).await;
        memory
            .move_active_leaf(
                "tree-session",
                SessionLeafTarget::Entry(root_assistant_id.clone()),
                None,
            )
            .await
            .expect("fixture leaf should move");
        let before_revision = memory.session_revision("tree-session").await.unwrap();
        let before_len = memory
            .load_transcript("tree-session")
            .await
            .unwrap()
            .entries
            .len();
        let agent = build_agent(memory.clone(), SummaryProvider::new("unused"));

        let events = collect_stream(agent.navigate_tree_stream(TreeNavigationRequest {
            target: TreeNavigationTarget::Selection(root_assistant_id.clone()),
            from: None,
            summary: TreeSummaryMode::None,
        }))
        .await;

        assert!(complete_succeeded(&events));
        assert_eq!(
            memory.session_revision("tree-session").await.unwrap(),
            before_revision
        );
        assert_eq!(
            memory
                .load_transcript("tree-session")
                .await
                .unwrap()
                .entries
                .len(),
            before_len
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
    async fn summarize_navigation_appends_branch_summary_with_custom_prompt() {
        let temp = tempfile::tempdir().expect("usage journal tempdir");
        let journal = Arc::new(mimir_memory::UsageJournal::new(
            temp.path().join("usage.jsonl"),
        ));
        let memory = JsonlSessionStore::temporary();
        let (_root_user_id, root_assistant_id, source_leaf_id) =
            checkpoint_linear_session(&memory).await;
        let main = SummaryProvider::new("main provider must not summarize");
        let provider = SummaryProvider::new("branch facts from model");
        let agent = Arc::new(
            Agent::builder()
                .provider(main.clone())
                .shared_summary_provider(
                    Arc::new(provider.clone()),
                    "summary-model",
                    None,
                    mimir_provider::ProviderOptions::default(),
                )
                .memory(memory.clone())
                .shared_usage_journal(Arc::clone(&journal))
                .root_session_id("root-session")
                .session_id("tree-session")
                .model("tree-model")
                .build()
                .expect("agent should build"),
        );

        let events = collect_stream(agent.navigate_tree_stream(TreeNavigationRequest {
            target: TreeNavigationTarget::Selection(root_assistant_id.clone()),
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
            .find_map(mimir_memory::SessionEntry::branch_summary)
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
        let records = journal.load().await.expect("usage journal should load");
        assert_eq!(records.len(), 1);
        assert_eq!(records[0].source, mimir_memory::UsageSource::BranchSummary);
        assert_eq!(records[0].provider, "tree-summary");
        assert_eq!(records[0].model, "summary-model");
        assert_eq!(records[0].root_session_id, "root-session");
        assert_eq!(records[0].session_id, "tree-session");
        assert_eq!(records[0].usage.input_tokens, 4);
        assert_eq!(records[0].usage.output_tokens, 2);

        assert_eq!(agent.messages().len(), 3);
    }

    #[tokio::test]
    async fn empty_summary_usage_persists_once_in_journal_and_session_projection() {
        let temp = tempfile::tempdir().expect("usage journal tempdir");
        let journal = Arc::new(mimir_memory::UsageJournal::new(
            temp.path().join("usage.jsonl"),
        ));
        let memory = JsonlSessionStore::temporary();
        let (_root_user_id, root_assistant_id, source_leaf_id) =
            checkpoint_linear_session(&memory).await;
        let agent = Arc::new(
            Agent::builder()
                .provider(SummaryProvider::new("main provider must not summarize"))
                .shared_summary_provider(
                    Arc::new(SummaryProvider::new("")),
                    "summary-model",
                    None,
                    mimir_provider::ProviderOptions::default(),
                )
                .memory(memory.clone())
                .shared_usage_journal(Arc::clone(&journal))
                .root_session_id("root-session")
                .session_id("tree-session")
                .model("tree-model")
                .build()
                .expect("agent should build"),
        );

        let events = collect_stream(agent.navigate_tree_stream(TreeNavigationRequest {
            target: TreeNavigationTarget::Selection(root_assistant_id),
            from: Some(SessionLeafTarget::Entry(source_leaf_id)),
            summary: TreeSummaryMode::Summarize {
                custom_instructions: None,
            },
        }))
        .await;

        assert!(complete_succeeded(&events));
        let projection = memory
            .project_session("tree-session", SessionLeafTarget::Default)
            .await
            .expect("session projection should load");
        assert_eq!(projection.usage.input_tokens, 4);
        assert_eq!(projection.usage.output_tokens, 2);
        assert_eq!(agent.usage(), projection.usage);
        let transcript = memory.load_transcript("tree-session").await.unwrap();
        assert_eq!(
            transcript
                .entries
                .iter()
                .filter(|entry| entry.branch_summary().is_some())
                .count(),
            1
        );
        let records = journal.load().await.expect("usage journal should load");
        assert_eq!(records.len(), 1);
        assert_eq!(records[0].source, mimir_memory::UsageSource::BranchSummary);
        assert_eq!(records[0].usage, projection.usage);
    }

    #[tokio::test]
    async fn user_summary_excludes_the_editable_prompt_from_abandoned_messages() {
        let memory = JsonlSessionStore::temporary();
        let (_root_user_id, _root_assistant_id, source_leaf_id) =
            checkpoint_linear_session(&memory).await;
        let transcript = memory
            .load_transcript("tree-session")
            .await
            .expect("fixture transcript should load");
        let selected_user = transcript
            .entries
            .iter()
            .find(|entry| entry.user_prompt_text().as_deref() == Some("branch prompt"))
            .expect("branch user entry should exist");
        let selected_user_id = selected_user.id().to_string();
        let continuation_id = selected_user
            .parent_id()
            .expect("branch prompt should have a persisted parent")
            .to_string();
        let provider = SummaryProvider::new("only the answer was abandoned");
        let agent = build_agent(memory.clone(), provider.clone());

        let events = collect_stream(agent.navigate_tree_stream(TreeNavigationRequest {
            target: TreeNavigationTarget::Selection(selected_user_id.clone()),
            from: Some(SessionLeafTarget::Entry(source_leaf_id.clone())),
            summary: TreeSummaryMode::Summarize {
                custom_instructions: None,
            },
        }))
        .await;

        assert!(complete_succeeded(&events));
        let editor_text = events.iter().find_map(|event| match event {
            SessionEvent::Tree(crate::TreeEvent::NavigationFinished(
                TreeNavigationOutcome::Succeeded { editor_text, .. },
            )) => editor_text.as_deref(),
            _ => None,
        });
        assert_eq!(editor_text, Some("branch prompt"));

        let transcript = memory
            .load_transcript("tree-session")
            .await
            .expect("summarized transcript should load");
        let summary_entry = transcript
            .entries
            .iter()
            .find(|entry| entry.branch_summary().is_some())
            .expect("branch summary should append");
        let summary = summary_entry.branch_summary().unwrap();
        assert_eq!(summary_entry.parent_id(), Some(continuation_id.as_str()));
        assert_eq!(summary.source_leaf_id, source_leaf_id);
        assert_eq!(summary.target_leaf_id, Some(continuation_id.as_str()));
        assert_eq!(summary.message_count, 1);

        let requests = provider.requests();
        assert_eq!(requests.len(), 1);
        assert!(requests[0].contains("branch answer"));
        assert!(!requests[0].contains("branch prompt"));
        assert_eq!(
            memory.active_leaf_target("tree-session").await.unwrap(),
            SessionLeafTarget::Entry(summary_entry.id().to_string())
        );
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
            target: TreeNavigationTarget::Selection(root_assistant_id),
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
        stream.control().cancel();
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
            target: TreeNavigationTarget::Selection(root_assistant_id),
            from: Some(SessionLeafTarget::Entry(source_leaf_id)),
            summary: TreeSummaryMode::Summarize {
                custom_instructions: None,
            },
        });

        let first = stream
            .next()
            .await
            .expect("summarization should emit status before provider work");
        stream.control().cancel();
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
