use super::*;

#[derive(Clone)]
struct CompletionDuringRequest {
    runs: SubagentRuns,
    requests: Arc<Mutex<Vec<CompletionRequest>>>,
}

#[async_trait]
impl Provider for CompletionDuringRequest {
    fn name(&self) -> &'static str {
        "completion-boundary-test"
    }
    fn context_window(&self, _: &str) -> u64 {
        TEST_CONTEXT_WINDOW
    }
    fn capabilities(&self, _: &str) -> ProviderCapabilities {
        ProviderCapabilities {
            streaming: true,
            tool_use: true,
            ..ProviderCapabilities::default()
        }
    }
    async fn complete(&self, request: CompletionRequest) -> mimir_types::Result<CompletionStream> {
        let first = {
            let mut requests = self.requests.lock().unwrap();
            requests.push(request);
            requests.len() == 1
        };
        if first {
            // The child finishes after the request snapshot, while the parent keeps working.
            let mut snapshot = running_snapshot("agent-completion-boundary", true);
            snapshot.status = SubagentRunStatus::Completed;
            snapshot.attempt = 2;
            self.runs.complete_snapshot_for_test(snapshot);
            Ok(tool_call_input_stream(
                "read_file",
                &serde_json::json!({"paths":["fixture.txt"]}),
            ))
        } else {
            Ok(text_stream("integrated completion", StopReason::EndTurn))
        }
    }
}

#[tokio::test]
async fn parent_observes_completion_before_next_request_without_ending_run() {
    let temp = tempfile::tempdir().unwrap();
    std::fs::write(temp.path().join("fixture.txt"), "real file read").unwrap();
    let mut session = SessionConfig::with_id(temp.path(), "completion-boundary");
    session.dir = temp.path().join("sessions");
    let runs = SubagentRuns::new(session.id.clone(), 2, |_| {});
    let mut snapshot = running_snapshot("agent-completion-boundary", true);
    snapshot.attempt = 2;
    runs.insert_snapshot_for_test(snapshot);
    let requests = Arc::new(Mutex::new(Vec::new()));
    let provider = CompletionDuringRequest {
        runs: runs.clone(),
        requests: requests.clone(),
    };
    let connection = test_connection();
    let builder = MimirAgentBuilder::new(
        session.clone(),
        crate::mcp::McpRuntime::empty(),
        mimir_tools::prompt_context::PromptContextRegistry::new(),
    )
    .with_test_provider(
        connection.provider_id(),
        connection.model(),
        connection.thinking_level_map().cloned(),
        Arc::new(provider),
    );
    let agent = builder
        .build_parent(ParentAgentBuild {
            connection: &connection,
            classifier_connection: None,
            mode: SessionMode::Build,
            trace_recorder: None,
            interactive: false,
            session_memory: Arc::new(mimir_memory::JsonlSessionStore::with_cwd(
                session.dir.clone(),
                temp.path(),
            )),
            subagents: Some(runs.clone()),
        })
        .unwrap();
    let input = RunInput::new("Inspect fixture.txt and integrate the worker result")
        .with_task_intent(TaskIntent::CodeTask)
        .with_session_workers(runs.session_worker_presentations());
    agent.run(input).await.unwrap();
    let requests = requests.lock().unwrap();
    assert_eq!(requests.len(), 2);
    let messages = &requests[1].messages;
    let completion_row = messages.iter().position(|message| message.model_text().contains("<subagent_completions>"))
        .expect("completed worker must reach the next model request, not wait for parent run completion");
    let result_row = messages
        .iter()
        .position(|message| matches!(message, mimir_types::Message::ToolResult(_)))
        .expect("real file tool result");
    assert!(
        result_row < completion_row,
        "never split a tool-call/result exchange"
    );
    let text = messages[completion_row].model_text();
    assert!(text.contains("<agent_id>agent-completion-boundary</agent_id>"));
    assert!(text.contains("<status>completed</status>"));
    assert!(text.contains("<attempt>2</attempt>"));
    assert!(text.contains("operation=continue"));
    assert!(!runs.completion_is_pending("agent-completion-boundary"));
    assert!(
        runs.outcome("agent-completion-boundary").unwrap().is_some(),
        "delivery must retain the worker result"
    );
}

#[test]
fn boundary_completion_claims_are_bounded_and_share_retrieval_ownership() {
    let runs = SubagentRuns::new("boundary-claims", 2, |_| {});
    for index in 0..6 {
        let mut snapshot = running_snapshot(&format!("agent-{index}"), true);
        snapshot.status = SubagentRunStatus::Completed;
        runs.insert_snapshot_for_test(snapshot);
    }
    assert!(
        runs.claim_completion("agent-0"),
        "explicit retrieval wins first"
    );
    let first = runs.take_pending_completions();
    assert_eq!(first.len(), COMPLETION_FOLLOW_UP_MAX_ITEMS);
    assert!(first.iter().all(|c| c.agent_id() != "agent-0"));
    for completion in &first {
        assert!(
            !runs.claim_completion(completion.agent_id()),
            "no repeated usage accounting"
        );
        assert!(
            runs.claim_completion_context(completion.agent_id())
                .is_none(),
            "queued notification is now redundant"
        );
        assert!(runs.outcome(completion.agent_id()).unwrap().is_some());
    }
    assert_eq!(runs.take_pending_completions().len(), 1);
    assert!(runs.take_pending_completions().is_empty());
}

#[test]
fn late_completion_wakeup_cannot_publish_a_running_continuation_as_terminal() {
    let runs = SubagentRuns::new("boundary-attempts", 2, |_| {});
    let mut old = running_snapshot("agent-retained", true);
    old.status = SubagentRunStatus::Completed;
    runs.insert_snapshot_for_test(old);
    let old_completion = runs.claim_completion_context("agent-retained").unwrap();
    assert_eq!(old_completion.run.attempt, Some(1));
    let mut next = running_snapshot("agent-retained", true);
    next.attempt = 2;
    next.continued = true;
    runs.insert_snapshot_for_test(next.clone());
    assert!(runs.claim_completion_context("agent-retained").is_none());
    assert!(runs.take_pending_completions().is_empty());
    next.status = SubagentRunStatus::Completed;
    runs.insert_snapshot_for_test(next);
    let new_completion = runs.claim_completion_context("agent-retained").unwrap();
    assert_eq!(new_completion.run.attempt, Some(2));
    assert_eq!(
        new_completion.status(),
        mimir_types::SubagentRunStatus::Completed
    );
    assert_eq!(
        old_completion.run.attempt,
        Some(1),
        "captured completion identity is immutable"
    );
    assert!(runs.take_pending_completions().is_empty());
}

#[derive(Clone)]
struct WaitThenAnswer {
    requests: Arc<Mutex<Vec<(Instant, CompletionRequest)>>>,
}

#[async_trait]
impl Provider for WaitThenAnswer {
    fn name(&self) -> &'static str {
        "wait-for-updates-test"
    }
    fn context_window(&self, _: &str) -> u64 {
        TEST_CONTEXT_WINDOW
    }
    fn capabilities(&self, _: &str) -> ProviderCapabilities {
        ProviderCapabilities {
            streaming: true,
            tool_use: true,
            ..ProviderCapabilities::default()
        }
    }
    async fn complete(&self, request: CompletionRequest) -> mimir_types::Result<CompletionStream> {
        let first = {
            let mut requests = self.requests.lock().unwrap();
            requests.push((Instant::now(), request));
            requests.len() == 1
        };
        Ok(if first {
            tool_call_input_stream(
                "wait_for_updates",
                &serde_json::json!({"timeout_seconds": 600}),
            )
        } else {
            text_stream("switching to staging", StopReason::EndTurn)
        })
    }
}

#[tokio::test]
async fn wait_for_updates_returns_on_steering() {
    let temp = tempfile::tempdir().unwrap();
    let mut session = SessionConfig::with_id(temp.path(), "wait-for-steering");
    session.dir = temp.path().join("sessions");
    let requests = Arc::new(Mutex::new(Vec::new()));
    let connection = test_connection();
    let extensions = mimir_tools::Extensions::default();
    extensions.insert(mimir_tools::BoundarySignal::default());
    // The builder owns the test provider registration for the whole run.
    let builder = MimirAgentBuilder::new(
        session.clone(),
        crate::mcp::McpRuntime::empty(),
        mimir_tools::prompt_context::PromptContextRegistry::new(),
    )
    .with_tool_extensions(extensions)
    .with_test_provider(
        connection.provider_id(),
        connection.model(),
        connection.thinking_level_map().cloned(),
        Arc::new(WaitThenAnswer {
            requests: requests.clone(),
        }),
    );
    let agent = Arc::new(
        builder
            .build_parent(ParentAgentBuild {
                connection: &connection,
                classifier_connection: None,
                mode: SessionMode::Build,
                trace_recorder: None,
                interactive: false,
                session_memory: Arc::new(mimir_memory::JsonlSessionStore::with_cwd(
                    session.dir.clone(),
                    temp.path(),
                )),
                subagents: Some(SubagentRuns::new(session.id.clone(), 1, |_| {})),
            })
            .unwrap(),
    );
    let mut stream = agent.run_stream(
        RunInput::new("Wait until I tell you which branch to use")
            .with_task_intent(TaskIntent::CodeTask),
    );
    loop {
        let event = tokio::time::timeout(TEST_TIMEOUT, stream.next())
            .await
            .expect("the model starts waiting")
            .expect("the run is still active");
        if matches!(&event, SessionEvent::Tool(mimir_agent::events::ToolEvent::Started { name, .. }) if name == "wait_for_updates")
        {
            break;
        }
    }
    let steered_at = Instant::now();
    assert!(
        stream
            .control()
            .steer(RunInput::new("Use the staging branch instead"))
    );
    tokio::time::timeout(TEST_TIMEOUT, stream.collect())
        .await
        .expect("steering ends the 600 s wait")
        .unwrap();

    let requests = requests.lock().unwrap();
    assert_eq!(requests.len(), 2);
    let (next_at, next) = &requests[1];
    assert!(
        next_at.duration_since(steered_at) < Duration::from_secs(1),
        "the wait must end on steering, not on its timeout"
    );
    let result = next
        .messages
        .iter()
        .find(|message| matches!(message, mimir_types::Message::ToolResult(_)))
        .expect("wait_for_updates result");
    assert!(
        result.model_text().contains("user guidance"),
        "{}",
        result.model_text()
    );
    assert!(
        next.messages.iter().any(|message| message
            .model_text()
            .contains("Use the staging branch instead")),
        "the next request carries the steering"
    );
}

#[derive(Clone)]
struct NoticeDuringRequest {
    runs: SubagentRuns,
    notices: crate::runtime::notices::SessionNotices,
    requests: Arc<Mutex<Vec<CompletionRequest>>>,
}

#[async_trait]
impl Provider for NoticeDuringRequest {
    fn name(&self) -> &'static str {
        "notice-boundary-test"
    }
    fn context_window(&self, _: &str) -> u64 {
        TEST_CONTEXT_WINDOW
    }
    fn capabilities(&self, _: &str) -> ProviderCapabilities {
        ProviderCapabilities {
            streaming: true,
            tool_use: true,
            ..ProviderCapabilities::default()
        }
    }
    async fn complete(&self, request: CompletionRequest) -> mimir_types::Result<CompletionStream> {
        let first = {
            let mut requests = self.requests.lock().unwrap();
            requests.push(request);
            requests.len() == 1
        };
        if first {
            let mut snapshot = running_snapshot("agent-notice-boundary", true);
            snapshot.status = SubagentRunStatus::Completed;
            self.runs.complete_snapshot_for_test(snapshot);
            self.notices
                .post(
                    "tracker",
                    crate::runtime::notices::PluginNotice {
                        name: "Tracker".into(),
                        key: "task-7".into(),
                        title: "Task 7 review finished".into(),
                        body: "Two findings; see the task for details.".into(),
                        wake: false,
                    },
                )
                .unwrap();
            Ok(tool_call_input_stream(
                "read_file",
                &serde_json::json!({"paths":["fixture.txt"]}),
            ))
        } else {
            Ok(text_stream("integrated notice", StopReason::EndTurn))
        }
    }
}

#[tokio::test]
async fn running_session_receives_notice_at_next_boundary() {
    let temp = tempfile::tempdir().unwrap();
    std::fs::write(temp.path().join("fixture.txt"), "real file read").unwrap();
    let mut session = SessionConfig::with_id(temp.path(), "notice-boundary");
    session.dir = temp.path().join("sessions");
    let runs = SubagentRuns::new(session.id.clone(), 2, |_| {});
    runs.insert_snapshot_for_test(running_snapshot("agent-notice-boundary", true));
    let signal = mimir_tools::BoundarySignal::default();
    let notices = crate::runtime::notices::SessionNotices::new(signal.clone());
    let extensions = mimir_tools::Extensions::default();
    extensions.insert(signal);
    extensions.insert(notices.clone());
    let requests = Arc::new(Mutex::new(Vec::new()));
    let connection = test_connection();
    let builder = MimirAgentBuilder::new(
        session.clone(),
        crate::mcp::McpRuntime::empty(),
        mimir_tools::prompt_context::PromptContextRegistry::new(),
    )
    .with_tool_extensions(extensions)
    .with_test_provider(
        connection.provider_id(),
        connection.model(),
        connection.thinking_level_map().cloned(),
        Arc::new(NoticeDuringRequest {
            runs: runs.clone(),
            notices: notices.clone(),
            requests: requests.clone(),
        }),
    );
    let agent = Arc::new(
        builder
            .build_parent(ParentAgentBuild {
                connection: &connection,
                classifier_connection: None,
                mode: SessionMode::Build,
                trace_recorder: None,
                interactive: false,
                session_memory: Arc::new(mimir_memory::JsonlSessionStore::with_cwd(
                    session.dir.clone(),
                    temp.path(),
                )),
                subagents: Some(runs.clone()),
            })
            .unwrap(),
    );
    let mut stream = agent
        .run_stream(RunInput::new("Inspect fixture.txt").with_task_intent(TaskIntent::CodeTask));
    let mut delivered = Vec::new();
    while let Some(event) = tokio::time::timeout(TEST_TIMEOUT, stream.next())
        .await
        .expect("run progresses")
    {
        match event {
            SessionEvent::Turn(mimir_agent::TurnEvent::PluginNoticesDelivered { notices }) => {
                delivered.push(notices);
            }
            SessionEvent::Run(RunEvent::Complete(_)) => break,
            SessionEvent::Run(RunEvent::Error { message, .. }) => panic!("{message}"),
            _ => {}
        }
    }

    assert_eq!(delivered.len(), 1, "one delivery event");
    assert_eq!(delivered[0][0].plugin, "tracker");
    assert_eq!(delivered[0][0].title, "Task 7 review finished");
    assert!(notices.take().is_empty(), "delivery claimed the notice");
    let requests = requests.lock().unwrap();
    assert_eq!(requests.len(), 2);
    let boundary = requests[1]
        .messages
        .iter()
        .filter(|message| message.model_text().contains("<plugin_notices>"))
        .collect::<Vec<_>>();
    assert_eq!(
        boundary.len(),
        1,
        "notices and completions share one message"
    );
    let text = boundary[0].model_text();
    assert!(text.contains("<subagent_completions>"), "{text}");
    assert!(text.contains("<body>Two findings; see the task for details.</body>"));
    let mimir_types::Message::User(user) = boundary[0] else {
        panic!("boundary input is a hidden user message");
    };
    assert_eq!(boundary[0].display_text(), "");
    assert_eq!(
        user.details[mimir_types::USER_PLUGIN_NOTICES_KEY],
        serde_json::json!([{
            "plugin": "tracker",
            "name": "Tracker",
            "key": "task-7",
            "title": "Task 7 review finished",
            "wake": false,
        }])
    );
}
