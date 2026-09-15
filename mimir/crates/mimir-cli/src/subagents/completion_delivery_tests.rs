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
    let first = runs.take_pending_completion_input().unwrap();
    assert_eq!(
        first.subagent_completions().len(),
        COMPLETION_FOLLOW_UP_MAX_ITEMS
    );
    assert!(
        first
            .subagent_completions()
            .iter()
            .all(|c| c.agent_id() != "agent-0")
    );
    for completion in first.subagent_completions() {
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
    assert_eq!(
        runs.take_pending_completion_input()
            .unwrap()
            .subagent_completions()
            .len(),
        1
    );
    assert!(runs.take_pending_completion_input().is_none());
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
    assert!(runs.take_pending_completion_input().is_none());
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
    assert!(runs.take_pending_completion_input().is_none());
}
