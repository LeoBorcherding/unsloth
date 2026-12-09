//! A retained child must keep a usable tool lifetime after terminal recovery.

use super::*;

#[derive(Clone, Default)]
struct ToolAttemptProvider;

#[async_trait]
impl Provider for ToolAttemptProvider {
    fn name(&self) -> &'static str {
        "subagent-tool-recovery-test"
    }

    fn context_window(&self, _model: &str) -> u64 {
        TEST_CONTEXT_WINDOW
    }

    fn capabilities(&self, _model: &str) -> ProviderCapabilities {
        ProviderCapabilities {
            streaming: true,
            tool_use: true,
            ..ProviderCapabilities::default()
        }
    }

    async fn complete(&self, request: CompletionRequest) -> mimir_types::Result<CompletionStream> {
        if let Some(message @ mimir_types::Message::ToolResult(_)) = request.messages.last() {
            Ok(text_stream(&message.model_text(), StopReason::EndTurn))
        } else {
            Ok(tool_call_stream("RecoveryTool"))
        }
    }
}

#[derive(Clone)]
struct RecoveryTool {
    entered: mpsc::UnboundedSender<ToolContext>,
    executions: Arc<AtomicUsize>,
    block_first: bool,
    settled: CancellationToken,
}

#[async_trait]
impl Tool for RecoveryTool {
    fn name(&self) -> &'static str {
        "RecoveryTool"
    }

    fn input_schema(&self) -> serde_json::Value {
        serde_json::json!({"type": "object"})
    }

    async fn execute(&self, _input: serde_json::Value, context: &ToolContext) -> ToolResult {
        let call = self.executions.fetch_add(1, Ordering::SeqCst);
        self.entered.send(context.clone()).unwrap();
        let _settled = self.settled.clone().drop_guard();
        if self.block_first && call == 0 {
            std::future::pending::<()>().await;
        }
        ToolResult::success("tool completed")
    }
}

fn configure_tool_attempts(
    runs: &SubagentRuns,
    memory: Arc<mimir_memory::JsonlSessionStore>,
    tool: RecoveryTool,
    builds: Arc<AtomicUsize>,
) {
    runs.set_resolver(|request| {
        let mut resolved = launch(&request.attempt.description, false, 10);
        resolved.agent = request.agent;
        resolved.attempt = request.attempt.resolve(resolved.definition_timeout)?;
        Ok(resolved)
    });
    runs.set_builder(move |request| {
        builds.fetch_add(1, Ordering::SeqCst);
        let memory = Arc::clone(&memory);
        let tool = tool.clone();
        async move {
            let catalog = mimir_tools::ToolCatalog::new();
            catalog
                .add(
                    mimir_tools::ToolOwner::new("mimir.cli.test"),
                    Arc::new(tool),
                )
                .expect("recovery tool should register");
            Agent::builder()
                .provider(ToolAttemptProvider)
                .model("test-model")
                .session_id(request.run_id)
                .shared_memory(memory)
                .tool_catalog(catalog.view())
                .build()
                .map(Arc::new)
                .map_err(|error| error.to_string())
        }
    });
}

async fn reject_stale_call(
    mut context: ToolContext,
    executions: &AtomicUsize,
    memory: &mimir_memory::JsonlSessionStore,
) {
    assert!(context.cancel_token.is_cancelled());
    let broker = context
        .extensions
        .get::<mimir_agent::ToolInvocationBroker>()
        .unwrap();
    let pinned = broker.snapshot().get("RecoveryTool").unwrap().clone();
    // Isolate lifetime admission from the independent recursive-call prohibition,
    // but keep observation enabled: rejection must not publish cancelled calls.
    context.extensions = Extensions::default();
    let observations = mimir_agent::SessionObservationBroker::new();
    let events = Arc::new(Mutex::new(Vec::new()));
    let observed = events.clone();
    let registration = observations.observe(
        mimir_agent::ObservationOwner::native("stale-context-test"),
        move |observation| {
            observed.lock().unwrap().push(observation.event);
            async { Ok(()) }
        },
    );
    mimir_agent::SessionEventEmitter::activity(
        observations.clone(),
        context.session_id.clone(),
        "stale-context-test".into(),
    )
    .attach(&context);
    let path = memory.session_path(&context.session_id);
    let rows_before = tokio::fs::read(&path).await.unwrap();
    let before = executions.load(Ordering::SeqCst);
    let result = tokio::time::timeout(
        TEST_TIMEOUT,
        Box::pin(broker.invoke(pinned, serde_json::json!({}), context)),
    )
    .await
    .expect("stale tool context must not execute or wait");
    observations.drain().await;
    assert!(result.is_error, "{}", result.content);
    assert_eq!(executions.load(Ordering::SeqCst), before);
    assert_eq!(
        tokio::fs::read(path).await.unwrap(),
        rows_before,
        "rejected stale calls must not append durable started or finished rows"
    );
    assert!(
        events.lock().unwrap().is_empty(),
        "rejected stale calls must not emit tool lifecycle events"
    );
    registration.retire().await;
}

#[tokio::test]
async fn fresh_continued_and_reopened_children_execute_tools() {
    let memory = Arc::new(mimir_memory::JsonlSessionStore::temporary());
    let builds = Arc::new(AtomicUsize::new(0));
    let executions = Arc::new(AtomicUsize::new(0));
    let (entered, mut contexts) = mpsc::unbounded_channel();
    let tool = RecoveryTool {
        entered,
        executions: executions.clone(),
        block_first: false,
        settled: CancellationToken::new(),
    };
    let runs = SubagentRuns::new("tool-recovery", 1, |_| {});
    configure_tool_attempts(&runs, memory.clone(), tool.clone(), builds.clone());
    let handle = runs.launch(launch("fresh tools", false, 10)).unwrap().id;
    let first = wait_outcome(&runs, &handle).await;
    assert_eq!(first.result.as_deref(), Some("tool completed"));
    let stale = contexts.recv().await.unwrap();
    reject_stale_call(stale.clone(), &executions, &memory).await;

    runs.continue_handle(
        &handle,
        continuation_request(launch("continued tools", false, 10)),
    )
    .unwrap();
    let second = wait_outcome(&runs, &handle).await;
    assert_eq!(
        second.result.as_deref(),
        Some("tool completed"),
        "a successful terminal attempt must not retire the retained child's tools"
    );
    assert_eq!(builds.load(Ordering::SeqCst), 1);
    assert_eq!(executions.load(Ordering::SeqCst), 2);
    reject_stale_call(stale, &executions, &memory).await;
    reject_stale_call(contexts.recv().await.unwrap(), &executions, &memory).await;

    let record = runs
        .inner
        .state
        .lock()
        .unwrap()
        .assignments
        .durable(&handle)
        .unwrap();
    runs.retire_session_runtime().await.unwrap();
    let reopened = SubagentRuns::new("tool-recovery", 1, |_| {});
    reopened.restore(vec![record]);
    configure_tool_attempts(&reopened, memory.clone(), tool, builds.clone());
    reopened
        .continue_handle(
            &handle,
            continuation_request(launch("reopened tools", false, 10)),
        )
        .unwrap();
    let third = wait_outcome(&reopened, &handle).await;
    assert_eq!(third.result.as_deref(), Some("tool completed"));
    assert_eq!(builds.load(Ordering::SeqCst), 2);
    assert_eq!(executions.load(Ordering::SeqCst), 3);
    reject_stale_call(contexts.recv().await.unwrap(), &executions, &memory).await;
    reopened.retire_session_runtime().await.unwrap();
}

#[tokio::test]
async fn cancelled_child_settles_before_continuing_with_tools() {
    let memory = Arc::new(mimir_memory::JsonlSessionStore::temporary());
    let builds = Arc::new(AtomicUsize::new(0));
    let executions = Arc::new(AtomicUsize::new(0));
    let settled = CancellationToken::new();
    let (entered, mut contexts) = mpsc::unbounded_channel();
    let tool = RecoveryTool {
        entered,
        executions: executions.clone(),
        block_first: true,
        settled: settled.clone(),
    };
    let runs = SubagentRuns::new("cancelled-tool-recovery", 1, |_| {});
    configure_tool_attempts(&runs, memory.clone(), tool, builds.clone());
    let handle = runs.launch(launch("cancel tools", false, 10)).unwrap().id;
    let stale = tokio::time::timeout(TEST_TIMEOUT, contexts.recv())
        .await
        .unwrap()
        .unwrap();
    runs.stop(&handle, 1, ControlSource::Parent).unwrap();
    let stopped = wait_outcome(&runs, &handle).await;
    assert_eq!(stopped.snapshot.status, SubagentRunStatus::Stopped);
    assert!(
        settled.is_cancelled(),
        "terminal publication must follow tool settlement"
    );
    reject_stale_call(stale.clone(), &executions, &memory).await;

    runs.continue_handle(
        &handle,
        continuation_request(launch("tools after cancellation", false, 10)),
    )
    .unwrap();
    let continued = wait_outcome(&runs, &handle).await;
    assert_eq!(continued.result.as_deref(), Some("tool completed"));
    assert_eq!(builds.load(Ordering::SeqCst), 1);
    assert_eq!(executions.load(Ordering::SeqCst), 2);
    reject_stale_call(stale, &executions, &memory).await;
    runs.retire_session_runtime().await.unwrap();
}

async fn assert_retirement_closes_shared_child(evict: bool) {
    let runs = SubagentRuns::new("shared-child-retirement", 1, |_| {});
    let (built, mut children) = mpsc::unbounded_channel();
    let (entered, _contexts) = mpsc::unbounded_channel();
    let executions = Arc::new(AtomicUsize::new(0));
    let tool = RecoveryTool {
        entered,
        executions: executions.clone(),
        block_first: false,
        settled: CancellationToken::new(),
    };
    runs.set_builder(move |request| {
        let built = built.clone();
        let tool = tool.clone();
        async move {
            let tools = Arc::new(
                mimir_agent::ToolExecutionRuntime::new(
                    std::env::current_dir().unwrap(),
                    &request.run_id,
                    None,
                    None,
                )
                .unwrap(),
            );
            let catalog = mimir_tools::ToolCatalog::new();
            catalog
                .add(
                    mimir_tools::ToolOwner::new("mimir.cli.test"),
                    Arc::new(tool),
                )
                .unwrap();
            let broker = mimir_agent::ToolInvocationBroker::for_session(
                catalog.view(),
                mimir_agent::AgentInterception::default(),
                tools.clone(),
                SessionMode::Build,
            );
            let agent = Arc::new(
                Agent::builder()
                    .provider(RepeatingTextProvider::new("done", StopReason::EndTurn))
                    .model("test-model")
                    .session_id(request.run_id)
                    .tool_catalog(catalog.view())
                    .tool_runtime(tools.clone())
                    .build()
                    .unwrap(),
            );
            assert!(built.send((agent.clone(), tools, broker)).is_ok());
            Ok(agent)
        }
    });
    let handle = runs.launch(launch("retained child", false, 10)).unwrap().id;
    wait_outcome(&runs, &handle).await;
    let (agent, tools, broker) = children.recv().await.unwrap();
    drop(tools.try_configuration_guard().unwrap());
    let pinned = broker.snapshot().get("RecoveryTool").unwrap().clone();
    let result = Box::pin(broker.invoke(
        pinned.clone(),
        serde_json::json!({}),
        tools.context(CancellationToken::new(), Extensions::default()),
    ))
    .await;
    assert!(!result.is_error, "{}", result.content);
    assert_eq!(executions.load(Ordering::SeqCst), 1);

    if evict {
        for _ in 0..warm_agent_limit(1) {
            let next = runs.launch(launch("cache pressure", false, 10)).unwrap().id;
            wait_outcome(&runs, &next).await;
        }
        assert!(!warm_handles(&runs).contains(&handle));
    } else {
        runs.retire_session_runtime().await.unwrap();
    }
    assert!(
        tools.try_configuration_guard().is_err(),
        "actual retirement must close the injected runtime even with strong owners"
    );
    let result = Box::pin(broker.invoke(
        pinned,
        serde_json::json!({}),
        tools.context(CancellationToken::new(), Extensions::default()),
    ))
    .await;
    assert!(result.is_error, "retired child admitted a fresh tool call");
    assert_eq!(executions.load(Ordering::SeqCst), 1);
    assert_eq!(
        runs.outcome(&handle).unwrap().unwrap().result.as_deref(),
        Some("done")
    );
    drop(agent); // Keep a strong Agent, not only its runtime, alive through rejection.
    runs.retire_session_runtime().await.unwrap();
}

#[tokio::test]
async fn session_retirement_closes_strong_agent_and_shared_tool_runtime() {
    assert_retirement_closes_shared_child(false).await;
}

#[tokio::test]
async fn warm_eviction_closes_strong_agent_and_shared_tool_runtime() {
    assert_retirement_closes_shared_child(true).await;
}

#[tokio::test(start_paused = true)]
async fn session_retirement_retains_child_until_cleanup_retry() {
    let runs = SubagentRuns::new("retirement-retry", 1, |_| {});
    let tools = Arc::new(
        mimir_agent::ToolExecutionRuntime::new(
            std::env::current_dir().unwrap(),
            "retirement-retry",
            None,
            None,
        )
        .unwrap(),
    );
    let child_tools = tools.clone();
    runs.set_builder(move |_| {
        let tools = child_tools.clone();
        async move {
            Agent::builder()
                .provider(RepeatingTextProvider::new("done", StopReason::EndTurn))
                .model("test-model")
                .tool_runtime(tools)
                .build()
                .map(Arc::new)
                .map_err(|error| error.to_string())
        }
    });
    let handle = runs
        .launch(launch("retry retirement", false, 10))
        .unwrap()
        .id;
    wait_outcome(&runs, &handle).await;
    let agent = runs
        .retained_agent_probe_for_memory_diagnostic(&handle)
        .unwrap();
    wait_for_agent_owner_count(&agent, 1).await;
    let held = tools.try_configuration_guard().unwrap();
    let error = runs.retire_session_runtime().await.unwrap_err();
    assert!(error.contains("TimedOut"), "{error}");
    assert!(
        agent.upgrade().is_some(),
        "failed cleanup must retain its session owner"
    );
    assert!(!runs.session_runtime_is_retired());
    assert!(
        runs.settle_protected_request().await.is_err(),
        "terminal child status is not completed cleanup"
    );
    assert!(
        agent.upgrade().is_some(),
        "request cleanup must retain the failed child owner"
    );
    drop(held);
    assert!(
        tools.try_configuration_guard().is_err(),
        "failed retirement is sticky"
    );
    let request_boundary = runs.settle_protected_request().await.unwrap();
    assert!(agent.upgrade().is_none());
    drop(request_boundary);
    runs.retire_session_runtime().await.unwrap();
    assert!(agent.upgrade().is_none());
    assert!(runs.session_runtime_is_retired());
}
