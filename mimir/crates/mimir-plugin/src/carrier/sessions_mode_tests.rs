use super::*;

fn configuration(mode: wit::Mode) -> wit::Configuration {
    wit::Configuration {
        provider: Some("queued-provider".into()),
        model: Some("queued-model".into()),
        reasoning: Some("queued-reasoning".into()),
        mode,
    }
}

fn begin_tool(store: &mut GuestStore, mode: mimir_types::SessionMode) -> CallContext {
    let operation = super::super::contract_tests::operation(store).call(
        "contributed-tool",
        1,
        None,
        tokio_util::sync::CancellationToken::new(),
        None,
    );
    let tool = mimir_tools::ToolContext {
        working_dir: std::path::PathBuf::from("."),
        session_id: "querying-session".into(),
        cancel_token: tokio_util::sync::CancellationToken::new(),
        tool_call_id: Some("parent-tool".into()),
        invocation_id: Some("invocation".into()),
        invocation_deadline: None,
        session_mode: mode,
        tool_runtime: mimir_tools::ToolRuntimeState::default(),
        extensions: mimir_tools::Extensions::default(),
    };
    store.begin_call(operation, Some(tool), None, None, None, None)
}

#[tokio::test]
async fn querying_tool_projects_only_its_executing_mode_in_both_directions() {
    let (mut store, runtime) = super::super::contract_tests::store().await;
    for (executing, queued, expected) in [
        (
            mimir_types::SessionMode::Plan,
            wit::Mode::Build,
            wit::Mode::Plan,
        ),
        (
            mimir_types::SessionMode::Build,
            wit::Mode::Plan,
            wit::Mode::Build,
        ),
    ] {
        let context = begin_tool(&mut store, executing);
        let captured = executing_mode(&store, &context).unwrap();
        let pending = configuration(queued);
        let mut projected = pending.clone();
        project_executing_mode("querying-session", &mut projected, captured);
        assert_eq!(projected.mode, expected);
        assert_eq!(projected.provider, pending.provider);
        assert_eq!(projected.model, pending.model);
        assert_eq!(projected.reasoning, pending.reasoning);
        assert_eq!(pending.mode, queued, "projection mutated queued settings");
        store.finish_call(context.rep());
    }
    runtime.shutdown().await;
}

#[tokio::test]
async fn ordinary_inspection_and_other_sessions_keep_queued_mode() {
    let (mut store, runtime) = super::super::contract_tests::store().await;
    let operation = super::super::contract_tests::operation(&store);
    let frontend = store.begin_call(operation, None, None, None, None, None);
    let captured = executing_mode(&store, &frontend).unwrap();
    assert!(captured.is_none());
    let mut ordinary = configuration(wit::Mode::Build);
    project_executing_mode("querying-session", &mut ordinary, captured);
    assert_eq!(ordinary.mode, wit::Mode::Build);
    store.finish_call(frontend.rep());

    let tool = begin_tool(&mut store, mimir_types::SessionMode::Plan);
    for id in ["other-session", "querying-session-suffix"] {
        let mut other = configuration(wit::Mode::Build);
        project_executing_mode(id, &mut other, executing_mode(&store, &tool).unwrap());
        assert_eq!(other.mode, wit::Mode::Build, "mode leaked to {id}");
    }
    store.finish_call(tool.rep());
    runtime.shutdown().await;
}

#[tokio::test]
async fn mode_capture_is_call_local_owned_and_rejects_expired_contexts() {
    let (mut store, runtime) = super::super::contract_tests::store().await;
    let plan = begin_tool(&mut store, mimir_types::SessionMode::Plan);
    let build = begin_tool(&mut store, mimir_types::SessionMode::Build);
    let captured_plan = executing_mode(&store, &plan).unwrap();
    let captured_build = executing_mode(&store, &build).unwrap();
    store.finish_call(plan.rep());
    assert!(matches!(
        executing_mode(&store, &plan),
        Err(SessionError::Invalid(message)) if message == "call context has expired"
    ));
    // Captures contain no store borrow, so asynchronous session reads can use
    // their own invocation's mode even with another callback admitted meanwhile.
    let mut plan_configuration = configuration(wit::Mode::Build);
    project_executing_mode("querying-session", &mut plan_configuration, captured_plan);
    assert_eq!(plan_configuration.mode, wit::Mode::Plan);
    let mut build_configuration = configuration(wit::Mode::Plan);
    project_executing_mode("querying-session", &mut build_configuration, captured_build);
    assert_eq!(build_configuration.mode, wit::Mode::Build);
    store.finish_call(build.rep());
    let cancel = tokio_util::sync::CancellationToken::new();
    let operation = super::super::contract_tests::operation(&store).call(
        "contributed-tool",
        2,
        None,
        cancel.clone(),
        None,
    );
    let cancelled = store.begin_call(operation, None, None, None, None, None);
    cancel.cancel();
    assert!(matches!(
        executing_mode(&store, &cancelled),
        Err(SessionError::Cancelled)
    ));
    store.finish_call(cancelled.rep());
    runtime.shutdown().await;
}

/// Only inspection is supported: the carrier must not mutate session state.
struct InspectionSession {
    id: String,
    queued: wit::Configuration,
}

#[async_trait::async_trait]
impl PluginSession for InspectionSession {
    async fn status(&self) -> Result<wit::SessionStatus, SessionError> {
        tokio::task::yield_now().await;
        Ok(wit::SessionStatus {
            info: wit::SessionInfo {
                id: self.id.clone(),
                cwd: ".".into(),
                title: None,
                live: true,
            },
            configuration: self.queued.clone(),
            active_request: Some("executing-request".into()),
            requests: vec![],
            goal: None,
            user_request: None,
        })
    }

    async fn snapshot(&self) -> Result<wit::Snapshot, SessionError> {
        let status = self.status().await?;
        Ok(wit::Snapshot {
            info: status.info,
            configuration: status.configuration,
            active_request: status.active_request,
            requests: status.requests,
            messages: vec![],
            skills: vec![],
            plan: None,
            goal: status.goal,
            user_request: status.user_request,
        })
    }

    fn commands(&self) -> Result<Vec<crate::human_commands::Descriptor>, SessionError> {
        unreachable!("inspection cannot invoke commands")
    }
    async fn command(
        &self,
        _: String,
        _: String,
        _: tokio_util::sync::CancellationToken,
    ) -> Result<wit::CommandResult, SessionError> {
        unreachable!("inspection cannot invoke commands")
    }
    async fn tools(
        self: Arc<Self>,
        _: crate::ToolCallContext,
    ) -> Result<crate::ToolInvocation, String> {
        unreachable!("inspection cannot invoke tools")
    }
    async fn attach_mcp(
        self: Arc<Self>,
        _: Vec<wit::McpServer>,
        _: tokio_util::sync::CancellationToken,
    ) -> Result<Option<Arc<dyn crate::session_control::PluginMcpAttachment>>, SessionError> {
        unreachable!("inspection cannot attach MCP")
    }
    async fn release(self: Arc<Self>) -> Result<(), String> {
        unreachable!("inspection cannot release a session")
    }
    async fn read_messages(
        &self,
        _: wit::MessageSelection,
    ) -> Result<wit::MessagePage, SessionError> {
        unreachable!("inspection cannot read message pages")
    }
    async fn context_snapshot(
        &self,
        _: wit::ContextSelection,
    ) -> Result<wit::ContextSnapshot, SessionError> {
        unreachable!("inspection cannot read model context")
    }
    fn subscribe(
        &self,
        _: wit::EventDetail,
    ) -> Result<tokio::sync::mpsc::Receiver<wit::Event>, SessionError> {
        unreachable!("inspection cannot subscribe")
    }
    async fn prompt(&self, _: wit::Input, _: wit::Delivery) -> Result<String, SessionError> {
        unreachable!("inspection cannot prompt")
    }
    fn steer(&self, _: String) -> Result<(), SessionError> {
        unreachable!("inspection cannot steer")
    }
    fn notify(&self, _: &str, _: &str, _: wit::Notice) -> Result<(), SessionError> {
        unreachable!("inspection cannot notify")
    }
    async fn configure(
        &self,
        _: wit::ConfigurationChange,
    ) -> Result<wit::Configuration, SessionError> {
        unreachable!("inspection cannot change queued settings")
    }
    async fn decide_plan(
        &self,
        _: String,
        _: wit::PlanDecision,
    ) -> Result<Option<String>, SessionError> {
        unreachable!("inspection cannot decide a plan")
    }
    async fn change_goal(&self, _: wit::GoalChange) -> Result<Option<String>, SessionError> {
        unreachable!("inspection cannot change goals")
    }
    fn answer(&self, _: &str, _: Vec<wit::Answer>) -> Result<(), SessionError> {
        unreachable!("inspection cannot answer")
    }
    async fn cancel_request(&self, _: &str) -> Result<bool, SessionError> {
        unreachable!("inspection cannot cancel requests")
    }
    fn cancel_all(&self) {
        unreachable!("inspection cannot cancel work")
    }
}

#[tokio::test]
async fn status_and_snapshot_agree_for_callbacks_and_ordinary_inspection() {
    use wit::HostSessionWithStore;

    let plugin = crate::PluginRuntime::new(None).unwrap();
    let (state, runtime) = super::super::contract_tests::store().await;
    let mut store = wasmtime::Store::new(&plugin.engine, state);
    for (executing, queued, projected) in [
        (
            mimir_types::SessionMode::Plan,
            wit::Mode::Build,
            wit::Mode::Plan,
        ),
        (
            mimir_types::SessionMode::Build,
            wit::Mode::Plan,
            wit::Mode::Build,
        ),
    ] {
        let tool = begin_tool(store.data_mut(), executing);
        let operation = super::super::contract_tests::operation(store.data());
        let frontend = store
            .data_mut()
            .begin_call(operation, None, None, None, None, None);
        for id in [
            "querying-session",
            "other-session",
            "querying-session-suffix",
        ] {
            let session = Arc::new(InspectionSession {
                id: id.into(),
                queued: configuration(queued),
            });
            let handle = attach(store.data_mut(), session.clone()).unwrap();
            // Read as a frontend both before and after the tool callback. The
            // callback's view must not leak into subsequent ordinary inspection.
            for (context, expected) in [
                (&frontend, queued),
                (
                    &tool,
                    if id == "querying-session" {
                        projected
                    } else {
                        queued
                    },
                ),
                (&frontend, queued),
            ] {
                let (status, snapshot) = store
                    .run_concurrent(async |accessor| {
                        let status = HasSelf::status(
                            accessor,
                            Resource::new_borrow(handle.rep()),
                            Resource::new_borrow(context.rep()),
                        )
                        .await
                        .unwrap();
                        let snapshot = HasSelf::snapshot(
                            accessor,
                            Resource::new_borrow(handle.rep()),
                            Resource::new_borrow(context.rep()),
                        )
                        .await
                        .unwrap();
                        (status, snapshot)
                    })
                    .await
                    .unwrap();
                assert_eq!(status.info.id, id);
                assert_eq!(snapshot.info.id, id);
                assert_eq!(status.active_request, snapshot.active_request);
                assert_eq!(status.active_request.as_deref(), Some("executing-request"));
                for configuration in [status.configuration, snapshot.configuration] {
                    assert_eq!(configuration.mode, expected);
                    assert_eq!(configuration.provider, session.queued.provider);
                    assert_eq!(configuration.model, session.queued.model);
                    assert_eq!(configuration.reasoning, session.queued.reasoning);
                }
                assert_eq!(session.status().await.unwrap().configuration.mode, queued);
            }
            store.data_mut().session_handles.remove(&handle.rep());
        }
        store.data_mut().finish_call(tool.rep());
        store.data_mut().finish_call(frontend.rep());
    }
    runtime.shutdown().await;
}
