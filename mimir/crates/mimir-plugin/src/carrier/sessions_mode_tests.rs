use super::*;

fn configuration(mode: wit::Mode) -> wit::Configuration {
    wit::Configuration {
        preserve_thinking: None,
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
    /// Counts releases and holds each until notified.
    release: Option<(
        Arc<std::sync::atomic::AtomicUsize>,
        Arc<tokio::sync::Notify>,
    )>,
}

impl InspectionSession {
    fn view_state(&self) -> wit::ViewState {
        wit::ViewState {
            info: wit::SessionInfo {
                id: self.id.clone(),
                cwd: ".".into(),
                title: None,
                live: true,
                updated_at: None,
            },
            configuration: self.queued.clone(),
            selection_unavailable: None,
            running_configuration: None,
            execution_preparation: None,
            active_request: Some("executing-request".into()),
            requests: vec![],
            todos: None,
            plan: None,
            goal: None,
            goal_controls: wit::GoalControls {
                revision: "test".into(),
                actions: vec![],
            },
            user_request: None,
        }
    }
}

/// Supports state inspection and counted release; reaching any other method
/// fails the test.
#[async_trait::async_trait]
impl PluginSession for InspectionSession {
    async fn files(
        &self,
        _: String,
        _: u32,
        _: tokio_util::sync::CancellationToken,
    ) -> Result<wit::FilePage, SessionError> {
        unreachable!("not exercised")
    }
    async fn models(&self) -> Result<Vec<wit::ProviderChoice>, SessionError> {
        unreachable!("not exercised")
    }
    async fn refresh_models(&self) -> Result<Vec<wit::ProviderChoice>, SessionError> {
        unreachable!("not exercised")
    }
    fn mcp_inventory(&self) -> Result<wit::McpInventory, wit::McpError> {
        unreachable!("not exercised")
    }
    async fn mcp_apply(&self, _: String) -> Result<wit::McpOperation, wit::McpError> {
        unreachable!("not exercised")
    }
    async fn mcp_reconnect(
        &self,
        _: String,
        _: Option<String>,
    ) -> Result<wit::McpOperation, wit::McpError> {
        unreachable!("not exercised")
    }
    fn mcp_inspect_operation(
        &self,
        _: String,
    ) -> Result<wit::McpOperationInspection, wit::McpError> {
        unreachable!("not exercised")
    }
    fn mcp_edit(
        &self,
        _: &str,
        _: &str,
    ) -> Result<Arc<dyn crate::session_control::PluginMcpEdit>, wit::McpError> {
        unreachable!("not exercised")
    }
    fn quiescence(&self) -> Result<wit::Quiescence, SessionError> {
        unreachable!("not exercised")
    }
    async fn close_if_quiescent(&self, _: u64) -> Result<wit::Retirement, SessionError> {
        unreachable!("not exercised")
    }
    fn approval_details(&self, _: &str) -> Result<Option<wit::ApprovalDetails>, SessionError> {
        Ok(None)
    }

    async fn state(&self) -> Result<wit::ViewState, SessionError> {
        tokio::task::yield_now().await;
        Ok(self.view_state())
    }
    async fn release(self: Arc<Self>) -> Result<(), String> {
        let (releases, finish) = self.release.as_ref().expect("release is not exercised");
        releases.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        finish.notified().await;
        Err("cleanup report".into())
    }
    fn commands(&self) -> Result<Vec<crate::human_commands::Descriptor>, SessionError> {
        unreachable!("not exercised")
    }
    fn command(
        &self,
        _: String,
        _: String,
        _: tokio_util::sync::CancellationToken,
    ) -> futures::future::BoxFuture<'static, Result<wit::CommandResult, SessionError>> {
        unreachable!("not exercised")
    }
    async fn tools(
        self: Arc<Self>,
        _: crate::ToolCallContext,
    ) -> Result<crate::ToolInvocation, String> {
        unreachable!("not exercised")
    }
    async fn attach_mcp(
        self: Arc<Self>,
        _: Vec<wit::McpServer>,
        _: tokio_util::sync::CancellationToken,
    ) -> Result<Option<Arc<dyn crate::session_control::PluginMcpAttachment>>, SessionError> {
        unreachable!("not exercised")
    }
    fn open_view(
        &self,
        _: wit::ViewDetail,
    ) -> Result<Box<dyn crate::session_control::SessionView>, SessionError> {
        unreachable!("not exercised")
    }
    async fn read_entries(&self, _: wit::EntrySelection) -> Result<wit::EntryPage, SessionError> {
        unreachable!("not exercised")
    }
    async fn public_entry(
        &self,
        _: wit::JournalCut,
        _: String,
        _: tokio::sync::mpsc::Sender<String>,
        _: tokio_util::sync::CancellationToken,
    ) -> Result<(), SessionError> {
        unreachable!("not exercised")
    }
    async fn context_snapshot(
        &self,
        _: wit::ContextSelection,
    ) -> Result<wit::ContextSnapshot, SessionError> {
        unreachable!("not exercised")
    }
    fn skills(&self) -> Result<Vec<wit::SkillDescription>, SessionError> {
        unreachable!("not exercised")
    }
    fn subagents(&self) -> Result<Vec<wit::SubagentDescription>, SessionError> {
        unreachable!("not exercised")
    }
    async fn inspect_extensions(
        &self,
        _: Option<String>,
    ) -> Result<wit::ExtensionInspection, SessionError> {
        unreachable!("not exercised")
    }
    async fn reload_plugins(&self, _: String) -> Result<wit::PluginReloadStatus, SessionError> {
        unreachable!("not exercised")
    }
    async fn submitted_request(&self, _: String) -> Result<Option<String>, SessionError> {
        unreachable!("not exercised")
    }
    async fn prompt(
        &self,
        _: wit::Input,
        _: wit::Delivery,
        _: Option<String>,
    ) -> Result<String, SessionError> {
        unreachable!("not exercised")
    }
    async fn steer_prompt(&self, _: wit::Input, _: Option<String>) -> Result<String, SessionError> {
        unreachable!("not exercised")
    }
    fn pending_follow_ups(&self) -> Result<Vec<wit::PendingFollowUp>, SessionError> {
        unreachable!("not exercised")
    }
    fn steer(&self, _: String) -> Result<(), SessionError> {
        unreachable!("not exercised")
    }
    fn notify(&self, _: &str, _: &str, _: wit::Notice) -> Result<(), SessionError> {
        unreachable!("not exercised")
    }
    async fn configure(
        &self,
        _: wit::ConfigurationChange,
    ) -> Result<wit::Configuration, SessionError> {
        unreachable!("not exercised")
    }
    async fn decide_plan(
        &self,
        _: String,
        _: String,
        _: wit::PlanStatus,
        _: wit::PlanDecision,
    ) -> Result<Option<String>, SessionError> {
        unreachable!("not exercised")
    }
    async fn change_goal(
        &self,
        _: String,
        _: wit::GoalChange,
    ) -> Result<Option<String>, SessionError> {
        unreachable!("not exercised")
    }
    fn answer(&self, _: &str, _: &str, _: Vec<wit::Answer>) -> Result<(), SessionError> {
        unreachable!("not exercised")
    }
    async fn withdraw(&self, _: &str) -> Result<bool, SessionError> {
        unreachable!("not exercised")
    }
    async fn cancel_request(&self, _: &str) -> Result<bool, SessionError> {
        unreachable!("not exercised")
    }
    fn cancel_all(&self) {
        unreachable!("not exercised")
    }
    async fn children(&self) -> Result<Vec<wit::ChildInfo>, SessionError> {
        unreachable!("not exercised")
    }
    fn child_outcome(&self, _: &str, _: u32) -> Result<Option<wit::ChildOutcome>, SessionError> {
        unreachable!("not exercised")
    }
    fn steer_child(
        &self,
        _: &str,
        _: u32,
        _: String,
        _: wit::ControlSource,
    ) -> Result<wit::ChildControl, SessionError> {
        unreachable!("not exercised")
    }
    fn stop_child(
        &self,
        _: &str,
        _: u32,
        _: wit::ControlSource,
    ) -> Result<wit::ChildControl, SessionError> {
        unreachable!("not exercised")
    }
    fn terminals(&self) -> Result<Vec<wit::TerminalInfo>, SessionError> {
        unreachable!("not exercised")
    }
    fn terminal_tail(&self, _: &str, _: u32) -> Result<Option<String>, SessionError> {
        unreachable!("not exercised")
    }
    async fn stop_terminal(&self, _: &str) -> Result<bool, SessionError> {
        unreachable!("not exercised")
    }
}

#[tokio::test]
async fn state_projects_only_the_querying_tools_mode() {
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
                release: None,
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
                let state = store
                    .run_concurrent(async |accessor| {
                        HasSelf::state(
                            accessor,
                            Resource::new_borrow(handle.rep()),
                            Resource::new_borrow(context.rep()),
                        )
                        .await
                        .unwrap()
                    })
                    .await
                    .unwrap();
                assert_eq!(state.info.id, id);
                assert_eq!(state.active_request.as_deref(), Some("executing-request"));
                assert_eq!(state.configuration.mode, expected);
                assert_eq!(state.configuration.provider, session.queued.provider);
                assert_eq!(state.configuration.model, session.queued.model);
                assert_eq!(state.configuration.reasoning, session.queued.reasoning);
                assert_eq!(session.state().await.unwrap().configuration.mode, queued);
            }
            store.data_mut().session_handles.remove(&handle.rep());
        }
        store.data_mut().finish_call(tool.rep());
        store.data_mut().finish_call(frontend.rep());
    }
    runtime.shutdown().await;
}

#[tokio::test]
async fn close_awaits_one_owned_release_and_later_calls_report_closed() {
    use wit::{HostSession, HostSessionWithStore};

    let plugin = crate::PluginRuntime::new(None).unwrap();
    let (state, runtime) = super::super::contract_tests::store().await;
    let mut store = wasmtime::Store::new(&plugin.engine, state);
    let releases = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let finish = Arc::new(tokio::sync::Notify::new());
    let handle = attach(
        store.data_mut(),
        Arc::new(InspectionSession {
            id: "closing".into(),
            queued: configuration(wit::Mode::Build),
            release: Some((releases.clone(), finish.clone())),
        }),
    )
    .unwrap();
    let operation = super::super::contract_tests::operation(store.data());
    let frontend = store
        .data_mut()
        .begin_call(operation, None, None, None, None, None);
    let (first, second) = store
        .run_concurrent(async |accessor| {
            let close = |accessor| {
                HasSelf::close(
                    accessor,
                    Resource::new_borrow(handle.rep()),
                    Resource::new_borrow(frontend.rep()),
                )
            };
            let first = close(accessor);
            let second = close(accessor);
            let release = async {
                while releases.load(std::sync::atomic::Ordering::SeqCst) == 0 {
                    tokio::task::yield_now().await;
                }
                finish.notify_one();
            };
            let (first, second, ()) = futures::join!(first, second, release);
            (first, second)
        })
        .await
        .unwrap();
    for result in [first, second] {
        assert!(
            matches!(result, Err(SessionError::Failed(ref message)) if message == "cleanup report"),
            "every closer receives the one release result: {result:?}"
        );
    }
    assert_eq!(releases.load(std::sync::atomic::Ordering::SeqCst), 1);
    assert!(matches!(
        HostSession::skills(store.data_mut(), Resource::new_borrow(handle.rep())),
        Err(SessionError::Closed)
    ));
    HostSession::drop(store.data_mut(), Resource::new_own(handle.rep())).unwrap();
    assert_eq!(
        releases.load(std::sync::atomic::Ordering::SeqCst),
        1,
        "dropping a closed handle does not release again"
    );
    store.data_mut().finish_call(frontend.rep());
    runtime.shutdown().await;
}
