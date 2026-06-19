use cersei::provider::{CompletionRequest, CompletionStream, Provider, ProviderCapabilities};
use cersei::tools::permissions::{
    PathAccess, PermissionDecision, PermissionRequest, PermissionTarget,
};
use cersei::tools::{PermissionLevel, ToolCategory, ToolUseScope};

use crate::app::events::{AppEvent, Event};
use crate::session::{SessionConfig, ThinkingEffort, ToolProfile};

use super::{
    permission_policy_for_session,
    prompt::build_system_prompt,
    provider::ContextWindowOverrideProvider,
    runtime::{mimir_permission_policy, mimir_runtime_options},
    thinking_budget_for_capabilities,
    tools::mimir_toolset,
};

struct TestProvider;

fn mimir_tools(session: &SessionConfig) -> Vec<Box<dyn cersei::tools::Tool>> {
    mimir_toolset(session).tools
}

#[cersei::prelude::async_trait]
impl Provider for TestProvider {
    #[expect(
        clippy::unnecessary_literal_bound,
        reason = "the provider trait fixes this lifetime in its signature"
    )]
    fn name(&self) -> &str {
        "test"
    }

    fn context_window(&self, _model: &str) -> u64 {
        128_000
    }

    fn capabilities(&self, _model: &str) -> ProviderCapabilities {
        ProviderCapabilities::default()
    }

    async fn complete(
        &self,
        _request: CompletionRequest,
    ) -> cersei::types::Result<CompletionStream> {
        let (_tx, rx) = tokio::sync::mpsc::channel(1);
        Ok(CompletionStream::new(rx))
    }
}

#[test]
fn context_window_override_provider_returns_configured_window() {
    let provider = ContextWindowOverrideProvider {
        inner: Box::new(TestProvider),
        context_window: 200_000,
    };

    assert_eq!(provider.name(), "test");
    assert_eq!(provider.context_window("any-model"), 200_000);
    assert!(!provider.capabilities("any-model").streaming);
}

#[test]
fn thinking_effort_off_does_not_set_budget() {
    let capabilities = ProviderCapabilities {
        thinking: true,
        ..Default::default()
    };

    assert_eq!(
        thinking_budget_for_capabilities(ThinkingEffort::Off, capabilities),
        None
    );
}

#[test]
fn thinking_effort_sets_budget_only_when_supported() {
    let supported = ProviderCapabilities {
        thinking: true,
        ..Default::default()
    };
    let unsupported = ProviderCapabilities::default();

    assert_eq!(
        thinking_budget_for_capabilities(ThinkingEffort::High, supported),
        Some(cersei::EffortLevel::High.thinking_budget_tokens())
    );
    assert_eq!(
        thinking_budget_for_capabilities(ThinkingEffort::High, unsupported),
        None
    );
}

#[test]
fn tools_include_skill_todo_and_submit_plan() {
    let session = SessionConfig::with_id(tempfile::tempdir().unwrap().path(), "session-a");
    let tools = mimir_tools(&session);

    assert!(tools.iter().any(|tool| tool.name() == "Skill"));
    assert!(
        tools
            .iter()
            .any(|tool| tool.name() == cersei::tools::tool_names::TODO_WRITE)
    );
    assert!(
        tools
            .iter()
            .any(|tool| tool.name() == cersei::tools::tool_names::SUBMIT_PLAN)
    );
}

#[test]
fn normal_mode_keeps_broad_code_discovery_tools() {
    let session = SessionConfig::with_id(tempfile::tempdir().unwrap().path(), "session-a");
    let tools = mimir_tools(&session);

    assert!(tools.iter().any(|tool| {
        tool.name() == cersei::tools::tool_names::GREP
            && tool.use_scope() == ToolUseScope::DefaultModeOnly
    }));
    assert!(tools.iter().any(|tool| {
        tool.name() == cersei::tools::tool_names::GLOB
            && tool.use_scope() == ToolUseScope::DefaultModeOnly
    }));
    assert!(
        tools
            .iter()
            .any(|tool| tool.name() == cersei::tools::tool_names::CODE_SEARCH
                && tool.use_scope() == ToolUseScope::DefaultModeOnly)
    );
}

#[test]
fn graph_profile_uses_graph_tools_for_discovery() {
    let mut session = SessionConfig::with_id(tempfile::tempdir().unwrap().path(), "session-a");
    session.tool_profile = ToolProfile::Graph;

    let toolset = mimir_toolset(&session);
    assert_eq!(toolset.profile, ToolProfile::Graph);
    assert!(
        toolset
            .active_names
            .contains(&cersei::tools::tool_names::GRAPH_FIND_CODE.to_string())
    );
    let tools = toolset.tools;

    assert!(
        !tools
            .iter()
            .any(|tool| tool.name() == cersei::tools::tool_names::GREP)
    );
    assert!(
        !tools
            .iter()
            .any(|tool| tool.name() == cersei::tools::tool_names::GLOB)
    );
    assert!(
        !tools
            .iter()
            .any(|tool| tool.name() == cersei::tools::tool_names::CODE_SEARCH)
    );
    assert!(
        tools
            .iter()
            .any(|tool| tool.name() == cersei::tools::tool_names::GRAPH_FIND_CODE)
    );
    assert!(
        tools
            .iter()
            .any(|tool| tool.name() == cersei::tools::tool_names::GRAPH_SEARCH_TEXT)
    );
    assert!(
        tools
            .iter()
            .any(|tool| tool.name() == cersei::tools::tool_names::GRAPH_TRACE_SYMBOL)
    );
    assert!(
        tools
            .iter()
            .any(|tool| tool.name() == cersei::tools::tool_names::GRAPH_OPEN_SYMBOL)
    );
    assert_eq!(
        tools
            .iter()
            .filter(|tool| tool.use_scope() == ToolUseScope::GraphModeOnly)
            .count(),
        4
    );
    assert_eq!(tools[0].name(), cersei::tools::tool_names::GRAPH_FIND_CODE);
    assert_eq!(
        tools[1].name(),
        cersei::tools::tool_names::GRAPH_TRACE_SYMBOL
    );
}

#[test]
fn graph_profile_keeps_exact_file_and_edit_tools() {
    let mut session = SessionConfig::with_id(tempfile::tempdir().unwrap().path(), "session-a");
    session.tool_profile = ToolProfile::Graph;

    let tools = mimir_tools(&session);

    assert!(
        tools
            .iter()
            .any(|tool| tool.name() == cersei::tools::tool_names::READ)
    );
    assert!(
        tools
            .iter()
            .any(|tool| tool.name() == cersei::tools::tool_names::EDIT)
    );
    assert!(
        tools
            .iter()
            .any(|tool| tool.name() == cersei::tools::tool_names::APPLY_PATCH)
    );
    assert!(
        tools
            .iter()
            .any(|tool| tool.name() == cersei::tools::tool_names::BASH)
    );
}

#[test]
fn normal_mode_uses_mimir_runtime_defaults() {
    let session = SessionConfig::with_id(tempfile::tempdir().unwrap().path(), "session-a");

    let options = mimir_runtime_options(&session);

    assert_eq!(options.tool_result_budget, None);
    assert_eq!(options.effective_tool_result_budget(), 50_000);
}

#[test]
fn graph_profile_uses_mimir_runtime_defaults() {
    let mut session = SessionConfig::with_id(tempfile::tempdir().unwrap().path(), "session-a");
    session.tool_profile = ToolProfile::Graph;

    let options = mimir_runtime_options(&session);

    assert_eq!(options.tool_result_budget, None);
    assert_eq!(options.effective_tool_result_budget(), 50_000);
}

#[tokio::test]
async fn mimir_permission_policy_sends_typed_approval_request() {
    let (sender, mut receiver) = tokio::sync::mpsc::unbounded_channel();
    let policy = mimir_permission_policy(Some(sender));
    let request = write_permission_request();

    let decision_task = tokio::spawn(async move { policy.check(&request).await });
    let Event::App(AppEvent::PermissionRequested {
        request,
        respond_to,
    }) = receiver.recv().await.expect("permission request event")
    else {
        panic!("expected permission request event");
    };

    assert_eq!(request.tool_name, "Edit");
    respond_to
        .send(PermissionDecision::AllowForSession)
        .unwrap();
    assert!(matches!(
        decision_task.await.unwrap(),
        PermissionDecision::AllowForSession
    ));
}

#[tokio::test]
async fn session_permission_policy_uses_mimir_by_default() {
    let session = SessionConfig::with_id(tempfile::tempdir().unwrap().path(), "session-a");
    let (sender, mut receiver) = tokio::sync::mpsc::unbounded_channel();
    let policy = permission_policy_for_session(&session, Some(sender));
    let request = write_permission_request();

    let decision_task = tokio::spawn(async move { policy.check(&request).await });
    let Some(Event::App(AppEvent::PermissionRequested { respond_to, .. })) = receiver.recv().await
    else {
        panic!("expected permission request event");
    };
    respond_to.send(PermissionDecision::Allow).unwrap();
    assert!(matches!(
        decision_task.await.unwrap(),
        PermissionDecision::Allow
    ));
}

#[tokio::test]
async fn session_permission_policy_uses_allow_all_in_yolo() {
    let mut session = SessionConfig::with_id(tempfile::tempdir().unwrap().path(), "session-a");
    session.yolo = true;
    let (sender, mut receiver) = tokio::sync::mpsc::unbounded_channel();
    let policy = permission_policy_for_session(&session, Some(sender));

    assert!(matches!(
        policy.check(&write_permission_request()).await,
        PermissionDecision::Allow
    ));
    assert!(receiver.try_recv().is_err());
}

fn write_permission_request() -> PermissionRequest {
    PermissionRequest {
        id: "call-1".to_string(),
        session_id: "session-a".to_string(),
        permission_scope_id: "scope-a".to_string(),
        working_dir: std::env::current_dir().unwrap_or_default(),
        tool_name: "Edit".to_string(),
        tool_category: ToolCategory::FileSystem,
        permission_level: PermissionLevel::Write,
        tool_input: serde_json::json!({ "file_path": "sample.txt" }),
        targets: vec![PermissionTarget::path("sample.txt", PathAccess::Write)],
        preview: None,
        description: "edit file".to_string(),
    }
}

#[test]
fn plan_delegate_is_not_in_mimir_toolset() {
    let session = SessionConfig::with_id(tempfile::tempdir().unwrap().path(), "session-a");
    let tools = mimir_tools(&session);
    let visible = tools
        .iter()
        .filter(|tool| {
            tool.is_available() && tool.use_scope() == cersei::tools::ToolUseScope::AllModes
        })
        .map(|tool| tool.name())
        .collect::<Vec<_>>();

    assert!(!visible.contains(&"PlanDelegate"));
    assert!(!tools.iter().any(|tool| tool.name() == "PlanDelegate"));
}

#[tokio::test]
async fn system_prompt_uses_mimir_context() {
    let tmp = tempfile::tempdir().unwrap();
    std::fs::write(tmp.path().join("AGENTS.md"), "Use focused tests.").unwrap();
    let session = SessionConfig::with_id(tmp.path(), "session-a");
    let tools = mimir_tools(&session);

    let prompt = build_system_prompt("llama3.1", &session, &tools).await;

    assert!(prompt.contains("Mimir"));
    assert!(prompt.contains("Use focused tests."));
    assert!(prompt.contains("/<skill-name>"));
    assert!(!prompt.contains("GUIDES.md"));
    assert!(!prompt.contains(".other"));
    assert!(!prompt.contains("Graph Mode is enabled"));
}

#[tokio::test]
async fn system_prompt_includes_graph_guidance_only_when_enabled() {
    let tmp = tempfile::tempdir().unwrap();
    let mut session = SessionConfig::with_id(tmp.path(), "session-a");
    let normal_tools = mimir_tools(&session);

    let normal_prompt = build_system_prompt("llama3.1", &session, &normal_tools).await;

    assert!(!normal_prompt.contains("Graph Mode is enabled"));

    session.tool_profile = ToolProfile::Graph;
    let graph_tools = mimir_tools(&session);
    let graph_prompt = build_system_prompt("llama3.1", &session, &graph_tools).await;

    assert!(graph_prompt.contains("Graph Mode is enabled"));
    assert!(graph_prompt.contains("# Graph Knowledge Graph (codebase-memory-mcp)"));
    assert!(graph_prompt.contains("## Priority Order"));
    assert!(graph_prompt.contains("find_code"));
    assert!(graph_prompt.contains("trace_symbol"));
    assert!(graph_prompt.contains("open_symbol"));
    assert!(graph_prompt.contains("search_text"));
    assert!(graph_prompt.contains("functions, classes, methods, routes"));
    assert!(graph_prompt.contains("error messages, config values"));
    assert!(graph_prompt.contains("do not invent file paths or qualified names"));
    assert!(graph_prompt.contains("`open:` or `read:`"));
    assert!(graph_prompt.contains("Grep, Glob, and CodeSearch are unavailable"));
    assert!(graph_prompt.contains("trace callers, callees"));
    assert!(graph_prompt.contains("recovery `name_pattern`"));
    assert!(graph_prompt.contains("observed code evidence"));
    assert!(graph_prompt.contains("Use Bash only for exact path-scoped inspection"));
    assert!(graph_prompt.contains("unscoped shell discovery is blocked"));
    assert!(graph_prompt.contains("Bash is available only for read-only"));
    assert!(graph_prompt.contains("Use `Read` for exact file/module paths"));
    assert!(graph_prompt.contains("find_code(name_pattern=\".*OrderHandler.*\")"));
    assert!(
        graph_prompt
            .contains("trace_symbol(function_name=\"OrderHandler\", direction=\"inbound\")")
    );
    assert!(graph_prompt.contains("open_symbol(qualified_name=\"pkg.orders.OrderHandler\")"));
    assert!(!graph_prompt.contains("Cypher"));
    assert!(!graph_prompt.contains("architecture overview"));
    assert!(graph_prompt.contains("Answer directly"));
}
