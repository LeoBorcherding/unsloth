use cersei::provider::{CompletionRequest, CompletionStream, Provider, ProviderCapabilities};
use cersei::tools::permissions::{
    PathAccess, PermissionDecision, PermissionRequest, PermissionTarget,
};
use cersei::tools::{PermissionLevel, ToolCategory, ToolUseScope};
use std::collections::HashMap;

use crate::app::events::{AppEvent, Event};
use crate::config::{CustomModel, CustomProvider};
use crate::llm::connection::connection_for_saved_model;
use crate::observability::AgentTraceRecorder;
use crate::session::{SessionConfig, ThinkingEffort};

use super::{
    build_agent, permission_policy_for_session,
    provider::{ContextWindowOverrideProvider, provider_for_session},
    runtime::mimir_permission_policy,
    thinking_budget_for_capabilities,
    tools::{mimir_toolset, model_visible_tool_names},
};

struct TestProvider;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CompressionClass {
    Shell,
    FileRead,
    WebFetch,
    Passthrough,
}

fn mimir_tools(session: &SessionConfig) -> Vec<Box<dyn cersei::tools::Tool>> {
    mimir_toolset(session, cersei::SessionMode::Build, true).tools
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
fn configured_custom_model_context_window_reaches_provider_construction() {
    let mut session = SessionConfig::with_id(".", "qwen-session");
    session.custom_providers.insert(
        "custom-qwen".to_string(),
        CustomProvider {
            name: "Qwen".to_string(),
            base_url: "https://dashscope-intl.aliyuncs.com/compatible-mode/v1".to_string(),
            models: vec![CustomModel {
                id: "qwen3.7-max".to_string(),
                name: None,
                context_window: Some(1_000_000),
            }],
        },
    );
    let auth = HashMap::<String, String>::new();
    let connection = connection_for_saved_model(
        "custom-qwen",
        "qwen3.7-max",
        &session.custom_providers,
        &auth,
    )
    .expect("configured model should resolve");

    session
        .model
        .apply_configured_context_window(connection.configured_context_window_tokens());
    let provider = provider_for_session(&connection, &session).expect("provider should build");

    assert_eq!(session.model.context_window_tokens, Some(1_000_000));
    assert_eq!(provider.context_window("qwen3.7-max"), 1_000_000);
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

#[tokio::test]
async fn built_mimir_agent_traces_the_output_settings() {
    let temp = tempfile::tempdir().expect("tempdir should be created");
    let mut session = SessionConfig::with_id(temp.path(), "session-a");
    session.dir = temp.path().join("sessions");
    session.trace.enabled = true;
    session.custom_providers.insert(
        "custom-local".to_string(),
        CustomProvider {
            name: "Custom Local".to_string(),
            base_url: "http://127.0.0.1:9/v1".to_string(),
            models: vec![CustomModel {
                id: "test-model".to_string(),
                name: None,
                context_window: Some(128_000),
            }],
        },
    );
    let auth = HashMap::<String, String>::new();
    let connection = connection_for_saved_model(
        "custom-local",
        "test-model",
        &session.custom_providers,
        &auth,
    )
    .expect("custom connection should resolve");
    let trace_recorder = AgentTraceRecorder::start(&session)
        .expect("trace should start")
        .expect("trace should be enabled");

    let agent = build_agent(
        &connection,
        &session,
        cersei::SessionMode::Build,
        Some(trace_recorder),
        None,
        &auth,
    )
    .await
    .expect("agent should build");


    let trace =
        std::fs::read_to_string(session.trace_path()).expect("trace file should be readable");
    let rebuilt = trace
        .lines()
        .map(|line| serde_json::from_str::<serde_json::Value>(line).expect("valid trace record"))
        .find(|record| record["event"] == "agent_rebuilt")
        .expect("agent_rebuilt trace should be recorded");
    assert_eq!(rebuilt["payload"]["compression_level"], "off");
    assert_eq!(rebuilt["payload"]["tool_result_budget"], 50_000);
}

#[test]
fn tools_include_skill_status_submit_plan_and_intermediate_answer() {
    let session = SessionConfig::with_id(tempfile::tempdir().unwrap().path(), "session-a");
    let tools = mimir_tools(&session);

    assert!(
        tools
            .iter()
            .any(|tool| tool.name() == cersei::tools::tool_names::SKILL)
    );
    assert!(
        tools
            .iter()
            .any(|tool| tool.name() == cersei::tools::tool_names::UPDATE_STATUS)
    );
    assert!(
        tools
            .iter()
            .any(|tool| tool.name() == cersei::tools::tool_names::SUBMIT_PLAN)
    );
    assert!(
        tools
            .iter()
            .any(|tool| { tool.name() == cersei::tools::tool_names::INTERMEDIATE_ANSWER })
    );
    assert!(
        !tools
            .iter()
            .any(|tool| { tool.name() == cersei::tools::tool_names::NOTEBOOK_EDIT })
    );
}

#[test]
fn broad_code_discovery_tools_are_available_in_plan_mode() {
    let session = SessionConfig::with_id(tempfile::tempdir().unwrap().path(), "session-a");
    let tools = mimir_tools(&session);

    assert!(tools.iter().any(|tool| {
        tool.name() == cersei::tools::tool_names::GREP && tool.use_scope() == ToolUseScope::AllModes
    }));
    assert!(tools.iter().any(|tool| {
        tool.name() == cersei::tools::tool_names::GLOB && tool.use_scope() == ToolUseScope::AllModes
    }));
    assert!(
        tools
            .iter()
            .any(|tool| tool.name() == cersei::tools::tool_names::CODE_SEARCH
                && tool.use_scope() == ToolUseScope::AllModes)
    );
}

fn expected_compression_class(name: &str) -> Option<CompressionClass> {
    EXPECTED_COMPRESSION_CLASSES
        .iter()
        .find_map(|(expected, class)| (*expected == name).then_some(*class))
}

#[test]
fn plan_mode_trace_available_tools_exclude_shell_tools() {
    let tmp = tempfile::tempdir().unwrap();
    let session = SessionConfig::with_id(tmp.path(), "session-a");
    let toolset = mimir_toolset(&session, cersei::SessionMode::Plan, true);

    assert!(
        toolset
            .active_names
            .contains(&cersei::tools::tool_names::BASH.to_string())
    );
    assert_eq!(
        toolset
            .active_names
            .contains(&cersei::tools::tool_names::POWERSHELL.to_string()),
        cfg!(windows)
    );

    let available_tools = model_visible_tool_names(cersei::SessionMode::Plan, &toolset.tools);

    assert!(available_tools.contains(&cersei::tools::tool_names::OPEN.to_string()));
    assert!(available_tools.contains(&cersei::tools::tool_names::SUBMIT_PLAN.to_string()));
    assert!(!available_tools.contains(&cersei::tools::tool_names::BASH.to_string()));
    assert!(!available_tools.contains(&cersei::tools::tool_names::POWERSHELL.to_string()));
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

#[test]
fn ask_user_is_interactive_only_in_mimir_toolset() {
    let session = SessionConfig::with_id(tempfile::tempdir().unwrap().path(), "session-a");
    let interactive = mimir_toolset(&session, cersei::SessionMode::Build, true);
    let headless = mimir_toolset(&session, cersei::SessionMode::Build, false);

    assert!(
        interactive
            .active_names
            .contains(&cersei::tools::tool_names::ASK_USER.to_string())
    );
    assert!(
        !headless
            .active_names
            .contains(&cersei::tools::tool_names::ASK_USER.to_string())
    );
}

#[test]
fn mimir_visible_builtin_tools_have_explicit_contracts() {
    let tmp = tempfile::tempdir().unwrap();
    let session = SessionConfig::with_id(tmp.path(), "session-a");
    for mode in [cersei::SessionMode::Build, cersei::SessionMode::Plan] {
        let tools = mimir_toolset(&session, mode, true).tools;
        for tool in tools.iter().filter(|tool| {
            cersei::plan_mode::PlanModeContract::new().tool_visible(mode, tool.as_ref())
        }) {
            let contract = tool.contract();
            assert!(
                !contract.examples.is_empty(),
                "{} in {mode:?} must define contract examples",
                tool.name()
            );
            assert!(
                !contract.recovery.trim().is_empty(),
                "{} in {mode:?} must define contract recovery guidance",
                tool.name()
            );
            assert_ne!(
                contract.usage.trim(),
                tool.description().trim(),
                "{} in {mode:?} appears to use the default description fallback",
                tool.name()
            );
        }
    }
}

#[test]
fn guideline_context_uses_mimir_context() {
    let tmp = tempfile::tempdir().unwrap();
    std::fs::write(tmp.path().join("AGENTS.md"), "Use focused tests.").unwrap();
    let session = SessionConfig::with_id(tmp.path(), "session-a");

    let prompt = cersei::memory::MemoryStack::new(&session.cwd).build_context();

    assert!(prompt.contains("Use focused tests."));
    assert!(!prompt.contains("GUIDES.md"));
    assert!(!prompt.contains(".other"));
    assert!(!prompt.contains("<role>"));
}
