use cersei::provider::{CompletionRequest, CompletionStream, Provider, ProviderCapabilities};
use cersei::tools::permissions::{
    PathAccess, PermissionDecision, PermissionRequest, PermissionTarget,
};
use cersei::tools::{PermissionLevel, ToolCategory, ToolUseScope};
use std::collections::HashMap;

use crate::app::events::{AppEvent, Event};
use crate::config::{CustomModel, CustomProvider};
use crate::llm::connection::connection_for_saved_model;
use crate::session::{SessionConfig, ThinkingEffort, ToolProfile};

use super::{
    permission_policy_for_session,
    provider::{ContextWindowOverrideProvider, provider_for_session},
    runtime::{mimir_permission_policy, mimir_runtime_options},
    thinking_budget_for_capabilities,
    tools::{mimir_toolset, model_visible_tool_names},
};

struct TestProvider;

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

#[test]
fn tools_include_skill_status_and_submit_plan() {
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

    let toolset = mimir_toolset(&session, cersei::SessionMode::Build, true);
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
        !tools
            .iter()
            .any(|tool| tool.name() == cersei::tools::tool_names::GRAPH_FIND_CODE_CONTEXT)
    );
    assert!(
        !tools
            .iter()
            .any(|tool| tool.name() == cersei::tools::tool_names::GRAPH_OPEN_CODE_CONTEXT)
    );
    assert!(
        !tools
            .iter()
            .any(|tool| tool.name() == cersei::tools::tool_names::GRAPH_CHECK_CODE_IMPACT)
    );
    assert!(
        tools
            .iter()
            .any(|tool| tool.name() == cersei::tools::tool_names::GRAPH_FIND_CODE)
    );
    assert!(
        tools
            .iter()
            .any(|tool| tool.name() == cersei::tools::tool_names::GRAPH_FIND_CALLERS)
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
        5
    );
    assert_eq!(tools[0].name(), cersei::tools::tool_names::GRAPH_FIND_CODE);
    assert_eq!(
        tools[1].name(),
        cersei::tools::tool_names::GRAPH_FIND_CALLERS
    );

    let build_visible = model_visible_tool_names(cersei::SessionMode::Build, &tools);
    assert!(build_visible.contains(&cersei::tools::tool_names::GRAPH_FIND_CODE.to_string()));
}

#[test]
fn plan_graph_profile_uses_context_tools_only() {
    let mut session = SessionConfig::with_id(tempfile::tempdir().unwrap().path(), "session-a");
    session.tool_profile = ToolProfile::Graph;

    let toolset = mimir_toolset(&session, cersei::SessionMode::Plan, true);
    let names = toolset
        .tools
        .iter()
        .map(|tool| tool.name().to_string())
        .collect::<Vec<_>>();

    assert!(names.contains(&cersei::tools::tool_names::GRAPH_FIND_CODE_CONTEXT.to_string()));
    assert!(names.contains(&cersei::tools::tool_names::GRAPH_OPEN_CODE_CONTEXT.to_string()));
    assert!(names.contains(&cersei::tools::tool_names::GRAPH_CHECK_CODE_IMPACT.to_string()));
    assert!(names.contains(&cersei::tools::tool_names::WEB_FETCH.to_string()));
    assert!(names.contains(&cersei::tools::tool_names::UPDATE_STATUS.to_string()));
    assert!(names.contains(&cersei::tools::tool_names::SUBMIT_PLAN.to_string()));
    assert!(names.contains(&cersei::tools::tool_names::ASK_USER.to_string()));
    assert!(names.contains(&cersei::tools::tool_names::SKILL.to_string()));
    assert!(!names.contains(&cersei::tools::tool_names::READ.to_string()));
    assert!(!names.contains(&cersei::tools::tool_names::BASH.to_string()));
    assert!(!names.contains(&cersei::tools::tool_names::POWERSHELL.to_string()));
    assert!(!names.contains(&cersei::tools::tool_names::GRAPH_FIND_CODE.to_string()));
    assert!(!names.contains(&cersei::tools::tool_names::GRAPH_OPEN_SYMBOL.to_string()));
    assert!(!names.contains(&cersei::tools::tool_names::GRAPH_SEARCH_TEXT.to_string()));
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
    assert!(
        tools
            .iter()
            .any(|tool| tool.name() == cersei::tools::tool_names::POWERSHELL)
    );
}

#[test]
fn plan_mode_trace_available_tools_exclude_shell_tools() {
    for profile in [ToolProfile::Default, ToolProfile::Graph] {
        let tmp = tempfile::tempdir().unwrap();
        let mut session = SessionConfig::with_id(tmp.path(), "session-a");
        session.tool_profile = profile;
        let toolset = mimir_toolset(&session, cersei::SessionMode::Plan, true);

        if profile.is_graph() {
            assert!(
                !toolset
                    .active_names
                    .contains(&cersei::tools::tool_names::BASH.to_string())
            );
            assert!(
                !toolset
                    .active_names
                    .contains(&cersei::tools::tool_names::POWERSHELL.to_string())
            );
        } else {
            assert!(
                toolset
                    .active_names
                    .contains(&cersei::tools::tool_names::BASH.to_string())
            );
            assert!(
                toolset
                    .active_names
                    .contains(&cersei::tools::tool_names::POWERSHELL.to_string())
            );
        }

        let available_tools = model_visible_tool_names(cersei::SessionMode::Plan, &toolset.tools);

        if profile.is_graph() {
            assert!(!available_tools.contains(&cersei::tools::tool_names::READ.to_string()));
            assert!(
                available_tools
                    .contains(&cersei::tools::tool_names::GRAPH_FIND_CODE_CONTEXT.to_string())
            );
            assert!(
                available_tools
                    .contains(&cersei::tools::tool_names::GRAPH_OPEN_CODE_CONTEXT.to_string())
            );
            assert!(
                available_tools
                    .contains(&cersei::tools::tool_names::GRAPH_CHECK_CODE_IMPACT.to_string())
            );
            assert!(available_tools.contains(&cersei::tools::tool_names::WEB_FETCH.to_string()));
            assert!(available_tools.contains(&cersei::tools::tool_names::SKILL.to_string()));
            assert!(
                !available_tools.contains(&cersei::tools::tool_names::GRAPH_FIND_CODE.to_string())
            );
            assert!(
                !available_tools
                    .contains(&cersei::tools::tool_names::GRAPH_OPEN_SYMBOL.to_string())
            );
            assert!(
                !available_tools
                    .contains(&cersei::tools::tool_names::GRAPH_SEARCH_TEXT.to_string())
            );
        } else {
            assert!(available_tools.contains(&cersei::tools::tool_names::READ.to_string()));
        }
        assert!(available_tools.contains(&cersei::tools::tool_names::SUBMIT_PLAN.to_string()));
        assert!(!available_tools.contains(&cersei::tools::tool_names::BASH.to_string()));
        assert!(!available_tools.contains(&cersei::tools::tool_names::POWERSHELL.to_string()));
    }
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
    for profile in [ToolProfile::Default, ToolProfile::Graph] {
        let tmp = tempfile::tempdir().unwrap();
        let mut session = SessionConfig::with_id(tmp.path(), "session-a");
        session.tool_profile = profile;
        for mode in [cersei::SessionMode::Build, cersei::SessionMode::Plan] {
            let tools = mimir_toolset(&session, mode, true).tools;
            for tool in tools.iter().filter(|tool| {
                cersei::plan_mode::PlanModeContract::new().tool_visible(mode, tool.as_ref())
            }) {
                let contract = tool.contract();
                assert!(
                    !contract.examples.is_empty(),
                    "{} in {profile:?}/{mode:?} must define contract examples",
                    tool.name()
                );
                assert!(
                    !contract.recovery.trim().is_empty(),
                    "{} in {profile:?}/{mode:?} must define contract recovery guidance",
                    tool.name()
                );
                assert_ne!(
                    contract.usage.trim(),
                    tool.description().trim(),
                    "{} in {profile:?}/{mode:?} appears to use the default description fallback",
                    tool.name()
                );
            }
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
    assert!(!prompt.contains("Graph Mode"));
}

#[test]
fn guideline_context_stays_independent_from_graph_contract() {
    let tmp = tempfile::tempdir().unwrap();
    let mut session = SessionConfig::with_id(tmp.path(), "session-a");
    let normal_prompt = cersei::memory::MemoryStack::new(&session.cwd).build_context();

    assert!(!normal_prompt.contains("Graph Mode"));

    session.tool_profile = ToolProfile::Graph;
    let graph_tools = mimir_tools(&session);
    let graph_prompt = cersei::memory::MemoryStack::new(&session.cwd).build_context();

    assert_eq!(graph_prompt, normal_prompt);

    let contract = cersei::contract::render_agent_contract(
        &cersei::contract::AgentContractOptions {
            mode: cersei::SessionMode::Build,
            tool_profile: cersei::contract::AgentToolProfile::Graph,
            provider: Some("test".to_string()),
            model: Some("llama3.1".to_string()),
            working_directory: Some(tmp.path().display().to_string()),
            graph_available: true,
            ..Default::default()
        },
        graph_tools.iter().map(|tool| tool.contract()).collect(),
    );

    assert!(contract.system_prompt.contains("<graph_contract>"));
    assert!(contract.system_prompt.contains("Graph Mode is active"));
    assert!(contract.system_prompt.contains("find_code"));
    assert!(contract.system_prompt.contains("trace_symbol"));
    assert!(contract.system_prompt.contains("open_symbol"));
    assert!(contract.system_prompt.contains("search_text"));
    assert!(
        contract
            .system_prompt
            .contains("If a result shows open:, use open_symbol")
    );
    assert!(!contract.system_prompt.contains("fallback tools are hidden"));
    assert!(
        !contract
            .tools
            .iter()
            .any(|tool| tool.name == cersei::tools::tool_names::GREP
                || tool.name == cersei::tools::tool_names::GLOB
                || tool.name == cersei::tools::tool_names::CODE_SEARCH)
    );
}
