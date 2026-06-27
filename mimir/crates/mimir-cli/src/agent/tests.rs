use cersei_agent::turn_mode::{BuildSubmode, ModeSelection, TurnMode};
use cersei_provider::{CompletionRequest, CompletionStream, Provider, ProviderCapabilities};
use cersei_tools::permissions::{
    PathAccess, PermissionDecision, PermissionRequest, PermissionTarget,
};
use cersei_tools::{PermissionLevel, ToolCategory, ToolUseScope};
use std::collections::{HashMap, HashSet};

use cersei_provider::registry::{ApiFormat, AuthRequirement, ModelSpec, ProviderSpec};

use crate::llm::connection::connection_for_saved_model;
use crate::observability::AgentTraceRecorder;
use crate::session::{SessionConfig, ThinkingEffort};

use super::{
    build_agent, mimir_tool_result_budget_chars, permission_policy_for_session,
    provider::{MimirContextWindowProvider, provider_for_session},
    thinking_budget_for_capabilities,
    tools::{mimir_tool_visible, mimir_toolset, model_visible_tool_names},
};

struct TestProvider;

fn custom_provider(
    id: &str,
    name: &str,
    base_url: &str,
    model_id: &str,
    context_window: u64,
) -> ProviderSpec {
    ProviderSpec {
        id: id.to_string(),
        name: name.to_string(),
        base_url: base_url.to_string(),
        api_format: ApiFormat::OpenAiChatCompletions,
        auth: AuthRequirement::None,
        env_keys: Vec::new(),
        headers: Vec::new(),
        cache_hints: cersei_provider::ProviderCacheHintPolicy::disabled(),
        default_model: model_id.to_string(),
        models: vec![ModelSpec {
            id: model_id.to_string(),
            name: None,
            api_format: None,
            context_window: Some(context_window),
            max_output_tokens: None,
            capabilities: ProviderCapabilities {
                streaming: true,
                tool_use: true,
                vision: true,
                thinking: false,
                system_prompt: true,
                caching: false,
            },
            thinking_level_map: None,
            pricing: None,
        }],
    }
}

fn mimir_tools(session: &SessionConfig) -> Vec<Box<dyn cersei_tools::Tool>> {
    mimir_toolset(session, true).tools
}

#[async_trait::async_trait]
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
    ) -> cersei_types::Result<CompletionStream> {
        let (_tx, rx) = tokio::sync::mpsc::channel(1);
        Ok(CompletionStream::new(rx))
    }
}

#[test]
fn mimir_context_window_provider_returns_mimir_window() {
    let provider = MimirContextWindowProvider {
        inner: Box::new(TestProvider),
        context_window: 200_000,
    };

    assert_eq!(provider.name(), "test");
    assert_eq!(provider.context_window("any-model"), 200_000);
    assert!(!provider.capabilities("any-model").streaming);
}

#[test]
fn configured_custom_model_context_window_comes_from_connection() {
    let mut session = SessionConfig::with_id(".", "qwen-session");
    session.custom_providers.insert(
        "custom-qwen".to_string(),
        custom_provider(
            "custom-qwen",
            "Qwen",
            "https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
            "qwen3.7-max",
            1_000_000,
        ),
    );
    let auth = HashMap::<String, String>::new();
    let connection = connection_for_saved_model(
        "custom-qwen",
        "qwen3.7-max",
        &session.custom_providers,
        &auth,
    )
    .expect("configured model should resolve");

    let provider = provider_for_session(&connection, &session).expect("provider should build");

    assert_eq!(session.model.context_window_tokens, None);
    assert_eq!(provider.context_window("qwen3.7-max"), 1_000_000);
}

#[test]
fn manual_context_window_overrides_configured_connection_window() {
    let mut session = SessionConfig::with_id(".", "qwen-session");
    session.model.context_window_tokens = Some(200_000);
    session.model.context_window_tokens_manual = true;
    session.custom_providers.insert(
        "custom-qwen".to_string(),
        custom_provider(
            "custom-qwen",
            "Qwen",
            "https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
            "qwen3.7-max",
            1_000_000,
        ),
    );
    let auth = HashMap::<String, String>::new();
    let connection = connection_for_saved_model(
        "custom-qwen",
        "qwen3.7-max",
        &session.custom_providers,
        &auth,
    )
    .expect("configured model should resolve");

    let provider = provider_for_session(&connection, &session).expect("provider should build");

    assert_eq!(provider.context_window("qwen3.7-max"), 200_000);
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
        Some(cersei_agent::EffortLevel::High.thinking_budget_tokens())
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
        custom_provider(
            "custom-local",
            "Custom Local",
            "http://127.0.0.1:9/v1",
            "test-model",
            128_000,
        ),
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
        None,
        &session,
        cersei_agent::SessionMode::Build,
        Some(trace_recorder),
        false,
        cersei_memory::SessionLeafTarget::Default,
    )
    .await
    .expect("agent should build");

    assert_eq!(
        agent.tool_output_artifact_dir(),
        Some(session.dir.as_path())
    );

    let trace =
        std::fs::read_to_string(session.trace_path()).expect("trace file should be readable");
    let rebuilt = trace
        .lines()
        .map(|line| serde_json::from_str::<serde_json::Value>(line).expect("valid trace record"))
        .find(|record| record["event"] == "agent_rebuilt")
        .expect("agent_rebuilt trace should be recorded");
    assert_eq!(rebuilt["payload"]["compression_level"], "off");
    assert_eq!(rebuilt["payload"]["tool_result_budget"], 128_000);
}

#[test]
fn mimir_tool_result_budget_scales_with_context_window() {
    assert_eq!(mimir_tool_result_budget_chars(0), 50_000);
    assert_eq!(mimir_tool_result_budget_chars(32_000), 50_000);
    assert_eq!(mimir_tool_result_budget_chars(128_000), 128_000);
    assert_eq!(mimir_tool_result_budget_chars(1_000_000), 1_000_000);
    assert_eq!(mimir_tool_result_budget_chars(2_000_000), 1_000_000);
}

#[test]
fn tools_include_skill_status_submit_plan_and_intermediate_answer() {
    let session = SessionConfig::with_id(tempfile::tempdir().unwrap().path(), "session-a");
    let tools = mimir_tools(&session);

    assert!(
        tools
            .iter()
            .any(|tool| tool.name() == cersei_tools::tool_names::SKILL)
    );
    assert!(
        tools
            .iter()
            .any(|tool| tool.name() == cersei_tools::tool_names::UPDATE_STATUS)
    );
    assert!(
        tools
            .iter()
            .any(|tool| tool.name() == cersei_tools::tool_names::SUBMIT_PLAN)
    );
    assert!(
        tools
            .iter()
            .any(|tool| { tool.name() == cersei_tools::tool_names::INTERMEDIATE_ANSWER })
    );
    assert!(
        !tools
            .iter()
            .any(|tool| { tool.name() == cersei_tools::tool_names::NOTEBOOK_EDIT })
    );
}

#[test]
fn broad_code_discovery_tools_are_available_in_plan_mode() {
    let session = SessionConfig::with_id(tempfile::tempdir().unwrap().path(), "session-a");
    let tools = mimir_tools(&session);

    assert!(tools.iter().any(|tool| {
        tool.name() == cersei_tools::tool_names::GREP && tool.use_scope() == ToolUseScope::AllModes
    }));
    assert!(tools.iter().any(|tool| {
        tool.name() == cersei_tools::tool_names::GLOB && tool.use_scope() == ToolUseScope::AllModes
    }));
    assert!(
        tools
            .iter()
            .any(|tool| tool.name() == cersei_tools::tool_names::CODE_SEARCH
                && tool.use_scope() == ToolUseScope::AllModes)
    );
}

#[test]
fn plan_mode_trace_available_tools_include_shell_tools() {
    let tmp = tempfile::tempdir().unwrap();
    let session = SessionConfig::with_id(tmp.path(), "session-a");
    let toolset = mimir_toolset(&session, true);

    assert!(
        toolset
            .installed_tool_names
            .contains(&cersei_tools::tool_names::BASH.to_string())
    );
    assert_eq!(
        toolset
            .installed_tool_names
            .contains(&cersei_tools::tool_names::POWERSHELL.to_string()),
        cfg!(windows)
    );

    let available_tools = model_visible_tool_names(cersei_agent::SessionMode::Plan, &toolset.tools);

    assert!(available_tools.contains(&cersei_tools::tool_names::READ_FILE.to_string()));
    assert!(available_tools.contains(&cersei_tools::tool_names::SUBMIT_PLAN.to_string()));
    assert!(available_tools.contains(&cersei_tools::tool_names::BASH.to_string()));
    assert_eq!(
        available_tools.contains(&cersei_tools::tool_names::POWERSHELL.to_string()),
        cfg!(windows)
    );
}

#[test]
fn build_mode_visible_tools_include_source_edit_tools() {
    let tmp = tempfile::tempdir().unwrap();
    let session = SessionConfig::with_id(tmp.path(), "session-a");
    let toolset = mimir_toolset(&session, true);

    let available_tools =
        model_visible_tool_names(cersei_agent::SessionMode::Build, &toolset.tools);

    assert!(available_tools.contains(&cersei_tools::tool_names::WRITE.to_string()));
    assert!(available_tools.contains(&cersei_tools::tool_names::EDIT_FILE.to_string()));
    assert!(available_tools.contains(&cersei_tools::tool_names::REPLACE_SYMBOL.to_string()));
}

#[tokio::test]
async fn session_permission_policy_uses_allow_all_when_trusted() {
    let mut session = SessionConfig::with_id(tempfile::tempdir().unwrap().path(), "session-a");
    session.project_trusted = true;
    let policy = permission_policy_for_session(&session);
    let request = write_permission_request();

    assert!(matches!(
        policy.check(&request).await,
        PermissionDecision::Allow
    ));
}

#[tokio::test]
async fn session_permission_policy_uses_read_only_when_untrusted() {
    let mut session = SessionConfig::with_id(tempfile::tempdir().unwrap().path(), "session-a");
    session.project_trusted = false;
    let policy = permission_policy_for_session(&session);

    assert!(matches!(
        policy.check(&write_permission_request()).await,
        PermissionDecision::Deny { .. }
    ));
}

#[tokio::test]
async fn session_permission_policy_uses_allow_all_in_yolo() {
    let mut session = SessionConfig::with_id(tempfile::tempdir().unwrap().path(), "session-a");
    session.yolo = true;
    let policy = permission_policy_for_session(&session);

    assert!(matches!(
        policy.check(&write_permission_request()).await,
        PermissionDecision::Allow
    ));
}

fn write_permission_request() -> PermissionRequest {
    PermissionRequest {
        id: "call-1".to_string(),
        session_id: "session-a".to_string(),
        permission_scope_id: "scope-a".to_string(),
        working_dir: std::env::current_dir().unwrap_or_default(),
        tool_name: "edit_file".to_string(),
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
            tool.is_available() && tool.use_scope() == cersei_tools::ToolUseScope::AllModes
        })
        .map(|tool| tool.name())
        .collect::<Vec<_>>();

    assert!(!visible.contains(&"PlanDelegate"));
    assert!(!tools.iter().any(|tool| tool.name() == "PlanDelegate"));
}

#[test]
fn ask_user_is_interactive_only_in_mimir_toolset() {
    let session = SessionConfig::with_id(tempfile::tempdir().unwrap().path(), "session-a");
    let interactive = mimir_toolset(&session, true);
    let headless = mimir_toolset(&session, false);

    assert!(
        interactive
            .installed_tool_names
            .contains(&cersei_tools::tool_names::ASK_USER.to_string())
    );
    assert!(
        !headless
            .installed_tool_names
            .contains(&cersei_tools::tool_names::ASK_USER.to_string())
    );
}

#[test]
fn mimir_tool_catalog_names_match_product_contract() {
    let session = SessionConfig::with_id(tempfile::tempdir().unwrap().path(), "session-a");
    let interactive = mimir_toolset(&session, true);
    let headless = mimir_toolset(&session, false);

    let interactive_names = interactive
        .tools
        .iter()
        .map(|tool| tool.name().to_string())
        .collect::<HashSet<_>>();
    let headless_names = headless
        .tools
        .iter()
        .map(|tool| tool.name().to_string())
        .collect::<HashSet<_>>();
    let expected_interactive = [
        cersei_tools::tool_names::READ_FILE,
        cersei_tools::tool_names::WRITE,
        cersei_tools::tool_names::EDIT_FILE,
        cersei_tools::tool_names::REPLACE_SYMBOL,
        cersei_tools::tool_names::GLOB,
        cersei_tools::tool_names::GREP,
        cersei_tools::tool_names::CODE_SEARCH,
        cersei_tools::tool_names::BASH,
        cersei_tools::tool_names::POWERSHELL,
        cersei_tools::tool_names::WEB_FETCH,
        cersei_tools::tool_names::WEB_SEARCH,
        cersei_tools::tool_names::UPDATE_STATUS,
        cersei_tools::tool_names::SUBMIT_PLAN,
        cersei_tools::tool_names::INTERMEDIATE_ANSWER,
        cersei_tools::tool_names::ASK_USER,
        cersei_tools::tool_names::SKILL,
    ]
    .iter()
    .map(|name| (*name).to_string())
    .collect::<HashSet<_>>();
    let expected_headless = expected_interactive
        .iter()
        .filter(|name| name.as_str() != cersei_tools::tool_names::ASK_USER)
        .cloned()
        .collect::<HashSet<_>>();

    assert_eq!(interactive_names, expected_interactive);
    assert_eq!(headless_names, expected_headless);
}

#[test]
fn mimir_visible_builtin_tools_have_explicit_contracts() {
    let tmp = tempfile::tempdir().unwrap();
    let session = SessionConfig::with_id(tmp.path(), "session-a");
    for mode in [TurnMode::Build(BuildSubmode::Code), TurnMode::Plan] {
        let selection = ModeSelection::single(mode);
        let tools = mimir_toolset(&session, true).tools;
        for tool in tools
            .iter()
            .filter(|tool| mimir_tool_visible(&selection, tool.as_ref()))
        {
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

    let prompt = cersei_memory::MemoryStack::new(&session.cwd).build_context();

    assert!(prompt.contains("<guidelines>"));
    assert!(prompt.contains("<guideline_source name=\"local_project\" priority=\"higher\">"));
    assert!(prompt.contains("Use focused tests."));
    assert!(!prompt.contains("GUIDES.md"));
    assert!(!prompt.contains(".other"));
    assert!(!prompt.contains("<role>"));
}
