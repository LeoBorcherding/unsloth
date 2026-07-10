use cersei_agent::turn_mode::{BuildSubmode, ModeSelection, TurnMode};
use cersei_memory::MimirMemory;
use cersei_provider::{CompletionRequest, CompletionStream, Provider, ProviderCapabilities};
use cersei_tools::{PermissionLevel, ToolUseScope};
use std::{
    collections::{HashMap, HashSet},
    sync::{Arc, Mutex},
};

use cersei_provider::registry::{
    ApiFormat, AuthRequirement, CredentialKind, ModelModality, ModelSpec, ProviderCredential,
    ProviderSpec,
};

use crate::llm::connection::connection_for_saved_model;
use crate::observability::AgentTraceRecorder;
use crate::session::{SessionConfig, ThinkingEffort};

use super::{
    MimirAgentBuilder, ParentAgentBuild,
    provider::{MimirCatalogProvider, provider_for_session},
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

        credential_kind: CredentialKind::ApiKey,
        auth: AuthRequirement::None,
        env_keys: Vec::new(),
        headers: Vec::new(),
        cache_hints: cersei_provider::ProviderCacheHintPolicy::disabled(),
        cache_hints_configured: false,
        default_model: model_id.to_string(),
        models: vec![ModelSpec {
            id: model_id.to_string(),
            name: None,
            api_model_id: None,
            api_format: None,
            context_window: Some(context_window),
            max_output_tokens: None,
            input_modalities: vec![ModelModality::Text, ModelModality::Image],
            output_modalities: vec![ModelModality::Text],
            capabilities: ProviderCapabilities {
                streaming: true,
                tool_use: true,
                vision: true,
                thinking: false,
                system_prompt: true,
                caching: false,
            },
            thinking_level_map: None,

            thinking_toggle: false,
            reasoning_options: Vec::new(),
            headers: Vec::new(),
            body_params: serde_json::Map::new(),
        }],
    }
}

fn mimir_tools(session: &SessionConfig) -> Vec<Box<dyn cersei_tools::Tool>> {
    mimir_toolset_for_test(session, true).tools
}

fn mimir_toolset_for_test(
    session: &SessionConfig,
    interactive: bool,
) -> super::tools::MimirToolset {
    mimir_toolset(session, interactive, test_mimir_memory(), false, None, None)
}

fn test_mimir_memory() -> MimirMemory {
    let dir = std::env::temp_dir().join(format!(
        "mimir-memory-test-{}",
        cersei_memory::new_session_id()
    ));
    MimirMemory::for_agent_dir(dir).expect("test memory should open")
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
    let provider = MimirCatalogProvider {
        inner: Box::new(TestProvider),
        catalog_model_id: "catalog-model".to_string(),
        api_model_id: "api-model".to_string(),
        context_window: Some(200_000),
        capabilities: ProviderCapabilities {
            streaming: true,
            ..ProviderCapabilities::default()
        },
    };

    assert_eq!(provider.name(), "test");
    assert_eq!(provider.context_window("any-model"), 200_000);
    assert!(provider.capabilities("any-model").streaming);
}

#[tokio::test]
async fn mimir_catalog_provider_rewrites_catalog_alias_to_api_model() {
    struct CapturingProvider {
        seen_model: Arc<Mutex<Option<String>>>,
    }

    #[async_trait::async_trait]
    impl Provider for CapturingProvider {
        #[expect(
            clippy::unnecessary_literal_bound,
            reason = "the provider trait fixes this lifetime in its signature"
        )]
        fn name(&self) -> &str {
            "test"
        }

        fn context_window(&self, _model: &str) -> u64 {
            0
        }

        fn capabilities(&self, _model: &str) -> ProviderCapabilities {
            ProviderCapabilities::default()
        }

        async fn complete(
            &self,
            request: CompletionRequest,
        ) -> cersei_types::Result<CompletionStream> {
            *self
                .seen_model
                .lock()
                .expect("capture lock should not poison") = Some(request.model);
            let (_tx, rx) = tokio::sync::mpsc::channel(1);
            Ok(CompletionStream::new(rx))
        }
    }

    let seen_model = Arc::new(Mutex::new(None));
    let provider = MimirCatalogProvider {
        inner: Box::new(CapturingProvider {
            seen_model: Arc::clone(&seen_model),
        }),
        catalog_model_id: "gpt-5.4-fast".to_string(),
        api_model_id: "gpt-5.4".to_string(),
        context_window: None,
        capabilities: ProviderCapabilities::default(),
    };

    provider
        .complete(CompletionRequest::new("gpt-5.4-fast"))
        .await
        .expect("capturing provider should complete");

    assert_eq!(
        seen_model
            .lock()
            .expect("capture lock should not poison")
            .as_deref(),
        Some("gpt-5.4")
    );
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
    let auth = HashMap::<String, ProviderCredential>::new();
    let connection = connection_for_saved_model("custom-qwen", "qwen3.7-max", &session, &auth)
        .expect("configured model should resolve");

    let provider = provider_for_session(&connection).expect("provider should build");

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
        Some(cersei_agent::EffortLevel::High.thinking_budget_tokens())
    );
    assert_eq!(
        thinking_budget_for_capabilities(ThinkingEffort::High, unsupported),
        None
    );
}

#[tokio::test]
async fn built_mimir_agent_records_tools_and_artifact_dir() {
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
    let auth = HashMap::<String, ProviderCredential>::new();
    let connection = connection_for_saved_model("custom-local", "test-model", &session, &auth)
        .expect("custom connection should resolve");
    let trace_recorder = AgentTraceRecorder::start(&session)
        .expect("trace should start")
        .expect("trace should be enabled");

    let builder = MimirAgentBuilder::new(session.clone(), test_mimir_memory());
    let agent = builder
        .build_parent(ParentAgentBuild {
            connection: &connection,
            classifier_connection: None,
            mode: cersei_agent::SessionMode::Build,
            trace_recorder: Some(trace_recorder),
            interactive: false,
            session_memory: std::sync::Arc::new(cersei_memory::JsonlSessionStore::with_cwd(
                session.dir.clone(),
                &session.cwd,
            )),
            subagents: None,
        })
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
    assert!(rebuilt["payload"]["active_tools"].is_array());
}

#[test]
fn tools_include_skill_status_and_submission_contracts() {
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
            .any(|tool| tool.name() == cersei_tools::tool_names::SUBMIT)
    );
    assert!(
        tools
            .iter()
            .any(|tool| tool.name() == cersei_tools::tool_names::INTERMEDIATE_ANSWER)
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
fn plan_mode_trace_available_tools_include_shell_tool() {
    let tmp = tempfile::tempdir().unwrap();
    let session = SessionConfig::with_id(tmp.path(), "session-a");
    let toolset = mimir_toolset_for_test(&session, true);

    assert!(
        toolset
            .installed_tool_names
            .contains(&cersei_tools::tool_names::SHELL.to_string())
    );

    let available_tools = model_visible_tool_names(cersei_agent::SessionMode::Plan, &toolset.tools);

    assert!(available_tools.contains(&cersei_tools::tool_names::READ_FILE.to_string()));
    assert!(!available_tools.contains(&"submit_plan".to_string()));
    assert!(available_tools.contains(&cersei_tools::tool_names::SUBMIT.to_string()));
    assert!(available_tools.contains(&cersei_tools::tool_names::INTERMEDIATE_ANSWER.to_string()));
    assert!(available_tools.contains(&cersei_tools::tool_names::SHELL.to_string()));
}

#[test]
fn build_mode_visible_tools_include_source_edit_tools() {
    let tmp = tempfile::tempdir().unwrap();
    let session = SessionConfig::with_id(tmp.path(), "session-a");
    let toolset = mimir_toolset_for_test(&session, true);

    let available_tools =
        model_visible_tool_names(cersei_agent::SessionMode::Build, &toolset.tools);

    assert!(available_tools.contains(&cersei_tools::tool_names::CREATE.to_string()));
    assert!(available_tools.contains(&cersei_tools::tool_names::EDIT_FILE.to_string()));
}

#[test]
fn parent_toolset_installs_mimir_subagent_tools() {
    let session = SessionConfig::with_id(tempfile::tempdir().unwrap().path(), "session-a");
    let runs = crate::subagents::runs::SubagentRuns::new("session-a", 4, |_| {});
    let toolset = mimir_toolset(&session, true, test_mimir_memory(), false, Some(runs), None);

    for name in [
        crate::subagents::definition::AGENT_TOOL_NAME,
        crate::subagents::definition::GET_SUBAGENT_RESULT_TOOL_NAME,
        crate::subagents::definition::SEND_SUBAGENT_MESSAGE_TOOL_NAME,
    ] {
        assert!(toolset.installed_tool_names.iter().any(|tool| tool == name));
    }
}

#[test]
fn child_toolsets_are_non_recursive_and_explore_is_strictly_read_only() {
    let session = SessionConfig::with_id(tempfile::tempdir().unwrap().path(), "session-a");
    let [general, explore] = crate::subagents::definition::AgentDefinition::builtins();
    let general_tools = mimir_toolset(
        &session,
        false,
        test_mimir_memory(),
        true,
        None,
        Some(&general.tools),
    );
    assert!(
        general_tools
            .installed_tool_names
            .contains(&cersei_tools::tool_names::EDIT_FILE.to_string())
    );
    for forbidden in [
        cersei_tools::tool_names::ASK_USER,
        crate::subagents::definition::AGENT_TOOL_NAME,
        crate::subagents::definition::GET_SUBAGENT_RESULT_TOOL_NAME,
        crate::subagents::definition::SEND_SUBAGENT_MESSAGE_TOOL_NAME,
    ] {
        assert!(
            !general_tools
                .installed_tool_names
                .iter()
                .any(|name| name == forbidden)
        );
    }

    let explore_tools = mimir_toolset(
        &session,
        false,
        test_mimir_memory(),
        true,
        None,
        Some(&explore.tools),
    );
    assert!(explore_tools.tools.iter().all(|tool| matches!(
        tool.permission_level(),
        PermissionLevel::None | PermissionLevel::ReadOnly
    )));
    assert!(!explore_tools.installed_tool_names.iter().any(|name| {
        matches!(
            name.as_str(),
            cersei_tools::tool_names::CREATE
                | cersei_tools::tool_names::EDIT_FILE
                | cersei_tools::tool_names::SHELL
                | cersei_tools::tool_names::MEMORY_WRITE
        )
    }));
}

#[test]
fn child_role_outcomes_match_read_only_and_write_capable_modes() {
    let read_only = super::subagent_role_prompt(
        "Investigate authentication.",
        &ModeSelection::single(TurnMode::Build(BuildSubmode::AdvancedChat)),
    );
    assert!(read_only.contains("findings with concrete evidence"));
    assert!(read_only.contains("remaining concerns"));
    assert!(read_only.contains("Do not modify files"));
    assert!(!read_only.contains("changed files"));

    let write_capable =
        super::subagent_role_prompt("Refactor authentication.", &ModeSelection::code_task());
    assert!(write_capable.contains("changed files"));
    assert!(write_capable.contains("verification performed"));
    assert!(write_capable.contains("remaining concerns"));
    assert!(!write_capable.contains("Do not modify files"));
}

#[test]
fn ask_user_is_interactive_only_in_mimir_toolset() {
    let session = SessionConfig::with_id(tempfile::tempdir().unwrap().path(), "session-a");
    let interactive = mimir_toolset_for_test(&session, true);
    let headless = mimir_toolset_for_test(&session, false);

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
    let interactive = mimir_toolset_for_test(&session, true);
    let headless = mimir_toolset_for_test(&session, false);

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
        cersei_tools::tool_names::CREATE,
        cersei_tools::tool_names::EDIT_FILE,
        cersei_tools::tool_names::GLOB,
        cersei_tools::tool_names::GREP,
        cersei_tools::tool_names::CODE_SEARCH,
        cersei_tools::tool_names::SHELL,
        cersei_tools::tool_names::WEB_FETCH,
        cersei_tools::tool_names::WEB_SEARCH,
        cersei_tools::tool_names::UPDATE_STATUS,
        cersei_tools::tool_names::SUBMIT,
        cersei_tools::tool_names::INTERMEDIATE_ANSWER,
        cersei_tools::tool_names::ASK_USER,
        cersei_tools::tool_names::MEMORY_WRITE,
        cersei_tools::tool_names::MEMORY_READ,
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
fn subagent_build_catalog_excludes_plan_only_tools() {
    let session = SessionConfig::with_id(tempfile::tempdir().unwrap().path(), "session-a");
    let toolset = mimir_toolset_for_test(&session, false);
    let visible = model_visible_tool_names(cersei_agent::SessionMode::Build, &toolset.tools);

    assert!(visible.contains(&cersei_tools::tool_names::READ_FILE.to_string()));
    assert!(visible.contains(&cersei_tools::tool_names::CREATE.to_string()));
    assert!(!visible.contains(&cersei_tools::tool_names::SUBMIT.to_string()));
    assert!(!visible.contains(&cersei_tools::tool_names::INTERMEDIATE_ANSWER.to_string()));
}

#[test]
fn mimir_visible_builtin_tools_have_explicit_contracts() {
    let tmp = tempfile::tempdir().unwrap();
    let session = SessionConfig::with_id(tmp.path(), "session-a");
    for mode in [TurnMode::Build(BuildSubmode::Code), TurnMode::Plan] {
        let selection = ModeSelection::single(mode);
        let tools = mimir_toolset_for_test(&session, true).tools;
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

    let prompt = super::guideline_context(&session.cwd);

    assert!(prompt.contains("<guidelines>"));
    assert!(prompt.contains("<guideline_source name=\"local_project\" priority=\"higher\">"));
    assert!(prompt.contains("Use focused tests."));
    assert!(!prompt.contains("GUIDES.md"));
    assert!(!prompt.contains(".other"));
    assert!(!prompt.contains("<role>"));
}
