use std::{
    collections::{BTreeSet, HashMap, HashSet},
    sync::{Arc, Mutex},
};

use async_trait::async_trait;
use cersei_agent::turn_mode::{
    BuildSubmode, ModeCandidates, ModeSelectionOrigin, SelectedMode, TurnMode,
};
use cersei_memory::MimirMemory;
use cersei_provider::registry::{
    ApiFormat, AuthRequirement, CredentialKind, ModelSpec, ProviderCredential, ProviderSpec,
};
use cersei_provider::{CompletionRequest, CompletionStream, Provider, ProviderCapabilities};
use cersei_tools::{PermissionLevel, ToolUseScope};
use cersei_types::{StopReason, StreamEvent, Usage};

use tokio::sync::mpsc;

use crate::llm::connection::connection_for_saved_model;
use crate::observability::AgentTraceRecorder;
use crate::session::{SessionConfig, ThinkingEffort};

use super::{
    MimirAgentBuilder, ParentAgentBuild, reasoning_options_for_connection,
    tools::{mimir_tool_visible, mimir_toolset, model_visible_tool_names},
};

fn custom_provider(
    id: &str,
    name: &str,
    base_url: &str,
    model_id: &str,
    context_window: u64,
) -> ProviderSpec {
    custom_provider_with_cap(id, name, base_url, model_id, context_window, None)
}

fn custom_provider_with_cap(
    id: &str,
    name: &str,
    base_url: &str,
    model_id: &str,
    context_window: u64,
    max_output_tokens: Option<u32>,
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
            max_output_tokens,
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
    mimir_toolset(
        session,
        interactive,
        test_mimir_memory(),
        false,
        None,
        None,
        Some(crate::mcp::McpTool::new(crate::mcp::McpRuntime::empty())),
    )
}

fn test_mimir_memory() -> MimirMemory {
    let dir = std::env::temp_dir().join(format!(
        "mimir-memory-test-{}",
        cersei_memory::new_session_id()
    ));
    MimirMemory::for_agent_dir(dir).expect("test memory should open")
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

    let provider = connection.build_provider();

    assert_eq!(provider.context_window("qwen3.7-max"), 1_000_000);
}

#[test]
fn role_reasoning_options_are_clamped_for_the_selected_model() {
    let mut session = SessionConfig::with_id(".", "reasoning-session");
    let mut provider = custom_provider(
        "reasoning-provider",
        "Reasoning Provider",
        "http://127.0.0.1:9/v1",
        "reasoning-model",
        128_000,
    );
    provider.models[0].capabilities.thinking = true;
    provider.models[0].thinking_level_map =
        Some(cersei_provider::registry::ThinkingLevelMap::from_effort_values(["high", "max"]));
    session
        .custom_providers
        .insert(provider.id.clone(), provider);
    let connection = connection_for_saved_model(
        "reasoning-provider",
        "reasoning-model",
        &session,
        &HashMap::<String, ProviderCredential>::new(),
    )
    .expect("reasoning model should resolve");

    let options = reasoning_options_for_connection(
        &connection,
        connection.resolved().capabilities(),
        Some(ThinkingEffort::Medium),
    );

    assert_eq!(
        options.reasoning_effort,
        Some(cersei_provider::registry::ReasoningEffort::High)
    );
    assert_eq!(
        options.thinking_budget,
        ThinkingEffort::High.thinking_budget_tokens()
    );
}

#[tokio::test]
async fn built_mimir_agent_records_tools() {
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

    let builder = MimirAgentBuilder::new(
        session.clone(),
        test_mimir_memory(),
        crate::mcp::McpRuntime::empty(),
    );
    let _agent = builder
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
        .expect("agent should build");

    let trace =
        std::fs::read_to_string(session.trace_path()).expect("trace file should be readable");
    let rebuilt = trace
        .lines()
        .map(|line| serde_json::from_str::<serde_json::Value>(line).expect("valid trace record"))
        .find(|record| record["event"] == "agent_rebuilt")
        .expect("agent_rebuilt trace should be recorded");
    assert!(rebuilt["payload"]["active_tools"].is_array());
}

fn summary_integration_fixture(
    summary_model: Option<crate::session::SummaryModelSettings>,
) -> (
    tempfile::TempDir,
    SessionConfig,
    crate::llm::connection::Connection,
    crate::llm::connection::Connection,
    MimirAgentBuilder,
    Option<String>,
) {
    let temp = tempfile::tempdir().expect("tempdir should be created");
    let mut session = SessionConfig::with_id(temp.path(), "summary-session");
    session.dir = temp.path().join("sessions");
    let mut summary_provider = custom_provider_with_cap(
        "summary-provider",
        "Summary Provider",
        "http://127.0.0.1:9/summary",
        "summary-model",
        300_000,
        Some(333),
    );
    summary_provider.models[0].capabilities.thinking = true;
    summary_provider.models[0].thinking_level_map = Some(
        cersei_provider::registry::ThinkingLevelMap::from_effort_values(["low", "medium", "high"]),
    );
    for provider in [
        custom_provider_with_cap(
            "parent-provider",
            "Parent Provider",
            "http://127.0.0.1:9/parent",
            "parent-model",
            100_000,
            Some(111),
        ),
        custom_provider_with_cap(
            "child-provider",
            "Child Provider",
            "http://127.0.0.1:9/child",
            "child-model",
            200_000,
            Some(222),
        ),
        summary_provider,
    ] {
        session
            .custom_providers
            .insert(provider.id.clone(), provider);
    }
    session.summary_model = summary_model;
    let credentials = HashMap::<String, ProviderCredential>::new();
    let parent =
        connection_for_saved_model("parent-provider", "parent-model", &session, &credentials)
            .expect("parent connection should resolve");
    let child = connection_for_saved_model("child-provider", "child-model", &session, &credentials)
        .expect("child connection should resolve");
    let (builder, warning) = MimirAgentBuilder::for_session(
        session.clone(),
        test_mimir_memory(),
        crate::mcp::McpRuntime::empty(),
        &credentials,
    );
    (temp, session, parent, child, builder, warning)
}

fn build_summary_parent_and_child(
    session: &SessionConfig,
    parent_connection: &crate::llm::connection::Connection,
    child_connection: crate::llm::connection::Connection,
    builder: &MimirAgentBuilder,
) -> (cersei_agent::Agent, cersei_agent::Agent) {
    let parent = builder
        .build_parent(ParentAgentBuild {
            connection: parent_connection,
            classifier_connection: None,
            mode: cersei_agent::SessionMode::Build,
            trace_recorder: None,
            interactive: false,
            session_memory: std::sync::Arc::new(cersei_memory::JsonlSessionStore::with_cwd(
                session.dir.clone(),
                &session.cwd,
            )),
            subagents: None,
        })
        .expect("parent agent should build");
    let child = builder
        .build_subagent(crate::subagents::runs::SubagentBuildRequest {
            run_id: "child-run".to_string(),
            launch: crate::subagents::runs::SubagentLaunch {
                agent: "general".to_string(),
                task: "Inspect summary selection".to_string(),
                description: "summary selection".to_string(),
                role_prompt: "Inspect only.".to_string(),
                mode_selection: cersei_agent::turn_mode::code_task_selection(),
                connection: child_connection,
                effective_tools: Vec::new(),
                mcp_servers: crate::subagents::definition::McpServerScope::None,
                preloaded_skills: Vec::new(),
                nickname_candidates: vec!["Child".to_string()],
                reasoning_level: None,
                allocation: crate::subagents::runs::SubagentAllocation::new(
                    std::num::NonZeroU64::new(60).expect("positive timeout"),
                    None,
                )
                .expect("test allocation"),
                run_in_background: false,
                parent_tool_call_id: None,
            },
        })
        .expect("child agent should build");
    (parent, child)
}

#[derive(Clone, Default)]
struct SummaryCaptureProvider {
    requests: Arc<Mutex<Vec<CompletionRequest>>>,
    thinking: bool,
}

impl SummaryCaptureProvider {
    fn requests(&self) -> Vec<CompletionRequest> {
        self.requests
            .lock()
            .expect("summary request lock poisoned")
            .clone()
    }

    fn with_thinking(mut self) -> Self {
        self.thinking = true;
        self
    }
}

#[async_trait]
impl Provider for SummaryCaptureProvider {
    fn name(&self) -> &'static str {
        "summary-capture"
    }

    fn context_window(&self, _model: &str) -> u64 {
        300_000
    }

    fn capabilities(&self, _model: &str) -> ProviderCapabilities {
        ProviderCapabilities {
            streaming: true,
            tool_use: true,
            thinking: self.thinking,
            ..ProviderCapabilities::default()
        }
    }

    async fn complete(&self, request: CompletionRequest) -> cersei_types::Result<CompletionStream> {
        self.requests
            .lock()
            .expect("summary request lock poisoned")
            .push(request);
        let (tx, rx) = mpsc::channel(8);
        let events = [
            StreamEvent::MessageStart {
                id: "message-1".to_string(),
                model: "captured-model".to_string(),
            },
            StreamEvent::ContentBlockStart {
                index: 0,
                block_type: "text".to_string(),
                id: None,
                name: None,
                provider_data: serde_json::Value::Null,
            },
            StreamEvent::TextDelta {
                index: 0,
                text: "### Decisions\n- Captured request.\n### Lessons Learned\n- None.\n### Notes\n- None.\n### Follow-ups\n- None.".to_string(),
            },
            StreamEvent::ContentBlockStop { index: 0 },
            StreamEvent::MessageDelta {
                stop_reason: Some(StopReason::EndTurn),
                usage: Some(Usage::default()),
            },
            StreamEvent::MessageStop,
        ];
        tokio::spawn(async move {
            for event in events {
                if tx.send(event).await.is_err() {
                    break;
                }
            }
        });
        Ok(CompletionStream::new(rx))
    }
}

async fn exercise_main_and_summary(agent: &cersei_agent::Agent) {
    agent
        .run(cersei_agent::RunInput::new(
            "Capture the configured main request.",
        ))
        .await
        .expect("main request should complete");
    cersei_agent::session_memory::generate_and_append_exit_summary(
        agent,
        cersei_agent::session_memory::ExitSummaryReason::SessionEnd,
    )
    .await
    .expect("summary request should complete");
}

fn assert_main_and_summary_requests(
    provider: &SummaryCaptureProvider,
    model: &str,
    max_tokens: u32,
) {
    let requests = provider.requests();
    assert_eq!(requests.len(), 2);
    assert_eq!(requests[0].model, model);
    assert_eq!(requests[0].max_tokens, max_tokens);
    assert_eq!(requests[1].model, model);
    assert_eq!(requests[1].max_tokens, max_tokens);
    assert!(
        requests
            .iter()
            .all(|request| request.options.reasoning_effort.is_none()
                && request.options.thinking_budget.is_none())
    );
}

#[tokio::test]
async fn absent_summary_model_uses_each_built_agents_active_connection() {
    let (_temp, session, parent_connection, child_connection, builder, warning) =
        summary_integration_fixture(None);
    assert!(warning.is_none());
    let parent_provider = SummaryCaptureProvider::default();
    let child_provider = SummaryCaptureProvider::default();
    let builder = builder
        .with_provider_override("parent-provider", Arc::new(parent_provider.clone()))
        .with_provider_override("child-provider", Arc::new(child_provider.clone()));
    let (parent, child) =
        build_summary_parent_and_child(&session, &parent_connection, child_connection, &builder);

    exercise_main_and_summary(&parent).await;
    exercise_main_and_summary(&child).await;

    assert_main_and_summary_requests(&parent_provider, "parent-model", 111);
    assert_main_and_summary_requests(&child_provider, "child-model", 222);
}

#[tokio::test]
async fn invalid_summary_model_warns_once_and_uses_each_active_connection() {
    let invalid = crate::session::SummaryModelSettings {
        provider: "missing-provider".to_string(),
        model: "missing-model".to_string(),
        thinking_effort: Some(ThinkingEffort::Medium),
    };
    let (_temp, session, parent_connection, child_connection, builder, warning) =
        summary_integration_fixture(Some(invalid));
    assert_eq!(
        warning.as_deref(),
        Some(
            "summary model missing-provider/missing-model unavailable; using active model: Configuration error: Unknown provider: 'missing-provider'"
        )
    );
    let parent_provider = SummaryCaptureProvider::default();
    let child_provider = SummaryCaptureProvider::default();
    let builder = builder
        .with_provider_override("parent-provider", Arc::new(parent_provider.clone()))
        .with_provider_override("child-provider", Arc::new(child_provider.clone()));
    let (parent, child) =
        build_summary_parent_and_child(&session, &parent_connection, child_connection, &builder);

    exercise_main_and_summary(&parent).await;
    exercise_main_and_summary(&child).await;

    assert_main_and_summary_requests(&parent_provider, "parent-model", 111);
    assert_main_and_summary_requests(&child_provider, "child-model", 222);
}

#[tokio::test]
async fn explicit_summary_model_is_shared_while_parent_and_child_mains_remain_distinct() {
    let explicit = crate::session::SummaryModelSettings {
        provider: "summary-provider".to_string(),
        model: "summary-model".to_string(),
        thinking_effort: Some(ThinkingEffort::Medium),
    };
    let (_temp, session, parent_connection, child_connection, builder, warning) =
        summary_integration_fixture(Some(explicit));
    assert!(warning.is_none());
    let parent_provider = SummaryCaptureProvider::default();
    let child_provider = SummaryCaptureProvider::default();
    let summary_provider = SummaryCaptureProvider::default().with_thinking();
    let builder = builder
        .with_provider_override("parent-provider", Arc::new(parent_provider.clone()))
        .with_provider_override("child-provider", Arc::new(child_provider.clone()))
        .with_provider_override("summary-provider", Arc::new(summary_provider.clone()));
    let (parent, child) =
        build_summary_parent_and_child(&session, &parent_connection, child_connection, &builder);

    exercise_main_and_summary(&parent).await;
    exercise_main_and_summary(&child).await;

    let parent_requests = parent_provider.requests();
    let child_requests = child_provider.requests();
    let summary_requests = summary_provider.requests();
    assert_eq!(parent_requests.len(), 1);
    assert_eq!(parent_requests[0].model, "parent-model");
    assert_eq!(parent_requests[0].max_tokens, 111);
    assert_eq!(child_requests.len(), 1);
    assert_eq!(child_requests[0].model, "child-model");
    assert_eq!(child_requests[0].max_tokens, 222);
    assert_eq!(summary_requests.len(), 2);
    assert!(
        summary_requests
            .iter()
            .all(|request| { request.model == "summary-model" && request.max_tokens == 333 })
    );
    assert!(summary_requests.iter().all(|request| {
        request.options.reasoning_effort == Some(cersei_provider::registry::ReasoningEffort::Medium)
            && request.options.thinking_budget == ThinkingEffort::Medium.thinking_budget_tokens()
    }));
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
    let toolset = mimir_toolset(
        &session,
        true,
        test_mimir_memory(),
        false,
        Some(runs),
        None,
        None,
    );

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
        None,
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
        None,
    );
    assert!(explore_tools.tools.iter().all(|tool| {
        matches!(
            tool.permission_level(),
            PermissionLevel::None | PermissionLevel::ReadOnly
        ) || tool.name() == cersei_tools::tool_names::SHELL
    }));
    assert!(!explore_tools.installed_tool_names.iter().any(|name| {
        matches!(
            name.as_str(),
            cersei_tools::tool_names::CREATE
                | cersei_tools::tool_names::EDIT_FILE
                | cersei_tools::tool_names::MEMORY_WRITE
        )
    }));
}

#[test]
fn named_subagent_mcp_scope_rejects_unconfigured_servers() {
    let session = SessionConfig::with_id(tempfile::tempdir().unwrap().path(), "session-a");
    let builder = MimirAgentBuilder::new(
        session,
        test_mimir_memory(),
        crate::mcp::McpRuntime::empty(),
    );
    let scope =
        crate::subagents::definition::McpServerScope::Named(BTreeSet::from(
            ["missing".to_string()],
        ));

    let result = builder.mcp_tool(&scope);

    assert!(result.is_err());
    assert!(
        result
            .err()
            .unwrap()
            .to_string()
            .contains("unconfigured MCP server(s): missing")
    );
}

#[test]
fn child_role_outcomes_match_read_only_and_write_capable_modes() {
    let read_only = super::subagent_role_prompt(
        "Investigate authentication.",
        &ModeCandidates::single(TurnMode::Build(BuildSubmode::AdvancedChat)),
    );
    assert!(read_only.contains("findings with concrete evidence"));
    assert!(read_only.contains("remaining concerns"));
    assert!(read_only.contains("Do not modify files"));
    assert!(!read_only.contains("changed files"));

    let write_capable = super::subagent_role_prompt(
        "Refactor authentication.",
        &cersei_agent::turn_mode::code_task_selection(),
    );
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
fn mimir_tool_catalog_names_match_product_contract_and_vision_capability() {
    let session = SessionConfig::with_id(tempfile::tempdir().unwrap().path(), "session-a");
    let interactive = mimir_toolset_for_test(&session, true);
    let headless = mimir_toolset_for_test(&session, false);
    let vision = mimir_toolset(
        &session,
        true,
        test_mimir_memory(),
        true,
        None,
        None,
        Some(crate::mcp::McpTool::new(crate::mcp::McpRuntime::empty())),
    );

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
    let vision_names = vision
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
        crate::mcp::TOOL_NAME,
    ]
    .iter()
    .map(|name| (*name).to_string())
    .collect::<HashSet<_>>();
    let expected_headless = expected_interactive
        .iter()
        .filter(|name| name.as_str() != cersei_tools::tool_names::ASK_USER)
        .cloned()
        .collect::<HashSet<_>>();
    let expected_vision = expected_interactive
        .iter()
        .cloned()
        .chain(std::iter::once(
            cersei_tools::tool_names::VIEW_IMAGE.to_string(),
        ))
        .collect::<HashSet<_>>();

    assert_eq!(interactive_names, expected_interactive);
    assert_eq!(headless_names, expected_headless);
    assert_eq!(vision_names, expected_vision);
}

#[test]
fn unreal_kit_agents_load_against_the_product_catalog() {
    let session = SessionConfig::with_id(tempfile::tempdir().unwrap().path(), "session-a");
    let toolset = mimir_toolset_for_test(&session, false);
    let mut known_tools = toolset.installed_tool_names;
    known_tools.push(crate::mcp::TOOL_NAME.to_string());
    let templates = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join("kits/unreal/templates");
    let skills = std::fs::read_dir(templates.join("skills"))
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .collect::<Vec<_>>();
    let catalog = crate::subagents::catalog::AgentCatalog::from_roots(
        crate::subagents::catalog::CatalogRoots {
            user_agents_dir: templates.join("missing-user-agents"),
            project_agents_dir: Some(templates.join("agents")),
        },
        &known_tools,
        &skills,
        &["ue-mcp".to_string()],
    );

    assert!(catalog.warnings().is_empty(), "{:?}", catalog.warnings());
    assert_eq!(catalog.definitions().len(), 11);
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
        let selection = SelectedMode::new(mode, ModeSelectionOrigin::Requested);
        let tools = mimir_toolset_for_test(&session, true).tools;
        for tool in tools
            .iter()
            .filter(|tool| mimir_tool_visible(selection, tool.as_ref()))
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
