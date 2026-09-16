use std::{
    collections::{BTreeSet, HashMap, HashSet},
    sync::{Arc, Mutex},
};

use async_trait::async_trait;
use mimir_agent::events::{RunEvent, SessionEvent};
use mimir_agent::turn_mode::{BuildSubmode, ModeCandidates, TurnMode};
use mimir_provider::registry::{
    ApiFormat, AuthRequirement, CredentialKind, ModelSpec, ProviderCredential, ProviderSpec,
};
use mimir_provider::{CompletionRequest, CompletionStream, Provider, ProviderCapabilities};
use mimir_tools::{PermissionLevel, ToolUseScope};
use mimir_types::{StopReason, StreamEvent, Usage};

use tokio::sync::{Notify, mpsc};

use crate::config::ConfigStore;

use crate::llm::connection::{connection_for_saved_model, prepare_session_catalog};
use crate::observability::AgentTraceRecorder;
use crate::session::{SessionConfig, ThinkingEffort};

use super::{
    MimirAgentBuilder, ParentAgentBuild, reasoning_options_for_connection,
    tools::{
        catalog_installed_tool_names, catalog_model_visible_tool_names, session_tool_catalog,
        tool_view_for_agent,
    },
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
        cache_hints: mimir_provider::ProviderCacheHintPolicy::disabled(),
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

#[expect(
    clippy::fn_params_excessive_bools,
    reason = "these flags represent independent capabilities or concurrent state, not mutually exclusive alternatives"
)]
fn tool_view_for_test(
    session: &SessionConfig,
    interactive: bool,
    model_supports_images: bool,
    has_subagents: bool,
    tool_policy: Option<&crate::subagents::definition::ToolPolicy>,
) -> mimir_tools::ToolCatalogView {
    let runs = crate::subagents::runs::SubagentRuns::new(
        session.id.clone(),
        session.subagents.max_concurrent,
        |_| {},
    );
    let tools = session_tool_catalog(session, runs, crate::mcp::McpRuntime::empty());
    tool_view_for_agent(
        &tools.catalog,
        interactive,
        model_supports_images,
        has_subagents,
        tool_policy,
        false,
    )
}

fn mimir_tools(session: &SessionConfig) -> mimir_tools::ToolCatalogSnapshot {
    tool_view_for_test(session, true, true, true, None).snapshot()
}

#[test]
fn agent_builds_receive_isolated_tool_extension_maps() {
    let builder = MimirAgentBuilder::new(
        SessionConfig::with_id(".", "isolated-extensions"),
        crate::mcp::McpRuntime::empty(),
        mimir_tools::prompt_context::PromptContextRegistry::new(),
    );
    builder.tool_extensions.insert(41_u8);

    let parent_extensions = builder.agent_tool_extensions();
    parent_extensions.insert(mimir_types::GoalContext::new(
        mimir_types::GoalId::new("goal-parent"),
        None,
    ));
    let child_extensions = builder.agent_tool_extensions();

    assert_eq!(child_extensions.get::<u8>().as_deref(), Some(&41));
    assert!(child_extensions.get::<mimir_types::GoalContext>().is_none());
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

    assert_eq!(connection.context_window(), 1_000_000);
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
        Some(mimir_provider::registry::ThinkingLevelMap::from_effort_values(["high", "max"]));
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
        connection.capabilities(),
        Some(ThinkingEffort::Medium),
    );

    assert_eq!(
        options.reasoning_effort,
        Some(mimir_provider::registry::ReasoningEffort::High)
    );
    assert_eq!(
        options.thinking_budget,
        ThinkingEffort::High.thinking_budget_tokens()
    );
}

#[tokio::test]
async fn session_catalog_roundtrip_preserves_native_max_reasoning_metadata() {
    let mut session = SessionConfig::with_id(".", "reasoning-roundtrip");
    const MODELS: [(&str, u64, bool); 2] = [
        ("glm-5.3-flash", 372_000, false),
        ("deepseek-v4.1-flash", 256_000, true),
    ];
    let mut provider = custom_provider(
        "ollama-cloud",
        "Ollama Cloud",
        "http://127.0.0.1:9/v1",
        "glm-5.3-flash",
        1_000_000,
    );
    provider.auth = AuthRequirement::Optional;
    let template = provider.models[0].clone();
    provider.models.clear();
    for (model_id, context_window, thinking_toggle) in MODELS {
        let mut model = template.clone();
        model.id = model_id.to_string();
        // Effective per-model context limits and reasoning controls must survive together.
        model.context_window = Some(context_window);
        model.capabilities.thinking = true;
        model.thinking_level_map = Some(
            mimir_provider::registry::ThinkingLevelMap::from_effort_values(["low", "high", "max"]),
        );
        model.thinking_toggle = thinking_toggle;
        provider.models.push(model);
    }
    session
        .custom_providers
        .insert(provider.id.clone(), provider);
    let credentials = HashMap::<String, ProviderCredential>::new();
    let _registrations = prepare_session_catalog(
        &mut session,
        mimir_provider::catalog::ModelProviderCatalog::new(),
        &credentials,
    )
    .await
    .expect("native models should register in the session catalog");
    let catalog_ids = session
        .model_catalog
        .0
        .models()
        .into_iter()
        .map(|model| model.id)
        .collect::<Vec<_>>();
    assert!(
        catalog_ids
            .iter()
            .any(|id| id == "ollama-cloud/glm-5.3-flash"),
        "prepared catalog models: {catalog_ids:?}"
    );

    for (model_id, context_window, thinking_toggle) in MODELS {
        let provider_id = "ollama-cloud";
        let connection = connection_for_saved_model(provider_id, model_id, &session, &credentials)
            .expect("catalog model should resolve");
        assert!(
            connection.resolved().is_none(),
            "catalog resolution must exercise metadata roundtrip"
        );
        assert_eq!(connection.context_window(), context_window);
        assert_eq!(connection.thinking_toggle(), thinking_toggle);
        assert!(connection.thinking_level_map().is_some_and(|map| {
            map.supports_effort(mimir_provider::registry::ReasoningEffort::Max)
        }));
        let options = reasoning_options_for_connection(
            &connection,
            connection.capabilities(),
            Some(ThinkingEffort::Max),
        );
        assert_eq!(
            options.reasoning_effort,
            Some(mimir_provider::registry::ReasoningEffort::Max),
            "{provider_id}/{model_id} should preserve native max reasoning support",
        );
    }
}

#[tokio::test]
async fn rebuilt_agent_trace_follows_queued_session_observations() {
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
        crate::mcp::McpRuntime::empty(),
        mimir_tools::prompt_context::PromptContextRegistry::new(),
    )
    .with_test_provider(
        "custom-local",
        "test-model",
        Arc::new(SummaryCaptureProvider::default()),
    );
    let broker = builder.observation_broker.clone();
    let entered = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let trace_registration = broker.observe(mimir_agent::ObservationOwner::native("trace"), {
        let entered = Arc::clone(&entered);
        let release = Arc::clone(&release);
        let trace = trace_recorder.clone();
        move |observation| {
            let entered = Arc::clone(&entered);
            let release = Arc::clone(&release);
            let trace = trace.clone();
            async move {
                entered.notify_one();
                release.notified().await;
                trace
                    .record_observation(&observation)
                    .map_err(|error| error.to_string())
            }
        }
    });
    let previous_agent = mimir_agent::Agent::builder()
        .provider(SummaryCaptureProvider::default())
        .session_id("session-a")
        .observation_broker(broker.clone(), "previous", None::<String>)
        .build()
        .expect("previous agent should build");
    previous_agent
        .event_emitter()
        .emit(SessionEvent::Run(RunEvent::Status(
            "queued-before-rebuild".to_string(),
        )));
    entered.notified().await;

    let _replacement = builder
        .build_parent(ParentAgentBuild {
            connection: &connection,
            classifier_connection: None,
            mode: mimir_agent::SessionMode::Build,
            trace_recorder: Some(trace_recorder),
            interactive: false,
            session_memory: std::sync::Arc::new(mimir_memory::JsonlSessionStore::with_cwd(
                session.dir.clone(),
                &session.cwd,
            )),
            subagents: None,
        })
        .expect("agent should build");

    let blocked_trace =
        std::fs::read_to_string(session.trace_path()).expect("trace file should be readable");
    assert!(
        blocked_trace
            .lines()
            .all(|line| !line.contains("agent_rebuilt")),
        "rebuild metadata must not overtake a queued observation"
    );

    release.notify_one();
    broker.drain().await;
    trace_registration.retire().await;

    assert_rebuilt_trace_follows_status(&session);
}

fn assert_rebuilt_trace_follows_status(session: &SessionConfig) {
    let records = std::fs::read_to_string(session.trace_path())
        .expect("trace file should be readable")
        .lines()
        .map(|line| serde_json::from_str::<serde_json::Value>(line).expect("valid trace record"))
        .collect::<Vec<_>>();
    assert_eq!(records.len(), 3);
    assert_eq!(records[0]["event"], "trace_start");
    assert_eq!(records[1]["event"], "status");
    assert_eq!(
        records[1]["payload"]["event"]["preview"],
        "queued-before-rebuild"
    );
    assert_eq!(records[2]["event"], "agent_rebuilt");
    assert!(records[2]["payload"]["active_tools"].is_array());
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
        mimir_provider::registry::ThinkingLevelMap::from_effort_values(["low", "medium", "high"]),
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
    let config_store = ConfigStore::from_agent_dir(temp.path().join("agent"));

    let mcp = crate::mcp::McpRuntime::empty();
    let runs = crate::subagents::runs::SubagentRuns::new(
        session.id.clone(),
        session.subagents.max_concurrent,
        |_| {},
    );
    let tools = super::tools::session_tool_catalog(&session, runs, mcp.clone());
    let (builder, warning) = MimirAgentBuilder::for_session(
        session.clone(),
        mcp,
        tools.catalog,
        crate::skills::prompt_context_registry_for_session(&session),
        &config_store,
        &credentials,
    );
    (temp, session, parent, child, builder, warning)
}

fn build_summary_parent_and_child(
    session: &SessionConfig,
    parent_connection: &crate::llm::connection::Connection,
    child_connection: crate::llm::connection::Connection,
    builder: &MimirAgentBuilder,
) -> (mimir_agent::Agent, mimir_agent::Agent) {
    let parent = builder
        .build_parent(ParentAgentBuild {
            connection: parent_connection,
            classifier_connection: None,
            mode: mimir_agent::SessionMode::Build,
            trace_recorder: None,
            interactive: false,
            session_memory: std::sync::Arc::new(mimir_memory::JsonlSessionStore::with_cwd(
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
                role: None,
                _profile: None,
                attempt: crate::subagents::runs::SubagentAttemptInput {
                    brief: mimir_types::SubagentBrief {
                        objective: "Inspect summary selection".to_string(),
                        scope: None,
                        known_findings: Vec::new(),
                        constraints: Vec::new(),
                        acceptance_criteria: Vec::new(),
                        verification: Vec::new(),
                    },
                    parent_context: mimir_agent::DelegationContextSnapshot {
                        current_request: "Inspect summary selection".to_string(),
                        references: Vec::new(),
                        skills: Vec::new(),
                        task_intent: mimir_types::TaskIntent::CodeTask,
                        plan_markdown: None,
                        plan_artifact: None,
                        issue_updates: Vec::new(),
                        parent_session_mode: mimir_types::SessionMode::Build,
                        parent_turn_mode: mimir_types::TurnMode::Build(
                            mimir_types::BuildSubmode::Code,
                        ),
                    },
                    description: "summary selection".to_string(),

                    operation: crate::subagents::assignment::DelegationOperation::Launch,
                    relations: crate::subagents::assignment::DelegationRelations::default(),
                    handoff: None,
                    execution_window: Some(mimir_agent::ExecutionWindow::new(
                        std::time::Duration::from_mins(1),
                        mimir_agent::ExecutionBudgetSource::SubagentAllocation,
                    )),
                    run_in_background: false,
                    parent_invocation_id: None,
                },

                role_context: None,
                working_dir: session.cwd.clone(),
                role_prompt: "Inspect only.".to_string(),
                mode_selection: mimir_agent::turn_mode::code_task_selection(),
                connection: child_connection,
                effective_tools: Vec::new(),
                mcp_servers: crate::subagents::definition::McpServerScope::None,
                preloaded_skills: Vec::new(),
                reasoning_level: None,
                definition_timeout: std::num::NonZeroU64::new(60),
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

    async fn complete(&self, request: CompletionRequest) -> mimir_types::Result<CompletionStream> {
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

async fn exercise_main(agent: &mimir_agent::Agent) {
    agent
        .run(mimir_agent::RunInput::new(
            "Capture the configured main request.",
        ))
        .await
        .expect("main request should complete");
}

fn assert_main_request(provider: &SummaryCaptureProvider, model: &str, max_tokens: u32) {
    let requests = provider.requests();
    assert_eq!(requests.len(), 1);
    assert_eq!(requests[0].model, model);
    assert_eq!(requests[0].max_tokens, max_tokens);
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
        .with_test_provider(
            "parent-provider",
            "parent-model",
            Arc::new(parent_provider.clone()),
        )
        .with_test_provider(
            "child-provider",
            "child-model",
            Arc::new(child_provider.clone()),
        );
    let (parent, child) =
        build_summary_parent_and_child(&session, &parent_connection, child_connection, &builder);

    exercise_main(&parent).await;
    exercise_main(&child).await;

    assert_main_request(&parent_provider, "parent-model", 111);
    assert_main_request(&child_provider, "child-model", 222);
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
        .with_test_provider(
            "parent-provider",
            "parent-model",
            Arc::new(parent_provider.clone()),
        )
        .with_test_provider(
            "child-provider",
            "child-model",
            Arc::new(child_provider.clone()),
        );
    let (parent, child) =
        build_summary_parent_and_child(&session, &parent_connection, child_connection, &builder);

    exercise_main(&parent).await;
    exercise_main(&child).await;

    assert_main_request(&parent_provider, "parent-model", 111);
    assert_main_request(&child_provider, "child-model", 222);
}

#[tokio::test]
async fn explicit_summary_model_does_not_replace_active_turn_providers() {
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
        .with_test_provider(
            "parent-provider",
            "parent-model",
            Arc::new(parent_provider.clone()),
        )
        .with_test_provider(
            "child-provider",
            "child-model",
            Arc::new(child_provider.clone()),
        )
        .with_test_provider(
            "summary-provider",
            "summary-model",
            Arc::new(summary_provider.clone()),
        );
    let (parent, child) =
        build_summary_parent_and_child(&session, &parent_connection, child_connection, &builder);

    exercise_main(&parent).await;
    exercise_main(&child).await;

    let parent_requests = parent_provider.requests();
    let child_requests = child_provider.requests();
    let summary_requests = summary_provider.requests();
    assert_eq!(parent_requests.len(), 1);
    assert_eq!(parent_requests[0].model, "parent-model");
    assert_eq!(parent_requests[0].max_tokens, 111);
    assert_eq!(child_requests.len(), 1);
    assert_eq!(child_requests[0].model, "child-model");
    assert_eq!(child_requests[0].max_tokens, 222);
    assert!(summary_requests.is_empty());
}

fn tools_include_skill_status_and_submission_contracts() {
    let session = SessionConfig::with_id(tempfile::tempdir().unwrap().path(), "session-a");
    let tools = mimir_tools(&session);

    assert!(
        tools
            .iter()
            .any(|tool| tool.name() == mimir_tools::tool_names::SKILL)
    );
    assert!(
        tools
            .iter()
            .any(|tool| tool.name() == mimir_tools::tool_names::UPDATE_STATUS)
    );
    assert!(
        tools
            .iter()
            .any(|tool| tool.name() == mimir_tools::tool_names::SUBMIT)
    );
    assert!(
        tools
            .iter()
            .any(|tool| tool.name() == mimir_tools::tool_names::INTERMEDIATE_ANSWER)
    );
}

fn broad_code_discovery_tools_are_available_in_plan_mode() {
    let session = SessionConfig::with_id(tempfile::tempdir().unwrap().path(), "session-a");
    let tools = mimir_tools(&session);

    assert!(tools.iter().any(|tool| {
        tool.name() == mimir_tools::tool_names::GREP
            && tool.descriptor().use_scope() == ToolUseScope::AllModes
    }));
    assert!(tools.iter().any(|tool| {
        tool.name() == mimir_tools::tool_names::GLOB
            && tool.descriptor().use_scope() == ToolUseScope::AllModes
    }));
}

fn plan_mode_trace_available_tools_include_shell_tool() {
    let tmp = tempfile::tempdir().unwrap();
    let session = SessionConfig::with_id(tmp.path(), "session-a");
    let tools = tool_view_for_test(&session, true, false, true, None);

    let installed = catalog_installed_tool_names(&tools);
    assert!(installed.contains(&mimir_tools::tool_names::SHELL.to_string()));

    let available_tools = catalog_model_visible_tool_names(mimir_agent::SessionMode::Plan, &tools);
    assert!(available_tools.contains(&mimir_tools::tool_names::READ_FILE.to_string()));
    assert!(!available_tools.contains(&"submit_plan".to_string()));
    assert!(available_tools.contains(&mimir_tools::tool_names::SUBMIT.to_string()));
    assert!(available_tools.contains(&mimir_tools::tool_names::INTERMEDIATE_ANSWER.to_string()));
    assert!(available_tools.contains(&mimir_tools::tool_names::SHELL.to_string()));
}

fn build_mode_visible_tools_include_source_edit_tools() {
    let tmp = tempfile::tempdir().unwrap();
    let session = SessionConfig::with_id(tmp.path(), "session-a");
    let tools = tool_view_for_test(&session, true, false, true, None);

    let available_tools = catalog_model_visible_tool_names(mimir_agent::SessionMode::Build, &tools);
    assert!(available_tools.contains(&mimir_tools::tool_names::WRITE_FILE.to_string()));
    assert!(available_tools.contains(&mimir_tools::tool_names::EDIT_FILE.to_string()));
}

fn parent_toolset_installs_mimir_subagent_tools() {
    let session = SessionConfig::with_id(tempfile::tempdir().unwrap().path(), "session-a");
    let tools = tool_view_for_test(&session, true, false, true, None);
    let names = catalog_installed_tool_names(&tools);

    for name in [
        crate::subagents::definition::AGENT_TOOL_NAME,
        crate::subagents::definition::GET_SUBAGENT_RESULT_TOOL_NAME,
        crate::subagents::definition::SEND_SUBAGENT_MESSAGE_TOOL_NAME,
    ] {
        assert!(names.iter().any(|tool| tool == name));
    }
}

fn child_toolsets_are_non_recursive_and_explore_is_strictly_read_only() {
    let session = SessionConfig::with_id(tempfile::tempdir().unwrap().path(), "session-a");
    let [general, explore, _, _] = crate::subagents::definition::AgentDefinition::builtins();
    let general_tools = tool_view_for_test(&session, false, true, false, Some(&general.tools));
    let general_names = catalog_installed_tool_names(&general_tools);
    assert!(general_names.contains(&mimir_tools::tool_names::EDIT_FILE.to_string()));
    for forbidden in [
        mimir_tools::tool_names::ASK_USER,
        crate::subagents::definition::AGENT_TOOL_NAME,
        crate::subagents::definition::GET_SUBAGENT_RESULT_TOOL_NAME,
        crate::subagents::definition::SEND_SUBAGENT_MESSAGE_TOOL_NAME,
    ] {
        assert!(!general_names.iter().any(|name| name == forbidden));
    }

    let explore_tools = tool_view_for_test(&session, false, true, false, Some(&explore.tools));
    let explore_snapshot = explore_tools.snapshot();
    assert!(explore_snapshot.iter().all(|tool| matches!(
        tool.descriptor().permission_level(),
        PermissionLevel::None | PermissionLevel::ReadOnly
    )));
    assert!(!explore_snapshot.names().iter().any(|name| {
        matches!(
            name.as_str(),
            mimir_tools::tool_names::WRITE_FILE
                | mimir_tools::tool_names::EDIT_FILE
                | mimir_tools::tool_names::SHELL
        )
    }));
}

#[test]
fn named_subagent_mcp_scope_rejects_unconfigured_servers() {
    let session = SessionConfig::with_id(tempfile::tempdir().unwrap().path(), "session-a");
    let builder = MimirAgentBuilder::new(
        session,
        crate::mcp::McpRuntime::empty(),
        mimir_tools::prompt_context::PromptContextRegistry::new(),
    );
    let scope =
        crate::subagents::definition::McpServerScope::Named(BTreeSet::from(
            ["missing".to_string()],
        ));

    let result = builder.mcp_access(&scope);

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
fn built_in_role_prompt_is_exact_and_custom_prompts_keep_runtime_guidance() {
    let built_in = super::subagent_role_prompt(
        crate::subagents::definition::REVIEW_PROMPT,
        true,
        &ModeCandidates::single(TurnMode::Build(BuildSubmode::Investigate)),
    );
    assert_eq!(built_in, crate::subagents::definition::REVIEW_PROMPT);
    assert!(!built_in.contains("Return concise findings"));

    let custom = super::subagent_role_prompt(
        "Investigate authentication.",
        false,
        &ModeCandidates::single(TurnMode::Build(BuildSubmode::Investigate)),
    );
    assert!(custom.contains("findings with concrete evidence"));
    assert!(custom.contains("Do not modify files"));
}

#[test]
fn ask_user_is_interactive_only_in_mimir_toolset() {
    let session = SessionConfig::with_id(tempfile::tempdir().unwrap().path(), "session-a");
    let interactive = tool_view_for_test(&session, true, false, false, None);
    let headless = tool_view_for_test(&session, false, false, false, None);

    assert!(
        catalog_installed_tool_names(&interactive)
            .contains(&mimir_tools::tool_names::ASK_USER.to_string())
    );
    assert!(
        !catalog_installed_tool_names(&headless)
            .contains(&mimir_tools::tool_names::ASK_USER.to_string())
    );
}

fn mimir_tool_catalog_names_match_product_contract_and_vision_capability() {
    let session = SessionConfig::with_id(tempfile::tempdir().unwrap().path(), "session-a");
    let interactive = tool_view_for_test(&session, true, false, false, None);
    let headless = tool_view_for_test(&session, false, false, false, None);
    let vision = tool_view_for_test(&session, true, true, false, None);

    let interactive_names = interactive
        .snapshot()
        .names()
        .into_iter()
        .collect::<HashSet<_>>();
    let headless_names = headless
        .snapshot()
        .names()
        .into_iter()
        .collect::<HashSet<_>>();
    let vision_names = vision
        .snapshot()
        .names()
        .into_iter()
        .collect::<HashSet<_>>();
    let mut expected_interactive = [
        mimir_tools::tool_names::READ_FILE,
        mimir_tools::tool_names::WRITE_FILE,
        mimir_tools::tool_names::EDIT_FILE,
        mimir_tools::tool_names::GLOB,
        mimir_tools::tool_names::GREP,
        mimir_tools::tool_names::SHELL,
        mimir_tools::tool_names::WEB_FETCH,
        mimir_tools::tool_names::UPDATE_STATUS,
        mimir_tools::tool_names::SUBMIT,
        mimir_tools::tool_names::UPDATE_GOAL,
        mimir_tools::tool_names::FINISH_GOAL,
        mimir_tools::tool_names::INTERMEDIATE_ANSWER,
        mimir_tools::tool_names::ASK_USER,
        mimir_tools::tool_names::SKILL,
    ]
    .into_iter()
    .map(str::to_string)
    .collect::<HashSet<_>>();
    let search = mimir_tools::web_search::WebSearchTool::with_provider(session.web_search_provider);
    if mimir_tools::Tool::is_available(&search) {
        expected_interactive.insert(mimir_tools::tool_names::WEB_SEARCH.to_string());
    }
    let expected_headless = expected_interactive
        .iter()
        .filter(|name| name.as_str() != mimir_tools::tool_names::ASK_USER)
        .cloned()
        .collect::<HashSet<_>>();
    let expected_vision = expected_interactive
        .iter()
        .cloned()
        .chain(std::iter::once(
            mimir_tools::tool_names::VIEW_IMAGE.to_string(),
        ))
        .collect::<HashSet<_>>();

    assert_eq!(interactive_names, expected_interactive);
    assert_eq!(headless_names, expected_headless);
    assert_eq!(vision_names, expected_vision);
}

fn subagent_build_catalog_excludes_plan_only_tools() {
    let session = SessionConfig::with_id(tempfile::tempdir().unwrap().path(), "session-a");
    let tools = tool_view_for_test(&session, false, false, false, None);
    let visible = catalog_model_visible_tool_names(mimir_agent::SessionMode::Build, &tools);

    assert!(visible.contains(&mimir_tools::tool_names::READ_FILE.to_string()));
    assert!(visible.contains(&mimir_tools::tool_names::WRITE_FILE.to_string()));
    assert!(!visible.contains(&mimir_tools::tool_names::SUBMIT.to_string()));
    assert!(!visible.contains(&mimir_tools::tool_names::INTERMEDIATE_ANSWER.to_string()));
}

fn mimir_tool_contract_tiers_have_exact_membership() {
    let tmp = tempfile::tempdir().unwrap();
    let session = SessionConfig::with_id(tmp.path(), "session-a");
    let tools = tool_view_for_test(&session, true, true, true, None).snapshot();

    let mut compact = HashSet::new();
    let mut detailed = HashSet::new();
    for tool in tools.iter() {
        let contract = tool.descriptor().contract();
        let target = if contract.usage.trim().is_empty()
            && contract.examples.is_empty()
            && contract.recovery.trim().is_empty()
        {
            &mut compact
        } else {
            &mut detailed
        };
        target.insert(contract.name.clone());
    }

    let mut expected_compact = [
        mimir_tools::tool_names::READ_FILE,
        mimir_tools::tool_names::WRITE_FILE,
        mimir_tools::tool_names::GLOB,
        mimir_tools::tool_names::GREP,
        mimir_tools::tool_names::WEB_FETCH,
        mimir_tools::tool_names::UPDATE_STATUS,
        mimir_tools::tool_names::INTERMEDIATE_ANSWER,
        mimir_tools::tool_names::UPDATE_GOAL,
        mimir_tools::tool_names::FINISH_GOAL,
        mimir_tools::tool_names::ASK_USER,
        mimir_tools::tool_names::SKILL,
        mimir_tools::tool_names::VIEW_IMAGE,
    ]
    .into_iter()
    .map(str::to_string)
    .collect::<HashSet<_>>();
    let search = mimir_tools::web_search::WebSearchTool::with_provider(session.web_search_provider);
    if mimir_tools::Tool::is_available(&search) {
        expected_compact.insert(mimir_tools::tool_names::WEB_SEARCH.to_string());
    }
    let expected_detailed = [
        crate::subagents::definition::AGENT_TOOL_NAME,
        crate::subagents::definition::GET_SUBAGENT_RESULT_TOOL_NAME,
        crate::subagents::definition::SEND_SUBAGENT_MESSAGE_TOOL_NAME,
        mimir_tools::tool_names::EDIT_FILE,
        mimir_tools::tool_names::SHELL,
        mimir_tools::tool_names::SUBMIT,
    ]
    .into_iter()
    .map(str::to_string)
    .collect::<HashSet<_>>();

    assert_eq!(compact, expected_compact);
    assert_eq!(detailed, expected_detailed);
}

#[test]
fn agent_tool_contract_matrix() {
    let cases: [(&str, fn()); 9] = [
        (
            "tools_include_skill_status_and_submission_contracts",
            tools_include_skill_status_and_submission_contracts,
        ),
        (
            "broad_code_discovery_tools_are_available_in_plan_mode",
            broad_code_discovery_tools_are_available_in_plan_mode,
        ),
        (
            "plan_mode_trace_available_tools_include_shell_tool",
            plan_mode_trace_available_tools_include_shell_tool,
        ),
        (
            "build_mode_visible_tools_include_source_edit_tools",
            build_mode_visible_tools_include_source_edit_tools,
        ),
        (
            "parent_toolset_installs_mimir_subagent_tools",
            parent_toolset_installs_mimir_subagent_tools,
        ),
        (
            "child_toolsets_are_non_recursive_and_explore_is_strictly_read_only",
            child_toolsets_are_non_recursive_and_explore_is_strictly_read_only,
        ),
        (
            "mimir_tool_catalog_names_match_product_contract_and_vision_capability",
            mimir_tool_catalog_names_match_product_contract_and_vision_capability,
        ),
        (
            "subagent_build_catalog_excludes_plan_only_tools",
            subagent_build_catalog_excludes_plan_only_tools,
        ),
        (
            "mimir_tool_contract_tiers_have_exact_membership",
            mimir_tool_contract_tiers_have_exact_membership,
        ),
    ];
    for (label, run) in cases {
        assert!(
            std::panic::catch_unwind(run).is_ok(),
            "agent-tool-contract-matrix case `{label}` failed"
        );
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
