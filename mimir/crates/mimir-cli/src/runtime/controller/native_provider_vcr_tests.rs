//! Real native-provider recordings for CLI-owned direct runtime workflows.

use std::{collections::HashMap, path::Path, sync::Arc};

use mimir_agent::{DelegationContextSnapshot, RunInput, SessionMode};
use mimir_memory::PlanLifecycleStatus;
use mimir_plugin::session_control::PlanDecision;
use mimir_test_support::{
    NormalizationRule,
    native_vcr::{self, DEEPSEEK, LUNA, ScenarioModel},
};
use mimir_tools::{Extensions, Tool, ToolContext, ToolRuntimeState};
use mimir_types::{BuildSubmode, StopReason, TaskIntent};
use serde_json::json;
use tokio_util::sync::CancellationToken;

use super::SessionController;
use crate::{
    agent::{MimirAgentBuilder, ParentAgentBuild},
    llm::connection::connection_for_saved_model,
    runtime::{RuntimeHost, SessionFrontend, SessionHost},
    session::{SessionConfig, ThinkingEffort},
    subagents::{runs::SubagentRuns, tools::AgentTool},
};

const DELEGATION_SENTINEL: &str = "luna-child-ember-482";
const IMPLEMENTATION_SENTINEL: &str = "deepseek-plan-forge-917";

fn fixture_root() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/recordings/workflows")
}

fn workflow_options(elapsed_clock: bool) -> mimir_test_support::TransportOptions {
    let mut options = native_vcr::options(elapsed_clock);
    // TempDir randomizes the real session cwd between capture and replay.
    options.normalization_rules.push(NormalizationRule::replace(
        "workflow-temp-dir",
        r"/tmp/mimir-vcr-(?:plan|delegation)-[A-Za-z0-9]+",
        "/tmp/<workflow-temp>",
    ));
    options.normalization_rules.push(NormalizationRule::replace(
        "delegation-assignment-id",
        r"assignment-\d{4}-\d{2}-\d{2}T\d{2}-\d{2}-\d{2}-\d{3}Z_[0-9a-f-]{36}",
        "assignment-<id>",
    ));

    options.normalization_rules.push(NormalizationRule::replace(
        "plan-artifact-filename",
        r"\.mimir/plans/\d{4}-\d{2}-\d{2}t\d{2}-\d{2}-\d{2}-[a-z0-9-]+\.md",
        ".mimir/plans/<plan-file>.md",
    ));

    options.normalization_rules.push(NormalizationRule::replace(
        "plan-context-token-count",
        r"Context: reconciled prompt \d+/1048576 tokens",
        "Context: reconciled prompt <tokens>/1048576 tokens",
    ));
    options.normalization_rules.push(NormalizationRule::replace(
        "submit-tool-duration",
        r"#1 r0 tool:submit \d+ms",
        "#1 r0 tool:submit <duration>ms",
    ));

    options
}

fn session_config(temp: &tempfile::TempDir, id: &str) -> SessionConfig {
    let mut session = SessionConfig::with_id(temp.path(), id);
    session.dir = temp.path().join("sessions");
    session.agent_dir = temp.path().join("agent");
    session.thinking_effort = ThinkingEffort::Medium;
    session
}

fn configured_builder(
    session: &SessionConfig,
    model: ScenarioModel,
    provider: Arc<dyn mimir_provider::Provider>,
) -> (MimirAgentBuilder, crate::llm::connection::Connection) {
    let builder = MimirAgentBuilder::new(
        session.clone(),
        crate::mcp::McpRuntime::empty(),
        mimir_tools::prompt_context::PromptContextRegistry::new(),
    )
    .with_test_provider(model.provider, model.model, provider);
    let connection =
        connection_for_saved_model(model.provider, model.model, session, &HashMap::new())
            .expect("resolve registered native provider");
    assert_eq!(connection.context_window(), model.context_window);
    (builder, connection)
}

async fn exercise_delegation(
    endpoint: String,
    record: bool,
) -> Result<
    (
        mimir_tools::ToolResult,
        Vec<crate::subagents::runs::SubagentSnapshot>,
        Vec<(mimir_types::SubagentRunStatus, Option<String>)>,
    ),
    String,
> {
    let temp = tempfile::Builder::new()
        .prefix("mimir-vcr-delegation-")
        .tempdir()
        .map_err(|error| error.to_string())?;
    let session = session_config(&temp, "native-vcr-delegation");
    let (builder, connection) = configured_builder(
        &session,
        LUNA,
        native_vcr::provider(&endpoint, record, LUNA),
    );
    let parent = Arc::new(
        builder
            .build_parent(ParentAgentBuild {
                connection: &connection,
                classifier_connection: None,
                mode: SessionMode::Build,
                trace_recorder: None,
                interactive: false,
                session_memory: Arc::new(mimir_memory::JsonlSessionStore::temporary()),
                subagents: None,
            })
            .map_err(|error| error.to_string())?,
    );
    let runs = SubagentRuns::new(session.id.clone(), 1, |_| {});
    let journal = mimir_memory::DelegationStore::new(temp.path().join("delegations"), &session.id)
        .map_err(|error| error.to_string())?;
    runs.set_journal(journal.clone());
    crate::subagents::runtime::configure(&runs, &connection, &builder, &HashMap::new(), false);

    let extensions = Extensions::default();
    extensions.insert(DelegationContextSnapshot {
        current_request: "Delegate a deterministic child response.".to_string(),
        references: Vec::new(),
        skills: Vec::new(),
        task_intent: TaskIntent::CodeTask,

        plan_markdown: None,
        issue_updates: Vec::new(),
        plan_artifact: None,
        parent_session_mode: SessionMode::Build,
        parent_turn_mode: mimir_types::TurnMode::Build(BuildSubmode::Code),
    });
    let context = ToolContext {
        working_dir: temp.path().to_path_buf(),
        session_id: session.id.clone(),
        cancel_token: CancellationToken::new(),
        tool_call_id: Some("delegation-call".to_string()),
        invocation_id: Some("delegation-invocation".to_string()),
        invocation_deadline: None,
        session_mode: SessionMode::Build,
        tool_runtime: ToolRuntimeState::new(),
        extensions,
    };
    let result = AgentTool::new(runs.clone())
        .execute(
            json!({
                "operation": {"kind": "launch", "agent": "explore"},
                "brief": {
                    "objective": format!("Reply with exactly {DELEGATION_SENTINEL} and nothing else. Do not use tools.")
                },
                "description": "Return the delegation sentinel",
                "run_in_background": false,
                "reasoning_level": "medium"
            }),
            &context,
        )
        .await;
    let (snapshots, durable) = tokio::time::timeout(std::time::Duration::from_secs(5), async {
        loop {
            let snapshots = runs.snapshots();
            let durable = journal.load().map_err(|error| error.to_string())?;
            if snapshots
                .first()
                .is_some_and(|snapshot| snapshot.status.is_terminal())
                && durable
                    .first()
                    .is_some_and(|record| record.status.is_terminal())
            {
                break Ok::<_, String>((snapshots, durable));
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .map_err(|_| "delegation persistence did not settle".to_string())??;
    let persisted = durable
        .into_iter()
        .map(|record| (record.status, record.result))
        .collect();
    parent
        .quiesce_for_host(std::time::Duration::from_secs(5))
        .await;
    Ok((result, snapshots, persisted))
}

#[tokio::test]
async fn luna_foreground_subagent_delegation() {
    let result = native_vcr::run(
        LUNA,
        "foreground-subagent-delegation",
        &fixture_root(),
        workflow_options(false),
        exercise_delegation,
    )
    .await
    .expect("real foreground delegation workflow");
    let (tool_result, snapshots, persisted) = result;
    assert!(
        !tool_result.is_error,
        "delegation failed: {}",
        tool_result.content
    );
    assert!(tool_result.content.contains(DELEGATION_SENTINEL));
    assert_eq!(snapshots.len(), 1);
    assert_eq!(
        snapshots[0].status,
        crate::subagents::runs::SubagentRunStatus::Completed
    );
    assert!(!snapshots[0].background);
    assert_eq!(snapshots[0].attempt, 1);
    assert_eq!(persisted.len(), 1, "the real child attempt must be durable");
    assert_eq!(persisted[0].0, mimir_types::SubagentRunStatus::Completed);
    assert!(
        persisted[0]
            .1
            .as_deref()
            .is_some_and(|result| result.contains(DELEGATION_SENTINEL))
    );
}

async fn exercise_plan(endpoint: String, record: bool) -> Result<Vec<PlanLifecycleStatus>, String> {
    let temp = tempfile::Builder::new()
        .prefix("mimir-vcr-plan-")
        .tempdir()
        .map_err(|error| error.to_string())?;
    let session = session_config(&temp, "native-vcr-plan");
    let mut host = SessionHost::for_test(session.clone());
    let builder = MimirAgentBuilder::for_session(
        session.clone(),
        host.mcp.clone(),
        host.tool_catalog.clone(),
        mimir_tools::prompt_context::PromptContextRegistry::new(),
        &crate::config::ConfigStore::from_agent_dir(&session.agent_dir),
        &HashMap::new(),
    )
    .0
    .with_tool_runtime(Arc::clone(&host.tool_runtime))
    .with_tool_extensions(host.tool_extensions.clone())
    .with_observation_broker(host.observation_broker())
    .with_agent_interception(host.agent_interception.clone())
    .with_test_provider(
        DEEPSEEK.provider,
        DEEPSEEK.model,
        native_vcr::provider(&endpoint, record, DEEPSEEK),
    );
    let connection =
        connection_for_saved_model(DEEPSEEK.provider, DEEPSEEK.model, &session, &HashMap::new())
            .map_err(|error| error.to_string())?;
    let agent = Arc::new(
        builder
            .build_parent(ParentAgentBuild {
                connection: &connection,
                classifier_connection: None,
                mode: SessionMode::Plan,
                trace_recorder: None,
                interactive: false,
                session_memory: Arc::clone(&host.memory),
                subagents: Some(host.subagents.clone()),
            })
            .map_err(|error| error.to_string())?,
    );
    host.session.attach_agent(agent);
    host.connected_provider = Some(connection.clone());
    host.connected_model_supports_thinking = true;
    let runtime = RuntimeHost::new(
        crate::config::ConfigStore::from_agent_dir(&session.agent_dir),
        SessionFrontend::Headless,
    );
    let controller = Arc::new(SessionController::new(
        runtime,
        host,
        Arc::new(std::sync::Mutex::new(CancellationToken::new())),
    ));
    controller
        .configure(crate::runtime::config::SessionConfigChange {
            mode: Some(SessionMode::Plan),
            reasoning: Some(ThinkingEffort::Medium),
            ..Default::default()
        })
        .await
        .map_err(|error| error.to_string())?;

    let completion = controller
        .acquire_prompt()
        .map_err(|error| error.to_string())?
        .run(RunInput::new(format!(
            "Create and submit a one-stage implementation plan. During implementation, reply with exactly {IMPLEMENTATION_SENTINEL} and nothing else. Do not inspect files and do not use any tool except the required terminal submit tool."
        )))
        .await
        .map_err(|error| error.to_string())?;
    let outcome = completion
        .outcome
        .clone()
        .map_err(|error| error.to_string())?;
    assert_eq!(outcome.stop_reason, StopReason::EndTurn);
    drop(completion);

    let review = controller.projection().await?;
    let lifecycle = review
        .latest_plan_lifecycle
        .clone()
        .ok_or("submitted plan lifecycle missing")?;
    assert_eq!(lifecycle.status, PlanLifecycleStatus::ReviewPending);
    let mut statuses = vec![lifecycle.status];
    let request_id = controller
        .decide_plan(&lifecycle.artifact.plan_id, PlanDecision::Implement)
        .await?
        .ok_or("implement decision did not start work")?;
    statuses.push(PlanLifecycleStatus::Accepted);

    tokio::time::timeout(std::time::Duration::from_secs(20), async {
        loop {
            let projection = controller.projection().await?;
            if let Some(status) = projection
                .latest_plan_lifecycle
                .as_ref()
                .map(|lifecycle| lifecycle.status)
            {
                if statuses.last() != Some(&status) {
                    statuses.push(status);
                }
                if status == PlanLifecycleStatus::Completed {
                    let command = projection
                        .prompt_commands
                        .iter()
                        .find(|command| command.command_id == request_id)
                        .ok_or("implementation command missing")?;
                    if command.status == mimir_memory::PromptCommandStatus::Completed {
                        break Ok::<(), String>(());
                    }
                }
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .map_err(|_| "implementation did not complete".to_string())??;

    let messages = controller
        .host_for_test_async()
        .await
        .session
        .agent()
        .unwrap()
        .messages();
    assert!(messages.iter().any(|message| {
        message
            .get_text()
            .is_some_and(|text| text.contains(IMPLEMENTATION_SENTINEL))
    }));
    controller.shutdown().await?;
    Ok(statuses)
}

#[tokio::test]
async fn deepseek_plan_submit_accept_implement() {
    let statuses = native_vcr::run(
        DEEPSEEK,
        "plan-submit-accept-implement",
        &fixture_root(),
        workflow_options(true),
        exercise_plan,
    )
    .await
    .expect("real plan workflow");
    assert_eq!(statuses.first(), Some(&PlanLifecycleStatus::ReviewPending));
    assert!(statuses.contains(&PlanLifecycleStatus::Accepted));
    assert!(statuses.contains(&PlanLifecycleStatus::Implementing));
    assert_eq!(statuses.last(), Some(&PlanLifecycleStatus::Completed));
}
