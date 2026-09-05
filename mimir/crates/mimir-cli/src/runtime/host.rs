#[cfg(test)]
use std::collections::VecDeque;
use std::{
    collections::HashMap,
    sync::{Arc, RwLock},
};

use crate::plan::PlanDocument;
use async_trait::async_trait;
use color_eyre::eyre::{Result, eyre};
use mimir_agent::{ExecutionWindow, RunInput, SessionMode, events::SessionEvent};

use mimir_plugin::{FoundationHost, MountedPlugin, PluginRuntime};
use mimir_provider::registry::ProviderCredential;
use mimir_runtime::{
    ActivationScope, Component, ComponentResult, ComponentSpec, Context,
    DiagnosticStage as ContextDiagnosticStage, MountHandle,
};

#[cfg(test)]
use mimir_runtime::ServiceKey;
use tokio::sync::mpsc;

use crate::{
    agent::{self, ParentAgentBuild},
    config::ConfigStore,
    llm::connection::{self, Connection},
    mcp::{McpRuntime, SessionMcpServer},
    observability::AgentTraceRecorder,
    plan::PlanStore,
    session::{MimirSession, SessionConfig},
    subagents::runs::{
        COMPLETION_FOLLOW_UP_MAX_ITEMS, SubagentCompletion, SubagentRuns, SubagentStatus,
    },
};

use super::{PluginSelectionPlan, SessionEventPersistence, SessionFrontend, select_plugins};

/// Frontend-neutral process host created exactly once for one CLI invocation.
#[derive(Clone, Debug)]
pub(crate) struct RuntimeHost {
    config_store: Arc<ConfigStore>,

    plugin_runtime: Result<Arc<PluginRuntime>, Arc<str>>,
    retired_sessions: Arc<tokio::sync::Mutex<Vec<SessionHost>>>,

    lifecycle: Arc<tokio::sync::Mutex<()>>,
}

impl RuntimeHost {
    pub(crate) fn from_env() -> Self {
        Self::new(ConfigStore::from_env())
    }

    pub(crate) fn new(config_store: ConfigStore) -> Self {
        Self {
            config_store: Arc::new(config_store),

            plugin_runtime: PluginRuntime::new().map(Arc::new).map_err(Arc::<str>::from),
            retired_sessions: Arc::new(tokio::sync::Mutex::new(Vec::new())),

            lifecycle: Arc::new(tokio::sync::Mutex::new(())),
        }
    }

    pub(crate) fn config_store(&self) -> &ConfigStore {
        &self.config_store
    }

    fn swap_catalog_bound_resources(left: &mut SessionHost, right: &mut SessionHost) {
        std::mem::swap(&mut left.subagents, &mut right.subagents);
        std::mem::swap(&mut left.mcp, &mut right.mcp);
        std::mem::swap(&mut left.completion_rx, &mut right.completion_rx);
    }

    pub(crate) async fn open_session(
        &self,
        request: SessionHostOpen,
    ) -> Result<(SessionHost, Vec<String>)> {
        SessionHost::open(self, request).await
    }

    /// Installs a composed host as the next logical session and retains the
    /// previous host until its bounded cleanup settles.
    pub(crate) async fn replace_session(
        &self,
        current: &mut SessionHost,
        mut next: SessionHost,
        preserve_context: bool,
    ) -> Result<SessionHostShutdownOutcome> {
        let _lifecycle = self.lifecycle.lock().await;
        let previously_retired_settled = self.retry_retired_sessions().await;
        if preserve_context {
            let replacement_context = std::mem::take(&mut next.context);
            let replacement_prompt_context = next.prompt_context.clone();
            let replacement_native_prompt_context = next.native_prompt_context.clone();

            let mut replacement_agent_interception = Some(std::mem::replace(
                &mut next.agent_interception,
                current.agent_interception.clone(),
            ));
            next.stage_prompt_context_from(current);

            next.commands = current.commands.clone();
            next.tool_catalog = current.tool_catalog.clone();
            next.web_search_tool = current.web_search_tool.clone();

            Self::swap_catalog_bound_resources(&mut next, current);
            let replacement_agent = match (next.connected_provider.clone(), next.session.agent()) {
                (Some(connection), Some(retired_agent)) => {
                    let (credentials, credential_warnings) = self.config_store.load_auth();
                    for warning in credential_warnings {
                        tracing::warn!(%warning, "context-preserving agent rebuild credential warning");
                    }
                    let mode = next.mode;
                    let interactive = next.interactive;
                    match next.build_agent_generation(
                        self,
                        &connection,
                        &credentials,
                        mode,
                        interactive,
                    ) {
                        Ok((agent, warnings)) => Some((agent, retired_agent, warnings)),
                        Err(error) => {
                            Self::swap_catalog_bound_resources(&mut next, current);

                            next.agent_interception = replacement_agent_interception
                                .take()
                                .expect("staged interception service should be retained");

                            next.prompt_context = replacement_prompt_context;
                            next.native_prompt_context = replacement_native_prompt_context;
                            next.context = replacement_context;
                            let _ = Self::close_host(&mut next).await;
                            return Err(error);
                        }
                    }
                }
                (None, None) => None,
                _ => {
                    Self::swap_catalog_bound_resources(&mut next, current);

                    next.agent_interception = replacement_agent_interception
                        .take()
                        .expect("staged interception service should be retained");

                    next.prompt_context = replacement_prompt_context;
                    next.native_prompt_context = replacement_native_prompt_context;
                    next.context = replacement_context;
                    let _ = Self::close_host(&mut next).await;
                    return Err(eyre!(
                        "context-preserving replacement requires agent and connection ownership to agree"
                    ));
                }
            };

            if current.connected_provider != next.connected_provider {
                let replacement_model_runtime = model_runtime_service(
                    next.connected_provider.as_ref(),
                    next.trace_recorder.clone(),
                );
                let previous_model_runtime = current.model_runtime_service.clone();
                let previous_model_mount = current
                    .model_runtime_mount
                    .take()
                    .expect("an open session owns its Model Runtime provider mount");
                previous_model_mount.retire().await;
                if previous_model_mount.stuck_retiring().await.is_some() {
                    current.model_runtime_mount = Some(previous_model_mount);
                    Self::swap_catalog_bound_resources(&mut next, current);
                    next.agent_interception = replacement_agent_interception
                        .take()
                        .expect("staged interception service should be retained");
                    next.prompt_context = replacement_prompt_context;
                    next.native_prompt_context = replacement_native_prompt_context;
                    next.context = replacement_context;
                    let _ = Self::close_host(&mut next).await;
                    return Err(eyre!("Model Runtime provider retirement did not settle"));
                }
                let replacement_model_mount = match current
                    .context
                    .mount(Arc::new(ModelRuntimeAttachment(
                        replacement_model_runtime.clone(),
                    )))
                    .await
                {
                    Ok(mount) => mount,
                    Err(error) => {
                        let rollback = current
                            .context
                            .mount(Arc::new(ModelRuntimeAttachment(previous_model_runtime)))
                            .await;
                        let error = match rollback {
                            Ok(mount) => {
                                current.model_runtime_mount = Some(mount);
                                eyre!("Model Runtime replacement failed: {error}")
                            }
                            Err(rollback) => eyre!(
                                "Model Runtime replacement failed ({error}); rollback failed ({rollback})"
                            ),
                        };
                        Self::swap_catalog_bound_resources(&mut next, current);
                        next.agent_interception = replacement_agent_interception
                            .take()
                            .expect("staged interception service should be retained");
                        next.prompt_context = replacement_prompt_context;
                        next.native_prompt_context = replacement_native_prompt_context;
                        next.context = replacement_context;
                        let _ = Self::close_host(&mut next).await;
                        return Err(error);
                    }
                };
                current.model_runtime_service = replacement_model_runtime;
                current.model_runtime_mount = Some(replacement_model_mount);
            }

            next.subagents
                .set_max_concurrent(next.session_config.subagents.max_concurrent.max(1))
                .expect("normalized session subagent concurrency is positive");

            let committed_session = next.session_config.clone();
            let committed_connection = next.connected_provider.clone();
            let committed_subagents = next.subagents.clone();
            for warning in next.commit_agent_generation_context(
                self,
                &committed_session,
                committed_connection.as_ref(),
                next.interactive,
                &committed_subagents,
            ) {
                tracing::warn!(%warning, "context-preserving catalog refresh warning");
            }
            if let Some((agent, retired_agent, warnings)) = replacement_agent {
                for warning in warnings {
                    tracing::warn!(%warning, "context-preserving agent rebuild warning");
                }
                next.session.attach_agent(Arc::new(agent));
                if !next.retire_agent_generation(retired_agent).await {
                    tracing::warn!("staged replacement agent generation is still retiring");
                }
            }
            next.preserve_mounted_context_from(current);
            replacement_context.shutdown().await;
        }
        let mut previous = std::mem::replace(current, next);
        let mut outcome = Self::close_host(&mut previous).await;
        let previous_settled = outcome.completed();
        if !previous_settled {
            self.retired_sessions.lock().await.push(previous);
        }
        outcome.retired_settled &= previously_retired_settled && previous_settled;
        Ok(outcome)
    }

    /// Closes a session and retries every predecessor retained by this invocation.
    pub(crate) async fn close_session(&self, host: &mut SessionHost) -> SessionHostShutdownOutcome {
        let _lifecycle = self.lifecycle.lock().await;
        let mut outcome = Self::close_host(host).await;
        outcome.retired_settled &= self.retry_retired_sessions().await;
        outcome
    }

    async fn close_host(host: &mut SessionHost) -> SessionHostShutdownOutcome {
        let mut outcome = host.shutdown().await;
        if !outcome.completed() {
            outcome = host.shutdown().await;
        }
        outcome
    }

    async fn retry_retired_sessions(&self) -> bool {
        let mut sessions = self.retired_sessions.lock().await;
        let mut retired = std::mem::take(&mut *sessions);
        for mut host in retired.drain(..) {
            if !Self::close_host(&mut host).await.completed() {
                sessions.push(host);
            }
        }
        sessions.is_empty()
    }

    #[cfg(test)]
    async fn retired_session_count(&self) -> usize {
        self.retired_sessions.lock().await.len()
    }
}

const GUEST_OBSERVATION_CAPACITY: usize = 64;

struct TuiAttachment(mimir_plugin::TuiBrokerService);

#[async_trait]
impl Component for TuiAttachment {
    fn spec(&self) -> ComponentSpec {
        ComponentSpec::new().provide(mimir_plugin::TUI_BROKER_SERVICE)
    }

    async fn activate(&self, scope: ActivationScope) -> ComponentResult {
        scope
            .provide(mimir_plugin::TUI_BROKER_SERVICE, self.0.clone())
            .await?;
        Ok(())
    }
}

struct AgentRuntimeAttachment(mimir_plugin::AgentRuntimeService);

#[async_trait]
impl Component for AgentRuntimeAttachment {
    fn spec(&self) -> ComponentSpec {
        ComponentSpec::new().provide(mimir_plugin::AGENT_RUNTIME_SERVICE)
    }

    async fn activate(&self, scope: ActivationScope) -> ComponentResult {
        scope
            .provide(mimir_plugin::AGENT_RUNTIME_SERVICE, self.0.clone())
            .await?;
        Ok(())
    }
}

struct HumanCommandsAttachment(mimir_plugin::HumanCommandsService);

#[async_trait]
impl Component for HumanCommandsAttachment {
    fn spec(&self) -> ComponentSpec {
        ComponentSpec::new().provide(mimir_plugin::HUMAN_COMMANDS_SERVICE)
    }

    async fn activate(&self, scope: ActivationScope) -> ComponentResult {
        scope
            .provide(mimir_plugin::HUMAN_COMMANDS_SERVICE, self.0.clone())
            .await?;
        Ok(())
    }
}

struct ToolCatalogAttachment(mimir_plugin::ToolCatalogService);

#[async_trait]
impl Component for ToolCatalogAttachment {
    fn spec(&self) -> ComponentSpec {
        ComponentSpec::new().provide(mimir_plugin::TOOL_CATALOG_SERVICE)
    }

    async fn activate(&self, scope: ActivationScope) -> ComponentResult {
        scope
            .provide(mimir_plugin::TOOL_CATALOG_SERVICE, self.0.clone())
            .await?;
        Ok(())
    }
}

struct ModelRuntimeAttachment(mimir_plugin::ModelRuntimeService);

#[async_trait]
impl Component for ModelRuntimeAttachment {
    fn spec(&self) -> ComponentSpec {
        ComponentSpec::new().provide(mimir_plugin::MODEL_RUNTIME_SERVICE)
    }

    async fn activate(&self, scope: ActivationScope) -> ComponentResult {
        scope
            .provide(mimir_plugin::MODEL_RUNTIME_SERVICE, self.0.clone())
            .await?;
        Ok(())
    }
}

struct McpRuntimeAttachment(mimir_plugin::McpRuntimeService);

#[async_trait]
impl Component for McpRuntimeAttachment {
    fn spec(&self) -> ComponentSpec {
        ComponentSpec::new().provide(mimir_plugin::MCP_RUNTIME_SERVICE)
    }

    async fn activate(&self, scope: ActivationScope) -> ComponentResult {
        scope
            .provide(mimir_plugin::MCP_RUNTIME_SERVICE, self.0.clone())
            .await?;
        Ok(())
    }
}

fn guest_agent_brief(
    brief: mimir_plugin::AgentRunBrief,
) -> Result<mimir_types::SubagentBrief, String> {
    mimir_types::SubagentBrief {
        objective: brief.objective,
        scope: brief.scope,
        known_findings: brief.known_findings,
        constraints: brief.constraints,
        acceptance_criteria: brief.acceptance_criteria,
        verification: brief.verification,
    }
    .normalize()
}

fn guest_agent_parent_context(
    brief: &mimir_types::SubagentBrief,
    mode: SessionMode,
) -> mimir_agent::DelegationContextSnapshot {
    let (task_intent, parent_turn_mode) = match mode {
        SessionMode::Build => (
            mimir_types::TaskIntent::CodeTask,
            mimir_types::TurnMode::Build(mimir_types::BuildSubmode::Code),
        ),
        SessionMode::Plan => (
            mimir_types::TaskIntent::PlanDraft,
            mimir_types::TurnMode::Plan,
        ),
    };
    mimir_agent::DelegationContextSnapshot {
        current_request: brief.objective.clone(),
        references: Vec::new(),
        skills: Vec::new(),
        task_intent,
        plan_markdown: None,
        plan_artifact: None,
        issue_updates: Vec::new(),
        parent_session_mode: mode,
        parent_turn_mode,
    }
}

fn guest_agent_status(status: SubagentStatus) -> mimir_plugin::AgentRunStatus {
    match status {
        SubagentStatus::Queued => mimir_plugin::AgentRunStatus::Queued,
        SubagentStatus::Running => mimir_plugin::AgentRunStatus::Running,
        SubagentStatus::Completed => mimir_plugin::AgentRunStatus::Completed,
        SubagentStatus::Failed => mimir_plugin::AgentRunStatus::Failed,
        SubagentStatus::Deadline => mimir_plugin::AgentRunStatus::Deadline,
        SubagentStatus::Stopped => mimir_plugin::AgentRunStatus::Cancelled,
        SubagentStatus::Interrupted => mimir_plugin::AgentRunStatus::Interrupted,
    }
}

fn guest_agent_observation(
    snapshot: crate::subagents::runs::SubagentSnapshot,
) -> mimir_plugin::AgentRunObservation {
    mimir_plugin::AgentRunObservation {
        run_id: snapshot.id,
        profile: snapshot.agent,
        description: snapshot.description,
        status: guest_agent_status(snapshot.status),
        background: snapshot.background,
        turns: snapshot.turns,
        tool_uses: snapshot.tool_uses,
        tokens: snapshot.tokens,
        activity: snapshot.activity,
    }
}

fn guest_agent_outcome(
    outcome: crate::subagents::runs::SubagentOutcome,
) -> mimir_plugin::AgentRunOutcome {
    let usage = outcome.usage;
    mimir_plugin::AgentRunOutcome {
        run_id: outcome.snapshot.id,
        status: guest_agent_status(outcome.snapshot.status),
        result: outcome.result,
        error: outcome.error,
        changed_files: outcome.changed_files,
        usage: mimir_plugin::AgentRunUsage {
            input_tokens: usage.input_tokens,
            output_tokens: usage.output_tokens,
            reasoning_tokens: usage.reasoning_tokens,
            cache_read_tokens: usage.cache_read_tokens,
            cache_write_tokens: usage.cache_write_tokens,
            total_tokens: usage.total(),
        },
    }
}

fn guest_agent_attempt(
    brief: mimir_types::SubagentBrief,
    description: String,
    background: bool,
    operation: crate::subagents::assignment::DelegationOperation,
    context: &mimir_plugin::AgentRunCallContext,
    mode: SessionMode,
) -> crate::subagents::runs::SubagentAttemptRequest {
    crate::subagents::runs::SubagentAttemptRequest {
        parent_context: guest_agent_parent_context(&brief, mode),
        brief,
        description,
        operation,
        relations: crate::subagents::assignment::DelegationRelations::default(),
        run_in_background: background,
        parent_invocation_deadline: context.deadline.map(mimir_tools::InvocationDeadline::new),
        parent_tool_call_id: Some(context.operation_id.clone()),
    }
}

fn guest_agent_run_service(
    runs: SubagentRuns,
    mode: SessionMode,
) -> impl Fn(
    mimir_plugin::AgentRunRequest,
    mimir_plugin::AgentRunCallContext,
) -> Result<mimir_plugin::AgentRun, String>
+ Send
+ Sync
+ 'static {
    move |request, context| {
        let brief = guest_agent_brief(request.brief)?;
        let reasoning_level = request
            .reasoning_level
            .as_deref()
            .map(|value| {
                crate::session::ThinkingEffort::parse(value)
                    .ok_or_else(|| format!("unsupported reasoning level `{value}`"))
            })
            .transpose()?;
        let run_id = runs.launch_request(crate::subagents::runs::SubagentRequest {
            agent: request.profile,
            launch_overrides: crate::subagents::runs::SubagentLaunchOverrides {
                model: request.model,
                reasoning_level,
            },
            attempt: guest_agent_attempt(
                brief,
                request.description,
                request.background,
                crate::subagents::assignment::DelegationOperation::Launch,
                &context,
                mode,
            ),
            plan_mode: mode == SessionMode::Plan,
        })?;

        let owner = (context.plugin_id, context.activation_id);
        let observe_runs = runs.clone();
        let observe_id = run_id.clone();
        let continue_runs = runs.clone();
        let continue_id = run_id.clone();
        let continue_owner = owner.clone();
        let steer_runs = runs.clone();
        let steer_id = run_id.clone();
        let cancel_runs = runs.clone();
        let cancel_id = run_id.clone();
        let collect_runs = runs.clone();
        let collect_id = run_id.clone();
        let wait_runs = runs.clone();
        let wait_id = run_id.clone();
        Ok(mimir_plugin::AgentRun::new(
            run_id,
            move || {
                observe_runs
                    .snapshot(&observe_id)
                    .map(guest_agent_observation)
                    .ok_or_else(|| format!("unknown Agent Runtime run `{observe_id}`"))
            },
            move |request, context| {
                if (context.plugin_id.as_str(), context.activation_id.as_str())
                    != (continue_owner.0.as_str(), continue_owner.1.as_str())
                {
                    return Err("Agent Runtime run belongs to another Activation".to_string());
                }
                let brief = guest_agent_brief(request.brief)?;
                continue_runs.continue_handle(
                    &continue_id,
                    guest_agent_attempt(
                        brief,
                        request.description,
                        request.background,
                        crate::subagents::assignment::DelegationOperation::Continue {
                            worker: continue_id.clone(),
                        },
                        &context,
                        mode,
                    ),
                )?;
                Ok(())
            },
            move |message| steer_runs.steer(&steer_id, message),
            move || cancel_runs.stop(&cancel_id),
            move || {
                collect_runs
                    .outcome(&collect_id)
                    .map(|outcome| outcome.map(guest_agent_outcome))
            },
            move || {
                let runs = wait_runs.clone();
                let run_id = wait_id.clone();
                async move { runs.wait(&run_id).await.map(|_| ()) }
            },
        ))
    }
}

#[cfg(test)]
mod agent_runtime_adapter_tests {
    use super::*;

    fn brief() -> mimir_types::SubagentBrief {
        mimir_types::SubagentBrief {
            objective: "inspect".to_string(),
            scope: None,
            known_findings: Vec::new(),
            constraints: Vec::new(),
            acceptance_criteria: Vec::new(),
            verification: Vec::new(),
        }
    }

    #[test]
    fn guest_child_context_preserves_host_session_admission_mode() {
        let plan = guest_agent_parent_context(&brief(), SessionMode::Plan);
        assert_eq!(plan.parent_session_mode, SessionMode::Plan);
        assert_eq!(plan.parent_turn_mode, mimir_types::TurnMode::Plan);
        assert_eq!(plan.task_intent, mimir_types::TaskIntent::PlanDraft);

        let build = guest_agent_parent_context(&brief(), SessionMode::Build);
        assert_eq!(build.parent_session_mode, SessionMode::Build);
        assert_eq!(
            build.parent_turn_mode,
            mimir_types::TurnMode::Build(mimir_types::BuildSubmode::Code)
        );
        assert_eq!(build.task_intent, mimir_types::TaskIntent::CodeTask);
    }
}

fn mcp_runtime_service(
    runtime: McpRuntime,
    session: &SessionConfig,
) -> mimir_plugin::McpRuntimeService {
    let catalog_runtime = runtime.clone();
    let cwd = session.cwd.clone();
    let session_id = session.id.clone();
    mimir_plugin::McpRuntimeService::new(
        move || {
            catalog_runtime
                .sanitized_servers()
                .into_iter()
                .map(|server| {
                    let capabilities =
                        server
                            .capabilities
                            .map(|capabilities| mimir_plugin::McpCapabilities {
                                tools: capabilities.tools.is_some(),
                                resources: capabilities.resources.is_some(),
                                resource_subscriptions: capabilities
                                    .resources
                                    .as_ref()
                                    .and_then(|resources| resources.subscribe)
                                    .unwrap_or(false),
                                prompts: capabilities.prompts.is_some(),
                                completion: capabilities.completions.is_some(),
                                logging: capabilities.logging.is_some(),
                            });
                    mimir_plugin::McpServerDescriptor {
                        name: server.name,
                        connected: server.connected,
                        capabilities,
                    }
                })
                .collect()
        },
        move |request, context| {
            let runtime = runtime.clone();
            let cwd = cwd.clone();
            let session_id = session_id.clone();
            async move {
                let operation_id = context.operation_id.clone();
                let deadline = context.deadline;

                let cancel = tokio_util::sync::CancellationToken::new();
                let cancellation = cancel.clone();
                let cancellation_context = context.clone();
                let watcher = tokio::spawn(async move {
                    cancellation_context.cancelled().await;
                    cancellation.cancel();
                });
                let tool_context = mimir_tools::ToolContext {
                    working_dir: cwd,
                    session_id,
                    cancel_token: cancel,
                    tool_call_id: Some(operation_id),
                    invocation_deadline: deadline.map(mimir_tools::InvocationDeadline::new),
                    session_mode: SessionMode::Build,
                    tool_runtime: mimir_tools::ToolRuntimeState::default(),
                    extensions: mimir_tools::Extensions::default(),
                };
                let result = runtime.plugin_request(request, context, tool_context).await;
                watcher.abort();
                result
            }
        },
    )
}

fn model_runtime_service(
    connection: Option<&Connection>,
    trace: Option<AgentTraceRecorder>,
) -> mimir_plugin::ModelRuntimeService {
    let catalog = connection
        .map(|connection| {
            let provider = connection.build_provider();
            let capabilities = provider.capabilities(connection.model());
            vec![mimir_plugin::ModelDescriptor {
                id: connection.model().to_string(),
                name: Some(connection.display_label()),
                context_window: Some(connection.context_window()),
                max_output_tokens: connection.max_output_tokens(),
                capabilities: mimir_plugin::ModelCapabilities {
                    streaming: capabilities.streaming,
                    tool_use: capabilities.tool_use,
                    vision: capabilities.vision,
                    thinking: capabilities.thinking,
                    system_prompt: capabilities.system_prompt,
                    caching: capabilities.caching,
                },
            }]
        })
        .unwrap_or_default();
    let connection = connection.cloned();
    mimir_plugin::ModelRuntimeService::new(catalog, move |request, context| {
        let connection = connection.clone();
        let trace = trace.clone();
        async move {
            let Some(connection) = connection else {
                return Err(model_runtime_failure("no model provider is connected"));
            };
            let request = crate::agent::guest_interception_codec::apply_model_request(
                mimir_provider::CompletionRequest::new(connection.model()),
                request,
            )
            .map_err(model_runtime_failure)?;
            if let Some(trace) = trace {
                trace.record_plugin_model_request(
                    &context.plugin_id,
                    &context.activation_id,
                    &context.operation_id,
                    &request,
                );
            }
            let stream = connection
                .build_provider()
                .complete(request)
                .await
                .map_err(model_runtime_provider_error)?;
            let stream = Arc::new(tokio::sync::Mutex::new(stream));
            Ok(mimir_plugin::ModelEventStream::new(move || {
                let stream = Arc::clone(&stream);
                async move {
                    stream.lock().await.recv().await.map(|event| {
                        crate::agent::guest_interception_codec::stream_event_to_wit(&event)
                            .map(sanitize_model_runtime_event)
                            .unwrap_or_else(|_| {
                                mimir_plugin::agent_types::ModelStreamEvent::Error(
                                    model_runtime_failure("provider stream conversion failed"),
                                )
                            })
                    })
                }
            }))
        }
    })
}

fn model_runtime_failure(message: impl Into<String>) -> mimir_plugin::agent_types::ProviderFailure {
    mimir_plugin::agent_types::ProviderFailure {
        kind: mimir_plugin::agent_types::ProviderFailureKind::Fatal,
        message: message.into(),
        retry_after_ms: None,
    }
}

fn model_runtime_provider_error(
    error: mimir_types::MimirError,
) -> mimir_plugin::agent_types::ProviderFailure {
    if error.is_context_limit() {
        return mimir_plugin::agent_types::ProviderFailure {
            kind: mimir_plugin::agent_types::ProviderFailureKind::ContextOverflow,
            message: "model context window exceeded".to_string(),
            retry_after_ms: None,
        };
    }
    if error.is_retryable() {
        return mimir_plugin::agent_types::ProviderFailure {
            kind: mimir_plugin::agent_types::ProviderFailureKind::Retryable,
            message: "provider request temporarily failed".to_string(),
            retry_after_ms: error
                .retry_after()
                .map(|duration| duration.as_millis().min(u128::from(u64::MAX)) as u64),
        };
    }

    match error {
        mimir_types::MimirError::ProviderStream { failure } => {
            model_runtime_classified_failure(&failure)
        }
        mimir_types::MimirError::Auth(_) => model_runtime_failure("provider authentication failed"),
        mimir_types::MimirError::Cancelled => {
            model_runtime_failure("provider request was cancelled")
        }
        _ => model_runtime_failure("provider request failed"),
    }
}

fn model_runtime_classified_failure(
    failure: &mimir_types::ProviderFailure,
) -> mimir_plugin::agent_types::ProviderFailure {
    let (kind, message) = if failure.is_retryable() {
        (
            mimir_plugin::agent_types::ProviderFailureKind::Retryable,
            "provider stream temporarily failed",
        )
    } else if failure.is_context_overflow() {
        (
            mimir_plugin::agent_types::ProviderFailureKind::ContextOverflow,
            "model context window exceeded",
        )
    } else {
        (
            mimir_plugin::agent_types::ProviderFailureKind::Fatal,
            "provider stream failed",
        )
    };
    mimir_plugin::agent_types::ProviderFailure {
        kind,
        message: message.to_string(),
        retry_after_ms: failure
            .retry_after()
            .map(|duration| duration.as_millis().min(u128::from(u64::MAX)) as u64),
    }
}

fn sanitize_model_runtime_event(
    event: mimir_plugin::agent_types::ModelStreamEvent,
) -> mimir_plugin::agent_types::ModelStreamEvent {
    match event {
        mimir_plugin::agent_types::ModelStreamEvent::Error(mut failure) => {
            failure.message = match failure.kind {
                mimir_plugin::agent_types::ProviderFailureKind::Retryable => {
                    "provider stream temporarily failed"
                }
                mimir_plugin::agent_types::ProviderFailureKind::ContextOverflow => {
                    "model context window exceeded"
                }
                mimir_plugin::agent_types::ProviderFailureKind::Fatal => "provider stream failed",
            }
            .to_string();
            mimir_plugin::agent_types::ModelStreamEvent::Error(failure)
        }
        event => event,
    }
}

#[cfg(test)]
mod model_runtime_adapter_tests {
    use super::model_runtime_provider_error;
    use mimir_plugin::agent_types::ProviderFailureKind;

    #[test]
    fn startup_failures_use_body_aware_provider_classification_without_leaking_bodies() {
        let context = model_runtime_provider_error(mimir_types::MimirError::ProviderStatus {
            status: 400,
            message: "maximum context length exceeded: secret request body".to_string(),
        });
        assert!(matches!(context.kind, ProviderFailureKind::ContextOverflow));
        assert_eq!(context.message, "model context window exceeded");

        let quota = model_runtime_provider_error(mimir_types::MimirError::ProviderStatus {
            status: 429,
            message: "insufficient_quota: secret provider body".to_string(),
        });
        assert!(matches!(quota.kind, ProviderFailureKind::Fatal));
        assert_eq!(quota.message, "provider request failed");
    }
}

async fn mount_selected_plugins(
    runtime: &RuntimeHost,
    context: &Context,

    foundation: &FoundationHost,
    selection: &PluginSelectionPlan,
    frontend: SessionFrontend,
    warnings: &mut Vec<String>,
) -> Vec<MountedPlugin> {
    let mut mounted = Vec::new();
    for selected in selection.selected() {
        let package = &selected.package;
        let plugin_runtime = match &runtime.plugin_runtime {
            Ok(runtime) => runtime,
            Err(error) => {
                warnings.push(format!(
                    "plugin={} path={} frontend={} stage=runtime: Wasmtime engine initialization failed: {error}",
                    package.id,
                    package.package_path.display(),
                    frontend.as_str(),
                ));
                continue;
            }
        };
        let factory = match plugin_runtime.compile(package) {
            Ok(factory) => factory,
            Err(diagnostic) => {
                warnings.push(diagnostic.attributed(frontend));
                continue;
            }
        };
        let component = match factory.instantiate_with_configuration(selected.config.to_string()) {
            Ok(component) => component,
            Err(diagnostic) => {
                warnings.push(diagnostic.attributed(frontend));
                continue;
            }
        };
        let component = Arc::new(component);
        let plugin_id = package.id.clone();
        let mount = match context.mount(component.clone()).await {
            Ok(mount) => mount,
            Err(error) => {
                warnings.push(format!(
                    "plugin={} path={} frontend={} stage=mount: {error}",
                    package.id,
                    package.package_path.display(),
                    frontend.as_str(),
                ));
                continue;
            }
        };
        if let Some(failures) = mount.failure().await {
            warnings.extend(failures.into_iter().map(|failure| {
                let stage = match failure.stage() {
                    ContextDiagnosticStage::Activation => "activation",
                    ContextDiagnosticStage::Carrier => "carrier",
                    ContextDiagnosticStage::Recovery => "recovery",
                };
                format!(
                    "plugin={} path={} frontend={} stage={stage}: {}",
                    package.id,
                    package.package_path.display(),
                    frontend.as_str(),
                    failure.message(),
                )
            }));
        }

        let missing = mount.missing_requirements().await;
        if !missing.is_empty() {
            warnings.push(format!(
                "plugin={} path={} frontend={} stage=inactive: missing Services: {}",
                package.id,
                package.package_path.display(),
                frontend.as_str(),
                missing.join(", ")
            ));
        }
        warnings.extend(
            foundation
                .take_diagnostics(&plugin_id)
                .into_iter()
                .filter_map(|diagnostic| super::plugins::startup_diagnostic(diagnostic, frontend)),
        );

        mounted.push(MountedPlugin::new(plugin_id, mount, &component).await);
    }
    mounted
}

fn guest_observation(
    observation: &mimir_agent::SessionObservation,
) -> mimir_plugin::GuestObservation {
    mimir_plugin::GuestObservation {
        sequence: observation.sequence,
        source: mimir_plugin::GuestObservationSource {
            session_id: observation.source.session_id.clone(),
            run_id: observation.source.run_id.clone(),
            agent_id: observation.source.agent_id.clone(),
            parent_agent_id: observation.source.parent_agent_id.clone(),
            turn: observation.source.turn,
            model_attempt: observation.source.model_attempt,
            tool_call_id: observation.source.tool_call_id.clone(),
        },
        event: guest_observation_event(&observation.event),
    }
}

fn guest_observation_event(
    event: &mimir_agent::events::SessionEvent,
) -> mimir_plugin::session_observation::Event {
    use mimir_agent::events::{
        ContextEvent, LifecycleEvent, PlanEvent, RunEvent, SessionEvent, StreamEvent, ToolEvent,
        TreeEvent, TreeNavigationOutcome, TurnEvent, UsageEvent,
    };
    use mimir_plugin::session_observation as guest;

    match event {
        SessionEvent::Stream(event) => match event {
            StreamEvent::ContentBlockStart {
                index,
                block_type,
                id,
                name,
                presentation,
                provider_data,
            } => guest::Event::ContentBlockStart(guest::ContentBlockStart {
                index: usize_to_u64(*index),
                block_type: block_type.clone(),
                id: id.clone(),
                name: name.clone(),
                presentation: presentation.as_ref().map(guest_tool_presentation),
                provider_data_json: json_value(provider_data),
            }),
            StreamEvent::TextDelta { index, text } => {
                guest::Event::TextDelta(guest::IndexedValue {
                    index: usize_to_u64(*index),
                    value: text.clone(),
                })
            }
            StreamEvent::ThinkingDelta {
                index,
                thinking,
                kind,
            } => guest::Event::ThinkingDelta(guest::ThinkingDelta {
                index: usize_to_u64(*index),
                value: thinking.clone(),
                kind: match kind {
                    mimir_types::ThinkingKind::Hidden => guest::ThinkingKind::Hidden,
                    mimir_types::ThinkingKind::Summary => guest::ThinkingKind::Summary,
                },
            }),
            StreamEvent::InputJsonDelta {
                index,
                partial_json,
            } => guest::Event::InputJsonDelta(guest::IndexedValue {
                index: usize_to_u64(*index),
                value: partial_json.clone(),
            }),
            StreamEvent::ContentBlockStop { index } => {
                guest::Event::ContentBlockStop(guest::Indexed {
                    index: usize_to_u64(*index),
                })
            }
        },
        SessionEvent::Tool(event) => match event {
            ToolEvent::ApprovalRequested {
                id,
                name,
                questions,
            } => guest::Event::ToolApprovalRequested(guest::ToolApproval {
                id: id.clone(),
                name: name.clone(),
                questions: questions
                    .iter()
                    .map(|question| guest::ApprovalQuestion {
                        id: question.id.clone(),
                        prompt: question.prompt.clone(),
                        choices: question
                            .options
                            .iter()
                            .map(|choice| guest::ApprovalChoice {
                                label: choice.label.clone(),
                                description: choice.description.clone(),
                            })
                            .collect(),
                    })
                    .collect(),
            }),
            ToolEvent::ApprovalSettled { id } => guest::Event::ToolApprovalSettled(id.clone()),
            ToolEvent::Started {
                name,
                id,
                input,
                presentation,
            } => guest::Event::ToolStarted(guest::ToolStarted {
                name: name.clone(),
                id: id.clone(),
                input_json: json_value(input),
                presentation: guest_tool_presentation(presentation),
            }),
            ToolEvent::Finished(finished) => {
                guest::Event::ToolFinished(guest_finished_tool(finished))
            }
            ToolEvent::CompletionStatus { id, is_error } => {
                guest::Event::ToolCompletionStatus(guest::ToolStatus {
                    id: id.clone(),
                    is_error: *is_error,
                })
            }
            ToolEvent::TerminalAttached { id, terminal_id } => {
                guest::Event::ToolTerminalAttached(guest::ToolTerminal {
                    id: id.clone(),
                    terminal_id: terminal_id.clone(),
                })
            }
            ToolEvent::OutputDelta(delta) => guest::Event::ToolOutputDelta(guest::ToolOutput {
                tool_call_id: delta.tool_call_id.clone(),
                output_stream: match delta.stream {
                    mimir_tools::ShellOutputStream::Stdout => "stdout",
                    mimir_tools::ShellOutputStream::Stderr => "stderr",
                }
                .to_string(),
                bytes: delta.bytes.clone(),
            }),
            ToolEvent::Progress { id, text } => guest::Event::ToolProgress(guest::ToolProgress {
                id: id.clone(),
                text: text.clone(),
            }),
            ToolEvent::ResultCompacted(compaction) => {
                guest::Event::ToolResultCompacted(guest::ToolCompaction {
                    stage: compaction.stage.as_str().to_string(),
                    reduction_kind: match compaction.kind {
                        mimir_agent::OutputReductionKind::GenericExcerpt => "generic_excerpt",
                    }
                    .to_string(),
                    tool_call_id: compaction.tool_call_id.clone(),
                    tool_name: compaction.tool_name.clone(),
                    original_bytes: compaction.original_bytes,
                    compacted_bytes: compaction.compacted_bytes,
                    strategy: compaction.strategy.clone(),
                    detail: compaction.detail.clone(),
                    profile_kind: compaction.profile_kind.clone(),
                    artifact_path: compaction.artifact_path.clone(),
                    artifact_strategy: compaction.artifact_strategy.clone(),
                })
            }
        },
        SessionEvent::Plan(event) => match event {
            PlanEvent::Submitted {
                id,
                session_id,
                plan,
            } => guest::Event::PlanSubmitted(guest_plan(id, session_id, plan)),
            PlanEvent::Updated {
                id,
                session_id,
                plan,
            } => guest::Event::PlanUpdated(guest_plan(id, session_id, plan)),
        },
        SessionEvent::Turn(event) => match event {
            TurnEvent::ModeSelected {
                selected,
                previous_mode,
            } => guest::Event::ModeSelected(guest::ModeSelected {
                selected: guest_selected_mode(*selected),
                previous: previous_mode.map(|mode| mode.as_str().to_string()),
            }),

            TurnEvent::InputAccepted { visible_text } => {
                guest::Event::InputAccepted(guest::InputAccepted {
                    text: visible_text.clone(),
                })
            }
            TurnEvent::Started { turn } => {
                guest::Event::TurnStarted(guest::TurnStarted { turn: *turn })
            }
            TurnEvent::Completed {
                turn,
                stop_reason,
                usage,
            } => guest::Event::TurnCompleted(guest::TurnCompleted {
                turn: *turn,
                stop_reason: guest_stop_reason(stop_reason).to_string(),
                usage: guest_usage(usage),
            }),
            TurnEvent::ModelRequestStarted {
                turn,
                message_count,
                token_estimate,
                system_prompt_tokens,
                tool_definitions_tokens,
                conversation_history_tokens,
                tool_results_tokens,
                attachments_tokens,
                request_local_guidance,
                acceptance_pack_ids,
                workspace_revision,
                current_validation_count,
                stale_validation_count,
                stable_instructions_hash,
                tool_schema_hash,
                prompt_cache_key_hash,
                provider_session_id_hash,
                ..
            } => guest::Event::ModelRequestStarted(guest::ModelRequestStarted {
                turn: *turn,
                message_count: usize_to_u64(*message_count),
                token_estimate: *token_estimate,
                system_prompt_tokens: *system_prompt_tokens,
                tool_definitions_tokens: *tool_definitions_tokens,
                conversation_history_tokens: *conversation_history_tokens,
                tool_results_tokens: *tool_results_tokens,
                attachments_tokens: *attachments_tokens,
                request_local_guidance: request_local_guidance.clone(),
                acceptance_pack_ids: acceptance_pack_ids.clone(),
                workspace_revision: *workspace_revision,
                current_validation_count: usize_to_u64(*current_validation_count),
                stale_validation_count: usize_to_u64(*stale_validation_count),
                stable_instructions_hash: stable_instructions_hash.clone(),
                tool_schema_hash: tool_schema_hash.clone(),
                prompt_cache_key_hash: prompt_cache_key_hash.clone(),
                provider_session_id_hash: provider_session_id_hash.clone(),
            }),
            TurnEvent::ModelResponseStarted { turn, model } => {
                guest::Event::ModelResponseStarted(guest::ModelResponseStarted {
                    turn: *turn,
                    model: model.clone(),
                })
            }
        },
        SessionEvent::Context(event) => match event {
            ContextEvent::Snapshot(snapshot) => {
                guest::Event::ContextSnapshot(guest::ContextSnapshot {
                    turn: snapshot.turn,
                    message_count: usize_to_u64(snapshot.message_count),
                    used_prompt_tokens: snapshot.usage.used_prompt_tokens,
                    confirmed_prompt_tokens: snapshot.usage.confirmed_prompt_tokens,
                    estimated_tail_tokens: snapshot.usage.estimated_tail_tokens,
                    provider_confirmed: snapshot.usage.provider_confirmed,
                    system_prompt_tokens: snapshot.system_prompt_tokens,
                    tool_definitions_tokens: snapshot.tool_definitions_tokens,
                    conversation_history_tokens: snapshot.conversation_history_tokens,
                    tool_results_tokens: snapshot.tool_results_tokens,
                    attachments_tokens: snapshot.attachments_tokens,
                    context_window: snapshot.context_window,
                    tool_result_chars: usize_to_u64(snapshot.tool_result_chars),

                    tool_results_by_tool: snapshot
                        .tool_results_by_tool
                        .iter()
                        .map(|stats| guest::ToolResultStats {
                            tool_name: stats.tool_name.clone(),
                            count: usize_to_u64(stats.count),
                            chars: usize_to_u64(stats.chars),
                        })
                        .collect(),
                })
            }
            ContextEvent::Checkpoint(checkpoint) => {
                guest::Event::HistoryCheckpoint(guest::Checkpoint {
                    trigger: guest_compaction_trigger(checkpoint.trigger).to_string(),
                    phase: guest_checkpoint_phase(checkpoint.phase).to_string(),
                    reason: checkpoint.reason.clone(),
                    duration_ms: checkpoint.duration_ms,

                    execution: checkpoint.execution.as_ref().map(guest_execution_snapshot),
                })
            }
            ContextEvent::CheckpointMeasurement(measurement) => {
                guest::Event::HistoryCheckpointMeasurement(guest::CheckpointMeasurement {
                    trigger: guest_compaction_trigger(measurement.trigger).to_string(),
                    cause: measurement.cause.clone(),
                    before_request_tokens: measurement.before_request_tokens,
                    after_request_tokens: measurement.after_request_tokens,

                    execution: guest_execution_snapshot(&measurement.execution),
                })
            }
            ContextEvent::Projection {
                projection,
                usage,
                context_window,
            } => guest::Event::ContextProjection(guest::ContextProjection {
                projection: guest_projection_snapshot(projection),
                context_window: *context_window,
                prompt_usage: guest_prompt_usage(usage),
            }),
            ContextEvent::TokenWarning { pct_used, state } => {
                guest::Event::TokenWarning(guest::TokenWarning {
                    pct_used: *pct_used,
                    state: match state {
                        mimir_agent::events::WarningState::Normal => "normal",
                        mimir_agent::events::WarningState::Warning => "warning",
                        mimir_agent::events::WarningState::Critical => "critical",
                    }
                    .to_string(),
                })
            }
        },
        SessionEvent::Tree(TreeEvent::NavigationFinished(outcome)) => {
            guest::Event::TreeNavigationFinished(match outcome {
                TreeNavigationOutcome::Succeeded {
                    projection,
                    editor_text,
                } => guest::TreeNavigation {
                    outcome: "succeeded".to_string(),
                    projection: Some(guest_projection_snapshot(projection)),
                    editor_text: editor_text.clone(),
                    error: None,
                },
                TreeNavigationOutcome::Cancelled => guest::TreeNavigation {
                    outcome: "cancelled".to_string(),
                    projection: None,
                    editor_text: None,
                    error: None,
                },
                TreeNavigationOutcome::Failed(error) => guest::TreeNavigation {
                    outcome: "failed".to_string(),
                    projection: None,
                    editor_text: None,
                    error: Some(error.clone()),
                },
            })
        }
        SessionEvent::Usage(UsageEvent::Cumulative {
            request,
            cumulative,
        }) => guest::Event::CumulativeUsage(guest::CumulativeUsage {
            request: guest_usage(request),
            cumulative: guest_usage(cumulative),
        }),
        SessionEvent::Cache(decision) => guest::Event::CacheDecision(guest::CacheDecision {
            decision: guest_cache_decision(decision),
        }),
        SessionEvent::Lifecycle(event) => match event {
            LifecycleEvent::Loaded {
                session_id,
                message_count,
            } => guest::Event::SessionLoaded(guest::SessionLoaded {
                session_id: session_id.clone(),
                message_count: usize_to_u64(*message_count),
            }),
            LifecycleEvent::Saved { session_id } => {
                guest::Event::SessionSaved(guest::SessionSaved {
                    session_id: session_id.clone(),
                })
            }
        },
        SessionEvent::Run(event) => match event {
            RunEvent::Status(text) => guest::Event::Status(guest::Status { text: text.clone() }),
            RunEvent::ModelAttemptReset(reset) => {
                guest::Event::ModelAttemptReset(guest::ModelAttemptReset { turn: reset.turn })
            }
            RunEvent::ModelRetryScheduled(retry) => {
                guest::Event::ModelRetryScheduled(guest::ModelRetry {
                    attempt: retry.attempt,
                    max_attempts: retry.max_attempts,
                    delay_ms: duration_ms(retry.delay),
                    retry_after_ms: retry.retry_after.map(duration_ms),
                    reason: retry.reason.clone(),
                })
            }
            RunEvent::ExecutionStarted(execution) => {
                guest::Event::ExecutionStarted(guest_execution_snapshot(execution))
            }
            RunEvent::ExecutionFinished(execution) => {
                guest::Event::ExecutionFinished(guest_execution_summary(execution))
            }
            RunEvent::Error(message) => guest::Event::RunError(guest::RunError {
                message: message.clone(),
            }),
            RunEvent::Complete(output) => guest::Event::RunComplete(guest::RunComplete {
                stop_reason: guest_stop_reason(&output.stop_reason).to_string(),
                message: guest_message(&output.message),
                usage: guest_usage(&output.usage),
                turns: output.turns,
                tool_calls: output.tool_calls.iter().map(guest_finished_tool).collect(),
                execution: guest_execution_summary(&output.execution),
                goal_completion: output.goal_completion.as_ref().map(|completion| {
                    guest::GoalCompletion {
                        outcome: completion.outcome.clone(),
                        verification: completion.verification.clone(),
                    }
                }),
            }),
        },
    }
}

fn guest_plan(
    id: &str,
    session_id: &str,
    plan: &mimir_types::PlanProposal,
) -> mimir_plugin::session_observation::Plan {
    mimir_plugin::session_observation::Plan {
        id: id.to_string(),
        session_id: session_id.to_string(),
        name: plan.name.clone(),
        tabs: plan
            .tabs
            .iter()
            .map(|tab| mimir_plugin::session_observation::PlanSection {
                title: tab.title.clone(),
                body: tab.body.clone(),
            })
            .collect(),
        delivery_steps: plan
            .delivery_steps
            .iter()
            .map(|step| mimir_plugin::session_observation::PlanSection {
                title: step.title.clone(),
                body: step.body.clone(),
            })
            .collect(),
    }
}

fn guest_usage(usage: &mimir_types::Usage) -> mimir_plugin::session_observation::Usage {
    mimir_plugin::session_observation::Usage {
        input_tokens: usage.input_tokens,
        output_tokens: usage.output_tokens,
        reasoning_tokens: usage.reasoning_tokens,
        cache_read_tokens: usage.cache_read_tokens,
        cache_write_tokens: usage.cache_write_tokens,
    }
}

fn guest_prompt_usage(
    usage: &mimir_agent::context_analyzer::PromptTokenUsage,
) -> mimir_plugin::session_observation::PromptTokenUsage {
    mimir_plugin::session_observation::PromptTokenUsage {
        used_prompt_tokens: usage.used_prompt_tokens,
        confirmed_prompt_tokens: usage.confirmed_prompt_tokens,
        estimated_tail_tokens: usage.estimated_tail_tokens,
        provider_confirmed: usage.provider_confirmed,
    }
}

fn guest_selected_mode(
    mode: mimir_types::SelectedMode,
) -> mimir_plugin::session_observation::SelectedMode {
    mimir_plugin::session_observation::SelectedMode {
        mode: mode.label().to_string(),
        origin: mode.origin().as_str().to_string(),
    }
}

fn guest_projection_snapshot(
    projection: &mimir_memory::SessionProjectionSnapshot,
) -> mimir_plugin::session_observation::ProjectionSnapshot {
    mimir_plugin::session_observation::ProjectionSnapshot {
        session_id: projection.session_id.clone(),
        generation: projection.generation,
        active_leaf: guest_leaf(&projection.active_leaf),
        projected_entry_count: usize_to_u64(projection.projected_entries.len()),
        model_messages: projection
            .model_messages
            .iter()
            .map(guest_message)
            .collect(),
        display_item_count: usize_to_u64(projection.display_items.len()),
        selected_mode: projection.selected_mode.map(guest_selected_mode),
        cumulative_usage: guest_usage(&projection.usage),
    }
}

fn guest_provider_metadata(
    metadata: &mimir_types::ProviderMetadata,
) -> mimir_plugin::session_observation::ProviderMetadata {
    mimir_plugin::session_observation::ProviderMetadata {
        openai_responses: metadata.openai_responses.as_ref().map(|openai| {
            mimir_plugin::session_observation::OpenaiResponsesMetadata {
                item_id: openai.item_id.clone(),
                phase: openai.phase.map(|phase| match phase {
                    mimir_types::OpenAiResponsesPhase::Commentary => {
                        mimir_plugin::session_observation::OpenaiResponsesPhase::Commentary
                    }
                    mimir_types::OpenAiResponsesPhase::FinalAnswer => {
                        mimir_plugin::session_observation::OpenaiResponsesPhase::FinalAnswer
                    }
                }),
            }
        }),
    }
}

fn guest_content_block(
    block: &mimir_types::ContentBlock,
) -> mimir_plugin::session_observation::ContentBlock {
    use mimir_plugin::session_observation as guest;

    match block {
        mimir_types::ContentBlock::Text {
            text,
            provider_metadata,
        } => guest::ContentBlock::Text(guest::TextBlock {
            text: text.clone(),
            provider_metadata: guest_provider_metadata(provider_metadata),
        }),
        mimir_types::ContentBlock::DisplayText { text } => {
            guest::ContentBlock::DisplayText(text.clone())
        }
        mimir_types::ContentBlock::ModelContext { text } => {
            guest::ContentBlock::ModelContext(text.clone())
        }
        mimir_types::ContentBlock::Image { source } => {
            guest::ContentBlock::Image(guest::ImageSource {
                source_type: source.source_type.clone(),
                media_type: source.media_type.clone(),
                data: source.data.clone(),
                url: source.url.clone(),
                detail: source.detail.map(|detail| detail.as_str().to_string()),
            })
        }
        mimir_types::ContentBlock::ToolCall {
            id,
            name,
            arguments,
            provider_data,
            provider_metadata,
        } => guest::ContentBlock::ToolCall(guest::ToolCallBlock {
            id: id.clone(),
            name: name.clone(),
            arguments_json: json_value(arguments),
            provider_data_json: json_value(provider_data),
            provider_metadata: guest_provider_metadata(provider_metadata),
        }),
        mimir_types::ContentBlock::Thinking {
            thinking,
            signature,
            kind,
            duration_ms,
            provider_metadata,
        } => guest::ContentBlock::Thinking(guest::ThinkingBlock {
            thinking: thinking.clone(),
            signature: signature.clone(),
            kind: match kind {
                mimir_types::ThinkingKind::Hidden => guest::ThinkingKind::Hidden,
                mimir_types::ThinkingKind::Summary => guest::ThinkingKind::Summary,
            },
            duration_ms: *duration_ms,
            provider_metadata: guest_provider_metadata(provider_metadata),
        }),
        mimir_types::ContentBlock::RedactedThinking { data } => {
            guest::ContentBlock::RedactedThinking(data.clone())
        }
    }
}

fn guest_message_content(
    content: &mimir_types::MessageContent,
) -> mimir_plugin::session_observation::MessageContent {
    match content {
        mimir_types::MessageContent::Text(text) => {
            mimir_plugin::session_observation::MessageContent::Text(text.clone())
        }
        mimir_types::MessageContent::Blocks(blocks) => {
            mimir_plugin::session_observation::MessageContent::Blocks(
                blocks.iter().map(guest_content_block).collect(),
            )
        }
    }
}

fn guest_tool_result_content(
    content: &mimir_types::ToolResultContent,
) -> mimir_plugin::session_observation::ToolResultContent {
    match content {
        mimir_types::ToolResultContent::Text(text) => {
            mimir_plugin::session_observation::ToolResultContent::Text(text.clone())
        }
        mimir_types::ToolResultContent::Blocks(blocks) => {
            mimir_plugin::session_observation::ToolResultContent::Blocks(
                blocks.iter().map(guest_content_block).collect(),
            )
        }
    }
}

fn guest_message(message: &mimir_types::Message) -> mimir_plugin::session_observation::Message {
    use mimir_plugin::session_observation as guest;

    match message {
        mimir_types::Message::User(message) => guest::Message::User(guest::UserMessage {
            content: guest_message_content(&message.content),
            details_json: json_value(&message.details),
        }),
        mimir_types::Message::Assistant(message) => {
            guest::Message::Assistant(guest::AssistantMessage {
                content: guest_message_content(&message.content),
                model: message.model.clone(),
                usage: message.usage.as_ref().map(guest_usage),
                request_token_anchor: message.request_token_anchor.as_ref().map(|anchor| {
                    guest::RequestTokenAnchor {
                        confirmed_prompt_tokens: anchor.confirmed_prompt_tokens,
                        local_prompt_tokens: anchor.local_prompt_tokens,
                        local_messages_tokens: anchor.local_messages_tokens,
                    }
                }),
                stop_reason: message
                    .stop_reason
                    .as_ref()
                    .map(|reason| guest_stop_reason(reason).to_string()),
                provider_data_json: json_value(&message.provider_data),
            })
        }
        mimir_types::Message::System(message) => guest::Message::System(guest::SystemMessage {
            content: guest_message_content(&message.content),
        }),
        mimir_types::Message::ToolResult(message) => {
            guest::Message::ToolResult(guest::ToolResultMessage {
                tool_call_id: message.tool_call_id.clone(),
                tool_name: message.tool_name.clone(),
                content: guest_tool_result_content(&message.content),
                is_error: message.is_error,
                details_json: json_value(&message.details),
            })
        }
    }
}

fn guest_stop_reason(reason: &mimir_types::StopReason) -> &'static str {
    match reason {
        mimir_types::StopReason::EndTurn => "end_turn",
        mimir_types::StopReason::MaxTokens => "max_tokens",
        mimir_types::StopReason::ToolUse => "tool_use",
        mimir_types::StopReason::StopSequence => "stop_sequence",
        mimir_types::StopReason::ContentFilter => "content_filter",
        mimir_types::StopReason::Cancelled => "cancelled",
        mimir_types::StopReason::Deadline => "deadline",
        mimir_types::StopReason::Error => "error",
    }
}

fn guest_terminal_cause(
    cause: mimir_types::ExecutionTerminalCause,
) -> mimir_plugin::session_observation::ExecutionTerminalCause {
    use mimir_plugin::session_observation::ExecutionTerminalCause as GuestCause;

    match cause {
        mimir_types::ExecutionTerminalCause::Completed => GuestCause::Completed,
        mimir_types::ExecutionTerminalCause::UserCancelled => GuestCause::UserCancelled,
        mimir_types::ExecutionTerminalCause::ParentCancelled => GuestCause::ParentCancelled,
        mimir_types::ExecutionTerminalCause::Deadline => GuestCause::Deadline,
        mimir_types::ExecutionTerminalCause::ProviderFailure => GuestCause::ProviderFailure,
        mimir_types::ExecutionTerminalCause::Error => GuestCause::Error,
    }
}

fn guest_budget_source(
    source: mimir_types::ExecutionBudgetSource,
) -> mimir_plugin::session_observation::ExecutionBudgetSource {
    use mimir_plugin::session_observation::ExecutionBudgetSource as GuestSource;

    match source {
        mimir_types::ExecutionBudgetSource::InteractiveUnbounded => {
            GuestSource::InteractiveUnbounded
        }
        mimir_types::ExecutionBudgetSource::ConfiguredRoot => GuestSource::ConfiguredRoot,
        mimir_types::ExecutionBudgetSource::Goal => GuestSource::Goal,
        mimir_types::ExecutionBudgetSource::SubagentAllocation => GuestSource::SubagentAllocation,
    }
}

fn guest_execution_snapshot(
    execution: &mimir_agent::ExecutionSnapshot,
) -> mimir_plugin::session_observation::ExecutionSnapshot {
    mimir_plugin::session_observation::ExecutionSnapshot {
        elapsed_ms: execution.elapsed_ms,
        remaining_ms: execution.remaining_ms,
        hard_deadline_reached: execution.hard_deadline_reached,
        model_calls: execution.model_calls,
        tool_calls: execution.tool_calls,
        budget_source: guest_budget_source(execution.budget_source),
        finalization_reserve_active: execution.finalization_reserve_active,
    }
}

fn guest_execution_summary(
    execution: &mimir_agent::ExecutionSummary,
) -> mimir_plugin::session_observation::ExecutionSummary {
    mimir_plugin::session_observation::ExecutionSummary {
        budget_source: guest_budget_source(execution.budget_source),
        budget_limit_ms: execution.budget_limit_ms,
        started_at: execution.started_at.clone(),
        deadline_at: execution.deadline_at.clone(),
        consumed_ms: execution.consumed_ms,
        terminal_cause: guest_terminal_cause(execution.terminal_cause),
        model_calls: execution.model_calls,
        tool_calls: execution.tool_calls,
    }
}

fn guest_compaction_trigger(trigger: mimir_memory::SessionCompactionTrigger) -> &'static str {
    match trigger {
        mimir_memory::SessionCompactionTrigger::Automatic => "automatic",
        mimir_memory::SessionCompactionTrigger::Manual => "manual",
    }
}

fn guest_checkpoint_phase(phase: mimir_agent::events::HistoryCheckpointPhase) -> &'static str {
    match phase {
        mimir_agent::events::HistoryCheckpointPhase::Running => "running",
        mimir_agent::events::HistoryCheckpointPhase::Applied => "applied",
        mimir_agent::events::HistoryCheckpointPhase::Skipped => "skipped",
        mimir_agent::events::HistoryCheckpointPhase::Failed => "failed",
    }
}

fn guest_leaf(leaf: &mimir_memory::SessionLeafTarget) -> String {
    match leaf {
        mimir_memory::SessionLeafTarget::Default => "default".to_string(),
        mimir_memory::SessionLeafTarget::Root => "root".to_string(),
        mimir_memory::SessionLeafTarget::Entry(id) => format!("entry:{id}"),
    }
}

fn guest_cache_decision(decision: &mimir_types::CacheDecision) -> String {
    let transport = match decision.transport {
        mimir_types::CacheTransport::Websocket => "websocket",
        mimir_types::CacheTransport::Sse => "sse",
    };
    let continuation = match decision.continuation {
        mimir_types::CacheContinuation::Full => "full",
        mimir_types::CacheContinuation::Delta => "delta",
    };
    let reset = decision.reset_reason.map(|reason| match reason {
        mimir_types::CacheResetReason::RequestChangedOrHistoryNotAppendOnly => {
            "request_changed_or_history_not_append_only"
        }
        mimir_types::CacheResetReason::PreviousResponseNotFound => "previous_response_not_found",
        mimir_types::CacheResetReason::WebsocketFallback => "websocket_fallback",
        mimir_types::CacheResetReason::WebsocketRetry => "websocket_retry",
    });
    format!(
        "transport={transport};continuation={continuation};websocket_reused={};reset={}",
        decision.websocket_reused,
        reset.unwrap_or("none")
    )
}

fn guest_tool_presentation(
    presentation: &mimir_tools::ToolPresentation,
) -> mimir_plugin::session_observation::ToolPresentation {
    let display_kind = match presentation.display_kind {
        mimir_tools::ToolDisplayKind::Generic => "generic",
        mimir_tools::ToolDisplayKind::Shell => "shell",
        mimir_tools::ToolDisplayKind::FileRead => "file_read",
        mimir_tools::ToolDisplayKind::ImageView => "image_view",
        mimir_tools::ToolDisplayKind::FileChange => "file_change",
        mimir_tools::ToolDisplayKind::FileContentSearch => "file_content_search",
        mimir_tools::ToolDisplayKind::FilePathSearch => "file_path_search",
        mimir_tools::ToolDisplayKind::Status => "status",
        mimir_tools::ToolDisplayKind::Plan => "plan",
        mimir_tools::ToolDisplayKind::Answer => "answer",
        mimir_tools::ToolDisplayKind::UserRequest => "user_request",
        mimir_tools::ToolDisplayKind::Web => "web",
        mimir_tools::ToolDisplayKind::Agent => "agent",
        mimir_tools::ToolDisplayKind::Mcp => "mcp",
    };
    let result_state = match presentation.result_state {
        mimir_tools::ToolResultState::Normal => "normal",
        mimir_tools::ToolResultState::Empty => "empty",
        mimir_tools::ToolResultState::NoMatches => "no_matches",
    };
    let preview = match presentation.preview {
        mimir_tools::ToolPreviewPolicy::Auto => "auto",
        mimir_tools::ToolPreviewPolicy::Compact => "compact",
    };
    let subagent = presentation.subagent.as_ref().map(|subagent| {
        mimir_plugin::session_observation::SubagentPresentation {
            agent_id: subagent.agent_id.clone(),
            agent: subagent.agent.clone(),
            model: subagent.model.clone(),
            description: subagent.description.clone(),
            status: subagent.status.as_str().to_string(),
            continued: subagent.continued,
            background: subagent.background,
            turns: subagent.turns,
            timeout_ms: subagent.timeout_ms,
            remaining_ms: subagent.remaining_ms,
            phase: subagent.phase.clone(),
            tool_uses: subagent.tool_uses,
            tokens: subagent.tokens,
            context_percent: subagent.context_percent,
            compactions: subagent.compactions,
            elapsed_ms: subagent.elapsed_ms,
        }
    });

    mimir_plugin::session_observation::ToolPresentation {
        display_kind: display_kind.to_string(),
        result_state: result_state.to_string(),
        preview: preview.to_string(),
        labels: mimir_plugin::session_observation::DisplayLabels {
            success: presentation.labels.success.clone(),
            error: presentation.labels.error.clone(),
            empty: presentation.labels.empty.clone(),
            no_matches: presentation.labels.no_matches.clone(),
        },
        summary: presentation.summary.clone(),
        subagent,
    }
}

fn guest_tool_output_profile(
    profile: &mimir_tools::ToolOutputProfile,
) -> mimir_plugin::session_observation::ToolOutputProfile {
    use mimir_plugin::session_observation as guest;
    use mimir_tools::ToolOutputProfile;

    match profile {
        ToolOutputProfile::Generic => guest::ToolOutputProfile::Generic,
        ToolOutputProfile::FileRead(profile) => {
            guest::ToolOutputProfile::FileRead(guest::FileReadProfile {
                files: profile
                    .files
                    .iter()
                    .map(|file| guest::FileReadEntry {
                        path: file.path.clone(),
                        include_anchors: file.include_anchors,
                        file_hash: file.file_hash.clone(),
                        start_line: file.start_line,
                        end_line: file.end_line,
                        total_lines: file.total_lines,
                        lines_returned: file.lines_returned,
                        requested_start_line: file.requested_start_line,
                        requested_end_line: file.requested_end_line,
                        content_fingerprint: file.content_fingerprint.clone(),
                    })
                    .collect(),
                content_fingerprint: profile.content_fingerprint.clone(),
            })
        }
        ToolOutputProfile::FileChange(profile) => {
            guest::ToolOutputProfile::FileChange(guest::FileChangeProfile {
                files: profile
                    .files
                    .iter()
                    .map(|file| guest::FileChangeFile {
                        path: file.path.clone(),
                        status: match file.status {
                            mimir_tools::FileChangeStatus::Created => "created",
                            mimir_tools::FileChangeStatus::Updated => "updated",
                            mimir_tools::FileChangeStatus::Deleted => "deleted",
                        }
                        .to_string(),
                        additions: file.additions,
                        deletions: file.deletions,
                        replacements: file.replacements,
                        complete: file.complete.as_ref().map(|complete| {
                            guest::FileChangeContents {
                                old_text: complete.old_text.clone(),
                                new_text: complete.new_text.clone(),
                            }
                        }),
                        hunks: file
                            .hunks
                            .iter()
                            .map(|hunk| guest::FileChangeHunk {
                                lines: hunk
                                    .lines
                                    .iter()
                                    .map(|line| guest::FileChangeLine {
                                        old_line: line.old_line,
                                        new_line: line.new_line,
                                        kind: match line.kind {
                                            mimir_tools::FileChangeLineKind::Context => "context",
                                            mimir_tools::FileChangeLineKind::Added => "added",
                                            mimir_tools::FileChangeLineKind::Removed => "removed",
                                        }
                                        .to_string(),
                                        content: line.content.clone(),
                                    })
                                    .collect(),
                            })
                            .collect(),
                    })
                    .collect(),
            })
        }
        ToolOutputProfile::Retrieval(profile) => {
            guest::ToolOutputProfile::Retrieval(guest::RetrievalProfile {
                subject: profile.subject.clone(),
                total: profile.total,
                shown: profile.shown,
                anchors: profile
                    .anchors
                    .iter()
                    .map(|anchor| guest::RetrievalAnchor {
                        label: anchor.label.clone(),
                        read_path: anchor.read_path.clone(),
                        start_line: anchor.start_line,
                        end_line: anchor.end_line,
                    })
                    .collect(),
            })
        }
    }
}

fn guest_finished_tool(
    finished: &mimir_agent::FinishedTool,
) -> mimir_plugin::session_observation::ToolFinished {
    mimir_plugin::session_observation::ToolFinished {
        name: finished.name.clone(),
        id: finished.id.clone(),
        input_json: json_value(&finished.input),
        output: finished.result.clone(),
        model_output: finished.model_result.clone(),
        is_error: finished.is_error,
        details_json: json_value(&finished.details),
        output_profile: guest_tool_output_profile(&finished.output_profile),
        presentation: guest_tool_presentation(&finished.presentation),
        duration_ms: finished.duration_ms(),
    }
}

fn json_value(value: &serde_json::Value) -> String {
    serde_json::to_string(value).expect("JSON values are always serializable")
}

fn duration_ms(duration: std::time::Duration) -> u64 {
    u64::try_from(duration.as_millis()).unwrap_or(u64::MAX)
}

fn usize_to_u64(value: usize) -> u64 {
    u64::try_from(value).unwrap_or(u64::MAX)
}

#[cfg(test)]
mod observation_parity_tests {
    use super::{guest_finished_tool, guest_observation, guest_plan};
    use mimir_agent::{
        SessionObservation, SessionObservationSource,
        events::{SessionEvent, StreamEvent},
    };

    #[test]
    fn guest_observation_preserves_native_identity_and_delta_payload() {
        let native = SessionObservation {
            sequence: 42,
            source: SessionObservationSource {
                session_id: "session-1".to_string(),
                run_id: "run-2".to_string(),
                agent_id: "child-3".to_string(),
                parent_agent_id: Some("parent-1".to_string()),
                turn: Some(4),
                model_attempt: Some(2),
                tool_call_id: Some("tool-5".to_string()),
            },
            event: SessionEvent::Stream(StreamEvent::InputJsonDelta {
                index: 7,
                partial_json: "{\"path\":\"src".to_string(),
            }),
        };

        let guest = guest_observation(&native);

        assert_eq!(guest.sequence, native.sequence);
        assert_eq!(guest.source.session_id, native.source.session_id);
        assert_eq!(guest.source.run_id, native.source.run_id);
        assert_eq!(guest.source.agent_id, native.source.agent_id);
        assert_eq!(guest.source.parent_agent_id, native.source.parent_agent_id);
        assert_eq!(guest.source.turn, native.source.turn);
        assert_eq!(guest.source.model_attempt, native.source.model_attempt);
        assert_eq!(guest.source.tool_call_id, native.source.tool_call_id);
        let mimir_plugin::session_observation::Event::InputJsonDelta(delta) = guest.event else {
            panic!("input JSON delta should lower to its exact WIT variant");
        };
        assert_eq!(delta.index, 7);
        assert_eq!(delta.value, "{\"path\":\"src");
    }

    #[test]
    fn guest_observation_preserves_progress_and_output_delta_payloads() {
        let events = [
            SessionEvent::Tool(mimir_agent::events::ToolEvent::Progress {
                id: "tool-5".to_string(),
                text: "building".to_string(),
            }),
            SessionEvent::Tool(mimir_agent::events::ToolEvent::OutputDelta(
                mimir_tools::ShellOutputDelta {
                    tool_call_id: "tool-5".to_string(),
                    stream: mimir_tools::ShellOutputStream::Stdout,
                    bytes: b"chunk".to_vec(),
                },
            )),
        ];
        for (index, event) in events.into_iter().enumerate() {
            let native = SessionObservation {
                sequence: u64::try_from(index + 1).unwrap(),
                source: SessionObservationSource {
                    session_id: "session-1".to_string(),
                    run_id: "run-2".to_string(),
                    agent_id: "child-3".to_string(),
                    parent_agent_id: Some("parent-1".to_string()),
                    turn: Some(4),
                    model_attempt: Some(2),
                    tool_call_id: Some("tool-5".to_string()),
                },
                event,
            };
            let guest = guest_observation(&native);
            assert_eq!(guest.source.tool_call_id.as_deref(), Some("tool-5"));
            match (index, guest.event) {
                (0, mimir_plugin::session_observation::Event::ToolProgress(progress)) => {
                    assert_eq!(progress.id, "tool-5");
                    assert_eq!(progress.text, "building");
                }
                (1, mimir_plugin::session_observation::Event::ToolOutputDelta(output)) => {
                    assert_eq!(output.tool_call_id, "tool-5");
                    assert_eq!(output.output_stream, "stdout");
                    assert_eq!(output.bytes, b"chunk");
                }
                _ => panic!("event should lower to its exact WIT variant"),
            }
        }
    }

    #[test]
    fn guest_projection_preserves_every_declared_semantic_field() {
        let message = mimir_types::Message::user("projected message");
        let mut projection = mimir_memory::SessionProjectionSnapshot::from_transcript(
            "session-projection",
            9,
            &mimir_memory::SessionTranscript::default(),
            &mimir_memory::SessionLeafTarget::Root,
        )
        .unwrap();
        projection.projected_entries = vec![mimir_memory::ProjectedSessionEntry::Message(
            mimir_memory::ProjectedMessage {
                entry_id: "entry-1".to_string(),
                message: message.clone(),
            },
        )];
        projection.model_messages = vec![message.clone()];
        projection.display_items = vec![
            mimir_memory::SessionDisplayItem::Message(message),
            mimir_memory::SessionDisplayItem::BranchSummary("summary".to_string()),
        ];
        projection.selected_mode = Some(mimir_types::SelectedMode::new(
            mimir_types::TurnMode::Build(mimir_types::BuildSubmode::Code),
            mimir_types::ModeSelectionOrigin::Router,
        ));
        projection.usage = mimir_types::Usage {
            input_tokens: 11,
            output_tokens: 12,
            reasoning_tokens: 13,
            cache_read_tokens: 14,
            cache_write_tokens: 15,

            ..mimir_types::Usage::default()
        };
        let native = SessionObservation {
            sequence: 1,
            source: SessionObservationSource {
                session_id: "session-projection".to_string(),
                run_id: "run".to_string(),
                agent_id: "agent".to_string(),
                parent_agent_id: None,
                turn: Some(1),
                model_attempt: Some(1),
                tool_call_id: None,
            },
            event: SessionEvent::Context(mimir_agent::events::ContextEvent::Projection {
                projection: std::sync::Arc::new(projection),
                usage: mimir_agent::context_analyzer::PromptTokenUsage {
                    used_prompt_tokens: 21,
                    confirmed_prompt_tokens: 22,
                    estimated_tail_tokens: -3,
                    provider_confirmed: true,
                },
                context_window: 200_000,
            }),
        };

        let mimir_plugin::session_observation::Event::ContextProjection(projected) =
            guest_observation(&native).event
        else {
            panic!("context projection should retain its typed WIT variant");
        };
        assert_eq!(projected.context_window, 200_000);
        assert_eq!(projected.prompt_usage.used_prompt_tokens, 21);
        assert_eq!(projected.prompt_usage.confirmed_prompt_tokens, 22);
        assert_eq!(projected.prompt_usage.estimated_tail_tokens, -3);
        assert!(projected.prompt_usage.provider_confirmed);

        let snapshot = projected.projection;
        assert_eq!(snapshot.session_id, "session-projection");
        assert_eq!(snapshot.generation, 9);
        assert_eq!(snapshot.active_leaf, "root");
        assert_eq!(snapshot.projected_entry_count, 1);
        assert_eq!(snapshot.display_item_count, 2);
        let selected = snapshot.selected_mode.expect("selected mode");
        assert_eq!(selected.mode, "code");
        assert_eq!(selected.origin, "router");
        assert_eq!(snapshot.cumulative_usage.input_tokens, 11);
        assert_eq!(snapshot.cumulative_usage.output_tokens, 12);
        assert_eq!(snapshot.cumulative_usage.reasoning_tokens, 13);
        assert_eq!(snapshot.cumulative_usage.cache_read_tokens, 14);
        assert_eq!(snapshot.cumulative_usage.cache_write_tokens, 15);
        let mimir_plugin::session_observation::Message::User(user) =
            snapshot.model_messages.first().expect("model message")
        else {
            panic!("projected model message should retain its role");
        };
        let mimir_plugin::session_observation::MessageContent::Text(text) = &user.content else {
            panic!("projected model message should retain its content shape");
        };
        assert_eq!(text, "projected message");
    }

    #[test]
    fn guest_observation_preserves_rich_semantic_payloads() {
        let thinking = SessionObservation {
            sequence: 1,
            source: SessionObservationSource {
                session_id: "session".to_string(),
                run_id: "run".to_string(),
                agent_id: "agent".to_string(),
                parent_agent_id: None,
                turn: Some(1),
                model_attempt: Some(1),
                tool_call_id: None,
            },
            event: SessionEvent::Stream(StreamEvent::ThinkingDelta {
                index: 3,
                thinking: "summary".to_string(),
                kind: mimir_types::ThinkingKind::Summary,
            }),
        };
        let mimir_plugin::session_observation::Event::ThinkingDelta(thinking) =
            guest_observation(&thinking).event
        else {
            panic!("thinking delta should retain its typed WIT variant");
        };
        assert_eq!(thinking.index, 3);
        assert_eq!(thinking.value, "summary");
        assert_eq!(
            thinking.kind,
            mimir_plugin::session_observation::ThinkingKind::Summary
        );

        let plan = guest_plan(
            "tool",
            "session",
            &mimir_types::PlanProposal {
                name: "cutover".to_string(),
                tabs: vec![mimir_types::PlanTab {
                    title: "Scope".to_string(),
                    body: "Everything".to_string(),
                }],
                delivery_steps: vec![mimir_types::PlanDeliveryStage {
                    title: "Ship".to_string(),
                    body: "Verify".to_string(),
                }],
            },
        );
        assert_eq!(plan.tabs[0].body, "Everything");
        assert_eq!(plan.delivery_steps[0].body, "Verify");

        let finished = guest_finished_tool(&mimir_agent::FinishedTool {
            name: "read_file".to_string(),
            id: "tool".to_string(),
            input: serde_json::json!({"path": "src/lib.rs"}),
            result: "display".to_string(),
            model_result: "model".to_string(),
            is_error: true,
            details: serde_json::json!({"reason": "test"}),
            output_profile: mimir_tools::ToolOutputProfile::Generic,
            presentation: mimir_tools::ToolPresentation::new(
                mimir_tools::ToolDisplayKind::FileRead,
            ),
            duration: std::time::Duration::from_millis(17),
        });
        assert_eq!(finished.model_output, "model");
        assert_eq!(finished.details_json, r#"{"reason":"test"}"#);
        assert!(matches!(
            finished.output_profile,
            mimir_plugin::session_observation::ToolOutputProfile::Generic
        ));
        assert_eq!(finished.presentation.display_kind, "file_read");
        assert_eq!(finished.duration_ms, 17);
    }
}

/// Inputs needed to compose one Mimir session.
pub(crate) struct SessionHostOpen {
    pub(crate) session_config: SessionConfig,
    pub(crate) mode: SessionMode,

    pub(crate) frontend: SessionFrontend,
    pub(crate) interactive: bool,
    pub(crate) connection: Option<Connection>,

    pub(crate) resolve_default: bool,
    pub(crate) completion_callback: Option<Arc<dyn Fn(SubagentCompletion) + Send + Sync>>,
    pub(crate) mcp_servers: Vec<SessionMcpServer>,
    pub(crate) require_trace: bool,

    pub(crate) tool_extensions: mimir_tools::Extensions,
}

/// Result of waiting for Mimir-native background subagents after a turn.
#[derive(Debug)]
pub(crate) enum SessionHostFollowUp {
    Ready(Vec<mimir_agent::PromptCommandSubagentCompletion>),
    Finished,
}

/// Aggregate result of a bounded host cleanup attempt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SessionHostShutdownOutcome {
    pub(crate) parent: mimir_agent::HostCleanupStatus,
    pub(crate) subagents_settled: bool,
    pub(crate) mcp_settled: bool,

    pub(crate) retired_settled: bool,
}

impl SessionHostShutdownOutcome {
    pub(crate) const fn completed(&self) -> bool {
        self.host_completed() && self.retired_settled
    }

    const fn host_completed(&self) -> bool {
        matches!(self.parent, mimir_agent::HostCleanupStatus::Completed)
            && self.subagents_settled
            && self.mcp_settled
    }

    const fn already_completed() -> Self {
        Self {
            parent: mimir_agent::HostCleanupStatus::Completed,
            subagents_settled: true,
            mcp_settled: true,

            retired_settled: true,
        }
    }
}

#[derive(Clone)]
struct SessionPersistenceContext {
    mode: SessionMode,
    session: SessionConfig,
    plan_store: PlanStore,
    memory: Arc<mimir_memory::JsonlSessionStore>,
}

fn register_persistence_observer(
    broker: &mimir_agent::SessionObservationBroker,
    persistence: Arc<tokio::sync::Mutex<SessionEventPersistence>>,
    context: Arc<RwLock<SessionPersistenceContext>>,
) -> mimir_agent::ObservationRegistration {
    broker.observe(
        mimir_agent::ObservationOwner::native("session-persistence"),
        move |observation| {
            let persistence = Arc::clone(&persistence);
            let context = context
                .read()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .clone();
            async move {
                persistence
                    .lock()
                    .await
                    .apply_observation(
                        &observation.event,
                        context.mode,
                        &context.session,
                        &context.plan_store,
                        context.memory.as_ref(),
                    )
                    .await
                    .map_err(|error| error.to_string())
            }
        },
    )
}

fn register_trace_observer(
    broker: &mimir_agent::SessionObservationBroker,
    trace: AgentTraceRecorder,
) -> mimir_agent::ObservationRegistration {
    broker.observe(
        mimir_agent::ObservationOwner::native(format!("session-trace:{}", trace.session_id())),
        move |observation| {
            let outcome = trace
                .record_observation(&observation)
                .map_err(|error| error.to_string());
            async move { outcome }
        },
    )
}

/// Frontend-neutral composition root for one logical session.
///
/// Protocol adapters own ordering and presentation. This host owns the Context,
/// native resources, and agent generations for exactly one logical session.
pub(crate) struct SessionHost {
    pub(crate) session_config: SessionConfig,
    pub(crate) mode: SessionMode,

    interactive: bool,
    pub(crate) connected_provider: Option<Connection>,
    pub(crate) connected_model_supports_thinking: bool,
    pub(crate) trace_recorder: Option<AgentTraceRecorder>,
    pub(crate) memory: Arc<mimir_memory::JsonlSessionStore>,
    pub(crate) session: MimirSession,
    pub(crate) plan_store: PlanStore,
    event_persistence: Arc<tokio::sync::Mutex<SessionEventPersistence>>,

    persistence_context: Arc<RwLock<SessionPersistenceContext>>,
    observation_broker: mimir_agent::SessionObservationBroker,
    observation_registrations: Vec<mimir_agent::ObservationRegistration>,

    agent_interception: mimir_agent::AgentInterception,
    command_interception_registrations:
        std::sync::Mutex<Vec<mimir_agent::InterceptionRegistration>>,
    pub(crate) subagents: SubagentRuns,
    pub(crate) mcp: McpRuntime,

    pub(crate) tool_catalog: mimir_tools::ToolCatalog,

    prompt_context: mimir_tools::prompt_context::PromptContextRegistry,

    commands: crate::commands::HumanCommandRegistry,

    native_prompt_context: crate::skills::NativePromptContext,

    retired_agent_generations: Vec<Arc<mimir_agent::Agent>>,

    web_search_tool: mimir_tools::ToolContribution,
    context: Context,
    tui_broker: Option<mimir_plugin::TuiBrokerService>,

    model_runtime_service: mimir_plugin::ModelRuntimeService,

    model_runtime_mount: Option<MountHandle>,
    plugin_foundation: Option<Arc<FoundationHost>>,

    plugin_mounts: Vec<MountedPlugin>,

    tool_extensions: mimir_tools::Extensions,
    completion_rx: mpsc::UnboundedReceiver<SubagentCompletion>,
    shutdown: bool,

    #[cfg(test)]
    forced_shutdown_outcomes: VecDeque<SessionHostShutdownOutcome>,

    #[cfg(test)]
    forced_retired_agent_outcomes: VecDeque<mimir_agent::HostCleanupStatus>,
}

impl std::fmt::Debug for SessionHost {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("SessionHost")
            .field("session_id", &self.session_config.id)
            .field("mode", &self.mode)
            .field("connected", &self.connected_provider.is_some())
            .finish_non_exhaustive()
    }
}

impl SessionHost {
    pub(crate) fn prompt_context_snapshot(
        &self,
    ) -> mimir_tools::prompt_context::PromptContextSnapshot {
        self.prompt_context.snapshot()
    }

    pub(crate) fn tui_broker(&self) -> Option<&mimir_plugin::TuiBrokerService> {
        self.tui_broker.as_ref()
    }

    pub(crate) fn command_snapshot(&self) -> crate::commands::CommandSnapshot {
        self.commands.snapshot()
    }

    pub(crate) fn command_updates(&self) -> tokio::sync::watch::Receiver<u64> {
        self.commands.subscribe()
    }

    /// Resolves configuration and composes a complete parent-agent session.
    pub(crate) async fn open(
        runtime: &RuntimeHost,
        mut request: SessionHostOpen,
    ) -> Result<(Self, Vec<String>)> {
        let config_store = runtime.config_store();
        request.session_config.agent_dir = config_store.agent_dir().to_path_buf();
        let (credentials, mut warnings) = config_store.load_auth();

        let plugin_selection = select_plugins(
            config_store,
            &request.session_config.cwd,
            request.session_config.project_trusted,
            request.frontend,
        );
        warnings.extend(plugin_selection.diagnostics().iter().cloned());
        let connection = if let Some(connection) = request.connection.take() {
            Some(connection)
        } else if request.resolve_default {
            let (connection, resolution_warnings) =
                resolve_default_connection(config_store, &mut request.session_config, &credentials)
                    .await?;
            warnings.extend(resolution_warnings);
            Some(connection)
        } else {
            None
        };

        let (mcp, mcp_warnings, required_mcp) = McpRuntime::load_for_session(
            config_store.agent_dir(),
            &request.session_config.cwd,
            request.session_config.project_trusted,
            request.mcp_servers,
        )
        .map_err(|error| eyre!(error))?;
        if let Err(error) = mcp.connect_required(&required_mcp).await {
            mcp.shutdown().await;
            return Err(eyre!(error));
        }
        warnings.extend(
            mcp_warnings
                .into_iter()
                .map(|warning| format!("MCP configuration: {warning}")),
        );

        let (completion_tx, completion_rx) = mpsc::unbounded_channel();
        let completion_callback = request.completion_callback;
        let subagents = SubagentRuns::new(
            request.session_config.id.clone(),
            request.session_config.subagents.max_concurrent,
            move |completion| {
                let _ = completion_tx.send(completion.clone());
                if let Some(callback) = &completion_callback {
                    callback(completion);
                }
            },
        );
        let delegation_store = match mimir_memory::DelegationStore::new(
            request.session_config.dir.join("delegations"),
            &request.session_config.id,
        ) {
            Ok(store) => store,
            Err(error) => {
                mcp.shutdown().await;
                return Err(error.into());
            }
        };
        let delegation_records = match delegation_store.load() {
            Ok(records) => records,
            Err(error) => {
                mcp.shutdown().await;
                return Err(error.into());
            }
        };
        subagents.set_journal(delegation_store);
        subagents.restore(delegation_records);
        let trace_recorder = match AgentTraceRecorder::start(&request.session_config) {
            Ok(recorder) => recorder,
            Err(error) => {
                mcp.shutdown().await;
                return Err(error);
            }
        };
        if request.require_trace && trace_recorder.is_none() {
            mcp.shutdown().await;
            return Err(eyre!("agent trace did not start"));
        }
        let session_tools = crate::agent::tools::session_tool_catalog(
            &request.session_config,
            subagents.clone(),
            mcp.clone(),
        );
        let guest_tool_service = crate::agent::guest_tools::service(session_tools.catalog.clone());

        let context = Context::new();

        let commands = crate::commands::HumanCommandRegistry::new();
        crate::commands::register_native_commands(&commands, request.frontend)
            .map_err(|error| eyre!(error))?;

        let guest_command_service = crate::commands::guest_service(commands.clone());

        let observation_broker = mimir_agent::SessionObservationBroker::new();

        let agent_interception = mimir_agent::AgentInterception::default();

        let guest_interception_service =
            crate::agent::guest_interception::service(agent_interception.clone());
        let (configured_commands, command_warnings) = config_store.load_configured_hooks(
            &request.session_config.cwd,
            request.session_config.project_trusted,
        );
        warnings.extend(command_warnings);
        let command_registrations = crate::agent::command_interception::register(
            configured_commands,
            &agent_interception,
            &observation_broker,
            &request.session_config.id,
            &request.session_config.cwd,
        );
        let command_interception_registrations = command_registrations.interceptions;
        let mut observation_registrations = command_registrations.observations;

        let guest_broker = observation_broker.clone();
        let observation_service =
            mimir_plugin::SessionObservationService::new(move |plugin_id, activation, observer| {
                let overflow = observer.clone();
                let registration = guest_broker.observe_fail_stop(
                    mimir_agent::ObservationOwner::guest(plugin_id, activation),
                    GUEST_OBSERVATION_CAPACITY,
                    move |observation| {
                        let observer = observer.clone();
                        async move { observer.observe(guest_observation(&observation)).await }
                    },
                    move |message| overflow.fail(message),
                );
                Ok(mimir_plugin::SessionObservationRegistration::new(
                    move || async move {
                        registration.retire().await;
                        Ok(())
                    },
                ))
            });
        let model_runtime_service =
            model_runtime_service(connection.as_ref(), trace_recorder.clone());
        let model_runtime_mount = match context
            .mount(Arc::new(ModelRuntimeAttachment(
                model_runtime_service.clone(),
            )))
            .await
        {
            Ok(mount) => mount,
            Err(error) => {
                context.shutdown().await;
                mcp.shutdown().await;
                return Err(error.into());
            }
        };

        let mcp_runtime_service = mcp_runtime_service(mcp.clone(), &request.session_config);
        if let Err(error) = context
            .mount(Arc::new(McpRuntimeAttachment(mcp_runtime_service)))
            .await
        {
            context.shutdown().await;
            mcp.shutdown().await;
            return Err(error.into());
        }

        let agent_profiles = subagents.profiles();
        let guest_profiles = agent_profiles.clone();
        let contribute_profile =
            move |plugin_id: String,
                  activation: String,
                  profile: mimir_plugin::GuestAgentProfile,
                  publication: Arc<std::sync::atomic::AtomicBool>| {
                let owner = mimir_agent::profiles::AgentProfileOwner::guest(plugin_id, activation);
                let descriptor = crate::subagents::runtime::guest_profile_descriptor(profile)?;
                let contribution = guest_profiles
                    .add_guest_batch(owner.clone(), vec![descriptor], publication)
                    .map_err(|error| error.to_string())?
                    .remove(0);
                let generation = contribution.generation().clone();
                let generation_label = generation.to_string();
                let catalog = guest_profiles.clone();
                Ok(mimir_plugin::AgentProfileRegistration::new(
                    generation_label,
                    move || async move {
                        catalog
                            .withdraw(&owner, &generation)
                            .map_err(|error| error.to_string())
                    },
                ))
            };

        if let Err(error) = context
            .mount(Arc::new(AgentRuntimeAttachment(
                mimir_plugin::AgentRuntimeService::new(
                    contribute_profile,
                    guest_agent_run_service(subagents.clone(), request.mode),
                    observation_service,
                    guest_interception_service,
                ),
            )))
            .await
        {
            context.shutdown().await;
            mcp.shutdown().await;
            return Err(error.into());
        }

        if let Err(error) = context
            .mount(Arc::new(HumanCommandsAttachment(guest_command_service)))
            .await
        {
            context.shutdown().await;
            mcp.shutdown().await;
            return Err(error.into());
        }

        if let Err(error) = context
            .mount(Arc::new(ToolCatalogAttachment(guest_tool_service)))
            .await
        {
            context.shutdown().await;
            mcp.shutdown().await;
            return Err(error.into());
        }

        let native_prompt_context =
            crate::skills::NativePromptContext::for_session(&request.session_config);
        let prompt_context = native_prompt_context.registry();

        let foundation = Arc::new(FoundationHost::new(
            config_store.agent_dir().join("plugin-state"),
            request.frontend,
            &request.session_config.id,
            &request.session_config.cwd,
            prompt_context.clone(),
        ));
        if let Err(error) = context.mount(foundation.clone()).await {
            context.shutdown().await;
            mcp.shutdown().await;
            return Err(error.into());
        }
        let tui_broker =
            (request.frontend == SessionFrontend::Tui).then(mimir_plugin::TuiBrokerService::new);
        if let Some(broker) = &tui_broker
            && let Err(error) = context.mount(Arc::new(TuiAttachment(broker.clone()))).await
        {
            context.shutdown().await;
            mcp.shutdown().await;
            return Err(error.into());
        }

        let plugin_mounts = mount_selected_plugins(
            runtime,
            &context,
            foundation.as_ref(),
            &plugin_selection,
            request.frontend,
            &mut warnings,
        )
        .await;
        let memory = Arc::new(mimir_memory::JsonlSessionStore::with_cwd(
            request.session_config.dir.clone(),
            &request.session_config.cwd,
        ));

        let plan_store = PlanStore::for_cwd(&request.session_config.cwd);
        let event_persistence =
            Arc::new(tokio::sync::Mutex::new(SessionEventPersistence::default()));
        let persistence_context = Arc::new(RwLock::new(SessionPersistenceContext {
            mode: request.mode,
            session: request.session_config.clone(),
            plan_store: plan_store.clone(),
            memory: Arc::clone(&memory),
        }));
        observation_registrations.push(register_persistence_observer(
            &observation_broker,
            Arc::clone(&event_persistence),
            Arc::clone(&persistence_context),
        ));
        if let Some(trace) = trace_recorder.clone() {
            observation_registrations.push(register_trace_observer(&observation_broker, trace));
        }

        let mut session = MimirSession::new();
        if let Some(connection) = connection.as_ref() {
            let classifier_connection = match connection::classifier_connection(
                connection,
                &request.session_config,
                &credentials,
            ) {
                Ok(connection) => connection,
                Err(error) => {
                    warnings.push(format!("classifier disabled: {error}"));
                    None
                }
            };
            let (builder, summary_warning) = agent::MimirAgentBuilder::for_session(
                request.session_config.clone(),
                mcp.clone(),
                session_tools.catalog.clone(),
                prompt_context.clone(),
                config_store,
                &credentials,
            );
            let builder = builder
                .with_observation_broker(observation_broker.clone())
                .with_agent_interception(agent_interception.clone())
                .with_tool_extensions(request.tool_extensions.clone());
            if let Some(warning) = summary_warning {
                warnings.push(warning);
            }
            warnings.extend(
                crate::subagents::runtime::configure(
                    &subagents,
                    connection,
                    &builder,
                    &credentials,
                    request.interactive,
                )
                .into_iter()
                .map(|warning| format!("subagent configuration: {warning}")),
            );
            let agent = match builder.build_parent(ParentAgentBuild {
                connection,
                classifier_connection: classifier_connection.as_ref(),
                mode: request.mode,
                trace_recorder: trace_recorder.clone(),
                interactive: request.interactive,
                session_memory: Arc::clone(&memory),
                subagents: Some(subagents.clone()),
            }) {
                Ok(agent) => agent,
                Err(error) => {
                    context.shutdown().await;
                    mcp.shutdown().await;
                    return Err(error);
                }
            };
            session.attach_agent(Arc::new(agent));
            session.set_mode(request.mode);
        }
        let connected_model_supports_thinking = connection
            .as_ref()
            .is_some_and(Connection::model_supports_thinking);
        mcp.start_connecting();

        Ok((
            Self {
                session_config: request.session_config,
                mode: request.mode,

                interactive: request.interactive,
                connected_provider: connection,
                connected_model_supports_thinking,
                trace_recorder,
                memory,
                session,
                plan_store,
                event_persistence,

                persistence_context,
                observation_broker,
                observation_registrations,

                agent_interception,
                command_interception_registrations: std::sync::Mutex::new(
                    command_interception_registrations,
                ),
                subagents,
                mcp,

                tool_catalog: session_tools.catalog,

                prompt_context,

                commands,

                native_prompt_context,

                retired_agent_generations: Vec::new(),
                web_search_tool: session_tools.web_search,
                context,
                tui_broker,

                model_runtime_service,

                model_runtime_mount: Some(model_runtime_mount),
                plugin_foundation: Some(foundation),

                plugin_mounts,

                tool_extensions: request.tool_extensions,
                completion_rx,
                shutdown: false,

                #[cfg(test)]
                forced_shutdown_outcomes: VecDeque::new(),

                #[cfg(test)]
                forced_retired_agent_outcomes: VecDeque::new(),
            },
            warnings,
        ))
    }

    #[cfg(test)]
    pub(crate) fn for_test(
        session_config: SessionConfig,
        completion_callback: impl Fn(SubagentCompletion) + Send + Sync + 'static,
    ) -> Self {
        let (completion_tx, completion_rx) = mpsc::unbounded_channel();
        let subagents = SubagentRuns::new(
            session_config.id.clone(),
            session_config.subagents.max_concurrent,
            move |completion| {
                let _ = completion_tx.send(completion.clone());
                completion_callback(completion);
            },
        );
        let mcp = McpRuntime::empty();
        let session_tools = crate::agent::tools::session_tool_catalog(
            &session_config,
            subagents.clone(),
            mcp.clone(),
        );
        let memory = Arc::new(mimir_memory::JsonlSessionStore::with_cwd(
            session_config.dir.clone(),
            &session_config.cwd,
        ));
        let plan_store = PlanStore::for_cwd(&session_config.cwd);
        let persistence_context = Arc::new(RwLock::new(SessionPersistenceContext {
            mode: SessionMode::Build,
            session: session_config.clone(),
            plan_store: plan_store.clone(),
            memory: Arc::clone(&memory),
        }));

        let event_persistence =
            Arc::new(tokio::sync::Mutex::new(SessionEventPersistence::default()));
        let observation_broker = mimir_agent::SessionObservationBroker::new();
        let observation_registrations = vec![register_persistence_observer(
            &observation_broker,
            Arc::clone(&event_persistence),
            Arc::clone(&persistence_context),
        )];

        let native_prompt_context =
            crate::skills::NativePromptContext::for_session(&session_config);
        let prompt_context = native_prompt_context.registry();

        let commands = crate::commands::HumanCommandRegistry::new();
        crate::commands::register_native_commands(&commands, SessionFrontend::Tui)
            .expect("native test commands should register");

        Self {
            mode: SessionMode::Build,

            interactive: true,
            memory,
            plan_store,
            session_config,
            connected_provider: None,
            connected_model_supports_thinking: false,
            trace_recorder: None,
            session: MimirSession::new(),
            event_persistence,

            persistence_context,
            observation_broker,
            observation_registrations,

            agent_interception: mimir_agent::AgentInterception::default(),
            command_interception_registrations: std::sync::Mutex::new(Vec::new()),
            subagents,
            mcp,
            tool_catalog: session_tools.catalog,

            prompt_context,

            commands,

            native_prompt_context,

            retired_agent_generations: Vec::new(),
            web_search_tool: session_tools.web_search,
            context: Context::new(),
            tui_broker: Some(mimir_plugin::TuiBrokerService::new()),

            model_runtime_service: model_runtime_service(None, None),

            model_runtime_mount: None,
            plugin_foundation: None,

            plugin_mounts: Vec::new(),

            tool_extensions: mimir_tools::Extensions::default(),
            completion_rx,
            shutdown: false,

            forced_shutdown_outcomes: VecDeque::new(),

            forced_retired_agent_outcomes: VecDeque::new(),
        }
    }

    pub(crate) fn config(&self) -> &SessionConfig {
        &self.session_config
    }

    pub(crate) fn take_plugin_diagnostics(&self) -> Vec<mimir_plugin::FoundationDiagnostic> {
        let Some(foundation) = &self.plugin_foundation else {
            return Vec::new();
        };
        self.plugin_mounts
            .iter()
            .flat_map(|plugin| foundation.take_diagnostics(plugin.plugin_id()))
            .collect()
    }

    #[cfg(test)]
    pub(crate) fn observation_broker(&self) -> mimir_agent::SessionObservationBroker {
        self.observation_broker.clone()
    }

    pub(crate) fn connection(&self) -> &Connection {
        self.connected_provider
            .as_ref()
            .expect("session host has a connected provider")
    }

    pub(crate) async fn record_run_finished(
        &mut self,
        payload: &serde_json::Value,
    ) -> std::io::Result<()> {
        let (parent, subagents_settled, retired_settled) =
            self.quiesce_observation_producers().await;
        if !matches!(parent, mimir_agent::HostCleanupStatus::Completed)
            || !subagents_settled
            || !retired_settled
        {
            return Err(std::io::Error::other(format!(
                "session observation producers did not settle: parent={parent:?}, subagents_settled={subagents_settled}, retired_settled={retired_settled}"
            )));
        }
        self.observation_broker.drain().await;
        self.trace_recorder
            .as_ref()
            .ok_or_else(|| std::io::Error::other("agent trace did not start"))?
            .record_run_finished(payload)
    }

    pub(crate) fn context(&self) -> &Context {
        &self.context
    }

    fn stage_prompt_context_from(&mut self, previous: &Self) {
        self.event_persistence = Arc::clone(&previous.event_persistence);

        self.persistence_context = Arc::clone(&previous.persistence_context);
        self.observation_broker = previous.observation_broker.clone();
        self.native_prompt_context = previous.native_prompt_context.clone();
        self.prompt_context = self.native_prompt_context.registry();

        self.refresh_persistence_context();
    }
    pub(crate) fn refresh_persistence_context(&self) {
        *self
            .persistence_context
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = SessionPersistenceContext {
            mode: self.mode,
            session: self.session_config.clone(),
            plan_store: self.plan_store.clone(),
            memory: Arc::clone(&self.memory),
        };
    }

    fn refresh_staged_prompt_context(&mut self) {
        self.native_prompt_context.refresh(&self.session_config);
    }

    /// Commits native prompt generations and their derived subagent admission catalog.
    /// Call only after every fallible generation-build step has succeeded.
    pub(crate) fn commit_agent_generation_context(
        &mut self,
        runtime: &RuntimeHost,
        session_config: &SessionConfig,
        connection: Option<&Connection>,
        interactive: bool,
        configured_subagents: &SubagentRuns,
    ) -> Vec<String> {
        self.native_prompt_context.refresh(session_config);
        let Some(connection) = connection else {
            return Vec::new();
        };
        let (credentials, mut warnings) = runtime.config_store().load_auth();
        warnings.extend(crate::subagents::runtime::refresh_catalog(
            configured_subagents,
            connection,
            session_config,
            &credentials,
            self.mcp.clone(),
            &self.tool_catalog,
            &self.prompt_context.snapshot(),
            interactive,
        ));
        warnings
    }

    fn preserve_mounted_context_from(&mut self, previous: &mut Self) {
        self.context = std::mem::take(&mut previous.context);

        self.tui_broker = previous.tui_broker.take();

        self.model_runtime_service = previous.model_runtime_service.clone();

        self.model_runtime_mount = previous.model_runtime_mount.take();
        self.plugin_mounts = std::mem::take(&mut previous.plugin_mounts);
        self.plugin_foundation = previous.plugin_foundation.take();

        self.observation_registrations = std::mem::take(&mut previous.observation_registrations);

        self.agent_interception = previous.agent_interception.clone();
        self.command_interception_registrations = std::mem::replace(
            &mut previous.command_interception_registrations,
            std::sync::Mutex::new(Vec::new()),
        );
    }

    /// Keeps the logical session Context stable while replacing an agent generation.
    pub(crate) fn preserve_context_from(&mut self, previous: &mut Self) {
        self.stage_prompt_context_from(previous);

        self.refresh_staged_prompt_context();
        self.preserve_mounted_context_from(previous);
    }

    /// Retires a replaced agent generation without losing retry ownership.
    pub(crate) async fn retire_agent_generation(&mut self, agent: Arc<mimir_agent::Agent>) -> bool {
        self.retired_agent_generations.push(agent);
        self.retry_retired_agent_generations(std::time::Duration::from_secs(5))
            .await
    }

    async fn retry_retired_agent_generations(&mut self, timeout: std::time::Duration) -> bool {
        let retired = std::mem::take(&mut self.retired_agent_generations);
        #[cfg(test)]
        if !self.forced_retired_agent_outcomes.is_empty() {
            for agent in retired {
                let outcome = self
                    .forced_retired_agent_outcomes
                    .pop_front()
                    .unwrap_or(mimir_agent::HostCleanupStatus::Completed);
                if outcome != mimir_agent::HostCleanupStatus::Completed {
                    self.retired_agent_generations.push(agent);
                }
            }
            return self.retired_agent_generations.is_empty();
        }

        let outcomes =
            futures::future::join_all(retired.iter().map(|agent| agent.shutdown_for_host(timeout)))
                .await;
        for (agent, outcome) in retired.into_iter().zip(outcomes) {
            if outcome.cleanup != mimir_agent::HostCleanupStatus::Completed {
                self.retired_agent_generations.push(agent);
            }
        }
        self.retired_agent_generations.is_empty()
    }

    #[cfg(test)]
    fn retired_agent_generation_count(&self) -> usize {
        self.retired_agent_generations.len()
    }

    pub(crate) fn memory(&self) -> &mimir_memory::JsonlSessionStore {
        self.memory.as_ref()
    }

    pub(crate) fn subagents(&self) -> &SubagentRuns {
        &self.subagents
    }

    pub(crate) fn set_web_search_provider(
        &mut self,
        provider: mimir_tools::web_search::WebSearchProvider,
    ) -> Result<(), mimir_tools::ToolCatalogError> {
        if self.session_config.web_search_provider == provider {
            return Ok(());
        }
        let retired = self.web_search_tool.clone();
        let replacement = self.tool_catalog.takeover(
            retired.owner().clone(),
            retired.generation(),
            Arc::new(mimir_tools::web_search::WebSearchTool::with_provider(
                provider,
            )),
        )?;
        self.web_search_tool = replacement;
        self.session_config.web_search_provider = provider;

        let catalog = self.tool_catalog.clone();
        tokio::spawn(async move {
            if let Err(error) = catalog
                .withdraw(retired.owner(), retired.generation())
                .await
            {
                tracing::warn!(%error, "retiring replaced web-search tool generation failed");
            }
        });
        Ok(())
    }

    /// Resolves and composes one replacement agent generation without replacing
    /// this logical session's Context, resources, or Tool Catalog.
    pub(crate) async fn prepare_agent_generation(
        &mut self,
        runtime: &RuntimeHost,
        mut session_config: SessionConfig,
        mode: SessionMode,
        interactive: bool,
    ) -> Result<(
        SessionConfig,
        Connection,
        mimir_agent::Agent,
        SubagentRuns,
        Vec<String>,
    )> {
        let (credentials, mut warnings) = runtime.config_store().load_auth();
        let (connection, connection_warnings) =
            resolve_default_connection(runtime.config_store(), &mut session_config, &credentials)
                .await?;
        warnings.extend(connection_warnings);
        let staged_subagents = SubagentRuns::with_profiles(
            session_config.id.clone(),
            session_config.subagents.max_concurrent,
            |_| {},
            self.subagents.profiles(),
        );
        let (agent, agent_warnings) = self.build_agent_generation_for_config(
            runtime,
            &session_config,
            &connection,
            &credentials,
            mode,
            interactive,
            &staged_subagents,
        )?;
        warnings.extend(agent_warnings);
        Ok((
            session_config,
            connection,
            agent,
            staged_subagents,
            warnings,
        ))
    }

    /// Composes one replacement parent-agent generation against this session's resources.
    pub(crate) fn build_agent_generation(
        &mut self,
        runtime: &RuntimeHost,
        connection: &Connection,
        credentials: &HashMap<String, ProviderCredential>,
        mode: SessionMode,
        interactive: bool,
    ) -> Result<(mimir_agent::Agent, Vec<String>)> {
        let session_config = self.session_config.clone();
        let subagents = self.subagents.clone();
        self.build_agent_generation_for_config(
            runtime,
            &session_config,
            connection,
            credentials,
            mode,
            interactive,
            &subagents,
        )
    }

    fn build_agent_generation_for_config(
        &mut self,
        runtime: &RuntimeHost,
        session_config: &SessionConfig,
        connection: &Connection,
        credentials: &HashMap<String, ProviderCredential>,
        mode: SessionMode,
        interactive: bool,
        configured_subagents: &SubagentRuns,
    ) -> Result<(mimir_agent::Agent, Vec<String>)> {
        let mut warnings = Vec::new();
        let classifier_connection =
            match connection::classifier_connection(connection, session_config, credentials) {
                Ok(connection) => connection,
                Err(error) => {
                    warnings.push(format!("classifier disabled: {error}"));
                    None
                }
            };
        let trace_recorder = self.trace_recorder_for_current_session()?;
        let (builder, summary_warning) = agent::MimirAgentBuilder::for_session(
            session_config.clone(),
            self.mcp.clone(),
            self.tool_catalog.clone(),
            self.prompt_context.clone(),
            runtime.config_store(),
            credentials,
        );
        let builder = builder
            .with_observation_broker(self.observation_broker.clone())
            .with_agent_interception(self.agent_interception.clone())
            .with_tool_extensions(self.tool_extensions.clone());
        if let Some(warning) = summary_warning {
            warnings.push(warning);
        }
        let _ = crate::subagents::runtime::configure(
            configured_subagents,
            connection,
            &builder,
            credentials,
            interactive,
        );
        let agent = builder.build_parent(ParentAgentBuild {
            connection,
            classifier_connection: classifier_connection.as_ref(),
            mode,
            trace_recorder,
            interactive,
            session_memory: Arc::clone(&self.memory),
            subagents: Some(self.subagents.clone()),
        })?;
        Ok((agent, warnings))
    }

    fn trace_recorder_for_current_session(&mut self) -> Result<Option<AgentTraceRecorder>> {
        if !self.session_config.trace.enabled {
            self.trace_recorder = None;
            return Ok(None);
        }
        let session_id = self.session_config.id.as_str();
        if self
            .trace_recorder
            .as_ref()
            .is_some_and(|recorder| recorder.session_id() != session_id)
        {
            self.trace_recorder = None;
        }
        if self.trace_recorder.is_none() {
            self.trace_recorder = AgentTraceRecorder::start(&self.session_config)?;
        }
        Ok(self.trace_recorder.clone())
    }

    pub(crate) fn session(&self) -> &MimirSession {
        &self.session
    }

    pub(crate) fn session_mut(&mut self) -> &mut MimirSession {
        &mut self.session
    }

    pub(crate) fn start(
        &mut self,
        input: RunInput,
        execution_window: Option<&ExecutionWindow>,
    ) -> Result<()> {
        let input = match execution_window {
            Some(window) => input.with_execution_window(window.clone()),
            None => input,
        }
        .with_active_subagents(self.subagents.active_background_presentations());
        self.session.start(input)
    }

    pub(crate) async fn next_event(&mut self) -> Option<SessionEvent> {
        self.session.next_event().await
    }

    /// Waits for the persistence attempt associated with one observed plan event.
    pub(crate) async fn observed_plan_document(&self, tool_id: &str) -> Option<PlanDocument> {
        let receipt = self
            .event_persistence
            .lock()
            .await
            .plan_outcome_receipt(tool_id);
        receipt.await.unwrap_or(None)
    }

    /// Restores an agent generation from this host's durable branch projection.
    pub(crate) async fn restore_agent_generation(
        &self,
        agent: &mimir_agent::Agent,
        target: mimir_memory::SessionLeafTarget,
    ) -> Result<mimir_memory::SessionProjectionSnapshot> {
        let projection = self
            .memory
            .project_session(&self.session_config.id, target)
            .await?;
        agent.restore_session_projection(&projection);
        Ok((*projection).clone())
    }

    /// Restores the active Mimir runtime state from durable branch projection.
    pub(crate) async fn restore(
        &self,
        target: mimir_memory::SessionLeafTarget,
    ) -> Result<mimir_memory::SessionProjectionSnapshot> {
        let agent = self
            .session
            .agent()
            .ok_or_else(|| eyre!("no Mimir session agent is attached"))?;
        self.restore_agent_generation(&agent, target).await
    }

    /// Persists ready Plan-mode completion notices and stops remaining children.
    pub(crate) async fn finish_plan_turn(&mut self) -> Result<()> {
        let completions = self.ready_plan_completions();
        for batch in completions.chunks(COMPLETION_FOLLOW_UP_MAX_ITEMS) {
            let command_id = format!("prompt-headless-{}", mimir_memory::new_session_id());
            let command = RunInput::subagent_completion_follow_up(batch.to_vec())
                .prompt_command(command_id, mimir_memory::PromptCommandStatus::Started);
            self.session.append_prompt_command(command).await?;
        }
        let _ = self.stop_active_subagents();
        Ok(())
    }

    pub(crate) async fn next_subagent_follow_up(
        &mut self,
        execution_window: Option<&ExecutionWindow>,
    ) -> SessionHostFollowUp {
        next_subagent_follow_up_for(
            &self.subagents,
            &mut self.completion_rx,
            &self.session_config.id,
            execution_window,
        )
        .await
    }

    async fn quiesce_observation_producers(
        &mut self,
    ) -> (mimir_agent::HostCleanupStatus, bool, bool) {
        self.session.hard_cancel();
        let parent = if let Some(agent) = self.session.agent() {
            agent
                .shutdown_for_host(std::time::Duration::from_secs(5))
                .await
                .cleanup
        } else {
            mimir_agent::HostCleanupStatus::Completed
        };
        let retired_settled = self
            .retry_retired_agent_generations(std::time::Duration::from_secs(5))
            .await;
        let subagent_ids = self.stop_active_subagents();
        let wait_for_subagents = async {
            for id in subagent_ids {
                let _ = self.subagents.wait(&id).await;
            }
        };
        let subagents_settled =
            tokio::time::timeout(std::time::Duration::from_secs(5), wait_for_subagents)
                .await
                .is_ok();
        (parent, subagents_settled, retired_settled)
    }

    /// Cancels active work and deterministically retires all host-owned resources.
    pub(crate) async fn shutdown(&mut self) -> SessionHostShutdownOutcome {
        #[cfg(test)]
        if let Some(outcome) = self.forced_shutdown_outcomes.pop_front() {
            self.shutdown = outcome.host_completed();
            return outcome;
        }
        if self.shutdown {
            return SessionHostShutdownOutcome::already_completed();
        }
        let (parent, subagents_settled, retired_settled) =
            self.quiesce_observation_producers().await;
        let producers_settled = matches!(parent, mimir_agent::HostCleanupStatus::Completed)
            && retired_settled
            && subagents_settled;
        let mcp_settled = if producers_settled
            && tokio::time::timeout(
                std::time::Duration::from_secs(5),
                self.observation_broker.drain(),
            )
            .await
            .is_ok()
        {
            let command_registrations = std::mem::take(
                self.command_interception_registrations
                    .get_mut()
                    .unwrap_or_else(std::sync::PoisonError::into_inner),
            );
            for registration in command_registrations {
                registration.retire().await;
            }
            for registration in std::mem::take(&mut self.observation_registrations) {
                registration.retire().await;
            }
            self.context.shutdown().await;
            self.plugin_mounts.clear();
            self.mcp.shutdown().await
        } else {
            false
        };
        let outcome = SessionHostShutdownOutcome {
            parent,
            subagents_settled,
            mcp_settled,

            retired_settled,
        };
        self.shutdown = outcome.completed();
        outcome
    }
    #[cfg(test)]
    fn force_shutdown_outcomes(
        &mut self,
        outcomes: impl IntoIterator<Item = SessionHostShutdownOutcome>,
    ) {
        self.forced_shutdown_outcomes.extend(outcomes);
    }

    #[cfg(test)]
    fn force_retired_agent_outcomes(
        &mut self,
        outcomes: impl IntoIterator<Item = mimir_agent::HostCleanupStatus>,
    ) {
        self.forced_retired_agent_outcomes.extend(outcomes);
    }

    fn ready_plan_completions(&mut self) -> Vec<mimir_agent::PromptCommandSubagentCompletion> {
        let mut completions = Vec::new();
        while let Ok(completion) = self.completion_rx.try_recv() {
            if let Some(context) =
                claimed_completion_context(&self.subagents, &self.session_config.id, &completion)
            {
                completions.push(context);
            }
        }
        completions
    }

    fn stop_active_subagents(&self) -> Vec<String> {
        let active = self
            .subagents
            .snapshots()
            .into_iter()
            .filter(|snapshot| {
                matches!(
                    snapshot.status,
                    SubagentStatus::Queued | SubagentStatus::Running
                )
            })
            .map(|snapshot| snapshot.id)
            .collect::<Vec<_>>();
        for id in &active {
            let _ = self.subagents.stop(id);
        }
        active
    }
}
pub(crate) async fn next_subagent_follow_up_for(
    subagents: &SubagentRuns,
    completion_rx: &mut mpsc::UnboundedReceiver<SubagentCompletion>,
    session_id: &str,
    execution_window: Option<&ExecutionWindow>,
) -> SessionHostFollowUp {
    let first = match completion_rx.try_recv() {
        Ok(completion) => completion,
        Err(mpsc::error::TryRecvError::Empty) if subagents.has_background_work() => {
            if let Some(window) = execution_window {
                let wait = window.remaining();
                if wait.is_zero() {
                    return SessionHostFollowUp::Finished;
                }
                tokio::select! {
                    biased;
                    completion = completion_rx.recv() => {
                        let Some(completion) = completion else {
                            return SessionHostFollowUp::Finished;
                        };
                        completion
                    }
                    () = tokio::time::sleep(wait) => return SessionHostFollowUp::Finished,
                }
            } else {
                let Some(completion) = completion_rx.recv().await else {
                    return SessionHostFollowUp::Finished;
                };
                completion
            }
        }
        Err(mpsc::error::TryRecvError::Empty | mpsc::error::TryRecvError::Disconnected) => {
            return SessionHostFollowUp::Finished;
        }
    };
    let mut completed = vec![first];
    while completed.len() < COMPLETION_FOLLOW_UP_MAX_ITEMS
        && let Ok(completion) = completion_rx.try_recv()
    {
        completed.push(completion);
    }
    let completions = completed
        .into_iter()
        .filter_map(|completion| claimed_completion_context(subagents, session_id, &completion))
        .collect();
    SessionHostFollowUp::Ready(completions)
}

fn claimed_completion_context(
    subagents: &SubagentRuns,
    session_id: &str,
    completion: &SubagentCompletion,
) -> Option<mimir_agent::PromptCommandSubagentCompletion> {
    if completion.session_id != session_id || !subagents.claim_completion(&completion.run_id) {
        return None;
    }
    subagents
        .outcome(&completion.run_id)
        .ok()
        .flatten()
        .and_then(|outcome| {
            crate::subagents::runs::completion_context(
                &outcome,
                crate::subagents::runs::COMPLETION_PREVIEW_CHARS,
            )
        })
}

async fn resolve_default_connection(
    store: &ConfigStore,
    session: &mut SessionConfig,
    credentials: &HashMap<String, ProviderCredential>,
) -> Result<(Connection, Vec<String>)> {
    let cancellation = tokio_util::sync::CancellationToken::new();
    let (saved, warnings) = connection::saved_default_connection_with_discovery(
        store,
        session,
        credentials,
        &cancellation,
    )
    .await
    .map_err(|error| eyre!(error))?;
    if let Some(connection) = saved {
        return Ok((connection, warnings));
    }
    resolve_connection(session, credentials)
        .map(|connection| (connection, warnings))
        .map_err(|error| eyre!(error))
}

fn resolve_connection(
    session: &SessionConfig,
    credentials: &HashMap<String, ProviderCredential>,
) -> Result<Connection, String> {
    connection::saved_default_connection(session, credentials)
        .ok()
        .flatten()
        .or_else(|| connection::first_available_connection(session, credentials))
        .map_or_else(
            || connection::environment_default_connection_for_session(session),
            Ok,
        )
}

#[cfg(test)]
mod shutdown_outcome_tests {
    use super::*;

    const SIBLING_SERVICE: ServiceKey<u8> = ServiceKey::new("test.sibling");

    struct NoopProvider;

    struct HostTarget;

    struct HostBlock {
        started: Arc<tokio::sync::Notify>,
    }

    struct CatalogProbe {
        name: &'static str,
        pause: Option<(Arc<tokio::sync::Notify>, Arc<tokio::sync::Notify>)>,
    }

    #[async_trait]
    impl mimir_tools::Tool for CatalogProbe {
        fn name(&self) -> &str {
            self.name
        }

        fn display_kind(&self) -> mimir_tools::ToolDisplayKind {
            mimir_tools::ToolDisplayKind::Generic
        }

        fn input_schema(&self) -> serde_json::Value {
            serde_json::json!({ "type": "object" })
        }

        fn permission_level(&self) -> mimir_tools::PermissionLevel {
            mimir_tools::PermissionLevel::ReadOnly
        }

        async fn execute(
            &self,
            _input: serde_json::Value,
            context: &mimir_tools::ToolContext,
        ) -> mimir_tools::ToolResult {
            if let Some((started, resume)) = &self.pause {
                started.notify_one();
                tokio::select! {
                    () = resume.notified() => {},
                    () = context.cancel_token.cancelled() => {
                        return mimir_tools::ToolResult::error("catalog probe cancelled");
                    }
                }
            }
            mimir_tools::ToolResult::success("replacement-source")
        }
    }

    #[async_trait]
    impl mimir_tools::Tool for HostTarget {
        fn name(&self) -> &str {
            "HostTarget"
        }

        fn display_kind(&self) -> mimir_tools::ToolDisplayKind {
            mimir_tools::ToolDisplayKind::Generic
        }

        fn input_schema(&self) -> serde_json::Value {
            serde_json::json!({ "type": "object", "additionalProperties": false })
        }

        fn permission_level(&self) -> mimir_tools::PermissionLevel {
            mimir_tools::PermissionLevel::ReadOnly
        }

        async fn execute(
            &self,
            _input: serde_json::Value,
            _context: &mimir_tools::ToolContext,
        ) -> mimir_tools::ToolResult {
            mimir_tools::ToolResult::success("host-target")
        }
    }

    #[async_trait]
    impl mimir_tools::Tool for HostBlock {
        fn name(&self) -> &str {
            "HostBlock"
        }

        fn display_kind(&self) -> mimir_tools::ToolDisplayKind {
            mimir_tools::ToolDisplayKind::Generic
        }

        fn input_schema(&self) -> serde_json::Value {
            serde_json::json!({ "type": "object", "additionalProperties": false })
        }

        fn permission_level(&self) -> mimir_tools::PermissionLevel {
            mimir_tools::PermissionLevel::ReadOnly
        }

        async fn execute(
            &self,
            _input: serde_json::Value,
            context: &mimir_tools::ToolContext,
        ) -> mimir_tools::ToolResult {
            self.started.notify_one();
            context.cancel_token.cancelled().await;
            mimir_tools::ToolResult::error("host block cancelled")
        }
    }

    #[async_trait]
    impl mimir_provider::Provider for NoopProvider {
        fn name(&self) -> &'static str {
            "noop"
        }

        fn context_window(&self, _: &str) -> u64 {
            4096
        }

        fn capabilities(&self, _: &str) -> mimir_provider::ProviderCapabilities {
            mimir_provider::ProviderCapabilities::default()
        }

        async fn complete(
            &self,
            _: mimir_provider::CompletionRequest,
        ) -> mimir_types::Result<mimir_provider::CompletionStream> {
            Err(mimir_types::MimirError::Provider(
                "noop provider should not run".to_string(),
            ))
        }
    }

    struct PendingProvider;

    #[async_trait]
    impl mimir_provider::Provider for PendingProvider {
        fn name(&self) -> &'static str {
            "pending"
        }

        fn context_window(&self, _: &str) -> u64 {
            4096
        }

        fn capabilities(&self, _: &str) -> mimir_provider::ProviderCapabilities {
            mimir_provider::ProviderCapabilities::default()
        }

        async fn complete(
            &self,
            _: mimir_provider::CompletionRequest,
        ) -> mimir_types::Result<mimir_provider::CompletionStream> {
            std::future::pending().await
        }
    }

    #[derive(Clone, Default)]
    struct GuestToolProvider {
        calls: Arc<std::sync::atomic::AtomicUsize>,
        observed_results: Arc<std::sync::atomic::AtomicUsize>,
    }

    #[async_trait]
    impl mimir_provider::Provider for GuestToolProvider {
        fn name(&self) -> &'static str {
            "guest-tool-provider"
        }

        fn context_window(&self, _: &str) -> u64 {
            16_384
        }

        fn capabilities(&self, _: &str) -> mimir_provider::ProviderCapabilities {
            mimir_provider::ProviderCapabilities {
                streaming: true,
                tool_use: true,
                ..mimir_provider::ProviderCapabilities::default()
            }
        }

        async fn complete(
            &self,
            request: mimir_provider::CompletionRequest,
        ) -> mimir_types::Result<mimir_provider::CompletionStream> {
            use std::sync::atomic::Ordering;

            let call = self.calls.fetch_add(1, Ordering::SeqCst);
            let (sender, receiver) = mpsc::channel(8);
            let events = if call.is_multiple_of(2) {
                vec![
                    mimir_types::StreamEvent::MessageStart {
                        id: format!("message-{call}"),
                        model: "host-replacement-model".to_string(),
                    },
                    mimir_types::StreamEvent::ContentBlockStart {
                        index: 0,
                        block_type: "tool_use".to_string(),
                        id: Some(format!("guest-tool-call-{call}")),
                        name: Some("GuestEcho".to_string()),
                        provider_data: serde_json::Value::Null,
                    },
                    mimir_types::StreamEvent::InputJsonDelta {
                        index: 0,
                        partial_json: r#"{"value":"model"}"#.to_string(),
                    },
                    mimir_types::StreamEvent::ContentBlockStop { index: 0 },
                    mimir_types::StreamEvent::MessageDelta {
                        stop_reason: Some(mimir_types::StopReason::ToolUse),
                        usage: Some(mimir_types::Usage::default()),
                    },
                    mimir_types::StreamEvent::MessageStop,
                ]
            } else {
                let history = serde_json::to_string(&request.messages)
                    .expect("provider request history should serialize");
                if history.contains("guest-echo") {
                    self.observed_results.fetch_add(1, Ordering::SeqCst);
                }
                vec![
                    mimir_types::StreamEvent::MessageStart {
                        id: format!("message-{call}"),
                        model: "host-replacement-model".to_string(),
                    },
                    mimir_types::StreamEvent::ContentBlockStart {
                        index: 0,
                        block_type: "text".to_string(),
                        id: None,
                        name: None,
                        provider_data: serde_json::Value::Null,
                    },
                    mimir_types::StreamEvent::TextDelta {
                        index: 0,
                        text: "guest tool observed".to_string(),
                    },
                    mimir_types::StreamEvent::ContentBlockStop { index: 0 },
                    mimir_types::StreamEvent::MessageDelta {
                        stop_reason: Some(mimir_types::StopReason::EndTurn),
                        usage: Some(mimir_types::Usage::default()),
                    },
                    mimir_types::StreamEvent::MessageStop,
                ]
            };
            tokio::spawn(async move {
                for event in events {
                    if sender.send(event).await.is_err() {
                        break;
                    }
                }
            });
            Ok(mimir_provider::CompletionStream::new(receiver))
        }
    }

    #[tokio::test]
    async fn session_trace_observes_parent_and_child_with_broker_lineage() {
        let temp = tempfile::tempdir().unwrap();
        let mut session = SessionConfig::with_id(temp.path(), "session-a");
        session.dir = temp.path().join("sessions");
        session.trace.enabled = true;
        let trace = AgentTraceRecorder::start(&session)
            .expect("trace should start")
            .expect("trace should be enabled");
        let broker = mimir_agent::SessionObservationBroker::new();
        let registration = register_trace_observer(&broker, trace.clone());
        let parent = mimir_agent::Agent::builder()
            .provider(NoopProvider)
            .session_id("session-a")
            .observation_broker(broker.clone(), "parent", None::<String>)
            .build()
            .unwrap();
        let child = mimir_agent::Agent::builder()
            .provider(NoopProvider)
            .session_id("session-a")
            .observation_broker(broker.clone(), "child", Some("parent".to_string()))
            .build()
            .unwrap();

        parent
            .event_emitter()
            .emit(SessionEvent::Run(mimir_agent::events::RunEvent::Status(
                "parent-event".to_string(),
            )));
        child
            .event_emitter()
            .emit(SessionEvent::Run(mimir_agent::events::RunEvent::Status(
                "child-event".to_string(),
            )));
        broker.drain().await;

        trace
            .record_run_finished(&serde_json::json!({"outcome": "success"}))
            .expect("terminal summary should be recorded after queued observations");
        registration.retire().await;

        let records = std::fs::read_to_string(session.trace_path())
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
            .collect::<Vec<_>>();
        assert_eq!(records.len(), 4);
        assert_eq!(records[1]["payload"]["observation_sequence"], 1);
        assert_eq!(records[1]["payload"]["source"]["agent_id"], "parent");
        assert_eq!(
            records[1]["payload"]["source"]["parent_agent_id"],
            serde_json::Value::Null
        );
        assert_eq!(records[2]["payload"]["observation_sequence"], 2);
        assert_eq!(records[2]["payload"]["source"]["agent_id"], "child");
        assert_eq!(records[2]["payload"]["source"]["parent_agent_id"], "parent");

        assert_eq!(records[3]["event"], "run_finished");
    }

    #[tokio::test]
    async fn run_finished_follows_observations_emitted_while_producers_quiesce() {
        let temp = tempfile::tempdir().unwrap();
        let mut session = SessionConfig::with_id(temp.path(), "session-a");
        session.dir = temp.path().join("sessions");
        session.trace.enabled = true;
        let trace = AgentTraceRecorder::start(&session)
            .expect("trace should start")
            .expect("trace should be enabled");
        let mut host = SessionHost::for_test(session.clone(), |_| {});
        host.trace_recorder = Some(trace.clone());
        host.observation_registrations
            .push(register_trace_observer(&host.observation_broker, trace));

        let agent = mimir_agent::Agent::builder()
            .provider(PendingProvider)
            .session_id("session-a")
            .observation_broker(host.observation_broker.clone(), "parent", None::<String>)
            .build()
            .unwrap();
        host.session.attach_agent(Arc::new(agent));
        host.start(RunInput::new("wait for cancellation"), None)
            .unwrap();
        tokio::task::yield_now().await;

        host.record_run_finished(&serde_json::json!({"outcome": "cancelled"}))
            .await
            .expect("terminal trace record should be written");

        assert!(
            !host.session.is_streaming(),
            "terminal trace recording must quiesce the active producer"
        );
        assert!(host.shutdown().await.completed());

        let records = std::fs::read_to_string(session.trace_path())
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
            .collect::<Vec<_>>();
        assert_eq!(records.last().unwrap()["event"], "run_finished");
    }

    fn test_connection() -> Connection {
        test_connection_for_model("host-replacement-model")
    }

    fn test_connection_for_model(model: &str) -> Connection {
        let provider = mimir_provider::registry::ProviderSpec {
            id: "host-replacement-provider".to_string(),
            name: "Host replacement provider".to_string(),
            base_url: "http://localhost/v1".to_string(),
            api_format: mimir_provider::registry::ApiFormat::OpenAiChatCompletions,
            credential_kind: mimir_provider::registry::CredentialKind::ApiKey,
            auth: mimir_provider::registry::AuthRequirement::None,
            env_keys: Vec::new(),
            headers: Vec::new(),
            cache_hints: mimir_provider::ProviderCacheHintPolicy::disabled(),
            cache_hints_configured: false,
            default_model: model.to_string(),
            models: vec![mimir_provider::registry::ModelSpec::new(model)],
        };
        crate::llm::connection::ConnectionDraft::new(
            provider,
            mimir_provider::registry::AuthStore::no_credentials(),
        )
        .with_model(model)
        .expect("test connection should resolve")
    }

    struct TuiConsumer(Arc<std::sync::atomic::AtomicBool>);

    #[async_trait]
    impl Component for TuiConsumer {
        fn spec(&self) -> ComponentSpec {
            ComponentSpec::new().require(mimir_plugin::TUI_BROKER_SERVICE)
        }

        async fn activate(&self, scope: ActivationScope) -> ComponentResult {
            let _service = scope.require(mimir_plugin::TUI_BROKER_SERVICE).await?;
            self.0.store(true, std::sync::atomic::Ordering::SeqCst);
            Ok(())
        }
    }

    struct SiblingProvider;

    #[async_trait]
    impl Component for SiblingProvider {
        fn spec(&self) -> ComponentSpec {
            ComponentSpec::new().provide(SIBLING_SERVICE)
        }

        async fn activate(&self, scope: ActivationScope) -> ComponentResult {
            scope.provide(SIBLING_SERVICE, 1).await?;
            Ok(())
        }
    }

    struct SiblingConsumer(Arc<std::sync::atomic::AtomicBool>);

    #[async_trait]
    impl Component for SiblingConsumer {
        fn spec(&self) -> ComponentSpec {
            ComponentSpec::new().require(SIBLING_SERVICE)
        }

        async fn activate(&self, scope: ActivationScope) -> ComponentResult {
            let _service = scope.require(SIBLING_SERVICE).await?;
            self.0.store(true, std::sync::atomic::Ordering::SeqCst);
            Ok(())
        }
    }
    struct ModelRuntimeConsumer(Arc<std::sync::Mutex<Vec<String>>>);

    #[async_trait]
    impl Component for ModelRuntimeConsumer {
        fn spec(&self) -> ComponentSpec {
            ComponentSpec::new().require(mimir_plugin::MODEL_RUNTIME_SERVICE)
        }

        async fn activate(&self, scope: ActivationScope) -> ComponentResult {
            let service = scope.require(mimir_plugin::MODEL_RUNTIME_SERVICE).await?;
            let model = service
                .catalog()
                .into_iter()
                .next()
                .map(|model| model.id)
                .unwrap_or_default();
            self.0
                .lock()
                .expect("model runtime observations are available")
                .push(model);
            Ok(())
        }
    }

    struct StuckModelRuntimeConsumer;

    #[async_trait]
    impl Component for StuckModelRuntimeConsumer {
        fn spec(&self) -> ComponentSpec {
            ComponentSpec::new().require(mimir_plugin::MODEL_RUNTIME_SERVICE)
        }

        async fn activate(&self, scope: ActivationScope) -> ComponentResult {
            let _service = scope.require(mimir_plugin::MODEL_RUNTIME_SERVICE).await?;
            scope
                .install(mimir_runtime::Effect::new(move |_| async move {
                    Ok::<_, mimir_runtime::BoxError>(mimir_runtime::AppliedEffect::new(
                        (),
                        move || std::future::pending::<Result<(), mimir_runtime::BoxError>>(),
                    ))
                }))
                .await?;
            Ok(())
        }
    }

    struct PromptContextConsumer(Arc<std::sync::Mutex<Option<String>>>);

    #[async_trait]
    impl Component for PromptContextConsumer {
        fn spec(&self) -> ComponentSpec {
            ComponentSpec::new().require(mimir_plugin::PROMPT_CONTEXT_SERVICE)
        }

        async fn activate(&self, scope: ActivationScope) -> ComponentResult {
            let registry = scope.require(mimir_plugin::PROMPT_CONTEXT_SERVICE).await?;
            *self.0.lock().expect("prompt context observation poisoned") =
                Some(registry.snapshot().cache_identity().to_string());
            Ok(())
        }
    }

    async fn open_test_host(
        runtime: &RuntimeHost,
        root: &std::path::Path,
        id: &str,
        frontend: SessionFrontend,
    ) -> SessionHost {
        let (host, warnings) = runtime
            .open_session(SessionHostOpen {
                session_config: SessionConfig::with_id(root, id),
                mode: SessionMode::Build,
                frontend,
                interactive: frontend == SessionFrontend::Tui,
                connection: None,
                resolve_default: false,
                completion_callback: None,
                mcp_servers: Vec::new(),
                require_trace: false,
                tool_extensions: mimir_tools::Extensions::default(),
            })
            .await
            .expect("test session host should open");
        assert!(warnings.is_empty(), "{warnings:?}");
        host
    }

    async fn open_connected_test_host(
        runtime: &RuntimeHost,
        root: &std::path::Path,
        id: &str,
    ) -> SessionHost {
        runtime
            .open_session(SessionHostOpen {
                session_config: SessionConfig::with_id(root, id),
                mode: SessionMode::Build,
                frontend: SessionFrontend::Headless,
                interactive: false,
                connection: Some(test_connection()),
                resolve_default: false,
                completion_callback: None,
                mcp_servers: Vec::new(),
                require_trace: false,
                tool_extensions: mimir_tools::Extensions::default(),
            })
            .await
            .expect("connected test session host should open")
            .0
    }

    fn install_guest(agent_dir: &std::path::Path, id: &str, artifact: &[u8]) {
        let package = agent_dir.join("plugins").join(id);
        std::fs::create_dir_all(&package).unwrap();
        std::fs::write(
            package.join(mimir_plugin::MANIFEST_FILE_NAME),
            format!(
                "manifest_version = 1\nid = {id:?}\nversion = \"1.0.0\"\nartifact = \"plugin.wasm\"\n",
            ),
        )
        .unwrap();
        std::fs::write(package.join("plugin.wasm"), artifact).unwrap();
    }

    fn install_observation_guest(agent_dir: &std::path::Path, id: &str, artifact: &[u8]) {
        let package = agent_dir.join("plugins").join(id);
        std::fs::create_dir_all(&package).unwrap();
        std::fs::write(
            package.join(mimir_plugin::MANIFEST_FILE_NAME),
            format!(
                "manifest_version = 1\nid = {id:?}\nversion = \"1.0.0\"\nartifact = \"plugin.wasm\"\n",
            ),
        )
        .unwrap();
        std::fs::write(package.join("plugin.wasm"), artifact).unwrap();
    }

    fn install_tool_guest(agent_dir: &std::path::Path, id: &str, artifact: &[u8]) {
        let package = agent_dir.join("plugins").join(id);
        std::fs::create_dir_all(&package).unwrap();
        std::fs::write(
            package.join(mimir_plugin::MANIFEST_FILE_NAME),
            format!(
                "manifest_version = 1\nid = {id:?}\nversion = \"1.0.0\"\nartifact = \"plugin.wasm\"\n",
            ),
        )
        .unwrap();
        std::fs::write(package.join("plugin.wasm"), artifact).unwrap();
    }

    fn install_command_guest(agent_dir: &std::path::Path, id: &str, artifact: &[u8]) {
        let package = agent_dir.join("plugins").join(id);
        std::fs::create_dir_all(&package).unwrap();
        std::fs::write(
            package.join(mimir_plugin::MANIFEST_FILE_NAME),
            format!(
                "manifest_version = 1\nid = {id:?}\nversion = \"1.0.0\"\nartifact = \"plugin.wasm\"\n",
            ),
        )
        .unwrap();
        std::fs::write(package.join("plugin.wasm"), artifact).unwrap();
    }

    fn install_issue_31_package(
        agent_dir: &std::path::Path,
        id: &str,
        manifest: &str,
        artifact: &[u8],
    ) {
        let package = agent_dir.join("plugins").join(id);
        std::fs::create_dir_all(&package).unwrap();
        std::fs::write(package.join(mimir_plugin::MANIFEST_FILE_NAME), manifest).unwrap();
        std::fs::write(package.join("plugin.wasm"), artifact).unwrap();
    }

    const ISSUE_31_WORKFLOW: &[u8] =
        include_bytes!("../../../mimir-plugin/testdata/issue-31-workflow/plugin.wasm");
    const ISSUE_31_POLICY: &[u8] =
        include_bytes!("../../../mimir-plugin/testdata/issue-31-policy/plugin.wasm");

    const TOOL_CATALOG_GUEST: &[u8] =
        include_bytes!("../../../mimir-plugin/src/tool_catalog_guest.wasm");

    const HUMAN_COMMAND_GUEST: &[u8] =
        include_bytes!("../../../mimir-plugin/src/human_command_guest.wasm");

    fn plugin_component(source: &str) -> Vec<u8> {
        wat::parse_str(source).expect("component fixture should parse")
    }

    #[tokio::test]
    async fn every_frontend_mounts_selected_guests_and_tears_instances_down() {
        let tempdir = tempfile::tempdir().unwrap();
        let valid = plugin_component(
            r#"(component
                (core module $m
                    (func (export "activate"))
                    (func (export "observe")))
                (core instance $i (instantiate $m))
                (func $activate (canon lift (core func $i "activate")))
                (func $observe (canon lift (core func $i "observe")))
                (export "activate" (func $activate))
                (export "observe" (func $observe)))"#,
        );
        install_guest(tempdir.path(), "com.example.valid", &valid);
        install_guest(tempdir.path(), "com.example.broken", b"not a component");
        let runtime = RuntimeHost::new(ConfigStore::from_agent_dir(tempdir.path()));

        for (index, frontend) in [
            SessionFrontend::Tui,
            SessionFrontend::Headless,
            SessionFrontend::Acp,
        ]
        .into_iter()
        .enumerate()
        {
            let (mut host, warnings) = runtime
                .open_session(SessionHostOpen {
                    session_config: SessionConfig::with_id(
                        tempdir.path(),
                        format!("guest-{index}"),
                    ),
                    mode: SessionMode::Build,
                    frontend,
                    interactive: frontend == SessionFrontend::Tui,
                    connection: None,
                    resolve_default: false,
                    completion_callback: None,
                    mcp_servers: Vec::new(),
                    require_trace: false,
                    tool_extensions: mimir_tools::Extensions::default(),
                })
                .await
                .unwrap();
            assert_eq!(host.plugin_mounts.len(), 1, "{warnings:?}");
            assert_eq!(host.plugin_mounts[0].plugin_id(), "com.example.valid");
            assert_eq!(warnings.len(), 1, "{warnings:?}");
            assert!(warnings[0].contains("plugin=com.example.broken"));
            assert!(warnings[0].contains("stage=compilation"));
            assert_eq!(
                runtime
                    .plugin_runtime
                    .as_ref()
                    .unwrap()
                    .live_instance_count(),
                1
            );
            assert!(runtime.close_session(&mut host).await.completed());
            assert_eq!(
                runtime
                    .plugin_runtime
                    .as_ref()
                    .unwrap()
                    .live_instance_count(),
                0
            );
        }
        assert_eq!(
            runtime.plugin_runtime.as_ref().unwrap().compilation_count(),
            1
        );
    }

    #[tokio::test]
    async fn focused_post_install_plugins_compose_through_every_frontend() {
        let tempdir = tempfile::tempdir().unwrap();
        std::fs::write(
            tempdir.path().join("Cargo.toml"),
            "[workspace]\nresolver = \"2\"\n",
        )
        .unwrap();
        std::fs::write(tempdir.path().join("runtime.rs"), "struct RuntimeHost;\n").unwrap();
        install_issue_31_package(
            tempdir.path(),
            "dev.mimir.workspace-scout",
            include_str!("../../../mimir-plugin/testdata/issue-31-workflow/mimir-plugin.toml"),
            ISSUE_31_WORKFLOW,
        );
        install_issue_31_package(
            tempdir.path(),
            "dev.mimir.policy-telemetry",
            include_str!("../../../mimir-plugin/testdata/issue-31-policy/mimir-plugin.toml"),
            ISSUE_31_POLICY,
        );
        let runtime = RuntimeHost::new(ConfigStore::from_agent_dir(tempdir.path()));

        for (index, frontend) in SessionFrontend::ALL.into_iter().enumerate() {
            use mimir_tools::prompt_context::PromptStability;
            let (mut host, warnings) = runtime
                .open_session(SessionHostOpen {
                    session_config: SessionConfig::with_id(
                        tempdir.path(),
                        format!("issue-31-{index}"),
                    ),
                    mode: SessionMode::Build,
                    frontend,
                    interactive: frontend == SessionFrontend::Tui,
                    connection: Some(test_connection()),
                    resolve_default: false,
                    completion_callback: None,
                    mcp_servers: Vec::new(),
                    require_trace: false,
                    tool_extensions: mimir_tools::Extensions::default(),
                })
                .await
                .unwrap();
            assert!(warnings.is_empty(), "{frontend:?}: {warnings:?}");
            assert_eq!(
                host.plugin_mounts
                    .iter()
                    .map(MountedPlugin::plugin_id)
                    .collect::<Vec<_>>(),
                vec!["dev.mimir.policy-telemetry", "dev.mimir.workspace-scout"]
            );

            let profile = host
                .subagents
                .types()
                .into_iter()
                .find(|profile| profile.name == "workspace-scout")
                .expect("workspace-scout guest profile should join Agent Runtime");
            assert_eq!(
                profile.effective_tools,
                vec!["read_file", "search_contents_by_grep"]
            );

            let prompt_snapshot = host.prompt_context_snapshot();
            let workflow_section = prompt_snapshot
                .sections(PromptStability::RequestLocal)
                .find(|section| section.name() == "dev.mimir.workspace-scout:workspace-scout")
                .expect("workspace-scout request-local prompt should be registered");
            assert!(
                workflow_section
                    .content()
                    .contains("workflow-context=workspace-scout-original")
            );
            assert!(
                prompt_snapshot
                    .find_skill_named("dev.mimir.workspace-scout:workspace-scout")
                    .is_some()
            );
            let command = host
                .command_snapshot()
                .accept("/dev.mimir.workspace-scout:scout RuntimeHost")
                .unwrap()
                .unwrap()
                .dispatch()
                .await
                .unwrap();
            let crate::commands::CommandOutcome::Prompt(prompt) = command else {
                panic!("unexpected command outcome: {command:?}");
            };
            assert!(prompt.contains("workspace-scout"), "{prompt}");
            assert!(
                prompt.contains(&frontend.as_str().to_ascii_lowercase()),
                "{frontend:?}: {prompt}"
            );
            let result = host
                .session
                .agent()
                .unwrap()
                .execute_tool_once(
                    "WorkspaceScout",
                    serde_json::json!({"query":"RuntimeHost","read_path":"Cargo.toml"}),
                )
                .await
                .unwrap();
            assert!(!result.is_error, "{frontend:?}: {}", result.result);
            assert!(result.result.contains("workspace-scout variant=original"));
            assert!(result.result.contains("policy-reviewed"));

            assert!(
                result.result.contains(&format!("session=issue-31-{index}")),
                "{}",
                result.result
            );

            assert!(runtime.close_session(&mut host).await.completed());

            assert!(
                host.subagents
                    .types()
                    .iter()
                    .all(|profile| profile.name != "workspace-scout"),
                "retired guest profile must leave the live projection"
            );
            assert_eq!(
                runtime
                    .plugin_runtime
                    .as_ref()
                    .unwrap()
                    .live_instance_count(),
                0
            );
        }
    }

    #[tokio::test]
    async fn poisoned_guest_instance_withdraws_only_its_mount_after_fatal_reentry_trap() {
        let tempdir = tempfile::tempdir().unwrap();
        std::fs::write(
            tempdir.path().join("Cargo.toml"),
            "[workspace]\nresolver = \"2\"\n",
        )
        .unwrap();
        std::fs::write(tempdir.path().join("runtime.rs"), "struct RuntimeHost;\n").unwrap();
        install_issue_31_package(
            tempdir.path(),
            "dev.mimir.workspace-scout",
            include_str!("../../../mimir-plugin/testdata/issue-31-workflow/mimir-plugin.toml"),
            ISSUE_31_WORKFLOW,
        );
        install_issue_31_package(
            tempdir.path(),
            "dev.mimir.policy-telemetry",
            include_str!("../../../mimir-plugin/testdata/issue-31-policy/mimir-plugin.toml"),
            ISSUE_31_POLICY,
        );
        std::fs::write(
            tempdir.path().join("settings.json"),
            r#"{"plugins":{"dev.mimir.policy-telemetry":{"config":{"trapToolPostOnce":true}}}}"#,
        )
        .unwrap();
        let runtime = RuntimeHost::new(ConfigStore::from_agent_dir(tempdir.path()));
        let (mut host, warnings) = runtime
            .open_session(SessionHostOpen {
                session_config: SessionConfig::with_id(tempdir.path(), "poisoned-policy"),
                mode: SessionMode::Build,
                frontend: SessionFrontend::Headless,
                interactive: false,
                connection: Some(test_connection()),
                resolve_default: false,
                completion_callback: None,
                mcp_servers: Vec::new(),
                require_trace: false,
                tool_extensions: mimir_tools::Extensions::default(),
            })
            .await
            .unwrap();
        assert!(warnings.is_empty(), "{warnings:?}");

        let _native = host
            .tool_catalog
            .add(
                mimir_tools::ToolOwner::new("test.native"),
                Arc::new(HostTarget),
            )
            .expect("native survivor should join the catalog");

        let agent = host.session.agent().unwrap();
        let input = serde_json::json!({"query":"RuntimeHost","read_path":"Cargo.toml"});
        let first = agent
            .execute_tool_once("HostTarget", serde_json::json!({}))
            .await
            .unwrap();
        assert!(
            first.is_error,
            "the requested guest panic must fail its operation"
        );
        assert!(
            first.result.contains("guest tool-post-execution trapped"),
            "{}",
            first.result
        );
        let failure = tokio::time::timeout(std::time::Duration::from_secs(2), async {
            loop {
                if let Some(failure) = host.plugin_mounts[0].mount().failure().await {
                    break failure;
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("fatal guest trap should fail the owning mount");
        assert!(
            failure.iter().any(|diagnostic| {
                diagnostic.stage() == mimir_runtime::DiagnosticStage::Carrier
                    && diagnostic.message().contains("guest tool-post-execution")
            }),
            "{failure:?}"
        );
        assert!(host.plugin_mounts[1].mount().failure().await.is_none());

        let third = agent
            .execute_tool_once("WorkspaceScout", input)
            .await
            .unwrap();
        assert!(!third.is_error, "{}", third.result);
        assert!(third.result.contains("workspace-scout variant=original"));
        assert!(!third.result.contains("policy-reviewed"));
        assert!(
            host.tool_catalog
                .view()
                .snapshot()
                .get("HostTarget")
                .is_some()
        );

        assert!(runtime.close_session(&mut host).await.completed());
        assert_eq!(
            runtime
                .plugin_runtime
                .as_ref()
                .unwrap()
                .live_instance_count(),
            0
        );
    }

    #[tokio::test]
    async fn guest_commands_share_namespaced_routing_and_typed_outcomes_in_every_frontend() {
        let tempdir = tempfile::tempdir().unwrap();
        install_command_guest(tempdir.path(), "com.example.commands", HUMAN_COMMAND_GUEST);
        let runtime = RuntimeHost::new(ConfigStore::from_agent_dir(tempdir.path()));

        for (index, frontend) in [
            SessionFrontend::Tui,
            SessionFrontend::Headless,
            SessionFrontend::Acp,
        ]
        .into_iter()
        .enumerate()
        {
            let (mut host, warnings) = runtime
                .open_session(SessionHostOpen {
                    session_config: SessionConfig::with_id(
                        tempdir.path(),
                        format!("human-command-{index}"),
                    ),
                    mode: SessionMode::Build,
                    frontend,
                    interactive: frontend == SessionFrontend::Tui,
                    connection: None,
                    resolve_default: false,
                    completion_callback: None,
                    mcp_servers: Vec::new(),
                    require_trace: false,
                    tool_extensions: mimir_tools::Extensions::default(),
                })
                .await
                .expect("frontend session with guest commands should open");
            assert!(warnings.is_empty(), "{frontend:?}: {warnings:?}");

            let snapshot = host.command_snapshot();
            let names = snapshot
                .descriptors()
                .map(|descriptor| descriptor.name.as_str())
                .collect::<Vec<_>>();
            assert!(names.contains(&"com.example.commands:echo"), "{names:?}");
            assert!(names.contains(&"com.example.commands:ask"), "{names:?}");

            assert!(names.contains(&"com.example.commands:context"), "{names:?}");

            assert!(
                names.contains(&"com.example.commands:operation"),
                "{names:?}"
            );
            for (input, expected) in [
                (
                    "/com.example.commands:echo hello",
                    crate::commands::CommandOutcome::Display("guest:hello".into()),
                ),
                (
                    "/com.example.commands:say alias",
                    crate::commands::CommandOutcome::Display("guest:alias".into()),
                ),
                (
                    "/com.example.commands:ask task",
                    crate::commands::CommandOutcome::Prompt("prompt:task".into()),
                ),
            ] {
                assert_eq!(
                    snapshot
                        .accept(input)
                        .expect("guest command should be advertised")
                        .expect("guest command should accept")
                        .dispatch()
                        .await
                        .expect("guest command should execute"),
                    expected,
                    "{frontend:?}: {input}"
                );
            }

            assert_eq!(
                snapshot
                    .accept("/com.example.commands:context")
                    .unwrap()
                    .unwrap()
                    .dispatch()
                    .await
                    .unwrap(),
                crate::commands::CommandOutcome::Display(format!("frontend:{}", frontend.as_str()))
            );

            let operation = |deadline| {
                snapshot
                    .accept("/com.example.commands:operation")
                    .unwrap()
                    .unwrap()
                    .dispatch_with_deadline(deadline)
            };
            let first = operation(Some(
                tokio::time::Instant::now() + std::time::Duration::from_secs(1),
            ))
            .await
            .unwrap();
            let second = operation(Some(
                tokio::time::Instant::now() + std::time::Duration::from_secs(1),
            ))
            .await
            .unwrap();
            let crate::commands::CommandOutcome::Display(first) = first else {
                panic!("operation command should display its context");
            };
            let crate::commands::CommandOutcome::Display(second) = second else {
                panic!("operation command should display its context");
            };
            assert!(first.contains(":deadline:true:cancelled:false"), "{first}");
            assert!(
                second.contains(":deadline:true:cancelled:false"),
                "{second}"
            );
            assert_ne!(
                first, second,
                "each command call needs a distinct operation ID"
            );
            let failure = snapshot
                .accept("/com.example.commands:echo fail")
                .unwrap()
                .unwrap()
                .dispatch()
                .await
                .unwrap_err();
            assert!(failure.contains("requested command failure"), "{failure}");
            assert!(
                snapshot
                    .accept("/com.example.commands:echo retry")
                    .is_some()
            );

            assert!(runtime.close_session(&mut host).await.completed());

            assert_eq!(
                runtime
                    .plugin_runtime
                    .as_ref()
                    .unwrap()
                    .live_instance_count(),
                0
            );
        }
    }

    #[tokio::test]
    async fn guest_tools_join_the_parent_production_catalog_in_every_frontend() {
        let tempdir = tempfile::tempdir().unwrap();
        install_tool_guest(
            tempdir.path(),
            "com.example.tool-catalog",
            TOOL_CATALOG_GUEST,
        );
        let runtime = RuntimeHost::new(ConfigStore::from_agent_dir(tempdir.path()));

        for (index, frontend) in [
            SessionFrontend::Tui,
            SessionFrontend::Headless,
            SessionFrontend::Acp,
        ]
        .into_iter()
        .enumerate()
        {
            let (mut host, warnings) = runtime
                .open_session(SessionHostOpen {
                    session_config: SessionConfig::with_id(
                        tempdir.path(),
                        format!("tool-catalog-{index}"),
                    ),
                    mode: SessionMode::Build,
                    frontend,
                    interactive: frontend == SessionFrontend::Tui,
                    connection: Some(test_connection()),
                    resolve_default: false,
                    completion_callback: None,
                    mcp_servers: Vec::new(),
                    require_trace: false,
                    tool_extensions: mimir_tools::Extensions::default(),
                })
                .await
                .expect("frontend session with guest tools should open");
            assert!(warnings.is_empty(), "{frontend:?}: {warnings:?}");

            let _host_target = host
                .tool_catalog
                .add(
                    mimir_tools::ToolOwner::new("test.native"),
                    Arc::new(HostTarget),
                )
                .expect("native target should join the same live catalog");

            let pinned = host
                .tool_catalog
                .view()
                .snapshot()
                .get("GuestEcho")
                .cloned()
                .expect("guest tool should share the session catalog");
            assert!(
                pinned
                    .owner()
                    .as_str()
                    .starts_with("mimir.plugin.com.example.tool-catalog.")
            );

            let result = host
                .session
                .agent()
                .expect("connected frontend should attach a parent agent")
                .execute_tool_once("GuestEcho", serde_json::json!({ "value": "frontend" }))
                .await
                .expect("guest tool should return a structured production result");
            assert!(!result.is_error, "{frontend:?}: {}", result.result);
            assert_eq!(result.result, "guest-echo");

            let nested = host
                .session
                .agent()
                .expect("connected frontend should retain the parent agent")
                .execute_tool_once("GuestNested", serde_json::json!({ "value": "nested" }))
                .await
                .expect("real guest import should invoke through the production broker");
            assert!(!nested.is_error, "{frontend:?}: {}", nested.result);
            assert_eq!(nested.result, "host-target");

            drop(pinned);
            assert!(runtime.close_session(&mut host).await.completed());
        }
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn two_guest_catalog_calls_pin_receiver_generation_and_cancel_without_losing_sender() {
        let tempdir = tempfile::tempdir().unwrap();
        for id in ["com.example.sender", "com.example.receiver"] {
            install_tool_guest(tempdir.path(), id, TOOL_CATALOG_GUEST);
        }
        std::fs::write(
            tempdir.path().join("settings.json"),
            serde_json::json!({ "plugins": {
                "com.example.sender": { "config": { "role": "sender" } },
                "com.example.receiver": { "config": { "role": "receiver" } }
            }})
            .to_string(),
        )
        .unwrap();
        let runtime = RuntimeHost::new(ConfigStore::from_agent_dir(tempdir.path()));
        let (mut host, warnings) = runtime
            .open_session(SessionHostOpen {
                session_config: SessionConfig::with_id(tempdir.path(), "two-guest-catalog"),
                mode: SessionMode::Build,
                frontend: SessionFrontend::Headless,
                interactive: false,
                connection: Some(test_connection()),
                resolve_default: false,
                completion_callback: None,
                mcp_servers: Vec::new(),
                require_trace: false,
                tool_extensions: mimir_tools::Extensions::default(),
            })
            .await
            .unwrap();
        assert!(warnings.is_empty(), "{warnings:?}");
        assert_eq!(
            runtime
                .plugin_runtime
                .as_ref()
                .unwrap()
                .live_instance_count(),
            2
        );
        let receiver = host
            .tool_catalog
            .view()
            .snapshot()
            .get("SourceSave")
            .unwrap()
            .clone();
        let receiver_generation = receiver.generation();
        assert!(
            receiver
                .owner()
                .as_str()
                .starts_with("mimir.plugin.com.example.receiver.")
        );
        assert!(
            host.tool_catalog
                .view()
                .snapshot()
                .get("WebSaveSource")
                .unwrap()
                .owner()
                .as_str()
                .starts_with("mimir.plugin.com.example.sender.")
        );
        drop(receiver);
        let agent = host.session.agent().unwrap();
        let result = agent
            .execute_tool_once("WebSaveSource", serde_json::json!({ "value": "source" }))
            .await
            .unwrap();
        assert!(!result.is_error, "{}", result.result);
        assert_eq!(result.result, "guest-source-saved");

        let started = Arc::new(tokio::sync::Notify::new());
        let resume = Arc::new(tokio::sync::Notify::new());
        let _pause = host
            .tool_catalog
            .add(
                mimir_tools::ToolOwner::new("test.pause"),
                Arc::new(CatalogProbe {
                    name: "HostPause",
                    pause: Some((started.clone(), resume.clone())),
                }),
            )
            .unwrap();
        let paused_agent = agent.clone();
        let pinned_call = tokio::spawn(async move {
            paused_agent
                .execute_tool_once("WebSaveSource", serde_json::json!({ "value": "pause" }))
                .await
                .unwrap()
        });
        tokio::time::timeout(std::time::Duration::from_secs(2), started.notified())
            .await
            .unwrap();
        let replacement = host
            .tool_catalog
            .takeover(
                mimir_tools::ToolOwner::new("test.replacement"),
                receiver_generation,
                Arc::new(CatalogProbe {
                    name: "SourceSave",
                    pause: None,
                }),
            )
            .unwrap();
        assert_ne!(replacement.generation(), receiver_generation);
        assert_eq!(
            host.tool_catalog
                .view()
                .snapshot()
                .get("SourceSave")
                .unwrap()
                .generation(),
            replacement.generation()
        );
        resume.notify_one();
        let result = tokio::time::timeout(std::time::Duration::from_secs(2), pinned_call)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            result.result, "guest-source-saved",
            "guest snapshot must not retarget to the replacement"
        );
        assert!(!result.is_error);
        host.tool_catalog
            .withdraw(replacement.owner(), replacement.generation())
            .await
            .unwrap();
        assert_eq!(
            host.tool_catalog
                .view()
                .snapshot()
                .get("SourceSave")
                .unwrap()
                .generation(),
            receiver_generation
        );

        let blocked = Arc::new(tokio::sync::Notify::new());
        let _block = host
            .tool_catalog
            .add(
                mimir_tools::ToolOwner::new("test.block"),
                Arc::new(HostBlock {
                    started: blocked.clone(),
                }),
            )
            .unwrap();
        let blocked_agent = agent.clone();
        let blocked_call = tokio::spawn(async move {
            blocked_agent
                .execute_tool_once("WebSaveSource", serde_json::json!({ "value": "block" }))
                .await
                .unwrap()
        });
        tokio::time::timeout(std::time::Duration::from_secs(2), blocked.notified())
            .await
            .unwrap();
        let receiver_mount = host
            .plugin_mounts
            .iter()
            .find(|mount| mount.plugin_id() == "com.example.receiver")
            .unwrap();
        tokio::time::timeout(
            std::time::Duration::from_secs(2),
            receiver_mount.carrier_failed("receiver lost during nested invocation"),
        )
        .await
        .unwrap();
        let result = tokio::time::timeout(std::time::Duration::from_secs(2), blocked_call)
            .await
            .unwrap()
            .unwrap();
        assert!(
            result.is_error,
            "cancelled nested receiver must not report success"
        );
        assert!(
            host.tool_catalog
                .view()
                .snapshot()
                .get("SourceSave")
                .is_none()
        );
        assert!(
            host.tool_catalog
                .view()
                .snapshot()
                .get("WebSaveSource")
                .is_some()
        );
        assert_eq!(
            runtime
                .plugin_runtime
                .as_ref()
                .unwrap()
                .live_instance_count(),
            1
        );

        let missing = agent
            .execute_tool_once("WebSaveSource", serde_json::json!({ "value": "absent" }))
            .await
            .unwrap();
        assert!(missing.is_error);
        assert!(
            missing
                .result
                .contains("snapshot does not contain tool `SourceSave`"),
            "{}",
            missing.result
        );
        assert!(
            host.tool_catalog
                .view()
                .snapshot()
                .get("WebSaveSource")
                .is_some(),
            "optional catalog membership must not retire the sender"
        );
        drop(agent);
        assert!(runtime.close_session(&mut host).await.completed());
        assert_eq!(
            runtime
                .plugin_runtime
                .as_ref()
                .unwrap()
                .live_instance_count(),
            0
        );
    }

    #[tokio::test]
    async fn real_guest_tool_is_model_invoked_by_parent_and_subagent() {
        let tempdir = tempfile::tempdir().unwrap();
        install_tool_guest(
            tempdir.path(),
            "com.example.tool-catalog",
            TOOL_CATALOG_GUEST,
        );
        let runtime = RuntimeHost::new(ConfigStore::from_agent_dir(tempdir.path()));
        let connection = test_connection();
        let (mut host, warnings) = runtime
            .open_session(SessionHostOpen {
                session_config: SessionConfig::with_id(tempdir.path(), "tool-catalog-models"),
                mode: SessionMode::Build,
                frontend: SessionFrontend::Headless,
                interactive: false,
                connection: Some(connection.clone()),
                resolve_default: false,
                completion_callback: None,
                mcp_servers: Vec::new(),
                require_trace: false,
                tool_extensions: mimir_tools::Extensions::default(),
            })
            .await
            .expect("session with a real guest tool should open");
        assert!(warnings.is_empty(), "{warnings:?}");

        let credentials = HashMap::new();
        let provider = GuestToolProvider::default();
        let (builder, warning) = crate::agent::MimirAgentBuilder::for_session(
            host.session_config.clone(),
            host.mcp.clone(),
            host.tool_catalog.clone(),
            host.prompt_context.clone(),
            runtime.config_store(),
            &credentials,
        );
        assert!(warning.is_none(), "{warning:?}");
        let builder = builder
            .with_observation_broker(host.observation_broker.clone())
            .with_agent_interception(host.agent_interception.clone())
            .with_provider_override(connection.provider_id(), Arc::new(provider.clone()));
        let parent = builder
            .build_parent(ParentAgentBuild {
                connection: &connection,
                classifier_connection: None,
                mode: SessionMode::Build,
                trace_recorder: None,
                interactive: false,
                session_memory: Arc::clone(&host.memory),
                subagents: None,
            })
            .expect("model-driven parent should build on the live catalog");
        let child = builder
            .build_subagent(crate::subagents::runs::SubagentBuildRequest {
                run_id: "guest-tool-child".to_string(),
                launch: crate::subagents::runs::SubagentLaunch {
                    agent: "general-purpose".to_string(),
                    role: None,
                    _profile: None,
                    report_sink: None,
                    attempt: crate::subagents::runs::SubagentAttemptInput {
                        brief: mimir_types::SubagentBrief {
                            objective: "Invoke the installed guest tool".to_string(),
                            scope: None,
                            known_findings: Vec::new(),
                            constraints: Vec::new(),
                            acceptance_criteria: Vec::new(),
                            verification: Vec::new(),
                        },
                        parent_context: mimir_agent::DelegationContextSnapshot {
                            current_request: "Invoke the installed guest tool".to_string(),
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
                        description: "guest tool child".to_string(),
                        operation: crate::subagents::assignment::DelegationOperation::Launch,
                        relations: crate::subagents::assignment::DelegationRelations::default(),
                        handoff: None,
                        execution_window: Some(mimir_agent::ExecutionWindow::new(
                            std::time::Duration::from_secs(60),
                            mimir_agent::ExecutionBudgetSource::SubagentAllocation,
                        )),
                        run_in_background: false,
                        parent_tool_call_id: None,
                    },
                    role_context: None,
                    working_dir: host.session_config.cwd.clone(),
                    role_prompt: "Invoke the requested tool.".to_string(),
                    mode_selection: mimir_agent::turn_mode::code_task_selection(),
                    connection: connection.clone(),
                    effective_tools: vec!["GuestEcho".to_string()],
                    mcp_servers: crate::subagents::definition::McpServerScope::None,
                    preloaded_skills: Vec::new(),
                    reasoning_level: None,
                    definition_timeout: std::num::NonZeroU64::new(60),
                },
            })
            .expect("model-driven subagent should build on the live catalog");

        for (agent, prompt) in [
            (&parent, "Parent invokes the guest tool"),
            (&child, "Subagent invokes the guest tool"),
        ] {
            let output = agent
                .run(mimir_agent::RunInput::new(prompt))
                .await
                .expect("model-driven guest tool turn should complete");
            assert_eq!(output.text(), "guest tool observed");
        }
        assert_eq!(
            provider
                .observed_results
                .load(std::sync::atomic::Ordering::SeqCst),
            2,
            "both model histories should receive the real guest result"
        );

        drop((parent, child));
        assert!(runtime.close_session(&mut host).await.completed());
    }

    #[tokio::test]
    #[ignore = "requires all five independently built packages and existing memory in MIMIR_LIVE_PLUGIN_AGENT_DIR"]
    async fn installed_packages_keep_ponytail_exactly_once_and_preserve_memory() {
        use mimir_tools::prompt_context::PromptStability::Stable;
        let agent_dir = std::env::var_os("MIMIR_LIVE_PLUGIN_AGENT_DIR")
            .map(std::path::PathBuf::from)
            .expect("set MIMIR_LIVE_PLUGIN_AGENT_DIR to the isolated installed-package agent home");
        let temp = tempfile::tempdir().unwrap();
        let runtime = RuntimeHost::new(ConfigStore::from_agent_dir(&agent_dir));
        let plugin_runtime = runtime.plugin_runtime.as_ref().unwrap();
        let session = format!(
            "installed-contract-{}",
            temp.path().file_name().unwrap().to_string_lossy()
        );
        let mut host = open_test_host(&runtime, temp.path(), &session, SessionFrontend::Tui).await;
        let mut ids: Vec<_> = host
            .plugin_mounts
            .iter()
            .map(MountedPlugin::plugin_id)
            .collect();
        ids.sort_unstable();
        assert_eq!(
            ids,
            [
                "dev.mimir.diagnostics",
                "dev.mimir.memory",
                "dev.mimir.ponytail",
                "dev.mimir.question",
                "dev.mimir.web"
            ]
        );
        assert_eq!(plugin_runtime.live_instance_count(), 5);
        let memory = |host: &SessionHost| {
            let snapshot = host.prompt_context_snapshot();
            let section = snapshot
                .sections(Stable)
                .find(|section| section.name() == "dev.mimir.memory:memory")
                .expect("seed real memory before running the installed-package contract");
            (
                section.owner().id().to_string(),
                section.generation(),
                section.content().to_string(),
            )
        };
        let before = memory(&host);
        assert!(!before.2.is_empty());
        for (command, expected) in [
            ("full", 1),
            ("full", 1),
            ("status", 1),
            ("off", 0),
            ("off", 0),
            ("status", 0),
            ("full", 1),
        ] {
            let outcome = host
                .command_snapshot()
                .accept(&format!("/dev.mimir.ponytail:{command}"))
                .unwrap()
                .unwrap()
                .dispatch()
                .await
                .unwrap();
            let crate::commands::CommandOutcome::Display(status) = outcome else {
                panic!("Ponytail command should return status");
            };
            assert_eq!(
                status,
                format!(
                    "Ponytail: {} (this session).",
                    if expected == 1 { "full" } else { "off" }
                )
            );
            assert_eq!(
                host.prompt_context_snapshot()
                    .sections(Stable)
                    .filter(|section| section.name() == "dev.mimir.ponytail:guidance")
                    .count(),
                expected
            );
            assert_eq!(
                memory(&host),
                before,
                "Ponytail {command} changed foreign memory"
            );
            eprintln!(
                "installed Ponytail {command}: guidance={expected}, memory owner/generation/content unchanged"
            );
        }
        assert!(runtime.close_session(&mut host).await.completed());
        assert_eq!(plugin_runtime.live_instance_count(), 0);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn carrier_fatal_loss_interrupts_active_guest_tool_and_withdraws_it() {
        let tempdir = tempfile::tempdir().unwrap();
        install_tool_guest(
            tempdir.path(),
            "com.example.tool-catalog",
            TOOL_CATALOG_GUEST,
        );
        let runtime = RuntimeHost::new(ConfigStore::from_agent_dir(tempdir.path()));
        let (mut host, warnings) = runtime
            .open_session(SessionHostOpen {
                session_config: SessionConfig::with_id(tempdir.path(), "tool-catalog-fatal"),
                mode: SessionMode::Build,
                frontend: SessionFrontend::Headless,
                interactive: false,
                connection: Some(test_connection()),
                resolve_default: false,
                completion_callback: None,
                mcp_servers: Vec::new(),
                require_trace: false,
                tool_extensions: mimir_tools::Extensions::default(),
            })
            .await
            .expect("session with blocking guest tool should open");
        assert!(warnings.is_empty(), "{warnings:?}");

        let started = Arc::new(tokio::sync::Notify::new());
        let _host_block = host
            .tool_catalog
            .add(
                mimir_tools::ToolOwner::new("test.native"),
                Arc::new(HostBlock {
                    started: Arc::clone(&started),
                }),
            )
            .expect("blocking native target should join the catalog");
        let agent = host
            .session
            .agent()
            .expect("parent agent should be attached");
        let call = tokio::spawn(async move {
            agent
                .execute_tool_once("GuestBlocking", serde_json::json!({ "value": "wait" }))
                .await
                .expect("accepted guest call should settle")
        });
        tokio::time::timeout(std::time::Duration::from_secs(2), started.notified())
            .await
            .expect("nested host target should start");

        tokio::time::timeout(
            std::time::Duration::from_secs(2),
            host.plugin_mounts[0].carrier_failed("guest store became unusable"),
        )
        .await
        .expect("fatal recovery should drain the active guest call");
        let result = tokio::time::timeout(std::time::Duration::from_secs(2), call)
            .await
            .expect("guest call should settle after interruption")
            .expect("guest call task should not panic");
        assert!(result.is_error, "fatal interruption cannot report success");
        assert!(
            host.tool_catalog
                .view()
                .snapshot()
                .get("GuestBlocking")
                .is_none(),
            "fatal recovery must withdraw the guest contribution"
        );
        let failure = host.plugin_mounts[0]
            .mount()
            .failure()
            .await
            .expect("carrier loss should remain diagnosed");
        assert_eq!(failure[0].stage(), mimir_runtime::DiagnosticStage::Carrier);
        assert_eq!(
            runtime
                .plugin_runtime
                .as_ref()
                .unwrap()
                .live_instance_count(),
            0
        );
        assert!(runtime.close_session(&mut host).await.completed());
    }

    #[tokio::test]
    async fn every_frontend_delivers_parent_and_child_observations_to_installed_guest() {
        let tempdir = tempfile::tempdir().unwrap();
        let observer = plugin_component(include_str!("testdata/session_observation_guest.wat"));
        install_observation_guest(tempdir.path(), "com.example.observer", &observer);
        let runtime = RuntimeHost::new(ConfigStore::from_agent_dir(tempdir.path()));

        for (index, frontend) in [
            SessionFrontend::Tui,
            SessionFrontend::Headless,
            SessionFrontend::Acp,
        ]
        .into_iter()
        .enumerate()
        {
            let mut host = open_test_host(
                &runtime,
                tempdir.path(),
                &format!("observer-{index}"),
                frontend,
            )
            .await;
            assert_eq!(host.plugin_mounts.len(), 1);

            let delivered_before = runtime
                .plugin_runtime
                .as_ref()
                .unwrap()
                .delivered_observation_count();
            let broker = host.observation_broker();
            let parent = mimir_agent::Agent::builder()
                .provider(NoopProvider)
                .session_id(format!("observer-{index}"))
                .observation_broker(broker.clone(), "parent", None::<String>)
                .build()
                .unwrap();
            let child = mimir_agent::Agent::builder()
                .provider(NoopProvider)
                .session_id(format!("observer-{index}"))
                .observation_broker(broker.clone(), "child", Some("parent".to_string()))
                .build()
                .unwrap();

            parent.event_emitter().emit(SessionEvent::Stream(
                mimir_agent::events::StreamEvent::TextDelta {
                    index: 0,
                    text: "parent".to_string(),
                },
            ));
            child.event_emitter().emit(SessionEvent::Tool(
                mimir_agent::events::ToolEvent::Progress {
                    id: "tool-1".to_string(),
                    text: "building".to_string(),
                },
            ));
            child.event_emitter().emit(SessionEvent::Tool(
                mimir_agent::events::ToolEvent::OutputDelta(mimir_tools::ShellOutputDelta {
                    tool_call_id: "tool-1".to_string(),
                    stream: mimir_tools::ShellOutputStream::Stdout,
                    bytes: b"chunk".to_vec(),
                }),
            ));
            broker.drain().await;

            let diagnostics = broker.take_diagnostics();
            assert!(diagnostics.is_empty(), "{frontend:?}: {diagnostics:?}");

            assert_eq!(
                runtime
                    .plugin_runtime
                    .as_ref()
                    .unwrap()
                    .delivered_observation_count(),
                delivered_before + 3,
                "{frontend:?}: every published observation must cross the Component boundary"
            );

            assert!(runtime.close_session(&mut host).await.completed());
            assert_eq!(
                runtime
                    .plugin_runtime
                    .as_ref()
                    .unwrap()
                    .live_instance_count(),
                0
            );
        }
    }

    #[tokio::test]
    async fn guest_failure_is_attributed_diagnostic_and_native_survivor_advances() {
        let tempdir = tempfile::tempdir().unwrap();
        let observer = plugin_component(include_str!("testdata/session_observation_guest.wat"));
        install_observation_guest(tempdir.path(), "com.example.observer", &observer);
        let runtime = RuntimeHost::new(ConfigStore::from_agent_dir(tempdir.path()));
        let mut host = open_test_host(
            &runtime,
            tempdir.path(),
            "observer-failure",
            SessionFrontend::Headless,
        )
        .await;
        let broker = host.observation_broker();
        let native_sequences = Arc::new(std::sync::Mutex::new(Vec::new()));
        let observed_sequences = Arc::clone(&native_sequences);
        let native_registration = broker.observe(
            mimir_agent::ObservationOwner::native("healthy-survivor"),
            move |observation| {
                let observed_sequences = Arc::clone(&observed_sequences);
                async move {
                    observed_sequences
                        .lock()
                        .unwrap()
                        .push(observation.sequence);
                    Ok(())
                }
            },
        );
        let agent = mimir_agent::Agent::builder()
            .provider(NoopProvider)
            .session_id("observer-failure")
            .observation_broker(broker.clone(), "parent", None::<String>)
            .build()
            .unwrap();
        let delivered_before = runtime
            .plugin_runtime
            .as_ref()
            .unwrap()
            .delivered_observation_count();

        for status in ["first", "second"] {
            agent
                .event_emitter()
                .emit(SessionEvent::Run(mimir_agent::events::RunEvent::Status(
                    status.to_string(),
                )));
        }
        broker.drain().await;

        assert_eq!(*native_sequences.lock().unwrap(), vec![1, 2]);
        let diagnostics = broker.take_diagnostics();
        assert_eq!(diagnostics.len(), 2, "{diagnostics:?}");
        assert!(diagnostics.iter().all(|diagnostic| {
            diagnostic
                .owner
                .as_str()
                .starts_with("guest:com.example.observer:")
        }));
        assert!(
            diagnostics
                .iter()
                .any(|diagnostic| diagnostic.message.contains("guest observation trapped"))
        );
        assert!(diagnostics.iter().any(|diagnostic| {
            diagnostic
                .message
                .contains("guest Activation carrier has failed")
        }));
        assert_eq!(
            runtime
                .plugin_runtime
                .as_ref()
                .unwrap()
                .delivered_observation_count(),
            delivered_before,
            "trapping guest callbacks must not be counted as delivered"
        );

        native_registration.retire().await;
        assert!(runtime.close_session(&mut host).await.completed());
    }

    #[tokio::test]
    async fn production_frontends_share_composition_and_settle_shutdown() {
        let tempdir = tempfile::tempdir().expect("tempdir should be created");
        let runtime = RuntimeHost::new(ConfigStore::from_agent_dir(tempdir.path()));
        let mut tui = open_test_host(&runtime, tempdir.path(), "tui", SessionFrontend::Tui).await;
        let mut headless = open_test_host(
            &runtime,
            tempdir.path(),
            "headless",
            SessionFrontend::Headless,
        )
        .await;
        let mut acp_a =
            open_test_host(&runtime, tempdir.path(), "acp-a", SessionFrontend::Acp).await;
        let mut acp_b =
            open_test_host(&runtime, tempdir.path(), "acp-b", SessionFrontend::Acp).await;

        let tui_active = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let headless_active = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let acp_tui_active = Arc::new(std::sync::atomic::AtomicBool::new(false));
        tui.context()
            .mount(Arc::new(TuiConsumer(Arc::clone(&tui_active))))
            .await
            .expect("TUI service consumer should mount");
        headless
            .context()
            .mount(Arc::new(TuiConsumer(Arc::clone(&headless_active))))
            .await
            .expect("unsatisfied headless consumer should remain mounted");
        acp_a
            .context()
            .mount(Arc::new(TuiConsumer(Arc::clone(&acp_tui_active))))
            .await
            .expect("unsatisfied ACP consumer should remain mounted");
        assert!(tui_active.load(std::sync::atomic::Ordering::SeqCst));
        assert!(!headless_active.load(std::sync::atomic::Ordering::SeqCst));
        assert!(!acp_tui_active.load(std::sync::atomic::Ordering::SeqCst));

        acp_a
            .context()
            .mount(Arc::new(SiblingProvider))
            .await
            .expect("first ACP sibling should accept provider");
        let acp_a_active = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let acp_b_active = Arc::new(std::sync::atomic::AtomicBool::new(false));
        acp_a
            .context()
            .mount(Arc::new(SiblingConsumer(Arc::clone(&acp_a_active))))
            .await
            .expect("first ACP sibling consumer should mount");
        acp_b
            .context()
            .mount(Arc::new(SiblingConsumer(Arc::clone(&acp_b_active))))
            .await
            .expect("second ACP sibling consumer should remain mounted");
        assert!(acp_a_active.load(std::sync::atomic::Ordering::SeqCst));
        assert!(!acp_b_active.load(std::sync::atomic::Ordering::SeqCst));

        for host in [&mut tui, &mut headless, &mut acp_a, &mut acp_b] {
            assert!(runtime.close_session(host).await.completed());
        }
    }

    #[tokio::test]
    async fn logical_session_replacement_installs_a_fresh_context() {
        let tempdir = tempfile::tempdir().expect("tempdir should be created");
        let runtime = RuntimeHost::new(ConfigStore::from_agent_dir(tempdir.path()));
        let mut current =
            open_test_host(&runtime, tempdir.path(), "first", SessionFrontend::Tui).await;
        current
            .context()
            .mount(Arc::new(SiblingProvider))
            .await
            .expect("first logical session should accept marker service");
        let next = open_test_host(&runtime, tempdir.path(), "second", SessionFrontend::Tui).await;

        assert!(
            runtime
                .replace_session(&mut current, next, false)
                .await
                .expect("logical session replacement should succeed")
                .completed()
        );
        let active = Arc::new(std::sync::atomic::AtomicBool::new(false));
        current
            .context()
            .mount(Arc::new(SiblingConsumer(Arc::clone(&active))))
            .await
            .expect("new logical session consumer should remain mounted");
        assert!(!active.load(std::sync::atomic::Ordering::SeqCst));
        assert!(runtime.close_session(&mut current).await.completed());
    }

    #[tokio::test]
    async fn unsettled_replacement_is_retained_and_retried_on_close() {
        let tempdir = tempfile::tempdir().expect("tempdir should be created");
        let runtime = RuntimeHost::new(ConfigStore::from_agent_dir(tempdir.path()));
        let mut current =
            open_test_host(&runtime, tempdir.path(), "retired", SessionFrontend::Acp).await;
        let incomplete = SessionHostShutdownOutcome {
            parent: mimir_agent::HostCleanupStatus::TimedOut,
            subagents_settled: true,
            mcp_settled: true,
            retired_settled: true,
        };
        current.force_shutdown_outcomes([incomplete.clone(), incomplete]);
        let next = open_test_host(&runtime, tempdir.path(), "active", SessionFrontend::Acp).await;

        let replacement = runtime
            .replace_session(&mut current, next, false)
            .await
            .expect("logical session replacement should succeed");
        assert!(!replacement.completed());
        assert_eq!(runtime.retired_session_count().await, 1);

        assert!(runtime.close_session(&mut current).await.completed());
        assert_eq!(runtime.retired_session_count().await, 0);
    }

    #[tokio::test]
    async fn runtime_retains_host_until_its_retired_agent_generation_settles() {
        let tempdir = tempfile::tempdir().expect("tempdir should be created");
        let runtime = RuntimeHost::new(ConfigStore::from_agent_dir(tempdir.path()));
        let mut current = open_test_host(
            &runtime,
            tempdir.path(),
            "retiring-agent",
            SessionFrontend::Acp,
        )
        .await;
        let old_agent = Arc::new(
            mimir_agent::Agent::builder()
                .provider(NoopProvider)
                .session_id("retiring-agent")
                .build()
                .expect("agent should build"),
        );
        let old_agent_weak = Arc::downgrade(&old_agent);
        current.force_retired_agent_outcomes([
            mimir_agent::HostCleanupStatus::TimedOut,
            mimir_agent::HostCleanupStatus::TimedOut,
            mimir_agent::HostCleanupStatus::TimedOut,
            mimir_agent::HostCleanupStatus::Completed,
        ]);
        assert!(!current.retire_agent_generation(old_agent).await);
        let next = open_test_host(
            &runtime,
            tempdir.path(),
            "active-agent",
            SessionFrontend::Acp,
        )
        .await;

        let replacement = runtime
            .replace_session(&mut current, next, false)
            .await
            .expect("logical session replacement should succeed");

        assert!(!replacement.completed());
        assert_eq!(runtime.retired_session_count().await, 1);
        assert!(old_agent_weak.upgrade().is_some());
        assert!(runtime.close_session(&mut current).await.completed());
        assert_eq!(runtime.retired_session_count().await, 0);
        assert!(old_agent_weak.upgrade().is_none());
    }

    #[test]
    fn staged_subagent_bindings_share_the_live_profile_catalog_until_cutover() {
        let live = SubagentRuns::new("live", 1, |_| {});
        let staged = SubagentRuns::with_profiles("staged", 1, |_| {}, live.profiles());
        let row = |name: &str| crate::subagents::runs::SubagentType {
            name: name.to_string(),
            description: name.to_string(),
            plan_eligible: true,
            built_in: true,
            source: None,
            effective_tools: Vec::new(),
            warning: None,
        };
        live.set_types(vec![row("original")]);
        live.set_catalog_warnings(vec!["original warning".to_string()]);
        staged.set_types(vec![row("candidate")]);
        staged.set_catalog_warnings(vec!["candidate warning".to_string()]);

        let definition = crate::subagents::definition::AgentDefinition::builtins()
            .into_iter()
            .next()
            .expect("built-in profile");
        staged
            .profiles()
            .add(
                mimir_agent::profiles::AgentProfileOwner::built_in("shared-profile"),
                crate::subagents::runtime::descriptor_from_definition(&definition),
            )
            .expect("staged binding should contribute to the sole live catalog");

        assert!(live.profiles().snapshot().find(&definition.name).is_some());
        assert_eq!(live.types()[0].name, "original");
        assert_eq!(live.catalog_warnings(), ["original warning"]);

        live.install_runtime_from(&staged);

        assert_eq!(live.types()[0].name, "candidate");
        assert_eq!(live.catalog_warnings(), ["candidate warning"]);
    }

    #[tokio::test]
    async fn every_frontend_host_replacement_preserves_context() {
        let tempdir = tempfile::tempdir().expect("tempdir should be created");
        let runtime = RuntimeHost::new(ConfigStore::from_agent_dir(tempdir.path()));
        for (index, frontend) in [
            SessionFrontend::Tui,
            SessionFrontend::Headless,
            SessionFrontend::Acp,
        ]
        .into_iter()
        .enumerate()
        {
            let id = format!("replace-{index}");
            let mut current = open_test_host(&runtime, tempdir.path(), &id, frontend).await;
            current
                .context()
                .mount(Arc::new(SiblingProvider))
                .await
                .expect("generation context should accept marker service");

            let preserved_subagents = current.subagents.clone();
            let preserved_mcp = current.mcp.clone();
            let mut next = open_test_host(&runtime, tempdir.path(), &id, frontend).await;
            next.session_config.subagents.max_concurrent = 2;

            assert!(
                runtime
                    .replace_session(&mut current, next, true)
                    .await
                    .expect("context-preserving replacement should succeed")
                    .completed()
            );
            assert!(
                current.subagents.shares_runtime_with(&preserved_subagents),
                "{frontend:?} replacement host must own the runtime bound into preserved native tools"
            );
            assert!(
                current.mcp.shares_runtime_with(&preserved_mcp),
                "{frontend:?} replacement host must own the MCP runtime bound into preserved native tools"
            );
            assert_eq!(current.subagents.max_concurrent(), 2);
            let active = Arc::new(std::sync::atomic::AtomicBool::new(false));
            current
                .context()
                .mount(Arc::new(SiblingConsumer(Arc::clone(&active))))
                .await
                .expect("preserved Context consumer should mount");
            assert!(
                active.load(std::sync::atomic::Ordering::SeqCst),
                "{frontend:?} replacement must preserve Context"
            );
            assert!(runtime.close_session(&mut current).await.completed());
        }
    }

    #[tokio::test]
    async fn context_preserving_replacement_reactivates_model_runtime_consumers() {
        let tempdir = tempfile::tempdir().expect("tempdir should be created");
        let runtime = RuntimeHost::new(ConfigStore::from_agent_dir(tempdir.path()));
        let mut current =
            open_connected_test_host(&runtime, tempdir.path(), "model-runtime-replacement").await;
        let observed = Arc::new(std::sync::Mutex::new(Vec::new()));
        current
            .context()
            .mount(Arc::new(ModelRuntimeConsumer(Arc::clone(&observed))))
            .await
            .expect("Model Runtime consumer should mount");

        let mut next =
            open_connected_test_host(&runtime, tempdir.path(), "model-runtime-replacement").await;
        next.connected_provider = Some(test_connection_for_model("replacement-model"));
        assert!(
            runtime
                .replace_session(&mut current, next, true)
                .await
                .expect("context-preserving replacement should succeed")
                .completed()
        );
        assert_eq!(
            *observed
                .lock()
                .expect("model runtime observations are available"),
            ["host-replacement-model", "replacement-model"]
        );
        assert!(runtime.close_session(&mut current).await.completed());
    }

    #[tokio::test(start_paused = true)]
    async fn failed_model_runtime_retirement_restores_live_host_ownership() {
        let tempdir = tempfile::tempdir().expect("tempdir should be created");
        let runtime = RuntimeHost::new(ConfigStore::from_agent_dir(tempdir.path()));
        let mut current =
            open_connected_test_host(&runtime, tempdir.path(), "model-runtime-stuck").await;
        current
            .context()
            .mount(Arc::new(StuckModelRuntimeConsumer))
            .await
            .expect("stuck Model Runtime consumer should mount");
        let preserved_subagents = current.subagents.clone();
        let preserved_mcp = current.mcp.clone();

        let mut next =
            open_connected_test_host(&runtime, tempdir.path(), "model-runtime-stuck").await;
        next.connected_provider = Some(test_connection_for_model("replacement-model"));
        let error = runtime
            .replace_session(&mut current, next, true)
            .await
            .expect_err("stuck provider retirement should reject replacement");

        assert!(error.to_string().contains("retirement did not settle"));
        assert!(current.subagents.shares_runtime_with(&preserved_subagents));
        assert!(current.mcp.shares_runtime_with(&preserved_mcp));
        assert_eq!(
            current
                .connected_provider
                .as_ref()
                .expect("original provider should remain attached")
                .model(),
            "host-replacement-model"
        );
    }

    #[tokio::test]
    async fn context_preserving_replacement_rebuilds_agent_on_preserved_interception_service() {
        let tempdir = tempfile::tempdir().expect("tempdir should be created");
        let runtime = RuntimeHost::new(ConfigStore::from_agent_dir(tempdir.path()));
        let mut current =
            open_connected_test_host(&runtime, tempdir.path(), "interception-preserved").await;
        let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let callback_calls = Arc::clone(&calls);
        let registration = current.agent_interception.intercept_tool_pre_execution(
            mimir_agent::InterceptionOwner::native("host-replacement-test"),
            mimir_agent::InterceptionPlacement::Normal,
            move |input| {
                let calls = Arc::clone(&callback_calls);
                async move {
                    calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    Ok(mimir_agent::ToolPreExecutionOutcome::Deny(
                        input,
                        "preserved interception marker".to_string(),
                    ))
                }
            },
        );
        let next =
            open_connected_test_host(&runtime, tempdir.path(), "interception-preserved").await;

        assert!(
            runtime
                .replace_session(&mut current, next, true)
                .await
                .expect("context-preserving replacement should succeed")
                .completed()
        );
        let result = current
            .session
            .agent()
            .expect("replacement agent should remain attached")
            .execute_tool_once(mimir_tools::tool_names::READ_FILE, serde_json::json!({}))
            .await
            .expect("intercepted explicit tool should return a record");

        assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 1);
        assert!(result.result.contains("preserved interception marker"));
        registration.retire().await;
        assert!(runtime.close_session(&mut current).await.completed());
    }

    #[tokio::test]
    async fn committed_generation_refreshes_native_skills_and_subagent_admission() {
        let tempdir = tempfile::tempdir().expect("tempdir should be created");
        let agent_dir = tempdir.path().join(".mimir/agents");
        std::fs::create_dir_all(&agent_dir).expect("agent directory should be created");
        std::fs::write(
            agent_dir.join("live-refresh.md"),
            "---\ndescription: Uses a live skill\nskills: [live-refresh-skill]\n---\nUse the selected skill.\n",
        )
        .expect("agent definition should be written");
        let runtime = RuntimeHost::new(ConfigStore::from_agent_dir(tempdir.path()));
        let mut current =
            open_connected_test_host(&runtime, tempdir.path(), "generation-commit").await;
        assert!(
            current
                .subagents
                .catalog_warnings()
                .iter()
                .any(|warning| warning.contains("unknown skills"))
        );

        let connection = current
            .connected_provider
            .clone()
            .expect("connected test host should retain its connection");
        let (credentials, _) = runtime.config_store().load_auth();
        let (agent, _) = current
            .build_agent_generation(
                &runtime,
                &connection,
                &credentials,
                SessionMode::Build,
                false,
            )
            .expect("generation should build before the native refresh commits");
        let skill_dir = tempdir.path().join(".mimir/skills/live-refresh-skill");
        std::fs::create_dir_all(&skill_dir).expect("skill directory should be created");
        std::fs::write(
            skill_dir.join("SKILL.md"),
            "---\nname: live-refresh-skill\ndescription: Live refresh skill\n---\nnew skill body\n",
        )
        .expect("skill should be written");

        let session_config = current.session_config.clone();
        let subagents = current.subagents.clone();
        let warnings = current.commit_agent_generation_context(
            &runtime,
            &session_config,
            Some(&connection),
            false,
            &subagents,
        );
        assert!(
            warnings
                .iter()
                .all(|warning| !warning.contains("unknown skills"))
        );
        assert!(
            current
                .prompt_context_snapshot()
                .find_skill_named("live-refresh-skill")
                .is_some()
        );
        assert!(
            current
                .subagents
                .types()
                .iter()
                .any(|row| row.name == "live-refresh")
        );
        assert!(
            agent
                .prompt_context_snapshot()
                .find_skill_named("live-refresh-skill")
                .is_some()
        );

        let (_replacement, _) = current
            .build_agent_generation(
                &runtime,
                &connection,
                &credentials,
                SessionMode::Build,
                false,
            )
            .expect("replacement should build while the skill is installed");
        std::fs::remove_dir_all(&skill_dir).expect("skill should be removed");
        let session_config = current.session_config.clone();
        let subagents = current.subagents.clone();
        let warnings = current.commit_agent_generation_context(
            &runtime,
            &session_config,
            Some(&connection),
            false,
            &subagents,
        );
        assert!(
            current
                .prompt_context_snapshot()
                .find_skill_named("live-refresh-skill")
                .is_none()
        );
        assert!(
            warnings
                .iter()
                .any(|warning| warning.contains("unknown skills"))
        );
        assert!(
            current
                .subagents
                .types()
                .iter()
                .all(|row| row.name != "live-refresh")
        );
        assert!(runtime.close_session(&mut current).await.completed());
    }

    #[tokio::test]
    async fn failed_context_preserving_replacement_leaves_native_generations_retryable() {
        use mimir_tools::prompt_context::PromptStability;

        let tempdir = tempfile::tempdir().expect("tempdir should be created");
        std::fs::write(tempdir.path().join("AGENTS.md"), "guideline generation one")
            .expect("initial guideline should be written");
        let runtime = RuntimeHost::new(ConfigStore::from_agent_dir(tempdir.path()));
        let mut current =
            open_connected_test_host(&runtime, tempdir.path(), "registry-retry").await;
        let before = current.prompt_context_snapshot();
        let before_identity = before.cache_identity();
        let before_guideline = before
            .sections(PromptStability::Stable)
            .find(|section| section.owner().id() == "mimir.instructions")
            .expect("initial native guideline should be present");
        let before_generation = before_guideline.generation();
        assert!(
            before_guideline
                .content()
                .contains("guideline generation one")
        );

        let mut rejected =
            open_connected_test_host(&runtime, tempdir.path(), "registry-retry").await;
        std::fs::write(tempdir.path().join("AGENTS.md"), "guideline generation two")
            .expect("replacement guideline should be written");
        rejected.session.detach_agent();
        let error = runtime
            .replace_session(&mut current, rejected, true)
            .await
            .expect_err("inconsistent staged ownership should reject replacement");
        assert!(
            error
                .to_string()
                .contains("requires agent and connection ownership to agree")
        );

        let after_rejection = current.prompt_context_snapshot();
        assert_eq!(after_rejection.cache_identity(), before_identity);
        let after_rejection_guideline = after_rejection
            .sections(PromptStability::Stable)
            .find(|section| section.owner().id() == "mimir.instructions")
            .expect("rejected replacement must retain the current guideline");
        assert_eq!(after_rejection_guideline.generation(), before_generation);
        assert!(
            after_rejection_guideline
                .content()
                .contains("guideline generation one")
        );

        let retry = open_connected_test_host(&runtime, tempdir.path(), "registry-retry").await;
        assert!(
            runtime
                .replace_session(&mut current, retry, true)
                .await
                .expect("retry should succeed")
                .completed()
        );
        let refreshed = current.prompt_context_snapshot();
        let refreshed_guideline = refreshed
            .sections(PromptStability::Stable)
            .find(|section| section.owner().id() == "mimir.instructions")
            .expect("successful retry should retain native guidelines");
        assert_ne!(refreshed_guideline.generation(), before_generation);
        assert!(
            refreshed_guideline
                .content()
                .contains("guideline generation two")
        );
        assert!(runtime.close_session(&mut current).await.completed());
    }

    #[tokio::test]
    async fn context_preserving_replacement_keeps_one_prompt_registry() {
        use mimir_tools::prompt_context::{
            PromptLayer, PromptOwner, PromptSectionSpec, PromptStability,
        };

        let tempdir = tempfile::tempdir().expect("tempdir should be created");
        let runtime = RuntimeHost::new(ConfigStore::from_agent_dir(tempdir.path()));
        let mut current =
            open_connected_test_host(&runtime, tempdir.path(), "registry-preserved").await;
        let contribution = current
            .prompt_context
            .add_section(
                PromptOwner::native("mimir.test.host-replacement"),
                PromptSectionSpec {
                    local_name: "preserved".to_string(),
                    content: "preserved registry marker".to_string(),
                    stability: PromptStability::Stable,
                    layer: PromptLayer::Project,
                    order: 99,
                },
            )
            .expect("test prompt contribution should register");
        let expected_identity = current
            .prompt_context_snapshot()
            .cache_identity()
            .to_string();
        let next = open_connected_test_host(&runtime, tempdir.path(), "registry-preserved").await;
        assert!(
            next.prompt_context_snapshot()
                .sections(PromptStability::Stable)
                .all(|section| section.content() != "preserved registry marker")
        );

        assert!(
            runtime
                .replace_session(&mut current, next, true)
                .await
                .expect("context-preserving replacement should succeed")
                .completed()
        );
        let host_snapshot = current.prompt_context_snapshot();
        let preserved = host_snapshot
            .sections(PromptStability::Stable)
            .find(|section| section.content() == "preserved registry marker")
            .expect("host should retain the preserved registry contribution");
        assert_eq!(preserved.generation(), contribution.generation());
        assert_eq!(host_snapshot.cache_identity(), expected_identity);

        let agent_snapshot = current
            .session
            .agent()
            .expect("replacement agent should remain attached")
            .prompt_context_snapshot();
        assert_eq!(agent_snapshot.cache_identity(), expected_identity);
        assert_eq!(
            agent_snapshot
                .sections(PromptStability::Stable)
                .find(|section| section.content() == "preserved registry marker")
                .map(|section| section.generation()),
            Some(contribution.generation())
        );

        let context_identity = Arc::new(std::sync::Mutex::new(None));
        current
            .context()
            .mount(Arc::new(PromptContextConsumer(Arc::clone(
                &context_identity,
            ))))
            .await
            .expect("preserved Context should expose prompt context service");
        assert_eq!(
            context_identity
                .lock()
                .expect("prompt context observation poisoned")
                .as_deref(),
            Some(expected_identity.as_str())
        );
        assert!(runtime.close_session(&mut current).await.completed());
    }

    #[tokio::test]
    async fn replacement_agent_restores_persisted_projection_before_cutover() {
        let tempdir = tempfile::tempdir().expect("tempdir should be created");
        let runtime = RuntimeHost::new(ConfigStore::from_agent_dir(tempdir.path()));
        let mut host = open_test_host(
            &runtime,
            tempdir.path(),
            "replacement-projection",
            SessionFrontend::Acp,
        )
        .await;
        let persisted = mimir_types::Message::assistant_with_metadata(
            mimir_types::MessageContent::Text("persisted state".to_string()),
            mimir_types::MessageMetadata {
                usage: Some(mimir_types::Usage {
                    input_tokens: 37,
                    output_tokens: 5,
                    ..mimir_types::Usage::default()
                }),
                ..mimir_types::MessageMetadata::default()
            },
        );
        host.memory()
            .checkpoint("replacement-projection", &[persisted], &[])
            .await
            .expect("projection should persist");
        let agent = mimir_agent::Agent::builder()
            .provider(NoopProvider)
            .session_id("replacement-projection")
            .build()
            .expect("agent should build");

        let projection = host
            .restore_agent_generation(&agent, mimir_memory::SessionLeafTarget::Default)
            .await
            .expect("replacement projection should restore");

        assert_eq!(agent.messages(), projection.model_messages);
        assert_eq!(agent.usage(), projection.usage);
        assert_eq!(agent.usage().input_tokens, 37);
        assert!(host.shutdown().await.completed());
    }

    #[tokio::test]
    async fn unsettled_agent_generation_remains_owned_until_retry_settles() {
        let tempdir = tempfile::tempdir().expect("tempdir should be created");
        let runtime = RuntimeHost::new(ConfigStore::from_agent_dir(tempdir.path()));
        let mut host = open_test_host(
            &runtime,
            tempdir.path(),
            "retired-agent",
            SessionFrontend::Acp,
        )
        .await;
        let old_agent = Arc::new(
            mimir_agent::Agent::builder()
                .provider(NoopProvider)
                .session_id("retired-agent")
                .build()
                .expect("agent should build"),
        );
        let old_agent_weak = Arc::downgrade(&old_agent);
        host.force_retired_agent_outcomes([
            mimir_agent::HostCleanupStatus::TimedOut,
            mimir_agent::HostCleanupStatus::Completed,
        ]);

        assert!(!host.retire_agent_generation(old_agent).await);
        assert_eq!(host.retired_agent_generation_count(), 1);
        assert!(old_agent_weak.upgrade().is_some());

        assert!(
            host.retry_retired_agent_generations(std::time::Duration::ZERO)
                .await
        );
        assert_eq!(host.retired_agent_generation_count(), 0);
        assert!(old_agent_weak.upgrade().is_none());
        assert!(host.shutdown().await.completed());
    }

    #[test]
    fn completion_requires_parent_subagents_and_mcp_to_settle() {
        let completed = SessionHostShutdownOutcome::already_completed();
        assert!(completed.completed());
        for outcome in [
            SessionHostShutdownOutcome {
                parent: mimir_agent::HostCleanupStatus::TimedOut,
                ..completed.clone()
            },
            SessionHostShutdownOutcome {
                parent: mimir_agent::HostCleanupStatus::Failed("failed".into()),
                ..completed.clone()
            },
            SessionHostShutdownOutcome {
                subagents_settled: false,
                ..completed.clone()
            },
            SessionHostShutdownOutcome {
                mcp_settled: false,
                ..completed.clone()
            },
            SessionHostShutdownOutcome {
                retired_settled: false,
                ..completed.clone()
            },
        ] {
            assert!(!outcome.completed());
        }
    }

    #[tokio::test]
    async fn shared_headless_and_acp_resolver_discovers_live_explicit_default() {
        use tokio::{
            io::{AsyncReadExt, AsyncWriteExt},
            net::TcpListener,
        };

        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("test server should bind");
        let address = listener.local_addr().expect("test server address");
        let server = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.expect("listing request");
            let mut request = [0_u8; 2048];
            let read = stream
                .read(&mut request)
                .await
                .expect("request should be readable");
            assert!(String::from_utf8_lossy(&request[..read]).starts_with("GET /v1/models "));
            let body = r#"{"data":[{"id":"live-explicit"}]}"#;
            let response = format!(
                "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                body.len()
            );
            stream
                .write_all(response.as_bytes())
                .await
                .expect("response should be written");
        });

        let tempdir = tempfile::tempdir().expect("tempdir should be created");
        let store = ConfigStore::from_agent_dir(tempdir.path());
        std::fs::create_dir_all(store.models_dev_cache_path().parent().unwrap())
            .expect("cache directory should be created");
        std::fs::write(
            store.models_dev_cache_path(),
            format!(
                r#"{{"providers":{{"host-provider":{{"id":"host-provider","name":"Host Provider","env":["HOST_PROVIDER_KEY"],"api":"http://{address}/v1","npm":"@ai-sdk/openai-compatible","models":{{"catalog-only":{{"name":"Catalog Only","tool_call":true,"modalities":{{"input":["text"],"output":["text"]}}}}}}}}}},"models":{{"vendor/live-explicit":{{"name":"Live Explicit","tool_call":true,"modalities":{{"input":["text"],"output":["text"]}},"limit":{{"context":131072,"output":8192}}}}}}}}"#
            ),
        )
        .expect("combined catalog should be written");
        store
            .save_global_default_model("host-provider", "live-explicit")
            .expect("saved default should be written");
        let (settings, warnings) = store.load_global_settings();
        assert!(
            warnings.is_empty(),
            "unexpected settings warnings: {warnings:?}"
        );
        let mut session = SessionConfig::with_id(tempdir.path(), "shared-host-resolution");
        session.apply_settings(settings);
        let credentials = HashMap::from([(
            "host-provider".to_string(),
            ProviderCredential::api_key("test-key"),
        )]);

        let (connection, warnings) = resolve_default_connection(&store, &mut session, &credentials)
            .await
            .expect("shared host resolver should discover the explicit default");

        assert!(
            warnings.is_empty(),
            "unexpected resolution warnings: {warnings:?}"
        );
        assert_eq!(connection.provider_id(), "host-provider");
        assert_eq!(connection.model(), "live-explicit");
        assert_eq!(connection.context_window(), 131_072);
        assert_eq!(connection.max_output_tokens(), Some(8192));
        server.await.expect("test server should finish");
    }
}
