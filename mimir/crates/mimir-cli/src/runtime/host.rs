#[cfg(test)]
use std::collections::VecDeque;
use std::{collections::HashMap, sync::Arc};

use crate::plan::PlanDocument;
use async_trait::async_trait;
use color_eyre::eyre::{Result, eyre};
use mimir_agent::{ExecutionWindow, RunInput, SessionMode, events::SessionEvent};

use mimir_plugin::{FoundationHost, MountedPlugin, PluginRuntime};
use mimir_provider::registry::ProviderCredential;
use mimir_runtime::{
    ActivationScope, Component, ComponentResult, ComponentSpec, Context,
    DiagnosticStage as ContextDiagnosticStage, ServiceKey,
};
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

    pub(crate) async fn open_session(
        &self,
        request: SessionHostOpen,
    ) -> Result<(SessionHost, Vec<String>)> {
        SessionHost::open(self, request, None).await
    }

    /// Rebuilds one agent generation without rescanning its session-fixed plugin plan.
    pub(crate) async fn rebuild_session(
        &self,
        request: SessionHostOpen,
        current: &SessionHost,
    ) -> Result<(SessionHost, Vec<String>)> {
        SessionHost::open(self, request, Some(current.plugin_selection.clone())).await
    }

    /// Installs a composed host as the next logical session and retains the
    /// previous host until its bounded cleanup settles.
    pub(crate) async fn replace_session(
        &self,
        current: &mut SessionHost,
        mut next: SessionHost,
        preserve_context: bool,
    ) -> SessionHostShutdownOutcome {
        let _lifecycle = self.lifecycle.lock().await;
        let previously_retired_settled = self.retry_retired_sessions().await;
        if preserve_context {
            let replacement_context = std::mem::take(&mut next.context);
            next.preserve_context_from(current);
            replacement_context.shutdown().await;
        }
        let mut previous = std::mem::replace(current, next);
        let mut outcome = Self::close_host(&mut previous).await;
        let previous_settled = outcome.host_completed();
        if !previous_settled {
            self.retired_sessions.lock().await.push(previous);
        }
        outcome.retired_settled = previously_retired_settled && previous_settled;
        outcome
    }

    /// Closes a session and retries every predecessor retained by this invocation.
    pub(crate) async fn close_session(&self, host: &mut SessionHost) -> SessionHostShutdownOutcome {
        let _lifecycle = self.lifecycle.lock().await;
        let mut outcome = Self::close_host(host).await;
        outcome.retired_settled = self.retry_retired_sessions().await;
        outcome
    }

    async fn close_host(host: &mut SessionHost) -> SessionHostShutdownOutcome {
        let mut outcome = host.shutdown().await;
        if !outcome.host_completed() {
            outcome = host.shutdown().await;
        }
        outcome
    }

    async fn retry_retired_sessions(&self) -> bool {
        let mut sessions = self.retired_sessions.lock().await;
        let mut retired = std::mem::take(&mut *sessions);
        for mut host in retired.drain(..) {
            if !Self::close_host(&mut host).await.host_completed() {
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

#[derive(Clone, Copy, Debug)]
pub(crate) struct TuiService;

const TUI_SERVICE: ServiceKey<TuiService> = ServiceKey::new("mimir.frontend.tui");

struct TuiAttachment;

#[async_trait]
impl Component for TuiAttachment {
    fn spec(&self) -> ComponentSpec {
        ComponentSpec::new().provide(TUI_SERVICE)
    }

    async fn activate(&self, scope: ActivationScope) -> ComponentResult {
        scope.provide(TUI_SERVICE, TuiService).await?;
        Ok(())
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
        let plugin_id = package.id.clone();
        let mount = match context.mount(Arc::new(component)).await {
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
        warnings.extend(
            foundation
                .take_diagnostics(&plugin_id)
                .into_iter()
                .map(|diagnostic| diagnostic.attributed(frontend)),
        );

        mounted.push(MountedPlugin::new(plugin_id, mount));
    }
    mounted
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

/// Frontend-neutral composition root for one logical session.
///
/// Protocol adapters own ordering and presentation. This host owns the Context,
/// native resources, and agent generations for exactly one logical session.
pub(crate) struct SessionHost {
    pub(crate) session_config: SessionConfig,
    pub(crate) mode: SessionMode,
    pub(crate) connected_provider: Option<Connection>,
    pub(crate) connected_model_supports_thinking: bool,
    pub(crate) trace_recorder: Option<AgentTraceRecorder>,
    pub(crate) memory: Arc<mimir_memory::JsonlSessionStore>,
    pub(crate) session: MimirSession,
    pub(crate) plan_store: PlanStore,
    event_persistence: SessionEventPersistence,
    pub(crate) subagents: SubagentRuns,
    pub(crate) mcp: McpRuntime,
    context: Context,

    plugin_mounts: Vec<MountedPlugin>,
    plugin_selection: PluginSelectionPlan,

    tool_extensions: mimir_tools::Extensions,
    completion_rx: mpsc::UnboundedReceiver<SubagentCompletion>,
    shutdown: bool,

    #[cfg(test)]
    forced_shutdown_outcomes: VecDeque<SessionHostShutdownOutcome>,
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
    /// Resolves configuration and composes a complete parent-agent session.
    pub(crate) async fn open(
        runtime: &RuntimeHost,
        mut request: SessionHostOpen,
        plugin_selection: Option<PluginSelectionPlan>,
    ) -> Result<(Self, Vec<String>)> {
        let config_store = runtime.config_store();
        let (credentials, mut warnings) = config_store.load_auth();

        let open_plugins = plugin_selection.is_none();
        let plugin_selection = plugin_selection.unwrap_or_else(|| {
            let selection = select_plugins(
                config_store,
                &request.session_config.cwd,
                request.session_config.project_trusted,
                request.frontend,
            );
            warnings.extend(selection.diagnostics().iter().cloned());
            selection
        });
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
        let context = Context::new();

        let workspace_identity = request.session_config.cwd.to_string_lossy();
        let foundation = Arc::new(FoundationHost::new(
            config_store.agent_dir().join("plugin-data"),
            request.frontend,
            &request.session_config.id,
            &workspace_identity,
        ));
        if let Err(error) = context.mount(foundation.clone()).await {
            context.shutdown().await;
            mcp.shutdown().await;
            return Err(error.into());
        }
        if request.frontend == SessionFrontend::Tui
            && let Err(error) = context.mount(Arc::new(TuiAttachment)).await
        {
            context.shutdown().await;
            mcp.shutdown().await;
            return Err(error.into());
        }

        let plugin_mounts = if open_plugins {
            mount_selected_plugins(
                runtime,
                &context,
                foundation.as_ref(),
                &plugin_selection,
                request.frontend,
                &mut warnings,
            )
            .await
        } else {
            Vec::new()
        };
        let memory = Arc::new(mimir_memory::JsonlSessionStore::with_cwd(
            request.session_config.dir.clone(),
            &request.session_config.cwd,
        ));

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
                config_store,
                &credentials,
            );
            let builder = builder.with_tool_extensions(request.tool_extensions.clone());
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
        let plan_store = PlanStore::for_cwd(&request.session_config.cwd);
        mcp.start_connecting();

        Ok((
            Self {
                session_config: request.session_config,
                mode: request.mode,
                connected_provider: connection,
                connected_model_supports_thinking,
                trace_recorder,
                memory,
                session,
                plan_store,
                event_persistence: SessionEventPersistence::default(),
                subagents,
                mcp,
                context,

                plugin_mounts,
                plugin_selection,

                tool_extensions: request.tool_extensions,
                completion_rx,
                shutdown: false,

                #[cfg(test)]
                forced_shutdown_outcomes: VecDeque::new(),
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
        Self {
            mode: SessionMode::Build,
            memory: Arc::new(mimir_memory::JsonlSessionStore::with_cwd(
                session_config.dir.clone(),
                &session_config.cwd,
            )),
            plan_store: PlanStore::for_cwd(&session_config.cwd),
            session_config,
            connected_provider: None,
            connected_model_supports_thinking: false,
            trace_recorder: None,
            session: MimirSession::new(),
            event_persistence: SessionEventPersistence::default(),
            subagents,
            mcp: McpRuntime::empty(),
            context: Context::new(),

            plugin_mounts: Vec::new(),
            plugin_selection: PluginSelectionPlan::default(),

            tool_extensions: mimir_tools::Extensions::default(),
            completion_rx,
            shutdown: false,

            forced_shutdown_outcomes: VecDeque::new(),
        }
    }

    pub(crate) fn config(&self) -> &SessionConfig {
        &self.session_config
    }

    pub(crate) fn connection(&self) -> &Connection {
        self.connected_provider
            .as_ref()
            .expect("session host has a connected provider")
    }

    pub(crate) fn trace_recorder(&self) -> Option<&AgentTraceRecorder> {
        self.trace_recorder.as_ref()
    }

    pub(crate) fn context(&self) -> &Context {
        &self.context
    }

    pub(crate) fn plugin_selection(&self) -> &PluginSelectionPlan {
        &self.plugin_selection
    }

    /// Keeps the logical session Context stable while replacing an agent generation.
    pub(crate) fn preserve_context_from(&mut self, previous: &mut Self) {
        self.context = std::mem::take(&mut previous.context);

        self.plugin_mounts = std::mem::take(&mut previous.plugin_mounts);
    }

    pub(crate) fn memory(&self) -> &mimir_memory::JsonlSessionStore {
        self.memory.as_ref()
    }

    pub(crate) fn subagents(&self) -> &SubagentRuns {
        &self.subagents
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
        let mut warnings = Vec::new();
        let classifier_connection = match connection::classifier_connection(
            connection,
            &self.session_config,
            credentials,
        ) {
            Ok(connection) => connection,
            Err(error) => {
                warnings.push(format!("classifier disabled: {error}"));
                None
            }
        };
        let trace_recorder = self.trace_recorder_for_current_session()?;
        let (builder, summary_warning) = agent::MimirAgentBuilder::for_session(
            self.session_config.clone(),
            self.mcp.clone(),
            runtime.config_store(),
            credentials,
        );
        let builder = builder.with_tool_extensions(self.tool_extensions.clone());
        if let Some(warning) = summary_warning {
            warnings.push(warning);
        }
        warnings.extend(crate::subagents::runtime::configure(
            &self.subagents,
            connection,
            &builder,
            credentials,
            interactive,
        ));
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

    /// Applies durable product-level side effects for a runtime event.
    pub(crate) async fn record_event(
        &mut self,
        event: &SessionEvent,
    ) -> Result<Option<PlanDocument>> {
        self.event_persistence
            .apply(
                event,
                self.mode,
                &self.session_config,
                &self.plan_store,
                self.memory.as_ref(),
            )
            .await
    }

    /// Restores the active Mimir runtime state from durable branch projection.
    pub(crate) async fn restore(
        &self,
        target: mimir_memory::SessionLeafTarget,
    ) -> Result<mimir_memory::SessionProjectionSnapshot> {
        let projection = self
            .memory
            .project_session(&self.session_config.id, target)
            .await?;
        let agent = self
            .session
            .agent()
            .ok_or_else(|| eyre!("no Mimir session agent is attached"))?;
        agent.restore_session_projection(&projection);
        Ok((*projection).clone())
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
        self.session.hard_cancel();
        let parent = if let Some(agent) = self.session.agent() {
            agent
                .shutdown_for_host(std::time::Duration::from_secs(5))
                .await
                .cleanup
        } else {
            mimir_agent::HostCleanupStatus::Completed
        };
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
        self.context.shutdown().await;

        self.plugin_mounts.clear();

        let mcp_settled = self.mcp.shutdown().await;
        let outcome = SessionHostShutdownOutcome {
            parent,
            subagents_settled,
            mcp_settled,

            retired_settled: true,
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

    struct TuiConsumer(Arc<std::sync::atomic::AtomicBool>);

    #[async_trait]
    impl Component for TuiConsumer {
        fn spec(&self) -> ComponentSpec {
            ComponentSpec::new().require(TUI_SERVICE)
        }

        async fn activate(&self, scope: ActivationScope) -> ComponentResult {
            let _service = scope.require(TUI_SERVICE).await?;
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

    async fn open_test_host(
        runtime: &RuntimeHost,
        root: &std::path::Path,
        id: &str,
        frontend: SessionFrontend,
    ) -> SessionHost {
        runtime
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
            .expect("test session host should open")
            .0
    }

    fn install_guest(agent_dir: &std::path::Path, id: &str, artifact: &[u8]) {
        let package = agent_dir.join("plugins").join(id);
        std::fs::create_dir_all(&package).unwrap();
        std::fs::write(
            package.join(mimir_plugin::MANIFEST_FILE_NAME),
            format!(
                "manifest_version = 1\nid = {id:?}\nversion = \"1.0.0\"\ncontract = {:?}\nartifact = \"plugin.wasm\"\ncapabilities = []\n",
                mimir_plugin::SUPPORTED_CONTRACT
            ),
        )
        .unwrap();
        std::fs::write(package.join("plugin.wasm"), artifact).unwrap();
    }

    #[tokio::test]
    async fn every_frontend_mounts_selected_guests_and_tears_instances_down() {
        let tempdir = tempfile::tempdir().unwrap();
        let valid = wat::parse_str(
            r#"(component
                (core module $m (func (export "activate")))
                (core instance $i (instantiate $m))
                (func $activate (canon lift (core func $i "activate")))
                (export "activate" (func $activate)))"#,
        )
        .unwrap();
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
            assert_eq!(host.plugin_mounts.len(), 1);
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

        let replacement = runtime.replace_session(&mut current, next, false).await;
        assert!(!replacement.completed());
        assert_eq!(runtime.retired_session_count().await, 1);

        assert!(runtime.close_session(&mut current).await.completed());
        assert_eq!(runtime.retired_session_count().await, 0);
    }

    #[tokio::test]
    async fn every_frontend_replaces_agent_generation_without_replacing_context() {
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
            std::fs::create_dir_all(
                tempdir
                    .path()
                    .join("plugins")
                    .join(format!("com.example.later-{index}")),
            )
            .expect("later plugin directory should be created");
            let (next, warnings) = runtime
                .rebuild_session(
                    SessionHostOpen {
                        session_config: SessionConfig::with_id(tempdir.path(), &id),
                        mode: SessionMode::Build,
                        frontend,
                        interactive: frontend == SessionFrontend::Tui,
                        connection: None,
                        resolve_default: false,
                        completion_callback: None,
                        mcp_servers: Vec::new(),
                        require_trace: false,
                        tool_extensions: mimir_tools::Extensions::default(),
                    },
                    &current,
                )
                .await
                .expect("agent generation should rebuild");
            assert!(warnings.is_empty());
            assert_eq!(next.plugin_selection(), current.plugin_selection());

            assert!(
                runtime
                    .replace_session(&mut current, next, true)
                    .await
                    .completed()
            );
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
