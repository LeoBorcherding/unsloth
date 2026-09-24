mod commands;
pub(crate) use commands::{
    CommandCompletion, FrontendRequest, RequestCompletion, RequestObservation,
    SessionCommandCompletion, lower_session_command, plugin_input,
};
mod extensions;
mod goals;
mod open;
mod plan;
mod plugin;
mod plugin_watch;
mod requests;
pub(crate) use requests::InputDelivery;
mod compression;
mod presentation;
pub(crate) mod updates;
pub(crate) use presentation::SessionPresentation;

#[cfg(test)]
#[path = "controller/native_provider_vcr_tests.rs"]
mod native_provider_vcr_tests;

#[cfg(test)]
#[path = "controller/reload_tests.rs"]
mod reload_tests;

use std::{
    sync::{Arc, Mutex as StdMutex},
    time::Duration,
};

use mimir_agent::{
    RunInput, SessionMode,
    events::{RunEvent, SessionEvent},
};
use tokio::sync::Mutex;
use tokio_util::sync::CancellationToken;

use crate::runtime::{RuntimeHost, SessionHost, SessionHostFollowUp};

use crate::runtime::config::{SessionConfigChange, SessionConfiguration};
use mimir_types::StopReason;

#[derive(Clone, Debug)]
pub(crate) enum SessionUpdate {
    State,
    Started(Arc<RunInput>),
    FollowUpAccepted {
        input: Arc<RunInput>,
        steered: bool,
    },
    Finished(Result<PromptOutcome, PromptError>),
    ShellFinished(Arc<Result<mimir_agent::FinishedTool, String>>),
    CompressionFinished(Result<mimir_agent::HistoryCompressionOutcome, String>),
    Event {
        event: Arc<SessionEvent>,
        kind: crate::session::ActiveStreamKind,
        plan: Option<crate::plan::PlanDocument>,
    },
    Display(String),
    Goal(Option<mimir_types::GoalRecord>),
    ContextWindow(u64),
    WorkersChanged,
    WorkerCompleted(String),
    SubagentCompletion(Arc<mimir_agent::PromptCommandSubagentCompletion>),
    PlanChanged(mimir_memory::SessionPlanLifecycle),
}

#[derive(Clone, Debug)]
pub(crate) enum PromptError {
    InvalidInput(String),
    InvalidState(String),
    NoModel,
    Configuration(super::config::ConfigurationError),
    RunFailed {
        message: String,
        diagnostic: mimir_types::FailureDiagnostic,
    },
    Failed(String),
}

impl PromptError {
    pub(crate) fn failure_diagnostic(&self) -> mimir_types::FailureDiagnostic {
        match self {
            Self::RunFailed { diagnostic, .. } => *diagnostic,
            _ => mimir_types::FailureDiagnostic::Internal,
        }
    }
}

impl From<String> for PromptError {
    fn from(message: String) -> Self {
        Self::Failed(message)
    }
}

impl From<super::config::ConfigurationError> for PromptError {
    fn from(error: super::config::ConfigurationError) -> Self {
        Self::Configuration(error)
    }
}

impl std::fmt::Display for PromptError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoModel => formatter.write_str("No model selected for this session"),
            Self::Configuration(error) => error.fmt(formatter),
            Self::InvalidInput(message)
            | Self::InvalidState(message)
            | Self::RunFailed { message, .. }
            | Self::Failed(message) => formatter.write_str(message),
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct PromptOutcome {
    pub(crate) stop_reason: StopReason,
    pub(crate) interaction: Option<mimir_types::GoalRecord>,
}

impl PromptOutcome {
    fn new(stop_reason: StopReason) -> Self {
        Self {
            stop_reason,
            interaction: None,
        }
    }
}

const CANCEL_DRAIN_TIMEOUT: Duration = Duration::from_secs(5);

#[derive(Default)]
struct ControllerLifecycle {
    retiring: bool,
    configuring: bool,
    active_request: Option<String>,
}

impl ControllerLifecycle {
    fn begin_prompt(&mut self, id: String) -> Result<(), String> {
        if self.retiring {
            return Err(String::from("session is retiring"));
        }
        if self.configuring {
            return Err("extensions are being applied; retry when application finishes".into());
        }
        if self.active_request.is_some() {
            return Err(String::from("a prompt is already active for this session"));
        }
        self.active_request = Some(id);
        Ok(())
    }
    fn ensure_active(&self) -> Result<(), String> {
        if self.retiring {
            Err(String::from("session is retiring"))
        } else {
            Ok(())
        }
    }

    fn check_config(&self) -> Result<bool, String> {
        if self.retiring {
            Err(String::from("session is retiring"))
        } else {
            Ok(self.active_request.is_some())
        }
    }

    fn retire(&mut self) {
        self.retiring = true;
    }

    fn finish_prompt(&mut self) {
        self.active_request = None;
    }
}

pub(crate) struct SessionController {
    runtime: RuntimeHost,
    host: Mutex<Option<SessionHost>>,
    lifecycle: StdMutex<ControllerLifecycle>,
    idle: tokio::sync::Notify,
    host_operation: Mutex<()>,
    cancelled_flush: Mutex<()>,
    prompt_cancel: Arc<StdMutex<CancellationToken>>,
    parent_preempt: StdMutex<CancellationToken>,
    command_lifetime: StdMutex<CancellationToken>,
    request_completions: StdMutex<commands::RequestCompletions>,
    model_observers: StdMutex<Vec<std::sync::Weak<commands::RequestObserverCallback>>>,
    config: StdMutex<crate::runtime::config::SessionConfiguration>,
    config_pending: StdMutex<Option<crate::runtime::config::SessionConfiguration>>,
    capabilities_dirty: std::sync::atomic::AtomicBool,
    memory: mimir_memory::JsonlSessionStore,
    session_id: String,
    cwd: std::path::PathBuf,
    supports_images: std::sync::atomic::AtomicBool,
    context_window: std::sync::atomic::AtomicU64,
    presentation: StdMutex<Arc<SessionPresentation>>,
    stream_control: StdMutex<Option<mimir_agent::AgentStreamControl>>,
    user_requests: StdMutex<Option<mimir_tools::ToolRuntimeState>>,
    commands: crate::commands::HumanCommandRegistry,
    tool_runtime: Arc<mimir_agent::ToolExecutionRuntime>,
    tool_catalog: mimir_tools::ToolCatalog,
    tool_interception: mimir_agent::AgentInterception,
    observation_broker: mimir_agent::SessionObservationBroker,
    pub(crate) tool_extensions: mimir_tools::Extensions,
    pub(crate) mcp: crate::mcp::McpRuntime,
    pub(crate) follow_ups: crate::session::FollowUpQueue,
    notices: crate::runtime::notices::SessionNotices,
    completion_rx: Arc<
        Mutex<tokio::sync::mpsc::UnboundedReceiver<crate::subagents::runs::SubagentCompletion>>,
    >,

    updates: updates::SessionUpdates,
    api_updates: tokio::sync::broadcast::Sender<mimir_plugin::session_control::Event>,
    _api_observations: mimir_agent::ObservationRegistration,

    subagents: StdMutex<crate::subagents::runs::SubagentRuns>,
    plugin_watch: StdMutex<Option<notify::RecommendedWatcher>>,
    /// A `/plugins reload` refused by running work waits for the session to idle.
    reload_deferred: std::sync::atomic::AtomicBool,
}

fn reload_message(outcome: &super::host::ReconcileOutcome) -> String {
    if outcome.changed == 0 && outcome.diagnostics.is_empty() {
        "Plugins are already up to date.".into()
    } else {
        let summary = format!(
            "Plugin reconciliation changed {} mount(s).",
            outcome.changed
        );
        if outcome.diagnostics.is_empty() {
            summary
        } else {
            format!("{summary}\n{}", outcome.diagnostics.join("\n"))
        }
    }
}

impl SessionController {
    pub(crate) fn retained_terminal_snapshots(&self) -> Vec<mimir_tools::RetainedTerminalSnapshot> {
        self.tool_runtime.state().retained_terminal_snapshots(32)
    }

    pub(crate) fn retained_terminal_tail(
        &self,
        launch_id: uuid::Uuid,
    ) -> std::io::Result<Option<String>> {
        self.tool_runtime
            .state()
            .retained_terminal_tail(launch_id, 4096)
    }

    #[cfg(test)]
    pub(crate) fn tool_runtime_for_test(&self) -> mimir_tools::ToolRuntimeState {
        self.tool_runtime.state()
    }

    #[cfg(test)]
    pub(crate) fn host_for_test(&self) -> tokio::sync::MappedMutexGuard<'_, SessionHost> {
        tokio::sync::MutexGuard::map(self.host.try_lock().expect("test host is idle"), |host| {
            host.as_mut().expect("test session is open")
        })
    }

    #[cfg(test)]
    pub(crate) async fn host_for_test_async(
        &self,
    ) -> tokio::sync::MappedMutexGuard<'_, SessionHost> {
        tokio::sync::MutexGuard::map(self.host.lock().await, |host| {
            host.as_mut().expect("test session is open")
        })
    }

    #[cfg(test)]
    pub(crate) fn attach_test_agent(&self, agent: Arc<mimir_agent::Agent>) {
        let mut host = self.host_for_test();
        host.session.attach_agent(agent);
        *self.user_requests.lock().unwrap() =
            host.session.agent().map(|agent| agent.user_request_state());
        self.publish_presentation(&host);
    }

    pub(crate) fn new(
        runtime: RuntimeHost,
        host: SessionHost,
        prompt_cancel: Arc<StdMutex<CancellationToken>>,
    ) -> Self {
        let config = SessionConfiguration::from_host(&host, host.mode);
        let subagents = host.subagents().clone();
        let memory = host.memory().clone();
        let session_id = host.config().id.clone();
        let cwd = host.config().cwd.clone();
        let supports_images = std::sync::atomic::AtomicBool::new(
            host.connected_provider
                .as_ref()
                .is_some_and(crate::llm::connection::Connection::model_supports_image_input),
        );
        let commands = host.commands.clone();
        let tool_extensions = host.tool_extensions.clone();
        let notices = tool_extensions
            .get::<crate::runtime::notices::SessionNotices>()
            .expect("session hosts install their plugin notice queue")
            .as_ref()
            .clone();
        let mcp = host.mcp.clone();
        let completion_rx = host.completion_rx.clone();
        let context_window = std::sync::atomic::AtomicU64::new(
            host.connected_provider
                .as_ref()
                .map_or(0, crate::llm::connection::Connection::context_window),
        );
        let user_requests = Some(host.tool_runtime.state());

        let mut presentation = SessionPresentation::from_host(&host);
        presentation.mode = config.selected.mode;
        let presentation = StdMutex::new(Arc::new(presentation));
        let updates = host.updates.clone();
        let (api_updates, _) = tokio::sync::broadcast::channel(256);
        let api_observations = Self::forward_observations(&host, &api_updates);
        Self {
            runtime,
            tool_runtime: host.tool_runtime.clone(),
            tool_catalog: host.tool_catalog.clone(),
            tool_interception: host.agent_interception.clone(),
            observation_broker: host.observation_broker.clone(),
            host: Mutex::new(Some(host)),
            lifecycle: StdMutex::new(ControllerLifecycle::default()),
            idle: tokio::sync::Notify::new(),
            host_operation: Mutex::new(()),
            cancelled_flush: Mutex::new(()),
            prompt_cancel,
            parent_preempt: StdMutex::new(CancellationToken::new()),
            command_lifetime: StdMutex::new(CancellationToken::new()),
            request_completions: StdMutex::new(commands::RequestCompletions::default()),
            model_observers: StdMutex::new(Vec::new()),
            config_pending: StdMutex::new(None),
            capabilities_dirty: std::sync::atomic::AtomicBool::new(false),
            config: StdMutex::new(config),
            memory,
            session_id,
            cwd,
            supports_images,
            context_window,
            presentation,
            stream_control: StdMutex::new(None),
            user_requests: StdMutex::new(user_requests),
            commands,
            tool_extensions,
            mcp,
            follow_ups: crate::session::FollowUpQueue::default(),
            notices,
            completion_rx,

            updates,
            api_updates,
            _api_observations: api_observations,
            subagents: StdMutex::new(subagents),
            plugin_watch: StdMutex::new(None),
            reload_deferred: std::sync::atomic::AtomicBool::new(false),
        }
    }

    /// Forwards independent tool activity to the frontend stream and every
    /// observation to plugin session subscribers.
    fn forward_observations(
        host: &SessionHost,
        api_updates: &tokio::sync::broadcast::Sender<mimir_plugin::session_control::Event>,
    ) -> mimir_agent::ObservationRegistration {
        let updates = api_updates.clone();
        let frontend_updates = host.updates.clone();
        host.observation_broker().observe(
            mimir_agent::ObservationOwner::native("session-control"),
            move |observation| {
                // Model and worker drivers forward their own events. Independent
                // tool activities enter through the same broker and frontend stream.
                if observation.source.parent_agent_id.is_none()
                    && observation.source.agent_id != observation.source.session_id
                    && matches!(observation.event, SessionEvent::Tool(_))
                {
                    frontend_updates.send((
                        observation
                            .source
                            .command_invocation
                            .as_deref()
                            .map(str::to_owned),
                        SessionUpdate::Event {
                            event: Arc::new(observation.event.clone()),
                            kind: crate::session::ActiveStreamKind::AgentTurn,
                            plan: None,
                        },
                    ));
                }
                if updates.receiver_count() != 0 {
                    match crate::runtime::host::observation::guest_observation(&observation) {
                        Ok(Some(guest)) => {
                            let _ = updates
                                .send(mimir_plugin::session_control::Event::Observation(guest));
                        }
                        Ok(None) => {}
                        Err(error) => return std::future::ready(Err(error)),
                    }
                }
                std::future::ready(Ok(()))
            },
        )
    }

    async fn restore_branch(
        &self,
        projection: &mimir_memory::SessionProjectionSnapshot,
    ) -> Result<(), String> {
        let _boundary = self.host_operation.lock().await;
        {
            let mut locked = self.host.lock().await;
            let host = locked.as_mut().ok_or("session is closed")?;
            host.session_mut()
                .restore_goal_projection(projection.goal.clone());
            self.publish_presentation(host);
        }
        let mut selected = self
            .config
            .lock()
            .expect("session config mutex poisoned")
            .clone();
        selected.restore_projection(projection)?;
        self.update_host(&selected, false, None, false).await?;
        Ok(())
    }

    pub(crate) fn configuration(&self) -> SessionConfiguration {
        self.config_pending
            .lock()
            .expect("session pending config mutex poisoned")
            .clone()
            .unwrap_or_else(|| {
                self.config
                    .lock()
                    .expect("session config mutex poisoned")
                    .clone()
            })
    }

    pub(crate) fn input_context(&self) -> Result<(std::path::PathBuf, bool), String> {
        self.lifecycle
            .lock()
            .expect("session lifecycle mutex poisoned")
            .ensure_active()?;
        Ok((
            self.cwd.clone(),
            self.supports_images
                .load(std::sync::atomic::Ordering::Acquire),
        ))
    }

    pub(crate) fn answer_user_request(
        &self,
        id: &str,
        response: mimir_tools::ask_user::AskUserResponse,
    ) -> bool {
        self.user_requests
            .lock()
            .expect("session question state mutex poisoned")
            .as_ref()
            .is_some_and(|state| state.answer_ask_user(id, response))
    }

    pub(crate) fn context_window(&self) -> u64 {
        self.context_window
            .load(std::sync::atomic::Ordering::Acquire)
    }

    pub(crate) fn is_retiring(&self) -> bool {
        self.lifecycle
            .lock()
            .expect("session lifecycle mutex poisoned")
            .retiring
    }

    /// Frontend capabilities are copied into each agent generation. Rebuild at
    /// the next prompt, preserving any model/mode change already queued there.
    pub(crate) fn refresh_capabilities(&self) {
        self.capabilities_dirty
            .store(true, std::sync::atomic::Ordering::Release);
    }

    pub(crate) fn subscribe(
        &self,
    ) -> tokio::sync::broadcast::Receiver<(Option<String>, SessionUpdate)> {
        self.updates.subscribe()
    }

    pub(crate) fn observe_updates(&self) -> tokio::sync::watch::Receiver<u64> {
        self.updates.observe()
    }

    pub(crate) fn updates_through(&self, cursor: u64, end: u64) -> updates::UpdateBatch {
        self.updates.through(cursor, end)
    }

    fn publish_update(&self, update: SessionUpdate) {
        let request_id = self
            .lifecycle
            .lock()
            .expect("session lifecycle mutex poisoned")
            .active_request
            .clone();
        self.updates.send((request_id, update));
    }

    pub(crate) fn display(&self, message: impl Into<String>) {
        let message = message.into();
        let _ = self
            .api_updates
            .send(mimir_plugin::session_control::Event::Display(
                message.clone(),
            ));
        self.publish_update(SessionUpdate::Display(message));
    }

    pub(crate) async fn reconcile_plugins(&self) -> Result<super::host::ReconcileOutcome, String> {
        // Runtime reconciliation is always the outer boundary. Process shutdown
        // takes the same boundary before asking controllers to close.
        let _plugin_operation = self.runtime.begin_plugin_operation().await;
        let _host_operation = self.host_operation.lock().await;
        let _admission = self.begin_extension_application()?;
        let mut host = self.host.lock().await;
        let host = host.as_mut().ok_or("session is closed")?;
        let outcome = self.runtime.reconcile_plugins_locked(host).await;
        self.publish_update(SessionUpdate::State);
        Ok(outcome)
    }

    async fn persist_display(&self, text: &str) -> Result<(), String> {
        let outcome = self
            .memory
            .append_entries(
                &self.session_id,
                mimir_memory::SessionAppendParent::Active,
                &[mimir_memory::SessionAppendItem::Message(
                    mimir_types::Message::assistant_blocks(vec![
                        mimir_types::ContentBlock::DisplayText {
                            text: text.to_string(),
                        },
                    ]),
                )],
            )
            .await
            .map_err(|error| format!("failed to save public response: {error}"))?;
        if let Some(entry_id) = outcome.entry_ids.into_iter().next() {
            self.publish_update(SessionUpdate::Event {
                event: Arc::new(SessionEvent::Run(RunEvent::MessageCommitted { entry_id })),
                kind: crate::session::ActiveStreamKind::AgentTurn,
                plan: None,
            });
        }
        Ok(())
    }

    async fn display_response(&self, text: &str) -> Result<(), String> {
        self.persist_display(text).await?;
        self.display(text);
        Ok(())
    }

    async fn display_goal(&self, record: Option<mimir_types::GoalRecord>) -> Result<(), String> {
        let message = record.as_ref().map_or_else(
            || "No goal exists in this session.".to_string(),
            crate::goal::render,
        );
        self.persist_display(&message).await?;
        let _ = self
            .api_updates
            .send(mimir_plugin::session_control::Event::Display(message));
        self.publish_update(SessionUpdate::Goal(record));
        Ok(())
    }

    pub(crate) async fn connected_context(
        &self,
    ) -> Result<
        (
            crate::session::SessionConfig,
            crate::llm::connection::Connection,
        ),
        String,
    > {
        let host = self.host.lock().await;
        let host = host.as_ref().ok_or("session is closed")?;
        Ok((
            host.config().clone(),
            host.connected_provider
                .clone()
                .ok_or("session has no connected model")?,
        ))
    }

    pub(crate) fn subagents(&self) -> crate::subagents::runs::SubagentRuns {
        self.subagents
            .lock()
            .expect("session subagents mutex poisoned")
            .clone()
    }

    pub(crate) fn command_snapshot(&self) -> Result<crate::commands::CommandSnapshot, String> {
        self.lifecycle
            .lock()
            .expect("session lifecycle mutex poisoned")
            .ensure_active()?;
        Ok(self.commands.snapshot())
    }

    pub(crate) fn command_updates(&self) -> Result<tokio::sync::watch::Receiver<u64>, String> {
        self.lifecycle
            .lock()
            .expect("session lifecycle mutex poisoned")
            .ensure_active()?;
        Ok(self.commands.subscribe())
    }

    pub(crate) async fn configure(
        &self,
        change: SessionConfigChange,
    ) -> Result<SessionConfiguration, super::config::ConfigurationError> {
        use super::config::ConfigurationError;
        let _serialized = self.host_operation.lock().await;
        let prompt_active = self
            .lifecycle
            .lock()
            .expect("Session lifecycle mutex poisoned")
            .check_config()
            .map_err(ConfigurationError::InvalidState)?;
        let mut next = self.configuration();
        next.apply(&change)
            .map_err(ConfigurationError::InvalidSelection)?;
        if prompt_active {
            let entries = next.effective().persistence_entries();
            self.memory
                .append_entries(
                    &self.session_id,
                    mimir_memory::SessionAppendParent::Active,
                    &entries,
                )
                .await
                .map_err(|error| ConfigurationError::from(color_eyre::eyre::Report::new(error)))?;
            *self
                .config_pending
                .lock()
                .expect("Session pending config mutex poisoned") = Some(next.clone());
            let mut presentation = self.presentation().as_ref().clone();
            presentation.mode = next.selected.mode;
            presentation.config = next.settings.clone();
            presentation.config.thinking_effort = next.selected.reasoning;
            let presentation = Arc::new(presentation);
            *self
                .presentation
                .lock()
                .expect("session presentation mutex poisoned") = presentation.clone();
            self.publish_update(SessionUpdate::State);
            let _ = self
                .api_updates
                .send(mimir_plugin::session_control::Event::Configured(
                    plugin::configuration(&next),
                ));
            return Ok(next);
        }
        self.update_host(&next, true, None, false).await?;
        *self
            .config_pending
            .lock()
            .expect("Session pending config mutex poisoned") = None;
        let _ = self
            .api_updates
            .send(mimir_plugin::session_control::Event::Configured(
                plugin::configuration(&next),
            ));
        Ok(next)
    }

    async fn update_host(
        &self,
        selected: &crate::runtime::config::SessionConfiguration,
        persist: bool,
        prompt_cancel: Option<&CancellationToken>,
        rebuild: bool,
    ) -> Result<(), super::config::ConfigurationError> {
        use super::config::ConfigurationError;
        self.ensure_rebuild_allowed(prompt_cancel)
            .map_err(ConfigurationError::InvalidState)?;

        let mut locked = self.host.lock().await;
        let host = locked
            .as_mut()
            .ok_or_else(|| ConfigurationError::InvalidState("session is closed".into()))?;
        let updated = !rebuild
            && host
                .update_request_configuration(&selected.effective(), &selected.settings, persist)
                .await?;
        let warnings = if updated {
            Vec::new()
        } else {
            host.apply_configuration(
                &self.runtime,
                &selected.effective(),
                &selected.settings,
                persist,
                prompt_cancel,
            )
            .await?
        };
        for warning in warnings {
            if self.runtime.frontend == crate::runtime::SessionFrontend::Tui {
                self.display(format!("Session configuration warning: {warning}"));
            } else {
                eprintln!("Session configuration warning: {warning}");
            }
        }
        *self
            .user_requests
            .lock()
            .expect("session question state mutex poisoned") = host
            .session()
            .agent()
            .map(|agent| agent.user_request_state())
            .or_else(|| Some(host.tool_runtime.state()));
        let context_window = host
            .connected_provider
            .as_ref()
            .map_or(0, crate::llm::connection::Connection::context_window);
        self.context_window
            .store(context_window, std::sync::atomic::Ordering::Release);
        self.supports_images.store(
            host.connected_provider
                .as_ref()
                .is_some_and(crate::llm::connection::Connection::model_supports_image_input),
            std::sync::atomic::Ordering::Release,
        );
        let mut committed = selected.clone();
        committed.settings = host.config().clone();
        *self.config.lock().expect("Session config mutex poisoned") = committed;
        self.publish_update(SessionUpdate::ContextWindow(context_window));
        self.publish_presentation(host);
        Ok(())
    }

    fn ensure_rebuild_allowed(
        &self,
        prompt_cancel: Option<&CancellationToken>,
    ) -> Result<(), String> {
        self.lifecycle
            .lock()
            .expect("Session lifecycle mutex poisoned")
            .ensure_active()?;
        if prompt_cancel.is_some_and(CancellationToken::is_cancelled) {
            return Err(String::from(
                "prompt was cancelled before configuration applied",
            ));
        }
        Ok(())
    }

    async fn recover_after_hard_cancel(&self) -> Result<(), String> {
        let _host_operation = self.host_operation.lock().await;
        let pending = self
            .config_pending
            .lock()
            .expect("Session pending config mutex poisoned")
            .clone();
        let selected = pending.clone().unwrap_or_else(|| {
            self.config
                .lock()
                .expect("Session config mutex poisoned")
                .clone()
        });
        self.update_host(&selected, pending.is_some(), None, true)
            .await?;
        if pending.is_some() {
            *self
                .config_pending
                .lock()
                .expect("Session pending config mutex poisoned") = None;
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Session prompt handling keeps command routing, execution, and response settlement together"
    )]
    async fn run_prompt(
        self: &Arc<Self>,
        input: RunInput,
        token: &CancellationToken,
        preempt: &CancellationToken,
        request_id: &str,
        prepared_goal: Option<crate::goal::PreparedGoal>,
    ) -> Result<PromptOutcome, PromptError> {
        self.flush_cancelled_requests().await?;
        let host_boundary = self.host_operation.lock().await;
        if token.is_cancelled() {
            return Ok(PromptOutcome::new(StopReason::Cancelled));
        }

        let pending = self
            .config_pending
            .lock()
            .expect("Session pending config mutex poisoned")
            .clone();
        let refresh = self
            .capabilities_dirty
            .swap(false, std::sync::atomic::Ordering::AcqRel);
        if pending.is_some() || refresh {
            let selected = pending.clone().unwrap_or_else(|| self.configuration());
            if let Err(error) = self
                .update_host(&selected, pending.is_some(), Some(token), refresh)
                .await
            {
                if refresh {
                    self.refresh_capabilities();
                }
                if token.is_cancelled() {
                    return Ok(PromptOutcome::new(StopReason::Cancelled));
                }
                return Err(error.into());
            }
            *self
                .config_pending
                .lock()
                .expect("Session pending config mutex poisoned") = None;
        }
        // Guest commands can submit next-turn configuration while awaiting a
        // host capability. Release configuration admission before invoking them.
        drop(host_boundary);
        let execution_window = input.execution_window().cloned();
        let mut use_outer_window = true;
        let mut input = input;
        let mut command_mode = None;

        let is_prepared_goal = prepared_goal.is_some();
        let mut pending_goal = prepared_goal;
        let accepted = {
            let locked = self.host.lock().await;
            let host = locked
                .as_ref()
                .ok_or_else(|| String::from("session is closed"))?;
            if is_prepared_goal {
                None
            } else {
                host.command_snapshot().accept(input.visible_text())
            }
        };
        let ordinary_prompt = !is_prepared_goal && accepted.is_none();
        if let Some(accepted) = accepted {
            let accepted =
                accepted.map_err(|error| PromptError::InvalidInput(error.to_string()))?;
            let outcome = tokio::select! {
                biased;
                () = token.cancelled() => {
                    return Ok(PromptOutcome::new(StopReason::Cancelled));
                }
                outcome = accepted.dispatch_with_deadline(execution_window.as_ref().map(mimir_agent::ExecutionWindow::deadline)) => {
                    outcome.map_err(PromptError::InvalidInput)?
                }
            };
            match outcome {
                crate::commands::CommandOutcome::Display(message) => {
                    self.display_response(&message).await?;
                    return Ok(PromptOutcome::new(StopReason::EndTurn));
                }
                crate::commands::CommandOutcome::Handled => {
                    return Ok(PromptOutcome::new(StopReason::EndTurn));
                }
                crate::commands::CommandOutcome::Submit { .. } => {
                    return Err(PromptError::InvalidState(
                        "human submission reached model-turn dispatch".into(),
                    ));
                }
                crate::commands::CommandOutcome::Native(crate::commands::TuiCommand::Session(
                    command,
                )) => match commands::lower_session_command(command, input) {
                    commands::SessionCommandAction::ReloadPlugins => {
                        let message = self.reload_plugins().await?;
                        self.display_response(&message).await?;
                        return Ok(PromptOutcome::new(StopReason::EndTurn));
                    }
                    commands::SessionCommandAction::Compress => {
                        let result = self.compress_history(token).await;
                        return if token.is_cancelled() {
                            Ok(PromptOutcome::new(StopReason::Cancelled))
                        } else {
                            result
                                .map_err(|error| {
                                    PromptError::Failed(format!(
                                        "failed to compress context: {error}"
                                    ))
                                })
                                .map(|_| PromptOutcome::new(StopReason::EndTurn))
                        };
                    }
                    commands::SessionCommandAction::Goal {
                        command,
                        input: start_input,
                    } => {
                        let action = self
                            .host
                            .lock()
                            .await
                            .as_mut()
                            .ok_or_else(|| String::from("session is closed"))?
                            .session_mut()
                            .lower_goal(
                                command,
                                start_input,
                                execution_window
                                    .as_ref()
                                    .map(mimir_agent::ExecutionWindow::remaining),
                            )
                            .map_err(|message| PromptError::InvalidState(message.into()))?;
                        match action {
                            crate::goal::GoalAction::Start(goal)
                            | crate::goal::GoalAction::Resume(goal) => {
                                command_mode = Some(SessionMode::Build);
                                input = goal.input();
                                use_outer_window = false;
                                pending_goal = Some(goal);
                            }
                            crate::goal::GoalAction::Show(record) => {
                                self.display_goal(record).await?;
                                return Ok(PromptOutcome::new(StopReason::EndTurn));
                            }
                            crate::goal::GoalAction::Changed(record) => {
                                self.persist_goal_changes().await?;
                                if let Some(host) = self.host.lock().await.as_ref() {
                                    Self::settle_stopped_goal_children(host);
                                }
                                self.display_goal(Some(record.clone())).await?;
                                return if crate::goal::interaction(&record).is_some() {
                                    Ok(interaction_required_response(&record))
                                } else {
                                    Ok(PromptOutcome::new(StopReason::EndTurn))
                                };
                            }
                            crate::goal::GoalAction::Cleared(record) => {
                                self.persist_goal_changes().await?;
                                if let Some(host) = self.host.lock().await.as_mut() {
                                    Self::settle_terminal_goal(host);
                                }
                                self.display_goal(Some(record.clone())).await?;
                                return Ok(PromptOutcome::new(StopReason::EndTurn));
                            }
                        }
                    }
                    commands::SessionCommandAction::SetMode(mode) => {
                        self.ensure_mode_available(mode)
                            .await
                            .map_err(PromptError::InvalidState)?;
                        let selected = self
                            .config
                            .lock()
                            .expect("Session config mutex poisoned")
                            .clone()
                            .with_mode(mode);
                        self.update_host(&selected, true, Some(token), false)
                            .await?;
                        self.display_response(match mode {
                            SessionMode::Plan => "Plan mode enabled.",
                            SessionMode::Build => "Build mode enabled.",
                        })
                        .await?;
                        return Ok(PromptOutcome::new(StopReason::EndTurn));
                    }
                    commands::SessionCommandAction::Start {
                        mode,
                        input: lowered,
                    } => {
                        self.ensure_mode_available(mode)
                            .await
                            .map_err(PromptError::InvalidState)?;
                        command_mode = Some(mode);
                        input = lowered;
                    }
                },
                crate::commands::CommandOutcome::Native(_) => {
                    return Err(PromptError::InvalidInput(
                        "frontend-specific command reached session dispatch".into(),
                    ));
                }
            }
        }
        if ordinary_prompt {
            input = self
                .host
                .lock()
                .await
                .as_ref()
                .ok_or_else(|| String::from("session is closed"))?
                .session()
                .route_goal_prompt(input);
        }

        if let Some(mode) = command_mode
            && mode != self.configuration().effective().mode
        {
            let selected = self
                .config
                .lock()
                .expect("Session config mutex poisoned")
                .clone()
                .with_mode(mode);
            self.update_host(&selected, true, Some(token), false)
                .await?;
        }
        let prompt_mode = self
            .config
            .lock()
            .expect("Session config mutex poisoned")
            .effective()
            .mode;
        let root_goal_id = match input.task_intent() {
            mimir_types::TaskIntent::Goal { goal } => Some(goal.id.clone()),
            _ => None,
        };

        let accepted_input = input.clone();
        let mut locked = self.host.lock().await;
        let host = locked
            .as_mut()
            .ok_or_else(|| String::from("session is closed"))?;
        let mut stream = {
            let lifecycle = self
                .lifecycle
                .lock()
                .expect("Session lifecycle mutex poisoned");
            lifecycle.ensure_active()?;
            if token.is_cancelled() {
                Self::settle_terminal_goal(host);
                return Ok(PromptOutcome::new(StopReason::Cancelled));
            }
            if host.session().agent().is_none() {
                return Err(PromptError::NoModel);
            }
            let stream = host
                .start(
                    input.with_prompt_command_id(request_id),
                    use_outer_window
                        .then_some(execution_window.as_ref())
                        .flatten(),
                )
                .map_err(|error| format!("prompt could not start: {error}"))?;
            *self
                .stream_control
                .lock()
                .expect("session stream control mutex poisoned") = host.session().stream_control();
            stream
        };

        if let Some(goal) = pending_goal {
            host.session_mut().commit_goal(goal);
        }

        self.publish_update(SessionUpdate::ContextWindow(
            host.connected_provider
                .as_ref()
                .map_or(0, crate::llm::connection::Connection::context_window),
        ));
        self.publish_presentation(host);
        self.publish_update(SessionUpdate::Started(Arc::new(accepted_input)));
        drop(locked);
        let mut hard_cancelled = false;
        let result: Result<PromptOutcome, PromptError> = async {
            let mut cancel_deadline = None;
            loop {
                let event = if let Some(deadline) = cancel_deadline {
                    if let Ok(event) = tokio::time::timeout_at(deadline, stream.next()).await { event } else {
                        hard_cancelled = true;
                        self.host.lock().await.as_mut().ok_or_else(|| String::from("session is closed"))?.session_mut().hard_cancel();
                        return Ok(PromptOutcome::new(StopReason::Cancelled));
                    }
                } else {
                    tokio::select! {
                        biased;
                        () = token.cancelled() => {
                            // Retirement is the owner releasing the session, not a cancel request.
                            if self.is_retiring() {
                                stream.control().cancel_as_owner();
                            } else {
                                stream.control().cancel();
                            }
                            cancel_deadline = Some(tokio::time::Instant::now() + CANCEL_DRAIN_TIMEOUT);
                            continue;
                        }
                        () = preempt.cancelled() => {
                            stream.control().cancel();
                            cancel_deadline = Some(tokio::time::Instant::now() + CANCEL_DRAIN_TIMEOUT);
                            continue;
                        }
                        event = stream.next() => event,
                    }
                };
                let mut locked = self.host.lock().await;
                let host = locked.as_mut().ok_or_else(|| String::from("session is closed"))?;
                host.session_mut().clear_if_stream_finished(event.as_ref());
                if host.session().active_stream_kind().is_none() { self.publish_presentation(host); }
                let Some(event) = event else {
                    return if cancel_deadline.is_some() {
                        Ok(PromptOutcome::new(StopReason::Cancelled))
                    } else {
                        Err(PromptError::Failed("Mimir event stream ended without completion".into()))
                    };
                };
                let plan = if let SessionEvent::Plan(
                    mimir_agent::events::PlanEvent::Submitted { id, .. }
                    | mimir_agent::events::PlanEvent::Updated { id, .. },
                ) = &event
                {
                    host.observed_plan_document(id).await
                } else { None };
                self.publish_update(SessionUpdate::Event { event: Arc::new(event.clone()), kind: crate::session::ActiveStreamKind::AgentTurn, plan });

                match event {
                    SessionEvent::Run(RunEvent::Complete(output)) => {
                        self.stream_control.lock().expect("session stream control mutex poisoned").take();
                        if cancel_deadline.is_some() {
                            return Ok(PromptOutcome::new(StopReason::Cancelled));
                        }

                        Self::settle_stopped_goal_children(host);

                        if let Some(record) = host.session().goal_record()
                            .filter(|record| {
                                crate::goal::interaction(record).is_some()
                            })
                        {
                            return Ok(interaction_required_response(&record));
                        }
                        let stop_reason = if output.goal_completion.is_some() {
                            StopReason::EndTurn
                        } else {
                            terminal_reason(&output.stop_reason, prompt_mode)?
                        };

                        if output.goal_completion.is_some() {
                            return Ok(PromptOutcome::new(stop_reason));
                        }

                        if prompt_mode == SessionMode::Plan {
                            let completions = host.finish_plan_turn().await.map_err(|error| {
                                format!("failed to finish Session plan turn: {error}")
                            })?;
                            for completion in completions {
                                self.publish_update(SessionUpdate::SubagentCompletion(Arc::new(completion)));
                            }
                            return Ok(PromptOutcome::new(stop_reason));
                        }
                        if root_goal_id
                            .as_ref()
                            .is_some_and(|goal_id| !host.session().goal_record().is_some_and(|record| &record.id == goal_id && record.phase == mimir_types::GoalPhase::Active))
                        {
                            return Ok(PromptOutcome::new(stop_reason));
                        }

                        drop(locked);
                        let subagents = self.subagents();
                        let mut completions = self.completion_rx.lock().await;
                        // Background work keeps this request open; a wake notice
                        // continues it early with whatever is ready.
                        let follow_up = loop {
                            let follow_up = tokio::select! {
                                biased;
                                () = token.cancelled() => {
                                    return Ok(PromptOutcome::new(StopReason::Cancelled));
                                }
                                () = preempt.cancelled() => {
                                    return Ok(PromptOutcome::new(StopReason::Cancelled));
                                }
                                follow_up = crate::runtime::host::next_subagent_follow_up_for(&subagents, &mut completions, &self.session_id, execution_window.as_ref()) => follow_up,
                                () = self.notices.wake_pending() => SessionHostFollowUp::Ready(Vec::new()),
                            };
                            match follow_up {
                                SessionHostFollowUp::Ready(completions) => {
                                    let notices = self.notices.take();
                                    if completions.is_empty() && notices.is_empty() {
                                        continue;
                                    }
                                    break Some(RunInput::boundary_follow_up(completions, notices));
                                }
                                SessionHostFollowUp::Finished => break None,
                            }
                        };

                        drop(completions);
                        let mut locked = self.host.lock().await;
                        let host = locked.as_mut().ok_or_else(|| String::from("session is closed"))?;
                        self.publish_update(SessionUpdate::WorkersChanged);
                        match follow_up {
                            Some(follow_up) => {
                                let input = host.session().preserve_active_goal(follow_up);
                                stream = host.start(
                                    input.clone(),
                                    execution_window.as_ref(),
                                )
                                .map_err(|error| {
                                    format!(
                                        "failed to integrate subagent completion: {error}"
                                    )
                                })?;
                                *self.stream_control.lock().expect("session stream control mutex poisoned") = host.session().stream_control();
                                self.publish_presentation(host);
                                self.publish_update(SessionUpdate::Started(Arc::new(input)));
                            }
                            None => {
                                return Ok(PromptOutcome::new(stop_reason));
                            }
                        }
                    }
                    SessionEvent::Run(RunEvent::Error { message, diagnostic }) => {
                        return if cancel_deadline.is_some() {
                            Ok(PromptOutcome::new(StopReason::Cancelled))
                        } else {
                            Err(PromptError::RunFailed { message, diagnostic })
                        };
                    }
                    _ => {}
                }
            }
        }
        .await;
        if let Some(host) = self.host.lock().await.as_mut() {
            Self::settle_terminal_goal(host);
            self.publish_presentation(host);
        }

        if hard_cancelled {
            self.recover_after_hard_cancel().await?;
        }
        result
    }

    /// Queues `plugin`'s notice for this session's model. A wake notice also
    /// ends a boundary wait or, when the session is idle, starts a delivery run.
    /// Host code may call this on a plugin's behalf, for example to report its
    /// failure or restart.
    pub(crate) fn notify(
        self: &Arc<Self>,
        plugin: &str,
        notice: crate::runtime::notices::PluginNotice,
    ) -> Result<(), String> {
        self.lifecycle
            .lock()
            .expect("session lifecycle mutex poisoned")
            .ensure_active()?;
        if self.notices.post(plugin, notice)? {
            self.start_next();
        }
        Ok(())
    }

    pub(crate) async fn persist_goal_changes(&self) -> Result<(), String> {
        let Some(context) = self
            .host
            .lock()
            .await
            .as_ref()
            .and_then(|host| host.session().goal_context())
        else {
            return Ok(());
        };
        crate::goal::persist_changes(&self.memory, &self.session_id, &context)
            .await
            .map_err(|error| format!("failed to persist goal command: {error}"))
    }

    fn settle_stopped_goal_children(host: &SessionHost) {
        if let Some(record) = host.session().goal_record()
            && crate::goal::phase_stops_children(record.phase)
        {
            host.subagents().settle_goal(&record.id);
        }
    }

    fn settle_terminal_goal(host: &mut SessionHost) {
        let session = host.session_mut();
        if let Some(goal_id) = session
            .take_finished_goal()
            .or_else(|| session.settle_terminal_goal())
        {
            host.subagents().settle_goal(&goal_id);
        }
    }

    pub(crate) fn retire(&self) {
        self.lifecycle
            .lock()
            .expect("Session lifecycle mutex poisoned")
            .retire();
        self.cancel();
    }

    pub(crate) fn cancel(&self) {
        {
            let mut commands = self
                .command_lifetime
                .lock()
                .expect("command lifetime mutex poisoned");
            commands.cancel();
            *commands = CancellationToken::new();
        }
        let subagents = self
            .subagents
            .lock()
            .expect("Session subagent mutex poisoned");
        subagents.stop_all();
        self.cancel_requests();
    }

    /// Semantic observers read listing metadata only after a durable revision changes.
    pub(crate) async fn session_info_since(
        &self,
        previous: Option<&mimir_memory::SessionRevision>,
    ) -> Result<
        Option<(
            mimir_memory::SessionRevision,
            Option<mimir_types::SessionInfo>,
        )>,
        String,
    > {
        let revision = self
            .memory
            .session_revision(&self.session_id)
            .await
            .map_err(|error| format!("failed to read session revision: {error}"))?;
        if previous == Some(&revision) {
            return Ok(None);
        }
        let info = self
            .memory
            .session_info(&self.session_id)
            .await
            .map_err(|error| format!("failed to read session metadata: {error}"))?;
        Ok(Some((revision, info)))
    }

    pub(crate) async fn projection(
        &self,
    ) -> Result<Arc<mimir_memory::SessionProjectionSnapshot>, String> {
        self.flush_cancelled_requests().await?;
        let target = self
            .memory
            .active_leaf_target(&self.session_id)
            .await
            .map_err(|error| format!("failed to read active branch: {error}"))?;
        self.projection_at(target).await
    }

    pub(crate) async fn projection_at(
        &self,
        target: mimir_memory::SessionLeafTarget,
    ) -> Result<Arc<mimir_memory::SessionProjectionSnapshot>, String> {
        self.memory
            .project_session(&self.session_id, target)
            .await
            .map_err(|error| format!("failed to project session replay: {error}"))
    }

    pub(crate) async fn rollback_persisted_creation(&self) -> Result<(), String> {
        self.memory
            .delete_session(&self.session_id)
            .await
            .map_err(|error| format!("failed to roll back unactivated session: {error}"))
    }

    pub(crate) async fn retry_cleanup(self: &Arc<Self>) -> Result<(), String> {
        self.runtime
            .sessions
            .retry_cleanup(&self.session_id, self)
            .await
    }

    pub(crate) async fn shutdown(&self) -> Result<(), String> {
        self.retire();
        loop {
            let idle = self.idle.notified();
            tokio::pin!(idle);
            idle.as_mut().enable();
            if self
                .lifecycle
                .lock()
                .expect("session lifecycle mutex poisoned")
                .active_request
                .is_none()
            {
                break;
            }
            idle.await;
        }
        self.flush_cancelled_requests().await?;
        let _host_operation = self.host_operation.lock().await;
        let active_completed = {
            let mut locked = self.host.lock().await;
            match locked.as_mut() {
                Some(host) => {
                    let completed = self.runtime.close_session(host).await.completed();
                    if completed {
                        locked.take();
                    }
                    completed
                }
                None => true,
            }
        };

        if !active_completed {
            return Err(String::from("session cleanup did not settle"));
        }
        Ok(())
    }
}

pub(crate) use requests::PromptLease;

fn interaction_required_response(record: &mimir_types::GoalRecord) -> PromptOutcome {
    PromptOutcome {
        stop_reason: StopReason::EndTurn,
        interaction: Some(record.clone()),
    }
}

fn terminal_reason(
    reason: &mimir_types::StopReason,
    mode: SessionMode,
) -> Result<StopReason, String> {
    match reason {
        mimir_types::StopReason::EndTurn | mimir_types::StopReason::StopSequence => {
            Ok(StopReason::EndTurn)
        }
        mimir_types::StopReason::ToolUse if mode == SessionMode::Plan => Ok(StopReason::EndTurn),
        mimir_types::StopReason::MaxTokens => Ok(StopReason::MaxTokens),
        mimir_types::StopReason::ContentFilter => Ok(StopReason::ContentFilter),
        mimir_types::StopReason::Cancelled => Ok(StopReason::Cancelled),
        mimir_types::StopReason::Deadline => Ok(StopReason::Deadline),
        mimir_types::StopReason::ToolUse | mimir_types::StopReason::Error => Err(String::from(
            "Mimir ended in an impossible terminal tool/error state",
        )),
    }
}
