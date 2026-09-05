//! Agent host interface.

use super::{
    AgentRun, AgentRunBrief, AgentRunCallContext, AgentRunContinuation, AgentRunObservation,
    AgentRunOutcome, AgentRunRequest, AgentRunService, AgentRunStatus, Arc, AtomicBool, Future,
    GuestAgentInterceptorCallback, GuestInterceptor, GuestStore, Ordering, Pin, Resource,
    ServiceKey, SessionObservationService, agent_types, bindings, host_agent_runtime,
};

impl bindings::mimir::plugin_runtime::agent_runtime::Host for GuestStore {
    fn contribute_profile(
        &mut self,
        profile: bindings::mimir::plugin_runtime::agent_runtime::Profile,
    ) -> Result<(), String> {
        let activation = self.activation().clone();
        if activation.publication.load(Ordering::Acquire) {
            return Err(
                "Agent Profile contributions are only available during Activation".to_string(),
            );
        }
        let profile = GuestAgentProfile {
            name: profile.name,
            description: profile.description,
            instructions: profile.instructions,
            allowed_tools: profile.allowed_tools,
            denied_tools: profile.denied_tools,
            mcp_servers: profile.mcp_servers,
            model_class: profile.model_class,
            reasoning_level: profile.reasoning_level,
            timeout_seconds: profile.timeout_seconds,
            skills: profile.skills,
            background: match profile.background {
                bindings::mimir::plugin_runtime::agent_runtime::BackgroundHint::Either => {
                    GuestAgentBackgroundHint::Either
                }
                bindings::mimir::plugin_runtime::agent_runtime::BackgroundHint::PreferForeground => {
                    GuestAgentBackgroundHint::PreferForeground
                }
                bindings::mimir::plugin_runtime::agent_runtime::BackgroundHint::PreferBackground => {
                    GuestAgentBackgroundHint::PreferBackground
                }
            },
            isolation: match profile.isolation {
                bindings::mimir::plugin_runtime::agent_runtime::Isolation::SharedWorkspace => {
                    GuestAgentIsolation::SharedWorkspace
                }
                bindings::mimir::plugin_runtime::agent_runtime::Isolation::IsolatedWorkspace => {
                    GuestAgentIsolation::IsolatedWorkspace
                }
            },
            required_tools: profile.requirements.tools,
            required_skills: profile.requirements.skills,
            required_mcp_servers: profile.requirements.mcp_servers,
            requires_trusted_project: profile.requirements.trusted_project,
        };
        let service = activation
            .agent_runtime
            .as_ref()
            .ok_or_else(|| "Agent Runtime is unavailable".to_string())?;
        let registration = service.contribute_profile(
            self.plugin_id.clone(),
            activation.activation_id.clone(),
            profile,
            Arc::clone(&activation.publication),
        )?;
        let generation = registration.generation().to_string();
        activation
            .recovery_ledger
            .lock()
            .map_err(|_| "guest recovery ledger is unavailable".to_string())?
            .push(
                format!("guest Agent Profile generation {generation}"),
                move || async move { registration.retire().await },
            );
        Ok(())
    }

    fn start(
        &mut self,
        call_context: super::CallContext,
        request: host_agent_runtime::StartRequest,
    ) -> Result<Resource<host_agent_runtime::Run>, String> {
        self.dropped_agent_runs.retain(|run| {
            !run.collect()
                .ok()
                .flatten()
                .is_some_and(|outcome| outcome.status.terminal())
        });
        let operation = self.call_context(&call_context)?.operation.clone();
        let activation = self.activation().clone();
        let sequence = activation.next_operation.fetch_add(1, Ordering::Relaxed);
        let context = operation.agent_run_call(&activation.activation_id, sequence);
        let run = activation
            .agent_runtime
            .as_ref()
            .ok_or_else(|| "Agent Runtime is unavailable".to_string())?
            .runs
            .start(
                AgentRunRequest {
                    profile: request.profile,
                    brief: guest_agent_brief(request.brief),
                    description: request.description,
                    background: request.background,
                    model: request.model,
                    reasoning_level: request.reasoning_level,
                },
                context,
            )?;
        let rep = self.next_agent_run_rep;
        self.next_agent_run_rep = self
            .next_agent_run_rep
            .checked_add(1)
            .ok_or_else(|| "Agent Runtime resource identity exhausted".to_string())?;
        self.agent_runs.insert(rep, run);
        Ok(Resource::new_own(rep))
    }
}

fn guest_agent_brief(brief: host_agent_runtime::Brief) -> AgentRunBrief {
    AgentRunBrief {
        objective: brief.objective,
        scope: brief.scope,
        known_findings: brief.known_findings,
        constraints: brief.constraints,
        acceptance_criteria: brief.acceptance_criteria,
        verification: brief.verification,
    }
}

fn host_agent_status(status: AgentRunStatus) -> host_agent_runtime::RunStatus {
    match status {
        AgentRunStatus::Queued => host_agent_runtime::RunStatus::Queued,
        AgentRunStatus::Running => host_agent_runtime::RunStatus::Running,
        AgentRunStatus::Completed => host_agent_runtime::RunStatus::Completed,
        AgentRunStatus::Failed => host_agent_runtime::RunStatus::Failed,
        AgentRunStatus::Deadline => host_agent_runtime::RunStatus::Deadline,
        AgentRunStatus::Cancelled => host_agent_runtime::RunStatus::Cancelled,
        AgentRunStatus::Interrupted => host_agent_runtime::RunStatus::Interrupted,
    }
}

fn host_agent_observation(observation: AgentRunObservation) -> host_agent_runtime::Observation {
    host_agent_runtime::Observation {
        run_id: observation.run_id,
        profile: observation.profile,
        description: observation.description,
        status: host_agent_status(observation.status),
        background: observation.background,
        turns: observation.turns,
        tool_uses: observation.tool_uses,
        tokens: observation.tokens,
        activity: observation.activity,
    }
}

fn host_agent_outcome(outcome: AgentRunOutcome) -> host_agent_runtime::Outcome {
    host_agent_runtime::Outcome {
        run_id: outcome.run_id,
        status: host_agent_status(outcome.status),
        output: outcome.result,
        error: outcome.error,
        changed_files: outcome.changed_files,
        usage: host_agent_runtime::Usage {
            input_tokens: outcome.usage.input_tokens,
            output_tokens: outcome.usage.output_tokens,
            reasoning_tokens: outcome.usage.reasoning_tokens,
            cache_read_tokens: outcome.usage.cache_read_tokens,
            cache_write_tokens: outcome.usage.cache_write_tokens,
            total_tokens: outcome.usage.total_tokens,
        },
    }
}

impl host_agent_runtime::HostRun for GuestStore {
    fn id(&mut self, run: Resource<host_agent_runtime::Run>) -> String {
        self.agent_runs
            .get(&run.rep())
            .expect("live Agent Runtime run resource")
            .id()
            .to_string()
    }

    fn observe(
        &mut self,
        run: Resource<host_agent_runtime::Run>,
    ) -> Result<host_agent_runtime::Observation, String> {
        self.agent_runs
            .get(&run.rep())
            .ok_or_else(|| "unknown Agent Runtime run resource".to_string())?
            .observe()
            .map(host_agent_observation)
    }

    fn continue_run(
        &mut self,
        run: Resource<host_agent_runtime::Run>,
        call_context: super::CallContext,
        request: host_agent_runtime::Continuation,
    ) -> Result<(), String> {
        let operation = self.call_context(&call_context)?.operation.clone();
        let activation = self.activation().clone();
        let sequence = activation.next_operation.fetch_add(1, Ordering::Relaxed);
        let context = operation.agent_run_call(&activation.activation_id, sequence);
        self.agent_runs
            .get(&run.rep())
            .ok_or_else(|| "unknown Agent Runtime run resource".to_string())?
            .continue_run(
                AgentRunContinuation {
                    brief: guest_agent_brief(request.brief),
                    description: request.description,
                    background: request.background,
                },
                context,
            )
    }

    fn steer(
        &mut self,
        run: Resource<host_agent_runtime::Run>,
        message: String,
    ) -> Result<(), String> {
        self.agent_runs
            .get(&run.rep())
            .ok_or_else(|| "unknown Agent Runtime run resource".to_string())?
            .steer(message)
    }

    fn cancel(&mut self, run: Resource<host_agent_runtime::Run>) -> Result<(), String> {
        self.agent_runs
            .get(&run.rep())
            .ok_or_else(|| "unknown Agent Runtime run resource".to_string())?
            .cancel()
    }

    fn drop(&mut self, run: Resource<host_agent_runtime::Run>) -> wasmtime::Result<()> {
        let run = self
            .agent_runs
            .remove(&run.rep())
            .ok_or_else(|| wasmtime::Error::msg("unknown Agent Runtime run resource"))?;
        let _ = run.cancel();
        self.dropped_agent_runs.push(run);
        Ok(())
    }
}

impl host_agent_runtime::HostRunWithStore<GuestStore> for wasmtime::component::HasSelf<GuestStore> {
    async fn wait(
        accessor: &wasmtime::component::Accessor<GuestStore>,
        run: Resource<host_agent_runtime::Run>,
    ) -> Result<host_agent_runtime::Outcome, String> {
        let completion = accessor.with(|mut access| {
            access
                .get()
                .agent_runs
                .get(&run.rep())
                .map(AgentRun::wait)
                .ok_or_else(|| "unknown Agent Runtime run resource".to_string())
        })?;
        completion.await.map(host_agent_outcome)
    }
}

type InterceptionRetirement = Pin<Box<dyn Future<Output = Result<(), String>> + Send + 'static>>;
type InterceptionRegistrar = Arc<
    dyn Fn(
            String,
            String,

            GuestAgentInterceptorCallback,
            agent_types::Point,
            agent_types::Placement,
            GuestInterceptor,
        ) -> Result<AgentInterceptionRegistration, String>
        + Send
        + Sync,
>;

/// Carrier-neutral adapter from guest registration to the session interception kernel.
#[derive(Clone)]
pub struct AgentInterceptionService {
    register: InterceptionRegistrar,
}

impl std::fmt::Debug for AgentInterceptionService {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("AgentInterceptionService")
            .finish_non_exhaustive()
    }
}

impl AgentInterceptionService {
    #[must_use]
    pub fn new<F>(register: F) -> Self
    where
        F: Fn(
                String,
                String,

                GuestAgentInterceptorCallback,
                agent_types::Point,
                agent_types::Placement,
                GuestInterceptor,
            ) -> Result<AgentInterceptionRegistration, String>
            + Send
            + Sync
            + 'static,
    {
        Self {
            register: Arc::new(register),
        }
    }

    pub(super) fn register(
        &self,
        plugin_id: String,
        activation: String,

        callback: GuestAgentInterceptorCallback,
        point: agent_types::Point,
        placement: agent_types::Placement,
        interceptor: GuestInterceptor,
    ) -> Result<AgentInterceptionRegistration, String> {
        (self.register)(
            plugin_id,
            activation,
            callback,
            point,
            placement,
            interceptor,
        )
    }
}

/// Exact inverse retained by the guest activation ledger for one contribution.
pub struct AgentInterceptionRegistration {
    retire: Option<Box<dyn FnOnce() -> InterceptionRetirement + Send + 'static>>,
}

impl AgentInterceptionRegistration {
    #[must_use]
    pub fn new<F, Fut>(retire: F) -> Self
    where
        F: FnOnce() -> Fut + Send + 'static,
        Fut: Future<Output = Result<(), String>> + Send + 'static,
    {
        Self {
            retire: Some(Box::new(move || Box::pin(retire()))),
        }
    }

    pub(super) async fn retire(mut self) -> Result<(), String> {
        let retire = self
            .retire
            .take()
            .expect("interception registration retires exactly once");
        retire().await
    }
}

/// Carrier-neutral Agent Profile contributed by one guest Activation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GuestAgentProfile {
    pub name: String,
    pub description: String,
    pub instructions: String,
    pub allowed_tools: Option<Vec<String>>,
    pub denied_tools: Vec<String>,
    pub mcp_servers: Vec<String>,
    pub model_class: Option<String>,
    pub reasoning_level: Option<String>,
    pub timeout_seconds: Option<u64>,
    pub skills: Vec<String>,
    pub background: GuestAgentBackgroundHint,
    pub isolation: GuestAgentIsolation,
    pub required_tools: Vec<String>,
    pub required_skills: Vec<String>,
    pub required_mcp_servers: Vec<String>,
    pub requires_trusted_project: bool,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GuestAgentBackgroundHint {
    Either,
    PreferForeground,
    PreferBackground,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GuestAgentIsolation {
    SharedWorkspace,
    IsolatedWorkspace,
}

type AgentProfileRegistrar = Arc<
    dyn Fn(
            String,
            String,
            GuestAgentProfile,
            Arc<AtomicBool>,
        ) -> Result<AgentProfileRegistration, String>
        + Send
        + Sync,
>;

/// Exact inverse retained by an Activation for one guest profile contribution.
pub struct AgentProfileRegistration {
    generation: String,
    retire: Option<Box<dyn FnOnce() -> InterceptionRetirement + Send + 'static>>,
}

impl AgentProfileRegistration {
    #[must_use]
    pub fn new<F, Fut>(generation: impl Into<String>, retire: F) -> Self
    where
        F: FnOnce() -> Fut + Send + 'static,
        Fut: Future<Output = Result<(), String>> + Send + 'static,
    {
        Self {
            generation: generation.into(),
            retire: Some(Box::new(move || Box::pin(retire()))),
        }
    }

    #[must_use]
    pub fn generation(&self) -> &str {
        &self.generation
    }

    pub(super) async fn retire(mut self) -> Result<(), String> {
        let retire = self
            .retire
            .take()
            .expect("profile registration retires exactly once");
        retire().await
    }
}

/// Semantic Agent Runtime Service shared by profiles, observation, and interception.
#[derive(Clone)]
pub struct AgentRuntimeService {
    profiles: AgentProfileRegistrar,
    runs: AgentRunService,
    pub(super) observations: SessionObservationService,
    pub(super) interception: AgentInterceptionService,
}

impl std::fmt::Debug for AgentRuntimeService {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("AgentRuntimeService")
            .finish_non_exhaustive()
    }
}

impl AgentRuntimeService {
    #[must_use]
    pub fn new<F, R>(
        profiles: F,
        start_run: R,
        observations: SessionObservationService,
        interception: AgentInterceptionService,
    ) -> Self
    where
        F: Fn(
                String,
                String,
                GuestAgentProfile,
                Arc<AtomicBool>,
            ) -> Result<AgentProfileRegistration, String>
            + Send
            + Sync
            + 'static,
        R: Fn(AgentRunRequest, AgentRunCallContext) -> Result<AgentRun, String>
            + Send
            + Sync
            + 'static,
    {
        Self {
            profiles: Arc::new(profiles),
            runs: AgentRunService::new(start_run),
            observations,
            interception,
        }
    }

    pub(super) fn contribute_profile(
        &self,
        plugin_id: String,
        activation: String,
        profile: GuestAgentProfile,
        publication: Arc<AtomicBool>,
    ) -> Result<AgentProfileRegistration, String> {
        (self.profiles)(plugin_id, activation, profile, publication)
    }
}

pub const AGENT_RUNTIME_SERVICE: ServiceKey<AgentRuntimeService> =
    ServiceKey::new("mimir.agent-runtime");

impl bindings::mimir::plugin_runtime::agent_interception::Host for GuestStore {
    fn register(
        &mut self,
        callback: Resource<bindings::mimir::plugin_runtime::callback_handlers::AgentInterceptor>,
        point: agent_types::Point,
        placement: agent_types::Placement,
    ) -> Result<(), String> {
        self.agent_callback_id(&callback)?;
        self.require_interceptor_export(point)?;
        let callback = GuestAgentInterceptorCallback(callback.rep());

        let activation = self.activation();
        {
            let handlers = activation
                .registered_interception_handlers
                .lock()
                .map_err(|_| "guest interception handler registry is unavailable".to_string())?;
            if handlers.contains(&callback) {
                return Err(format!(
                    "guest interceptor resource {} is already registered for this activation",
                    callback.0
                ));
            }
        }
        let service = activation
            .interception
            .as_ref()
            .ok_or_else(|| "agent-interception capability is unavailable".to_string())?;
        let interceptor = activation.interceptor();
        let registration = service.register(
            self.plugin_id.clone(),
            activation.activation_id.clone(),
            callback,
            point,
            placement,
            interceptor,
        )?;
        let mut handlers = activation
            .registered_interception_handlers
            .lock()
            .map_err(|_| "guest interception handler registry is unavailable".to_string())?;
        activation
            .recovery_ledger
            .lock()
            .map_err(|_| "guest recovery ledger is unavailable".to_string())?
            .push(
                format!("guest interception resource {}", callback.0),
                move || async move { registration.retire().await },
            );
        handlers.insert(callback);
        Ok(())
    }
}

impl bindings::mimir::plugin_runtime::agent_interception::HostWithStore<GuestStore>
    for wasmtime::component::HasSelf<GuestStore>
{
    async fn run_next_model_response_stream(
        accessor: &wasmtime::component::Accessor<GuestStore>,
        context: super::CallContext,
    ) -> Result<agent_types::ModelResponseStream, String> {
        let next = accessor
            .with(|mut access| {
                access
                    .get()
                    .call_contexts
                    .get_mut(&context.rep())
                    .and_then(|context| context.model_next.take())
            })
            .ok_or_else(|| "model continuation is unavailable or already called".to_string())?;
        let response = next().await?;
        accessor.with(|mut access| {
            let events = wasmtime::component::StreamReader::new(
                &mut access,
                super::stream::Events(response.events),
            )
            .map_err(|error| error.to_string())?;
            let completion = wasmtime::component::FutureReader::new(&mut access, async move {
                Ok::<_, wasmtime::Error>(
                    response
                        .completion
                        .await
                        .unwrap_or_else(|_| Err("downstream model response cancelled".to_string())),
                )
            })
            .map_err(|error| error.to_string())?;
            Ok(agent_types::ModelResponseStream { events, completion })
        })
    }

    async fn run_next_tool_execution(
        accessor: &wasmtime::component::Accessor<GuestStore>,
        context: super::CallContext,
        input: agent_types::ToolExecution,
    ) -> Result<agent_types::ToolResult, String> {
        let next = accessor
            .with(|mut access| {
                access
                    .get()
                    .call_contexts
                    .get_mut(&context.rep())
                    .and_then(|context| context.tool_next.take())
            })
            .ok_or_else(|| "tool continuation is unavailable or already called".to_string())?;
        next(input).await
    }
}
