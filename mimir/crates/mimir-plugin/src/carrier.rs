use std::{
    collections::{HashMap, HashSet},
    fmt, fs,
    future::Future,
    path::{Path, PathBuf},
    pin::Pin,
    sync::{
        Arc, Mutex, Weak,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
    },
    time::Duration,
};

use async_trait::async_trait;
use mimir_runtime::{
    ActivationScope, AppliedEffect, BoxError, Component, ComponentResult, ContextError, Effect,
    MountHandle, ServiceKey,
};
use sha2::{Digest, Sha256};
use wasmtime::{
    Config, Engine, Store, StoreLimits, StoreLimitsBuilder,
    component::{self, Resource},
};

use crate::{
    Package,
    agent_runtime::{AgentRun, AgentRunCallContext, AgentRunRequest, AgentRunService},
    foundation::{
        DiagnosticsService, OperationContext, PLUGIN_RUNTIME_SERVICE, PLUGIN_STATE_SERVICE,
        PROMPT_CONTEXT_SERVICE,
    },
    host_system::{HOST_SYSTEM_SERVICE, HostSystemService, HostSystemState},
    mcp_runtime::{
        MCP_RUNTIME_MAX_OWNED_OPERATIONS, MCP_RUNTIME_SERVICE, McpOperation, McpRequest,
        McpRuntimeService,
    },
    model_runtime::{
        MODEL_RUNTIME_MAX_CONCURRENT_INFERENCES, MODEL_RUNTIME_SERVICE, ModelInference,
        ModelRuntimeService,
    },
    service_registry::{HostImport, inspect_imports, requirements},
    state::{
        PluginStateService, StateCursor, StateError, StateMutation, StateMutationResult, StateScope,
    },
};

#[cfg(test)]
use crate::{AgentRunBrief, AgentRunObservation, AgentRunOutcome, AgentRunStatus, McpResponse};

use crate::tui::{
    Emphasis, HostSlot, PanelRole, ResponsiveScenes, SceneBlock, SceneBounds, SceneLine,
    SceneSnapshot, SceneSpan, SurfaceContribution, SurfaceKind, SurfaceRefresh, TUI_BROKER_SERVICE,
    Tone, TuiBrokerService, TuiOwner,
};

mod driver;
mod store;
mod stream;
mod tui;

mod usage;
pub(crate) use store::GuestStore;
use store::{GuestActivation, GuestContributionHandlers};
mod activation;
mod callbacks;
mod commands;
mod compilation;
mod mcp;
mod model;
mod provider;
pub use provider::{
    GuestProvider, GuestProviderCallback, GuestProviderExecution, PROVIDER_CATALOG_SERVICE,
    ProviderCallContext, ProviderCatalogService, ProviderContributionRegistration,
};
mod sessions;
pub use commands::{
    HUMAN_COMMANDS_SERVICE, HumanCommandArgument, HumanCommandDescriptor, HumanCommandInvocation,
    HumanCommandRegistration, HumanCommandsService,
};
mod tool_invocation;
mod tools;
pub use tools::{
    TOOL_CATALOG_SERVICE, ToolCatalogDescriptor, ToolCatalogMutation, ToolCatalogRegistration,
    ToolCatalogService,
};
mod observation;
mod process;
use process::OwnedProcess;
mod runtime;
pub use observation::{SessionObservationRegistration, SessionObservationService};
mod agent;
mod prompt;
mod state;
pub use agent::{
    AGENT_RUNTIME_SERVICE, AgentInterceptionRegistration, AgentInterceptionService,
    AgentProfileRegistration, AgentRuntimeService, GuestAgentBackgroundHint, GuestAgentIsolation,
    GuestAgentProfile, GuestAgentRequirements,
};

pub(crate) mod bindings;
/// Owned types from the exact current Session Observation WIT contract.
pub mod session_observation {
    pub use super::bindings::mimir::observations::session_observation::*;
}

/// Owned Tool Catalog values from the exact current WIT contract.
pub mod tool_catalog {
    pub use super::bindings::mimir::tool_catalog::tool_catalog::*;
}

/// Owned Human Command descriptor values from the exact current WIT contract.
pub mod human_commands {
    pub use super::bindings::mimir::commands::human_commands::*;
}

/// Owned values returned by guest Human Command callbacks.
pub mod human_command_handler {
    pub use super::bindings::exports::mimir::commands::human_command_handler::{
        CommandOutcome as Outcome, CommandRequest as Request,
    };
}

/// Owned values passed to guest lazy-skill callbacks.
pub mod prompt_context_handler {
    pub use super::bindings::exports::mimir::prompt::lazy_skill_handler::PromptRequest as Request;
}

pub use session_observation::{Observation as GuestObservation, Source as GuestObservationSource};

/// Owned values from the exact Agent Interception WIT contract.
pub mod agent_types {
    pub use super::bindings::mimir::agent::agent_types::*;
}

/// Owned Model Provider contribution values from the current WIT contract.
pub mod provider_catalog {
    pub use super::bindings::mimir::model_provider::provider_catalog::*;
}

/// Owned values returned by guest Model Provider callbacks.
pub mod provider_handler {
    pub use super::bindings::exports::mimir::model_provider::provider_handler::*;

    pub use super::bindings::mimir::model::model_runtime::Terminal;
}

use bindings::mimir::{
    agents::agent_runtime as host_agent_runtime, host::process as host_process,
    mcp::mcp_runtime as host_mcp_runtime, model::model_runtime as host_model_runtime,
};

const DEFAULT_ACTIVATION_TIMEOUT: Duration = Duration::from_secs(30);

const GUEST_ACTOR_QUEUE_CAPACITY: usize = 64;
const MAX_LINEAR_MEMORY_BYTES: usize = 64 * 1024 * 1024;
const MAX_TABLE_ELEMENTS: usize = 100_000;
const MAX_CORE_INSTANCES: usize = 100;
const MAX_MEMORIES: usize = 4;
const MAX_TABLES: usize = 4;

/// The carrier stages that can reject a package before or during mounting.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CarrierStage {
    Runtime,
    Compilation,
    Linking,
    Instantiation,
}

impl CarrierStage {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Runtime => "runtime",
            Self::Compilation => "compilation",
            Self::Linking => "linking",
            Self::Instantiation => "instantiation",
        }
    }
}

/// One package-attributed carrier failure.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CarrierDiagnostic {
    pub stage: CarrierStage,
    pub package_path: PathBuf,
    pub plugin_id: String,
    pub message: String,
}

impl CarrierDiagnostic {
    fn new(package: &Package, stage: CarrierStage, message: impl Into<String>) -> Self {
        Self {
            stage,
            package_path: package.package_path.clone(),
            plugin_id: package.id.clone(),
            message: message.into(),
        }
    }

    #[must_use]
    pub fn attributed(&self, frontend: crate::Frontend) -> String {
        format!(
            "plugin={} path={} frontend={} stage={}: {}",
            self.plugin_id,
            self.package_path.display(),
            frontend.as_str(),
            self.stage.as_str(),
            self.message
        )
    }
}

impl fmt::Display for CarrierDiagnostic {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "plugin {} at {} failed during {}: {}",
            self.plugin_id,
            self.package_path.display(),
            self.stage.as_str(),
            self.message
        )
    }
}

impl std::error::Error for CarrierDiagnostic {}

struct RuntimeCounters {
    compilations: AtomicUsize,
    live_instances: AtomicUsize,

    delivered_observations: AtomicUsize,
    services: tokio::sync::watch::Sender<usize>,
}

impl Default for RuntimeCounters {
    fn default() -> Self {
        Self {
            compilations: AtomicUsize::new(0),
            live_instances: AtomicUsize::new(0),
            delivered_observations: AtomicUsize::new(0),
            services: tokio::sync::watch::channel(0).0,
        }
    }
}

/// Process-owned Wasmtime state and behaviorless compiled-artifact cache.
///
/// The cache key is the artifact content fingerprint. Stores, bindings,
/// activation scopes, and instances are never inserted into it.
pub struct PluginRuntime {
    cache_warning: Option<String>,
    engine: Engine,
    cache: Mutex<HashMap<[u8; 32], Arc<component::Component>>>,
    counters: Arc<RuntimeCounters>,

    activation_timeout: Option<Duration>,
}

impl fmt::Debug for PluginRuntime {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("PluginRuntime")
            .field("cached_artifacts", &self.cached_artifact_count())
            .field("compilations", &self.compilation_count())
            .field("live_instances", &self.live_instance_count())
            .finish()
    }
}

/// A shareable, behaviorless factory for one validated compiled artifact.
#[derive(Clone)]
pub struct InstanceFactory {
    engine: Engine,
    component: Arc<component::Component>,
    counters: Arc<RuntimeCounters>,
    package: Package,
    fingerprint: [u8; 32],
    imports: Arc<[HostImport]>,

    activation_timeout: Option<Duration>,
}

type GuestPre = component::InstancePre<GuestStore>;

// Optional callbacks are checked before initialization and loaded from the sole instance.
macro_rules! optional_exports {
    ($($field:ident $(($point:ident))?: $package:ident::$module:ident = $interface:literal {
        $($function:literal: $params:ty => $result:ty),+ $(,)?
    }),+ $(,)?) => {
        #[derive(Clone)]
        struct OptionalExports {
            $($field: Option<bindings::exports::mimir::$package::$module::Guest>,)+
        }
        impl OptionalExports {
            fn interfaces() -> &'static [&'static str] {
                &[$($interface),+]
            }
            fn interceptor_name(point: agent_types::Point) -> &'static str {
                match point { $($(agent_types::Point::$point => $interface,)?)+ }
            }
            fn validate(pre: &GuestPre) -> Result<(), String> {
                $(if has_export(pre, $interface) {
                    $(check_export::<$params, $result>(pre, Some($interface), $function)?;)+
                })+
                Ok(())
            }
            fn present(pre: &GuestPre) -> HashSet<&'static str> {
                [$($interface),+].into_iter().filter(|name| has_export(pre, name)).collect()
            }
            fn new(pre: &GuestPre, store: &mut Store<GuestStore>, raw: &component::Instance) -> wasmtime::Result<Self> {
                Ok(Self {
                    $($field: has_export(pre, $interface)
                        .then(|| bindings::exports::mimir::$package::$module::GuestIndices::new(pre)?.load(&mut *store, raw))
                        .transpose()?,)+
                })
            }
            $(fn $field(&self) -> wasmtime::Result<&bindings::exports::mimir::$package::$module::Guest> {
                self.$field.as_ref().ok_or_else(|| wasmtime::format_err!("missing callback export `{}`", $interface))
            })+
        }
    };
}

type CallContext = Resource<bindings::mimir::plugin_core::plugin_runtime::CallContext>;

type AgentCallback = Resource<bindings::mimir::agent::agent_handlers::AgentInterceptor>;
type CommandCallback = Resource<bindings::mimir::commands::command_handlers::HumanCommand>;
type SkillCallback = Resource<bindings::mimir::prompt::skill_handlers::LazySkill>;
type ProviderCallback = Resource<bindings::mimir::model_provider::provider_handlers::Provider>;
optional_exports! {
    service: services::service_handler = "mimir:services/service-handler@1.0.0" {
        "run": (CallContext, String, agent_types::JsonValue) => (Result<(), String>,),
    },
    human_command: commands::human_command_handler = "mimir:commands/human-command-handler@1.0.0" {
        "get-handler": () => (CommandCallback,),
        "execute-command": (CommandCallback, CallContext, human_command_handler::Request) => (Result<human_command_handler::Outcome, String>,),
    },
    provider: model_provider::provider_handler = "mimir:model-provider/provider-handler@1.0.0" {
        "get-provider": () => (ProviderCallback,),
        "infer": (ProviderCallback, CallContext, provider_handler::Invocation, agent_types::ModelRequest) => (Result<provider_handler::Response, String>,),
    },
    lazy_skill: prompt::lazy_skill_handler = "mimir:prompt/lazy-skill-handler@1.0.0" {
        "get-handler": () => (SkillCallback,),
        "load-skill": (SkillCallback, CallContext, prompt_context_handler::Request) => (Result<String, String>,),
    },
    turn_input(TurnInput): agent::turn_input_handler = "mimir:agent/turn-input-handler@1.0.0" {
        "intercept-turn-input": (AgentCallback, CallContext, agent_types::TurnInput) => (Result<agent_types::TurnInputOutcome, String>,),
    },
    model_request(ModelRequest): agent::model_request_handler = "mimir:agent/model-request-handler@1.0.0" {
        "intercept-model-request": (AgentCallback, CallContext, agent_types::ModelRequest) => (Result<agent_types::ModelRequestOutcome, String>,),
    },
    model_response_stream(ModelResponseStream): agent::model_response_stream_handler = "mimir:agent/model-response-stream-handler@1.0.0" {
        "intercept-model-response-stream": (AgentCallback, CallContext) => (Result<agent_types::ModelResponseStream, String>,),
    },
    tool_pre_execution(ToolPreExecution): agent::tool_pre_execution_handler = "mimir:agent/tool-pre-execution-handler@1.0.0" {
        "intercept-tool-pre-execution": (AgentCallback, CallContext, agent_types::ToolPreExecution) => (Result<agent_types::ToolPreExecutionOutcome, String>,),
    },
    tool_execution(ToolExecution): agent::tool_execution_handler = "mimir:agent/tool-execution-handler@1.0.0" {
        "intercept-tool-execution": (AgentCallback, CallContext, agent_types::ToolExecution) => (Result<agent_types::ToolResult, String>,),
    },
    tool_post_execution(ToolPostExecution): agent::tool_post_execution_handler = "mimir:agent/tool-post-execution-handler@1.0.0" {
        "intercept-tool-post-execution": (AgentCallback, CallContext, agent_types::ToolPostExecution) => (Result<agent_types::ToolPostExecution, String>,),
    },
    turn_stopping(TurnStopping): agent::turn_stopping_handler = "mimir:agent/turn-stopping-handler@1.0.0" {
        "intercept-turn-stopping": (AgentCallback, CallContext, agent_types::TurnStopping) => (Result<agent_types::TurnStoppingOutcome, String>,),
    },
}
const LIFECYCLE_EXPORT: &str = "mimir:plugin-core/lifecycle@1.0.0";
const SESSION_OBSERVER_EXPORT: &str = "mimir:observations/session-observer@1.0.0";
const TUI_INPUT_EXPORT: &str = "mimir:tui/tui-input-handler@1.0.0";
const COMPLETION_EXPORT: &str = "mimir:tui/completion-handler@1.0.0";

fn has_export(pre: &GuestPre, name: &str) -> bool {
    pre.component().get_export_index(None, name).is_some()
}

/// Generated export indices check names, but defer signature checks until
/// after instantiation. Validate the typed callbacks before initializers run.
fn check_export<Params, Return>(
    pre: &GuestPre,
    interface: Option<&str>,
    name: &str,
) -> Result<(), String>
where
    Params: component::ComponentNamedList + component::Lower,
    Return: component::ComponentNamedList + component::Lift,
{
    let instance = interface
        .map(|interface| {
            pre.component()
                .get_export_index(None, interface)
                .ok_or_else(|| format!("missing export `{interface}`"))
        })
        .transpose()?;
    let (item, _) = pre
        .component()
        .get_export(instance.as_ref(), name)
        .ok_or_else(|| {
            format!(
                "missing export `{name}` in {}",
                interface.unwrap_or("component")
            )
        })?;
    let component::types::ComponentItem::ComponentFunc(function) = item else {
        return Err(format!("export `{name}` must be a function"));
    };
    function
        .typecheck::<Params, Return>(&pre.instance_type())
        .map_err(|error| format!("invalid export `{name}`: {error:#}"))
}

fn validate_exports(pre: &GuestPre) -> Result<(), String> {
    let supported = || {
        OptionalExports::interfaces().iter().copied().chain([
            LIFECYCLE_EXPORT,
            SESSION_OBSERVER_EXPORT,
            TUI_INPUT_EXPORT,
            COMPLETION_EXPORT,
        ])
    };
    for (name, _) in pre.component().component_type().exports(pre.engine()) {
        if name.starts_with("mimir:")
            && !supported()
                .any(|expected| crate::service_registry::compatible_interface(name, expected))
        {
            return Err(crate::service_registry::unsupported_interface(
                "Mimir callback",
                name,
                supported(),
            ));
        }
    }
    check_export::<(CallContext,), ()>(pre, Some(LIFECYCLE_EXPORT), "activate")?;
    if has_export(pre, SESSION_OBSERVER_EXPORT) {
        check_export::<(CallContext, GuestObservation), ()>(
            pre,
            Some(SESSION_OBSERVER_EXPORT),
            "observe",
        )?;
    }
    OptionalExports::validate(pre)?;
    if has_export(pre, TUI_INPUT_EXPORT) {
        check_export::<
            (
                Resource<tui::wit::InputHandler>,
                CallContext,
                Resource<tui::wit::SurfaceHandle>,
                tui::wit::InputEvent,
            ),
            (Result<tui::wit::Disposition, String>,),
        >(pre, Some(TUI_INPUT_EXPORT), "input")?;
    }
    Ok(())
}

/// Carrier-neutral live model events and their terminal result.
#[derive(Debug)]
pub struct GuestModelStream {
    pub events: tokio::sync::mpsc::Receiver<agent_types::ModelStreamEvent>,
    pub completion: tokio::sync::oneshot::Receiver<Result<(), String>>,
}

/// Once-only asynchronous authority to open the downstream model response.
pub type GuestModelStreamNext = Box<
    dyn FnOnce() -> Pin<Box<dyn Future<Output = Result<GuestModelStream, String>> + Send>> + Send,
>;

/// Once-only asynchronous downstream authority for one tool callback.
pub type GuestToolExecutionNext = Box<
    dyn FnOnce(
            agent_types::ToolExecution,
        )
            -> Pin<Box<dyn Future<Output = Result<agent_types::ToolResult, String>> + Send>>
        + Send,
>;

#[derive(Clone, Default)]
struct MountFailure {
    mount: Arc<Mutex<Weak<MountHandle>>>,
    failure: Arc<Mutex<Option<String>>>,
}

impl MountFailure {
    fn bind(&self, mount: &Arc<MountHandle>) {
        *self.mount.lock().expect("mount failure link is available") = Arc::downgrade(mount);
    }

    fn report(&self, message: String) {
        let mut failure = self.failure.lock().expect("mount failure is available");
        if failure.is_some() {
            return;
        }
        *failure = Some(message.clone());
        drop(failure);
        let mount = self.mount.lock().ok().and_then(|mount| mount.upgrade());
        if let Some(mount) = mount {
            tokio::spawn(async move {
                tokio::task::yield_now().await;
                mount.carrier_failed(message).await;
            });
        }
    }

    fn ensure_healthy(&self) -> Result<(), String> {
        match self
            .failure
            .lock()
            .expect("mount failure is available")
            .as_ref()
        {
            Some(message) => Err(format!("guest Activation carrier has failed: {message}")),
            None => Ok(()),
        }
    }
}

type CurrentMount = Arc<Mutex<Arc<MountHandle>>>;

#[derive(Default)]
struct MountRevision {
    mount: Mutex<Weak<Mutex<Arc<MountHandle>>>>,
    requested: AtomicBool,
    running: AtomicBool,
    activating: AtomicBool,
    error: Mutex<Option<String>>,
    mount_failure: MountFailure,
}
struct MountRevisionActivation {
    revision: Arc<MountRevision>,
    succeeded: bool,
}

impl MountRevisionActivation {
    fn succeed(mut self) {
        self.succeeded = true;
    }
}

impl Drop for MountRevisionActivation {
    fn drop(&mut self) {
        self.revision.finish_activation(self.succeeded);
    }
}

impl MountRevision {
    fn bind(self: &Arc<Self>, mount: &CurrentMount) {
        *self.mount.lock().expect("mount revision link is available") = Arc::downgrade(mount);
        self.schedule();
    }

    async fn bind_if_healthy(self: &Arc<Self>, mount: &CurrentMount) {
        let current = mount
            .lock()
            .expect("current plugin mount is available")
            .clone();
        if current.failure().await.is_some() {
            self.requested.store(false, Ordering::Release);
        } else {
            self.bind(mount);
        }
    }

    fn begin_activation(self: &Arc<Self>) -> MountRevisionActivation {
        self.activating.store(true, Ordering::Release);
        self.requested.store(false, Ordering::Release);
        MountRevisionActivation {
            revision: Arc::clone(self),
            succeeded: false,
        }
    }

    fn finish_activation(self: &Arc<Self>, succeeded: bool) {
        if !succeeded {
            self.requested.store(false, Ordering::Release);
        }
        self.activating.store(false, Ordering::Release);
        if succeeded && self.requested.load(Ordering::Acquire) {
            self.schedule();
        }
    }

    fn request(self: &Arc<Self>, reason: &str) -> Result<(), String> {
        if reason.trim().is_empty() {
            return Err("revision reason must not be empty".to_string());
        }
        if let Some(error) = self
            .error
            .lock()
            .map_err(|_| "mount revision state is unavailable".to_string())?
            .clone()
        {
            return Err(error);
        }
        self.requested.store(true, Ordering::Release);
        if !self.activating.load(Ordering::Acquire) {
            self.schedule();
        }
        Ok(())
    }

    fn schedule(self: &Arc<Self>) {
        let mount = self.mount.lock().ok().and_then(|mount| mount.upgrade());
        let Some(mount) = mount else {
            return;
        };
        if self
            .running
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return;
        }
        let revision = Arc::clone(self);
        tokio::spawn(async move {
            while revision.requested.swap(false, Ordering::AcqRel) {
                let current = mount
                    .lock()
                    .expect("current plugin mount is available")
                    .clone();
                match current.revise().await {
                    Ok(next) => {
                        let next = Arc::new(next);
                        let activation_failed = next.failure().await.is_some();
                        revision.mount_failure.bind(&next);
                        *mount.lock().expect("current plugin mount is available") = next;
                        if activation_failed {
                            revision.requested.store(false, Ordering::Release);
                            break;
                        }
                    }
                    Err(ContextError::RetirementIncomplete { .. }) => {
                        revision.requested.store(true, Ordering::Release);
                        tokio::time::sleep(Duration::from_millis(10)).await;
                    }

                    Err(error) => {
                        *revision
                            .error
                            .lock()
                            .expect("mount revision state is available") = Some(error.to_string());
                        break;
                    }
                }
            }
            revision.running.store(false, Ordering::Release);
            if revision.requested.load(Ordering::Acquire) {
                revision.schedule();
            }
        });
    }
}

/// Cloneable callback handle for one mounted guest interceptor.
#[derive(Clone)]
pub struct GuestInterceptor {
    mount_failure: MountFailure,
    instance: Arc<Mutex<Option<driver::Driver>>>,

    #[cfg(test)]
    admitted_calls: Arc<AtomicUsize>,
}

/// Durable identity of a guest-owned Human Command handler resource.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct GuestHumanCommandCallback(u32);

/// Durable identity of a guest-owned lazy-skill handler resource.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
struct GuestLazySkillCallback(u32);

/// Durable identity of a guest-owned Agent Interceptor handler resource.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct GuestAgentInterceptorCallback(u32);

type GuestRecoveryFuture = Pin<Box<dyn Future<Output = Result<(), String>> + Send + 'static>>;
type GuestRecoveryAction = Box<dyn FnOnce() -> GuestRecoveryFuture + Send + 'static>;

struct GuestRecoveryEntry {
    id: u64,
    description: String,
    recover: GuestRecoveryAction,
}

impl GuestRecoveryEntry {
    fn recover(self) -> impl Future<Output = Result<(), String>> + Send {
        let recovery = (self.recover)();
        async move {
            recovery
                .await
                .map_err(|error| format!("cannot recover {}: {error}", self.description))
        }
    }
}

#[derive(Default)]
struct GuestRecoveryLedger {
    next_id: u64,
    entries: Vec<GuestRecoveryEntry>,
}

impl GuestRecoveryLedger {
    fn push<F, Fut>(&mut self, description: impl Into<String>, recover: F) -> u64
    where
        F: FnOnce() -> Fut + Send + 'static,
        Fut: Future<Output = Result<(), String>> + Send + 'static,
    {
        self.next_id += 1;
        let id = self.next_id;
        self.entries.push(GuestRecoveryEntry {
            id,
            description: description.into(),
            recover: Box::new(move || Box::pin(recover())),
        });
        id
    }

    fn remove(&mut self, id: u64) -> Option<GuestRecoveryEntry> {
        let index = self.entries.iter().position(|entry| entry.id == id)?;
        Some(self.entries.remove(index))
    }
}

const MAX_OWNED_PROCESSES: usize = 64;
fn guest_skill_loader(
    callback: GuestLazySkillCallback,
    name: String,
    guest: GuestInterceptor,
) -> mimir_tools::prompt_context::SkillBodyLoader {
    Arc::new(move |relative_path, context| {
        let guest = guest.clone();
        let request = prompt_context_handler::Request {
            name: name.clone(),
            path: relative_path,
        };
        Box::pin(async move { guest.load_lazy_skill(callback, request, context).await })
    })
}

/// Optional typed export domains loaded from the Activation's sole instance.
struct GuestBindings {
    activate: bindings::exports::mimir::plugin_core::lifecycle::Guest,
    observe: Option<bindings::exports::mimir::observations::session_observer::Guest>,
    callbacks: OptionalExports,
    tui: Option<tui::callback::TuiCallback>,
    completion: Option<tui::completion_callback::CompletionCallback>,
}

impl GuestBindings {
    fn new(
        pre: &GuestPre,
        store: &mut Store<GuestStore>,
        raw: &component::Instance,
    ) -> wasmtime::Result<Self> {
        Ok(Self {
            activate: bindings::exports::mimir::plugin_core::lifecycle::GuestIndices::new(pre)?
                .load(&mut *store, raw)?,
            observe: has_export(pre, SESSION_OBSERVER_EXPORT)
                .then(|| {
                    bindings::exports::mimir::observations::session_observer::GuestIndices::new(
                        pre,
                    )?
                    .load(&mut *store, raw)
                })
                .transpose()?,
            callbacks: OptionalExports::new(pre, store, raw)?,
            tui: None,
            completion: None,
        })
    }
}

struct GuestInstance {
    store: Store<GuestStore>,
    bindings: Arc<GuestBindings>,
    counters: Arc<RuntimeCounters>,
}

impl Drop for GuestInstance {
    fn drop(&mut self) {
        self.counters.live_instances.fetch_sub(1, Ordering::SeqCst);
    }
}

/// One pre-linked, pre-instantiated guest adapted into an ordinary Component.
pub struct GuestComponent {
    plugin_id: String,

    imports: Arc<[HostImport]>,

    factory: InstanceFactory,
    configuration: Arc<str>,
    activation_timeout: Option<Duration>,

    instance: Arc<Mutex<Option<driver::Driver>>>,
    mount_failure: MountFailure,
    revision: Arc<MountRevision>,

    #[cfg(test)]
    admitted_interceptions: Arc<AtomicUsize>,

    observer: Option<GuestObserver>,
}

impl fmt::Debug for GuestComponent {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("GuestComponent")
            .field("plugin_id", &self.plugin_id)
            .finish_non_exhaustive()
    }
}

impl GuestComponent {
    #[must_use]
    pub fn plugin_id(&self) -> &str {
        &self.plugin_id
    }
}

/// Cloneable callback handle for one mounted guest observer.
#[derive(Clone)]
pub struct GuestObserver {
    instance: Arc<Mutex<Option<driver::Driver>>>,
    mount_failure: MountFailure,

    counters: Arc<RuntimeCounters>,
}

impl GuestObserver {
    /// Fails and recovers the owning Activation after an observation reliability breach.
    pub fn fail(&self, message: impl Into<String>) {
        self.mount_failure.report(message.into());
    }

    pub async fn observe(&self, observation: GuestObservation) -> Result<(), String> {
        self.mount_failure.ensure_healthy()?;
        let endpoint = self
            .instance
            .lock()
            .map_err(|_| "guest observer unavailable".to_string())?
            .as_ref()
            .map(|driver| driver.endpoint.clone())
            .ok_or_else(|| "guest observer retired".to_string())?;
        endpoint
            .call(
                driver::Invocation {
                    point: "observation",
                    ..Default::default()
                },
                move |bindings, accessor, context| {
                    Box::pin(async move {
                        let observe = bindings
                            .observe
                            .as_ref()
                            .ok_or_else(|| wasmtime::format_err!("missing observe export"))?;
                        observe.call_observe(accessor, context, observation).await?;
                        Ok(Ok(()))
                    })
                },
            )
            .await?;
        self.counters
            .delivered_observations
            .fetch_add(1, Ordering::SeqCst);
        Ok(())
    }
}

struct GuestLease {
    instance: Arc<Mutex<Option<driver::Driver>>>,
    factory: InstanceFactory,
    configuration: Arc<str>,
}

impl GuestLease {
    async fn initialize(
        &self,
        activation: GuestActivation,
        deadline: Option<tokio::time::Instant>,
    ) -> Result<(), BoxError> {
        let failure = activation.mount_failure.clone();
        let instance = self
            .factory
            .create_instance(self.configuration.to_string(), Some(activation))
            .await?;
        let driver = driver::Driver::start(instance, failure);
        let endpoint = driver.endpoint.clone();
        *self
            .instance
            .lock()
            .map_err(|_| std::io::Error::other("guest execution unavailable"))? = Some(driver);
        endpoint
            .call(
                driver::Invocation {
                    point: "activation",
                    deadline,
                    ..Default::default()
                },
                move |bindings, accessor, context| {
                    Box::pin(async move {
                        let lazy_skill = if let Some(guest) = &bindings.callbacks.lazy_skill {
                            Some(GuestLazySkillCallback(
                                guest.call_get_handler(accessor).await?.rep(),
                            ))
                        } else {
                            None
                        };
                        let human_command = if let Some(guest) = &bindings.callbacks.human_command {
                            Some(GuestHumanCommandCallback(
                                guest.call_get_handler(accessor).await?.rep(),
                            ))
                        } else {
                            None
                        };
                        let model_provider = if let Some(guest) = &bindings.callbacks.provider {
                            Some(GuestProviderCallback(
                                guest.call_get_provider(accessor).await?.rep(),
                            ))
                        } else {
                            None
                        };
                        accessor.with(|mut access| {
                            *access
                                .get()
                                .activation()
                                .contribution_handlers
                                .lock()
                                .expect("guest contribution handlers available") =
                                GuestContributionHandlers {
                                    lazy_skill,
                                    human_command,
                                    model_provider,
                                };
                        });
                        bindings.activate.call_activate(accessor, context).await?;
                        Ok(Ok(()))
                    })
                },
            )
            .await
            .map_err(|error| Box::new(std::io::Error::other(error)) as BoxError)
    }
}

/// Session-owned handle for one mounted guest.
pub struct MountedPlugin {
    plugin_id: String,
    mount: CurrentMount,
}

impl MountedPlugin {
    pub async fn new(plugin_id: String, mount: MountHandle, component: &GuestComponent) -> Self {
        let current = Arc::new(mount);
        component.mount_failure.bind(&current);
        let mount = Arc::new(Mutex::new(current));
        component.revision.bind_if_healthy(&mount).await;
        Self { plugin_id, mount }
    }

    #[must_use]
    pub fn plugin_id(&self) -> &str {
        &self.plugin_id
    }

    #[must_use]
    ///
    /// # Panics
    ///
    /// Panics if the current mount mutex is poisoned.
    pub fn mount(&self) -> Arc<MountHandle> {
        self.mount
            .lock()
            .expect("current plugin mount is available")
            .clone()
    }

    pub async fn carrier_failed(&self, message: impl Into<String>) {
        self.mount().carrier_failed(message).await;
    }
}

#[cfg(test)]
pub(crate) mod contract_tests;

#[cfg(test)]
mod mount_revision_tests;

#[cfg(test)]
mod agent_runtime_guest_contract_tests;

#[cfg(test)]
mod mcp_runtime_guest_contract_tests;

#[cfg(test)]
mod model_runtime_guest_contract_tests;

#[cfg(all(test, unix))]
mod host_process_tests;

pub use tool_invocation::{ToolCallContext, ToolInvocation};
