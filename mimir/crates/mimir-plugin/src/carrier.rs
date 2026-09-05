use std::{
    cell::RefCell,
    collections::{HashMap, HashSet, VecDeque},
    fmt, fs,
    future::Future,
    io::{Read, Write},
    path::{Path, PathBuf},
    pin::Pin,
    process::{Child, Command, ExitStatus, Stdio},
    sync::{
        Arc, Condvar, Mutex, Weak,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
        mpsc::{self, Receiver, SyncSender, TryRecvError, TrySendError},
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
    Config, Engine, Store, StoreLimits, StoreLimitsBuilder, UpdateDeadline,
    component::{self, Resource},
};

use crate::{
    Package,
    agent_runtime::{
        AgentRun, AgentRunBrief, AgentRunCallContext, AgentRunContinuation, AgentRunObservation,
        AgentRunOutcome, AgentRunRequest, AgentRunService, AgentRunStatus,
    },
    foundation::{
        DiagnosticsService, OperationContext, PLUGIN_RUNTIME_SERVICE, PLUGIN_STATE_SERVICE,
        PROMPT_CONTEXT_SERVICE,
    },
    host_system::{HOST_SYSTEM_SERVICE, HostSystemService, HostSystemState},
    mcp_runtime::{
        MCP_RUNTIME_MAX_OWNED_OPERATIONS, MCP_RUNTIME_SERVICE, McpOperation, McpPull, McpRequest,
        McpResponse, McpRuntimeService, McpTerminal,
    },
    model_runtime::{
        MODEL_RUNTIME_MAX_CONCURRENT_INFERENCES, MODEL_RUNTIME_SERVICE, ModelInference, ModelPull,
        ModelRuntimeService, ModelTerminal,
    },
    service_registry::{HostImport, inspect_imports, requirements},
    state::{
        PluginStateService, StateCursor, StateError, StateMutation, StateMutationResult, StateScope,
    },
};

use crate::tui::{
    Emphasis, HostSlot, PanelRole, ResponsiveScenes, SceneBlock, SceneBounds, SceneLine,
    SceneSnapshot, SceneSpan, SurfaceContribution, SurfaceKind, SurfaceRefresh, TUI_BROKER_SERVICE,
    Tone, TuiBrokerService, TuiOwner,
};

mod store;
mod tui;
pub(crate) use store::GuestStore;
use store::{GuestActivation, GuestContributionHandlers};
mod activation;
mod callbacks;
mod commands;
mod compilation;
mod mcp;
mod model;
pub use commands::{
    HUMAN_COMMANDS_SERVICE, HumanCommandArgument, HumanCommandDescriptor, HumanCommandRegistration,
    HumanCommandsService,
};
mod tools;
pub use tools::{
    TOOL_CATALOG_SERVICE, ToolCatalogDescriptor, ToolCatalogMutation, ToolCatalogRegistration,
    ToolCatalogService,
};
mod observation;
mod process;
mod runtime;
pub use observation::{SessionObservationRegistration, SessionObservationService};
mod agent;
mod prompt;
mod state;
pub use agent::{
    AGENT_RUNTIME_SERVICE, AgentInterceptionRegistration, AgentInterceptionService,
    AgentProfileRegistration, AgentRuntimeService, GuestAgentBackgroundHint, GuestAgentIsolation,
    GuestAgentProfile,
};

mod generated_bindings;
pub(crate) use generated_bindings::contract as bindings;
/// Owned types from the exact current Session Observation WIT contract.
pub mod session_observation {
    pub use super::bindings::mimir::plugin::session_observation::*;
}

/// Owned Tool Catalog values from the exact current WIT contract.
pub mod tool_catalog {
    pub use super::bindings::mimir::plugin::tool_catalog::*;
}

/// Owned Human Command descriptor values from the exact current WIT contract.
pub mod human_commands {
    pub use super::bindings::mimir::plugin::human_commands::*;
}

/// Owned values returned by guest Human Command callbacks.
pub mod human_command_handler {
    pub use super::bindings::exports::mimir::plugin::human_command_handler::{
        CommandOutcome as Outcome, CommandRequest as Request,
    };
}

/// Owned values passed to guest lazy-skill callbacks.
pub mod prompt_context_handler {
    pub use super::bindings::exports::mimir::plugin::lazy_skill_handler::PromptRequest as Request;
}

pub use session_observation::{Observation as GuestObservation, Source as GuestObservationSource};

/// Owned values from the exact Agent Interception WIT contract.
pub mod agent_types {
    pub use super::bindings::mimir::plugin::agent_types::*;
}

use bindings::mimir::plugin::{
    agent_runtime as host_agent_runtime, mcp_runtime as host_mcp_runtime,
    model_runtime as host_model_runtime, process as host_process,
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

#[derive(Default)]
struct RuntimeCounters {
    compilations: AtomicUsize,
    live_instances: AtomicUsize,

    delivered_observations: AtomicUsize,
}

/// Process-owned Wasmtime state and behaviorless compiled-artifact cache.
///
/// The cache key is the artifact content fingerprint. Stores, bindings,
/// activation scopes, and instances are never inserted into it.
pub struct PluginRuntime {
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
    ($($field:ident $(($point:ident))?: $module:ident = $interface:literal {
        $($function:literal: $params:ty => $result:ty),+ $(,)?
    }),+ $(,)?) => {
        struct OptionalExports {
            $($field: Option<bindings::exports::mimir::plugin::$module::Guest>,)+
        }
        impl OptionalExports {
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
                        .then(|| bindings::exports::mimir::plugin::$module::GuestIndices::new(pre)?.load(&mut *store, raw))
                        .transpose()?,)+
                })
            }
            $(fn $field(&self) -> wasmtime::Result<&bindings::exports::mimir::plugin::$module::Guest> {
                self.$field.as_ref().ok_or_else(|| wasmtime::format_err!("missing callback export `{}`", $interface))
            })+
        }
    };
}

type AgentCallback = Resource<bindings::mimir::plugin::callback_handlers::AgentInterceptor>;
type CommandCallback = Resource<bindings::mimir::plugin::callback_handlers::HumanCommand>;
type SkillCallback = Resource<bindings::mimir::plugin::callback_handlers::LazySkill>;
optional_exports! {
    human_command: human_command_handler = "mimir:plugin-runtime/human-command-handler@1.0.0" {
        "get-handler": () => (CommandCallback,),
        "execute-command": (CommandCallback, human_command_handler::Request) => (Result<human_command_handler::Outcome, String>,),
    },
    lazy_skill: lazy_skill_handler = "mimir:plugin-runtime/lazy-skill-handler@1.0.0" {
        "get-handler": () => (SkillCallback,),
        "load-skill": (SkillCallback, prompt_context_handler::Request) => (Result<String, String>,),
    },
    turn_input(TurnInput): turn_input_handler = "mimir:plugin-runtime/turn-input-handler@1.0.0" {
        "intercept-turn-input": (AgentCallback, agent_types::TurnInput) => (Result<agent_types::TurnInputOutcome, String>,),
    },
    model_request(ModelRequest): model_request_handler = "mimir:plugin-runtime/model-request-handler@1.0.0" {
        "intercept-model-request": (AgentCallback, agent_types::ModelRequest) => (Result<agent_types::ModelRequestOutcome, String>,),
    },
    model_response_stream(ModelResponseStream): model_response_stream_handler = "mimir:plugin-runtime/model-response-stream-handler@1.0.0" {
        "intercept-model-response-stream": (AgentCallback,) => (Result<agent_types::ModelStreamPoll, String>,),
    },
    tool_pre_execution(ToolPreExecution): tool_pre_execution_handler = "mimir:plugin-runtime/tool-pre-execution-handler@1.0.0" {
        "intercept-tool-pre-execution": (AgentCallback, agent_types::ToolPreExecution) => (Result<agent_types::ToolPreExecutionOutcome, String>,),
    },
    tool_execution(ToolExecution): tool_execution_handler = "mimir:plugin-runtime/tool-execution-handler@1.0.0" {
        "intercept-tool-execution": (AgentCallback, agent_types::ToolExecution) => (Result<agent_types::ToolResult, String>,),
    },
    tool_post_execution(ToolPostExecution): tool_post_execution_handler = "mimir:plugin-runtime/tool-post-execution-handler@1.0.0" {
        "intercept-tool-post-execution": (AgentCallback, agent_types::ToolPostExecution) => (Result<agent_types::ToolPostExecution, String>,),
    },
    turn_stopping(TurnStopping): turn_stopping_handler = "mimir:plugin-runtime/turn-stopping-handler@1.0.0" {
        "intercept-turn-stopping": (AgentCallback, agent_types::TurnStopping) => (Result<agent_types::TurnStoppingOutcome, String>,),
    },
}
const TUI_INPUT_EXPORT: &str = "mimir:plugin-runtime/tui-input-handler@1.0.0";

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

fn validate_exports(pre: &GuestPre, imports: &[HostImport]) -> Result<(), String> {
    check_export::<(), ()>(pre, None, "activate")?;
    if has_export(pre, "observe") || imports.contains(&HostImport::SessionObservation) {
        check_export::<(), ()>(pre, None, "observe")?;
    }
    OptionalExports::validate(pre)?;
    if has_export(pre, TUI_INPUT_EXPORT) {
        check_export::<
            (
                Resource<tui::wit::InputHandler>,
                Resource<tui::wit::SurfaceHandle>,
                tui::wit::InputEvent,
            ),
            (Result<tui::wit::Disposition, String>,),
        >(pre, Some(TUI_INPUT_EXPORT), "input")?;
    }
    Ok(())
}

/// Synchronous downstream pull available only during one guest model-stream callback.
pub type GuestModelStreamNext =
    Arc<dyn Fn() -> Result<agent_types::ModelStreamPoll, String> + Send + Sync>;

/// Synchronous downstream authority available only during a guest tool-execution callback.
pub type GuestToolExecutionNext = Arc<
    dyn Fn(agent_types::ToolExecution) -> Result<agent_types::ToolResult, String> + Send + Sync,
>;

#[derive(Clone, Default)]
struct MountFailure {
    mount: Arc<Mutex<Weak<MountHandle>>>,
    failed: Arc<AtomicBool>,
}

impl MountFailure {
    fn bind(&self, mount: &Arc<MountHandle>) {
        *self.mount.lock().expect("mount failure link is available") = Arc::downgrade(mount);
    }

    fn report(&self, message: String) {
        self.failed.store(true, Ordering::SeqCst);
        let mount = self.mount.lock().ok().and_then(|mount| mount.upgrade());
        if let Some(mount) = mount {
            tokio::spawn(async move {
                tokio::task::yield_now().await;
                mount.carrier_failed(message).await;
            });
        }
    }

    fn ensure_healthy(&self) -> Result<(), String> {
        if self.failed.load(Ordering::SeqCst) {
            Err("guest Activation carrier has failed".to_string())
        } else {
            Ok(())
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

struct GuestInvocation<T> {
    outcome: Result<T, String>,
    trap: Option<String>,
}

impl<T> GuestInvocation<T> {
    #[expect(
        clippy::needless_pass_by_value,
        reason = "the error adapter consumes the failed operation outcome and is used at owned error conversion boundaries"
    )]
    fn trapped(point: &str, error: wasmtime::Error) -> Self {
        let message = format!("guest {point} trapped: {error:#}");
        Self {
            outcome: Err(message.clone()),
            trap: Some(message),
        }
    }
}

thread_local! {
    static ACTIVE_GUEST_ACTIVATIONS: RefCell<HashSet<String>> = RefCell::new(HashSet::new());
}

struct GuestActivationGuard(String);

impl GuestActivationGuard {
    fn is_active(activation_id: &str) -> bool {
        ACTIVE_GUEST_ACTIVATIONS.with(|active| active.borrow().contains(activation_id))
    }

    fn enter(activation_id: String) -> Result<Self, String> {
        let inserted = ACTIVE_GUEST_ACTIVATIONS
            .with(|active| active.borrow_mut().insert(activation_id.clone()));
        inserted
            .then_some(Self(activation_id))
            .ok_or_else(|| "same-Activation synchronous re-entry is not allowed".to_string())
    }
}

impl Drop for GuestActivationGuard {
    fn drop(&mut self) {
        ACTIVE_GUEST_ACTIVATIONS.with(|active| {
            active.borrow_mut().remove(&self.0);
        });
    }
}

/// Cloneable callback handle for one mounted guest interceptor.
#[derive(Clone)]
pub struct GuestInterceptor {
    mount_failure: MountFailure,
    instance: Arc<Mutex<Option<GuestInstance>>>,

    activation_id: String,

    runtime: tokio::runtime::Handle,

    admission: Arc<tokio::sync::Mutex<()>>,

    actor_queue: Arc<tokio::sync::Semaphore>,

    gate: mimir_runtime::UseGate,

    #[cfg(test)]
    admitted_calls: Arc<AtomicUsize>,
    next_operation: Arc<AtomicU64>,

    interrupt: GuestInterrupt,
}

struct GuestCallCompletion {
    done: Mutex<bool>,
    settled: Condvar,
}

impl GuestCallCompletion {
    fn new() -> Self {
        Self {
            done: Mutex::new(false),
            settled: Condvar::new(),
        }
    }

    fn complete(&self) {
        if let Ok(mut done) = self.done.lock() {
            *done = true;
            self.settled.notify_all();
        }
    }

    fn wait(&self) {
        let Ok(mut done) = self.done.lock() else {
            return;
        };
        while !*done {
            let Ok(next) = self.settled.wait(done) else {
                return;
            };
            done = next;
        }
    }
}

struct GuestCallWorkerGuard(Arc<GuestCallCompletion>);

impl Drop for GuestCallWorkerGuard {
    fn drop(&mut self) {
        self.0.complete();
    }
}

struct GuestCallbackGuard(Arc<AtomicUsize>);

impl GuestCallbackGuard {
    fn new(active: Arc<AtomicUsize>) -> Self {
        active.fetch_add(1, Ordering::AcqRel);
        Self(active)
    }
}

impl Drop for GuestCallbackGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

struct GuestCallGuard {
    interrupt: GuestInterrupt,
    completion: Arc<GuestCallCompletion>,
    armed: bool,
}

impl GuestCallGuard {
    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for GuestCallGuard {
    fn drop(&mut self) {
        if self.armed {
            self.interrupt.interrupt();
            self.completion.wait();
        }
    }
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
    recover: Option<GuestRecoveryAction>,
}

impl GuestRecoveryEntry {
    async fn recover(mut self) -> Result<(), String> {
        let recover = self
            .recover
            .take()
            .expect("guest recovery entry runs exactly once");
        recover()
            .await
            .map_err(|error| format!("cannot recover {}: {error}", self.description))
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
            recover: Some(Box::new(move || Box::pin(recover()))),
        });
        id
    }

    fn remove(&mut self, id: u64) -> Option<GuestRecoveryEntry> {
        let index = self.entries.iter().position(|entry| entry.id == id)?;
        Some(self.entries.remove(index))
    }
}

struct GuestRegistration {
    generation: u64,
    recovery_id: u64,

    _callback_rep: u32,
}

const MAX_OWNED_PROCESSES: usize = 64;
const PROCESS_IO_CHUNK_BYTES: usize = 8 * 1024;
const MAX_PROCESS_IO_BYTES: usize = 64 * 1024;
const MAX_PROCESS_OUTPUT_BYTES: usize = 1024 * 1024;
const PROCESS_STDIN_QUEUE_CAPACITY: usize = 8;

enum ProcessOutput {
    Data(Vec<u8>),
    LimitExhausted,
}

struct ProcessPipe {
    receiver: Receiver<ProcessOutput>,
    pending: VecDeque<u8>,
    closed: bool,
    limit_exhausted: bool,
    worker: Option<std::thread::JoinHandle<()>>,
}

impl ProcessPipe {
    fn new(reader: impl Read + Send + 'static) -> Self {
        let (sender, receiver) = mpsc::channel();
        let worker = std::thread::spawn(move || {
            let mut reader = reader;
            let mut retained = 0usize;
            let mut limit_reported = false;
            loop {
                let mut chunk = vec![0; PROCESS_IO_CHUNK_BYTES];
                match reader.read(&mut chunk) {
                    Ok(0) | Err(_) => break,
                    Ok(read) => {
                        if retained.saturating_add(read) <= MAX_PROCESS_OUTPUT_BYTES {
                            retained += read;
                            chunk.truncate(read);
                            if sender.send(ProcessOutput::Data(chunk)).is_err() {
                                break;
                            }
                        } else if !limit_reported {
                            limit_reported = true;
                            if sender.send(ProcessOutput::LimitExhausted).is_err() {
                                break;
                            }
                        }
                    }
                }
            }
        });
        Self {
            receiver,
            pending: VecDeque::new(),
            closed: false,
            limit_exhausted: false,
            worker: Some(worker),
        }
    }

    fn read(
        &mut self,
        max_bytes: u64,
    ) -> Result<host_process::StreamRead, host_process::ProcessError> {
        let maximum = usize::try_from(max_bytes)
            .unwrap_or(usize::MAX)
            .min(MAX_PROCESS_IO_BYTES);
        while self.pending.len() < maximum && !self.closed && !self.limit_exhausted {
            match self.receiver.try_recv() {
                Ok(ProcessOutput::Data(chunk)) => self.pending.extend(chunk),
                Ok(ProcessOutput::LimitExhausted) => self.limit_exhausted = true,
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => self.closed = true,
            }
        }
        if maximum > 0 && !self.pending.is_empty() {
            let count = maximum.min(self.pending.len());
            Ok(host_process::StreamRead::Data(
                self.pending.drain(..count).collect(),
            ))
        } else if self.limit_exhausted {
            Err(host_process::ProcessError::LimitExhausted)
        } else if self.closed {
            Ok(host_process::StreamRead::Closed)
        } else {
            Ok(host_process::StreamRead::Pending)
        }
    }

    fn join(&mut self) -> std::io::Result<()> {
        if let Some(worker) = self.worker.take() {
            worker
                .join()
                .map_err(|_| std::io::Error::other("process output worker panicked"))?;
        }
        Ok(())
    }
}

fn process_input(
    stdin: impl Write + Send + 'static,
) -> (SyncSender<Vec<u8>>, std::thread::JoinHandle<()>) {
    let (sender, receiver) = mpsc::sync_channel::<Vec<u8>>(PROCESS_STDIN_QUEUE_CAPACITY);
    let worker = std::thread::spawn(move || {
        let mut stdin = stdin;
        for bytes in receiver {
            if stdin.write_all(&bytes).is_err() {
                break;
            }
        }
    });
    (sender, worker)
}

struct OwnedProcess {
    child: Child,
    stdin: Option<SyncSender<Vec<u8>>>,
    stdin_worker: Option<std::thread::JoinHandle<()>>,
    stdout: ProcessPipe,
    stderr: ProcessPipe,
    terminal: Option<ExitStatus>,
    #[cfg(unix)]
    process_group: Option<nix::unistd::Pid>,
}

impl OwnedProcess {
    fn try_wait(&mut self) -> std::io::Result<Option<ExitStatus>> {
        if self.terminal.is_none() {
            self.terminal = self.child.try_wait()?;
        }
        Ok(self.terminal)
    }

    fn cancel(&mut self) -> std::io::Result<()> {
        self.stdin.take();
        #[cfg(unix)]
        if let Some(process_group) = self.process_group {
            match nix::sys::signal::killpg(process_group, nix::sys::signal::Signal::SIGKILL) {
                Ok(()) | Err(nix::errno::Errno::ESRCH) => self.process_group = None,
                Err(error) => return Err(std::io::Error::other(error)),
            }
        }
        #[cfg(not(unix))]
        if self.try_wait()?.is_none() {
            self.child.kill()?;
        }
        if self.terminal.is_none() {
            self.terminal = Some(self.child.wait()?);
        }
        if let Some(worker) = self.stdin_worker.take() {
            worker
                .join()
                .map_err(|_| std::io::Error::other("process input worker panicked"))?;
        }
        self.stdout.join()?;
        self.stderr.join()?;

        Ok(())
    }
}

impl Drop for OwnedProcess {
    fn drop(&mut self) {
        let _ = self.cancel();
    }
}

fn guest_skill_loader(
    callback: GuestLazySkillCallback,
    name: String,
    guest: GuestInterceptor,
) -> mimir_tools::prompt_context::SkillBodyLoader {
    Arc::new(move |relative_path, context| {
        guest.load_lazy_skill(
            callback,
            prompt_context_handler::Request {
                name: name.clone(),
                path: relative_path.map(str::to_string),
            },
            context,
        )
    })
}

struct TrackedPromptContribution {
    contribution: mimir_tools::prompt_context::PromptContribution,
    recovery_id: u64,
}

#[derive(Default)]
struct GuestPromptContributions {
    active: HashMap<u64, TrackedPromptContribution>,
}

impl GuestPromptContributions {
    fn expected(&self, generation: u64) -> Result<&TrackedPromptContribution, String> {
        self.active
            .get(&generation)
            .ok_or_else(|| format!("prompt generation {generation} is not active"))
    }

    fn add(
        &mut self,
        generation: u64,
        contribution: mimir_tools::prompt_context::PromptContribution,
        recovery_id: u64,
    ) {
        self.active.insert(
            generation,
            TrackedPromptContribution {
                contribution,
                recovery_id,
            },
        );
    }

    fn replace(
        &mut self,
        expected: u64,
        generation: u64,
        contribution: mimir_tools::prompt_context::PromptContribution,
        recovery_id: u64,
    ) {
        self.active
            .remove(&expected)
            .expect("replacement was checked while holding the contribution lock");
        self.add(generation, contribution, recovery_id);
    }

    fn remove(&mut self, generation: u64) -> Option<TrackedPromptContribution> {
        self.active.remove(&generation)
    }
}

fn track_prompt_recovery(
    activation: &GuestActivation,
    contribution: &mimir_tools::prompt_context::PromptContribution,
    replaced_recovery: Option<u64>,
) -> Result<u64, String> {
    let registry = activation
        .prompt_context
        .as_ref()
        .expect("declared prompt context service is available")
        .clone();
    let contribution = contribution.clone();
    let generation = contribution.generation().get();
    let mut ledger = activation
        .recovery_ledger
        .lock()
        .map_err(|_| "guest recovery ledger is unavailable".to_string())?;
    if let Some(replaced_recovery) = replaced_recovery {
        ledger
            .remove(replaced_recovery)
            .ok_or_else(|| "prompt generation replacement has no recovery".to_string())?;
    }
    Ok(ledger.push(
        format!("guest prompt generation {generation}"),
        move || async move {
            registry
                .withdraw(&contribution)
                .map_err(|error| error.to_string())
        },
    ))
}

/// Optional typed export domains loaded from the Activation's sole instance.
struct GuestBindings {
    activate: component::TypedFunc<(), ()>,
    observe: Option<component::TypedFunc<(), ()>>,
    callbacks: OptionalExports,
}

impl GuestBindings {
    fn new(
        pre: &GuestPre,
        store: &mut Store<GuestStore>,
        raw: &component::Instance,
    ) -> wasmtime::Result<Self> {
        Ok(Self {
            activate: raw.get_typed_func(&mut *store, "activate")?,
            observe: has_export(pre, "observe")
                .then(|| raw.get_typed_func(&mut *store, "observe"))
                .transpose()?,
            callbacks: OptionalExports::new(pre, store, raw)?,
        })
    }

    fn call_activate(&self, store: &mut Store<GuestStore>) -> wasmtime::Result<()> {
        self.activate.call(store, ())
    }

    fn call_observe(&self, store: &mut Store<GuestStore>) -> wasmtime::Result<()> {
        let observe = self.observe.as_ref().ok_or_else(|| {
            wasmtime::format_err!("Session Observation import requires the observe export")
        })?;
        observe.call(store, ())
    }
}

struct GuestInstance {
    store: Store<GuestStore>,
    bindings: GuestBindings,
    tui_bindings: Option<tui::callback::TuiCallback>,
    counters: Arc<RuntimeCounters>,
}

impl GuestInstance {
    fn shutdown_host_resources(&mut self) -> Vec<String> {
        self.store.data_mut().shutdown_owned_processes()
    }

    fn take_model_inferences(&mut self) -> Vec<ModelInference> {
        self.store.data_mut().take_model_inferences()
    }

    fn take_mcp_operations(&mut self) -> Vec<McpOperation> {
        self.store.data_mut().take_mcp_operations()
    }

    fn take_agent_runs(&mut self) -> Vec<AgentRun> {
        self.store.data_mut().take_agent_runs()
    }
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

    instance: Arc<Mutex<Option<GuestInstance>>>,
    admission: Arc<tokio::sync::Mutex<()>>,
    actor_queue: Arc<tokio::sync::Semaphore>,
    mount_failure: MountFailure,
    revision: Arc<MountRevision>,

    #[cfg(test)]
    admitted_interceptions: Arc<AtomicUsize>,

    observer: Option<GuestObserver>,

    interrupt: GuestInterrupt,
}

#[derive(Clone)]
struct GuestInterrupt {
    engine: Engine,
    interrupted: Arc<AtomicBool>,
}

impl GuestInterrupt {
    fn prepare(&self) {
        self.interrupted.store(false, Ordering::SeqCst);
    }

    fn interrupt(&self) {
        self.interrupted.store(true, Ordering::SeqCst);
        self.engine.increment_epoch();
    }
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
    instance: Arc<Mutex<Option<GuestInstance>>>,
    admission: Arc<tokio::sync::Mutex<()>>,
    interrupt: GuestInterrupt,
    actor_queue: Arc<tokio::sync::Semaphore>,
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
        let actor_slot = Arc::clone(&self.actor_queue)
            .try_acquire_owned()
            .map_err(|_| {
                let message = "guest observation actor queue is full".to_string();
                self.mount_failure.report(message.clone());
                message
            })?;
        let admission = Arc::clone(&self.admission).lock_owned().await;
        self.interrupt.prepare();
        let completion = Arc::new(GuestCallCompletion::new());
        let worker_completion = Arc::clone(&completion);
        let instance = Arc::clone(&self.instance);
        let counters = Arc::clone(&self.counters);
        let task = tokio::task::spawn_blocking(move || {
            let _worker = GuestCallWorkerGuard(worker_completion);
            let _admission = admission;
            let _actor_slot = actor_slot;
            let activation = instance
                .lock()
                .map_err(|_| "guest instance is unavailable".to_string())?
                .as_ref()
                .and_then(|instance| instance.store.data().activation.clone())
                .ok_or_else(|| "guest observer is not active".to_string())?;
            let operation = activation.context.call(
                "observation",
                activation.next_operation.fetch_add(1, Ordering::Relaxed),
                None,
                Arc::clone(&activation.interrupt.interrupted),
                None,
            );

            *activation
                .current_observation
                .lock()
                .map_err(|_| "guest observation state is unavailable".to_string())? =
                Some(observation);
            let outcome = {
                let _callback = GuestCallbackGuard::new(Arc::clone(&activation.active_callbacks));

                let mut instance = instance
                    .lock()
                    .map_err(|_| "guest instance is unavailable".to_string())?;
                let instance = instance
                    .as_mut()
                    .ok_or_else(|| "guest instance has retired".to_string())?;
                instance.store.data_mut().call_context = Some(operation);

                let invocation = match instance.bindings.call_observe(&mut instance.store) {
                    Ok(()) => GuestInvocation {
                        outcome: Ok(()),
                        trap: None,
                    },
                    Err(error) => GuestInvocation::trapped("observation", error),
                };
                instance.store.data_mut().call_context = None;
                invocation
            };
            *activation
                .current_observation
                .lock()
                .map_err(|_| "guest observation state is unavailable".to_string())? = None;
            Ok::<_, String>(outcome)
        });
        let mut guard = GuestCallGuard {
            interrupt: self.interrupt.clone(),
            completion,
            armed: true,
        };
        let outcome = task.await;
        guard.disarm();
        let outcome =
            outcome.map_err(|error| format!("guest observation task failed: {error}"))??;
        let trapped = outcome.trap.is_some();
        if let Some(trap) = outcome.trap {
            self.mount_failure.report(trap);
        }
        match outcome.outcome {
            Ok(()) => {
                counters
                    .delivered_observations
                    .fetch_add(1, Ordering::SeqCst);
                Ok(())
            }
            Err(error) => {
                if !trapped {
                    self.mount_failure
                        .report(format!("guest observation handler failed: {error}"));
                }
                Err(error)
            }
        }
    }
}

struct GuestLease {
    instance: Arc<Mutex<Option<GuestInstance>>>,
    factory: InstanceFactory,
    configuration: Arc<str>,
    interrupt: GuestInterrupt,
}

impl GuestLease {
    fn ensure_instance(&self, activation: Option<GuestActivation>) -> Result<(), BoxError> {
        if self
            .instance
            .lock()
            .map_err(|_| {
                Box::new(std::io::Error::other("guest instance is unavailable")) as BoxError
            })?
            .is_some()
        {
            return Ok(());
        }
        let instance = self
            .factory
            .create_instance(
                self.configuration.to_string(),
                self.interrupt.interrupted.clone(),
                activation,
            )
            .map_err(|error| {
                Box::new(std::io::Error::other(format!(
                    "cannot recreate guest instance: {error}"
                ))) as BoxError
            })?;
        let mut slot = self.instance.lock().map_err(|_| {
            Box::new(std::io::Error::other("guest instance is unavailable")) as BoxError
        })?;
        if slot.is_none() {
            *slot = Some(instance);
        }
        Ok(())
    }

    fn prepare(&self, activation: GuestActivation) -> Result<(), BoxError> {
        let mut instance = self.instance.lock().map_err(|_| {
            Box::new(std::io::Error::other("guest instance is unavailable")) as BoxError
        })?;
        let instance = instance.as_mut().ok_or_else(|| {
            Box::new(std::io::Error::other("guest instance has retired")) as BoxError
        })?;
        instance.store.data_mut().activation = Some(activation);
        Ok(())
    }

    fn activate(&self) -> Result<(), BoxError> {
        let mut instance = self.instance.lock().map_err(|_| {
            Box::new(std::io::Error::other("guest instance is unavailable")) as BoxError
        })?;
        let instance = instance.as_mut().ok_or_else(|| {
            Box::new(std::io::Error::other("guest instance has retired")) as BoxError
        })?;

        let mut discover = || -> wasmtime::Result<GuestContributionHandlers> {
            let lazy_skill = instance
                .bindings
                .callbacks
                .lazy_skill
                .as_ref()
                .map(|guest| guest.call_get_handler(&mut instance.store))
                .transpose()?
                .map(|handler| GuestLazySkillCallback(handler.rep()));
            let human_command = instance
                .bindings
                .callbacks
                .human_command
                .as_ref()
                .map(|guest| guest.call_get_handler(&mut instance.store))
                .transpose()?
                .map(|handler| GuestHumanCommandCallback(handler.rep()));
            Ok(GuestContributionHandlers {
                lazy_skill,
                human_command,
            })
        };
        let handlers = discover().map_err(|error| {
            Box::new(std::io::Error::other(format!(
                "guest handler discovery trapped: {error:#}"
            ))) as BoxError
        })?;
        *instance
            .store
            .data()
            .activation()
            .contribution_handlers
            .lock()
            .map_err(|_| {
                Box::new(std::io::Error::other(
                    "guest contribution handlers are unavailable",
                )) as BoxError
            })? = handlers;
        instance
            .bindings
            .call_activate(&mut instance.store)
            .map_err(|error| {
                Box::new(std::io::Error::other(format!(
                    "guest activation trapped: {error:#}"
                ))) as BoxError
            })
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
mod mount_revision_tests;

#[cfg(test)]
mod agent_runtime_guest_contract_tests;

#[cfg(test)]
mod mcp_runtime_guest_contract_tests;

#[cfg(test)]
mod model_runtime_guest_contract_tests;

#[cfg(all(test, unix))]
mod host_process_tests;
