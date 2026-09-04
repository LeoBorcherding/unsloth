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
    Tone, TuiBrokerService, TuiDiagnostic, TuiOwner,
};

mod generated {
    wasmtime::component::bindgen!({
        path: "wit",
        world: "component",
    });
}

pub(crate) mod bindings {
    pub use super::generated::{Component as Plugin, ComponentPre as PluginPre};

    pub mod mimir {
        pub use super::super::generated::mimir::plugin_runtime as plugin;
    }

    pub mod exports {
        pub mod mimir {
            pub use super::super::super::generated::exports::mimir::plugin_runtime as plugin;
        }
    }
}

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
    pub use super::bindings::exports::mimir::plugin::contributions::{
        CommandOutcome as Outcome, CommandRequest as Request,
    };
}

/// Owned values passed to guest lazy-skill callbacks.
pub mod prompt_context_handler {
    pub use super::bindings::exports::mimir::plugin::contributions::PromptRequest as Request;
}

pub use session_observation::{Observation as GuestObservation, Source as GuestObservationSource};

/// Owned values from the exact Agent Interception WIT contract.
pub mod agent_interception {
    pub use super::bindings::exports::mimir::plugin::agent_interceptor::*;
}

use bindings::mimir::plugin::{
    agent_interception as host_agent_interception, agent_interceptor as host_agent_interceptor,
    agent_runtime as host_agent_runtime, mcp_runtime as host_mcp_runtime,
    model_runtime as host_model_runtime, process as host_process,
};

const DEFAULT_ACTIVATION_FUEL: u64 = 100_000_000;

const MIN_INSTANTIATION_FUEL: u64 = 1_000_000;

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

    activation_fuel: u64,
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

impl PluginRuntime {
    pub fn new() -> Result<Self, String> {
        Self::with_activation_fuel(DEFAULT_ACTIVATION_FUEL)
    }

    pub(crate) fn with_activation_fuel(activation_fuel: u64) -> Result<Self, String> {
        Self::with_activation_limits(activation_fuel, None)
    }

    #[cfg(test)]
    pub(crate) fn with_activation_timeout(activation_timeout: Duration) -> Result<Self, String> {
        Self::with_activation_limits(u64::MAX, Some(activation_timeout))
    }

    fn with_activation_limits(
        activation_fuel: u64,
        activation_timeout: Option<Duration>,
    ) -> Result<Self, String> {
        let mut config = Config::new();
        config
            .wasm_component_model(true)
            .consume_fuel(true)
            .epoch_interruption(true);
        let engine = Engine::new(&config).map_err(|error| error.to_string())?;
        Ok(Self {
            engine,
            cache: Mutex::new(HashMap::new()),
            counters: Arc::new(RuntimeCounters::default()),
            activation_fuel,
            activation_timeout,
        })
    }

    /// Validates and compiles exactly the bytes selected by the package plan.
    pub fn compile(&self, package: &Package) -> Result<InstanceFactory, CarrierDiagnostic> {
        let bytes = fs::read(&package.artifact).map_err(|error| {
            CarrierDiagnostic::new(
                package,
                CarrierStage::Compilation,
                format!(
                    "cannot read artifact {}: {error}",
                    package.artifact.display()
                ),
            )
        })?;
        self.compile_bytes(package, &bytes)
    }

    fn compile_bytes(
        &self,
        package: &Package,
        bytes: &[u8],
    ) -> Result<InstanceFactory, CarrierDiagnostic> {
        let fingerprint: [u8; 32] = Sha256::digest(bytes).into();
        let mut cache = self.cache.lock().map_err(|_| {
            CarrierDiagnostic::new(
                package,
                CarrierStage::Runtime,
                "compiled artifact cache is unavailable",
            )
        })?;
        let component = if let Some(component) = cache.get(&fingerprint) {
            component.clone()
        } else {
            let component = component::Component::new(&self.engine, bytes).map_err(|error| {
                CarrierDiagnostic::new(
                    package,
                    CarrierStage::Compilation,
                    format!("cannot compile Component Model artifact: {error:#}"),
                )
            })?;
            let component = Arc::new(component);
            cache.insert(fingerprint, component.clone());
            self.counters.compilations.fetch_add(1, Ordering::SeqCst);
            component
        };
        let imports = inspect_imports(&self.engine, &component)
            .map_err(|error| CarrierDiagnostic::new(package, CarrierStage::Linking, error))?;
        let factory = InstanceFactory {
            engine: self.engine.clone(),
            component,
            counters: self.counters.clone(),
            package: package.clone(),
            fingerprint,
            imports: imports.into(),
            activation_fuel: self.activation_fuel,
            activation_timeout: self.activation_timeout,
        };
        factory.preinstantiate()?;
        Ok(factory)
    }

    pub fn cached_artifact_count(&self) -> usize {
        self.cache.lock().map_or(0, |cache| cache.len())
    }

    pub fn compilation_count(&self) -> usize {
        self.counters.compilations.load(Ordering::SeqCst)
    }

    pub fn live_instance_count(&self) -> usize {
        self.counters.live_instances.load(Ordering::SeqCst)
    }

    pub fn delivered_observation_count(&self) -> usize {
        self.counters.delivered_observations.load(Ordering::SeqCst)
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

    activation_fuel: u64,
    activation_timeout: Option<Duration>,
}

type GuestPre = bindings::PluginPre<GuestStore>;

impl fmt::Debug for InstanceFactory {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("InstanceFactory")
            .field("plugin_id", &self.package.id)
            .field("fingerprint", &format_args!("{:02x?}", self.fingerprint))
            .finish_non_exhaustive()
    }
}

impl InstanceFactory {
    pub fn plugin_id(&self) -> &str {
        &self.package.id
    }

    pub fn artifact(&self) -> &Path {
        &self.package.artifact
    }

    pub fn fingerprint(&self) -> [u8; 32] {
        self.fingerprint
    }

    /// Links and instantiates a fresh session-owned guest without ambient WASI.
    pub fn instantiate(&self) -> Result<GuestComponent, CarrierDiagnostic> {
        self.instantiate_with_configuration("{}".to_string())
    }

    pub fn instantiate_with_configuration(
        &self,
        configuration: String,
    ) -> Result<GuestComponent, CarrierDiagnostic> {
        let interrupted = Arc::new(AtomicBool::new(false));
        let instance = Arc::new(Mutex::new(None));

        let actor_queue = Arc::new(tokio::sync::Semaphore::new(GUEST_ACTOR_QUEUE_CAPACITY));

        let mount_failure = MountFailure::default();

        let revision = Arc::new(MountRevision {
            mount_failure: mount_failure.clone(),
            ..MountRevision::default()
        });

        #[cfg(test)]
        let admitted_interceptions = Arc::new(AtomicUsize::new(0));
        let observer = self
            .imports
            .contains(&HostImport::SessionObservation)
            .then(|| GuestObserver {
                instance: Arc::clone(&instance),

                actor_queue: Arc::clone(&actor_queue),
                mount_failure: mount_failure.clone(),
                counters: Arc::clone(&self.counters),
            });
        Ok(GuestComponent {
            plugin_id: self.package.id.clone(),
            imports: Arc::clone(&self.imports),
            factory: self.clone(),
            configuration: configuration.into(),
            activation_timeout: self.activation_timeout,
            instance,

            actor_queue,
            mount_failure,
            revision,

            #[cfg(test)]
            admitted_interceptions,
            observer,
            interrupt: GuestInterrupt {
                engine: self.engine.clone(),
                interrupted,
            },
        })
    }

    fn preinstantiate(&self) -> Result<GuestPre, CarrierDiagnostic> {
        let mut linker = component::Linker::<GuestStore>::new(&self.engine);
        for import in self.imports.iter().copied() {
            let result = import.add_to_linker(&mut linker);
            result.map_err(|error| {
                CarrierDiagnostic::new(
                    &self.package,
                    CarrierStage::Linking,
                    format!("cannot link {}: {error}", import.diagnostic_name()),
                )
            })?;
        }
        let pre = linker.instantiate_pre(&self.component).map_err(|error| {
            CarrierDiagnostic::new(
                &self.package,
                CarrierStage::Linking,
                format!("component imports do not match the exact Mimir world: {error}"),
            )
        })?;
        let bindings = bindings::PluginPre::new(pre);
        bindings.map_err(|error| {
            CarrierDiagnostic::new(
                &self.package,
                CarrierStage::Linking,
                format!("component exports do not match the exact Mimir world: {error}"),
            )
        })
    }

    fn create_instance(
        &self,
        configuration: String,
        interrupted: Arc<AtomicBool>,
        activation: Option<GuestActivation>,
    ) -> Result<GuestInstance, CarrierDiagnostic> {
        let pre = self.preinstantiate()?;
        let callback_interrupted = interrupted.clone();
        let mut store = Store::new(
            &self.engine,
            GuestStore::new(self.package.id.clone(), configuration, activation),
        );
        store.limiter(|state| &mut state.limits);
        store.set_epoch_deadline(1);
        store.epoch_deadline_callback(move |_| {
            Ok(if callback_interrupted.load(Ordering::SeqCst) {
                UpdateDeadline::Interrupt
            } else {
                UpdateDeadline::Continue(1)
            })
        });
        store
            .set_fuel(self.activation_fuel.max(MIN_INSTANTIATION_FUEL))
            .map_err(|error| {
                CarrierDiagnostic::new(
                    &self.package,
                    CarrierStage::Instantiation,
                    format!("cannot assign guest instantiation fuel: {error}"),
                )
            })?;
        let bindings = pre.instantiate(&mut store).map_err(|error| {
            CarrierDiagnostic::new(
                &self.package,
                CarrierStage::Instantiation,
                format!("component instantiation failed: {error:#}"),
            )
        })?;
        self.counters.live_instances.fetch_add(1, Ordering::SeqCst);
        Ok(GuestInstance {
            store,
            bindings,
            counters: self.counters.clone(),
            activation_fuel: self.activation_fuel,
        })
    }
}

type ObservationRetirement = Pin<Box<dyn Future<Output = Result<(), String>> + Send + 'static>>;
type ObservationRegistrar = Arc<
    dyn Fn(String, String, GuestObserver) -> Result<SessionObservationRegistration, String>
        + Send
        + Sync,
>;

/// Carrier-neutral registration adapter provided by the owning session host.
#[derive(Clone)]
pub struct SessionObservationService {
    register: ObservationRegistrar,
}

impl std::fmt::Debug for SessionObservationService {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("SessionObservationService")
            .finish_non_exhaustive()
    }
}

impl SessionObservationService {
    #[must_use]
    pub fn new<F>(register: F) -> Self
    where
        F: Fn(String, String, GuestObserver) -> Result<SessionObservationRegistration, String>
            + Send
            + Sync
            + 'static,
    {
        Self {
            register: Arc::new(register),
        }
    }

    fn register(
        &self,
        plugin_id: String,
        activation: String,
        observer: GuestObserver,
    ) -> Result<SessionObservationRegistration, String> {
        (self.register)(plugin_id, activation, observer)
    }
}

/// Exact inverse retained by the plugin activation ledger for one listener generation.
pub struct SessionObservationRegistration {
    retire: Option<Box<dyn FnOnce() -> ObservationRetirement + Send + 'static>>,
}

impl SessionObservationRegistration {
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

    async fn retire(mut self) -> Result<(), String> {
        let retire = self
            .retire
            .take()
            .expect("observation registration retires exactly once");
        retire().await
    }
}

/// Synchronous downstream pull available only during one guest model-stream callback.
pub type GuestModelStreamNext =
    Arc<dyn Fn() -> Result<agent_interception::ModelStreamPoll, String> + Send + Sync>;

/// Synchronous downstream authority available only during a guest tool-execution callback.
pub type GuestToolExecutionNext = Arc<
    dyn Fn(agent_interception::ToolExecution) -> Result<agent_interception::ToolResult, String>
        + Send
        + Sync,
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

impl GuestInterceptor {
    #[cfg(test)]
    pub(crate) fn admitted_call_count(&self) -> usize {
        self.admitted_calls.load(Ordering::SeqCst)
    }

    #[cfg(test)]
    pub(crate) fn available_actor_slots(&self) -> usize {
        self.actor_queue.available_permits()
    }

    /// Interrupts the currently admitted guest callback, if any.
    pub fn interrupt_call(&self) {
        self.interrupt.interrupt();
    }

    pub async fn retire(&self) -> Result<(), String> {
        let _admission = self.admission.lock().await;
        self.instance
            .lock()
            .map_err(|_| "guest instance is unavailable".to_string())?
            .take();
        Ok(())
    }

    fn invoke<T>(
        &self,
        point: &'static str,
        model_next: Option<GuestModelStreamNext>,
        tool_next: Option<GuestToolExecutionNext>,
        tool_context: Option<mimir_tools::ToolContext>,
        call: impl FnOnce(
            &bindings::exports::mimir::plugin::agent_interceptor::Guest,
            &mut Store<GuestStore>,
        ) -> wasmtime::Result<Result<T, String>>,
    ) -> Result<GuestInvocation<T>, String> {
        let mut instance = self
            .instance
            .lock()
            .map_err(|_| "guest instance is unavailable".to_string())?;
        let instance = instance
            .as_mut()
            .ok_or_else(|| "guest instance has retired".to_string())?;
        instance
            .store
            .set_fuel(instance.activation_fuel)
            .map_err(|error| format!("cannot assign guest interception fuel: {error}"))?;
        let activation = instance
            .store
            .data()
            .activation
            .as_ref()
            .ok_or_else(|| "guest interceptor is not active".to_string())?;
        let model_slot = activation.current_model_response_stream_next.clone();
        let tool_slot = activation.current_tool_execution_next.clone();
        let context_slot = activation.current_tool_context.clone();

        let deadline = tool_context
            .as_ref()
            .and_then(|context| context.invocation_deadline)
            .map(mimir_tools::InvocationDeadline::instant);
        let identity = tool_context
            .as_ref()
            .and_then(|context| context.tool_call_id.as_deref());
        let operation = activation.context.call(
            point,
            self.next_operation.fetch_add(1, Ordering::Relaxed),
            identity,
            Arc::clone(&self.interrupt.interrupted),
            deadline,
        );

        let active_callbacks = Arc::clone(&activation.active_callbacks);
        *model_slot
            .lock()
            .map_err(|_| "guest model-stream downstream authority is unavailable".to_string())? =
            model_next;
        *tool_slot
            .lock()
            .map_err(|_| "guest tool downstream authority is unavailable".to_string())? = tool_next;
        *context_slot
            .lock()
            .map_err(|_| "guest tool invocation context is unavailable".to_string())? =
            tool_context;
        let _callback = GuestCallbackGuard::new(active_callbacks);

        instance.store.data_mut().call_context = Some(operation);

        let guest = instance.bindings.mimir_plugin_runtime_agent_interceptor();
        let (outcome, trap) = match call(guest, &mut instance.store) {
            Ok(outcome) => (
                outcome.map_err(|error| format!("guest {point} failed: {error}")),
                None,
            ),
            Err(error) => {
                let invocation = GuestInvocation::trapped(point, error);
                (invocation.outcome, invocation.trap)
            }
        };
        instance.store.data_mut().invalidate_tool_capabilities();

        instance.store.data_mut().call_context = None;

        let clear_model = model_slot
            .lock()
            .map_err(|_| "guest model-stream downstream authority is unavailable".to_string())
            .map(|mut slot| *slot = None);
        let clear_tool = tool_slot
            .lock()
            .map_err(|_| "guest tool downstream authority is unavailable".to_string())
            .map(|mut slot| *slot = None);
        let clear_context = context_slot
            .lock()
            .map_err(|_| "guest tool invocation context is unavailable".to_string())
            .map(|mut slot| *slot = None);
        let outcome = match outcome {
            Ok(value) => {
                clear_model?;
                clear_tool?;
                clear_context?;
                Ok(value)
            }
            Err(error) => {
                let _ = clear_model;
                let _ = clear_tool;
                let _ = clear_context;
                Err(error)
            }
        };
        Ok(GuestInvocation { outcome, trap })
    }

    async fn invoke_async<T, F>(
        &self,
        point: &'static str,
        model_next: Option<GuestModelStreamNext>,
        tool_next: Option<GuestToolExecutionNext>,
        tool_context: Option<mimir_tools::ToolContext>,
        call: F,
    ) -> Result<T, String>
    where
        T: Send + 'static,
        F: FnOnce(
                &bindings::exports::mimir::plugin::agent_interceptor::Guest,
                &mut Store<GuestStore>,
            ) -> wasmtime::Result<Result<T, String>>
            + Send
            + 'static,
    {
        self.mount_failure.ensure_healthy()?;
        if GuestActivationGuard::is_active(&self.activation_id) {
            let message = "same-Activation synchronous re-entry is not allowed".to_string();
            self.mount_failure.report(message.clone());
            return Err(message);
        }

        let queue_slot = Arc::clone(&self.actor_queue)
            .acquire_owned()
            .await
            .map_err(|_| "guest activation actor queue is closed".to_string())?;

        let admission = Arc::clone(&self.admission).lock_owned().await;

        let use_lease = self.gate.acquire().map_err(|error| error.to_string())?;

        self.interrupt.prepare();
        let completion = Arc::new(GuestCallCompletion::new());
        let worker_completion = Arc::clone(&completion);
        let interceptor = self.clone();
        let task = tokio::task::spawn_blocking(move || {
            let _activation = GuestActivationGuard::enter(interceptor.activation_id.clone())?;
            let _admission = admission;

            let _queue_slot = queue_slot;

            let _use_lease = use_lease;

            #[cfg(test)]
            interceptor.admitted_calls.fetch_add(1, Ordering::SeqCst);
            let _worker = GuestCallWorkerGuard(worker_completion);
            interceptor.invoke(point, model_next, tool_next, tool_context, call)
        });
        let mut guard = GuestCallGuard {
            interrupt: self.interrupt.clone(),
            completion,
            armed: true,
        };
        let invocation = match task.await {
            Ok(Ok(invocation)) => invocation,
            Ok(Err(error)) => {
                guard.disarm();
                self.mount_failure
                    .report(format!("guest {point} carrier failed: {error}"));
                return Err(error);
            }
            Err(error) => {
                guard.disarm();
                let message = format!("guest {point} task failed: {error}");
                self.mount_failure.report(message.clone());
                return Err(message);
            }
        };
        guard.disarm();
        let trapped = invocation.trap.is_some();
        if let Some(trap) = invocation.trap {
            self.mount_failure.report(trap);
        }
        match invocation.outcome {
            Ok(value) => Ok(value),
            Err(error) => {
                if !trapped {
                    self.mount_failure
                        .report(format!("guest {point} handler failed: {error}"));
                }
                Err(error)
            }
        }
    }

    /// Loads a lazy skill through the registry-pinned owning Activation.
    fn load_lazy_skill(
        &self,
        callback: GuestLazySkillCallback,
        request: prompt_context_handler::Request,
        context: mimir_tools::prompt_context::SkillLoadContext,
    ) -> Result<String, String> {
        self.mount_failure.ensure_healthy()?;
        if GuestActivationGuard::is_active(&self.activation_id) {
            return Err("same-Activation synchronous re-entry is not allowed".to_string());
        }

        let guest = self.clone();
        let runtime = self.runtime.clone();
        std::thread::spawn(move || {
            runtime.block_on(guest.load_lazy_skill_async(callback, request, context))
        })
        .join()
        .map_err(|_| "guest lazy-skill dispatch thread panicked".to_string())?
    }

    async fn load_lazy_skill_async(
        &self,
        callback: GuestLazySkillCallback,
        request: prompt_context_handler::Request,
        context: mimir_tools::prompt_context::SkillLoadContext,
    ) -> Result<String, String> {
        self.mount_failure.ensure_healthy()?;
        let cancellation = context.cancellation().clone();
        let deadline = context.deadline();
        if deadline.is_some_and(|deadline| tokio::time::Instant::now() >= deadline) {
            return Err("guest lazy-skill deadline elapsed before actor admission".to_string());
        }
        if cancellation.is_cancelled() {
            return Err("guest lazy-skill cancelled before actor admission".to_string());
        }

        let acquire = Arc::clone(&self.actor_queue).acquire_owned();
        let queue_slot = if let Some(deadline) = deadline {
            tokio::select! {
                biased;
                result = acquire => result,
                () = cancellation.cancelled() => {
                    return Err("guest lazy-skill cancelled while awaiting actor admission".to_string());
                }
                () = tokio::time::sleep_until(deadline) => {
                    return Err("guest lazy-skill deadline elapsed while awaiting actor admission".to_string());
                }
            }
        } else {
            tokio::select! {
                biased;
                result = acquire => result,
                () = cancellation.cancelled() => {
                    return Err("guest lazy-skill cancelled while awaiting actor admission".to_string());
                }
            }
        }
        .map_err(|_| "guest activation actor queue is closed".to_string())?;

        let lock = Arc::clone(&self.admission).lock_owned();
        let admission = if let Some(deadline) = deadline {
            tokio::select! {
                biased;
                result = lock => result,
                () = cancellation.cancelled() => {
                    return Err("guest lazy-skill cancelled while awaiting execution".to_string());
                }
                () = tokio::time::sleep_until(deadline) => {
                    return Err("guest lazy-skill deadline elapsed while awaiting execution".to_string());
                }
            }
        } else {
            tokio::select! {
                biased;
                result = lock => result,
                () = cancellation.cancelled() => {
                    return Err("guest lazy-skill cancelled while awaiting execution".to_string());
                }
            }
        };

        let use_lease = self.gate.acquire().map_err(|error| error.to_string())?;
        self.interrupt.prepare();
        let completion = Arc::new(GuestCallCompletion::new());
        let worker_completion = Arc::clone(&completion);
        let interceptor = self.clone();
        let mut task = tokio::task::spawn_blocking(move || {
            let _activation = GuestActivationGuard::enter(interceptor.activation_id.clone())?;
            let _admission = admission;
            let _queue_slot = queue_slot;
            let _use_lease = use_lease;
            #[cfg(test)]
            interceptor.admitted_calls.fetch_add(1, Ordering::SeqCst);
            let _worker = GuestCallWorkerGuard(worker_completion);
            let mut instance = interceptor
                .instance
                .lock()
                .map_err(|_| "guest lazy-skill instance is unavailable".to_string())?;
            let instance = instance
                .as_mut()
                .ok_or_else(|| "guest lazy-skill instance has retired".to_string())?;
            let operation = instance.store.data().activation().context.call(
                "lazy-skill",
                interceptor.next_operation.fetch_add(1, Ordering::Relaxed),
                None,
                Arc::clone(&interceptor.interrupt.interrupted),
                deadline,
            );
            instance.store.data_mut().call_context = Some(operation);
            instance
                .store
                .set_fuel(instance.activation_fuel)
                .map_err(|error| format!("cannot assign guest lazy-skill fuel: {error}"))?;
            let _callback = GuestCallbackGuard::new(
                instance.store.data().activation().active_callbacks.clone(),
            );
            let invocation = match instance
                .bindings
                .mimir_plugin_runtime_contributions()
                .call_load_skill(
                    &mut instance.store,
                    Resource::new_borrow(callback.0),
                    &request,
                ) {
                Ok(outcome) => GuestInvocation {
                    outcome: outcome.map_err(|error| format!("guest lazy-skill failed: {error}")),
                    trap: None,
                },
                Err(error) => GuestInvocation::trapped("lazy-skill", error),
            };
            instance.store.data_mut().call_context = None;
            Ok::<_, String>(invocation)
        });
        let mut guard = GuestCallGuard {
            interrupt: self.interrupt.clone(),
            completion,
            armed: true,
        };
        let task_result = if let Some(deadline) = deadline {
            tokio::select! {
                biased;
                result = &mut task => result,
                () = cancellation.cancelled() => {
                    drop(guard);
                    return Err("guest lazy-skill cancelled".to_string());
                }
                () = tokio::time::sleep_until(deadline) => {
                    drop(guard);
                    return Err("guest lazy-skill deadline exceeded".to_string());
                }
            }
        } else {
            tokio::select! {
                biased;
                result = &mut task => result,
                () = cancellation.cancelled() => {
                    drop(guard);
                    return Err("guest lazy-skill cancelled".to_string());
                }
            }
        };
        let invocation = match task_result {
            Ok(Ok(invocation)) => invocation,
            Ok(Err(error)) => {
                guard.disarm();
                self.mount_failure
                    .report(format!("guest lazy-skill carrier failed: {error}"));
                return Err(error);
            }
            Err(error) => {
                guard.disarm();
                let message = format!("guest lazy-skill task failed: {error}");
                self.mount_failure.report(message.clone());
                return Err(message);
            }
        };
        guard.disarm();
        if let Some(trap) = invocation.trap {
            self.mount_failure.report(trap);
        }
        invocation.outcome
    }

    pub async fn execute_accepted_command(
        &self,
        callback: GuestHumanCommandCallback,
        name: String,
        tail: String,
        deadline: Option<tokio::time::Instant>,
    ) -> Result<human_command_handler::Outcome, String> {
        self.mount_failure.ensure_healthy()?;
        if GuestActivationGuard::is_active(&self.activation_id) {
            return Err("same-Activation synchronous re-entry is not allowed".to_string());
        }

        let acquire = Arc::clone(&self.actor_queue).acquire_owned();
        let queue_slot = match deadline {
            Some(deadline) => tokio::time::timeout_at(deadline, acquire)
                .await
                .map_err(|_| {
                    "guest human-command deadline elapsed while awaiting actor admission"
                        .to_string()
                })?,
            None => acquire.await,
        }
        .map_err(|_| "guest activation actor queue is closed".to_string())?;

        let lock = Arc::clone(&self.admission).lock_owned();
        let admission = match deadline {
            Some(deadline) => tokio::time::timeout_at(deadline, lock).await.map_err(|_| {
                "guest human-command deadline elapsed while awaiting execution".to_string()
            })?,
            None => lock.await,
        };
        self.interrupt.prepare();
        let completion = Arc::new(GuestCallCompletion::new());
        let worker_completion = Arc::clone(&completion);
        let interceptor = self.clone();
        let mut task = tokio::task::spawn_blocking(move || {
            let _activation = GuestActivationGuard::enter(interceptor.activation_id.clone())?;
            let _admission = admission;

            let _queue_slot = queue_slot;
            #[cfg(test)]
            interceptor.admitted_calls.fetch_add(1, Ordering::SeqCst);
            let _worker = GuestCallWorkerGuard(worker_completion);
            let mut instance = interceptor
                .instance
                .lock()
                .map_err(|_| "guest command instance is unavailable".to_string())?;
            let instance = instance
                .as_mut()
                .ok_or_else(|| "guest command instance has retired".to_string())?;

            let operation = instance.store.data().activation().context.call(
                "human-command",
                interceptor.next_operation.fetch_add(1, Ordering::Relaxed),
                None,
                Arc::clone(&interceptor.interrupt.interrupted),
                deadline,
            );
            instance.store.data_mut().call_context = Some(operation);
            instance
                .store
                .set_fuel(instance.activation_fuel)
                .map_err(|error| format!("cannot assign guest human-command fuel: {error}"))?;
            let _callback = GuestCallbackGuard::new(
                instance.store.data().activation().active_callbacks.clone(),
            );
            let request = human_command_handler::Request { name, tail };
            let invocation = match instance
                .bindings
                .mimir_plugin_runtime_contributions()
                .call_execute_command(
                    &mut instance.store,
                    Resource::new_borrow(callback.0),
                    &request,
                ) {
                Ok(outcome) => GuestInvocation {
                    outcome: outcome
                        .map_err(|error| format!("guest human-command failed: {error}")),
                    trap: None,
                },
                Err(error) => GuestInvocation::trapped("human-command", error),
            };
            instance.store.data_mut().call_context = None;
            Ok::<_, String>(invocation)
        });
        let mut guard = GuestCallGuard {
            interrupt: self.interrupt.clone(),
            completion,
            armed: true,
        };
        let task_result = match deadline {
            Some(deadline) => match tokio::time::timeout_at(deadline, &mut task).await {
                Ok(result) => result,
                Err(_) => {
                    drop(guard);
                    return Err("guest human-command deadline exceeded".to_string());
                }
            },
            None => task.await,
        };
        let invocation = match task_result {
            Ok(Ok(invocation)) => invocation,
            Ok(Err(error)) => {
                guard.disarm();
                self.mount_failure
                    .report(format!("guest human-command carrier failed: {error}"));
                return Err(error);
            }
            Err(error) => {
                guard.disarm();
                let message = format!("guest human-command task failed: {error}");
                self.mount_failure.report(message.clone());
                return Err(message);
            }
        };
        guard.disarm();
        if let Some(trap) = invocation.trap {
            self.mount_failure.report(trap);
        }
        invocation.outcome
    }

    pub async fn intercept_turn_input(
        &self,
        callback: GuestAgentInterceptorCallback,
        input: agent_interception::TurnInput,
    ) -> Result<agent_interception::TurnInputOutcome, String> {
        self.invoke_async("turn-input", None, None, None, move |guest, store| {
            guest.call_intercept_turn_input(store, Resource::new_borrow(callback.0), &input)
        })
        .await
    }

    pub async fn intercept_model_request(
        &self,
        callback: GuestAgentInterceptorCallback,
        input: agent_interception::ModelRequest,
    ) -> Result<agent_interception::ModelRequestOutcome, String> {
        self.invoke_async("model-request", None, None, None, move |guest, store| {
            guest.call_intercept_model_request(store, Resource::new_borrow(callback.0), &input)
        })
        .await
    }

    pub async fn intercept_model_response_stream(
        &self,
        callback: GuestAgentInterceptorCallback,
        next: GuestModelStreamNext,
    ) -> Result<agent_interception::ModelStreamPoll, String> {
        self.invoke_async(
            "model-response-stream",
            Some(next),
            None,
            None,
            move |guest, store| {
                guest.call_intercept_model_response_stream(store, Resource::new_borrow(callback.0))
            },
        )
        .await
    }

    pub async fn intercept_tool_pre_execution(
        &self,
        callback: GuestAgentInterceptorCallback,
        input: agent_interception::ToolPreExecution,
    ) -> Result<agent_interception::ToolPreExecutionOutcome, String> {
        self.invoke_async(
            "tool-pre-execution",
            None,
            None,
            None,
            move |guest, store| {
                guest.call_intercept_tool_pre_execution(
                    store,
                    Resource::new_borrow(callback.0),
                    &input,
                )
            },
        )
        .await
    }

    pub async fn intercept_tool_execution(
        &self,
        callback: GuestAgentInterceptorCallback,
        input: agent_interception::ToolExecution,
        next: GuestToolExecutionNext,
    ) -> Result<agent_interception::ToolResult, String> {
        self.invoke_async(
            "tool-execution",
            None,
            Some(next),
            None,
            move |guest, store| {
                guest.call_intercept_tool_execution(store, Resource::new_borrow(callback.0), &input)
            },
        )
        .await
    }

    /// Executes one guest-contributed Tool callback with the host invocation
    /// context available to nested Tool Catalog imports.
    pub async fn execute_contributed_tool(
        &self,
        callback: GuestAgentInterceptorCallback,
        input: agent_interception::ToolExecution,
        context: mimir_tools::ToolContext,
    ) -> Result<agent_interception::ToolResult, String> {
        self.invoke_async(
            "contributed-tool",
            None,
            None,
            Some(context),
            move |guest, store| {
                guest.call_intercept_tool_execution(store, Resource::new_borrow(callback.0), &input)
            },
        )
        .await
    }

    pub async fn intercept_tool_post_execution(
        &self,
        callback: GuestAgentInterceptorCallback,
        input: agent_interception::ToolPostExecution,
    ) -> Result<agent_interception::ToolPostExecution, String> {
        self.invoke_async(
            "tool-post-execution",
            None,
            None,
            None,
            move |guest, store| {
                guest.call_intercept_tool_post_execution(
                    store,
                    Resource::new_borrow(callback.0),
                    &input,
                )
            },
        )
        .await
    }

    pub async fn intercept_turn_stopping(
        &self,
        callback: GuestAgentInterceptorCallback,
        input: agent_interception::TurnStopping,
    ) -> Result<agent_interception::TurnStoppingOutcome, String> {
        self.invoke_async("turn-stopping", None, None, None, move |guest, store| {
            guest.call_intercept_turn_stopping(store, Resource::new_borrow(callback.0), &input)
        })
        .await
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

type InterceptionRetirement = Pin<Box<dyn Future<Output = Result<(), String>> + Send + 'static>>;
type InterceptionRegistrar = Arc<
    dyn Fn(
            String,
            String,

            GuestAgentInterceptorCallback,
            agent_interception::Point,
            agent_interception::Placement,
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
                agent_interception::Point,
                agent_interception::Placement,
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

    fn register(
        &self,
        plugin_id: String,
        activation: String,

        callback: GuestAgentInterceptorCallback,
        point: agent_interception::Point,
        placement: agent_interception::Placement,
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

    async fn retire(mut self) -> Result<(), String> {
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

    async fn retire(mut self) -> Result<(), String> {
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
    observations: SessionObservationService,
    interception: AgentInterceptionService,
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

    fn contribute_profile(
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

/// Session service through which guests contribute Human Commands.
pub const HUMAN_COMMANDS_SERVICE: ServiceKey<HumanCommandsService> =
    ServiceKey::new("mimir.human-commands");

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum HumanCommandArgument {
    None,
    Optional(String),
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct HumanCommandDescriptor {
    pub name: String,
    pub description: String,
    pub aliases: Vec<String>,
    pub argument: HumanCommandArgument,
    pub order: i32,
}

type CommandRetirement = Pin<Box<dyn Future<Output = Result<(), String>> + Send + 'static>>;
type CommandRegistrar = Arc<
    dyn Fn(
            String,
            String,
            GuestHumanCommandCallback,
            HumanCommandDescriptor,
            Option<u64>,
            GuestInterceptor,
            mimir_runtime::UseGate,
            Arc<AtomicBool>,
        ) -> Result<HumanCommandRegistration, String>
        + Send
        + Sync,
>;

#[derive(Clone)]
pub struct HumanCommandsService {
    register: CommandRegistrar,
}

impl std::fmt::Debug for HumanCommandsService {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("HumanCommandsService")
            .finish_non_exhaustive()
    }
}

impl HumanCommandsService {
    #[must_use]
    pub fn new<F>(register: F) -> Self
    where
        F: Fn(
                String,
                String,
                GuestHumanCommandCallback,
                HumanCommandDescriptor,
                Option<u64>,
                GuestInterceptor,
                mimir_runtime::UseGate,
                Arc<AtomicBool>,
            ) -> Result<HumanCommandRegistration, String>
            + Send
            + Sync
            + 'static,
    {
        Self {
            register: Arc::new(register),
        }
    }
}

pub struct HumanCommandRegistration {
    generation: u64,
    retire: Option<Box<dyn FnOnce() -> CommandRetirement + Send + 'static>>,
}

impl HumanCommandRegistration {
    #[must_use]
    pub fn new<F, Fut>(generation: u64, retire: F) -> Self
    where
        F: FnOnce() -> Fut + Send + 'static,
        Fut: Future<Output = Result<(), String>> + Send + 'static,
    {
        Self {
            generation,
            retire: Some(Box::new(move || Box::pin(retire()))),
        }
    }

    pub fn generation(&self) -> u64 {
        self.generation
    }

    async fn retire(mut self) -> Result<(), String> {
        self.retire
            .take()
            .expect("human command registration retires exactly once")()
        .await
    }
}

/// Session service through which guest adapters become ordinary catalog Tools.
pub const TOOL_CATALOG_SERVICE: ServiceKey<ToolCatalogService> =
    ServiceKey::new("mimir.tools.catalog");

/// Carrier-neutral guest descriptor presented to the host Tool Catalog adapter.
#[derive(Clone)]
pub struct ToolCatalogDescriptor {
    pub name: String,
    pub summary: String,
    pub usage: String,
    pub input_schema: agent_interception::JsonValue,
    pub examples: Vec<String>,
    pub recovery: String,
    pub permission_level: mimir_tools::PermissionLevel,
    pub use_scope: mimir_tools::ToolUseScope,
    pub presentation: agent_interception::JsonValue,
}

pub struct ToolCatalogMutation {
    pub callback: GuestAgentInterceptorCallback,
    pub descriptor: ToolCatalogDescriptor,
    pub expected: Option<mimir_tools::ToolGeneration>,
    pub pin_predecessor: bool,
    pub predecessor: Arc<Mutex<Option<mimir_tools::PinnedTool>>>,
}

type ToolBuilder = Arc<
    dyn Fn(
            ToolCatalogMutation,
            GuestInterceptor,
            mimir_runtime::UseGate,
            Arc<AtomicBool>,
        ) -> Result<
            (
                Arc<dyn mimir_tools::Tool>,
                Arc<Mutex<Option<mimir_tools::PinnedTool>>>,
            ),
            String,
        > + Send
        + Sync,
>;
type ToolInvoker = Arc<
    dyn Fn(
            mimir_tools::PinnedTool,
            agent_interception::JsonValue,
            mimir_tools::ToolContext,
        ) -> Pin<
            Box<
                dyn Future<Output = Result<agent_interception::ToolResult, String>>
                    + Send
                    + 'static,
            >,
        > + Send
        + Sync,
>;

#[derive(Clone)]
pub struct ToolCatalogService {
    catalog: mimir_tools::ToolCatalog,
    build: ToolBuilder,
    invoke: ToolInvoker,
}

impl std::fmt::Debug for ToolCatalogService {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ToolCatalogService")
            .finish_non_exhaustive()
    }
}

impl ToolCatalogService {
    #[must_use]
    pub fn new<B, I, Fut>(catalog: mimir_tools::ToolCatalog, build: B, invoke: I) -> Self
    where
        B: Fn(
                ToolCatalogMutation,
                GuestInterceptor,
                mimir_runtime::UseGate,
                Arc<AtomicBool>,
            ) -> Result<
                (
                    Arc<dyn mimir_tools::Tool>,
                    Arc<Mutex<Option<mimir_tools::PinnedTool>>>,
                ),
                String,
            > + Send
            + Sync
            + 'static,
        I: Fn(
                mimir_tools::PinnedTool,
                agent_interception::JsonValue,
                mimir_tools::ToolContext,
            ) -> Fut
            + Send
            + Sync
            + 'static,
        Fut: Future<Output = Result<agent_interception::ToolResult, String>> + Send + 'static,
    {
        Self {
            catalog,
            build: Arc::new(build),
            invoke: Arc::new(move |tool, input, context| Box::pin(invoke(tool, input, context))),
        }
    }

    fn commit(
        &self,
        owner: mimir_tools::ToolOwner,
        mutations: Vec<ToolCatalogMutation>,

        checks: Vec<(String, Option<mimir_tools::ToolGeneration>)>,
        guest: GuestInterceptor,
        gate: mimir_runtime::UseGate,
        publication: Arc<AtomicBool>,
    ) -> Result<Vec<ToolCatalogRegistration>, String> {
        let mut batch = self.catalog.begin_batch(owner);

        for (name, expected) in checks {
            batch.check(name, expected);
        }
        let mut predecessors = Vec::with_capacity(mutations.len());
        for mutation in mutations {
            let expected = mutation.expected;
            let pin_predecessor = mutation.pin_predecessor;
            let (tool, predecessor) = (self.build)(
                mutation,
                guest.clone(),
                gate.clone(),
                Arc::clone(&publication),
            )?;
            match expected {
                Some(expected) => batch.takeover(expected, tool, pin_predecessor),
                None => batch.add(tool),
            }
            .map_err(|error| error.to_string())?;
            predecessors.push(predecessor);
        }
        let committed = batch.commit().map_err(|error| error.to_string())?;
        let mut registrations = Vec::with_capacity(committed.len());
        for (committed, predecessor) in committed.into_iter().zip(predecessors) {
            let (contribution, pin) = committed.into_parts();
            *predecessor
                .lock()
                .map_err(|_| "guest predecessor pin is unavailable".to_string())? = pin;
            registrations.push(ToolCatalogRegistration {
                catalog: self.catalog.clone(),
                contribution: Some(contribution),
            });
        }
        Ok(registrations)
    }
}

pub struct ToolCatalogRegistration {
    catalog: mimir_tools::ToolCatalog,
    contribution: Option<mimir_tools::ToolContribution>,
}

impl ToolCatalogRegistration {
    pub fn generation(&self) -> u64 {
        self.contribution
            .as_ref()
            .expect("live tool registration has a contribution")
            .generation()
            .get()
    }

    async fn retire(mut self) -> Result<(), String> {
        let contribution = self
            .contribution
            .take()
            .expect("tool registration retires exactly once");
        self.catalog
            .withdraw(contribution.owner(), contribution.generation())
            .await
            .map_err(|error| error.to_string())
    }
}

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

pub(crate) struct GuestStore {
    host_system: HostSystemState,
    next_process_rep: u32,
    processes: HashMap<u32, OwnedProcess>,
    next_callback_rep: u32,
    human_callbacks: HashSet<u32>,
    lazy_skill_callbacks: HashSet<u32>,
    agent_callbacks: HashMap<u32, String>,

    next_model_inference_rep: u32,
    model_inferences: HashMap<u32, ModelInference>,

    dropped_model_inferences: Vec<ModelInference>,

    next_mcp_operation_rep: u32,
    mcp_operations: HashMap<u32, McpOperation>,
    dropped_mcp_operations: Vec<McpOperation>,

    next_agent_run_rep: u32,
    agent_runs: HashMap<u32, AgentRun>,
    dropped_agent_runs: Vec<AgentRun>,

    next_state_cursor_rep: u32,
    state_cursors: HashMap<u32, StateCursor>,

    next_tool_snapshot_rep: u32,
    tool_snapshots: HashMap<u32, mimir_tools::ToolCatalogSnapshot>,
    next_tool_predecessor_rep: u32,
    tool_predecessors: HashMap<u32, mimir_tools::PinnedTool>,
    limits: StoreLimits,
    plugin_id: String,
    configuration: String,
    activation: Option<GuestActivation>,
    call_context: Option<OperationContext>,
    interrupted: Option<Arc<AtomicBool>>,
}

#[derive(Clone, Copy, Default)]
struct GuestContributionHandlers {
    lazy_skill: Option<GuestLazySkillCallback>,
    human_command: Option<GuestHumanCommandCallback>,
}

#[derive(Clone)]
struct GuestActivation {
    prompt_owner: mimir_tools::prompt_context::PromptOwner,
    context: OperationContext,
    activation_id: String,
    runtime: tokio::runtime::Handle,
    gate: mimir_runtime::UseGate,
    publication: Arc<AtomicBool>,
    mount_failure: MountFailure,
    revision: Arc<MountRevision>,

    current_observation: Arc<Mutex<Option<GuestObservation>>>,
    diagnostics: Option<DiagnosticsService>,
    host_system: Option<HostSystemService>,
    model_runtime: Option<ModelRuntimeService>,

    mcp_runtime: Option<McpRuntimeService>,
    tui_broker: Option<TuiBrokerService>,

    plugin_state: Option<PluginStateService>,
    prompt_context: Option<mimir_tools::prompt_context::PromptContextRegistry>,
    prompt_contributions: Arc<Mutex<GuestPromptContributions>>,

    contribution_handlers: Arc<Mutex<GuestContributionHandlers>>,

    agent_runtime: Option<AgentRuntimeService>,

    interception: Option<AgentInterceptionService>,
    instance: Arc<Mutex<Option<GuestInstance>>>,
    admission: Arc<tokio::sync::Mutex<()>>,

    actor_queue: Arc<tokio::sync::Semaphore>,
    next_operation: Arc<AtomicU64>,
    interrupt: GuestInterrupt,
    #[cfg(test)]
    admitted_interceptions: Arc<AtomicUsize>,
    recovery_ledger: Arc<Mutex<GuestRecoveryLedger>>,
    registered_interception_handlers: Arc<Mutex<HashSet<GuestAgentInterceptorCallback>>>,
    current_model_response_stream_next: Arc<Mutex<Option<GuestModelStreamNext>>>,
    current_tool_execution_next: Arc<Mutex<Option<GuestToolExecutionNext>>>,

    human_commands: Option<HumanCommandsService>,
    command_registrations: Arc<Mutex<Vec<GuestRegistration>>>,

    tool_catalog: Option<ToolCatalogService>,
    tool_mutations: Arc<Mutex<Vec<ToolCatalogMutation>>>,

    tool_checks: Arc<Mutex<Vec<(String, Option<mimir_tools::ToolGeneration>)>>>,
    current_tool_context: Arc<Mutex<Option<mimir_tools::ToolContext>>>,

    active_callbacks: Arc<AtomicUsize>,
}

impl GuestActivation {
    fn interceptor(&self) -> GuestInterceptor {
        GuestInterceptor {
            mount_failure: self.mount_failure.clone(),
            instance: Arc::clone(&self.instance),
            admission: Arc::clone(&self.admission),

            actor_queue: Arc::clone(&self.actor_queue),

            activation_id: self.activation_id.clone(),

            runtime: self.runtime.clone(),
            gate: self.gate.clone(),
            #[cfg(test)]
            admitted_calls: Arc::clone(&self.admitted_interceptions),
            next_operation: Arc::clone(&self.next_operation),
            interrupt: self.interrupt.clone(),
        }
    }
}

fn guest_point(value: host_agent_interception::Point) -> agent_interception::Point {
    match value {
        host_agent_interception::Point::TurnInput => agent_interception::Point::TurnInput,
        host_agent_interception::Point::ModelRequest => agent_interception::Point::ModelRequest,
        host_agent_interception::Point::ModelResponseStream => {
            agent_interception::Point::ModelResponseStream
        }
        host_agent_interception::Point::ToolPreExecution => {
            agent_interception::Point::ToolPreExecution
        }
        host_agent_interception::Point::ToolExecution => agent_interception::Point::ToolExecution,
        host_agent_interception::Point::ToolPostExecution => {
            agent_interception::Point::ToolPostExecution
        }
        host_agent_interception::Point::TurnStopping => agent_interception::Point::TurnStopping,
    }
}

fn guest_placement(value: host_agent_interception::Placement) -> agent_interception::Placement {
    match value {
        host_agent_interception::Placement::Normal => agent_interception::Placement::Normal,
        host_agent_interception::Placement::Prepend => agent_interception::Placement::Prepend,
    }
}

fn guest_json(value: host_agent_interception::JsonValue) -> agent_interception::JsonValue {
    agent_interception::JsonValue {
        root: value.root,
        nodes: value
            .nodes
            .into_iter()
            .map(|node| match node {
                host_agent_interception::JsonNode::Null => agent_interception::JsonNode::Null,
                host_agent_interception::JsonNode::Boolean(value) => {
                    agent_interception::JsonNode::Boolean(value)
                }
                host_agent_interception::JsonNode::Signed(value) => {
                    agent_interception::JsonNode::Signed(value)
                }
                host_agent_interception::JsonNode::Unsigned(value) => {
                    agent_interception::JsonNode::Unsigned(value)
                }
                host_agent_interception::JsonNode::Float(value) => {
                    agent_interception::JsonNode::Float(value)
                }
                host_agent_interception::JsonNode::StringValue(value) => {
                    agent_interception::JsonNode::StringValue(value)
                }
                host_agent_interception::JsonNode::Array(value) => {
                    agent_interception::JsonNode::Array(value)
                }
                host_agent_interception::JsonNode::Object(fields) => {
                    agent_interception::JsonNode::Object(
                        fields
                            .into_iter()
                            .map(|field| agent_interception::JsonField {
                                key: field.key,
                                value: field.value,
                            })
                            .collect(),
                    )
                }
            })
            .collect(),
    }
}

fn host_json(value: agent_interception::JsonValue) -> host_agent_interception::JsonValue {
    host_agent_interception::JsonValue {
        root: value.root,
        nodes: value
            .nodes
            .into_iter()
            .map(|node| match node {
                agent_interception::JsonNode::Null => host_agent_interception::JsonNode::Null,
                agent_interception::JsonNode::Boolean(value) => {
                    host_agent_interception::JsonNode::Boolean(value)
                }
                agent_interception::JsonNode::Signed(value) => {
                    host_agent_interception::JsonNode::Signed(value)
                }
                agent_interception::JsonNode::Unsigned(value) => {
                    host_agent_interception::JsonNode::Unsigned(value)
                }
                agent_interception::JsonNode::Float(value) => {
                    host_agent_interception::JsonNode::Float(value)
                }
                agent_interception::JsonNode::StringValue(value) => {
                    host_agent_interception::JsonNode::StringValue(value)
                }
                agent_interception::JsonNode::Array(value) => {
                    host_agent_interception::JsonNode::Array(value)
                }
                agent_interception::JsonNode::Object(fields) => {
                    host_agent_interception::JsonNode::Object(
                        fields
                            .into_iter()
                            .map(|field| host_agent_interception::JsonField {
                                key: field.key,
                                value: field.value,
                            })
                            .collect(),
                    )
                }
            })
            .collect(),
    }
}

fn guest_tool_execution(
    input: host_agent_interception::ToolExecution,
) -> agent_interception::ToolExecution {
    agent_interception::ToolExecution {
        tool_call_id: input.tool_call_id,
        tool_name: input.tool_name,
        input: guest_json(input.input),
    }
}

fn guest_interceptor_json(
    value: host_agent_interceptor::JsonValue,
) -> agent_interception::JsonValue {
    agent_interception::JsonValue {
        root: value.root,
        nodes: value
            .nodes
            .into_iter()
            .map(|node| match node {
                host_agent_interceptor::JsonNode::Null => agent_interception::JsonNode::Null,
                host_agent_interceptor::JsonNode::Boolean(value) => {
                    agent_interception::JsonNode::Boolean(value)
                }
                host_agent_interceptor::JsonNode::Signed(value) => {
                    agent_interception::JsonNode::Signed(value)
                }
                host_agent_interceptor::JsonNode::Unsigned(value) => {
                    agent_interception::JsonNode::Unsigned(value)
                }
                host_agent_interceptor::JsonNode::Float(value) => {
                    agent_interception::JsonNode::Float(value)
                }
                host_agent_interceptor::JsonNode::StringValue(value) => {
                    agent_interception::JsonNode::StringValue(value)
                }
                host_agent_interceptor::JsonNode::Array(value) => {
                    agent_interception::JsonNode::Array(value)
                }
                host_agent_interceptor::JsonNode::Object(fields) => {
                    agent_interception::JsonNode::Object(
                        fields
                            .into_iter()
                            .map(|field| agent_interception::JsonField {
                                key: field.key,
                                value: field.value,
                            })
                            .collect(),
                    )
                }
            })
            .collect(),
    }
}

fn host_interceptor_json(
    value: agent_interception::JsonValue,
) -> host_agent_interceptor::JsonValue {
    host_agent_interceptor::JsonValue {
        root: value.root,
        nodes: value
            .nodes
            .into_iter()
            .map(|node| match node {
                agent_interception::JsonNode::Null => host_agent_interceptor::JsonNode::Null,
                agent_interception::JsonNode::Boolean(value) => {
                    host_agent_interceptor::JsonNode::Boolean(value)
                }
                agent_interception::JsonNode::Signed(value) => {
                    host_agent_interceptor::JsonNode::Signed(value)
                }
                agent_interception::JsonNode::Unsigned(value) => {
                    host_agent_interceptor::JsonNode::Unsigned(value)
                }
                agent_interception::JsonNode::Float(value) => {
                    host_agent_interceptor::JsonNode::Float(value)
                }
                agent_interception::JsonNode::StringValue(value) => {
                    host_agent_interceptor::JsonNode::StringValue(value)
                }
                agent_interception::JsonNode::Array(value) => {
                    host_agent_interceptor::JsonNode::Array(value)
                }
                agent_interception::JsonNode::Object(fields) => {
                    host_agent_interceptor::JsonNode::Object(
                        fields
                            .into_iter()
                            .map(|field| host_agent_interceptor::JsonField {
                                key: field.key,
                                value: field.value,
                            })
                            .collect(),
                    )
                }
            })
            .collect(),
    }
}

fn host_interceptor_metadata(
    metadata: agent_interception::ProviderMetadata,
) -> host_agent_interceptor::ProviderMetadata {
    host_agent_interceptor::ProviderMetadata {
        openai_responses: metadata.openai_responses.map(|metadata| {
            host_agent_interceptor::OpenaiResponsesMetadata {
                item_id: metadata.item_id,
                phase: metadata.phase.map(|phase| match phase {
                    agent_interception::OpenaiResponsesPhase::Commentary => {
                        host_agent_interceptor::OpenaiResponsesPhase::Commentary
                    }
                    agent_interception::OpenaiResponsesPhase::FinalAnswer => {
                        host_agent_interceptor::OpenaiResponsesPhase::FinalAnswer
                    }
                }),
            }
        }),
    }
}

fn host_interceptor_content_block(
    block: agent_interception::ContentBlock,
) -> host_agent_interceptor::ContentBlock {
    match block {
        agent_interception::ContentBlock::Text(block) => {
            host_agent_interceptor::ContentBlock::Text(host_agent_interceptor::TextBlock {
                text: block.text,
                provider_metadata: host_interceptor_metadata(block.provider_metadata),
            })
        }
        agent_interception::ContentBlock::DisplayText(text) => {
            host_agent_interceptor::ContentBlock::DisplayText(text)
        }
        agent_interception::ContentBlock::ModelContext(text) => {
            host_agent_interceptor::ContentBlock::ModelContext(text)
        }
        agent_interception::ContentBlock::Image(source) => {
            host_agent_interceptor::ContentBlock::Image(host_agent_interceptor::ImageSource {
                source_type: source.source_type,
                media_type: source.media_type,
                data: source.data,
                url: source.url,
                detail: source.detail.map(|detail| match detail {
                    agent_interception::ImageDetail::Auto => {
                        host_agent_interceptor::ImageDetail::Auto
                    }
                    agent_interception::ImageDetail::Low => {
                        host_agent_interceptor::ImageDetail::Low
                    }
                    agent_interception::ImageDetail::High => {
                        host_agent_interceptor::ImageDetail::High
                    }
                }),
            })
        }
        agent_interception::ContentBlock::ToolCall(block) => {
            host_agent_interceptor::ContentBlock::ToolCall(host_agent_interceptor::ToolCallBlock {
                id: block.id,
                name: block.name,
                arguments: host_interceptor_json(block.arguments),
                provider_data: host_interceptor_json(block.provider_data),
                provider_metadata: host_interceptor_metadata(block.provider_metadata),
            })
        }
        agent_interception::ContentBlock::Thinking(block) => {
            host_agent_interceptor::ContentBlock::Thinking(host_agent_interceptor::ThinkingBlock {
                thinking: block.thinking,
                signature: block.signature,
                kind: match block.kind {
                    agent_interception::ThinkingKind::Hidden => {
                        host_agent_interceptor::ThinkingKind::Hidden
                    }
                    agent_interception::ThinkingKind::Summary => {
                        host_agent_interceptor::ThinkingKind::Summary
                    }
                },
                duration_ms: block.duration_ms,
                provider_metadata: host_interceptor_metadata(block.provider_metadata),
            })
        }
        agent_interception::ContentBlock::RedactedThinking(data) => {
            host_agent_interceptor::ContentBlock::RedactedThinking(data)
        }
    }
}

fn host_model_stream_poll(
    poll: agent_interception::ModelStreamPoll,
) -> host_agent_interception::ModelStreamPoll {
    match poll {
        agent_interception::ModelStreamPoll::Events(events) => {
            host_agent_interception::ModelStreamPoll::Events(
                events.into_iter().map(host_model_stream_event).collect(),
            )
        }
        agent_interception::ModelStreamPoll::End => host_agent_interception::ModelStreamPoll::End,
    }
}

fn host_model_stream_event(
    event: agent_interception::ModelStreamEvent,
) -> host_agent_interceptor::ModelStreamEvent {
    match event {
        agent_interception::ModelStreamEvent::CacheDecision(value) => {
            host_agent_interceptor::ModelStreamEvent::CacheDecision(
                host_agent_interceptor::CacheDecision {
                    transport: match value.transport {
                        agent_interception::CacheTransport::Websocket => {
                            host_agent_interceptor::CacheTransport::Websocket
                        }
                        agent_interception::CacheTransport::Sse => {
                            host_agent_interceptor::CacheTransport::Sse
                        }
                    },
                    websocket_reused: value.websocket_reused,
                    continuation: match value.continuation {
                        agent_interception::CacheContinuation::Full => {
                            host_agent_interceptor::CacheContinuation::Full
                        }
                        agent_interception::CacheContinuation::Delta => {
                            host_agent_interceptor::CacheContinuation::Delta
                        }
                    },
                    reset_reason: value.reset_reason.map(|reason| match reason {
                        agent_interception::CacheResetReason::RequestChangedOrHistoryNotAppendOnly => host_agent_interceptor::CacheResetReason::RequestChangedOrHistoryNotAppendOnly,
                        agent_interception::CacheResetReason::PreviousResponseNotFound => host_agent_interceptor::CacheResetReason::PreviousResponseNotFound,
                        agent_interception::CacheResetReason::WebsocketFallback => host_agent_interceptor::CacheResetReason::WebsocketFallback,
                        agent_interception::CacheResetReason::WebsocketRetry => host_agent_interceptor::CacheResetReason::WebsocketRetry,
                    }),
                },
            )
        }
        agent_interception::ModelStreamEvent::MessageStart(value) => {
            host_agent_interceptor::ModelStreamEvent::MessageStart(
                host_agent_interceptor::MessageStart { id: value.id, model: value.model },
            )
        }
        agent_interception::ModelStreamEvent::ContentBlockStart(value) => {
            host_agent_interceptor::ModelStreamEvent::ContentBlockStart(
                host_agent_interceptor::ContentBlockStart {
                    index: value.index,
                    block_type: value.block_type,
                    id: value.id,
                    name: value.name,
                    provider_data: host_interceptor_json(value.provider_data),
                },
            )
        }
        agent_interception::ModelStreamEvent::TextDelta(value) => {
            host_agent_interceptor::ModelStreamEvent::TextDelta(
                host_agent_interceptor::TextDelta { index: value.index, text: value.text },
            )
        }
        agent_interception::ModelStreamEvent::InputJsonDelta(value) => {
            host_agent_interceptor::ModelStreamEvent::InputJsonDelta(
                host_agent_interceptor::InputJsonDelta {
                    index: value.index,
                    partial_json: value.partial_json,
                },
            )
        }
        agent_interception::ModelStreamEvent::ThinkingDelta(value) => {
            host_agent_interceptor::ModelStreamEvent::ThinkingDelta(
                host_agent_interceptor::ThinkingDelta {
                    index: value.index,
                    thinking: value.thinking,
                    kind: match value.kind {
                        agent_interception::ThinkingKind::Hidden => host_agent_interceptor::ThinkingKind::Hidden,
                        agent_interception::ThinkingKind::Summary => host_agent_interceptor::ThinkingKind::Summary,
                    },
                },
            )
        }
        agent_interception::ModelStreamEvent::ThinkingSignatureDelta(value) => {
            host_agent_interceptor::ModelStreamEvent::ThinkingSignatureDelta(
                host_agent_interceptor::ThinkingSignatureDelta {
                    index: value.index,
                    signature: value.signature,
                },
            )
        }
        agent_interception::ModelStreamEvent::ContentBlockStop(value) => {
            host_agent_interceptor::ModelStreamEvent::ContentBlockStop(
                host_agent_interceptor::ContentBlockStop { index: value.index },
            )
        }
        agent_interception::ModelStreamEvent::MessageDelta(value) => {
            host_agent_interceptor::ModelStreamEvent::MessageDelta(
                host_agent_interceptor::MessageDelta {
                    stop_reason: value.stop_reason.map(|reason| match reason {
                        agent_interception::StopReason::EndTurn => host_agent_interceptor::StopReason::EndTurn,
                        agent_interception::StopReason::MaxTokens => host_agent_interceptor::StopReason::MaxTokens,
                        agent_interception::StopReason::ToolUse => host_agent_interceptor::StopReason::ToolUse,
                        agent_interception::StopReason::StopSequence => host_agent_interceptor::StopReason::StopSequence,
                        agent_interception::StopReason::ContentFilter => host_agent_interceptor::StopReason::ContentFilter,
                        agent_interception::StopReason::Cancelled => host_agent_interceptor::StopReason::Cancelled,
                        agent_interception::StopReason::Deadline => host_agent_interceptor::StopReason::Deadline,
                        agent_interception::StopReason::Error => host_agent_interceptor::StopReason::Error,
                    }),
                    usage: value.usage.map(|usage| host_agent_interceptor::Usage {
                        input_tokens: usage.input_tokens,
                        output_tokens: usage.output_tokens,
                        reasoning_tokens: usage.reasoning_tokens,
                        cache_read_tokens: usage.cache_read_tokens,
                        cache_write_tokens: usage.cache_write_tokens,
                        total_tokens: usage.total_tokens,
                        provider_usage: host_interceptor_json(usage.provider_usage),
                    }),
                },
            )
        }
        agent_interception::ModelStreamEvent::MessageStop => {
            host_agent_interceptor::ModelStreamEvent::MessageStop
        }
        agent_interception::ModelStreamEvent::Error(value) => {
            host_agent_interceptor::ModelStreamEvent::Error(
                host_agent_interceptor::ProviderFailure {
                    kind: match value.kind {
                        agent_interception::ProviderFailureKind::Retryable => host_agent_interceptor::ProviderFailureKind::Retryable,
                        agent_interception::ProviderFailureKind::ContextOverflow => host_agent_interceptor::ProviderFailureKind::ContextOverflow,
                        agent_interception::ProviderFailureKind::Fatal => host_agent_interceptor::ProviderFailureKind::Fatal,
                    },
                    message: value.message,
                    retry_after_ms: value.retry_after_ms,
                },
            )
        }
        agent_interception::ModelStreamEvent::Ping => {
            host_agent_interceptor::ModelStreamEvent::Ping
        }
    }
}

fn host_tool_result(result: agent_interception::ToolResult) -> host_agent_interception::ToolResult {
    host_agent_interception::ToolResult {
        content: result.content,

        model_content: result.model_content.map(|blocks| {
            blocks
                .into_iter()
                .map(host_interceptor_content_block)
                .collect()
        }),
        is_error: result.is_error,
        metadata: result.metadata.map(host_json),

        output_profile: host_json(result.output_profile),
        presentation: result.presentation.map(host_json),
        retry_policy: match result.retry_policy {
            agent_interception::ToolRetryPolicy::Retryable => {
                host_agent_interception::ToolRetryPolicy::Retryable
            }
            agent_interception::ToolRetryPolicy::ContractRejected => {
                host_agent_interception::ToolRetryPolicy::ContractRejected
            }
            agent_interception::ToolRetryPolicy::PolicyDenied => {
                host_agent_interception::ToolRetryPolicy::PolicyDenied
            }
        },
        model_guidance: result.model_guidance,
    }
}

fn host_catalog_tool_result(
    result: agent_interception::ToolResult,
) -> host_agent_interceptor::ToolResult {
    host_agent_interceptor::ToolResult {
        content: result.content,
        model_content: result.model_content.map(|blocks| {
            blocks
                .into_iter()
                .map(host_interceptor_content_block)
                .collect()
        }),
        is_error: result.is_error,
        metadata: result.metadata.map(host_interceptor_json),
        output_profile: host_interceptor_json(result.output_profile),
        presentation: result.presentation.map(host_interceptor_json),
        retry_policy: match result.retry_policy {
            agent_interception::ToolRetryPolicy::Retryable => {
                host_agent_interceptor::ToolRetryPolicy::Retryable
            }
            agent_interception::ToolRetryPolicy::ContractRejected => {
                host_agent_interceptor::ToolRetryPolicy::ContractRejected
            }
            agent_interception::ToolRetryPolicy::PolicyDenied => {
                host_agent_interceptor::ToolRetryPolicy::PolicyDenied
            }
        },
        model_guidance: result.model_guidance,
    }
}

fn guest_model_request(
    request: host_agent_interceptor::ModelRequest,
) -> agent_interception::ModelRequest {
    agent_interception::ModelRequest {
        model: request.model,
        messages: request
            .messages
            .into_iter()
            .map(guest_model_message)
            .collect(),
        stable_instructions: request.stable_instructions,
        request_local_instructions: request.request_local_instructions,
        tools: request
            .tools
            .into_iter()
            .map(|tool| agent_interception::ToolDefinition {
                name: tool.name,
                description: tool.description,
                input_schema: guest_interceptor_json(tool.input_schema),
            })
            .collect(),
        max_tokens: request.max_tokens,
        temperature: request.temperature,
        stop_sequences: request.stop_sequences,
        options: guest_provider_options(request.options),
    }
}

fn guest_model_message(message: host_agent_interceptor::Message) -> agent_interception::Message {
    match message {
        host_agent_interceptor::Message::User(message) => {
            agent_interception::Message::User(agent_interception::UserMessage {
                content: guest_message_content(message.content),
                details: guest_interceptor_json(message.details),
            })
        }
        host_agent_interceptor::Message::Assistant(message) => {
            agent_interception::Message::Assistant(agent_interception::AssistantMessage {
                content: guest_message_content(message.content),
                model: message.model,
                usage: message.usage.map(guest_model_usage),
                request_token_anchor: message.request_token_anchor.map(|anchor| {
                    agent_interception::RequestTokenAnchor {
                        confirmed_prompt_tokens: anchor.confirmed_prompt_tokens,
                        local_prompt_tokens: anchor.local_prompt_tokens,
                        local_messages_tokens: anchor.local_messages_tokens,
                    }
                }),
                stop_reason: message.stop_reason.map(guest_stop_reason),
                provider_data: guest_interceptor_json(message.provider_data),
            })
        }
        host_agent_interceptor::Message::System(message) => {
            agent_interception::Message::System(agent_interception::SystemMessage {
                content: guest_message_content(message.content),
            })
        }
        host_agent_interceptor::Message::ToolResult(message) => {
            agent_interception::Message::ToolResult(agent_interception::ToolResultMessage {
                tool_call_id: message.tool_call_id,
                tool_name: message.tool_name,
                content: match message.content {
                    host_agent_interceptor::ToolResultContent::Text(text) => {
                        agent_interception::ToolResultContent::Text(text)
                    }
                    host_agent_interceptor::ToolResultContent::Blocks(blocks) => {
                        agent_interception::ToolResultContent::Blocks(
                            blocks.into_iter().map(guest_model_content_block).collect(),
                        )
                    }
                },
                is_error: message.is_error,
                details: guest_interceptor_json(message.details),
            })
        }
    }
}

fn guest_message_content(
    content: host_agent_interceptor::MessageContent,
) -> agent_interception::MessageContent {
    match content {
        host_agent_interceptor::MessageContent::Text(text) => {
            agent_interception::MessageContent::Text(text)
        }
        host_agent_interceptor::MessageContent::Blocks(blocks) => {
            agent_interception::MessageContent::Blocks(
                blocks.into_iter().map(guest_model_content_block).collect(),
            )
        }
    }
}

fn guest_model_content_block(
    block: host_agent_interceptor::ContentBlock,
) -> agent_interception::ContentBlock {
    match block {
        host_agent_interceptor::ContentBlock::Text(block) => {
            agent_interception::ContentBlock::Text(agent_interception::TextBlock {
                text: block.text,
                provider_metadata: guest_provider_metadata(block.provider_metadata),
            })
        }
        host_agent_interceptor::ContentBlock::DisplayText(text) => {
            agent_interception::ContentBlock::DisplayText(text)
        }
        host_agent_interceptor::ContentBlock::ModelContext(text) => {
            agent_interception::ContentBlock::ModelContext(text)
        }
        host_agent_interceptor::ContentBlock::Image(source) => {
            agent_interception::ContentBlock::Image(agent_interception::ImageSource {
                source_type: source.source_type,
                media_type: source.media_type,
                data: source.data,
                url: source.url,
                detail: source.detail.map(|detail| match detail {
                    host_agent_interceptor::ImageDetail::Auto => {
                        agent_interception::ImageDetail::Auto
                    }
                    host_agent_interceptor::ImageDetail::Low => {
                        agent_interception::ImageDetail::Low
                    }
                    host_agent_interceptor::ImageDetail::High => {
                        agent_interception::ImageDetail::High
                    }
                }),
            })
        }
        host_agent_interceptor::ContentBlock::ToolCall(block) => {
            agent_interception::ContentBlock::ToolCall(agent_interception::ToolCallBlock {
                id: block.id,
                name: block.name,
                arguments: guest_interceptor_json(block.arguments),
                provider_data: guest_interceptor_json(block.provider_data),
                provider_metadata: guest_provider_metadata(block.provider_metadata),
            })
        }
        host_agent_interceptor::ContentBlock::Thinking(block) => {
            agent_interception::ContentBlock::Thinking(agent_interception::ThinkingBlock {
                thinking: block.thinking,
                signature: block.signature,
                kind: match block.kind {
                    host_agent_interceptor::ThinkingKind::Hidden => {
                        agent_interception::ThinkingKind::Hidden
                    }
                    host_agent_interceptor::ThinkingKind::Summary => {
                        agent_interception::ThinkingKind::Summary
                    }
                },
                duration_ms: block.duration_ms,
                provider_metadata: guest_provider_metadata(block.provider_metadata),
            })
        }
        host_agent_interceptor::ContentBlock::RedactedThinking(data) => {
            agent_interception::ContentBlock::RedactedThinking(data)
        }
    }
}

fn guest_provider_metadata(
    metadata: host_agent_interceptor::ProviderMetadata,
) -> agent_interception::ProviderMetadata {
    agent_interception::ProviderMetadata {
        openai_responses: metadata.openai_responses.map(|metadata| {
            agent_interception::OpenaiResponsesMetadata {
                item_id: metadata.item_id,
                phase: metadata.phase.map(|phase| match phase {
                    host_agent_interceptor::OpenaiResponsesPhase::Commentary => {
                        agent_interception::OpenaiResponsesPhase::Commentary
                    }
                    host_agent_interceptor::OpenaiResponsesPhase::FinalAnswer => {
                        agent_interception::OpenaiResponsesPhase::FinalAnswer
                    }
                }),
            }
        }),
    }
}

fn guest_provider_options(
    options: host_agent_interceptor::ProviderOptions,
) -> agent_interception::ProviderOptions {
    agent_interception::ProviderOptions {
        provider_turn_id: options.provider_turn_id,
        thinking_budget: options.thinking_budget,
        reasoning_effort: options.reasoning_effort.map(|value| match value {
            host_agent_interceptor::ReasoningEffort::Off => {
                agent_interception::ReasoningEffort::Off
            }
            host_agent_interceptor::ReasoningEffort::Minimal => {
                agent_interception::ReasoningEffort::Minimal
            }
            host_agent_interceptor::ReasoningEffort::Low => {
                agent_interception::ReasoningEffort::Low
            }
            host_agent_interceptor::ReasoningEffort::Medium => {
                agent_interception::ReasoningEffort::Medium
            }
            host_agent_interceptor::ReasoningEffort::High => {
                agent_interception::ReasoningEffort::High
            }
            host_agent_interceptor::ReasoningEffort::XHigh => {
                agent_interception::ReasoningEffort::XHigh
            }
            host_agent_interceptor::ReasoningEffort::Max => {
                agent_interception::ReasoningEffort::Max
            }
        }),
        cache_affinity: agent_interception::CacheAffinity {
            prompt_cache_key: options.cache_affinity.prompt_cache_key,
            provider_session_id: options.cache_affinity.provider_session_id,
        },
        prompt_cache_breakpoint: options.prompt_cache_breakpoint,
        local_cache_prompt: options.local_cache_prompt,
        tool_choice: match options.tool_choice {
            host_agent_interceptor::ToolChoice::Auto => agent_interception::ToolChoice::Auto,
            host_agent_interceptor::ToolChoice::None => agent_interception::ToolChoice::None,
            host_agent_interceptor::ToolChoice::Required => {
                agent_interception::ToolChoice::Required
            }
        },
        openai: agent_interception::OpenaiOptions {
            reasoning_summary: options.openai.reasoning_summary.map(|value| match value {
                host_agent_interceptor::OpenaiReasoningSummary::Auto => {
                    agent_interception::OpenaiReasoningSummary::Auto
                }
                host_agent_interceptor::OpenaiReasoningSummary::Concise => {
                    agent_interception::OpenaiReasoningSummary::Concise
                }
                host_agent_interceptor::OpenaiReasoningSummary::Detailed => {
                    agent_interception::OpenaiReasoningSummary::Detailed
                }
                host_agent_interceptor::OpenaiReasoningSummary::Off => {
                    agent_interception::OpenaiReasoningSummary::Off
                }
                host_agent_interceptor::OpenaiReasoningSummary::On => {
                    agent_interception::OpenaiReasoningSummary::On
                }
            }),
            text_verbosity: options.openai.text_verbosity.map(|value| match value {
                host_agent_interceptor::OpenaiTextVerbosity::Low => {
                    agent_interception::OpenaiTextVerbosity::Low
                }
                host_agent_interceptor::OpenaiTextVerbosity::Medium => {
                    agent_interception::OpenaiTextVerbosity::Medium
                }
                host_agent_interceptor::OpenaiTextVerbosity::High => {
                    agent_interception::OpenaiTextVerbosity::High
                }
            }),
            service_tier: options.openai.service_tier.map(|value| match value {
                host_agent_interceptor::OpenaiServiceTier::Auto => {
                    agent_interception::OpenaiServiceTier::Auto
                }
                host_agent_interceptor::OpenaiServiceTier::Default => {
                    agent_interception::OpenaiServiceTier::Default
                }
                host_agent_interceptor::OpenaiServiceTier::Flex => {
                    agent_interception::OpenaiServiceTier::Flex
                }
                host_agent_interceptor::OpenaiServiceTier::Priority => {
                    agent_interception::OpenaiServiceTier::Priority
                }
            }),
            oauth_transport: options.openai.oauth_transport.map(|value| match value {
                host_agent_interceptor::OpenaiOauthTransport::Auto => {
                    agent_interception::OpenaiOauthTransport::Auto
                }
                host_agent_interceptor::OpenaiOauthTransport::WebSocket => {
                    agent_interception::OpenaiOauthTransport::WebSocket
                }
                host_agent_interceptor::OpenaiOauthTransport::WebSocketCached => {
                    agent_interception::OpenaiOauthTransport::WebSocketCached
                }
                host_agent_interceptor::OpenaiOauthTransport::Sse => {
                    agent_interception::OpenaiOauthTransport::Sse
                }
            }),
        },
    }
}

fn guest_stop_reason(reason: host_agent_interceptor::StopReason) -> agent_interception::StopReason {
    match reason {
        host_agent_interceptor::StopReason::EndTurn => agent_interception::StopReason::EndTurn,
        host_agent_interceptor::StopReason::MaxTokens => agent_interception::StopReason::MaxTokens,
        host_agent_interceptor::StopReason::ToolUse => agent_interception::StopReason::ToolUse,
        host_agent_interceptor::StopReason::StopSequence => {
            agent_interception::StopReason::StopSequence
        }
        host_agent_interceptor::StopReason::ContentFilter => {
            agent_interception::StopReason::ContentFilter
        }
        host_agent_interceptor::StopReason::Cancelled => agent_interception::StopReason::Cancelled,
        host_agent_interceptor::StopReason::Deadline => agent_interception::StopReason::Deadline,
        host_agent_interceptor::StopReason::Error => agent_interception::StopReason::Error,
    }
}

fn host_stop_reason(reason: agent_interception::StopReason) -> host_agent_interceptor::StopReason {
    match reason {
        agent_interception::StopReason::EndTurn => host_agent_interceptor::StopReason::EndTurn,
        agent_interception::StopReason::MaxTokens => host_agent_interceptor::StopReason::MaxTokens,
        agent_interception::StopReason::ToolUse => host_agent_interceptor::StopReason::ToolUse,
        agent_interception::StopReason::StopSequence => {
            host_agent_interceptor::StopReason::StopSequence
        }
        agent_interception::StopReason::ContentFilter => {
            host_agent_interceptor::StopReason::ContentFilter
        }
        agent_interception::StopReason::Cancelled => host_agent_interceptor::StopReason::Cancelled,
        agent_interception::StopReason::Deadline => host_agent_interceptor::StopReason::Deadline,
        agent_interception::StopReason::Error => host_agent_interceptor::StopReason::Error,
    }
}

fn guest_model_usage(usage: host_agent_interceptor::Usage) -> agent_interception::Usage {
    agent_interception::Usage {
        input_tokens: usage.input_tokens,
        output_tokens: usage.output_tokens,
        reasoning_tokens: usage.reasoning_tokens,
        cache_read_tokens: usage.cache_read_tokens,
        cache_write_tokens: usage.cache_write_tokens,
        total_tokens: usage.total_tokens,
        provider_usage: guest_interceptor_json(usage.provider_usage),
    }
}

fn host_model_usage(usage: agent_interception::Usage) -> host_agent_interceptor::Usage {
    host_agent_interceptor::Usage {
        input_tokens: usage.input_tokens,
        output_tokens: usage.output_tokens,
        reasoning_tokens: usage.reasoning_tokens,
        cache_read_tokens: usage.cache_read_tokens,
        cache_write_tokens: usage.cache_write_tokens,
        total_tokens: usage.total_tokens,
        provider_usage: host_interceptor_json(agent_interception::JsonValue {
            root: 0,
            nodes: vec![agent_interception::JsonNode::Null],
        }),
    }
}

fn host_provider_failure(
    failure: agent_interception::ProviderFailure,
) -> host_agent_interceptor::ProviderFailure {
    host_agent_interceptor::ProviderFailure {
        kind: match failure.kind {
            agent_interception::ProviderFailureKind::Retryable => {
                host_agent_interceptor::ProviderFailureKind::Retryable
            }
            agent_interception::ProviderFailureKind::ContextOverflow => {
                host_agent_interceptor::ProviderFailureKind::ContextOverflow
            }
            agent_interception::ProviderFailureKind::Fatal => {
                host_agent_interceptor::ProviderFailureKind::Fatal
            }
        },
        message: failure.message,
        retry_after_ms: failure.retry_after_ms,
    }
}

fn host_mcp_response(response: McpResponse) -> host_mcp_runtime::Response {
    match response {
        McpResponse::Tools(value) => {
            host_mcp_runtime::Response::Tools(host_interceptor_json(value))
        }
        McpResponse::Tool(value) => host_mcp_runtime::Response::Tool(host_interceptor_json(value)),
        McpResponse::Resources(value) => {
            host_mcp_runtime::Response::Resources(host_interceptor_json(value))
        }
        McpResponse::ResourceTemplates(value) => {
            host_mcp_runtime::Response::ResourceTemplates(host_interceptor_json(value))
        }
        McpResponse::Resource(value) => {
            host_mcp_runtime::Response::ResourceResult(host_interceptor_json(value))
        }
        McpResponse::Subscribed => host_mcp_runtime::Response::Subscribed,
        McpResponse::Unsubscribed => host_mcp_runtime::Response::Unsubscribed,
        McpResponse::Prompts(value) => {
            host_mcp_runtime::Response::Prompts(host_interceptor_json(value))
        }
        McpResponse::Prompt(value) => {
            host_mcp_runtime::Response::Prompt(host_interceptor_json(value))
        }
        McpResponse::Direct(value) => {
            host_mcp_runtime::Response::Direct(host_interceptor_json(value))
        }
    }
}

fn host_mcp_pull(pull: McpPull) -> host_mcp_runtime::OperationPoll {
    match pull {
        McpPull::Pending => host_mcp_runtime::OperationPoll::Pending,
        McpPull::Progress(events) => host_mcp_runtime::OperationPoll::ProgressEvents(
            events
                .into_iter()
                .map(|event| host_mcp_runtime::Progress {
                    progress: event.progress,
                    total: event.total,
                    message: event.message,
                })
                .collect(),
        ),
        McpPull::Terminal(terminal) => host_mcp_runtime::OperationPoll::Terminal(match terminal {
            McpTerminal::Complete(response) => {
                host_mcp_runtime::Terminal::Complete(host_mcp_response(response))
            }
            McpTerminal::Cancelled => host_mcp_runtime::Terminal::Cancelled,
            McpTerminal::Deadline => host_mcp_runtime::Terminal::Deadline,
            McpTerminal::Failed(error) => host_mcp_runtime::Terminal::Failed(error),
        }),
    }
}

impl GuestStore {
    fn start_mcp_operation(
        &mut self,
        request: McpRequest,
    ) -> Result<Resource<host_mcp_runtime::Operation>, String> {
        self.dropped_mcp_operations
            .retain(|operation| !operation.is_finished());
        if self.mcp_operations.len() >= MCP_RUNTIME_MAX_OWNED_OPERATIONS {
            return Err("MCP Runtime operation resource limit reached".to_string());
        }
        let operation_context = self.operation_context().clone();
        let activation = self.activation().clone();
        let service = activation
            .mcp_runtime
            .as_ref()
            .expect("declared MCP Runtime service is available");
        let sequence = activation.next_operation.fetch_add(1, Ordering::Relaxed);
        let context = operation_context.mcp_call(
            &activation.activation_id,
            sequence,
            crate::McpCancellation::default(),
        );
        let operation = service.start(request, context, &activation.runtime)?;
        let rep = self.next_mcp_operation_rep;
        self.next_mcp_operation_rep = self
            .next_mcp_operation_rep
            .checked_add(1)
            .ok_or_else(|| "MCP Runtime operation identity exhausted".to_string())?;
        self.mcp_operations.insert(rep, operation);
        Ok(Resource::new_own(rep))
    }
}

impl host_mcp_runtime::Host for GuestStore {
    fn servers(&mut self) -> Vec<host_mcp_runtime::Server> {
        self.activation()
            .mcp_runtime
            .as_ref()
            .expect("declared MCP Runtime service is available")
            .catalog()
            .into_iter()
            .map(|server| host_mcp_runtime::Server {
                name: server.name,
                connected: server.connected,
                capabilities: server.capabilities.map(|capabilities| {
                    host_mcp_runtime::Capabilities {
                        tools: capabilities.tools,
                        resources: capabilities.resources,
                        resource_subscriptions: capabilities.resource_subscriptions,
                        prompts: capabilities.prompts,
                        completion: capabilities.completion,
                        logging: capabilities.logging,
                    }
                }),
            })
            .collect()
    }

    fn list_tools(
        &mut self,
        server: String,
        cursor: Option<String>,
    ) -> Result<Resource<host_mcp_runtime::Operation>, String> {
        self.start_mcp_operation(McpRequest::ListTools { server, cursor })
    }
    fn call_tool(
        &mut self,
        server: String,
        name: String,
        arguments: host_agent_interceptor::JsonValue,
    ) -> Result<Resource<host_mcp_runtime::Operation>, String> {
        self.start_mcp_operation(McpRequest::CallTool {
            server,
            name,
            arguments: guest_interceptor_json(arguments),
        })
    }
    fn list_resources(
        &mut self,
        server: String,
        cursor: Option<String>,
    ) -> Result<Resource<host_mcp_runtime::Operation>, String> {
        self.start_mcp_operation(McpRequest::ListResources { server, cursor })
    }
    fn list_resource_templates(
        &mut self,
        server: String,
        cursor: Option<String>,
    ) -> Result<Resource<host_mcp_runtime::Operation>, String> {
        self.start_mcp_operation(McpRequest::ListResourceTemplates { server, cursor })
    }
    fn read_resource(
        &mut self,
        server: String,
        uri: String,
    ) -> Result<Resource<host_mcp_runtime::Operation>, String> {
        self.start_mcp_operation(McpRequest::ReadResource { server, uri })
    }
    fn subscribe_resource(
        &mut self,
        server: String,
        uri: String,
    ) -> Result<Resource<host_mcp_runtime::Operation>, String> {
        self.start_mcp_operation(McpRequest::SubscribeResource { server, uri })
    }
    fn unsubscribe_resource(
        &mut self,
        server: String,
        uri: String,
    ) -> Result<Resource<host_mcp_runtime::Operation>, String> {
        self.start_mcp_operation(McpRequest::UnsubscribeResource { server, uri })
    }
    fn list_prompts(
        &mut self,
        server: String,
        cursor: Option<String>,
    ) -> Result<Resource<host_mcp_runtime::Operation>, String> {
        self.start_mcp_operation(McpRequest::ListPrompts { server, cursor })
    }
    fn get_prompt(
        &mut self,
        server: String,
        name: String,
        arguments: host_agent_interceptor::JsonValue,
    ) -> Result<Resource<host_mcp_runtime::Operation>, String> {
        self.start_mcp_operation(McpRequest::GetPrompt {
            server,
            name,
            arguments: guest_interceptor_json(arguments),
        })
    }
    fn direct_call(
        &mut self,
        server: String,
        method: String,
        parameters: host_agent_interceptor::JsonValue,
    ) -> Result<Resource<host_mcp_runtime::Operation>, String> {
        self.start_mcp_operation(McpRequest::Direct {
            server,
            method,
            parameters: guest_interceptor_json(parameters),
        })
    }
}

impl host_mcp_runtime::HostOperation for GuestStore {
    fn pull(
        &mut self,
        operation: Resource<host_mcp_runtime::Operation>,
        limit: u32,
    ) -> Result<host_mcp_runtime::OperationPoll, String> {
        self.mcp_operations
            .get(&operation.rep())
            .ok_or_else(|| "unknown MCP Runtime operation resource".to_string())?
            .pull(limit)
            .map(host_mcp_pull)
    }

    fn cancel(&mut self, operation: Resource<host_mcp_runtime::Operation>) {
        if let Some(operation) = self.mcp_operations.get(&operation.rep()) {
            operation.cancel();
        }
    }

    fn drop(&mut self, operation: Resource<host_mcp_runtime::Operation>) -> wasmtime::Result<()> {
        let operation = self
            .mcp_operations
            .remove(&operation.rep())
            .ok_or_else(|| wasmtime::Error::msg("unknown MCP Runtime operation resource"))?;
        operation.cancel();
        self.dropped_mcp_operations.push(operation);
        Ok(())
    }
}

impl host_model_runtime::Host for GuestStore {
    fn catalog(&mut self) -> Vec<host_model_runtime::Model> {
        self.activation()
            .model_runtime
            .as_ref()
            .expect("declared Model Runtime service is available")
            .catalog()
            .into_iter()
            .map(|model| host_model_runtime::Model {
                id: model.id,
                name: model.name,
                context_window: model.context_window,
                max_output_tokens: model.max_output_tokens,
                capabilities: host_model_runtime::Capabilities {
                    streaming: model.capabilities.streaming,
                    tool_use: model.capabilities.tool_use,
                    vision: model.capabilities.vision,
                    thinking: model.capabilities.thinking,
                    system_prompt: model.capabilities.system_prompt,
                    caching: model.capabilities.caching,
                },
            })
            .collect()
    }

    fn infer(
        &mut self,
        request: host_agent_interceptor::ModelRequest,
    ) -> Result<Resource<host_model_runtime::Inference>, String> {
        self.dropped_model_inferences
            .retain(|inference| !inference.is_finished());

        if self.model_inferences.len() >= MODEL_RUNTIME_MAX_CONCURRENT_INFERENCES {
            return Err("Model Runtime inference resource limit reached".to_string());
        }
        let operation = self.operation_context().clone();
        let activation = self.activation().clone();
        let service = activation
            .model_runtime
            .as_ref()
            .expect("declared Model Runtime service is available");
        let sequence = activation.next_operation.fetch_add(1, Ordering::Relaxed);
        let cancellation = crate::ModelCancellation::default();
        let context = operation.model_call(&activation.activation_id, sequence, cancellation);
        let inference =
            service.infer(guest_model_request(request), context, &activation.runtime)?;
        let rep = self.next_model_inference_rep;
        self.next_model_inference_rep = self
            .next_model_inference_rep
            .checked_add(1)
            .ok_or_else(|| "Model Runtime inference identity exhausted".to_string())?;
        self.model_inferences.insert(rep, inference);
        Ok(Resource::new_own(rep))
    }
}

impl host_model_runtime::HostInference for GuestStore {
    fn pull(
        &mut self,
        inference: Resource<host_model_runtime::Inference>,
        limit: u32,
    ) -> Result<host_model_runtime::StreamPoll, String> {
        let inference = self
            .model_inferences
            .get(&inference.rep())
            .ok_or_else(|| "unknown Model Runtime inference resource".to_string())?;
        inference.pull(limit).map(host_model_pull)
    }

    fn cancel(&mut self, inference: Resource<host_model_runtime::Inference>) {
        if let Some(inference) = self.model_inferences.get(&inference.rep()) {
            inference.cancel();
        }
    }

    fn usage(
        &mut self,
        inference: Resource<host_model_runtime::Inference>,
    ) -> Option<host_agent_interceptor::Usage> {
        self.model_inferences
            .get(&inference.rep())
            .and_then(ModelInference::usage)
            .map(host_model_usage)
    }

    fn drop(&mut self, inference: Resource<host_model_runtime::Inference>) -> wasmtime::Result<()> {
        let inference = self
            .model_inferences
            .remove(&inference.rep())
            .ok_or_else(|| wasmtime::Error::msg("unknown Model Runtime inference resource"))?;
        inference.cancel();
        self.dropped_model_inferences.push(inference);
        Ok(())
    }
}

fn host_model_pull(pull: ModelPull) -> host_model_runtime::StreamPoll {
    match pull {
        ModelPull::Pending => host_model_runtime::StreamPoll::Pending,
        ModelPull::Events(events) => host_model_runtime::StreamPoll::Events(
            events.into_iter().map(host_model_stream_event).collect(),
        ),
        ModelPull::Terminal(terminal) => host_model_runtime::StreamPoll::Terminal(match terminal {
            ModelTerminal::End(reason) => {
                host_model_runtime::Terminal::End(host_stop_reason(reason))
            }
            ModelTerminal::Cancelled => host_model_runtime::Terminal::Cancelled,
            ModelTerminal::Deadline => host_model_runtime::Terminal::Deadline,
            ModelTerminal::Lagged => host_model_runtime::Terminal::Lagged,
            ModelTerminal::Failed(failure) => {
                host_model_runtime::Terminal::Failed(host_provider_failure(failure))
            }
        }),
    }
}

fn host_tui_span(span: bindings::mimir::plugin::tui_broker::Span) -> SceneSpan {
    use bindings::mimir::plugin::tui_broker as wit;
    SceneSpan {
        text: span.text,
        tone: match span.tone {
            wit::Tone::Normal => Tone::Normal,
            wit::Tone::Muted => Tone::Muted,
            wit::Tone::Accent => Tone::Accent,
            wit::Tone::Success => Tone::Success,
            wit::Tone::Warning => Tone::Warning,
            wit::Tone::Error => Tone::Error,
        },
        emphasis: match span.emphasis {
            wit::Emphasis::Plain => Emphasis::Plain,
            wit::Emphasis::Bold => Emphasis::Bold,
            wit::Emphasis::Dim => Emphasis::Dim,
        },
    }
}

fn host_tui_spans(spans: Vec<bindings::mimir::plugin::tui_broker::Span>) -> Vec<SceneSpan> {
    spans.into_iter().map(host_tui_span).collect()
}

fn host_tui_line(line: bindings::mimir::plugin::tui_broker::Line) -> SceneLine {
    SceneLine {
        spans: host_tui_spans(line.spans),
        callback: line.callback,
    }
}

fn host_tui_scene(scene: bindings::mimir::plugin::tui_broker::Scene) -> SceneSnapshot {
    use bindings::mimir::plugin::tui_broker as wit;
    SceneSnapshot {
        bounds: SceneBounds {
            min_width: scene.bounds.min_width,
            preferred_width: scene.bounds.preferred_width,
            min_height: scene.bounds.min_height,
            max_height: scene.bounds.max_height,
        },
        callbacks: scene.callbacks,
        blocks: scene
            .blocks
            .into_iter()
            .map(|block| match block {
                wit::Block::Line(line) => SceneBlock::Line(host_tui_line(line)),
                wit::Block::Paragraph(spans) => SceneBlock::Paragraph(host_tui_spans(spans)),
                wit::Block::ItemList(lines) => {
                    SceneBlock::List(lines.into_iter().map(host_tui_line).collect())
                }
                wit::Block::KeyValue(pair) => SceneBlock::KeyValue {
                    key: host_tui_spans(pair.key),
                    value: host_tui_spans(pair.value),
                },
                wit::Block::Progress(progress) => SceneBlock::Progress {
                    label: host_tui_spans(progress.label),
                    current: progress.current,
                    total: progress.total,
                },
                wit::Block::Divider => SceneBlock::Divider,
                wit::Block::Spacer(rows) => SceneBlock::Spacer(rows),
            })
            .collect(),
    }
}

fn host_tui_contribution(
    contribution: bindings::mimir::plugin::tui_broker::Contribution,
) -> SurfaceContribution {
    use bindings::mimir::plugin::tui_broker as wit;
    let kind = match contribution.surface {
        wit::Surface::View(view) => SurfaceKind::View { title: view.title },
        wit::Surface::Panel(panel) => SurfaceKind::Panel {
            role: match panel.role {
                wit::PanelRole::Navigation => PanelRole::Navigation,
                wit::PanelRole::Inspection => PanelRole::Inspection,
                wit::PanelRole::Activity => PanelRole::Activity,
            },
        },
        wit::Surface::HostSlot(child) => SurfaceKind::HostSlot {
            slot: match child.slot {
                wit::HostSlot::AboveTranscript => HostSlot::AboveTranscript,
                wit::HostSlot::BelowTranscript => HostSlot::BelowTranscript,
                wit::HostSlot::AboveComposer => HostSlot::AboveComposer,
            },
        },
        wit::Surface::Overlay(overlay) => SurfaceKind::Overlay {
            modal: overlay.modal,
        },
    };
    SurfaceContribution {
        stable_id: contribution.stable_id,
        author_order: contribution.author_order,
        kind,
        scenes: ResponsiveScenes {
            wide: host_tui_scene(contribution.scenes.wide),
            narrow: contribution.scenes.narrow.map(host_tui_scene),
            tiny: contribution.scenes.tiny.map(host_tui_scene),
        },
    }
}

impl bindings::mimir::plugin::tui_broker::Host for GuestStore {
    fn commit(
        &mut self,
        contributions: Vec<bindings::mimir::plugin::tui_broker::Contribution>,
    ) -> Result<Vec<u64>, String> {
        let activation = self.activation().clone();
        if activation.publication.load(Ordering::Acquire) {
            return Err("TUI contributions are only available during Activation".to_string());
        }
        let broker = activation
            .tui_broker
            .as_ref()
            .expect("declared TUI Broker service is available")
            .clone();
        let owner = TuiOwner::guest(self.plugin_id.clone(), activation.activation_id.clone());
        let contributions = contributions
            .into_iter()
            .map(host_tui_contribution)
            .collect();
        let registrations = broker
            .commit(
                owner.clone(),
                contributions,
                Arc::clone(&activation.publication),
            )
            .map_err(|error| {
                broker.note_diagnostic(TuiDiagnostic {
                    owner,
                    stable_id: "activation-commit".to_string(),
                    message: error.to_string(),
                });
                error.to_string()
            })?;
        let generations = registrations
            .iter()
            .map(|registration| registration.generation().get())
            .collect::<Vec<_>>();
        let mut ledger = activation
            .recovery_ledger
            .lock()
            .map_err(|_| "guest recovery ledger is unavailable".to_string())?;
        for registration in registrations {
            let generation = registration.generation().get();
            ledger.push(
                format!("TUI contribution generation {generation}"),
                move || async move { registration.retire().map_err(|error| error.to_string()) },
            );
        }
        Ok(generations)
    }

    fn refresh(
        &mut self,
        refreshes: Vec<bindings::mimir::plugin::tui_broker::SceneRefresh>,
    ) -> Result<Vec<u64>, String> {
        let activation = self.activation().clone();
        if !activation.publication.load(Ordering::Acquire) {
            return Err("TUI refresh is only available after Activation".to_string());
        }
        let broker = activation
            .tui_broker
            .as_ref()
            .expect("declared TUI Broker service is available")
            .clone();
        let owner = TuiOwner::guest(self.plugin_id.clone(), activation.activation_id.clone());
        let refreshes = refreshes
            .into_iter()
            .map(|refresh| {
                let expected = crate::ContributionGeneration::from_raw(refresh.expected_generation)
                    .ok_or_else(|| "TUI contribution generation must be non-zero".to_string())?;
                Ok(SurfaceRefresh {
                    expected,
                    contribution: host_tui_contribution(refresh.contribution),
                })
            })
            .collect::<Result<Vec<_>, String>>()?;
        let registrations = broker.refresh(owner.clone(), refreshes).map_err(|error| {
            broker.note_diagnostic(TuiDiagnostic {
                owner,
                stable_id: "scene-refresh".to_string(),
                message: error.to_string(),
            });
            error.to_string()
        })?;
        let generations = registrations
            .iter()
            .map(|registration| registration.generation().get())
            .collect::<Vec<_>>();
        let mut ledger = activation
            .recovery_ledger
            .lock()
            .map_err(|_| "guest recovery ledger is unavailable".to_string())?;
        for registration in registrations {
            let generation = registration.generation().get();
            ledger.push(
                format!("TUI contribution generation {generation}"),
                move || async move { registration.retire().map_err(|error| error.to_string()) },
            );
        }
        Ok(generations)
    }
}

impl bindings::mimir::plugin::callback_handlers::Host for GuestStore {}

impl bindings::mimir::plugin::callback_handlers::HostHumanCommand for GuestStore {
    fn new(&mut self) -> Resource<bindings::mimir::plugin::callback_handlers::HumanCommand> {
        self.new_human_callback()
    }

    fn drop(
        &mut self,
        callback: Resource<bindings::mimir::plugin::callback_handlers::HumanCommand>,
    ) -> wasmtime::Result<()> {
        self.human_callbacks
            .remove(&callback.rep())
            .then_some(())
            .ok_or_else(|| wasmtime::Error::msg("unknown Human Command callback resource"))
    }
}

impl bindings::mimir::plugin::callback_handlers::HostLazySkill for GuestStore {
    fn new(&mut self) -> Resource<bindings::mimir::plugin::callback_handlers::LazySkill> {
        self.new_lazy_skill_callback()
    }

    fn drop(
        &mut self,
        callback: Resource<bindings::mimir::plugin::callback_handlers::LazySkill>,
    ) -> wasmtime::Result<()> {
        self.lazy_skill_callbacks
            .remove(&callback.rep())
            .then_some(())
            .ok_or_else(|| wasmtime::Error::msg("unknown lazy-skill callback resource"))
    }
}

impl bindings::mimir::plugin::callback_handlers::HostAgentInterceptor for GuestStore {
    fn new(
        &mut self,
        id: String,
    ) -> Resource<bindings::mimir::plugin::callback_handlers::AgentInterceptor> {
        self.new_agent_callback(id)
    }

    fn id(
        &mut self,
        callback: Resource<bindings::mimir::plugin::callback_handlers::AgentInterceptor>,
    ) -> String {
        self.agent_callback_id(&callback)
            .expect("live Agent Interceptor callback resource")
            .to_string()
    }

    fn drop(
        &mut self,
        callback: Resource<bindings::mimir::plugin::callback_handlers::AgentInterceptor>,
    ) -> wasmtime::Result<()> {
        self.agent_callbacks
            .remove(&callback.rep())
            .map(|_| ())
            .ok_or_else(|| wasmtime::Error::msg("unknown Agent Interceptor callback resource"))
    }
}

impl bindings::mimir::plugin::agent_runtime::Host for GuestStore {
    fn contribute_profile(
        &mut self,
        profile: bindings::mimir::plugin::agent_runtime::Profile,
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
                bindings::mimir::plugin::agent_runtime::BackgroundHint::Either => {
                    GuestAgentBackgroundHint::Either
                }
                bindings::mimir::plugin::agent_runtime::BackgroundHint::PreferForeground => {
                    GuestAgentBackgroundHint::PreferForeground
                }
                bindings::mimir::plugin::agent_runtime::BackgroundHint::PreferBackground => {
                    GuestAgentBackgroundHint::PreferBackground
                }
            },
            isolation: match profile.isolation {
                bindings::mimir::plugin::agent_runtime::Isolation::SharedWorkspace => {
                    GuestAgentIsolation::SharedWorkspace
                }
                bindings::mimir::plugin::agent_runtime::Isolation::IsolatedWorkspace => {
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
        request: host_agent_runtime::StartRequest,
    ) -> Result<Resource<host_agent_runtime::Run>, String> {
        self.dropped_agent_runs.retain(|run| {
            !run.collect()
                .ok()
                .flatten()
                .is_some_and(|outcome| outcome.status.terminal())
        });
        let operation = self.operation_context().clone();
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
        request: host_agent_runtime::Continuation,
    ) -> Result<(), String> {
        let operation = self.operation_context().clone();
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

    fn collect(
        &mut self,
        run: Resource<host_agent_runtime::Run>,
    ) -> Result<Option<host_agent_runtime::Outcome>, String> {
        self.agent_runs
            .get(&run.rep())
            .ok_or_else(|| "unknown Agent Runtime run resource".to_string())?
            .collect()
            .map(|outcome| outcome.map(host_agent_outcome))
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

impl bindings::mimir::plugin::human_commands::Host for GuestStore {
    fn add(&mut self, descriptor: human_commands::Descriptor) -> Result<u64, String> {
        let callback = self
            .activation()
            .contribution_handlers
            .lock()
            .map_err(|_| "guest contribution handlers are unavailable".to_string())?
            .human_command
            .ok_or_else(|| "guest did not export a Human Command handler".to_string())?;
        self.register_command(callback, descriptor, None)
    }

    fn replace(
        &mut self,
        expected_generation: u64,
        descriptor: human_commands::Descriptor,
    ) -> Result<u64, String> {
        let callback = self
            .activation()
            .contribution_handlers
            .lock()
            .map_err(|_| "guest contribution handlers are unavailable".to_string())?
            .human_command
            .ok_or_else(|| "guest did not export a Human Command handler".to_string())?;
        self.register_command(callback, descriptor, Some(expected_generation))
    }

    fn withdraw(&mut self, generation: u64) -> Result<(), String> {
        let activation = self.activation().clone();
        if activation.active_callbacks.load(Ordering::Acquire) != 0 {
            return Err(
                "guest command withdrawal is unavailable during a guest callback".to_string(),
            );
        }
        let recovery = {
            let mut registrations = activation
                .command_registrations
                .lock()
                .map_err(|_| "guest command registrations are unavailable".to_string())?;
            let index = registrations
                .iter()
                .position(|entry| entry.generation == generation)
                .ok_or_else(|| format!("unknown guest command generation {generation}"))?;
            let recovery_id = registrations[index].recovery_id;
            let recovery = activation
                .recovery_ledger
                .lock()
                .map_err(|_| "guest recovery ledger is unavailable".to_string())?
                .remove(recovery_id)
                .ok_or_else(|| format!("guest command generation {generation} has no recovery"))?;
            registrations.remove(index);
            recovery
        };
        activation.runtime.block_on(recovery.recover())
    }
}

impl bindings::mimir::plugin::tool_catalog::Host for GuestStore {
    fn inspect(&mut self, name: String) -> Option<tool_catalog::Inspection> {
        let activation = self.activation();
        let inspection = activation
            .tool_catalog
            .as_ref()
            .and_then(|service| service.catalog.inspect(&name));
        activation
            .tool_checks
            .lock()
            .expect("guest Tool Catalog checks are available")
            .push((name, inspection.as_ref().map(|value| value.generation())));
        inspection.map(|inspection| tool_catalog::Inspection {
            generation: inspection.generation().get(),
        })
    }

    fn add(
        &mut self,
        callback: Resource<bindings::mimir::plugin::callback_handlers::AgentInterceptor>,
        descriptor: tool_catalog::Descriptor,
    ) -> Result<(), String> {
        self.agent_callback_id(&callback)?;
        self.stage_tool(
            GuestAgentInterceptorCallback(callback.rep()),
            descriptor,
            None,
            false,
        )
    }

    fn takeover(
        &mut self,
        expected_generation: u64,
        callback: Resource<bindings::mimir::plugin::callback_handlers::AgentInterceptor>,
        descriptor: tool_catalog::Descriptor,
        pin_predecessor: bool,
    ) -> Result<(), String> {
        self.agent_callback_id(&callback)?;
        self.stage_tool(
            GuestAgentInterceptorCallback(callback.rep()),
            descriptor,
            Some(mimir_tools::ToolGeneration::from_raw(expected_generation)),
            pin_predecessor,
        )
    }

    fn snapshot_current(
        &mut self,
    ) -> Result<Resource<bindings::mimir::plugin::tool_catalog::Snapshot>, String> {
        let activation = self.activation();
        if activation.active_callbacks.load(Ordering::Acquire) == 0 {
            return Err(
                "Tool Catalog snapshots are only available during an admitted callback".to_string(),
            );
        }
        if activation
            .current_tool_context
            .lock()
            .map_err(|_| "guest tool invocation context is unavailable".to_string())?
            .is_none()
        {
            return Err("Tool Catalog snapshots require a tool operation context".to_string());
        }
        let snapshot = activation
            .tool_catalog
            .as_ref()
            .ok_or_else(|| "Tool Catalog service is unavailable".to_string())?
            .catalog
            .view()
            .snapshot();
        let rep = self.next_tool_snapshot_rep;
        self.next_tool_snapshot_rep = self
            .next_tool_snapshot_rep
            .checked_add(1)
            .ok_or_else(|| "Tool Catalog snapshot identity exhausted".to_string())?;
        self.tool_snapshots.insert(rep, snapshot);
        Ok(Resource::new_own(rep))
    }

    fn pinned_predecessor(
        &mut self,
    ) -> Result<Option<Resource<bindings::mimir::plugin::tool_catalog::Predecessor>>, String> {
        let activation = self.activation();
        if activation.active_callbacks.load(Ordering::Acquire) == 0 {
            return Err(
                "predecessor pins are only available during an admitted callback".to_string(),
            );
        }
        let predecessor = activation
            .current_tool_context
            .lock()
            .map_err(|_| "guest tool invocation context is unavailable".to_string())?
            .as_ref()
            .and_then(|context| context.extensions.get::<mimir_tools::PinnedTool>());
        let Some(predecessor) = predecessor else {
            return Ok(None);
        };
        let rep = self.next_tool_predecessor_rep;
        self.next_tool_predecessor_rep = self
            .next_tool_predecessor_rep
            .checked_add(1)
            .ok_or_else(|| "predecessor resource identity exhausted".to_string())?;
        self.tool_predecessors.insert(rep, (*predecessor).clone());
        Ok(Some(Resource::new_own(rep)))
    }
}

impl bindings::mimir::plugin::tool_catalog::HostSnapshot for GuestStore {
    fn invoke(
        &mut self,
        snapshot: Resource<bindings::mimir::plugin::tool_catalog::Snapshot>,
        name: String,
        input: host_agent_interceptor::JsonValue,
    ) -> Result<host_agent_interceptor::ToolResult, String> {
        let tool = self
            .tool_snapshots
            .get(&snapshot.rep())
            .and_then(|snapshot| snapshot.get(&name))
            .cloned()
            .ok_or_else(|| format!("snapshot does not contain tool `{name}`"))?;
        self.invoke_pinned_tool(tool, input)
    }

    fn drop(
        &mut self,
        snapshot: Resource<bindings::mimir::plugin::tool_catalog::Snapshot>,
    ) -> wasmtime::Result<()> {
        self.tool_snapshots.remove(&snapshot.rep());
        Ok(())
    }
}

impl bindings::mimir::plugin::tool_catalog::HostPredecessor for GuestStore {
    fn invoke(
        &mut self,
        predecessor: Resource<bindings::mimir::plugin::tool_catalog::Predecessor>,
        input: host_agent_interceptor::JsonValue,
    ) -> Result<host_agent_interceptor::ToolResult, String> {
        let tool = self
            .tool_predecessors
            .get(&predecessor.rep())
            .cloned()
            .ok_or_else(|| "unknown predecessor resource".to_string())?;
        self.invoke_pinned_tool(tool, input)
    }

    fn drop(
        &mut self,
        predecessor: Resource<bindings::mimir::plugin::tool_catalog::Predecessor>,
    ) -> wasmtime::Result<()> {
        self.tool_predecessors.remove(&predecessor.rep());
        Ok(())
    }
}

impl GuestStore {
    fn invalidate_tool_capabilities(&mut self) {
        self.tool_snapshots.clear();
        self.tool_predecessors.clear();
    }

    fn register_command(
        &mut self,
        callback_resource: GuestHumanCommandCallback,
        descriptor: human_commands::Descriptor,
        expected_generation: Option<u64>,
    ) -> Result<u64, String> {
        let activation = self.activation().clone();
        if expected_generation.is_some_and(|expected| {
            activation
                .command_registrations
                .lock()
                .map_or(true, |registrations| {
                    !registrations
                        .iter()
                        .any(|entry| entry.generation == expected)
                })
        }) {
            return Err(
                "guest command replacement does not own the expected generation".to_string(),
            );
        }
        let descriptor = HumanCommandDescriptor {
            name: descriptor.name,
            description: descriptor.description,
            aliases: descriptor.aliases,
            argument: match descriptor.argument {
                human_commands::Argument::None => HumanCommandArgument::None,
                human_commands::Argument::Optional(hint) => HumanCommandArgument::Optional(hint),
            },
            order: descriptor.order,
        };
        let service = activation
            .human_commands
            .as_ref()
            .ok_or_else(|| "human-commands capability is unavailable".to_string())?
            .clone();
        let callback = activation.interceptor();
        let registration = (service.register)(
            self.plugin_id.clone(),
            activation.activation_id.clone(),
            callback_resource,
            descriptor,
            expected_generation,
            callback,
            activation.gate.clone(),
            Arc::clone(&activation.publication),
        )?;
        let generation = registration.generation();
        let recovery_id = activation
            .recovery_ledger
            .lock()
            .map_err(|_| "guest recovery ledger is unavailable".to_string())?
            .push(
                format!("guest command generation {generation}"),
                move || async move { registration.retire().await },
            );
        activation
            .command_registrations
            .lock()
            .map_err(|_| "guest command registrations are unavailable".to_string())?
            .push(GuestRegistration {
                generation,
                recovery_id,

                _callback_rep: callback_resource.0,
            });
        Ok(generation)
    }

    fn stage_tool(
        &mut self,
        callback: GuestAgentInterceptorCallback,
        descriptor: tool_catalog::Descriptor,
        expected: Option<mimir_tools::ToolGeneration>,
        pin_predecessor: bool,
    ) -> Result<(), String> {
        let activation = self.activation();
        if activation.publication.load(Ordering::Acquire) {
            return Err("Tool Catalog mutations are only available during Activation".to_string());
        }
        let descriptor = ToolCatalogDescriptor {
            name: descriptor.name,
            summary: descriptor.summary,
            usage: descriptor.usage,
            input_schema: guest_interceptor_json(descriptor.input_schema),
            examples: descriptor.examples,
            recovery: descriptor.recovery,
            permission_level: match descriptor.permission_level {
                tool_catalog::PermissionLevel::None => mimir_tools::PermissionLevel::None,
                tool_catalog::PermissionLevel::ReadOnly => mimir_tools::PermissionLevel::ReadOnly,
                tool_catalog::PermissionLevel::Write => mimir_tools::PermissionLevel::Write,
                tool_catalog::PermissionLevel::Execute => mimir_tools::PermissionLevel::Execute,
            },
            use_scope: match descriptor.use_scope {
                tool_catalog::UseScope::AllModes => mimir_tools::ToolUseScope::AllModes,
                tool_catalog::UseScope::PlanOnly => mimir_tools::ToolUseScope::PlanOnly,
                tool_catalog::UseScope::GoalOnly => mimir_tools::ToolUseScope::GoalOnly,
            },
            presentation: guest_interceptor_json(descriptor.presentation),
        };
        let mut mutations = activation
            .tool_mutations
            .lock()
            .map_err(|_| "guest tool mutation set is unavailable".to_string())?;
        if mutations
            .iter()
            .any(|mutation| mutation.descriptor.name == descriptor.name)
        {
            return Err(format!(
                "Activation stages tool `{}` more than once",
                descriptor.name
            ));
        }
        mutations.push(ToolCatalogMutation {
            callback,
            descriptor,
            expected,
            pin_predecessor,
            predecessor: Arc::new(Mutex::new(None)),
        });
        Ok(())
    }

    fn invoke_pinned_tool(
        &self,
        tool: mimir_tools::PinnedTool,
        input: host_agent_interceptor::JsonValue,
    ) -> Result<host_agent_interceptor::ToolResult, String> {
        let activation = self.activation().clone();
        let service = activation
            .tool_catalog
            .as_ref()
            .ok_or_else(|| "Tool Catalog service is unavailable".to_string())?
            .clone();
        let context = activation
            .current_tool_context
            .lock()
            .map_err(|_| "guest tool invocation context is unavailable".to_string())?
            .clone()
            .ok_or_else(|| "Tool invocation requires an admitted callback".to_string())?;
        activation
            .runtime
            .block_on((service.invoke)(
                tool,
                guest_interceptor_json(input),
                context,
            ))
            .map(host_catalog_tool_result)
    }
}

impl bindings::mimir::plugin::agent_interception::Host for GuestStore {
    fn register(
        &mut self,
        callback: Resource<bindings::mimir::plugin::callback_handlers::AgentInterceptor>,
        point: host_agent_interception::Point,
        placement: host_agent_interception::Placement,
    ) -> Result<(), String> {
        self.agent_callback_id(&callback)?;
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
            guest_point(point),
            guest_placement(placement),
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

    fn run_next_model_response_stream(
        &mut self,
    ) -> Result<host_agent_interception::ModelStreamPoll, String> {
        let activation = self.activation();
        let mut current = activation
            .current_model_response_stream_next
            .lock()
            .map_err(|_| "guest model-stream downstream authority is unavailable".to_string())?;
        let Some(next) = current.take() else {
            let message =
                "run-next-model-response-stream is valid exactly once during model-response-stream interception"
                    .to_string();
            activation.mount_failure.report(message.clone());
            return Err(message);
        };
        drop(current);
        next().map(host_model_stream_poll)
    }

    fn run_next_tool_execution(
        &mut self,
        input: host_agent_interception::ToolExecution,
    ) -> Result<host_agent_interception::ToolResult, String> {
        let activation = self.activation();
        let mut current = activation
            .current_tool_execution_next
            .lock()
            .map_err(|_| "guest downstream authority is unavailable".to_string())?;
        let Some(next) = current.take() else {
            let message =
                "run-next-tool-execution is valid exactly once during tool-execution interception"
                    .to_string();
            activation.mount_failure.report(message.clone());
            return Err(message);
        };
        drop(current);
        next(guest_tool_execution(input)).map(host_tool_result)
    }
}

impl GuestStore {
    fn new(plugin_id: String, configuration: String, activation: Option<GuestActivation>) -> Self {
        let host_system = activation
            .as_ref()
            .and_then(|activation| activation.host_system.as_ref())
            .map(HostSystemService::store_state)
            .transpose()
            .expect("validated Host System configuration")
            .unwrap_or_else(|| HostSystemState::unavailable(crate::Frontend::Headless));
        let interrupted = activation
            .as_ref()
            .map(|activation| Arc::clone(&activation.interrupt.interrupted));

        Self {
            host_system,
            next_process_rep: 0,
            processes: HashMap::new(),
            next_callback_rep: 0,
            human_callbacks: HashSet::new(),
            lazy_skill_callbacks: HashSet::new(),
            agent_callbacks: HashMap::new(),

            next_model_inference_rep: 0,
            model_inferences: HashMap::new(),

            dropped_model_inferences: Vec::new(),

            next_mcp_operation_rep: 0,
            mcp_operations: HashMap::new(),
            dropped_mcp_operations: Vec::new(),

            next_agent_run_rep: 0,
            agent_runs: HashMap::new(),
            dropped_agent_runs: Vec::new(),

            next_state_cursor_rep: 0,
            state_cursors: HashMap::new(),

            next_tool_snapshot_rep: 0,
            tool_snapshots: HashMap::new(),
            next_tool_predecessor_rep: 0,
            tool_predecessors: HashMap::new(),
            limits: StoreLimitsBuilder::new()
                .memory_size(MAX_LINEAR_MEMORY_BYTES)
                .table_elements(MAX_TABLE_ELEMENTS)
                .instances(MAX_CORE_INSTANCES)
                .memories(MAX_MEMORIES)
                .tables(MAX_TABLES)
                .trap_on_grow_failure(true)
                .build(),
            plugin_id,
            configuration,
            call_context: None,
            interrupted,

            activation,
        }
    }
    fn shutdown_owned_processes(&mut self) -> Vec<String> {
        let processes = std::mem::take(&mut self.processes);
        let mut errors = Vec::new();
        for (rep, mut process) in processes {
            if let Err(error) = process.cancel() {
                errors.push(format!("process resource {rep} cleanup failed: {error}"));
            }
        }
        errors
    }

    fn take_model_inferences(&mut self) -> Vec<ModelInference> {
        let mut inferences = std::mem::take(&mut self.dropped_model_inferences);
        inferences.extend(
            self.model_inferences
                .drain()
                .map(|(_, inference)| inference),
        );
        inferences
    }

    fn take_mcp_operations(&mut self) -> Vec<McpOperation> {
        let mut operations = std::mem::take(&mut self.dropped_mcp_operations);
        operations.extend(self.mcp_operations.drain().map(|(_, operation)| operation));
        operations
    }

    fn take_agent_runs(&mut self) -> Vec<AgentRun> {
        let mut runs = std::mem::take(&mut self.dropped_agent_runs);
        runs.extend(self.agent_runs.drain().map(|(_, run)| run));
        runs
    }

    pub(crate) fn host_resource_table(&mut self) -> &mut component::ResourceTable {
        self.host_system.table()
    }

    fn next_callback_rep(&mut self) -> u32 {
        let rep = self.next_callback_rep;
        self.next_callback_rep = self.next_callback_rep.wrapping_add(1);
        rep
    }

    fn new_human_callback(
        &mut self,
    ) -> Resource<bindings::mimir::plugin::callback_handlers::HumanCommand> {
        let rep = self.next_callback_rep();
        self.human_callbacks.insert(rep);
        Resource::new_own(rep)
    }

    fn new_lazy_skill_callback(
        &mut self,
    ) -> Resource<bindings::mimir::plugin::callback_handlers::LazySkill> {
        let rep = self.next_callback_rep();
        self.lazy_skill_callbacks.insert(rep);
        Resource::new_own(rep)
    }

    fn new_agent_callback(
        &mut self,
        id: String,
    ) -> Resource<bindings::mimir::plugin::callback_handlers::AgentInterceptor> {
        let rep = self.next_callback_rep();
        self.agent_callbacks.insert(rep, id);
        Resource::new_own(rep)
    }

    fn agent_callback_id(
        &self,
        callback: &Resource<bindings::mimir::plugin::callback_handlers::AgentInterceptor>,
    ) -> Result<&str, String> {
        self.agent_callbacks
            .get(&callback.rep())
            .map(String::as_str)
            .ok_or_else(|| "unknown Agent Interceptor callback resource".to_string())
    }

    fn process_interruption(&self) -> Option<host_process::ProcessError> {
        if self
            .interrupted
            .as_ref()
            .is_some_and(|interrupted| interrupted.load(Ordering::SeqCst))
        {
            return Some(host_process::ProcessError::Cancelled);
        }
        let context = self.call_context.as_ref().or_else(|| {
            self.activation
                .as_ref()
                .map(|activation| &activation.context)
        })?;
        if context.deadline_reached() {
            Some(host_process::ProcessError::Deadline)
        } else if context.is_cancelled() {
            Some(host_process::ProcessError::Cancelled)
        } else {
            None
        }
    }

    fn operation_context(&self) -> &OperationContext {
        self.call_context
            .as_ref()
            .unwrap_or(&self.activation().context)
    }

    fn activation(&self) -> &GuestActivation {
        self.activation
            .as_ref()
            .expect("foundation imports are callable only during activation")
    }
}

impl wasmtime_wasi::WasiView for GuestStore {
    fn ctx(&mut self) -> wasmtime_wasi::WasiCtxView<'_> {
        wasmtime_wasi::WasiView::ctx(&mut self.host_system)
    }
}

impl wasmtime_wasi::p2::bindings::sync::io::poll::Host for GuestStore {
    fn poll(
        &mut self,
        pollables: Vec<Resource<wasmtime_wasi_io::poll::DynPollable>>,
    ) -> wasmtime::Result<Vec<u32>> {
        if pollables.is_empty() {
            return Err(wasmtime::Error::msg("cannot poll an empty pollable list"));
        }
        loop {
            if let Some(error) = self.process_interruption() {
                return Err(wasmtime::Error::msg(format!(
                    "Host System operation interrupted: {error:?}"
                )));
            }
            let mut ready = Vec::new();
            for (index, pollable) in pollables.iter().enumerate() {
                if <component::ResourceTable as wasmtime_wasi::p2::bindings::sync::io::poll::HostPollable>::ready(
                    self.host_resource_table(),
                    Resource::new_borrow(pollable.rep()),
                )? {
                    ready.push(u32::try_from(index)?);
                }
            }
            if !ready.is_empty() {
                return Ok(ready);
            }
            std::thread::sleep(Duration::from_millis(10));
        }
    }
}

impl wasmtime_wasi::p2::bindings::sync::io::poll::HostPollable for GuestStore {
    fn ready(
        &mut self,
        pollable: Resource<wasmtime_wasi_io::poll::DynPollable>,
    ) -> wasmtime::Result<bool> {
        if let Some(error) = self.process_interruption() {
            return Err(wasmtime::Error::msg(format!(
                "Host System operation interrupted: {error:?}"
            )));
        }
        <component::ResourceTable as wasmtime_wasi::p2::bindings::sync::io::poll::HostPollable>::ready(
            self.host_resource_table(),
            pollable,
        )
    }

    fn block(
        &mut self,
        pollable: Resource<wasmtime_wasi_io::poll::DynPollable>,
    ) -> wasmtime::Result<()> {
        loop {
            if self.ready(Resource::new_borrow(pollable.rep()))? {
                return Ok(());
            }
            std::thread::sleep(Duration::from_millis(10));
        }
    }

    fn drop(
        &mut self,
        pollable: Resource<wasmtime_wasi_io::poll::DynPollable>,
    ) -> wasmtime::Result<()> {
        <component::ResourceTable as wasmtime_wasi::p2::bindings::sync::io::poll::HostPollable>::drop(
            self.host_resource_table(),
            pollable,
        )
    }
}

fn interrupted_stream_error(
    error: host_process::ProcessError,
) -> wasmtime_wasi_io::streams::StreamError {
    wasmtime_wasi_io::streams::StreamError::trap(&format!(
        "Host System operation interrupted: {error:?}"
    ))
}

impl wasmtime_wasi::p2::bindings::sync::io::streams::Host for GuestStore {
    fn convert_stream_error(
        &mut self,
        error: wasmtime_wasi_io::streams::StreamError,
    ) -> wasmtime::Result<wasmtime_wasi::p2::bindings::sync::io::streams::StreamError> {
        <component::ResourceTable as wasmtime_wasi::p2::bindings::sync::io::streams::Host>::convert_stream_error(
            self.host_resource_table(),
            error,
        )
    }
}

impl wasmtime_wasi::p2::bindings::sync::io::streams::HostInputStream for GuestStore {
    fn read(
        &mut self,
        stream: Resource<wasmtime_wasi_io::streams::DynInputStream>,
        len: u64,
    ) -> wasmtime_wasi_io::streams::StreamResult<Vec<u8>> {
        <component::ResourceTable as wasmtime_wasi::p2::bindings::sync::io::streams::HostInputStream>::read(
            self.host_resource_table(), stream, len,
        )
    }

    fn blocking_read(
        &mut self,
        stream: Resource<wasmtime_wasi_io::streams::DynInputStream>,
        len: u64,
    ) -> wasmtime_wasi_io::streams::StreamResult<Vec<u8>> {
        if len == 0 {
            return self.read(stream, len);
        }
        loop {
            if let Some(error) = self.process_interruption() {
                return Err(interrupted_stream_error(error));
            }
            let bytes = self.read(Resource::new_borrow(stream.rep()), len)?;
            if !bytes.is_empty() {
                return Ok(bytes);
            }
            std::thread::sleep(Duration::from_millis(10));
        }
    }

    fn skip(
        &mut self,
        stream: Resource<wasmtime_wasi_io::streams::DynInputStream>,
        len: u64,
    ) -> wasmtime_wasi_io::streams::StreamResult<u64> {
        <component::ResourceTable as wasmtime_wasi::p2::bindings::sync::io::streams::HostInputStream>::skip(
            self.host_resource_table(), stream, len,
        )
    }

    fn blocking_skip(
        &mut self,
        stream: Resource<wasmtime_wasi_io::streams::DynInputStream>,
        len: u64,
    ) -> wasmtime_wasi_io::streams::StreamResult<u64> {
        if len == 0 {
            return self.skip(stream, len);
        }
        loop {
            if let Some(error) = self.process_interruption() {
                return Err(interrupted_stream_error(error));
            }
            let skipped = self.skip(Resource::new_borrow(stream.rep()), len)?;
            if skipped != 0 {
                return Ok(skipped);
            }
            std::thread::sleep(Duration::from_millis(10));
        }
    }

    fn subscribe(
        &mut self,
        stream: Resource<wasmtime_wasi_io::streams::DynInputStream>,
    ) -> wasmtime::Result<Resource<wasmtime_wasi_io::poll::DynPollable>> {
        <component::ResourceTable as wasmtime_wasi::p2::bindings::sync::io::streams::HostInputStream>::subscribe(
            self.host_resource_table(), stream,
        )
    }

    fn drop(
        &mut self,
        stream: Resource<wasmtime_wasi_io::streams::DynInputStream>,
    ) -> wasmtime::Result<()> {
        <component::ResourceTable as wasmtime_wasi::p2::bindings::sync::io::streams::HostInputStream>::drop(
            self.host_resource_table(), stream,
        )
    }
}

impl wasmtime_wasi::p2::bindings::sync::io::streams::HostOutputStream for GuestStore {
    fn check_write(
        &mut self,
        stream: Resource<wasmtime_wasi_io::streams::DynOutputStream>,
    ) -> wasmtime_wasi_io::streams::StreamResult<u64> {
        <component::ResourceTable as wasmtime_wasi::p2::bindings::sync::io::streams::HostOutputStream>::check_write(
            self.host_resource_table(), stream,
        )
    }

    fn write(
        &mut self,
        stream: Resource<wasmtime_wasi_io::streams::DynOutputStream>,
        contents: Vec<u8>,
    ) -> wasmtime_wasi_io::streams::StreamResult<()> {
        <component::ResourceTable as wasmtime_wasi::p2::bindings::sync::io::streams::HostOutputStream>::write(
            self.host_resource_table(), stream, contents,
        )
    }

    fn blocking_write_and_flush(
        &mut self,
        stream: Resource<wasmtime_wasi_io::streams::DynOutputStream>,
        contents: Vec<u8>,
    ) -> wasmtime_wasi_io::streams::StreamResult<()> {
        if contents.len() > 4096 {
            return Err(wasmtime_wasi_io::streams::StreamError::trap(
                "Buffer too large for blocking-write-and-flush (expected at most 4096)",
            ));
        }
        let mut offset = 0;
        while offset < contents.len() {
            if let Some(error) = self.process_interruption() {
                return Err(interrupted_stream_error(error));
            }
            let permit = usize::try_from(self.check_write(Resource::new_borrow(stream.rep()))?)
                .unwrap_or(usize::MAX);
            if permit == 0 {
                std::thread::sleep(Duration::from_millis(10));
                continue;
            }
            let end = contents.len().min(offset.saturating_add(permit));
            self.write(
                Resource::new_borrow(stream.rep()),
                contents[offset..end].to_vec(),
            )?;
            offset = end;
        }
        self.blocking_flush(stream)
    }

    fn flush(
        &mut self,
        stream: Resource<wasmtime_wasi_io::streams::DynOutputStream>,
    ) -> wasmtime_wasi_io::streams::StreamResult<()> {
        <component::ResourceTable as wasmtime_wasi::p2::bindings::sync::io::streams::HostOutputStream>::flush(
            self.host_resource_table(), stream,
        )
    }

    fn blocking_flush(
        &mut self,
        stream: Resource<wasmtime_wasi_io::streams::DynOutputStream>,
    ) -> wasmtime_wasi_io::streams::StreamResult<()> {
        self.flush(Resource::new_borrow(stream.rep()))?;
        let pollable = self
            .subscribe(Resource::new_borrow(stream.rep()))
            .map_err(wasmtime_wasi_io::streams::StreamError::Trap)?;
        let wait = <Self as wasmtime_wasi::p2::bindings::sync::io::poll::HostPollable>::block(
            self,
            Resource::new_borrow(pollable.rep()),
        )
        .map_err(wasmtime_wasi_io::streams::StreamError::Trap);
        let drop = <Self as wasmtime_wasi::p2::bindings::sync::io::poll::HostPollable>::drop(
            self, pollable,
        )
        .map_err(wasmtime_wasi_io::streams::StreamError::Trap);
        wait?;
        drop
    }

    fn subscribe(
        &mut self,
        stream: Resource<wasmtime_wasi_io::streams::DynOutputStream>,
    ) -> wasmtime::Result<Resource<wasmtime_wasi_io::poll::DynPollable>> {
        <component::ResourceTable as wasmtime_wasi::p2::bindings::sync::io::streams::HostOutputStream>::subscribe(
            self.host_resource_table(), stream,
        )
    }

    fn write_zeroes(
        &mut self,
        stream: Resource<wasmtime_wasi_io::streams::DynOutputStream>,
        len: u64,
    ) -> wasmtime_wasi_io::streams::StreamResult<()> {
        <component::ResourceTable as wasmtime_wasi::p2::bindings::sync::io::streams::HostOutputStream>::write_zeroes(
            self.host_resource_table(), stream, len,
        )
    }

    fn blocking_write_zeroes_and_flush(
        &mut self,
        stream: Resource<wasmtime_wasi_io::streams::DynOutputStream>,
        len: u64,
    ) -> wasmtime_wasi_io::streams::StreamResult<()> {
        if len > 4096 {
            return Err(wasmtime_wasi_io::streams::StreamError::trap(
                "Buffer too large for blocking-write-zeroes-and-flush (expected at most 4096)",
            ));
        }
        self.blocking_write_and_flush(stream, vec![0; len as usize])
    }

    fn splice(
        &mut self,
        destination: Resource<wasmtime_wasi_io::streams::DynOutputStream>,
        source: Resource<wasmtime_wasi_io::streams::DynInputStream>,
        len: u64,
    ) -> wasmtime_wasi_io::streams::StreamResult<u64> {
        <component::ResourceTable as wasmtime_wasi::p2::bindings::sync::io::streams::HostOutputStream>::splice(
            self.host_resource_table(), destination, source, len,
        )
    }

    fn blocking_splice(
        &mut self,
        destination: Resource<wasmtime_wasi_io::streams::DynOutputStream>,
        source: Resource<wasmtime_wasi_io::streams::DynInputStream>,
        len: u64,
    ) -> wasmtime_wasi_io::streams::StreamResult<u64> {
        if len == 0 {
            return Ok(0);
        }
        loop {
            if let Some(error) = self.process_interruption() {
                return Err(interrupted_stream_error(error));
            }
            let transferred = self.splice(
                Resource::new_borrow(destination.rep()),
                Resource::new_borrow(source.rep()),
                len,
            )?;
            if transferred != 0 {
                return Ok(transferred);
            }
            std::thread::sleep(Duration::from_millis(10));
        }
    }

    fn drop(
        &mut self,
        stream: Resource<wasmtime_wasi_io::streams::DynOutputStream>,
    ) -> wasmtime::Result<()> {
        <component::ResourceTable as wasmtime_wasi::p2::bindings::sync::io::streams::HostOutputStream>::drop(
            self.host_resource_table(), stream,
        )
    }
}

impl wasmtime_wasi_http::WasiHttpView for GuestStore {
    fn http(&mut self) -> wasmtime_wasi_http::WasiHttpCtxView<'_> {
        wasmtime_wasi_http::WasiHttpView::http(&mut self.host_system)
    }
}

fn process_error(error: impl ToString) -> host_process::ProcessError {
    host_process::ProcessError::Failed(error.to_string())
}

fn process_status(status: ExitStatus) -> host_process::ExitStatus {
    host_process::ExitStatus {
        success: status.success(),
        code: status.code(),
    }
}

impl host_process::Host for GuestStore {
    fn start(
        &mut self,
        options: host_process::StartOptions,
    ) -> Result<Resource<host_process::Child>, host_process::ProcessError> {
        if let Some(error) = self.process_interruption() {
            return Err(error);
        }
        if self.processes.len() >= MAX_OWNED_PROCESSES {
            return Err(host_process::ProcessError::LimitExhausted);
        }

        let rep = self.next_process_rep;
        self.next_process_rep = self
            .next_process_rep
            .checked_add(1)
            .ok_or(host_process::ProcessError::LimitExhausted)?;
        let mut command = Command::new(options.program);
        command
            .args(options.arguments)
            .env_clear()
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            command.process_group(0);
        }
        command.current_dir(
            options
                .working_directory
                .as_deref()
                .map(std::path::Path::new)
                .unwrap_or_else(|| self.host_system.workspace()),
        );
        command.envs(
            options
                .environment
                .into_iter()
                .map(|variable| (variable.name, variable.value)),
        );
        let mut child = command.spawn().map_err(process_error)?;
        #[cfg(unix)]
        let process_group = nix::unistd::Pid::from_raw(
            i32::try_from(child.id()).map_err(|_| process_error("process id overflow"))?,
        );
        let (stdin, stdin_worker) = child
            .stdin
            .take()
            .map(process_input)
            .ok_or_else(|| process_error("process stdin unavailable"))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| process_error("process stdout unavailable"))?;
        let stderr = child
            .stderr
            .take()
            .ok_or_else(|| process_error("process stderr unavailable"))?;
        self.processes.insert(
            rep,
            OwnedProcess {
                child,
                stdin: Some(stdin),
                stdin_worker: Some(stdin_worker),
                stdout: ProcessPipe::new(stdout),
                stderr: ProcessPipe::new(stderr),
                terminal: None,
                #[cfg(unix)]
                process_group: Some(process_group),
            },
        );
        Ok(Resource::new_own(rep))
    }
}

impl host_process::HostChild for GuestStore {
    fn write_stdin(
        &mut self,
        child: Resource<host_process::Child>,
        bytes: Vec<u8>,
    ) -> Result<u64, host_process::ProcessError> {
        if let Some(error) = self.process_interruption() {
            return Err(error);
        }
        if bytes.len() > MAX_PROCESS_IO_BYTES {
            return Err(host_process::ProcessError::LimitExhausted);
        }
        let process = self
            .processes
            .get_mut(&child.rep())
            .ok_or_else(|| process_error("unknown process resource"))?;
        let stdin = process
            .stdin
            .as_mut()
            .ok_or_else(|| process_error("process stdin is closed"))?;
        let byte_count = bytes.len() as u64;
        match stdin.try_send(bytes) {
            Ok(()) => Ok(byte_count),
            Err(TrySendError::Full(bytes)) => {
                if bytes.is_empty() {
                    Ok(0)
                } else {
                    Err(host_process::ProcessError::LimitExhausted)
                }
            }
            Err(TrySendError::Disconnected(_)) => {
                process.stdin.take();
                Err(process_error("process stdin is closed"))
            }
        }
    }

    fn close_stdin(
        &mut self,
        child: Resource<host_process::Child>,
    ) -> Result<(), host_process::ProcessError> {
        if let Some(error) = self.process_interruption() {
            return Err(error);
        }
        let process = self
            .processes
            .get_mut(&child.rep())
            .ok_or_else(|| process_error("unknown process resource"))?;
        process.stdin.take();
        Ok(())
    }

    fn read_stdout(
        &mut self,
        child: Resource<host_process::Child>,
        max_bytes: u64,
    ) -> Result<host_process::StreamRead, host_process::ProcessError> {
        if let Some(error) = self.process_interruption() {
            return Err(error);
        }
        let process = self
            .processes
            .get_mut(&child.rep())
            .ok_or_else(|| process_error("unknown process resource"))?;
        process.stdout.read(max_bytes)
    }

    fn read_stderr(
        &mut self,
        child: Resource<host_process::Child>,
        max_bytes: u64,
    ) -> Result<host_process::StreamRead, host_process::ProcessError> {
        if let Some(error) = self.process_interruption() {
            return Err(error);
        }
        let process = self
            .processes
            .get_mut(&child.rep())
            .ok_or_else(|| process_error("unknown process resource"))?;
        process.stderr.read(max_bytes)
    }

    fn try_wait(
        &mut self,
        child: Resource<host_process::Child>,
    ) -> Result<Option<host_process::ExitStatus>, host_process::ProcessError> {
        if let Some(error) = self.process_interruption() {
            return Err(error);
        }
        let process = self
            .processes
            .get_mut(&child.rep())
            .ok_or_else(|| process_error("unknown process resource"))?;
        process
            .try_wait()
            .map(|status| status.map(process_status))
            .map_err(process_error)
    }

    fn wait(
        &mut self,
        child: Resource<host_process::Child>,
    ) -> Result<host_process::ExitStatus, host_process::ProcessError> {
        loop {
            if let Some(error) = self.process_interruption() {
                let process = self
                    .processes
                    .get_mut(&child.rep())
                    .ok_or_else(|| process_error("unknown process resource"))?;
                process.cancel().map_err(process_error)?;
                return Err(error);
            }
            if let Some(status) = self.try_wait(Resource::new_borrow(child.rep()))? {
                return Ok(status);
            }
            std::thread::sleep(Duration::from_millis(10));
        }
    }

    fn cancel(
        &mut self,
        child: Resource<host_process::Child>,
    ) -> Result<(), host_process::ProcessError> {
        self.processes
            .get_mut(&child.rep())
            .ok_or_else(|| process_error("unknown process resource"))?
            .cancel()
            .map_err(process_error)
    }

    fn handoff(
        &mut self,
        _child: Resource<host_process::Child>,
    ) -> Result<(), host_process::ProcessError> {
        Err(host_process::ProcessError::HandoffUnsupported(format!(
            "{} frontend has no process ownership transfer; {}",
            self.host_system.frontend.as_str(),
            crate::HOST_SYSTEM_RECOVERY_LIMITATIONS
        )))
    }

    fn drop(&mut self, child: Resource<host_process::Child>) -> wasmtime::Result<()> {
        let mut process = self
            .processes
            .remove(&child.rep())
            .ok_or_else(|| wasmtime::Error::msg("unknown process resource"))?;
        process
            .cancel()
            .map_err(|error| wasmtime::Error::msg(error.to_string()))
    }
}

impl bindings::mimir::plugin::plugin_runtime::Host for GuestStore {
    fn configuration(&mut self) -> String {
        self.configuration.clone()
    }

    fn current_operation(&mut self) -> bindings::mimir::plugin::plugin_runtime::Operation {
        let snapshot = self.operation_context().snapshot();
        bindings::mimir::plugin::plugin_runtime::Operation {
            frontend: match snapshot.frontend {
                crate::Frontend::Tui => bindings::mimir::plugin::plugin_runtime::Frontend::Tui,
                crate::Frontend::Headless => {
                    bindings::mimir::plugin::plugin_runtime::Frontend::Headless
                }
                crate::Frontend::Acp => bindings::mimir::plugin::plugin_runtime::Frontend::Acp,
            },
            session_id: snapshot.session_id,
            workspace_id: snapshot.workspace_id,
            operation_id: snapshot.operation_id,
            deadline_remaining_ms: snapshot.deadline_remaining_ms,
            cancelled: snapshot.cancelled,
        }
    }

    fn is_cancelled(&mut self) -> bool {
        self.operation_context().is_cancelled()
    }

    fn emit_diagnostic(
        &mut self,
        severity: bindings::mimir::plugin::plugin_runtime::Severity,
        code: String,
        message: String,
    ) {
        let severity = match severity {
            bindings::mimir::plugin::plugin_runtime::Severity::Info => {
                crate::DiagnosticSeverity::Info
            }
            bindings::mimir::plugin::plugin_runtime::Severity::Warning => {
                crate::DiagnosticSeverity::Warning
            }
            bindings::mimir::plugin::plugin_runtime::Severity::Error => {
                crate::DiagnosticSeverity::Error
            }
        };
        let context = self.operation_context().clone();
        self.activation()
            .diagnostics
            .as_ref()
            .expect("declared Plugin Runtime service is available")
            .emit(&context, severity, code, message);
    }

    fn request_revision(&mut self, reason: String) -> Result<(), String> {
        self.activation().revision.request(&reason)
    }
}

impl bindings::mimir::plugin::session_observation::Host for GuestStore {
    fn current(&mut self) -> Option<bindings::mimir::plugin::session_observation::Observation> {
        self.activation()
            .current_observation
            .lock()
            .expect("guest observation state")
            .clone()
    }
}

fn wit_state_scope(scope: bindings::mimir::plugin::plugin_state::StateScope) -> StateScope {
    match scope {
        bindings::mimir::plugin::plugin_state::StateScope::Session => StateScope::Session,
        bindings::mimir::plugin::plugin_state::StateScope::TrustedProject => {
            StateScope::TrustedProject
        }
        bindings::mimir::plugin::plugin_state::StateScope::Global => StateScope::Global,
    }
}

fn wit_state_entry(entry: crate::StateEntry) -> bindings::mimir::plugin::plugin_state::Entry {
    bindings::mimir::plugin::plugin_state::Entry {
        key: entry.key,
        revision: entry.revision,
        value: entry.value,
    }
}

fn wit_state_error(error: StateError) -> bindings::mimir::plugin::plugin_state::StateError {
    use bindings::mimir::plugin::plugin_state as wit;
    match error {
        StateError::InvalidKey => wit::StateError::InvalidKey,
        StateError::InvalidPrefix => wit::StateError::InvalidPrefix,
        StateError::ValueTooLarge => wit::StateError::ValueTooLarge,
        StateError::QuotaExceeded => wit::StateError::QuotaExceeded,
        StateError::RevisionConflict { operation, current } => {
            wit::StateError::RevisionConflict(wit::RevisionConflict { operation, current })
        }
        StateError::StaleCursor { current } => wit::StateError::StaleCursor(current),
        StateError::Unavailable(message) => wit::StateError::Unavailable(message),
    }
}

fn host_state_mutation(mutation: bindings::mimir::plugin::plugin_state::Mutation) -> StateMutation {
    use bindings::mimir::plugin::plugin_state::Mutation;
    match mutation {
        Mutation::Put(put) => StateMutation::Put {
            key: put.key,
            expected_revision: put.expected_revision,
            value: put.value,
        },
        Mutation::Delete(delete) => StateMutation::Delete {
            key: delete.key,
            expected_revision: delete.expected_revision,
        },
    }
}

fn wit_state_mutation_result(
    result: StateMutationResult,
) -> bindings::mimir::plugin::plugin_state::MutationResult {
    match result {
        StateMutationResult::Put(revision) => {
            bindings::mimir::plugin::plugin_state::MutationResult::Put(revision)
        }
        StateMutationResult::Deleted => {
            bindings::mimir::plugin::plugin_state::MutationResult::Deleted
        }
    }
}

impl bindings::mimir::plugin::plugin_state::HostCursor for GuestStore {
    fn next(
        &mut self,
        cursor: Resource<bindings::mimir::plugin::plugin_state::Cursor>,
        limit: u32,
    ) -> Result<
        Vec<bindings::mimir::plugin::plugin_state::Entry>,
        bindings::mimir::plugin::plugin_state::StateError,
    > {
        self.state_cursors
            .get_mut(&cursor.rep())
            .ok_or_else(|| {
                bindings::mimir::plugin::plugin_state::StateError::Unavailable(
                    "unknown Plugin State cursor".to_string(),
                )
            })?
            .next(limit)
            .map(|entries| entries.into_iter().map(wit_state_entry).collect())
            .map_err(wit_state_error)
    }

    fn drop(
        &mut self,
        cursor: Resource<bindings::mimir::plugin::plugin_state::Cursor>,
    ) -> wasmtime::Result<()> {
        self.state_cursors
            .remove(&cursor.rep())
            .map(|_| ())
            .ok_or_else(|| wasmtime::Error::msg("unknown Plugin State cursor"))
    }
}

impl bindings::mimir::plugin::plugin_state::Host for GuestStore {
    fn get(
        &mut self,
        scope: bindings::mimir::plugin::plugin_state::StateScope,
        key: Vec<u8>,
    ) -> Result<
        Option<bindings::mimir::plugin::plugin_state::Entry>,
        bindings::mimir::plugin::plugin_state::StateError,
    > {
        self.activation()
            .plugin_state
            .as_ref()
            .expect("declared Plugin State service is available")
            .get(&self.plugin_id, wit_state_scope(scope), &key)
            .map(|entry| entry.map(wit_state_entry))
            .map_err(wit_state_error)
    }

    fn put(
        &mut self,
        scope: bindings::mimir::plugin::plugin_state::StateScope,
        key: Vec<u8>,
        expected_revision: Option<u64>,
        value: Vec<u8>,
    ) -> Result<u64, bindings::mimir::plugin::plugin_state::StateError> {
        self.activation()
            .plugin_state
            .as_ref()
            .expect("declared Plugin State service is available")
            .put(
                &self.plugin_id,
                wit_state_scope(scope),
                key,
                expected_revision,
                value,
            )
            .map_err(wit_state_error)
    }

    fn delete(
        &mut self,
        scope: bindings::mimir::plugin::plugin_state::StateScope,
        key: Vec<u8>,
        expected_revision: u64,
    ) -> Result<(), bindings::mimir::plugin::plugin_state::StateError> {
        self.activation()
            .plugin_state
            .as_ref()
            .expect("declared Plugin State service is available")
            .delete(
                &self.plugin_id,
                wit_state_scope(scope),
                key,
                expected_revision,
            )
            .map_err(wit_state_error)
    }

    fn batch(
        &mut self,
        scope: bindings::mimir::plugin::plugin_state::StateScope,
        mutations: Vec<bindings::mimir::plugin::plugin_state::Mutation>,
    ) -> Result<
        Vec<bindings::mimir::plugin::plugin_state::MutationResult>,
        bindings::mimir::plugin::plugin_state::StateError,
    > {
        self.activation()
            .plugin_state
            .as_ref()
            .expect("declared Plugin State service is available")
            .batch(
                &self.plugin_id,
                wit_state_scope(scope),
                mutations.into_iter().map(host_state_mutation).collect(),
            )
            .map(|results| results.into_iter().map(wit_state_mutation_result).collect())
            .map_err(wit_state_error)
    }

    fn scan(
        &mut self,
        scope: bindings::mimir::plugin::plugin_state::StateScope,
        prefix: Vec<u8>,
    ) -> Result<
        Resource<bindings::mimir::plugin::plugin_state::Cursor>,
        bindings::mimir::plugin::plugin_state::StateError,
    > {
        let cursor = self
            .activation()
            .plugin_state
            .as_ref()
            .expect("declared Plugin State service is available")
            .cursor(&self.plugin_id, wit_state_scope(scope), prefix)
            .map_err(wit_state_error)?;
        let rep = self.next_state_cursor_rep;
        self.next_state_cursor_rep =
            self.next_state_cursor_rep.checked_add(1).ok_or_else(|| {
                bindings::mimir::plugin::plugin_state::StateError::Unavailable(
                    "Plugin State cursor identity exhausted".to_string(),
                )
            })?;
        self.state_cursors.insert(rep, cursor);
        Ok(Resource::new_own(rep))
    }
}

fn wit_prompt_stability(
    stability: bindings::mimir::plugin::prompt_context::SectionStability,
) -> mimir_tools::prompt_context::PromptStability {
    match stability {
        bindings::mimir::plugin::prompt_context::SectionStability::Stable => {
            mimir_tools::prompt_context::PromptStability::Stable
        }
        bindings::mimir::plugin::prompt_context::SectionStability::RequestLocal => {
            mimir_tools::prompt_context::PromptStability::RequestLocal
        }
    }
}

fn guest_section(
    name: String,
    content: String,
    stability: bindings::mimir::plugin::prompt_context::SectionStability,
    order: i32,
) -> mimir_tools::prompt_context::PromptSectionSpec {
    mimir_tools::prompt_context::PromptSectionSpec {
        local_name: name,
        content,
        stability: wit_prompt_stability(stability),
        layer: mimir_tools::prompt_context::PromptLayer::Plugin,
        order,
    }
}

fn guest_skill(
    name: String,
    description: String,
    order: i32,
) -> mimir_tools::prompt_context::SkillDescriptor {
    mimir_tools::prompt_context::SkillDescriptor {
        local_name: name,
        description,
        source_path: None,
        bundled: false,
        layer: mimir_tools::prompt_context::PromptLayer::Plugin,
        order,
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

impl bindings::mimir::plugin::prompt_context::Host for GuestStore {
    fn add_section(
        &mut self,
        name: String,
        content: String,
        stability: bindings::mimir::plugin::prompt_context::SectionStability,
        order: i32,
    ) -> Result<u64, String> {
        let owner = self.activation().prompt_owner.clone();
        let activation = self.activation();
        let mut tracked = activation
            .prompt_contributions
            .lock()
            .map_err(|_| "prompt contribution state is unavailable".to_string())?;
        let contribution = activation
            .prompt_context
            .as_ref()
            .expect("declared prompt context service is available")
            .add_section(owner, guest_section(name, content, stability, order))
            .map_err(|error| error.to_string())?;
        let generation = contribution.generation().get();
        let recovery_id = track_prompt_recovery(activation, &contribution, None)?;
        tracked.add(generation, contribution, recovery_id);
        Ok(generation)
    }

    fn replace_section(
        &mut self,
        expected_generation: u64,
        name: String,
        content: String,
        stability: bindings::mimir::plugin::prompt_context::SectionStability,
        order: i32,
    ) -> Result<u64, String> {
        let owner = self.activation().prompt_owner.clone();
        let activation = self.activation();
        let mut tracked = activation
            .prompt_contributions
            .lock()
            .map_err(|_| "prompt contribution state is unavailable".to_string())?;
        tracked.expected(expected_generation)?;
        let expected = tracked
            .active
            .get(&expected_generation)
            .expect("replacement was checked while holding the contribution lock");
        let expected_contribution = expected.contribution.generation();
        let replaced_recovery = expected.recovery_id;
        let contribution = activation
            .prompt_context
            .as_ref()
            .expect("declared prompt context service is available")
            .replace_section(
                owner,
                expected_contribution,
                guest_section(name, content, stability, order),
            )
            .map_err(|error| error.to_string())?;
        let generation = contribution.generation().get();
        let recovery_id =
            track_prompt_recovery(activation, &contribution, Some(replaced_recovery))?;
        tracked.replace(expected_generation, generation, contribution, recovery_id);
        Ok(generation)
    }

    fn add_skill(&mut self, name: String, description: String, order: i32) -> Result<u64, String> {
        let callback = self
            .activation()
            .contribution_handlers
            .lock()
            .map_err(|_| "guest contribution handlers are unavailable".to_string())?
            .lazy_skill
            .ok_or_else(|| "guest did not export a lazy-skill handler".to_string())?;
        let owner = self.activation().prompt_owner.clone();
        let guest = self.activation().interceptor();
        let activation = self.activation();
        let mut tracked = activation
            .prompt_contributions
            .lock()
            .map_err(|_| "prompt contribution state is unavailable".to_string())?;
        let contribution = activation
            .prompt_context
            .as_ref()
            .expect("declared prompt context service is available")
            .add_skill(
                owner,
                guest_skill(name.clone(), description, order),
                guest_skill_loader(callback, name, guest),
            )
            .map_err(|error| error.to_string())?;
        let generation = contribution.generation().get();
        let recovery_id = track_prompt_recovery(activation, &contribution, None)?;
        tracked.add(generation, contribution, recovery_id);
        Ok(generation)
    }

    fn replace_skill(
        &mut self,
        expected_generation: u64,
        name: String,
        description: String,
        order: i32,
    ) -> Result<u64, String> {
        let callback = self
            .activation()
            .contribution_handlers
            .lock()
            .map_err(|_| "guest contribution handlers are unavailable".to_string())?
            .lazy_skill
            .ok_or_else(|| "guest did not export a lazy-skill handler".to_string())?;
        let owner = self.activation().prompt_owner.clone();
        let guest = self.activation().interceptor();
        let activation = self.activation();
        let mut tracked = activation
            .prompt_contributions
            .lock()
            .map_err(|_| "prompt contribution state is unavailable".to_string())?;
        tracked.expected(expected_generation)?;
        let expected = tracked
            .active
            .get(&expected_generation)
            .expect("replacement was checked while holding the contribution lock");
        let expected_contribution = expected.contribution.generation();
        let replaced_recovery = expected.recovery_id;
        let contribution = activation
            .prompt_context
            .as_ref()
            .expect("declared prompt context service is available")
            .replace_skill(
                owner,
                expected_contribution,
                guest_skill(name.clone(), description, order),
                guest_skill_loader(callback, name, guest),
            )
            .map_err(|error| error.to_string())?;
        let generation = contribution.generation().get();
        let recovery_id =
            track_prompt_recovery(activation, &contribution, Some(replaced_recovery))?;
        tracked.replace(expected_generation, generation, contribution, recovery_id);
        Ok(generation)
    }

    fn withdraw(&mut self, generation: u64) -> Result<(), String> {
        let activation = self.activation();
        let mut tracked = activation
            .prompt_contributions
            .lock()
            .map_err(|_| "prompt contribution state is unavailable".to_string())?;
        let contribution = tracked
            .active
            .get(&generation)
            .ok_or_else(|| format!("prompt generation {generation} is not active"))?;
        let recovery_id = contribution.recovery_id;
        activation
            .prompt_context
            .as_ref()
            .expect("declared prompt context service is available")
            .withdraw(&contribution.contribution)
            .map_err(|error| error.to_string())?;
        activation
            .recovery_ledger
            .lock()
            .map_err(|_| "guest recovery ledger is unavailable".to_string())?
            .remove(recovery_id)
            .ok_or_else(|| format!("prompt generation {generation} has no recovery"))?;
        tracked.remove(generation);
        Ok(())
    }
}

type GuestBindings = bindings::Plugin;

struct GuestInstance {
    store: Store<GuestStore>,
    bindings: GuestBindings,
    counters: Arc<RuntimeCounters>,

    activation_fuel: u64,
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
    pub fn plugin_id(&self) -> &str {
        &self.plugin_id
    }
}

/// Cloneable callback handle for one mounted guest observer.
#[derive(Clone)]
pub struct GuestObserver {
    instance: Arc<Mutex<Option<GuestInstance>>>,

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
        let instance = Arc::clone(&self.instance);
        let counters = Arc::clone(&self.counters);
        let outcome = tokio::task::spawn_blocking(move || {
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
                instance
                    .store
                    .set_fuel(instance.activation_fuel)
                    .map_err(|error| error.to_string())?;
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
        })
        .await
        .map_err(|error| format!("guest observation task failed: {error}"))??;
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

        instance
            .store
            .set_fuel(instance.activation_fuel)
            .map_err(|error| {
                Box::new(std::io::Error::other(format!(
                    "cannot assign guest activation fuel: {error}"
                ))) as BoxError
            })?;
        let handlers = instance
            .bindings
            .mimir_plugin_runtime_contributions()
            .call_get_handlers(&mut instance.store)
            .map_err(|error| {
                Box::new(std::io::Error::other(format!(
                    "guest contribution discovery trapped: {error:#}"
                ))) as BoxError
            })?;
        let handlers = GuestContributionHandlers {
            lazy_skill: handlers
                .lazy_skill
                .map(|handler| GuestLazySkillCallback(handler.rep())),
            human_command: handlers
                .human_command
                .map(|handler| GuestHumanCommandCallback(handler.rep())),
        };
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

#[async_trait]
impl Component for GuestComponent {
    fn spec(&self) -> mimir_runtime::ComponentSpec {
        requirements(&self.imports)
    }

    async fn activate(&self, scope: ActivationScope) -> ComponentResult {
        let revision_activation = self.revision.begin_activation();
        let uses_host_services = !self.imports.is_empty();
        let imported = |import| self.imports.contains(&import);
        let prompt_owner = uses_host_services.then(|| {
            mimir_tools::prompt_context::PromptOwner::guest(
                self.plugin_id.clone(),
                format!(
                    "{}:{}:{}",
                    self.plugin_id,
                    scope.owner(),
                    scope.generation()
                ),
            )
        });
        let gate = scope.use_gate().await?;
        let deadline = self
            .activation_timeout
            .map(|timeout| tokio::time::Instant::now() + timeout);
        let needs_host_system = self.imports.iter().copied().any(HostImport::is_host_system);
        let host_system = if needs_host_system {
            Some((*scope.require(HOST_SYSTEM_SERVICE).await?).clone())
        } else {
            None
        };

        let needs_plugin_runtime = imported(HostImport::PluginRuntime);
        let plugin_runtime = if needs_plugin_runtime {
            Some((*scope.require(PLUGIN_RUNTIME_SERVICE).await?).clone())
        } else {
            None
        };
        let operation_context = plugin_runtime.as_ref().map_or_else(
            || {
                OperationContext::activation_identity(
                    &self.plugin_id,
                    scope.owner(),
                    scope.generation(),
                    gate.clone(),
                    deadline,
                )
            },
            |service| {
                service.activation(
                    &self.plugin_id,
                    scope.owner(),
                    scope.generation(),
                    gate.clone(),
                    deadline,
                )
            },
        );
        let diagnostics = needs_plugin_runtime.then(|| {
            plugin_runtime
                .as_ref()
                .expect("Plugin Runtime import has its semantic Service")
                .diagnostics()
        });
        let plugin_state = if imported(HostImport::PluginState) {
            Some((*scope.require(PLUGIN_STATE_SERVICE).await?).clone())
        } else {
            None
        };
        let prompt_context = if imported(HostImport::PromptContext) {
            Some((*scope.require(PROMPT_CONTEXT_SERVICE).await?).clone())
        } else {
            None
        };
        let human_commands = if imported(HostImport::HumanCommands) {
            Some((*scope.require(HUMAN_COMMANDS_SERVICE).await?).clone())
        } else {
            None
        };
        let needs_agent_runtime = imported(HostImport::AgentRuntime)
            || imported(HostImport::SessionObservation)
            || imported(HostImport::AgentInterception);
        let agent_runtime = if needs_agent_runtime {
            Some((*scope.require(AGENT_RUNTIME_SERVICE).await?).clone())
        } else {
            None
        };
        let observation_service = imported(HostImport::SessionObservation).then(|| {
            agent_runtime
                .as_ref()
                .expect("Agent Runtime import has its semantic Service")
                .observations
                .clone()
        });
        let interception_service = imported(HostImport::AgentInterception).then(|| {
            agent_runtime
                .as_ref()
                .expect("Agent Runtime import has its semantic Service")
                .interception
                .clone()
        });
        let tool_catalog = if imported(HostImport::ToolCatalog) {
            Some((*scope.require(TOOL_CATALOG_SERVICE).await?).clone())
        } else {
            None
        };
        let model_runtime = if imported(HostImport::ModelRuntime) {
            Some((*scope.require(MODEL_RUNTIME_SERVICE).await?).clone())
        } else {
            None
        };

        let mcp_runtime = if imported(HostImport::McpRuntime) {
            Some((*scope.require(MCP_RUNTIME_SERVICE).await?).clone())
        } else {
            None
        };

        let tui_broker = if imported(HostImport::TuiBroker) {
            Some((*scope.require(TUI_BROKER_SERVICE).await?).clone())
        } else {
            None
        };
        let activation_id = format!("{}:{}", scope.owner(), scope.generation());
        let recovery_ledger = Arc::new(Mutex::new(GuestRecoveryLedger::default()));
        let registered_interception_handlers = Arc::new(Mutex::new(HashSet::new()));
        let publication = Arc::new(AtomicBool::new(false));
        if let (Some(registry), Some(owner)) = (&prompt_context, &prompt_owner) {
            registry.begin_activation(owner.clone(), Arc::clone(&publication));
        }
        let current_model_response_stream_next = Arc::new(Mutex::new(None));
        let current_tool_execution_next = Arc::new(Mutex::new(None));
        let prompt_contributions = Arc::new(Mutex::new(GuestPromptContributions::default()));
        let command_registrations = Arc::new(Mutex::new(Vec::<GuestRegistration>::new()));
        let tool_mutations = Arc::new(Mutex::new(Vec::<ToolCatalogMutation>::new()));

        let tool_checks = Arc::new(Mutex::new(Vec::new()));
        if let Some(host_system) = host_system.as_ref() {
            host_system.emit_recovery_boundary(&operation_context);
        }

        let activation = uses_host_services.then(|| GuestActivation {
            prompt_owner: prompt_owner
                .clone()
                .expect("foundation activation has an owner"),
            context: operation_context,
            activation_id: activation_id.clone(),
            runtime: tokio::runtime::Handle::current(),
            gate: gate.clone(),
            publication: Arc::clone(&publication),
            mount_failure: self.mount_failure.clone(),
            revision: Arc::clone(&self.revision),

            current_observation: Arc::new(Mutex::new(None)),
            host_system,
            diagnostics,
            plugin_state,

            model_runtime,

            mcp_runtime,

            tui_broker,
            prompt_context: prompt_context.clone(),
            prompt_contributions,

            agent_runtime,

            interception: interception_service,
            instance: Arc::clone(&self.instance),
            admission: Arc::new(tokio::sync::Mutex::new(())),

            actor_queue: Arc::clone(&self.actor_queue),
            next_operation: Arc::new(AtomicU64::new(1)),
            interrupt: self.interrupt.clone(),
            #[cfg(test)]
            admitted_interceptions: Arc::clone(&self.admitted_interceptions),
            recovery_ledger: Arc::clone(&recovery_ledger),
            registered_interception_handlers,
            current_model_response_stream_next,
            current_tool_execution_next,

            human_commands,

            contribution_handlers: Arc::new(Mutex::new(GuestContributionHandlers::default())),
            command_registrations: Arc::clone(&command_registrations),

            tool_catalog,
            tool_mutations: Arc::clone(&tool_mutations),

            tool_checks: Arc::clone(&tool_checks),
            current_tool_context: Arc::new(Mutex::new(None)),

            active_callbacks: Arc::new(AtomicUsize::new(0)),
        });

        let committed_activation = activation.clone();

        let instance = self.instance.clone();
        let factory = self.factory.clone();
        let configuration = self.configuration.clone();
        let interrupt = self.interrupt.clone();
        let guest = scope
            .install(Effect::new(move |_| async move {
                let instance_for_recovery = instance.clone();
                Ok(AppliedEffect::new(
                    GuestLease {
                        instance,
                        factory,
                        configuration,
                        interrupt,
                    },
                    move || async move {
                        let mut errors = Vec::new();

                        let model_inferences = match instance_for_recovery.lock() {
                            Ok(mut instance) => instance
                                .as_mut()
                                .map_or_else(Vec::new, GuestInstance::take_model_inferences),
                            Err(_) => {
                                errors.push("guest instance teardown is unavailable".to_string());
                                Vec::new()
                            }
                        };
                        for inference in &model_inferences {
                            inference.shutdown().await;
                        }
                        drop(model_inferences);

                        let mcp_operations = match instance_for_recovery.lock() {
                            Ok(mut instance) => instance
                                .as_mut()
                                .map_or_else(Vec::new, GuestInstance::take_mcp_operations),
                            Err(_) => {
                                errors.push("guest instance teardown is unavailable".to_string());
                                Vec::new()
                            }
                        };
                        for operation in &mcp_operations {
                            operation.shutdown().await;
                        }
                        drop(mcp_operations);

                        let agent_runs = match instance_for_recovery.lock() {
                            Ok(mut instance) => instance
                                .as_mut()
                                .map_or_else(Vec::new, GuestInstance::take_agent_runs),
                            Err(_) => {
                                errors.push("guest instance teardown is unavailable".to_string());
                                Vec::new()
                            }
                        };
                        for run in &agent_runs {
                            if let Err(error) = run.shutdown().await {
                                errors.push(error);
                            }
                        }
                        drop(agent_runs);

                        let mut recoveries = match recovery_ledger.lock() {
                            Ok(mut ledger) => std::mem::take(&mut ledger.entries),
                            Err(_) => {
                                errors.push("guest recovery ledger is unavailable".to_string());
                                Vec::new()
                            }
                        };
                        while let Some(recovery) = recoveries.pop() {
                            if let Err(error) = recovery.recover().await {
                                errors.push(error);
                            }
                        }

                        match instance_for_recovery.lock() {
                            Ok(mut instance) => {
                                if let Some(guest) = instance.as_mut() {
                                    errors.extend(guest.shutdown_host_resources());
                                }
                                instance.take();
                            }
                            Err(_) => {
                                errors.push("guest instance teardown is unavailable".to_string());
                            }
                        }

                        if errors.is_empty() {
                            Ok(())
                        } else {
                            Err(Box::new(std::io::Error::other(errors.join("; "))) as BoxError)
                        }
                    },
                ))
            }))
            .await?;
        let call = gate.acquire()?;
        guest.interrupt.prepare();
        let cancellation = guest.interrupt.clone();
        let mut execution = tokio::task::spawn_blocking(move || {
            let _call = call;
            guest.ensure_instance(activation.clone())?;
            if let Some(activation) = activation {
                guest.prepare(activation)?;
            }
            guest.activate()
        });
        let outcome = if let Some(deadline) = deadline {
            tokio::select! {
                biased;
                outcome = &mut execution => outcome,
                () = scope.cancelled() => {
                    cancellation.interrupt();
                    execution.await
                }
                () = tokio::time::sleep_until(deadline) => {
                    cancellation.interrupt();
                    let _ = execution.await;
                    Ok(Err(Box::new(std::io::Error::other(
                        "guest activation deadline exceeded",
                    )) as BoxError))
                }
            }
        } else {
            tokio::select! {
                biased;
                outcome = &mut execution => outcome,
                () = scope.cancelled() => {
                    cancellation.interrupt();
                    execution.await
                }
            }
        };
        let activation_outcome = match outcome {
            Ok(outcome) => outcome,
            Err(error) => Err(Box::new(std::io::Error::other(format!(
                "guest activation task failed: {error}"
            ))) as BoxError),
        };
        if let (Some(registry), Some(owner)) = (&prompt_context, &prompt_owner) {
            registry.end_activation(owner);
        }

        activation_outcome?;

        if let Some(activation) = committed_activation
            && let Some(service) = &activation.tool_catalog
        {
            let mutations =
                std::mem::take(&mut *activation.tool_mutations.lock().map_err(|_| {
                    Box::new(std::io::Error::other(
                        "guest tool mutation set is unavailable",
                    )) as BoxError
                })?);

            let checks = std::mem::take(&mut *activation.tool_checks.lock().map_err(|_| {
                Box::new(std::io::Error::other(
                    "guest Tool Catalog checks are unavailable",
                )) as BoxError
            })?);
            let owner = mimir_tools::ToolOwner::new(format!(
                "mimir.plugin.{}.{}",
                self.plugin_id, activation.activation_id
            ));
            let registrations = service
                .commit(
                    owner,
                    mutations,
                    checks,
                    activation.interceptor(),
                    activation.gate.clone(),
                    Arc::clone(&activation.publication),
                )
                .map_err(|error| Box::new(std::io::Error::other(error)) as BoxError)?;
            let mut ledger = activation.recovery_ledger.lock().map_err(|_| {
                Box::new(std::io::Error::other(
                    "guest recovery ledger is unavailable",
                )) as BoxError
            })?;
            for registration in registrations {
                let generation = registration.generation();
                ledger.push(
                    format!("guest tool generation {generation}"),
                    move || async move { registration.retire().await },
                );
            }
        }

        if let Some(service) = observation_service {
            let plugin_id = self.plugin_id.clone();
            let activation = activation_id;
            let observer = self
                .observer
                .clone()
                .expect("observation capability has a guest observer");
            scope
                .install(Effect::new(move |_| async move {
                    let registration = service
                        .register(plugin_id, activation, observer)
                        .map_err(|error| Box::new(std::io::Error::other(error)) as BoxError)?;
                    Ok(AppliedEffect::new((), move || async move {
                        registration
                            .retire()
                            .await
                            .map_err(|error| Box::new(std::io::Error::other(error)) as BoxError)
                    }))
                }))
                .await?;
        }
        publication.store(true, Ordering::Release);

        revision_activation.succeed();

        Ok(())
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

    pub fn plugin_id(&self) -> &str {
        &self.plugin_id
    }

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
mod mount_revision_tests {
    use super::*;

    struct CountingComponent(Arc<AtomicUsize>);

    struct RevisionThenFailComponent {
        revision: Arc<MountRevision>,
        activations: Arc<AtomicUsize>,
    }

    #[async_trait]
    impl Component for CountingComponent {
        fn spec(&self) -> mimir_runtime::ComponentSpec {
            mimir_runtime::ComponentSpec::new()
        }

        async fn activate(&self, _scope: ActivationScope) -> ComponentResult {
            self.0.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }
    }

    #[async_trait]
    impl Component for RevisionThenFailComponent {
        fn spec(&self) -> mimir_runtime::ComponentSpec {
            mimir_runtime::ComponentSpec::new()
        }

        async fn activate(&self, _scope: ActivationScope) -> ComponentResult {
            let _activation = self.revision.begin_activation();
            self.activations.fetch_add(1, Ordering::SeqCst);
            self.revision
                .request("activate replacement")
                .expect("revision request should be accepted");
            Err(Box::new(std::io::Error::other("activation failed")))
        }
    }

    #[tokio::test]
    async fn explicit_revision_retires_and_replaces_the_mount() {
        let context = mimir_runtime::Context::new();
        let activations = Arc::new(AtomicUsize::new(0));
        let mount = context
            .mount(Arc::new(CountingComponent(Arc::clone(&activations))))
            .await
            .unwrap();
        let original = mount.id();
        let current = Arc::new(Mutex::new(Arc::new(mount)));
        let revision = Arc::new(MountRevision::default());
        revision.bind(&current);

        revision.request("configuration changed").unwrap();

        tokio::time::timeout(Duration::from_secs(2), async {
            loop {
                if current.lock().unwrap().id() != original {
                    break;
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("revision should replace the Mount");
        assert_eq!(activations.load(Ordering::SeqCst), 2);
        assert!(
            revision
                .request(" ")
                .unwrap_err()
                .contains("must not be empty")
        );
        context.shutdown().await;
    }

    #[tokio::test]
    async fn revision_requested_by_failed_activation_is_discarded() {
        let context = mimir_runtime::Context::new();
        let activations = Arc::new(AtomicUsize::new(0));
        let revision = Arc::new(MountRevision::default());
        let component = Arc::new(RevisionThenFailComponent {
            revision: Arc::clone(&revision),
            activations: Arc::clone(&activations),
        });
        let mount = context.mount(component).await.unwrap();
        let current = Arc::new(Mutex::new(Arc::new(mount)));

        revision.bind_if_healthy(&current).await;
        tokio::time::sleep(Duration::from_millis(50)).await;

        assert_eq!(activations.load(Ordering::SeqCst), 1);
        let failed_mount = current.lock().expect("current mount is available").clone();
        assert!(failed_mount.failure().await.is_some());
        context.shutdown().await;
    }

    #[tokio::test]
    async fn revision_from_failed_later_activation_does_not_replace_healthy_mount() {
        let context = mimir_runtime::Context::new();
        let activations = Arc::new(AtomicUsize::new(0));
        let mount = context
            .mount(Arc::new(CountingComponent(Arc::clone(&activations))))
            .await
            .unwrap();
        let original = mount.id();
        let current = Arc::new(Mutex::new(Arc::new(mount)));
        let revision = Arc::new(MountRevision::default());
        revision.bind(&current);

        let failed_activation = revision.begin_activation();
        revision.request("provider changed").unwrap();
        drop(failed_activation);
        tokio::time::sleep(Duration::from_millis(50)).await;

        assert_eq!(current.lock().unwrap().id(), original);
        assert_eq!(activations.load(Ordering::SeqCst), 1);
        context.shutdown().await;
    }
}

#[cfg(test)]
mod agent_runtime_guest_contract_tests {
    use super::*;

    mod guest_bindings {
        wasmtime::component::bindgen!({
            path: "wit",
            world: "agent-runtime-test",
        });
    }

    use guest_bindings::mimir::plugin_runtime::agent_runtime as guest_agent;

    #[derive(Default)]
    struct ContractHost {
        start_calls: usize,
        observe_calls: usize,
        continuation_calls: usize,
        steer_calls: usize,
        cancel_calls: usize,
        collect_calls: usize,
        drop_calls: usize,
    }

    fn assert_brief(brief: &guest_agent::Brief, objective: &str) {
        assert_eq!(brief.objective, objective);
        assert_eq!(brief.scope.as_deref(), Some("runtime scope"));
        assert_eq!(brief.known_findings, ["known"]);
        assert_eq!(brief.constraints, ["bounded"]);
        assert_eq!(brief.acceptance_criteria, ["accepted"]);
        assert_eq!(brief.verification, ["verified"]);
    }

    impl guest_agent::Host for ContractHost {
        fn contribute_profile(&mut self, _profile: guest_agent::Profile) -> Result<(), String> {
            Err("profile contribution is outside this fixture".to_string())
        }

        fn start(
            &mut self,
            request: guest_agent::StartRequest,
        ) -> Result<Resource<guest_agent::Run>, String> {
            self.start_calls += 1;
            assert_eq!(request.profile, "fixture-profile");
            assert_brief(&request.brief, "launch objective");
            assert_eq!(request.description, "fixture launch");
            assert!(request.background);
            assert_eq!(request.model.as_deref(), Some("fixture-model"));
            assert_eq!(request.reasoning_level.as_deref(), Some("high"));
            Ok(Resource::new_own(1))
        }
    }

    impl guest_agent::HostRun for ContractHost {
        fn id(&mut self, _run: Resource<guest_agent::Run>) -> String {
            "agent-host-1".to_string()
        }

        fn observe(
            &mut self,
            _run: Resource<guest_agent::Run>,
        ) -> Result<guest_agent::Observation, String> {
            self.observe_calls += 1;
            Ok(guest_agent::Observation {
                run_id: "agent-host-1".to_string(),
                profile: "fixture-profile".to_string(),
                description: "fixture launch".to_string(),
                status: guest_agent::RunStatus::Running,
                background: true,
                turns: 2,
                tool_uses: 3,
                tokens: 5,
                activity: "working".to_string(),
            })
        }

        fn continue_run(
            &mut self,
            _run: Resource<guest_agent::Run>,
            request: guest_agent::Continuation,
        ) -> Result<(), String> {
            self.continuation_calls += 1;
            assert_brief(&request.brief, "continue objective");
            assert_eq!(request.description, "fixture continuation");
            assert!(!request.background);
            Ok(())
        }

        fn steer(
            &mut self,
            _run: Resource<guest_agent::Run>,
            message: String,
        ) -> Result<(), String> {
            self.steer_calls += 1;
            assert_eq!(message, "fixture guidance");
            Ok(())
        }

        fn cancel(&mut self, _run: Resource<guest_agent::Run>) -> Result<(), String> {
            self.cancel_calls += 1;
            Ok(())
        }

        fn collect(
            &mut self,
            _run: Resource<guest_agent::Run>,
        ) -> Result<Option<guest_agent::Outcome>, String> {
            self.collect_calls += 1;
            Ok(Some(guest_agent::Outcome {
                run_id: "agent-host-1".to_string(),
                status: guest_agent::RunStatus::Completed,
                output: Some("finished".to_string()),
                error: None,
                changed_files: vec!["src/lib.rs".to_string()],
                usage: guest_agent::Usage {
                    input_tokens: 11,
                    output_tokens: 13,
                    reasoning_tokens: 17,
                    cache_read_tokens: 19,
                    cache_write_tokens: 23,
                    total_tokens: 41,
                },
            }))
        }

        fn drop(&mut self, _run: Resource<guest_agent::Run>) -> wasmtime::Result<()> {
            self.drop_calls += 1;
            Ok(())
        }
    }

    #[test]
    fn executable_guest_round_trips_the_complete_run_resource_contract() {
        let engine = Engine::default();
        let component =
            component::Component::new(&engine, include_bytes!("agent_runtime_guest.wasm")).unwrap();
        let mut linker = component::Linker::<ContractHost>::new(&engine);
        guest_agent::add_to_linker::<_, component::HasSelf<ContractHost>>(&mut linker, |host| host)
            .unwrap();
        let mut store = Store::new(&engine, ContractHost::default());
        let bindings =
            guest_bindings::AgentRuntimeTest::instantiate(&mut store, &component, &linker).unwrap();

        assert_eq!(
            bindings.call_run(&mut store).unwrap().unwrap(),
            "agent-runtime:complete"
        );
        let host = store.data();
        assert_eq!(host.start_calls, 1);
        assert_eq!(host.observe_calls, 1);
        assert_eq!(host.continuation_calls, 1);
        assert_eq!(host.steer_calls, 1);
        assert_eq!(host.cancel_calls, 1);
        assert_eq!(host.collect_calls, 1);
        assert_eq!(host.drop_calls, 1);
    }
}

#[cfg(test)]
mod mcp_runtime_guest_contract_tests {
    use super::*;

    mod guest_bindings {
        wasmtime::component::bindgen!({
            path: "wit",
            world: "mcp-runtime-test",
        });
    }

    use guest_bindings::mimir::plugin_runtime::{
        agent_interceptor as guest_json, mcp_runtime as guest_mcp,
    };

    #[derive(Default)]
    struct ContractHost {
        server_calls: usize,
        operation_calls: usize,
        pull_calls: usize,
        cancel_calls: usize,
        drop_calls: usize,
        next_operation: u32,
    }

    impl ContractHost {
        fn operation(&mut self) -> Resource<guest_mcp::Operation> {
            self.operation_calls += 1;
            self.next_operation += 1;
            Resource::new_own(self.next_operation)
        }
    }

    impl guest_mcp::Host for ContractHost {
        fn servers(&mut self) -> Vec<guest_mcp::Server> {
            self.server_calls += 1;
            vec![guest_mcp::Server {
                name: "fixture".to_string(),
                connected: true,
                capabilities: Some(guest_mcp::Capabilities {
                    tools: true,
                    resources: true,
                    resource_subscriptions: true,
                    prompts: true,
                    completion: true,
                    logging: true,
                }),
            }]
        }

        fn list_tools(
            &mut self,
            server: String,
            cursor: Option<String>,
        ) -> Result<Resource<guest_mcp::Operation>, String> {
            assert_eq!(server, "fixture");
            assert!(cursor.is_none());
            Ok(self.operation())
        }

        fn call_tool(
            &mut self,
            server: String,
            name: String,
            _arguments: guest_json::JsonValue,
        ) -> Result<Resource<guest_mcp::Operation>, String> {
            assert_eq!(
                (server.as_str(), name.as_str()),
                ("fixture", "fixture-tool")
            );
            Ok(self.operation())
        }

        fn list_resources(
            &mut self,
            server: String,
            cursor: Option<String>,
        ) -> Result<Resource<guest_mcp::Operation>, String> {
            assert_eq!(server, "fixture");
            assert!(cursor.is_none());
            Ok(self.operation())
        }

        fn list_resource_templates(
            &mut self,
            server: String,
            cursor: Option<String>,
        ) -> Result<Resource<guest_mcp::Operation>, String> {
            assert_eq!(server, "fixture");
            assert!(cursor.is_none());
            Ok(self.operation())
        }

        fn read_resource(
            &mut self,
            server: String,
            uri: String,
        ) -> Result<Resource<guest_mcp::Operation>, String> {
            assert_eq!(
                (server.as_str(), uri.as_str()),
                ("fixture", "fixture://resource")
            );
            Ok(self.operation())
        }

        fn subscribe_resource(
            &mut self,
            server: String,
            uri: String,
        ) -> Result<Resource<guest_mcp::Operation>, String> {
            assert_eq!(
                (server.as_str(), uri.as_str()),
                ("fixture", "fixture://resource")
            );
            Ok(self.operation())
        }

        fn unsubscribe_resource(
            &mut self,
            server: String,
            uri: String,
        ) -> Result<Resource<guest_mcp::Operation>, String> {
            assert_eq!(
                (server.as_str(), uri.as_str()),
                ("fixture", "fixture://resource")
            );
            Ok(self.operation())
        }

        fn list_prompts(
            &mut self,
            server: String,
            cursor: Option<String>,
        ) -> Result<Resource<guest_mcp::Operation>, String> {
            assert_eq!(server, "fixture");
            assert!(cursor.is_none());
            Ok(self.operation())
        }

        fn get_prompt(
            &mut self,
            server: String,
            name: String,
            _arguments: guest_json::JsonValue,
        ) -> Result<Resource<guest_mcp::Operation>, String> {
            assert_eq!(
                (server.as_str(), name.as_str()),
                ("fixture", "fixture-prompt")
            );
            Ok(self.operation())
        }

        fn direct_call(
            &mut self,
            server: String,
            method: String,
            _parameters: guest_json::JsonValue,
        ) -> Result<Resource<guest_mcp::Operation>, String> {
            assert_eq!(
                (server.as_str(), method.as_str()),
                ("fixture", "fixture/direct")
            );
            Ok(self.operation())
        }
    }

    impl guest_mcp::HostOperation for ContractHost {
        fn pull(
            &mut self,
            _operation: Resource<guest_mcp::Operation>,
            _limit: u32,
        ) -> Result<guest_mcp::OperationPoll, String> {
            self.pull_calls += 1;
            Ok(guest_mcp::OperationPoll::Pending)
        }

        fn cancel(&mut self, _operation: Resource<guest_mcp::Operation>) {
            self.cancel_calls += 1;
        }

        fn drop(&mut self, _operation: Resource<guest_mcp::Operation>) -> wasmtime::Result<()> {
            self.drop_calls += 1;
            Ok(())
        }
    }

    #[test]
    fn executable_guest_covers_discovery_all_operation_families_pull_cancel_and_drop() {
        let engine = Engine::default();
        let component =
            component::Component::new(&engine, include_bytes!("mcp_runtime_guest.wasm")).unwrap();
        let mut linker = component::Linker::<ContractHost>::new(&engine);
        guest_mcp::add_to_linker::<_, component::HasSelf<ContractHost>>(&mut linker, |host| host)
            .unwrap();
        let mut store = Store::new(&engine, ContractHost::default());
        let bindings =
            guest_bindings::McpRuntimeTest::instantiate(&mut store, &component, &linker).unwrap();

        assert_eq!(
            bindings.call_run(&mut store).unwrap().unwrap(),
            "mcp-runtime:fixture:true"
        );
        let host = store.data();
        assert_eq!(host.server_calls, 1);
        assert_eq!(host.operation_calls, 10);
        assert_eq!(host.pull_calls, 10);
        assert_eq!(host.cancel_calls, 10);
        assert_eq!(host.drop_calls, 10);
    }
}

#[cfg(test)]
mod model_runtime_guest_contract_tests {
    use super::*;

    mod model_runtime_guest_bindings {
        wasmtime::component::bindgen!({
            path: "wit",
            world: "model-runtime-test",
        });
    }

    mod production_guest_bindings {
        wasmtime::component::bindgen!({
            path: "wit",
            world: "model-runtime-test",
            with: {
                "mimir:plugin-runtime/model-runtime": super::super::bindings::mimir::plugin::model_runtime,
            },
        });
    }

    use model_runtime_guest_bindings::mimir::plugin_runtime::{
        agent_interceptor as guest_agent_interceptor, model_runtime as guest_model_runtime,
    };

    #[derive(Default)]
    struct ContractHost {
        catalog_calls: usize,
        infer_calls: usize,
        pull_calls: usize,
        usage_calls: usize,
        cancel_calls: usize,
        drop_calls: usize,
    }

    impl guest_model_runtime::Host for ContractHost {
        fn catalog(&mut self) -> Vec<guest_model_runtime::Model> {
            self.catalog_calls += 1;
            vec![guest_model_runtime::Model {
                id: "fixture/model".to_string(),
                name: Some("Fixture".to_string()),
                context_window: Some(4096),
                max_output_tokens: Some(256),
                capabilities: guest_model_runtime::Capabilities {
                    streaming: true,
                    tool_use: false,
                    vision: false,
                    thinking: false,
                    system_prompt: true,
                    caching: false,
                },
            }]
        }

        fn infer(
            &mut self,
            request: guest_agent_interceptor::ModelRequest,
        ) -> Result<Resource<guest_model_runtime::Inference>, String> {
            self.infer_calls += 1;
            assert_eq!(request.model, "fixture/model");
            Ok(Resource::new_own(1))
        }
    }

    impl guest_model_runtime::HostInference for ContractHost {
        fn pull(
            &mut self,
            _inference: Resource<guest_model_runtime::Inference>,
            limit: u32,
        ) -> Result<guest_model_runtime::StreamPoll, String> {
            self.pull_calls += 1;
            assert_eq!(limit, 32);
            Ok(guest_model_runtime::StreamPoll::Pending)
        }

        fn cancel(&mut self, _inference: Resource<guest_model_runtime::Inference>) {
            self.cancel_calls += 1;
        }

        fn usage(
            &mut self,
            _inference: Resource<guest_model_runtime::Inference>,
        ) -> Option<guest_agent_interceptor::Usage> {
            self.usage_calls += 1;
            None
        }

        fn drop(
            &mut self,
            _inference: Resource<guest_model_runtime::Inference>,
        ) -> wasmtime::Result<()> {
            self.drop_calls += 1;
            Ok(())
        }
    }

    #[test]
    fn executable_guest_calls_catalog_infer_stream_usage_cancel_and_drop() {
        let engine = Engine::default();
        let component =
            component::Component::new(&engine, include_bytes!("model_runtime_guest.wasm")).unwrap();
        let mut linker = component::Linker::<ContractHost>::new(&engine);
        guest_model_runtime::add_to_linker::<_, component::HasSelf<ContractHost>>(
            &mut linker,
            |host| host,
        )
        .unwrap();
        let mut store = Store::new(&engine, ContractHost::default());
        let bindings = model_runtime_guest_bindings::ModelRuntimeTest::instantiate(
            &mut store, &component, &linker,
        )
        .unwrap();

        assert_eq!(
            bindings.call_run(&mut store).unwrap().unwrap(),
            "model-runtime:Fixture:true:true"
        );
        let host = store.data();
        assert_eq!(host.catalog_calls, 1);
        assert_eq!(host.infer_calls, 1);
        assert_eq!(host.pull_calls, 1);
        assert_eq!(host.usage_calls, 1);
        assert_eq!(host.cancel_calls, 1);
        assert_eq!(host.drop_calls, 1);
    }
    struct GateCapture(Arc<Mutex<Option<(mimir_runtime::MountId, u64, mimir_runtime::UseGate)>>>);

    #[async_trait]
    impl Component for GateCapture {
        fn spec(&self) -> mimir_runtime::ComponentSpec {
            mimir_runtime::ComponentSpec::new()
        }

        async fn activate(&self, scope: ActivationScope) -> ComponentResult {
            *self.0.lock().expect("gate capture is available") =
                Some((scope.owner(), scope.generation(), scope.use_gate().await?));
            Ok(())
        }
    }

    async fn production_store(
        engine: &Engine,
        service: ModelRuntimeService,
    ) -> (GuestStore, mimir_runtime::Context) {
        let captured = Arc::new(Mutex::new(None));
        let context = mimir_runtime::Context::new();
        context
            .mount(Arc::new(GateCapture(Arc::clone(&captured))))
            .await
            .unwrap();
        let (owner, generation, gate) = captured
            .lock()
            .expect("gate capture is available")
            .take()
            .expect("gate should be captured");
        let mount_failure = MountFailure::default();
        let interrupted = Arc::new(AtomicBool::new(false));
        let activation = GuestActivation {
            prompt_owner: mimir_tools::prompt_context::PromptOwner::native("mimir.test"),
            context: OperationContext::activation_identity(
                "com.example.model-runtime",
                owner,
                generation,
                gate.clone(),
                None,
            ),
            activation_id: format!("{owner}:{generation}"),
            runtime: tokio::runtime::Handle::current(),
            gate,
            publication: Arc::new(AtomicBool::new(true)),
            mount_failure: mount_failure.clone(),
            revision: Arc::new(MountRevision {
                mount_failure,
                ..MountRevision::default()
            }),
            current_observation: Arc::new(Mutex::new(None)),
            diagnostics: None,
            host_system: None,
            model_runtime: Some(service),

            mcp_runtime: None,

            tui_broker: None,
            plugin_state: None,
            prompt_context: None,
            prompt_contributions: Arc::new(Mutex::new(GuestPromptContributions::default())),

            contribution_handlers: Arc::new(Mutex::new(GuestContributionHandlers::default())),
            agent_runtime: None,

            interception: None,
            instance: Arc::new(Mutex::new(None)),
            admission: Arc::new(tokio::sync::Mutex::new(())),
            actor_queue: Arc::new(tokio::sync::Semaphore::new(GUEST_ACTOR_QUEUE_CAPACITY)),
            next_operation: Arc::new(AtomicU64::new(1)),
            interrupt: GuestInterrupt {
                engine: engine.clone(),
                interrupted,
            },
            admitted_interceptions: Arc::new(AtomicUsize::new(0)),
            recovery_ledger: Arc::new(Mutex::new(GuestRecoveryLedger::default())),
            registered_interception_handlers: Arc::new(Mutex::new(HashSet::new())),
            current_model_response_stream_next: Arc::new(Mutex::new(None)),
            current_tool_execution_next: Arc::new(Mutex::new(None)),
            human_commands: None,
            command_registrations: Arc::new(Mutex::new(Vec::new())),
            tool_catalog: None,
            tool_mutations: Arc::new(Mutex::new(Vec::new())),

            tool_checks: Arc::new(Mutex::new(Vec::new())),
            current_tool_context: Arc::new(Mutex::new(None)),
            active_callbacks: Arc::new(AtomicUsize::new(0)),
        };
        (
            GuestStore::new(
                "com.example.model-runtime".to_string(),
                String::new(),
                Some(activation),
            ),
            context,
        )
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn production_guest_drop_is_cancelled_and_drained_after_external_emission() {
        struct DropSignal(Arc<AtomicBool>);
        impl Drop for DropSignal {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Release);
            }
        }

        let emitted = Arc::new(AtomicBool::new(false));
        let dropped = Arc::new(AtomicBool::new(false));
        let service = ModelRuntimeService::new(
            vec![crate::ModelDescriptor {
                id: "fixture/model".to_string(),
                name: Some("Fixture".to_string()),
                context_window: Some(4096),
                max_output_tokens: Some(256),
                capabilities: crate::ModelCapabilities {
                    streaming: true,
                    tool_use: false,
                    vision: false,
                    thinking: false,
                    system_prompt: true,
                    caching: false,
                },
            }],
            {
                let emitted = Arc::clone(&emitted);
                let dropped = Arc::clone(&dropped);
                move |_, _| {
                    emitted.store(true, Ordering::Release);
                    let signal = DropSignal(Arc::clone(&dropped));
                    async move {
                        Ok(crate::ModelEventStream::new(move || {
                            let _signal = &signal;
                            std::future::pending()
                        }))
                    }
                }
            },
        );
        let engine = Engine::default();
        let component =
            component::Component::new(&engine, include_bytes!("model_runtime_guest.wasm")).unwrap();
        let mut linker = component::Linker::<GuestStore>::new(&engine);
        host_model_runtime::add_to_linker::<_, component::HasSelf<GuestStore>>(
            &mut linker,
            |store| store,
        )
        .unwrap();
        let (guest_store, context) = production_store(&engine, service).await;
        let mut store = Store::new(&engine, guest_store);
        let bindings = production_guest_bindings::ModelRuntimeTest::instantiate(
            &mut store, &component, &linker,
        )
        .unwrap();
        assert_eq!(
            bindings.call_run(&mut store).unwrap().unwrap(),
            "model-runtime:Fixture:true:true"
        );
        tokio::time::timeout(Duration::from_secs(1), async {
            while !emitted.load(Ordering::Acquire) {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("provider request should emit before recovery");
        assert_eq!(store.data().dropped_model_inferences.len(), 1);

        let inferences = store.data_mut().take_model_inferences();
        for inference in &inferences {
            inference.shutdown().await;
        }
        assert!(dropped.load(Ordering::Acquire));
        context.shutdown().await;
    }
}

#[cfg(all(test, unix))]
mod host_process_tests {
    use super::*;

    mod process_guest_bindings {
        wasmtime::component::bindgen!({
            path: "wit",
            world: "host-system-process-test",
            with: {
                "mimir:plugin-runtime/process": super::super::bindings::mimir::plugin::process,
            },
        });
    }

    fn start(store: &mut GuestStore, script: &str) -> Resource<host_process::Child> {
        <GuestStore as host_process::Host>::start(
            store,
            host_process::StartOptions {
                program: "/bin/sh".to_string(),
                arguments: vec!["-c".to_string(), script.to_string()],
                working_directory: None,
                environment: Vec::new(),
            },
        )
        .unwrap()
    }

    fn drain(store: &mut GuestStore, rep: u32, stdout: bool) -> Vec<u8> {
        let mut bytes = Vec::new();
        loop {
            let read = if stdout {
                <GuestStore as host_process::HostChild>::read_stdout(
                    store,
                    Resource::new_borrow(rep),
                    MAX_PROCESS_IO_BYTES as u64,
                )
            } else {
                <GuestStore as host_process::HostChild>::read_stderr(
                    store,
                    Resource::new_borrow(rep),
                    MAX_PROCESS_IO_BYTES as u64,
                )
            }
            .unwrap();
            match read {
                host_process::StreamRead::Data(chunk) => bytes.extend(chunk),
                host_process::StreamRead::Pending => std::thread::sleep(Duration::from_millis(1)),
                host_process::StreamRead::Closed => return bytes,
            }
        }
    }

    #[test]
    fn executable_guest_process_contract_round_trips_typed_io() {
        let engine = Engine::default();
        let component =
            component::Component::new(&engine, include_bytes!("host_system_process_guest.wasm"))
                .unwrap();
        let mut linker = component::Linker::<GuestStore>::new(&engine);
        host_process::add_to_linker::<_, component::HasSelf<GuestStore>>(&mut linker, |store| {
            store
        })
        .unwrap();
        let mut store = Store::new(
            &engine,
            GuestStore::new("com.example.process-guest".to_string(), String::new(), None),
        );
        let bindings = process_guest_bindings::HostSystemProcessTest::instantiate(
            &mut store, &component, &linker,
        )
        .unwrap();
        assert_eq!(bindings.call_run(&mut store).unwrap(), "guest:contract");
        assert!(store.data().processes.is_empty());
    }

    #[test]
    fn typed_process_contract_streams_waits_and_states_handoff_limits() {
        let mut store = GuestStore::new("com.example.process".to_string(), String::new(), None);
        let child = start(
            &mut store,
            "read line; printf 'out:%s' \"$line\"; printf 'err:%s' \"$line\" >&2",
        );
        let rep = child.rep();

        assert_eq!(
            <GuestStore as host_process::HostChild>::write_stdin(
                &mut store,
                Resource::new_borrow(rep),
                b"hello\n".to_vec(),
            )
            .unwrap(),
            6
        );
        <GuestStore as host_process::HostChild>::close_stdin(&mut store, Resource::new_borrow(rep))
            .unwrap();
        let status =
            <GuestStore as host_process::HostChild>::wait(&mut store, Resource::new_borrow(rep))
                .unwrap();
        assert!(status.success);
        assert_eq!(drain(&mut store, rep, true), b"out:hello");
        assert_eq!(drain(&mut store, rep, false), b"err:hello");

        let error =
            <GuestStore as host_process::HostChild>::handoff(&mut store, Resource::new_borrow(rep))
                .unwrap_err();
        match error {
            host_process::ProcessError::HandoffUnsupported(message) => {
                assert!(message.contains(crate::HOST_SYSTEM_RECOVERY_LIMITATIONS));
            }
            other => panic!("unexpected handoff result: {other:?}"),
        }
        <GuestStore as host_process::HostChild>::drop(&mut store, child).unwrap();
        assert!(store.processes.is_empty());
    }

    #[test]
    fn process_wait_does_not_deadlock_when_output_exceeds_pipe_capacity() {
        let mut store = GuestStore::new("com.example.process".to_string(), String::new(), None);
        let child = start(&mut store, "yes x | head -c 700000");
        let rep = child.rep();
        let status =
            <GuestStore as host_process::HostChild>::wait(&mut store, Resource::new_borrow(rep))
                .unwrap();
        assert!(status.success);
        assert_eq!(drain(&mut store, rep, true).len(), 700_000);
        <GuestStore as host_process::HostChild>::drop(&mut store, child).unwrap();
    }

    #[test]
    fn process_wait_observes_guest_call_interruption_and_kills_child() {
        let mut store = GuestStore::new("com.example.process".to_string(), String::new(), None);
        let interrupted = Arc::new(AtomicBool::new(false));
        store.interrupted = Some(Arc::clone(&interrupted));
        let child = start(&mut store, "exec sleep 60");
        let pid = store.processes[&child.rep()].child.id();
        interrupted.store(true, Ordering::SeqCst);

        assert!(matches!(
            <GuestStore as host_process::HostChild>::wait(
                &mut store,
                Resource::new_borrow(child.rep())
            ),
            Err(host_process::ProcessError::Cancelled)
        ));
        assert!(store.processes[&child.rep()].terminal.is_some());
        assert_eq!(
            nix::sys::signal::kill(nix::unistd::Pid::from_raw(pid as i32), None),
            Err(nix::errno::Errno::ESRCH)
        );
        <GuestStore as host_process::HostChild>::drop(&mut store, child).unwrap();
    }

    #[test]
    fn process_stdin_backpressure_is_nonblocking_and_bounded() {
        let mut store = GuestStore::new("com.example.process".to_string(), String::new(), None);
        let child = start(&mut store, "sleep 60");
        let rep = child.rep();
        let mut exhausted = false;
        for _ in 0..64 {
            let result = <GuestStore as host_process::HostChild>::write_stdin(
                &mut store,
                Resource::new_borrow(rep),
                vec![0; MAX_PROCESS_IO_BYTES],
            );
            if matches!(result, Err(host_process::ProcessError::LimitExhausted)) {
                exhausted = true;
                break;
            }
        }
        assert!(exhausted);
        <GuestStore as host_process::HostChild>::drop(&mut store, child).unwrap();
    }

    #[test]
    fn process_resource_drop_kills_owned_descendants() {
        let mut store = GuestStore::new("com.example.process".to_string(), String::new(), None);
        let marker = tempfile::NamedTempFile::new().unwrap();
        let marker_path = marker.path().to_path_buf();
        fs::remove_file(&marker_path).unwrap();
        let child = start(
            &mut store,
            &format!("sleep 60 & echo $! > {}; wait", marker_path.display()),
        );
        for _ in 0..100 {
            if marker_path.exists() {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        let descendant = fs::read_to_string(&marker_path)
            .unwrap()
            .trim()
            .parse::<i32>()
            .unwrap();
        <GuestStore as host_process::HostChild>::drop(&mut store, child).unwrap();
        let state = Command::new("/bin/ps")
            .args(["-o", "state=", "-p", &descendant.to_string()])
            .output()
            .unwrap();
        let state = String::from_utf8(state.stdout).unwrap();
        assert!(state.trim().is_empty() || state.trim_start().starts_with('Z'));
    }

    #[test]
    fn process_resource_drop_kills_and_reaps_and_limits_precede_spawn() {
        let mut store = GuestStore::new("com.example.process".to_string(), String::new(), None);
        let child = start(&mut store, "exec sleep 60");
        let pid = store.processes[&child.rep()].child.id();
        <GuestStore as host_process::HostChild>::drop(&mut store, child).unwrap();
        assert_eq!(
            nix::sys::signal::kill(
                nix::unistd::Pid::from_raw(i32::try_from(pid).unwrap()),
                None,
            ),
            Err(nix::errno::Errno::ESRCH)
        );

        let marker = tempfile::NamedTempFile::new().unwrap();
        let marker_path = marker.path().to_path_buf();
        fs::remove_file(&marker_path).unwrap();
        store.next_process_rep = u32::MAX;
        let error = <GuestStore as host_process::Host>::start(
            &mut store,
            host_process::StartOptions {
                program: "/bin/sh".to_string(),
                arguments: vec!["-c".to_string(), format!("touch {}", marker_path.display())],
                working_directory: None,
                environment: Vec::new(),
            },
        )
        .unwrap_err();
        assert!(matches!(error, host_process::ProcessError::LimitExhausted));
        assert!(!marker_path.exists());
    }

    #[test]
    fn process_defaults_to_session_workspace_and_cancellation_is_idempotent() {
        let workspace = tempfile::tempdir().unwrap();
        let mut store = GuestStore::new("com.example.process".to_string(), String::new(), None);
        store
            .host_system
            .set_workspace(workspace.path().to_path_buf());
        let child = start(&mut store, "pwd");
        let rep = child.rep();
        let status =
            <GuestStore as host_process::HostChild>::wait(&mut store, Resource::new_borrow(rep))
                .unwrap();
        assert!(status.success);
        let reported = String::from_utf8(drain(&mut store, rep, true)).unwrap();
        assert_eq!(
            fs::canonicalize(reported.trim()).unwrap(),
            fs::canonicalize(workspace.path()).unwrap()
        );

        <GuestStore as host_process::HostChild>::cancel(&mut store, Resource::new_borrow(rep))
            .unwrap();
        assert!(store.processes[&rep].process_group.is_none());
        <GuestStore as host_process::HostChild>::cancel(&mut store, Resource::new_borrow(rep))
            .unwrap();
        <GuestStore as host_process::HostChild>::drop(&mut store, child).unwrap();
    }

    #[test]
    fn activation_shutdown_explicitly_kills_and_reaps_owned_processes() {
        let mut store = GuestStore::new("com.example.process".to_string(), String::new(), None);
        let child = start(&mut store, "exec sleep 60");
        let pid = store.processes[&child.rep()].child.id();

        assert!(store.shutdown_owned_processes().is_empty());
        assert!(store.processes.is_empty());
        assert_eq!(
            nix::sys::signal::kill(
                nix::unistd::Pid::from_raw(i32::try_from(pid).unwrap()),
                None,
            ),
            Err(nix::errno::Errno::ESRCH)
        );
    }
}
