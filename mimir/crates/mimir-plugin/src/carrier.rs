use std::{
    collections::HashMap,
    fmt, fs,
    future::Future,
    path::{Path, PathBuf},
    pin::Pin,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    time::Duration,
};

use async_trait::async_trait;
use mimir_runtime::{
    ActivationScope, AppliedEffect, BoxError, Component, ComponentResult, Effect, MountHandle,
    ServiceKey,
};
use sha2::{Digest, Sha256};
use wasmtime::{Config, Engine, Store, StoreLimits, StoreLimitsBuilder, UpdateDeadline, component};

use crate::{
    CONFIGURATION_CAPABILITY, DIAGNOSTICS_CAPABILITY, OPERATION_CONTEXT_CAPABILITY,
    PRIVATE_STORAGE_CAPABILITY, PROMPT_CONTEXT_CAPABILITY, Package, SESSION_OBSERVATION_CAPABILITY,
    foundation::{
        CONFIGURATION_SERVICE, DIAGNOSTICS_SERVICE, DiagnosticsService, OPERATION_CONTEXT_SERVICE,
        OperationContext, OperationContextService, PRIVATE_STORAGE_SERVICE, PROMPT_CONTEXT_SERVICE,
        PrivateStorageService, StorageError, StorageScope, foundation_requirements,
    },
};

mod bindings {
    wasmtime::component::bindgen!({
        path: "wit",
        world: "plugin",
    });
}

/// Owned types from the exact current Session Observation WIT contract.
pub mod session_observation {
    pub use super::bindings::mimir::plugin::session_observation::*;
}

pub use session_observation::{Observation as GuestObservation, Source as GuestObservationSource};

const DEFAULT_ACTIVATION_FUEL: u64 = 100_000_000;
const MAX_LINEAR_MEMORY_BYTES: usize = 64 * 1024 * 1024;
const MAX_TABLE_ELEMENTS: usize = 100_000;
const MAX_CORE_INSTANCES: usize = 100;
const MAX_MEMORIES: usize = 4;
const MAX_TABLES: usize = 4;

const MAX_GUEST_PROMPT_SECTION_BYTES: usize = 64 * 1024;
const MAX_GUEST_SKILL_DESCRIPTION_BYTES: usize = 4 * 1024;
const MAX_GUEST_SKILL_BODY_BYTES: usize = 256 * 1024;
const MAX_GUEST_PROMPT_ACTIVE_CONTRIBUTIONS: usize = 64;
const MAX_GUEST_PROMPT_RETAINED_BYTES: usize = 1024 * 1024;
const MAX_GUEST_PROMPT_GENERATIONS: usize = 256;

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
        Ok(InstanceFactory {
            engine: self.engine.clone(),
            component,
            counters: self.counters.clone(),
            package: package.clone(),
            fingerprint,

            activation_fuel: self.activation_fuel,
            activation_timeout: self.activation_timeout,
        })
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

    activation_fuel: u64,
    activation_timeout: Option<Duration>,
}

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
        let instance = if self.uses_foundation() {
            self.preinstantiate()?;
            None
        } else {
            Some(self.create_instance(configuration.clone(), interrupted.clone(), None)?)
        };
        let instance = Arc::new(Mutex::new(instance));
        let observer = self
            .package
            .capabilities
            .iter()
            .any(|capability| capability == SESSION_OBSERVATION_CAPABILITY)
            .then(|| GuestObserver {
                instance: Arc::clone(&instance),

                counters: Arc::clone(&self.counters),
            });
        Ok(GuestComponent {
            plugin_id: self.package.id.clone(),
            capabilities: self.package.capabilities.clone(),
            factory: self.clone(),
            configuration: configuration.into(),
            activation_timeout: self.activation_timeout,
            instance,
            observer,
            interrupt: GuestInterrupt {
                engine: self.engine.clone(),
                interrupted,
            },
        })
    }

    fn uses_foundation(&self) -> bool {
        self.package.capabilities.iter().any(|capability| {
            matches!(
                capability.as_str(),
                CONFIGURATION_CAPABILITY
                    | OPERATION_CONTEXT_CAPABILITY
                    | DIAGNOSTICS_CAPABILITY
                    | PRIVATE_STORAGE_CAPABILITY
                    | PROMPT_CONTEXT_CAPABILITY
                    | SESSION_OBSERVATION_CAPABILITY
            )
        })
    }

    fn preinstantiate(&self) -> Result<bindings::PluginPre<GuestStore>, CarrierDiagnostic> {
        let mut linker = component::Linker::<GuestStore>::new(&self.engine);
        let declared = |capability: &str| {
            self.package
                .capabilities
                .iter()
                .any(|declared| declared == capability)
        };
        let linked =
            if declared(CONFIGURATION_CAPABILITY) {
                bindings::mimir::plugin::configuration::add_to_linker::<
                    _,
                    component::HasSelf<GuestStore>,
                >(&mut linker, |store| store)
            } else {
                Ok(())
            }
            .and_then(|()| {
                if declared(OPERATION_CONTEXT_CAPABILITY) {
                    bindings::mimir::plugin::operation_context::add_to_linker::<
                        _,
                        component::HasSelf<GuestStore>,
                    >(&mut linker, |store| store)
                } else {
                    Ok(())
                }
            })
            .and_then(|()| {
                if declared(DIAGNOSTICS_CAPABILITY) {
                    bindings::mimir::plugin::diagnostics::add_to_linker::<
                        _,
                        component::HasSelf<GuestStore>,
                    >(&mut linker, |store| store)
                } else {
                    Ok(())
                }
            })
            .and_then(|()| {
                if declared(PRIVATE_STORAGE_CAPABILITY) {
                    bindings::mimir::plugin::private_storage::add_to_linker::<
                        _,
                        component::HasSelf<GuestStore>,
                    >(&mut linker, |store| store)
                } else {
                    Ok(())
                }
            })
            .and_then(|()| {
                if declared(PROMPT_CONTEXT_CAPABILITY) {
                    bindings::mimir::plugin::prompt_context::add_to_linker::<
                        _,
                        component::HasSelf<GuestStore>,
                    >(&mut linker, |store| store)
                } else {
                    Ok(())
                }
            })
            .and_then(|()| {
                if declared(SESSION_OBSERVATION_CAPABILITY) {
                    bindings::mimir::plugin::session_observation::add_to_linker::<
                        _,
                        component::HasSelf<GuestStore>,
                    >(&mut linker, |store| store)
                } else {
                    Ok(())
                }
            });
        linked.map_err(|error| {
            CarrierDiagnostic::new(
                &self.package,
                CarrierStage::Linking,
                format!("cannot link declared foundation capability: {error}"),
            )
        })?;
        let pre = linker.instantiate_pre(&self.component).map_err(|error| {
            CarrierDiagnostic::new(
                &self.package,
                CarrierStage::Linking,
                format!("component imports do not match the exact Mimir world: {error}"),
            )
        })?;
        bindings::PluginPre::new(pre).map_err(|error| {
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
        store.set_fuel(self.activation_fuel).map_err(|error| {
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

/// Context service that binds one guest callback to the session's authoritative broker.
pub const SESSION_OBSERVATION_SERVICE: ServiceKey<SessionObservationService> =
    ServiceKey::new("mimir.agent.session-observation");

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

struct GuestStore {
    limits: StoreLimits,
    plugin_id: String,
    configuration: String,
    activation: Option<GuestActivation>,
}

#[derive(Clone)]
struct GuestActivation {
    prompt_owner: mimir_tools::prompt_context::PromptOwner,
    context: OperationContext,

    current_observation: Arc<Mutex<Option<GuestObservation>>>,
    diagnostics: Option<DiagnosticsService>,
    storage: Option<PrivateStorageService>,
    prompt_context: Option<mimir_tools::prompt_context::PromptContextRegistry>,
    prompt_contributions: Arc<Mutex<GuestPromptContributions>>,
}

impl GuestStore {
    fn new(plugin_id: String, configuration: String, activation: Option<GuestActivation>) -> Self {
        Self {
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
            activation,
        }
    }

    fn activation(&self) -> &GuestActivation {
        self.activation
            .as_ref()
            .expect("foundation imports are callable only during activation")
    }
}

impl bindings::mimir::plugin::configuration::Host for GuestStore {
    fn get(&mut self) -> String {
        self.configuration.clone()
    }
}

impl bindings::mimir::plugin::operation_context::Host for GuestStore {
    fn current(&mut self) -> bindings::mimir::plugin::operation_context::Snapshot {
        let snapshot = self.activation().context.snapshot();
        bindings::mimir::plugin::operation_context::Snapshot {
            frontend: match snapshot.frontend {
                crate::Frontend::Tui => bindings::mimir::plugin::operation_context::Frontend::Tui,
                crate::Frontend::Headless => {
                    bindings::mimir::plugin::operation_context::Frontend::Headless
                }
                crate::Frontend::Acp => bindings::mimir::plugin::operation_context::Frontend::Acp,
            },
            session_id: snapshot.session_id,
            workspace_id: snapshot.workspace_id,
            operation_id: snapshot.operation_id,
            deadline_remaining_ms: snapshot.deadline_remaining_ms,
            cancelled: snapshot.cancelled,
            available_capabilities: snapshot.available_capabilities,
        }
    }

    fn is_cancelled(&mut self) -> bool {
        self.activation().context.is_cancelled()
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

impl bindings::mimir::plugin::diagnostics::Host for GuestStore {
    fn emit(
        &mut self,
        severity: bindings::mimir::plugin::diagnostics::Severity,
        code: String,
        message: String,
    ) {
        let severity = match severity {
            bindings::mimir::plugin::diagnostics::Severity::Info => crate::DiagnosticSeverity::Info,
            bindings::mimir::plugin::diagnostics::Severity::Warning => {
                crate::DiagnosticSeverity::Warning
            }
            bindings::mimir::plugin::diagnostics::Severity::Error => {
                crate::DiagnosticSeverity::Error
            }
        };
        let activation = self.activation();
        activation
            .diagnostics
            .as_ref()
            .expect("declared diagnostics service is available")
            .emit(&activation.context, severity, code, message);
    }
}

fn wit_scope(scope: bindings::mimir::plugin::private_storage::StorageScope) -> StorageScope {
    match scope {
        bindings::mimir::plugin::private_storage::StorageScope::Global => StorageScope::Global,
        bindings::mimir::plugin::private_storage::StorageScope::Workspace => {
            StorageScope::Workspace
        }
    }
}

fn wit_storage_error(
    error: StorageError,
) -> bindings::mimir::plugin::private_storage::StorageError {
    match error {
        StorageError::InvalidKey => {
            bindings::mimir::plugin::private_storage::StorageError::InvalidKey
        }
        StorageError::RevisionConflict { current } => {
            bindings::mimir::plugin::private_storage::StorageError::RevisionConflict(current)
        }
        StorageError::QuotaExceeded => {
            bindings::mimir::plugin::private_storage::StorageError::QuotaExceeded
        }
        StorageError::Unavailable(message) => {
            bindings::mimir::plugin::private_storage::StorageError::Unavailable(message)
        }
    }
}

impl bindings::mimir::plugin::private_storage::Host for GuestStore {
    fn get(
        &mut self,
        scope: bindings::mimir::plugin::private_storage::StorageScope,
        key: String,
    ) -> Result<
        Option<bindings::mimir::plugin::private_storage::Entry>,
        bindings::mimir::plugin::private_storage::StorageError,
    > {
        self.activation()
            .storage
            .as_ref()
            .expect("declared private storage service is available")
            .get(&self.plugin_id, wit_scope(scope), &key)
            .map(|entry| {
                entry.map(|entry| bindings::mimir::plugin::private_storage::Entry {
                    revision: entry.revision,
                    value: entry.value,
                })
            })
            .map_err(wit_storage_error)
    }

    fn put(
        &mut self,
        scope: bindings::mimir::plugin::private_storage::StorageScope,
        key: String,
        expected_revision: u64,
        value: Vec<u8>,
    ) -> Result<u64, bindings::mimir::plugin::private_storage::StorageError> {
        self.activation()
            .storage
            .as_ref()
            .expect("declared private storage service is available")
            .put(
                &self.plugin_id,
                wit_scope(scope),
                &key,
                expected_revision,
                value,
            )
            .map_err(wit_storage_error)
    }

    fn delete(
        &mut self,
        scope: bindings::mimir::plugin::private_storage::StorageScope,
        key: String,
        expected_revision: u64,
    ) -> Result<(), bindings::mimir::plugin::private_storage::StorageError> {
        self.activation()
            .storage
            .as_ref()
            .expect("declared private storage service is available")
            .delete(&self.plugin_id, wit_scope(scope), &key, expected_revision)
            .map_err(wit_storage_error)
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

fn guest_skill_loader(body: String) -> mimir_tools::prompt_context::SkillBodyLoader {
    let body: Arc<str> = body.into();
    Arc::new(move |relative_path| match relative_path {
        None => Ok(body.to_string()),
        Some(_) => Err("guest skills do not expose additional documents".to_string()),
    })
}

struct TrackedPromptContribution {
    contribution: mimir_tools::prompt_context::PromptContribution,
    retained_bytes: usize,
}

#[derive(Default)]
struct GuestPromptContributions {
    active: HashMap<u64, TrackedPromptContribution>,
    retained_bytes: usize,
    generations: usize,
}

impl GuestPromptContributions {
    fn check_add(&self, retained_bytes: usize) -> Result<(), String> {
        self.check_generation_budget()?;
        if self.active.len() >= MAX_GUEST_PROMPT_ACTIVE_CONTRIBUTIONS {
            return Err("prompt-context active contribution limit exceeded".to_string());
        }
        self.check_retained_bytes(self.retained_bytes, retained_bytes)
    }

    fn check_replace(&self, expected: u64, retained_bytes: usize) -> Result<(), String> {
        self.check_generation_budget()?;
        let current = self
            .active
            .get(&expected)
            .ok_or_else(|| format!("prompt generation {expected} is not active"))?;
        self.check_retained_bytes(
            self.retained_bytes.saturating_sub(current.retained_bytes),
            retained_bytes,
        )
    }

    fn check_generation_budget(&self) -> Result<(), String> {
        if self.generations >= MAX_GUEST_PROMPT_GENERATIONS {
            Err("prompt-context generation limit exceeded".to_string())
        } else {
            Ok(())
        }
    }

    fn check_retained_bytes(&self, base: usize, added: usize) -> Result<(), String> {
        if base.saturating_add(added) > MAX_GUEST_PROMPT_RETAINED_BYTES {
            Err("prompt-context retained-byte limit exceeded".to_string())
        } else {
            Ok(())
        }
    }

    fn add(
        &mut self,
        generation: u64,
        contribution: mimir_tools::prompt_context::PromptContribution,
        retained_bytes: usize,
    ) {
        self.generations += 1;
        self.retained_bytes += retained_bytes;
        self.active.insert(
            generation,
            TrackedPromptContribution {
                contribution,
                retained_bytes,
            },
        );
    }

    fn replace(
        &mut self,
        expected: u64,
        generation: u64,
        contribution: mimir_tools::prompt_context::PromptContribution,
        retained_bytes: usize,
    ) {
        let previous = self
            .active
            .remove(&expected)
            .expect("replacement was checked while holding the contribution lock");
        self.retained_bytes = self
            .retained_bytes
            .saturating_sub(previous.retained_bytes)
            .saturating_add(retained_bytes);
        self.generations += 1;
        self.active.insert(
            generation,
            TrackedPromptContribution {
                contribution,
                retained_bytes,
            },
        );
    }

    fn remove(&mut self, generation: u64) -> Option<TrackedPromptContribution> {
        let removed = self.active.remove(&generation)?;
        self.retained_bytes = self.retained_bytes.saturating_sub(removed.retained_bytes);
        Some(removed)
    }
}

fn guest_section_retained_bytes(name: &str, content: &str) -> Result<usize, String> {
    if content.len() > MAX_GUEST_PROMPT_SECTION_BYTES {
        return Err("prompt-context section content limit exceeded".to_string());
    }
    Ok(name.len().saturating_add(content.len()))
}

fn guest_skill_retained_bytes(name: &str, description: &str, body: &str) -> Result<usize, String> {
    if description.len() > MAX_GUEST_SKILL_DESCRIPTION_BYTES {
        return Err("prompt-context skill description limit exceeded".to_string());
    }
    if body.len() > MAX_GUEST_SKILL_BODY_BYTES {
        return Err("prompt-context skill body limit exceeded".to_string());
    }
    Ok(name
        .len()
        .saturating_add(description.len())
        .saturating_add(body.len()))
}

impl bindings::mimir::plugin::prompt_context::Host for GuestStore {
    fn add_section(
        &mut self,
        name: String,
        content: String,
        stability: bindings::mimir::plugin::prompt_context::SectionStability,
        order: i32,
    ) -> Result<u64, String> {
        let retained_bytes = guest_section_retained_bytes(&name, &content)?;
        let owner = self.activation().prompt_owner.clone();
        let activation = self.activation();
        let mut tracked = activation
            .prompt_contributions
            .lock()
            .map_err(|_| "prompt contribution state is unavailable".to_string())?;
        tracked.check_add(retained_bytes)?;
        let contribution = activation
            .prompt_context
            .as_ref()
            .expect("declared prompt context service is available")
            .add_section(owner, guest_section(name, content, stability, order))
            .map_err(|error| error.to_string())?;
        let generation = contribution.generation().get();
        tracked.add(generation, contribution, retained_bytes);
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
        let retained_bytes = guest_section_retained_bytes(&name, &content)?;
        let owner = self.activation().prompt_owner.clone();
        let activation = self.activation();
        let mut tracked = activation
            .prompt_contributions
            .lock()
            .map_err(|_| "prompt contribution state is unavailable".to_string())?;
        tracked.check_replace(expected_generation, retained_bytes)?;
        let expected = tracked
            .active
            .get(&expected_generation)
            .expect("replacement was checked while holding the contribution lock");
        let contribution = activation
            .prompt_context
            .as_ref()
            .expect("declared prompt context service is available")
            .replace_section(
                owner,
                expected.contribution.generation(),
                guest_section(name, content, stability, order),
            )
            .map_err(|error| error.to_string())?;
        let generation = contribution.generation().get();
        tracked.replace(
            expected_generation,
            generation,
            contribution,
            retained_bytes,
        );
        Ok(generation)
    }

    fn add_skill(
        &mut self,
        name: String,
        description: String,
        body: String,
        order: i32,
    ) -> Result<u64, String> {
        let retained_bytes = guest_skill_retained_bytes(&name, &description, &body)?;
        let owner = self.activation().prompt_owner.clone();
        let activation = self.activation();
        let mut tracked = activation
            .prompt_contributions
            .lock()
            .map_err(|_| "prompt contribution state is unavailable".to_string())?;
        tracked.check_add(retained_bytes)?;
        let contribution = activation
            .prompt_context
            .as_ref()
            .expect("declared prompt context service is available")
            .add_skill(
                owner,
                guest_skill(name, description, order),
                guest_skill_loader(body),
            )
            .map_err(|error| error.to_string())?;
        let generation = contribution.generation().get();
        tracked.add(generation, contribution, retained_bytes);
        Ok(generation)
    }

    fn replace_skill(
        &mut self,
        expected_generation: u64,
        name: String,
        description: String,
        body: String,
        order: i32,
    ) -> Result<u64, String> {
        let retained_bytes = guest_skill_retained_bytes(&name, &description, &body)?;
        let owner = self.activation().prompt_owner.clone();
        let activation = self.activation();
        let mut tracked = activation
            .prompt_contributions
            .lock()
            .map_err(|_| "prompt contribution state is unavailable".to_string())?;
        tracked.check_replace(expected_generation, retained_bytes)?;
        let expected = tracked
            .active
            .get(&expected_generation)
            .expect("replacement was checked while holding the contribution lock");
        let contribution = activation
            .prompt_context
            .as_ref()
            .expect("declared prompt context service is available")
            .replace_skill(
                owner,
                expected.contribution.generation(),
                guest_skill(name, description, order),
                guest_skill_loader(body),
            )
            .map_err(|error| error.to_string())?;
        let generation = contribution.generation().get();
        tracked.replace(
            expected_generation,
            generation,
            contribution,
            retained_bytes,
        );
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
        activation
            .prompt_context
            .as_ref()
            .expect("declared prompt context service is available")
            .withdraw(&contribution.contribution)
            .map_err(|error| error.to_string())?;
        tracked.remove(generation);
        Ok(())
    }
}

fn withdraw_prompt_contributions(
    registry: &mimir_tools::prompt_context::PromptContextRegistry,
    tracked: &Mutex<GuestPromptContributions>,
) -> Result<(), BoxError> {
    let contributions = tracked
        .lock()
        .map_err(|_| {
            Box::new(std::io::Error::other(
                "prompt contribution state is unavailable",
            )) as BoxError
        })?
        .active
        .drain()
        .map(|(_, tracked)| tracked.contribution)
        .collect::<Vec<_>>();
    let mut first_error = None;
    for contribution in contributions {
        if let Err(error) = registry.withdraw(&contribution)
            && first_error.is_none()
        {
            first_error = Some(error);
        }
    }
    match first_error {
        Some(error) => Err(Box::new(std::io::Error::other(format!(
            "cannot withdraw guest prompt contribution: {error}"
        ))) as BoxError),
        None => Ok(()),
    }
}

struct GuestInstance {
    store: Store<GuestStore>,
    bindings: bindings::Plugin,
    counters: Arc<RuntimeCounters>,

    activation_fuel: u64,
}

impl Drop for GuestInstance {
    fn drop(&mut self) {
        self.counters.live_instances.fetch_sub(1, Ordering::SeqCst);
    }
}

/// One pre-linked, pre-instantiated guest adapted into an ordinary Component.
pub struct GuestComponent {
    plugin_id: String,

    capabilities: Vec<String>,

    factory: InstanceFactory,
    configuration: Arc<str>,
    activation_timeout: Option<Duration>,

    instance: Arc<Mutex<Option<GuestInstance>>>,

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

    counters: Arc<RuntimeCounters>,
}

impl GuestObserver {
    pub async fn observe(&self, observation: GuestObservation) -> Result<(), String> {
        let instance = Arc::clone(&self.instance);
        let counters = Arc::clone(&self.counters);
        let outcome = tokio::task::spawn_blocking(move || {
            let activation = instance
                .lock()
                .map_err(|_| "guest instance is unavailable".to_string())?
                .as_ref()
                .and_then(|instance| instance.store.data().activation.clone())
                .ok_or_else(|| "guest observer is not active".to_string())?;
            *activation
                .current_observation
                .lock()
                .map_err(|_| "guest observation state is unavailable".to_string())? =
                Some(observation);
            let outcome = {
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
                instance
                    .bindings
                    .call_observe(&mut instance.store)
                    .map_err(|error| format!("guest observation trapped: {error:#}"))
            };
            *activation
                .current_observation
                .lock()
                .map_err(|_| "guest observation state is unavailable".to_string())? = None;
            outcome
        })
        .await
        .map_err(|error| format!("guest observation task failed: {error}"))?;
        if outcome.is_ok() {
            counters
                .delivered_observations
                .fetch_add(1, Ordering::SeqCst);
        }
        outcome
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
        foundation_requirements(&self.capabilities)
    }

    async fn activate(&self, scope: ActivationScope) -> ComponentResult {
        let uses_foundation = self.capabilities.iter().any(|capability| {
            matches!(
                capability.as_str(),
                CONFIGURATION_CAPABILITY
                    | OPERATION_CONTEXT_CAPABILITY
                    | DIAGNOSTICS_CAPABILITY
                    | PRIVATE_STORAGE_CAPABILITY
                    | PROMPT_CONTEXT_CAPABILITY
                    | SESSION_OBSERVATION_CAPABILITY
            )
        });

        let prompt_owner = uses_foundation.then(|| {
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
        let operation_context = if uses_foundation {
            let service: mimir_runtime::ServiceBorrow<OperationContextService> =
                scope.require(OPERATION_CONTEXT_SERVICE).await?;
            Some(service.activation(
                &self.plugin_id,
                scope.owner(),
                scope.generation(),
                &self.capabilities,
                gate.clone(),
                deadline,
            ))
        } else {
            None
        };
        if self
            .capabilities
            .iter()
            .any(|capability| capability == CONFIGURATION_CAPABILITY)
        {
            let _ = scope.require(CONFIGURATION_SERVICE).await?;
        }
        let diagnostics = if self
            .capabilities
            .iter()
            .any(|capability| capability == DIAGNOSTICS_CAPABILITY)
        {
            Some((*scope.require(DIAGNOSTICS_SERVICE).await?).clone())
        } else {
            None
        };
        let storage = if self
            .capabilities
            .iter()
            .any(|capability| capability == PRIVATE_STORAGE_CAPABILITY)
        {
            Some((*scope.require(PRIVATE_STORAGE_SERVICE).await?).clone())
        } else {
            None
        };

        let prompt_context = if self
            .capabilities
            .iter()
            .any(|capability| capability == PROMPT_CONTEXT_CAPABILITY)
        {
            Some((*scope.require(PROMPT_CONTEXT_SERVICE).await?).clone())
        } else {
            None
        };

        let observation_service = if self
            .capabilities
            .iter()
            .any(|capability| capability == SESSION_OBSERVATION_CAPABILITY)
        {
            Some((*scope.require(SESSION_OBSERVATION_SERVICE).await?).clone())
        } else {
            None
        };
        let prompt_contributions = Arc::new(Mutex::new(GuestPromptContributions::default()));
        let activation = operation_context.map(|context| GuestActivation {
            prompt_owner: prompt_owner.expect("foundation activation has an owner"),
            context,

            current_observation: Arc::new(Mutex::new(None)),
            diagnostics,
            storage,

            prompt_context,
            prompt_contributions,
        });

        let prompt_cleanup = activation.as_ref().and_then(|activation| {
            activation.prompt_context.as_ref().map(|registry| {
                (
                    registry.clone(),
                    Arc::clone(&activation.prompt_contributions),
                )
            })
        });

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
                        if let Some((registry, contributions)) = &prompt_cleanup {
                            withdraw_prompt_contributions(registry, contributions)?;
                        }

                        instance_for_recovery
                            .lock()
                            .map_err(|_| {
                                Box::new(std::io::Error::other(
                                    "guest instance teardown is unavailable",
                                )) as BoxError
                            })?
                            .take();
                        Ok(())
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
                    return Err(Box::new(std::io::Error::other(
                        "guest activation deadline exceeded",
                    )) as BoxError);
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
        activation_outcome?;

        if let Some(service) = observation_service {
            let plugin_id = self.plugin_id.clone();
            let activation = format!("{}:{}", scope.owner(), scope.generation());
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
        Ok(())
    }
}

/// Session-owned handle for one mounted guest.
pub struct MountedPlugin {
    plugin_id: String,
    mount: MountHandle,
}

impl MountedPlugin {
    pub fn new(plugin_id: String, mount: MountHandle) -> Self {
        Self { plugin_id, mount }
    }

    pub fn plugin_id(&self) -> &str {
        &self.plugin_id
    }

    pub fn mount(&self) -> &MountHandle {
        &self.mount
    }

    pub async fn carrier_failed(&self, message: impl Into<String>) {
        self.mount.carrier_failed(message).await;
    }
}
