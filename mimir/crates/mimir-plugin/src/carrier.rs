use std::{
    collections::HashMap,
    fmt, fs,
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
};

use async_trait::async_trait;
use mimir_runtime::{
    ActivationScope, AppliedEffect, BoxError, Component, ComponentResult, Effect, MountHandle,
};
use sha2::{Digest, Sha256};
use wasmtime::{Config, Engine, Store, StoreLimits, StoreLimitsBuilder, UpdateDeadline, component};

use crate::Package;

mod bindings {
    wasmtime::component::bindgen!({
        path: "wit",
        world: "plugin",
    });
}

const DEFAULT_ACTIVATION_FUEL: u64 = 100_000_000;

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
                    format!("cannot compile Component Model artifact: {error}"),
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
        let linker = component::Linker::<GuestStore>::new(&self.engine);
        let pre = linker.instantiate_pre(&self.component).map_err(|error| {
            CarrierDiagnostic::new(
                &self.package,
                CarrierStage::Linking,
                format!("component imports do not match the exact Mimir world: {error}"),
            )
        })?;
        let pre = bindings::PluginPre::new(pre).map_err(|error| {
            CarrierDiagnostic::new(
                &self.package,
                CarrierStage::Linking,
                format!("component exports do not match the exact Mimir world: {error}"),
            )
        })?;
        let interrupted = Arc::new(AtomicBool::new(false));
        let callback_interrupted = interrupted.clone();
        let mut store = Store::new(&self.engine, GuestStore::new());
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
        let instance = GuestInstance {
            store,
            bindings,
            counters: self.counters.clone(),

            activation_fuel: self.activation_fuel,
        };
        Ok(GuestComponent {
            plugin_id: self.package.id.clone(),
            instance: Arc::new(Mutex::new(Some(instance))),

            interrupt: GuestInterrupt {
                engine: self.engine.clone(),
                interrupted,
            },
        })
    }
}

struct GuestStore {
    limits: StoreLimits,
}

impl GuestStore {
    fn new() -> Self {
        Self {
            limits: StoreLimitsBuilder::new()
                .memory_size(MAX_LINEAR_MEMORY_BYTES)
                .table_elements(MAX_TABLE_ELEMENTS)
                .instances(MAX_CORE_INSTANCES)
                .memories(MAX_MEMORIES)
                .tables(MAX_TABLES)
                .trap_on_grow_failure(true)
                .build(),
        }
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
    instance: Arc<Mutex<Option<GuestInstance>>>,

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

struct GuestLease {
    instance: Arc<Mutex<Option<GuestInstance>>>,

    interrupt: GuestInterrupt,
}

impl GuestLease {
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
    async fn activate(&self, scope: ActivationScope) -> ComponentResult {
        let instance = self.instance.clone();
        let interrupt = self.interrupt.clone();
        let guest = scope
            .install(Effect::new(move |_| async move {
                let instance_for_recovery = instance.clone();
                Ok(AppliedEffect::new(
                    GuestLease {
                        instance,
                        interrupt,
                    },
                    move || async move {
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
        let gate = scope.use_gate().await?;
        let call = gate.acquire()?;
        guest.interrupt.prepare();
        let cancellation = guest.interrupt.clone();
        let mut execution = tokio::task::spawn_blocking(move || {
            let _call = call;
            guest.activate()
        });
        let outcome = tokio::select! {
            outcome = &mut execution => outcome,
            () = scope.cancelled() => {
                cancellation.interrupt();
                execution.await
            }
        };
        match outcome {
            Ok(outcome) => outcome,
            Err(error) => Err(Box::new(std::io::Error::other(format!(
                "guest activation task failed: {error}"
            ))) as BoxError),
        }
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
