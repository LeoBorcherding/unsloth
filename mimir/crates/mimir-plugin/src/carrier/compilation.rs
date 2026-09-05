#[cfg(test)]
use super::AtomicUsize;

use super::{
    Arc, AtomicBool, CarrierDiagnostic, CarrierStage, Config, DEFAULT_ACTIVATION_TIMEOUT, Digest,
    Duration, Engine, GUEST_ACTOR_QUEUE_CAPACITY, GuestActivation, GuestBindings, GuestComponent,
    GuestInstance, GuestInterrupt, GuestObserver, GuestPre, GuestStore, HashMap, HostImport,
    InstanceFactory, MountFailure, MountRevision, Mutex, OptionalExports, Ordering, Package, Path,
    PluginRuntime, RuntimeCounters, Sha256, Store, UpdateDeadline, component, fmt, fs,
    inspect_imports, tui, validate_exports,
};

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
    #[must_use]
    pub fn plugin_id(&self) -> &str {
        &self.package.id
    }

    #[must_use]
    pub fn artifact(&self) -> &Path {
        &self.package.artifact
    }

    #[must_use]
    pub fn fingerprint(&self) -> [u8; 32] {
        self.fingerprint
    }

    /// Links and instantiates a fresh session-owned guest without ambient WASI.
    ///
    /// # Errors
    ///
    /// Returns an attributed diagnostic if typed export validation or guest preparation fails.
    pub fn instantiate(&self) -> Result<GuestComponent, CarrierDiagnostic> {
        self.instantiate_with_configuration("{}".to_string())
    }

    ///
    /// # Errors
    ///
    /// Returns an attributed diagnostic if typed export validation or guest preparation fails.
    pub fn instantiate_with_configuration(
        &self,
        configuration: String,
    ) -> Result<GuestComponent, CarrierDiagnostic> {
        let interrupted = Arc::new(AtomicBool::new(false));
        let instance = Arc::new(Mutex::new(None));

        let actor_queue = Arc::new(tokio::sync::Semaphore::new(GUEST_ACTOR_QUEUE_CAPACITY));
        let admission = Arc::new(tokio::sync::Mutex::new(()));
        let interrupt = GuestInterrupt {
            engine: self.engine.clone(),
            interrupted,
        };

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
                admission: Arc::clone(&admission),
                interrupt: interrupt.clone(),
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
            admission,
            actor_queue,
            mount_failure,
            revision,

            #[cfg(test)]
            admitted_interceptions,
            observer,
            interrupt,
        })
    }

    pub(super) fn preinstantiate(&self) -> Result<GuestPre, CarrierDiagnostic> {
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
        validate_exports(&pre, &self.imports).map_err(|error| {
            CarrierDiagnostic::new(
                &self.package,
                CarrierStage::Linking,
                format!("component exports do not match the exact Mimir world: {error}"),
            )
        })?;
        Ok(pre)
    }

    #[expect(
        clippy::needless_pass_by_value,
        reason = "the admission boundary accepts owned service and publication snapshots that are cloned into independently retained registrations"
    )]
    pub(super) fn create_instance(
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
        store.data_mut().callback_exports = OptionalExports::present(&pre);
        store.limiter(|state| &mut state.limits);
        store.set_epoch_deadline(1);
        store.epoch_deadline_callback(move |_| {
            Ok(if callback_interrupted.load(Ordering::SeqCst) {
                UpdateDeadline::Interrupt
            } else {
                UpdateDeadline::Continue(1)
            })
        });
        let raw = pre.instantiate(&mut store).map_err(|error| {
            CarrierDiagnostic::new(
                &self.package,
                CarrierStage::Instantiation,
                format!("component instantiation failed: {error:#}"),
            )
        })?;
        let bindings = GuestBindings::new(&pre, &mut store, &raw).map_err(|error| {
            CarrierDiagnostic::new(
                &self.package,
                CarrierStage::Instantiation,
                error.to_string(),
            )
        })?;
        let tui_bindings = if raw
            .get_export(
                &mut store,
                None,
                "mimir:plugin-runtime/tui-input-handler@1.0.0",
            )
            .is_some()
        {
            Some(
                tui::callback::TuiCallback::new(&mut store, &raw).map_err(|error| {
                    CarrierDiagnostic::new(
                        &self.package,
                        CarrierStage::Instantiation,
                        error.to_string(),
                    )
                })?,
            )
        } else {
            None
        };
        store.data_mut().tui_resources.has_handler_export = tui_bindings.is_some();
        self.counters.live_instances.fetch_add(1, Ordering::SeqCst);
        Ok(GuestInstance {
            store,
            bindings,
            tui_bindings,
            counters: self.counters.clone(),
        })
    }
}

impl PluginRuntime {
    ///
    /// # Errors
    ///
    /// Returns an error if the Wasmtime engine cannot be configured or initialized.
    pub fn new() -> Result<Self, String> {
        Self::with_activation_timeout(DEFAULT_ACTIVATION_TIMEOUT)
    }

    pub(crate) fn with_activation_timeout(activation_timeout: Duration) -> Result<Self, String> {
        let mut config = Config::new();
        config.wasm_component_model(true).epoch_interruption(true);
        let engine = Engine::new(&config).map_err(|error| error.to_string())?;
        Ok(Self {
            engine,
            cache: Mutex::new(HashMap::new()),
            counters: Arc::new(RuntimeCounters::default()),
            activation_timeout: Some(activation_timeout),
        })
    }

    /// Validates and compiles exactly the bytes selected by the package plan.
    ///
    /// # Errors
    ///
    /// Returns an attributed diagnostic if artifact reading, compilation, import validation, or typed linking fails.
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

    pub(super) fn compile_bytes(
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
