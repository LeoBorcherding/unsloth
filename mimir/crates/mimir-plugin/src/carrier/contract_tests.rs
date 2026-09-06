//! Shared real activation state for the executable raw-WIT fixtures.
use super::*;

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

pub(crate) async fn store() -> (GuestStore, mimir_runtime::Context) {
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
    let activation = GuestActivation {
        prompt_owner: mimir_tools::prompt_context::PromptOwner::native("mimir.test"),
        context: OperationContext::activation_identity(
            "com.example.contract",
            owner,
            generation,
            gate.clone(),
            None,
        ),
        activation_id: format!("{owner}:{generation}"),
        runtime: tokio::runtime::Handle::current(),
        gate,
        publication: Arc::new(AtomicBool::new(true)),
        published: Arc::new(tokio::sync::Notify::new()),
        service_work: tokio::sync::watch::channel(0).0,
        mount_failure: mount_failure.clone(),
        revision: Arc::new(MountRevision {
            mount_failure,
            ..MountRevision::default()
        }),
        diagnostics: None,
        host_system: None,
        model_runtime: None,
        session_control: None,

        mcp_runtime: None,

        tui_broker: None,
        plugin_state: None,
        prompt_context: None,
        prompt_contributions: Arc::new(Mutex::new(GuestPromptContributions::default())),

        contribution_handlers: Arc::new(Mutex::new(GuestContributionHandlers::default())),
        agent_runtime: None,

        interception: None,
        instance: Arc::new(Mutex::new(None)),
        next_operation: Arc::new(AtomicU64::new(1)),
        admitted_interceptions: Arc::new(AtomicUsize::new(0)),
        recovery_ledger: Arc::new(Mutex::new(GuestRecoveryLedger::default())),
        registered_interception_handlers: Arc::new(Mutex::new(HashSet::new())),
        human_commands: None,
        command_registrations: Arc::new(Mutex::new(Vec::new())),
        tool_catalog: None,
        tool_mutations: Arc::new(Mutex::new(Vec::new())),

        tool_checks: Arc::new(Mutex::new(Vec::new())),
    };
    (
        GuestStore::new(
            "com.example.contract".to_string(),
            String::new(),
            Some(activation),
        ),
        context,
    )
}

pub(super) async fn instantiate(
    bytes: &[u8],
) -> (
    Store<GuestStore>,
    component::Instance,
    mimir_runtime::Context,
) {
    let runtime = PluginRuntime::new().unwrap();
    let engine = &runtime.engine;
    let component = component::Component::new(engine, bytes).unwrap();
    let mut linker = component::Linker::<GuestStore>::new(engine);
    for import in inspect_imports(engine, &component).unwrap() {
        import.add_to_linker(&mut linker).unwrap();
    }
    let (state, context) = store().await;
    let mut store = Store::new(engine, state);
    store.set_fuel(u64::MAX).unwrap();
    store.fuel_async_yield_interval(Some(10_000)).unwrap();
    let instance = linker
        .instantiate_async(&mut store, &component)
        .await
        .unwrap();
    (store, instance, context)
}

pub(super) async fn run(
    store: &mut Store<GuestStore>,
    instance: &component::Instance,
) -> Result<String, String> {
    let (_, interface) = instance.get_export(&mut *store, None, "run").unwrap();
    let (_, export) = instance
        .get_export(&mut *store, Some(&interface), "run")
        .unwrap();
    let function = instance
        .get_typed_func::<(CallContext,), (Result<String, String>,)>(&mut *store, &export)
        .unwrap();
    let operation = operation(store.data());
    let context = store
        .data_mut()
        .begin_call(operation, None, None, None, None);
    let rep = context.rep();
    let result = store
        .run_concurrent(async |accessor| function.call_concurrent(accessor, (context,)).await)
        .await
        .unwrap()
        .unwrap()
        .0;
    store.data_mut().finish_call(rep);
    result
}

pub(crate) fn operation(store: &GuestStore) -> OperationContext {
    store.activation().context.clone()
}
