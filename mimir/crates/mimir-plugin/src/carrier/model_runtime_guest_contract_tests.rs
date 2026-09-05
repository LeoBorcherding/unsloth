use super::*;

mod model_runtime_guest_bindings {
    wasmtime::component::bindgen!({
        path: "../mimir-plugin-sdk/wit",
        world: "model-runtime-test",
    });
}

mod production_guest_bindings {
    wasmtime::component::bindgen!({
        path: "../mimir-plugin-sdk/wit",
        world: "model-runtime-test",
        with: {
            "mimir:plugin-runtime/model-runtime": super::super::bindings::mimir::plugin_runtime::model_runtime,
        },
    });
}

use model_runtime_guest_bindings::mimir::plugin_runtime::{
    agent_types as guest_agent_types, model_runtime as guest_model_runtime,
};

#[derive(Default)]
#[expect(
    clippy::struct_field_names,
    reason = "field names retain explicit units and domain identity in serialized data or contract assertions"
)]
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
        request: guest_agent_types::ModelRequest,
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
    ) -> Option<guest_agent_types::Usage> {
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
        component::Component::new(&engine, include_bytes!("../model_runtime_guest.wasm")).unwrap();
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
        component::Component::new(&engine, include_bytes!("../model_runtime_guest.wasm")).unwrap();
    let mut linker = component::Linker::<GuestStore>::new(&engine);
    host_model_runtime::add_to_linker::<_, component::HasSelf<GuestStore>>(&mut linker, |store| {
        store
    })
    .unwrap();
    let (guest_store, context) = production_store(&engine, service).await;
    let mut store = Store::new(&engine, guest_store);
    let bindings =
        production_guest_bindings::ModelRuntimeTest::instantiate(&mut store, &component, &linker)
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
