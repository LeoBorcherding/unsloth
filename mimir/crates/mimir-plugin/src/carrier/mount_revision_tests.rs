use super::*;

#[test]
fn callback_resources_do_not_require_exports_but_registration_requires_its_exact_handler() {
    use agent_types::{Placement, Point};
    use bindings::mimir::plugin_runtime::agent_interception::Host as _;

    let mut store = GuestStore::new("fixture".into(), "{}".into(), None);
    for (point, name) in [
        (Point::TurnInput, "turn-input-handler"),
        (Point::ModelRequest, "model-request-handler"),
        (Point::ModelResponseStream, "model-response-stream-handler"),
        (Point::ToolPreExecution, "tool-pre-execution-handler"),
        (Point::ToolExecution, "tool-execution-handler"),
        (Point::ToolPostExecution, "tool-post-execution-handler"),
        (Point::TurnStopping, "turn-stopping-handler"),
    ] {
        let callback = store.new_agent_callback(name.into());
        assert_eq!(store.agent_callback_id(&callback).unwrap(), name);
        let error = store
            .register(callback, point, Placement::Normal)
            .unwrap_err();
        assert_eq!(
            error,
            format!("registration requires callback export `mimir:plugin-runtime/{name}@6.0.0`")
        );
    }
    let value = agent_types::JsonValue {
        root: 0,
        nodes: vec![agent_types::JsonNode::Null],
    };
    let descriptor = tool_catalog::Descriptor {
        name: "fixture".into(),
        summary: String::new(),
        usage: String::new(),
        input_schema: value.clone(),
        examples: Vec::new(),
        recovery: String::new(),
        permission_level: tool_catalog::PermissionLevel::ReadOnly,
        use_scope: tool_catalog::UseScope::AllModes,
        presentation: agent_types::ToolPresentation {
            title: "Fixture".into(),
            display_kind: agent_types::ToolDisplayKind::Generic,
            summary: None,
            locations: vec![],
            result_state: agent_types::ToolResultState::Normal,
            preview: agent_types::ToolPreviewPolicy::Compact,
            subagent: None,
        },
    };
    let callback = store.new_agent_callback("add".into());
    let add = bindings::mimir::plugin_runtime::tool_catalog::Host::add(
        &mut store,
        callback,
        descriptor.clone(),
    )
    .unwrap_err();
    let callback = store.new_agent_callback("takeover".into());
    let takeover = bindings::mimir::plugin_runtime::tool_catalog::Host::takeover(
        &mut store, 1, callback, descriptor, false,
    )
    .unwrap_err();
    assert_eq!(add, takeover);
    assert!(add.contains("tool-execution-handler@6.0.0"));

    store
        .callback_exports
        .insert("mimir:plugin-runtime/tool-execution-handler@6.0.0");
    assert!(
        store
            .require_interceptor_export(Point::ToolExecution)
            .is_ok()
    );
    assert!(store.require_interceptor_export(Point::TurnInput).is_err());
}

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
