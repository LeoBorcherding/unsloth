//! Exercise pages, views and release through a real SDK component, not only
//! the native adapter.
use super::*;
use mimir_plugin::{
    FoundationHost, Frontend, GuestHumanCommandCallback, GuestInterceptor,
    HumanCommandRegistration, HumanCommandsService, Package, PluginRuntime,
};
use mimir_runtime::{
    ActivationScope, Component, ComponentResult, ComponentSpec, Context, MountHandle,
};
use serde_json::{Value, json};

struct Services(HumanCommandsService, RuntimeHost);

#[async_trait::async_trait]
impl Component for Services {
    fn spec(&self) -> ComponentSpec {
        ComponentSpec::new()
            .provide(mimir_plugin::HUMAN_COMMANDS_SERVICE)
            .provide(api::SESSION_CONTROL_SERVICE)
    }

    async fn activate(&self, scope: ActivationScope) -> ComponentResult {
        scope
            .provide(mimir_plugin::HUMAN_COMMANDS_SERVICE, self.0.clone())
            .await?;
        scope
            .provide(
                api::SESSION_CONTROL_SERVICE,
                api::SessionControlService(Arc::new(self.1.clone())),
            )
            .await?;
        Ok(())
    }
}

struct Guest {
    context: Context,
    _mount: Arc<MountHandle>,
    callback: GuestHumanCommandCallback,
    handler: GuestInterceptor,
    session_id: String,
}

impl Guest {
    async fn new(fixture: &Fixture) -> Self {
        let root = fixture.temp.path();
        let artifact = root.join("session-control.wasm");
        std::fs::write(&artifact, mimir_test_support::guest("session_control")).unwrap();
        let package = Package {
            lifetime: mimir_plugin::PluginLifetime::Session,
            id: "example.session-control".into(),
            version: "0.0.0".parse().unwrap(),
            artifact,
            frontends: vec![Frontend::Headless],
            configuration: None,
            configuration_schema: None,
            manifest_path: root.join("plugin.toml"),
            package_path: root.into(),
            metadata: mimir_plugin::PackageMetadata::default(),
            services: mimir_plugin::PackageServices::default(),
        };
        let runtime = PluginRuntime::new(None).unwrap();
        let guest = Arc::new(runtime.compile(&package).unwrap().instantiate().unwrap());
        let captured = Arc::new(Mutex::new(None));
        let registered = captured.clone();
        let commands = HumanCommandsService::new(move |_, _, callback, _, _, handler, _, _| {
            *registered.lock().unwrap() = Some((callback, handler));
            Ok(HumanCommandRegistration::new(1, || async { Ok(()) }))
        });
        let context = Context::new();
        context
            .mount(Arc::new(FoundationHost::new(
                root.join("state"),
                Frontend::Headless,
                "visible-entries",
                root,
                mimir_tools::prompt_context::PromptContextRegistry::new(),
            )))
            .await
            .unwrap();
        context
            .mount(Arc::new(Services(commands, fixture.runtime.clone())))
            .await
            .unwrap();
        let mount = Arc::new(context.mount(guest.clone()).await.unwrap());
        assert!(
            mount.failure().await.is_none(),
            "{:?}",
            mount.failure().await
        );
        guest.bind_mount(&mount);
        let (callback, handler) = captured.lock().unwrap().take().unwrap();
        Self {
            context,
            _mount: mount,
            callback,
            handler,
            session_id: fixture.controller.session_id.clone(),
        }
    }

    async fn command(&self, action: Value) -> Result<Value, String> {
        let outcome = self
            .handler
            .execute_accepted_command(
                self.callback,
                1,
                "session-probe".into(),
                action.to_string(),
                mimir_plugin::HumanCommandInvocation {
                    id: "bounded-history-probe".into(),
                    session_id: Some(self.session_id.clone().into()),
                    deadline: None,
                },
            )
            .await?;
        match outcome {
            mimir_plugin::human_command_handler::Outcome::Display(value) => {
                Ok(serde_json::from_str(&value).unwrap())
            }
            other => panic!("unexpected probe outcome: {other:?}"),
        }
    }
}

#[tokio::test]
async fn ordinary_sdk_plugin_cannot_drain_other_native_session_owners() {
    let fixture = Fixture::new();
    let owner = fixture
        .runtime
        .sessions
        .reserve(&fixture.controller.session_id)
        .unwrap()
        .attach(fixture.controller.clone());
    let guest = Guest::new(&fixture).await;
    for idle_only in [false, true] {
        let error = guest
            .command(json!({"action":"drain", "idle_only":idle_only}))
            .await
            .unwrap_err();
        assert!(error.contains("selected process frontend"), "{error}");
        assert!(
            fixture
                .runtime
                .sessions
                .get(&fixture.controller.session_id)
                .is_some()
        );
        assert!(fixture.controller.acquire_prompt().is_ok());
    }
    assert!(matches!(
        guest.context.shutdown().await,
        mimir_runtime::Retirement::Clean
    ));
    owner.release().await.unwrap();
    fixture.runtime.shutdown().await.unwrap();
}

#[tokio::test]
async fn sdk_entry_page_is_bounded_and_close_leaves_other_owners_live() {
    let fixture = Fixture::new();
    let owner = fixture
        .runtime
        .sessions
        .reserve(&fixture.controller.session_id)
        .unwrap()
        .attach(fixture.controller.clone());
    let messages: Vec<_> = (0..512)
        .map(|index| Message::user(format!("é🦀 {index}: {}", "x".repeat(4096))))
        .collect();
    let journal = fixture
        .append(
            &messages
                .iter()
                .cloned()
                .map(SessionAppendItem::Message)
                .collect::<Vec<_>>(),
        )
        .await;
    fixture
        .controller
        .updates
        .checkpoint(SessionLeafTarget::entry(journal.last().unwrap()));
    let path = fixture
        .controller
        .memory
        .session_path(&fixture.controller.session_id);
    let before = tokio::fs::read(&path).await.unwrap();
    let guest = Guest::new(&fixture).await;
    guest
        .command(json!({"action": "open", "name": "owned", "id": fixture.controller.session_id}))
        .await
        .unwrap();
    let view = guest
        .command(json!({"action": "view", "name": "owned", "count": 1}))
        .await
        .unwrap();
    let start = &view[0]["item"]["start"];
    assert!(start.get("recovering").is_none());
    assert!(start["activity"].is_array());
    assert_eq!(start["state"]["info"]["id"], fixture.controller.session_id);
    let cut = start["root"]["cut"].clone();
    assert_eq!(cut["leaf"], json!(journal.last().unwrap()));
    let selection = json!({"cut": cut, "anchor": "latest", "max_entries": 4, "max_bytes": 20_000});
    let host = fixture.controller.host.lock().await;
    let page = tokio::time::timeout(
        std::time::Duration::from_secs(5),
        guest.command(json!({"action": "read_entries", "name": null, "selection": selection})),
    )
    .await
    .unwrap()
    .unwrap();
    drop(host);
    let ids = page["entries"]
        .as_array()
        .unwrap()
        .iter()
        .map(|entry| entry["entry"]["id"].as_str().unwrap().to_string())
        .collect::<Vec<_>>();
    assert_eq!(ids, journal[508..]);
    assert_eq!(page["older"], true);
    assert_eq!(page["newer"], false);
    assert!(page["bytes"].as_u64().unwrap() <= 20_000);
    let attachment_page = guest
        .command(json!({"action": "read_entries", "name": "owned", "selection": selection}))
        .await
        .unwrap();
    assert_eq!(attachment_page, page);
    let error = guest
        .command(json!({
            "action": "read_entries", "name": "owned",
            "selection": {"cut": cut, "anchor": "latest", "max_entries": 1, "max_bytes": 0},
        }))
        .await
        .unwrap_err();
    assert!(error.contains("1 KiB..4 MiB"), "{error}");
    let closed = guest
        .command(json!({"action": "close", "name": "owned"}))
        .await
        .unwrap();
    assert_eq!(closed, json!({"closed": "owned", "after": "closed"}));
    assert!(
        fixture
            .runtime
            .sessions
            .get(&fixture.controller.session_id)
            .is_some(),
        "closing one attachment leaves the other owner's session live"
    );
    assert_eq!(tokio::fs::read(path).await.unwrap(), before);
    guest.context.shutdown().await;
    owner.release().await.unwrap();
    fixture.close().await;
}
