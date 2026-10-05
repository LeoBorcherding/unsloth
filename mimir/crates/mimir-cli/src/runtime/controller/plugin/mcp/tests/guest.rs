//! A real SDK guest starts admission; retirement must own the unfinished rollback.
use super::*;
use mimir_plugin::{
    FoundationHost, Frontend, HumanCommandRegistration, HumanCommandsService, Package,
    PluginRuntime,
};
use mimir_runtime::{ActivationScope, Component, ComponentResult, ComponentSpec, Context};
use tokio::sync::Notify;

#[derive(Default)]
pub(super) struct Cleanup {
    pub(super) started: Notify,
    pub(super) release: Notify,
    pub(super) fail: bool,
}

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

pub(super) async fn retirement_joins_pending_admission(runtime: RuntimeHost, id: &str) {
    for fail in [false, true] {
        pending(runtime.clone(), id, fail).await;
    }
}

async fn pending(runtime: RuntimeHost, id: &str, fail: bool) {
    let cleanup = Arc::new(Cleanup {
        fail,
        ..Default::default()
    });
    let fixture = HttpFixture::with_cleanup(Some(cleanup.clone())).await;
    let hung = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let hung_url = format!("http://{}/mcp", hung.local_addr().unwrap());
    let started = Arc::new(Notify::new());
    let peer_started = started.clone();
    let peer = tokio::spawn(async move {
        let (mut socket, _) = mimir_test_support::accept_request(&hung).await;
        peer_started.notify_one();
        let mut bytes = [0; 4096];
        while socket.read(&mut bytes).await.unwrap_or(0) != 0 {}
    });
    let temp = tempfile::tempdir().unwrap();
    let package = package(temp.path());
    let engine = PluginRuntime::new(None).unwrap();
    let guest = Arc::new(engine.compile(&package).unwrap().instantiate().unwrap());
    let command = Arc::new(Mutex::new(None));
    let registered = command.clone();
    let service = HumanCommandsService::new(move |_, _, handler, _, _, guest, _, _| {
        *registered.lock().unwrap() = Some((handler, guest));
        Ok(HumanCommandRegistration::new(1, || async { Ok(()) }))
    });
    let context = Context::new();
    context
        .mount(Arc::new(FoundationHost::new(
            temp.path().join("state"),
            Frontend::Headless,
            "session-mcp",
            temp.path(),
            mimir_tools::prompt_context::PromptContextRegistry::new(),
        )))
        .await
        .unwrap();
    context
        .mount(Arc::new(Services(service, runtime.clone())))
        .await
        .unwrap();
    let mount = context.mount(guest.clone()).await.unwrap();
    assert!(
        mount.failure().await.is_none(),
        "{:?}",
        mount.failure().await
    );
    let mounted = std::sync::Arc::new(mount);
    guest.bind_mount(&mounted);
    let (callback, handler) = command.lock().unwrap().take().unwrap();
    assert_normal_admission(&handler, callback, id).await;

    let tail = json!({"id":id, "servers":[declaration("staged-guest", &fixture.url), declaration("pending-guest", &hung_url)]}).to_string();
    let call = tokio::spawn(async move {
        handler
            .execute_accepted_command(
                callback,
                1,
                "session-mcp".into(),
                tail,
                mimir_plugin::HumanCommandInvocation {
                    id: "pending-mcp-command".into(),
                    session_id: Some("owner".into()),
                    deadline: None,
                },
            )
            .await
    });
    tokio::time::timeout(Duration::from_secs(5), started.notified())
        .await
        .unwrap();
    let retirement = retire_pending(&mounted, &cleanup).await;
    tokio::time::timeout(Duration::from_secs(5), peer)
        .await
        .unwrap()
        .unwrap();
    assert!(call.await.unwrap().is_err());
    assert_eq!(
        fixture
            .headers
            .lock()
            .unwrap()
            .iter()
            .filter(|h| h.starts_with("DELETE "))
            .count(),
        1
    );
    let controller = &runtime.sessions.get(id).unwrap().controller;
    assert!(!controller.mcp.configured_names().contains("staged-guest"));
    assert!(!controller.mcp.configured_names().contains("pending-guest"));
    let diagnostics = format!("{retirement:?}");
    let failed = retirement != mimir_runtime::Retirement::Clean;
    assert_eq!(
        (failed, diagnostics.contains("cleanup did not settle")),
        (fail, fail),
        "{diagnostics}"
    );
    assert_redacted(&diagnostics, &fixture.url);
    context.shutdown().await;
}

fn package(directory: &std::path::Path) -> Package {
    let artifact = directory.join("guest.wasm");
    std::fs::write(&artifact, mimir_test_support::guest("session_mcp")).unwrap();
    Package {
        lifetime: mimir_plugin::PluginLifetime::Session,
        id: "example.session-mcp".into(),
        version: "0.0.0".parse().unwrap(),
        artifact,
        frontends: vec![Frontend::Headless],
        configuration: None,
        configuration_schema: None,
        package_path: directory.into(),
        manifest_path: directory.join("plugin.toml"),
        metadata: mimir_plugin::PackageMetadata::default(),
        services: mimir_plugin::PackageServices::default(),
    }
}

fn declaration(name: &str, url: &str) -> Value {
    json!({"name":name,"transport":{"http":{"url":url,"headers":[["X-Api-Key",SECRET]]}}})
}

async fn assert_normal_admission(
    handler: &mimir_plugin::GuestInterceptor,
    callback: mimir_plugin::GuestHumanCommandCallback,
    id: &str,
) {
    let normal = HttpFixture::start().await;
    let result = handler
        .execute_accepted_command(
            callback,
            1,
            "session-mcp".into(),
            json!({"id":id,"servers":[declaration("normal-guest", &normal.url)]}).to_string(),
            mimir_plugin::HumanCommandInvocation {
                id: "normal-mcp-command".into(),
                session_id: Some("owner".into()),
                deadline: None,
            },
        )
        .await
        .unwrap();
    assert!(
        matches!(result, mimir_plugin::human_command_handler::Outcome::Display(value) if value == "closed")
    );
    assert_eq!(
        normal
            .headers
            .lock()
            .unwrap()
            .iter()
            .filter(|h| h.starts_with("DELETE "))
            .count(),
        1
    );
}

async fn retire_pending(
    mount: &Arc<mimir_runtime::MountHandle>,
    cleanup: &Cleanup,
) -> mimir_runtime::Retirement {
    let retiring = mount.clone();
    let mut retirement = tokio::spawn(async move { retiring.retire().await });
    tokio::time::timeout(Duration::from_secs(5), cleanup.started.notified())
        .await
        .unwrap();
    assert!(
        tokio::time::timeout(Duration::from_millis(200), &mut retirement)
            .await
            .is_err(),
        "guest retirement settled before pending MCP admission rollback DELETE"
    );
    cleanup.release.notify_one();
    tokio::time::timeout(Duration::from_secs(5), retirement)
        .await
        .unwrap()
        .unwrap()
}
