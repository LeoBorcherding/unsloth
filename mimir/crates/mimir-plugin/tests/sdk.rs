use mimir_plugin::{
    FoundationHost, Frontend, HumanCommandRegistration, HumanCommandsService, Package,
    PluginRuntime,
};
use mimir_runtime::{ActivationScope, Component, ComponentResult, ComponentSpec, Context};
use std::sync::{Arc, Mutex};
struct Commands(HumanCommandsService);
#[async_trait::async_trait]
impl Component for Commands {
    fn spec(&self) -> ComponentSpec {
        ComponentSpec::new().provide(mimir_plugin::HUMAN_COMMANDS_SERVICE)
    }
    async fn activate(&self, scope: ActivationScope) -> ComponentResult {
        scope
            .provide(mimir_plugin::HUMAN_COMMANDS_SERVICE, self.0.clone())
            .await?;
        Ok(())
    }
}
#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "one real activation exercises callback concurrency and the lifetime of owned work through retirement"
)]
async fn sdk_services_share_state_and_recover_owned_work() {
    let temp = tempfile::tempdir().unwrap();
    let artifact = temp.path().join("plugin.wasm");
    std::fs::write(&artifact, include_bytes!("../src/sdk_lifecycle_guest.wasm")).unwrap();
    let package = Package {
        id: "example.services".into(),
        version: semver::Version::new(1, 0, 0),
        artifact,
        frontends: vec![Frontend::Headless],
        configuration: None,
        package_path: temp.path().into(),
        manifest_path: temp.path().join("plugin.json"),
    };
    let runtime = PluginRuntime::new().unwrap();
    let guest = Arc::new(runtime.compile(&package).unwrap().instantiate().unwrap());
    let commands = Arc::new(Mutex::new(Vec::new()));
    let registered = commands.clone();
    let service = HumanCommandsService::new(move |_, _, handler, descriptor, _, guest, _, _| {
        let mut commands = registered.lock().unwrap();
        let generation = commands.len() as u64 + 1;
        commands.push((descriptor.name, handler, guest));
        Ok(HumanCommandRegistration::new(generation, || async {
            Ok(())
        }))
    });
    let context = Context::new();
    context
        .mount(Arc::new(FoundationHost::new(
            temp.path().join("state"),
            Frontend::Headless,
            "sdk-smoke",
            temp.path(),
            mimir_tools::prompt_context::PromptContextRegistry::new(),
        )))
        .await
        .unwrap();
    context.mount(Arc::new(Commands(service))).await.unwrap();
    let mount = tokio::time::timeout(
        std::time::Duration::from_secs(10),
        context.mount(guest.clone()),
    )
    .await
    .unwrap()
    .unwrap();
    assert!(
        mount.failure().await.is_none(),
        "{:?}",
        mount.failure().await
    );
    let mounted = mimir_plugin::MountedPlugin::new("example.services".into(), mount, &guest).await;
    let commands = commands.lock().unwrap().clone();
    assert_eq!(commands.len(), 5);
    let command = |name: &'static str, tail: &'static str| {
        let (_, callback, guest) = commands.iter().find(|(n, _, _)| n == name).unwrap().clone();
        async move {
            guest
                .execute_accepted_command(
                    callback,
                    name.into(),
                    tail.into(),
                    Some(tokio::time::Instant::now() + std::time::Duration::from_secs(2)),
                )
                .await
        }
    };
    assert!(
        matches!(command("wait", "").await.unwrap(), mimir_plugin::human_command_handler::Outcome::Display(value) if value == "1")
    );
    command("start", "normal").await.unwrap();
    command("wait", "").await.unwrap();
    assert!(
        matches!(command("status", "").await.unwrap(), mimir_plugin::human_command_handler::Outcome::Display(value) if value == "2")
    );
    command("start", "pending").await.unwrap();
    let wait = tokio::spawn(command("wait", ""));
    command("status", "").await.unwrap();
    let stopped = command("stop", "").await;
    stopped.unwrap();
    assert!(mounted.mount().failure().await.is_none());
    assert!(wait.await.unwrap().is_err());
    let mut activity = runtime.service_activity();
    tokio::time::timeout(
        std::time::Duration::from_secs(2),
        activity.wait_for(|count| *count == 0),
    )
    .await
    .unwrap()
    .unwrap();
    command("start", "pending").await.unwrap();
    let waiting = tokio::spawn(command("wait", ""));
    command("status", "").await.unwrap();
    waiting.abort();
    let _ = waiting.await;
    assert_eq!(
        *runtime.service_activity().borrow(),
        1,
        "cancelling a wait leaves the service running"
    );
    command("drop", "").await.unwrap();
    tokio::time::timeout(
        std::time::Duration::from_secs(2),
        activity.wait_for(|count| *count == 0),
    )
    .await
    .unwrap()
    .unwrap();
    command("start", "pending").await.unwrap();
    assert_eq!(*runtime.service_activity().borrow(), 1);
    tokio::time::timeout(std::time::Duration::from_secs(5), context.shutdown())
        .await
        .unwrap();
    assert_eq!(runtime.live_instance_count(), 0);
    assert_eq!(*runtime.service_activity().borrow(), 0);
}
