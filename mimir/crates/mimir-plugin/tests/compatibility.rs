use mimir_plugin::{
    CarrierStage, FoundationHost, Frontend, HumanCommandInvocation, HumanCommandRegistration,
    HumanCommandsService, Package, PluginRuntime,
};
use mimir_runtime::{ActivationScope, Component, ComponentResult, ComponentSpec, Context};
use sha2::{Digest, Sha256};
use std::sync::{Arc, Mutex};

const FIXTURES: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/testdata/compatibility/artifacts"
);

fn fixture(name: &str) -> Vec<u8> {
    std::fs::read(format!("{FIXTURES}/{name}.wasm")).unwrap()
}

fn package(root: &std::path::Path, id: &str, bytes: &[u8]) -> Package {
    let package_path = root.join(id);
    std::fs::create_dir_all(&package_path).unwrap();
    let artifact = package_path.join("plugin.wasm");
    std::fs::write(&artifact, bytes).unwrap();
    Package {
        lifetime: mimir_plugin::PluginLifetime::Session,
        id: id.into(),
        version: semver::Version::new(1, 0, 0),
        artifact,
        frontends: vec![Frontend::Headless],
        configuration: None,
        manifest_path: package_path.join("mimir-plugin.toml"),
        package_path,
    }
}

async fn foundation(context: &Context, root: &std::path::Path) {
    context
        .mount(Arc::new(FoundationHost::new(
            root.join("state"),
            Frontend::Headless,
            "compatibility",
            root,
            mimir_tools::prompt_context::PromptContextRegistry::new(),
        )))
        .await
        .unwrap();
}

#[test]
fn frozen_artifact_hashes_do_not_drift() {
    for (name, expected) in [
        (
            "activation-only",
            "423d25df56749e025c099f37999c1a5fb0d680426aa23e8a22bb59ec4107f08e",
        ),
        (
            "commands-only",
            "9c5500a49844d18f318c23db1e177c3c11b3b0ad5447bd530f2fbcac689fc86f",
        ),
    ] {
        let actual = Sha256::digest(fixture(name)).iter().fold(
            String::with_capacity(64),
            |mut hex, byte| {
                use std::fmt::Write as _;
                write!(hex, "{byte:02x}").unwrap();
                hex
            },
        );
        assert_eq!(actual, expected);
    }
}

#[tokio::test]
async fn frozen_activation_only_guest_activates_on_compatible_patch_line() {
    let temp = tempfile::tempdir().unwrap();
    let runtime = PluginRuntime::new(None).unwrap();
    let guest = Arc::new(
        runtime
            .compile(&package(
                temp.path(),
                "example.frozen.activation",
                &fixture("activation-only"),
            ))
            .unwrap()
            .instantiate()
            .unwrap(),
    );
    let context = Context::new();
    foundation(&context, temp.path()).await;
    let mount = context.mount(guest).await.unwrap();
    assert!(
        mount.failure().await.is_none(),
        "{:?}",
        mount.failure().await
    );
    context.shutdown().await;
}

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
async fn frozen_commands_guest_activates_and_dispatches_across_minor_and_patch_lines() {
    let temp = tempfile::tempdir().unwrap();
    let runtime = PluginRuntime::new(None).unwrap();
    let guest = Arc::new(
        runtime
            .compile(&package(
                temp.path(),
                "example.frozen.commands",
                &fixture("commands-only"),
            ))
            .unwrap()
            .instantiate()
            .unwrap(),
    );
    let registered = Arc::new(Mutex::new(None));
    let captured = Arc::clone(&registered);
    let service =
        HumanCommandsService::new(move |_, _, callback, descriptor, _, guest, gate, _| {
            assert_eq!(descriptor.name, "frozen");
            *captured.lock().unwrap() = Some((callback, guest, gate));
            Ok(HumanCommandRegistration::new(1, || async { Ok(()) }))
        });
    let context = Context::new();
    foundation(&context, temp.path()).await;
    context.mount(Arc::new(Commands(service))).await.unwrap();
    let mount = context.mount(guest).await.unwrap();
    assert!(
        mount.failure().await.is_none(),
        "{:?}",
        mount.failure().await
    );
    let (callback, guest, gate) = registered.lock().unwrap().clone().unwrap();
    let _use = gate.acquire().unwrap();
    let outcome = guest
        .execute_accepted_command(
            callback,
            1,
            "frozen".into(),
            "compat".into(),
            HumanCommandInvocation {
                id: "compatibility-command".into(),
                session_id: Some("compatibility-session".into()),
                deadline: None,
            },
        )
        .await
        .unwrap();
    assert!(
        matches!(outcome, mimir_plugin::human_command_handler::Outcome::Display(value) if value == "frozen:compat")
    );
    context.shutdown().await;
}

#[test]
fn incompatible_frozen_contracts_fail_during_preinitialization_linking() {
    let temp = tempfile::tempdir().unwrap();
    let runtime = PluginRuntime::new(None).unwrap();
    for (name, expected) in [
        ("wrong-major", "supported compatible line"),
        ("missing-lifecycle", "missing export"),
        ("unsupported-callback", "unsupported Mimir callback"),
        ("changed-callback-signature", "invalid export `get-handler`"),
        ("resource-identity", "invalid export `get-handler`"),
    ] {
        let error = runtime
            .compile(&package(
                temp.path(),
                &format!("example.frozen.{}", name.replace('-', ".")),
                &fixture(name),
            ))
            .unwrap_err();
        assert_eq!(error.stage, CarrierStage::Linking, "{name}: {error}");
        assert!(error.message.contains(expected), "{name}: {error}");
    }
}
