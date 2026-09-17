//! Frozen old-ABI evidence and current-major directional linking checks.

use mimir_plugin::{CarrierStage, FoundationHost, Frontend, Package, PluginRuntime};
use mimir_runtime::Context;
use sha2::{Digest, Sha256};
use std::sync::Arc;

const FIXTURES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/testdata/compatibility");

fn fixture(name: &str) -> Vec<u8> {
    std::fs::read(format!("{FIXTURES}/artifacts/{name}.wasm")).unwrap()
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

async fn activate(bytes: &[u8], expected_failure: Option<&str>) {
    let temp = tempfile::tempdir().unwrap();
    let runtime = PluginRuntime::new(None).unwrap();
    let guest = Arc::new(
        runtime
            .compile(&package(temp.path(), "example.compatibility", bytes))
            .unwrap()
            .instantiate()
            .unwrap(),
    );
    let context = Context::new();
    context
        .mount(Arc::new(FoundationHost::new(
            temp.path().join("state"),
            Frontend::Headless,
            "compatibility",
            temp.path(),
            mimir_tools::prompt_context::PromptContextRegistry::new(),
        )))
        .await
        .unwrap();
    let mount = context.mount(guest).await.unwrap();
    let failure = mount.failure().await;
    if let Some(expected) = expected_failure {
        let diagnostics = failure.expect("historical invalid guest must fail activation");
        assert!(
            diagnostics
                .iter()
                .any(|diagnostic| diagnostic.message().contains(expected)),
            "{diagnostics:?}"
        );
    } else {
        assert!(failure.is_none(), "{failure:?}");
    }
    context.shutdown().await;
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
        (
            "changed-callback-signature",
            "78823cc70d041228cc33993bc01adf77074e449aa413dfef3198b19236376162",
        ),
        (
            "missing-lifecycle",
            "f5bab4a8713695eabbcd2ce300ffec0cf7783ba40addfee27aab0e9107a09a26",
        ),
        (
            "resource-identity",
            "de35ae5349eba3973ea01b4d6799ae39249c84d32523aa15aceca266e218641a",
        ),
        (
            "unsupported-callback",
            "69a8a7ec3836250af4d66b4a7ea3c9f149e76e75f346f90857635d54e80818f3",
        ),
        (
            "wrong-major",
            "408c7b8c889b7566772a10e5c882b1c72c7fb8bfbdb394a1952f005c3be60cac",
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
        assert_eq!(actual, expected, "{name}");
    }
}

#[test]
fn frozen_commands_guest_and_its_retired_commands_major_are_rejected() {
    let temp = tempfile::tempdir().unwrap();
    let runtime = PluginRuntime::new(None).unwrap();
    let bytes = fixture("commands-only");
    assert!(
        bytes
            .windows(b"mimir:commands/command-handlers@1.1.0".len())
            .any(|window| window == b"mimir:commands/command-handlers@1.1.0"),
        "frozen command fixture must retain its historical command contract"
    );
    let error = runtime
        .compile(&package(temp.path(), "commands-only", &bytes))
        .unwrap_err();
    assert_eq!(error.stage, CarrierStage::Linking, "{error}");
    assert!(
        error.message.contains("unsupported Component import"),
        "{error}"
    );

    // Isolate the command import from the fixture's independently retired Plugin
    // Core import so the commands-major rejection remains explicit.
    let old_commands = wat::parse_str(
        r#"(component
            (type $service (instance))
            (import "mimir:commands/command-handlers@1.1.0"
                (instance (type $service))))"#,
    )
    .unwrap();
    let error = runtime
        .compile(&package(temp.path(), "commands-major", &old_commands))
        .unwrap_err();
    assert_eq!(error.stage, CarrierStage::Linking, "{error}");
    assert!(
        error
            .message
            .contains("mimir:commands/command-handlers@1.1.0"),
        "{error}"
    );
    assert!(
        error
            .message
            .contains("supported compatible line: mimir:commands/command-handlers@3.0.0"),
        "{error}"
    );
    assert_eq!(runtime.live_instance_count(), 0);
}

#[test]
fn other_frozen_old_major_guests_are_rejected_without_adapters() {
    let temp = tempfile::tempdir().unwrap();
    let runtime = PluginRuntime::new(None).unwrap();
    for name in [
        "activation-only",
        "missing-lifecycle",
        "changed-callback-signature",
        "resource-identity",
        "unsupported-callback",
    ] {
        let error = runtime
            .compile(&package(temp.path(), name, &fixture(name)))
            .unwrap_err();
        assert_eq!(error.stage, CarrierStage::Linking, "{name}: {error}");
        assert!(
            error.message.contains("unsupported Component import"),
            "{name}: {error}"
        );
        assert!(
            error.message.contains("supported compatible line:"),
            "{name}: {error}"
        );
        assert_eq!(runtime.live_instance_count(), 0);
    }
}

#[tokio::test]
async fn historical_wrong_major_is_structurally_valid_on_current_major() {
    // This immutable artifact was negative against 1.x. Its minimal 2.0 resource
    // import and lifecycle now match; its historical filename is not a policy.
    // It was authored only for linking rejection, so its no-op core function
    // does not drop the borrowed context handle. Linking must succeed, but the
    // runtime still rejects that invalid execution; do not repair frozen bytes.
    activate(
        &fixture("wrong-major"),
        Some("borrow handles still remain at the end of the call"),
    )
    .await;
}

#[tokio::test]
async fn current_major_lifecycle_callbacks_link_and_activate_across_patch_and_minor() {
    let source = include_str!("../src/carrier_tests/testdata/valid_component.wat");
    for version in ["2.0.1", "2.1.0"] {
        // Change only the guest export: the import remains the host's 2.0.0.
        let source = source.replace("lifecycle@2.0.0", &format!("lifecycle@{version}"));
        activate(&wat::parse_str(source).unwrap(), None).await;
    }
}

#[test]
fn current_major_structural_failures_reject_before_initialization() {
    let temp = tempfile::tempdir().unwrap();
    let runtime = PluginRuntime::new(None).unwrap();
    for (name, expected) in [
        ("missing-lifecycle", "missing export"),
        ("unsupported-callback", "unsupported Mimir callback"),
        ("changed-callback-signature", "invalid export `get-handler`"),
        ("resource-identity", "invalid export `get-handler`"),
    ] {
        // Assemble test-only current identities from the historical minimal WAT;
        // never rewrite frozen sources or bytes. Preserve the trap and nominal
        // resource mismatch so a version rejection cannot mask type validation.
        let source =
            std::fs::read_to_string(format!("{FIXTURES}/source/negative/{name}.wat")).unwrap();
        let source = if name == "unsupported-callback" {
            source.replace("human-command-handler@2.0.0", "human-command-handler@4.0.0")
        } else {
            source
        };
        let source = source
            .replace("@1.0.1", "@2.0.1")
            .replace("@1.1.0", "@2.1.0")
            .replace("@1.0.0", "@2.0.0");
        let source = source.replace(
            "mimir:commands/human-command-handler@2.1.0",
            "mimir:commands/human-command-handler@3.1.0",
        );
        let error = runtime
            .compile(&package(
                temp.path(),
                name,
                &wat::parse_str(source).unwrap(),
            ))
            .unwrap_err();
        assert_eq!(error.stage, CarrierStage::Linking, "{name}: {error}");
        assert!(error.message.contains(expected), "{name}: {error}");
        assert_eq!(runtime.live_instance_count(), 0);
    }
}
