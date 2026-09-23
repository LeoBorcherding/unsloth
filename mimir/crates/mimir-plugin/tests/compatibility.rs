//! Current-major directional linking and structural compatibility checks.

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
        configuration_schema: None,
        manifest_path: package_path.join("mimir-plugin.toml"),
        package_path,
        metadata: mimir_plugin::PackageMetadata::default(),
        services: mimir_plugin::PackageServices::default(),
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

#[tokio::test]
async fn historical_wrong_major_is_structurally_valid_on_current_major() {
    // This immutable artifact was negative against 1.x. Its minimal 2.0 resource
    // import and lifecycle now match; its historical filename is not a policy.
    // It was authored only for linking rejection, so its no-op core function
    // does not drop the borrowed context handle. Linking must succeed, but the
    // runtime still rejects that invalid execution; do not repair frozen bytes.
    let bytes = fixture("wrong-major");
    let digest = Sha256::digest(&bytes)
        .iter()
        .fold(String::with_capacity(64), |mut hex, byte| {
            use std::fmt::Write as _;
            write!(hex, "{byte:02x}").unwrap();
            hex
        });
    assert_eq!(
        digest,
        "408c7b8c889b7566772a10e5c882b1c72c7fb8bfbdb394a1952f005c3be60cac"
    );
    activate(
        &bytes,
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
