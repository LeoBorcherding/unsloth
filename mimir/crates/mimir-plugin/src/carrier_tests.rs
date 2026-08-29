use std::{fs, path::Path, sync::Arc};

use mimir_runtime::{Context, DiagnosticStage as ContextDiagnosticStage};
use semver::Version;

use crate::{CarrierStage, Frontend, Package, PluginRuntime, SUPPORTED_CONTRACT};

const VALID_COMPONENT: &str = r#"
(component
  (core module $module
    (func (export "activate")))
  (core instance $instance (instantiate $module))
  (func $activate (canon lift (core func $instance "activate")))
  (export "activate" (func $activate)))
"#;

const SPINNING_ACTIVATION: &str = r#"
(component
  (core module $module
    (func $activate (export "activate")
      (loop $spin
        br $spin)))
  (core instance $instance (instantiate $module))
  (func $activate (canon lift (core func $instance "activate")))
  (export "activate" (func $activate)))
"#;

const TRAPPING_ACTIVATION: &str = r#"
(component
  (core module $module
    (func (export "activate") unreachable))
  (core instance $instance (instantiate $module))
  (func $activate (canon lift (core func $instance "activate")))
  (export "activate" (func $activate)))
"#;

const TRAPPING_INSTANTIATION: &str = r#"
(component
  (core module $module
    (func $start unreachable)
    (start $start)
    (func (export "activate")))
  (core instance $instance (instantiate $module))
  (func $activate (canon lift (core func $instance "activate")))
  (export "activate" (func $activate)))
"#;

const SPINNING_INSTANTIATION: &str = r#"
(component
  (core module $module
    (func $start
      (loop $spin
        br $spin))
    (start $start)
    (func (export "activate")))
  (core instance $instance (instantiate $module))
  (func $activate (canon lift (core func $instance "activate")))
  (export "activate" (func $activate)))
"#;

const MISSING_EXPORT_WITH_TRAPPING_START: &str = r#"
(component
  (core module $module
    (func $start unreachable)
    (start $start))
  (core instance $instance (instantiate $module)))
"#;

const OVERSIZED_INITIAL_MEMORY: &str = r#"
(component
  (core module $module
    (memory 1025)
    (func (export "activate")))
  (core instance $instance (instantiate $module))
  (func $activate (canon lift (core func $instance "activate")))
  (export "activate" (func $activate)))
"#;

const OVERSIZED_MEMORY_GROWTH: &str = r#"
(component
  (core module $module
    (memory 1)
    (func $activate (export "activate")
      i32.const 1024
      memory.grow
      drop))
  (core instance $instance (instantiate $module))
  (func $activate (canon lift (core func $instance "activate")))
  (export "activate" (func $activate)))
"#;

const IMPORTING_COMPONENT: &str = r#"
(component
  (type $host-type (func))
  (import "ambient-authority" (func $host (type $host-type)))
  (core module $module
    (func (export "activate")))
  (core instance $instance (instantiate $module))
  (func $activate (canon lift (core func $instance "activate")))
  (export "activate" (func $activate)))
"#;

fn package(root: &Path, id: &str, source: &[u8]) -> Package {
    let package_path = root.join(id);
    fs::create_dir_all(&package_path).unwrap();
    let artifact = package_path.join("plugin.wasm");
    fs::write(&artifact, source).unwrap();
    Package {
        id: id.to_owned(),
        version: Version::new(1, 0, 0),
        contract: SUPPORTED_CONTRACT.to_owned(),
        artifact,
        capabilities: Vec::new(),
        frontends: Frontend::ALL.to_vec(),
        manifest_path: package_path.join(crate::MANIFEST_FILE_NAME),
        package_path,
    }
}

fn component(source: &str) -> Vec<u8> {
    wat::parse_str(source).unwrap()
}

#[test]
fn cache_shares_only_content_fingerprinted_compiled_artifacts() {
    let temp = tempfile::tempdir().unwrap();
    let bytes = component(VALID_COMPONENT);
    let first = package(temp.path(), "com.example.first", &bytes);
    let second = package(temp.path(), "com.example.second", &bytes);
    let runtime = PluginRuntime::new().unwrap();

    let first = runtime.compile(&first).unwrap();
    let second = runtime.compile(&second).unwrap();

    assert_eq!(first.fingerprint(), second.fingerprint());
    assert_eq!(runtime.cached_artifact_count(), 1);
    assert_eq!(runtime.compilation_count(), 1);
    let first = first.instantiate().unwrap();
    let second = second.instantiate().unwrap();
    assert_eq!(runtime.live_instance_count(), 2);
    drop(first);
    assert_eq!(runtime.live_instance_count(), 1);
    drop(second);
    assert_eq!(runtime.live_instance_count(), 0);
}

#[test]
fn compilation_linking_and_instantiation_failures_are_distinct() {
    let temp = tempfile::tempdir().unwrap();
    let runtime = PluginRuntime::new().unwrap();

    let malformed = package(temp.path(), "com.example.compile", b"not wasm");
    let error = runtime.compile(&malformed).unwrap_err();
    assert_eq!(error.stage, CarrierStage::Compilation);
    assert!(
        error
            .attributed(Frontend::Headless)
            .contains("stage=compilation")
    );

    let importing = package(
        temp.path(),
        "com.example.link",
        &component(IMPORTING_COMPONENT),
    );
    let error = runtime
        .compile(&importing)
        .unwrap()
        .instantiate()
        .unwrap_err();
    assert_eq!(error.stage, CarrierStage::Linking);
    assert!(error.message.contains("ambient-authority"));

    let trapping = package(
        temp.path(),
        "com.example.instantiate",
        &component(TRAPPING_INSTANTIATION),
    );
    let error = runtime
        .compile(&trapping)
        .unwrap()
        .instantiate()
        .unwrap_err();
    assert_eq!(error.stage, CarrierStage::Instantiation);
    assert_eq!(runtime.live_instance_count(), 0);
}

#[test]
fn required_exports_are_linked_before_guest_initialization_runs() {
    let temp = tempfile::tempdir().unwrap();
    let runtime = PluginRuntime::new().unwrap();
    let missing = package(
        temp.path(),
        "com.example.missing-export",
        &component(MISSING_EXPORT_WITH_TRAPPING_START),
    );

    let error = runtime
        .compile(&missing)
        .unwrap()
        .instantiate()
        .unwrap_err();

    assert_eq!(error.stage, CarrierStage::Linking);
    assert!(error.message.contains("activate"), "{}", error.message);
    assert_eq!(runtime.live_instance_count(), 0);
}

#[test]
fn oversized_initial_memory_is_rejected_without_a_live_instance() {
    let temp = tempfile::tempdir().unwrap();
    let runtime = PluginRuntime::new().unwrap();
    let oversized = package(
        temp.path(),
        "com.example.oversized-memory",
        &component(OVERSIZED_INITIAL_MEMORY),
    );

    let error = runtime
        .compile(&oversized)
        .unwrap()
        .instantiate()
        .unwrap_err();

    assert_eq!(error.stage, CarrierStage::Instantiation);
    assert!(error.message.contains("memory"), "{}", error.message);
    assert_eq!(runtime.live_instance_count(), 0);
}

#[test]
fn nonterminating_instantiation_exhausts_its_fuel_budget() {
    let temp = tempfile::tempdir().unwrap();
    let runtime = PluginRuntime::with_activation_fuel(10_000).unwrap();
    let spinning = package(
        temp.path(),
        "com.example.spinning-start",
        &component(SPINNING_INSTANTIATION),
    );

    let error = runtime
        .compile(&spinning)
        .unwrap()
        .instantiate()
        .unwrap_err();

    assert_eq!(error.stage, CarrierStage::Instantiation);
    assert!(error.message.contains("fuel"), "{}", error.message);
    assert_eq!(runtime.live_instance_count(), 0);
}

#[tokio::test]
async fn activation_trap_is_sticky_and_does_not_disturb_a_sibling() {
    let temp = tempfile::tempdir().unwrap();
    let runtime = PluginRuntime::new().unwrap();
    let trapping = package(
        temp.path(),
        "com.example.trap",
        &component(TRAPPING_ACTIVATION),
    );
    let sibling = package(
        temp.path(),
        "com.example.sibling",
        &component(VALID_COMPONENT),
    );
    let trapping = runtime.compile(&trapping).unwrap().instantiate().unwrap();
    let sibling = runtime.compile(&sibling).unwrap().instantiate().unwrap();
    let context = Context::new();

    let failed = context.mount(Arc::new(trapping)).await.unwrap();
    let sibling = context.mount(Arc::new(sibling)).await.unwrap();

    let failure = failed.failure().await.unwrap();
    assert_eq!(failure.len(), 1);
    assert_eq!(failure[0].stage(), ContextDiagnosticStage::Activation);
    assert!(failure[0].message().contains("guest activation trapped"));
    assert!(sibling.failure().await.is_none());
    assert_eq!(runtime.live_instance_count(), 1);

    context.shutdown().await;
    assert_eq!(runtime.live_instance_count(), 0);
}

#[tokio::test]
async fn nonterminating_activation_is_budgeted_and_sibling_isolated() {
    let temp = tempfile::tempdir().unwrap();
    let runtime = PluginRuntime::with_activation_fuel(10_000).unwrap();
    let spinning = package(
        temp.path(),
        "com.example.spin",
        &component(SPINNING_ACTIVATION),
    );
    let sibling = package(
        temp.path(),
        "com.example.sibling",
        &component(VALID_COMPONENT),
    );
    let spinning = runtime.compile(&spinning).unwrap().instantiate().unwrap();
    let sibling = runtime.compile(&sibling).unwrap().instantiate().unwrap();
    let context = Context::new();

    let failed = tokio::time::timeout(
        std::time::Duration::from_secs(2),
        context.mount(Arc::new(spinning)),
    )
    .await
    .expect("fuel exhaustion must settle activation")
    .unwrap();
    let sibling = context.mount(Arc::new(sibling)).await.unwrap();

    let failure = failed.failure().await.unwrap();
    assert_eq!(failure[0].stage(), ContextDiagnosticStage::Activation);
    assert!(failure[0].message().contains("fuel"));
    assert!(sibling.failure().await.is_none());
    assert_eq!(runtime.live_instance_count(), 1);

    context.shutdown().await;
    assert_eq!(runtime.live_instance_count(), 0);
}

#[tokio::test]
async fn activation_memory_limit_is_diagnostic_and_sibling_isolated() {
    let temp = tempfile::tempdir().unwrap();
    let runtime = PluginRuntime::new().unwrap();
    let growing = package(
        temp.path(),
        "com.example.growing-memory",
        &component(OVERSIZED_MEMORY_GROWTH),
    );
    let sibling = package(
        temp.path(),
        "com.example.sibling",
        &component(VALID_COMPONENT),
    );
    let growing = runtime.compile(&growing).unwrap().instantiate().unwrap();
    let sibling = runtime.compile(&sibling).unwrap().instantiate().unwrap();
    let context = Context::new();

    let failed = context.mount(Arc::new(growing)).await.unwrap();
    let sibling = context.mount(Arc::new(sibling)).await.unwrap();

    let failure = failed.failure().await.unwrap();
    assert_eq!(failure[0].stage(), ContextDiagnosticStage::Activation);
    assert!(failure[0].message().contains("memory"));
    assert!(sibling.failure().await.is_none());
    assert_eq!(runtime.live_instance_count(), 1);

    context.shutdown().await;
    assert_eq!(runtime.live_instance_count(), 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn retirement_interrupts_an_inflight_guest_call_and_reaches_quiescence() {
    let temp = tempfile::tempdir().unwrap();
    let runtime = PluginRuntime::with_activation_fuel(u64::MAX).unwrap();
    let spinning = package(
        temp.path(),
        "com.example.cancelled",
        &component(SPINNING_ACTIVATION),
    );
    let spinning = runtime.compile(&spinning).unwrap().instantiate().unwrap();
    let context = Context::new();
    let mounting_context = context.clone();
    let mounting = tokio::spawn(async move { mounting_context.mount(Arc::new(spinning)).await });

    tokio::time::sleep(std::time::Duration::from_millis(25)).await;
    tokio::time::timeout(std::time::Duration::from_secs(2), context.shutdown())
        .await
        .expect("retirement must interrupt the guest call");
    tokio::time::timeout(std::time::Duration::from_secs(2), mounting)
        .await
        .expect("mount task must settle")
        .expect("mount task must not panic")
        .expect("mount insertion must remain valid");

    assert_eq!(runtime.live_instance_count(), 0);
}

#[tokio::test]
async fn carrier_fatal_loss_withdraws_only_that_mount_before_teardown() {
    let temp = tempfile::tempdir().unwrap();
    let runtime = PluginRuntime::new().unwrap();
    let bytes = component(VALID_COMPONENT);
    let failed_package = package(temp.path(), "com.example.failed", &bytes);
    let sibling_package = package(temp.path(), "com.example.sibling", &bytes);
    let failed = runtime
        .compile(&failed_package)
        .unwrap()
        .instantiate()
        .unwrap();
    let sibling = runtime
        .compile(&sibling_package)
        .unwrap()
        .instantiate()
        .unwrap();
    let context = Context::new();
    let failed = context.mount(Arc::new(failed)).await.unwrap();
    let sibling = context.mount(Arc::new(sibling)).await.unwrap();
    assert_eq!(runtime.live_instance_count(), 2);

    failed.carrier_failed("store became unusable").await;

    let failure = failed.failure().await.unwrap();
    assert_eq!(failure[0].stage(), ContextDiagnosticStage::Carrier);
    assert!(sibling.failure().await.is_none());
    assert_eq!(runtime.live_instance_count(), 1);

    context.shutdown().await;
    assert_eq!(runtime.live_instance_count(), 0);
}
