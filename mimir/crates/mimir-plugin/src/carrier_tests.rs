use std::{
    fs,
    path::Path,
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
};

use async_trait::async_trait;
use mimir_runtime::{
    ActivationScope, Component, ComponentResult, ComponentSpec, Context,
    DiagnosticStage as ContextDiagnosticStage,
};
use semver::Version;

use crate::{
    CarrierStage, Frontend, GuestObservation, GuestObservationSource, Package, PluginRuntime,
    SESSION_OBSERVATION_CAPABILITY, SESSION_OBSERVATION_SERVICE, SUPPORTED_CONTRACT,
    SessionObservationRegistration, SessionObservationService,
};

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

const OPERATION_CONTEXT_COMPONENT: &str = r#"
(component
  (type $operation-context-type
    (instance
      (type $is-cancelled-type (func (result bool)))
      (export "is-cancelled" (func (type $is-cancelled-type)))))
  (import "mimir:plugin/operation-context@0.1.0"
    (instance $operation-context (type $operation-context-type)))
  (alias export $operation-context "is-cancelled" (func $is-cancelled))
  (core func $is-cancelled-lowered (canon lower (func $is-cancelled)))
  (core module $module
    (import "host" "is-cancelled" (func $is-cancelled (result i32)))
    (func (export "activate")
      call $is-cancelled
      drop))
  (core instance $host
    (export "is-cancelled" (func $is-cancelled-lowered)))
  (core instance $instance
    (instantiate $module
      (with "host" (instance $host))))
  (func $activate (canon lift (core func $instance "activate")))
  (export "activate" (func $activate)))
"#;
const INITIALIZER_OPERATION_CONTEXT_COMPONENT: &str = r#"
(component
  (type $operation-context-type
    (instance
      (type $is-cancelled-type (func (result bool)))
      (export "is-cancelled" (func (type $is-cancelled-type)))))
  (import "mimir:plugin/operation-context@0.1.0"
    (instance $operation-context (type $operation-context-type)))
  (alias export $operation-context "is-cancelled" (func $is-cancelled))
  (core func $is-cancelled-lowered (canon lower (func $is-cancelled)))
  (core module $module
    (import "host" "is-cancelled" (func $is-cancelled (result i32)))
    (func $start
      call $is-cancelled
      drop)
    (start $start)
    (func (export "activate")))
  (core instance $host
    (export "is-cancelled" (func $is-cancelled-lowered)))
  (core instance $instance
    (instantiate $module
      (with "host" (instance $host))))
  (func $activate (canon lift (core func $instance "activate")))
  (export "activate" (func $activate)))
"#;

const PROMPT_CONTEXT_COMPONENT: &str = include_str!("prompt_context_guest.wat");

struct ObservationAttachment(SessionObservationService);

#[async_trait]
impl Component for ObservationAttachment {
    fn spec(&self) -> ComponentSpec {
        ComponentSpec::new().provide(SESSION_OBSERVATION_SERVICE)
    }

    async fn activate(&self, scope: ActivationScope) -> ComponentResult {
        scope
            .provide(SESSION_OBSERVATION_SERVICE, self.0.clone())
            .await?;
        Ok(())
    }
}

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
    let end = source
        .rfind(')')
        .expect("component fixture should have a closing delimiter");
    let mut source = source.to_string();
    source.insert_str(
        end,
        r#"
  (core module $observation-module (func (export "observe")))
  (core instance $observation-instance (instantiate $observation-module))
  (func $observe (canon lift (core func $observation-instance "observe")))
  (export "observe" (func $observe))
"#,
    );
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
async fn foundation_import_requires_manifest_declaration_and_host_scope() {
    let temp = tempfile::tempdir().unwrap();
    let runtime = PluginRuntime::new().unwrap();
    let bytes = component(OPERATION_CONTEXT_COMPONENT);

    let undeclared = package(temp.path(), "com.example.undeclared", &bytes);
    let error = runtime
        .compile(&undeclared)
        .unwrap()
        .instantiate()
        .unwrap_err();
    assert_eq!(error.stage, CarrierStage::Linking);
    assert!(
        error.message.contains("operation-context"),
        "{}",
        error.message
    );

    let mut declared = package(temp.path(), "com.example.declared", &bytes);
    declared.capabilities = vec![crate::OPERATION_CONTEXT_CAPABILITY.to_string()];
    let guest = runtime.compile(&declared).unwrap().instantiate().unwrap();
    let context = Context::new();
    let storage_root = temp.path().join("storage");
    let foundation = crate::FoundationHost::new(
        storage_root.clone(),
        Frontend::Headless,
        "session-secret",
        "/private/workspace",
        mimir_tools::prompt_context::PromptContextRegistry::new(),
    );
    let foundation_mount = context.mount(Arc::new(foundation)).await.unwrap();
    let mount = context.mount(Arc::new(guest)).await.unwrap();
    assert!(mount.failure().await.is_none());
    assert_eq!(runtime.live_instance_count(), 1);

    foundation_mount.retire().await;
    assert_eq!(runtime.live_instance_count(), 0);
    context
        .mount(Arc::new(crate::FoundationHost::new(
            storage_root,
            Frontend::Headless,
            "session-secret",
            "/private/workspace",
            mimir_tools::prompt_context::PromptContextRegistry::new(),
        )))
        .await
        .unwrap();
    assert!(mount.failure().await.is_none());
    assert_eq!(runtime.live_instance_count(), 1);

    context.shutdown().await;
    assert_eq!(runtime.live_instance_count(), 0);
}

#[tokio::test]
async fn foundation_imports_are_scoped_before_guest_initializers_run() {
    let temp = tempfile::tempdir().unwrap();
    let runtime = PluginRuntime::new().unwrap();
    let mut package = package(
        temp.path(),
        "com.example.initializer",
        &component(INITIALIZER_OPERATION_CONTEXT_COMPONENT),
    );
    package.capabilities = vec![crate::OPERATION_CONTEXT_CAPABILITY.to_string()];
    let guest = runtime.compile(&package).unwrap().instantiate().unwrap();
    assert_eq!(runtime.live_instance_count(), 0);

    let context = Context::new();
    context
        .mount(Arc::new(crate::FoundationHost::new(
            temp.path().join("storage"),
            Frontend::Headless,
            "session-secret",
            "/private/workspace",
            mimir_tools::prompt_context::PromptContextRegistry::new(),
        )))
        .await
        .unwrap();
    let mount = context.mount(Arc::new(guest)).await.unwrap();
    assert!(mount.failure().await.is_none());
    assert_eq!(runtime.live_instance_count(), 1);

    context.shutdown().await;
    assert_eq!(runtime.live_instance_count(), 0);
}

#[tokio::test]
async fn prompt_context_wit_adapter_matches_native_registry_semantics() {
    use mimir_tools::prompt_context::{
        PromptContextRegistry, PromptLayer, PromptOwner, PromptSectionSpec, PromptStability,
        SkillDescriptor,
    };

    let temp = tempfile::tempdir().unwrap();
    let runtime = PluginRuntime::new().unwrap();
    let mut package = package(
        temp.path(),
        "com.example.prompt-context",
        &component(PROMPT_CONTEXT_COMPONENT),
    );
    package.capabilities = vec![crate::PROMPT_CONTEXT_CAPABILITY.to_string()];
    let guest = runtime.compile(&package).unwrap().instantiate().unwrap();

    let registry = PromptContextRegistry::new();
    let context = Context::new();
    context
        .mount(Arc::new(crate::FoundationHost::new(
            temp.path().join("storage"),
            Frontend::Headless,
            "session-secret",
            "/private/workspace",
            registry.clone(),
        )))
        .await
        .unwrap();
    let mount = context.mount(Arc::new(guest)).await.unwrap();
    assert!(mount.failure().await.is_none());

    let native = PromptContextRegistry::new();
    let owner = PromptOwner::guest(package.id.clone(), "native-parity");
    let original = native
        .add_section(
            owner.clone(),
            PromptSectionSpec {
                local_name: "rules".to_string(),
                content: "guest rules".to_string(),
                stability: PromptStability::RequestLocal,
                layer: PromptLayer::Plugin,
                order: 7,
            },
        )
        .unwrap();
    native
        .replace_section(
            owner.clone(),
            original.generation(),
            PromptSectionSpec {
                local_name: "rules".to_string(),
                content: "guest rules replaced".to_string(),
                stability: PromptStability::RequestLocal,
                layer: PromptLayer::Plugin,
                order: 7,
            },
        )
        .unwrap();
    let temporary = native
        .add_section(
            owner.clone(),
            PromptSectionSpec {
                local_name: "temporary".to_string(),
                content: "drop me".to_string(),
                stability: PromptStability::Stable,
                layer: PromptLayer::Plugin,
                order: 99,
            },
        )
        .unwrap();
    native.withdraw(&temporary).unwrap();
    let skill = native
        .add_skill(
            owner.clone(),
            SkillDescriptor {
                local_name: "deploy".to_string(),
                description: "guest deploy".to_string(),
                source_path: None,
                bundled: false,
                layer: PromptLayer::Plugin,
                order: 9,
            },
            Arc::new(|_| Ok("guest body".to_string())),
        )
        .unwrap();
    native
        .replace_skill(
            owner,
            skill.generation(),
            SkillDescriptor {
                local_name: "deploy".to_string(),
                description: "guest deploy replaced".to_string(),
                source_path: None,
                bundled: false,
                layer: PromptLayer::Plugin,
                order: 9,
            },
            Arc::new(|_| Ok("new guest body".to_string())),
        )
        .unwrap();

    let actual = registry.snapshot();
    let expected = native.snapshot();
    let actual_section = actual
        .sections(PromptStability::RequestLocal)
        .next()
        .unwrap();
    let expected_section = expected
        .sections(PromptStability::RequestLocal)
        .next()
        .unwrap();
    assert_eq!(actual_section.name(), expected_section.name());
    assert_eq!(actual_section.content(), expected_section.content());

    assert_eq!(
        actual_section.owner().guest_qualifier(),
        Some(package.id.as_str())
    );
    assert_ne!(actual_section.owner().id(), package.id);
    assert!(
        actual_section
            .owner()
            .id()
            .contains(&mount.id().to_string())
    );
    assert!(actual_section.owner().id().ends_with(":1"));
    assert_eq!(actual_section.generation(), expected_section.generation());
    assert!(actual.sections(PromptStability::Stable).next().is_none());

    let actual_skill = actual.skills().next().unwrap();
    let expected_skill = expected.skills().next().unwrap();
    assert_eq!(actual_skill.name(), expected_skill.name());
    assert_eq!(actual_skill.description(), expected_skill.description());

    assert_eq!(
        actual_skill.source_label(),
        "plugin://com.example.prompt-context:deploy"
    );
    assert_eq!(actual_skill.generation(), expected_skill.generation());
    assert_eq!(
        actual_skill.load_body().unwrap(),
        expected_skill.load_body().unwrap()
    );
    assert_eq!(actual.cache_identity(), expected.cache_identity());

    context.shutdown().await;
    let cleaned = registry.snapshot();
    assert!(
        cleaned
            .sections(PromptStability::RequestLocal)
            .next()
            .is_none()
    );
    assert!(cleaned.skills().next().is_none());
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
async fn activation_deadline_is_enforced_and_attributed_as_activation_failure() {
    let temp = tempfile::tempdir().unwrap();
    let runtime =
        PluginRuntime::with_activation_timeout(std::time::Duration::from_millis(20)).unwrap();
    let spinning = package(
        temp.path(),
        "com.example.deadline",
        &component(SPINNING_ACTIVATION),
    );
    let spinning = runtime.compile(&spinning).unwrap().instantiate().unwrap();
    let context = Context::new();

    let failed = tokio::time::timeout(
        std::time::Duration::from_secs(2),
        context.mount(Arc::new(spinning)),
    )
    .await
    .expect("deadline must settle activation")
    .unwrap();
    let failure = failed.failure().await.unwrap();
    assert_eq!(failure[0].stage(), ContextDiagnosticStage::Activation);
    assert!(failure[0].message().contains("deadline exceeded"));

    context.shutdown().await;
    assert_eq!(runtime.live_instance_count(), 0);
}

#[tokio::test]
async fn scoped_guest_initialization_obeys_deadline_and_recovers_effect() {
    let temp = tempfile::tempdir().unwrap();
    let runtime =
        PluginRuntime::with_activation_timeout(std::time::Duration::from_millis(20)).unwrap();
    let mut spinning = package(
        temp.path(),
        "com.example.initializer-deadline",
        &component(SPINNING_INSTANTIATION),
    );
    spinning.capabilities = vec![crate::OPERATION_CONTEXT_CAPABILITY.to_string()];
    let guest = runtime.compile(&spinning).unwrap().instantiate().unwrap();
    assert_eq!(runtime.live_instance_count(), 0);

    let context = Context::new();
    context
        .mount(Arc::new(crate::FoundationHost::new(
            temp.path().join("storage"),
            Frontend::Headless,
            "session-secret",
            "/private/workspace",
            mimir_tools::prompt_context::PromptContextRegistry::new(),
        )))
        .await
        .unwrap();
    let failed = tokio::time::timeout(
        std::time::Duration::from_secs(2),
        context.mount(Arc::new(guest)),
    )
    .await
    .expect("initializer deadline must settle activation")
    .unwrap();
    let failure = failed.failure().await.unwrap();
    assert_eq!(failure[0].stage(), ContextDiagnosticStage::Activation);
    assert!(failure[0].message().contains("deadline exceeded"));
    assert_eq!(runtime.live_instance_count(), 0);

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
async fn session_observation_service_drains_accepted_real_guest_before_retirement() {
    let temp = tempfile::tempdir().unwrap();
    let runtime = PluginRuntime::new().unwrap();
    let mut guest_package = package(
        temp.path(),
        "com.example.observer",
        &component(VALID_COMPONENT),
    );
    guest_package.capabilities = vec![SESSION_OBSERVATION_CAPABILITY.to_string()];
    let guest = runtime
        .compile(&guest_package)
        .unwrap()
        .instantiate()
        .unwrap();

    let captured = Arc::new(Mutex::new(None));
    let captured_registration = Arc::clone(&captured);
    let retirements = Arc::new(AtomicUsize::new(0));
    let retirement_count = Arc::clone(&retirements);
    let retirement_started = Arc::new(tokio::sync::Notify::new());
    let retirement_notice = Arc::clone(&retirement_started);
    let callback_finished = Arc::new(tokio::sync::Notify::new());
    let retirement_callback_finished = Arc::clone(&callback_finished);
    let service = SessionObservationService::new(move |plugin_id, activation, observer| {
        *captured_registration.lock().unwrap() = Some((plugin_id, activation, observer));
        let retirement_count = Arc::clone(&retirement_count);
        let retirement_notice = Arc::clone(&retirement_notice);
        let callback_finished = Arc::clone(&retirement_callback_finished);
        Ok(SessionObservationRegistration::new(move || async move {
            retirement_notice.notify_one();
            callback_finished.notified().await;
            retirement_count.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }))
    });

    let context = Context::new();
    context
        .mount(Arc::new(crate::FoundationHost::new(
            temp.path().join("storage"),
            Frontend::Headless,
            "session-secret",
            "/private/workspace",
            mimir_tools::prompt_context::PromptContextRegistry::new(),
        )))
        .await
        .unwrap();
    context
        .mount(Arc::new(ObservationAttachment(service)))
        .await
        .unwrap();
    let mount = context.mount(Arc::new(guest)).await.unwrap();
    assert!(mount.failure().await.is_none());

    let (plugin_id, activation, observer) = captured
        .lock()
        .unwrap()
        .take()
        .expect("guest activation should register its observer");
    assert_eq!(plugin_id, guest_package.id);
    assert!(activation.ends_with(":1"));

    let release_callback = Arc::new(tokio::sync::Notify::new());
    let callback_release = Arc::clone(&release_callback);
    let delivered = tokio::spawn(async move {
        callback_release.notified().await;
        let result = observer
            .observe(GuestObservation {
                sequence: 17,
                source: GuestObservationSource {
                    session_id: "session-1".to_string(),
                    run_id: "run-2".to_string(),
                    agent_id: "agent-3".to_string(),
                    parent_agent_id: None,
                    turn: Some(4),
                    model_attempt: Some(2),
                    tool_call_id: Some("tool-5".to_string()),
                },
                event: crate::session_observation::Event::TextDelta(
                    crate::session_observation::IndexedValue {
                        index: 0,
                        value: "hello".to_string(),
                    },
                ),
            })
            .await;
        callback_finished.notify_one();
        result
    });

    let retiring_context = context.clone();
    let shutdown = tokio::spawn(async move { retiring_context.shutdown().await });
    tokio::time::timeout(
        std::time::Duration::from_secs(2),
        retirement_started.notified(),
    )
    .await
    .expect("observation registration retirement should begin");
    release_callback.notify_one();
    tokio::time::timeout(std::time::Duration::from_secs(2), delivered)
        .await
        .expect("accepted guest observation should settle")
        .expect("guest observation task should not panic")
        .expect("accepted guest observation should be delivered after retirement begins");
    tokio::time::timeout(std::time::Duration::from_secs(2), shutdown)
        .await
        .expect("context shutdown should reach quiescence")
        .expect("context shutdown task should not panic");
    assert_eq!(retirements.load(Ordering::SeqCst), 1);
    assert_eq!(runtime.live_instance_count(), 0);
}

#[tokio::test]
async fn carrier_fatal_loss_withdraws_only_that_mount_before_teardown() {
    use mimir_tools::prompt_context::{PromptContextRegistry, PromptStability};

    let temp = tempfile::tempdir().unwrap();
    let runtime = PluginRuntime::new().unwrap();
    let bytes = component(PROMPT_CONTEXT_COMPONENT);
    let mut failed_package = package(temp.path(), "com.example.failed", &bytes);
    failed_package.capabilities = vec![crate::PROMPT_CONTEXT_CAPABILITY.to_string()];
    let mut sibling_package = package(temp.path(), "com.example.sibling", &bytes);
    sibling_package.capabilities = vec![crate::PROMPT_CONTEXT_CAPABILITY.to_string()];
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
    let registry = PromptContextRegistry::new();
    let context = Context::new();
    context
        .mount(Arc::new(crate::FoundationHost::new(
            temp.path().join("storage"),
            Frontend::Headless,
            "session-secret",
            "/private/workspace",
            registry.clone(),
        )))
        .await
        .unwrap();
    let failed = context.mount(Arc::new(failed)).await.unwrap();
    let sibling = context.mount(Arc::new(sibling)).await.unwrap();
    assert_eq!(runtime.live_instance_count(), 2);

    let installed = registry.snapshot();
    assert!(
        installed
            .sections(PromptStability::RequestLocal)
            .any(|section| section.name() == "com.example.failed:rules")
    );
    assert!(
        installed
            .sections(PromptStability::RequestLocal)
            .any(|section| section.name() == "com.example.sibling:rules")
    );
    assert!(
        installed
            .find_skill_named("com.example.failed:deploy")
            .is_some()
    );
    assert!(
        installed
            .find_skill_named("com.example.sibling:deploy")
            .is_some()
    );

    failed.carrier_failed("store became unusable").await;

    let failure = failed.failure().await.unwrap();
    assert_eq!(failure[0].stage(), ContextDiagnosticStage::Carrier);
    assert!(sibling.failure().await.is_none());
    assert_eq!(runtime.live_instance_count(), 1);
    let recovered = registry.snapshot();
    assert!(
        recovered
            .sections(PromptStability::RequestLocal)
            .all(|section| section.name() != "com.example.failed:rules")
    );
    assert!(
        recovered
            .sections(PromptStability::RequestLocal)
            .any(|section| section.name() == "com.example.sibling:rules")
    );
    assert!(
        recovered
            .find_skill_named("com.example.failed:deploy")
            .is_none()
    );
    assert!(
        recovered
            .find_skill_named("com.example.sibling:deploy")
            .is_some()
    );

    context.shutdown().await;
    assert!(
        registry
            .snapshot()
            .sections(PromptStability::RequestLocal)
            .next()
            .is_none()
    );
    assert_eq!(runtime.live_instance_count(), 0);
}
