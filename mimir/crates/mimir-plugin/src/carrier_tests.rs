use std::{
    fs,
    path::Path,
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
};

use async_trait::async_trait;
use mimir_runtime::{
    ActivationScope, Component, ComponentResult, ComponentSpec, Context,
    DiagnosticStage as ContextDiagnosticStage, UseGate,
};
use semver::Version;

use crate::{
    CarrierStage, Frontend, GuestInterceptor, GuestObservation, GuestObservationSource,
    HumanCommandRegistration, HumanCommandsService, MountedPlugin, Package, PluginRuntime,
    SESSION_OBSERVATION_CAPABILITY, SESSION_OBSERVATION_SERVICE, SUPPORTED_CONTRACT,
    SessionObservationRegistration, SessionObservationService,
};

use crate::carrier::GuestObserver;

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

struct HumanCommandsAttachment(HumanCommandsService);

#[async_trait]
impl Component for HumanCommandsAttachment {
    fn spec(&self) -> ComponentSpec {
        ComponentSpec::new().provide(crate::HUMAN_COMMANDS_SERVICE)
    }

    async fn activate(&self, scope: ActivationScope) -> ComponentResult {
        scope
            .provide(crate::HUMAN_COMMANDS_SERVICE, self.0.clone())
            .await?;
        Ok(())
    }
}

#[derive(Clone)]
struct CapturedCommand {
    plugin_id: String,
    name: String,
    handler_id: String,
    guest: Option<GuestInterceptor>,
    gate: Option<UseGate>,
}

#[derive(Clone)]
struct CapturedObserver {
    plugin_id: String,
    guest: Option<GuestObserver>,
}

struct InterceptionAttachment(crate::AgentInterceptionService);

#[async_trait]
impl Component for InterceptionAttachment {
    fn spec(&self) -> ComponentSpec {
        ComponentSpec::new().provide(crate::AGENT_INTERCEPTION_SERVICE)
    }

    async fn activate(&self, scope: ActivationScope) -> ComponentResult {
        scope
            .provide(crate::AGENT_INTERCEPTION_SERVICE, self.0.clone())
            .await?;
        Ok(())
    }
}

fn unused_interception_service() -> crate::AgentInterceptionService {
    crate::AgentInterceptionService::new(|_, _, _, _, _, _| {
        Err("guest interception registration is not expected".to_string())
    })
}

struct ToolCatalogAttachment(crate::ToolCatalogService);

#[async_trait]
impl Component for ToolCatalogAttachment {
    fn spec(&self) -> ComponentSpec {
        ComponentSpec::new().provide(crate::TOOL_CATALOG_SERVICE)
    }

    async fn activate(&self, scope: ActivationScope) -> ComponentResult {
        scope
            .provide(crate::TOOL_CATALOG_SERVICE, self.0.clone())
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

const AGENT_INTERCEPTOR_STUB: &str = include_str!("agent_interceptor_dummy.wat");
const HUMAN_COMMAND_HANDLER_STUB: &str = include_str!("human_command_handler_dummy.wat");

const AGENT_INTERCEPTOR_GUEST: &[u8] = include_bytes!("agent_interceptor_guest.wasm");

const TOOL_CATALOG_GUEST: &[u8] = include_bytes!("tool_catalog_guest.wasm");

const HUMAN_COMMAND_GUEST: &[u8] = include_bytes!("human_command_guest.wasm");

fn component(source: &str) -> Vec<u8> {
    component_with_observer(source, "")
}

fn component_with_observer(source: &str, observe_body: &str) -> Vec<u8> {
    let end = source
        .rfind(')')
        .expect("component fixture should have a closing delimiter");
    let mut source = source.to_string();

    let interceptor = AGENT_INTERCEPTOR_STUB.replacen(
        "(component $issue28-dummy",
        "(component $agent-interceptor-stub",
        1,
    );

    let command_handler = HUMAN_COMMAND_HANDLER_STUB.replacen(
        "(component $issue30-handler",
        "(component $human-command-handler-stub",
        1,
    );
    source.insert_str(
        end,
        &format!(
            r#"{interceptor}
{command_handler}
  (instance $agent-interceptor-instance (instantiate $agent-interceptor-stub))
  (alias export $agent-interceptor-instance "mimir:plugin/agent-interceptor@0.1.0"
    (instance $agent-interceptor-export))
  (export "mimir:plugin/agent-interceptor@0.1.0" (instance $agent-interceptor-export))
  (instance $human-command-handler-instance (instantiate $human-command-handler-stub))
  (alias export $human-command-handler-instance "mimir:plugin/human-command-handler@0.1.0"
    (instance $human-command-handler-export))
  (export "mimir:plugin/human-command-handler@0.1.0" (instance $human-command-handler-export))
"#,
        ),
    );
    source.insert_str(
        end,
        &format!(
            r#"
  (core module $observation-module (func (export "observe") {observe_body}))
  (core instance $observation-instance (instantiate $observation-module))
  (func $observe (canon lift (core func $observation-instance "observe")))
  (export "observe" (func $observe))
"#,
        ),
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
async fn poisoned_human_command_instance_withdraws_only_its_mount() {
    let temp = tempfile::tempdir().unwrap();
    let runtime = PluginRuntime::new().unwrap();
    let mut failed_package = package(
        temp.path(),
        "com.example.failed-command",
        HUMAN_COMMAND_GUEST,
    );
    failed_package.capabilities = vec![
        crate::HUMAN_COMMANDS_CAPABILITY.to_string(),
        crate::OPERATION_CONTEXT_CAPABILITY.to_string(),
    ];
    let mut sibling_package = package(
        temp.path(),
        "com.example.sibling-command",
        HUMAN_COMMAND_GUEST,
    );
    sibling_package.capabilities = failed_package.capabilities.clone();
    let failed_component = Arc::new(
        runtime
            .compile(&failed_package)
            .unwrap()
            .instantiate()
            .unwrap(),
    );
    let sibling_component = Arc::new(
        runtime
            .compile(&sibling_package)
            .unwrap()
            .instantiate()
            .unwrap(),
    );

    let commands = Arc::new(Mutex::new(vec![CapturedCommand {
        plugin_id: "native".to_string(),
        name: "native-command".to_string(),
        handler_id: String::new(),
        guest: None,
        gate: None,
    }]));
    let captured_commands = Arc::clone(&commands);
    let next_generation = Arc::new(AtomicUsize::new(0));
    let generations = Arc::clone(&next_generation);
    let service = HumanCommandsService::new(
        move |plugin_id, _, handler_id, descriptor, _, guest, gate| {
            let generation = generations.fetch_add(1, Ordering::SeqCst) as u64 + 1;
            let name = descriptor.name;
            captured_commands.lock().unwrap().push(CapturedCommand {
                plugin_id: plugin_id.clone(),
                name: name.clone(),
                handler_id,
                guest: Some(guest),
                gate: Some(gate),
            });
            let retiring_commands = Arc::clone(&captured_commands);
            Ok(HumanCommandRegistration::new(
                generation,
                move || async move {
                    retiring_commands
                        .lock()
                        .unwrap()
                        .retain(|entry| entry.plugin_id != plugin_id || entry.name != name);
                    Ok(())
                },
            ))
        },
    );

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
        .mount(Arc::new(HumanCommandsAttachment(service)))
        .await
        .unwrap();
    let failed_mount = context.mount(failed_component.clone()).await.unwrap();
    let failed = MountedPlugin::new(
        failed_package.id.clone(),
        failed_mount,
        failed_component.as_ref(),
    );
    let sibling_mount = context.mount(sibling_component.clone()).await.unwrap();
    let sibling = MountedPlugin::new(
        sibling_package.id.clone(),
        sibling_mount,
        sibling_component.as_ref(),
    );
    assert_eq!(runtime.live_instance_count(), 10);

    let failed_command = commands
        .lock()
        .unwrap()
        .iter()
        .find(|entry| entry.plugin_id == failed_package.id && entry.name == "echo")
        .cloned()
        .unwrap();
    let failed_guest = failed_command.guest.unwrap();
    let failed_gate = failed_command.gate.unwrap();
    let first = {
        let _use = failed_gate.acquire().unwrap();
        failed_guest
            .execute_accepted_command(
                failed_command.handler_id.clone(),
                "trap-once".to_string(),
                None,
            )
            .await
    };
    assert!(first.unwrap_err().contains("guest human-command trapped"));
    assert!(failed.mount().failure().await.is_none());
    assert!(
        commands
            .lock()
            .unwrap()
            .iter()
            .any(|entry| { entry.plugin_id == failed_package.id && entry.name == "echo" })
    );

    let second = {
        let _use = failed_gate.acquire().unwrap();
        failed_guest
            .execute_accepted_command(failed_command.handler_id, "after-trap".to_string(), None)
            .await
    };
    assert!(
        second
            .unwrap_err()
            .contains("cannot enter component instance")
    );
    drop(failed_guest);
    let failure = tokio::time::timeout(std::time::Duration::from_secs(2), async {
        loop {
            if let Some(failure) = failed.mount().failure().await {
                break failure;
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("poisoned command instance should fail its owner mount");
    assert_eq!(failure[0].stage(), ContextDiagnosticStage::Carrier);
    assert!(sibling.mount().failure().await.is_none());
    assert!(
        commands
            .lock()
            .unwrap()
            .iter()
            .all(|entry| entry.plugin_id != failed_package.id)
    );
    assert!(
        commands
            .lock()
            .unwrap()
            .iter()
            .any(|entry| entry.plugin_id == sibling_package.id)
    );
    assert!(
        commands
            .lock()
            .unwrap()
            .iter()
            .any(|entry| entry.plugin_id == "native")
    );

    let sibling_command = commands
        .lock()
        .unwrap()
        .iter()
        .find(|entry| entry.plugin_id == sibling_package.id && entry.name == "echo")
        .cloned()
        .unwrap();
    let sibling_guest = sibling_command.guest.unwrap();
    let sibling_result = {
        let _use = sibling_command.gate.unwrap().acquire().unwrap();
        sibling_guest
            .execute_accepted_command(sibling_command.handler_id, "survives".to_string(), None)
            .await
            .unwrap()
    };
    assert!(matches!(
        sibling_result,
        crate::human_command_handler::Outcome::Display(message) if message == "guest:survives"
    ));
    drop(sibling_guest);

    context.shutdown().await;
    assert_eq!(commands.lock().unwrap().len(), 1);
    assert_eq!(commands.lock().unwrap()[0].plugin_id, "native");
    assert_eq!(runtime.live_instance_count(), 0);
}

#[tokio::test]
async fn poisoned_observer_instance_withdraws_only_its_mount() {
    let temp = tempfile::tempdir().unwrap();
    let runtime = PluginRuntime::new().unwrap();
    let mut failed_package = package(
        temp.path(),
        "com.example.failed-observer",
        &component_with_observer(VALID_COMPONENT, "unreachable"),
    );
    failed_package.capabilities = vec![SESSION_OBSERVATION_CAPABILITY.to_string()];
    let mut sibling_package = package(
        temp.path(),
        "com.example.sibling-observer",
        &component(VALID_COMPONENT),
    );
    sibling_package.capabilities = failed_package.capabilities.clone();
    let failed_component = Arc::new(
        runtime
            .compile(&failed_package)
            .unwrap()
            .instantiate()
            .unwrap(),
    );
    let sibling_component = Arc::new(
        runtime
            .compile(&sibling_package)
            .unwrap()
            .instantiate()
            .unwrap(),
    );

    let observers = Arc::new(Mutex::new(vec![CapturedObserver {
        plugin_id: "native".to_string(),
        guest: None,
    }]));
    let captured_observers = Arc::clone(&observers);
    let service = SessionObservationService::new(move |plugin_id, _, guest| {
        captured_observers.lock().unwrap().push(CapturedObserver {
            plugin_id: plugin_id.clone(),
            guest: Some(guest),
        });
        let retiring_observers = Arc::clone(&captured_observers);
        Ok(SessionObservationRegistration::new(move || async move {
            retiring_observers
                .lock()
                .unwrap()
                .retain(|entry| entry.plugin_id != plugin_id);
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
    let failed_mount = context.mount(failed_component.clone()).await.unwrap();
    let failed = MountedPlugin::new(
        failed_package.id.clone(),
        failed_mount,
        failed_component.as_ref(),
    );
    let sibling_mount = context.mount(sibling_component.clone()).await.unwrap();
    let sibling = MountedPlugin::new(
        sibling_package.id.clone(),
        sibling_mount,
        sibling_component.as_ref(),
    );
    assert_eq!(runtime.live_instance_count(), 2);

    let failed_observer = observers
        .lock()
        .unwrap()
        .iter()
        .find(|entry| entry.plugin_id == failed_package.id)
        .and_then(|entry| entry.guest.clone())
        .unwrap();
    let observation = GuestObservation {
        sequence: 1,
        source: GuestObservationSource {
            session_id: "session-1".to_string(),
            run_id: "run-1".to_string(),
            agent_id: "agent-1".to_string(),
            parent_agent_id: None,
            turn: Some(1),
            model_attempt: Some(1),
            tool_call_id: None,
        },
        event: crate::session_observation::Event::TextDelta(
            crate::session_observation::IndexedValue {
                index: 0,
                value: "hello".to_string(),
            },
        ),
    };
    let first = failed_observer.observe(observation.clone()).await;
    assert!(first.unwrap_err().contains("guest observation trapped"));
    assert!(failed.mount().failure().await.is_none());
    assert!(
        observers
            .lock()
            .unwrap()
            .iter()
            .any(|entry| entry.plugin_id == failed_package.id)
    );

    let second = failed_observer.observe(observation.clone()).await;
    assert!(
        second
            .unwrap_err()
            .contains("cannot enter component instance")
    );
    drop(failed_observer);
    let failure = tokio::time::timeout(std::time::Duration::from_secs(2), async {
        loop {
            if let Some(failure) = failed.mount().failure().await {
                break failure;
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("poisoned observer instance should fail its owner mount");
    assert_eq!(failure[0].stage(), ContextDiagnosticStage::Carrier);
    assert!(sibling.mount().failure().await.is_none());
    assert!(
        observers
            .lock()
            .unwrap()
            .iter()
            .all(|entry| entry.plugin_id != failed_package.id)
    );
    assert!(
        observers
            .lock()
            .unwrap()
            .iter()
            .any(|entry| entry.plugin_id == sibling_package.id)
    );
    assert!(
        observers
            .lock()
            .unwrap()
            .iter()
            .any(|entry| entry.plugin_id == "native")
    );

    let sibling_observer = observers
        .lock()
        .unwrap()
        .iter()
        .find(|entry| entry.plugin_id == sibling_package.id)
        .and_then(|entry| entry.guest.clone())
        .unwrap();
    sibling_observer.observe(observation).await.unwrap();
    drop(sibling_observer);

    context.shutdown().await;
    assert_eq!(observers.lock().unwrap().len(), 1);
    assert_eq!(observers.lock().unwrap()[0].plugin_id, "native");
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

#[tokio::test]
async fn real_guest_registers_and_executes_every_agent_interception_point() {
    use crate::agent_interception as ai;

    fn null_json() -> ai::JsonValue {
        ai::JsonValue {
            root: 0,
            nodes: vec![ai::JsonNode::Null],
        }
    }

    let temp = tempfile::tempdir().unwrap();
    let runtime = PluginRuntime::with_activation_fuel(u64::MAX).unwrap();
    let mut guest_package = package(
        temp.path(),
        "com.example.agent-interceptor",
        AGENT_INTERCEPTOR_GUEST,
    );
    guest_package.capabilities = vec![
        crate::CONFIGURATION_CAPABILITY.to_string(),
        crate::OPERATION_CONTEXT_CAPABILITY.to_string(),
        crate::DIAGNOSTICS_CAPABILITY.to_string(),
        crate::PRIVATE_STORAGE_CAPABILITY.to_string(),
        crate::PROMPT_CONTEXT_CAPABILITY.to_string(),
        crate::SESSION_OBSERVATION_CAPABILITY.to_string(),
        crate::AGENT_INTERCEPTION_CAPABILITY.to_string(),
    ];
    let guest = runtime
        .compile(&guest_package)
        .unwrap()
        .instantiate()
        .unwrap();

    let captured = Arc::new(Mutex::new(Vec::new()));
    let registered = Arc::clone(&captured);
    let service = crate::AgentInterceptionService::new(
        move |plugin_id, activation, handler_id, point, placement, interceptor| {
            registered.lock().unwrap().push((
                plugin_id,
                activation,
                handler_id,
                point,
                placement,
                interceptor,
            ));
            Ok(crate::AgentInterceptionRegistration::new(|| async {
                Ok(())
            }))
        },
    );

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
        .mount(Arc::new(ObservationAttachment(
            SessionObservationService::new(|_, _, _| {
                Ok(SessionObservationRegistration::new(|| async { Ok(()) }))
            }),
        )))
        .await
        .unwrap();

    context
        .mount(Arc::new(InterceptionAttachment(service)))
        .await
        .unwrap();
    let mount = context.mount(Arc::new(guest)).await.unwrap();
    let failure = mount.failure().await;
    assert!(failure.is_none(), "{failure:#?}");

    let registrations = std::mem::take(&mut *captured.lock().unwrap());
    assert_eq!(registrations.len(), 9);
    assert_eq!(
        registrations
            .iter()
            .map(|(_, _, handler_id, point, placement, _)| {
                format!("{handler_id}:{point:?}:{placement:?}")
            })
            .collect::<Vec<_>>(),
        [
            "turn-input:Point::TurnInput:Placement::Normal",
            "model-request:Point::ModelRequest:Placement::Normal",
            "model-response-stream:Point::ModelResponseStream:Placement::Normal",
            "model-response-stream-inner:Point::ModelResponseStream:Placement::Normal",
            "tool-pre-execution:Point::ToolPreExecution:Placement::Normal",
            "tool-execution:Point::ToolExecution:Placement::Normal",
            "tool-execution-inner:Point::ToolExecution:Placement::Normal",
            "tool-post-execution:Point::ToolPostExecution:Placement::Normal",
            "turn-stopping:Point::TurnStopping:Placement::Normal",
        ]
    );

    assert_eq!(
        runtime.live_instance_count(),
        10,
        "the activation plus one isolated instance per registered handler must be live",
    );

    let (model_outer_id, model_outer) = registrations
        .iter()
        .find(|(_, _, handler_id, _, _, _)| handler_id == "model-response-stream")
        .map(|(_, _, handler_id, _, _, interceptor)| (handler_id.clone(), interceptor.clone()))
        .expect("outer model-stream handler should be registered");
    let (model_inner_id, model_inner) = registrations
        .iter()
        .find(|(_, _, handler_id, _, _, _)| handler_id == "model-response-stream-inner")
        .map(|(_, _, handler_id, _, _, interceptor)| (handler_id.clone(), interceptor.clone()))
        .expect("inner model-stream handler should be registered");
    let model_runtime = tokio::runtime::Handle::current();
    let model_outcome = tokio::time::timeout(
        std::time::Duration::from_secs(2),
        model_outer.intercept_model_response_stream(
            model_outer_id,
            Arc::new(move || {
                model_runtime.block_on(model_inner.intercept_model_response_stream(
                    model_inner_id.clone(),
                    Arc::new(|| {
                        Ok(ai::ModelStreamPoll::Events(vec![
                            ai::ModelStreamEvent::MessageStop,
                        ]))
                    }),
                ))
            }),
        ),
    )
    .await
    .expect("same-activation model-stream around handlers must not deadlock")
    .expect("same-activation model-stream chain should succeed");
    assert!(matches!(
        model_outcome,
        ai::ModelStreamPoll::Events(events)
            if matches!(events.as_slice(), [ai::ModelStreamEvent::MessageStop])
    ));

    let (tool_outer_id, tool_outer) = registrations
        .iter()
        .find(|(_, _, handler_id, _, _, _)| handler_id == "tool-execution")
        .map(|(_, _, handler_id, _, _, interceptor)| (handler_id.clone(), interceptor.clone()))
        .expect("outer tool-execution handler should be registered");
    let (tool_inner_id, tool_inner) = registrations
        .iter()
        .find(|(_, _, handler_id, _, _, _)| handler_id == "tool-execution-inner")
        .map(|(_, _, handler_id, _, _, interceptor)| (handler_id.clone(), interceptor.clone()))
        .expect("inner tool-execution handler should be registered");
    let tool_runtime = tokio::runtime::Handle::current();
    let tool_outcome = tokio::time::timeout(
        std::time::Duration::from_secs(2),
        tool_outer.intercept_tool_execution(
            tool_outer_id,
            ai::ToolExecution {
                tool_call_id: "composed-call".to_string(),
                tool_name: "read_file".to_string(),
                input: null_json(),
            },
            Arc::new(move |input| {
                tool_runtime.block_on(tool_inner.intercept_tool_execution(
                    tool_inner_id.clone(),
                    input,
                    Arc::new(|_| {
                        Ok(ai::ToolResult {
                            content: "canonical".to_string(),
                            model_content: None,
                            is_error: false,
                            metadata: None,
                            output_profile: null_json(),
                            presentation: None,
                            retry_policy: ai::ToolRetryPolicy::Retryable,
                            model_guidance: None,
                        })
                    }),
                ))
            }),
        ),
    )
    .await
    .expect("same-activation tool-execution around handlers must not deadlock")
    .expect("same-activation tool-execution chain should succeed");
    assert_eq!(tool_outcome.content, "guest-tool-execution");

    let (spinning_handler_id, spinning_interceptor) = registrations
        .iter()
        .find(|(_, _, _, point, _, _)| *point == ai::Point::TurnInput)
        .map(|(_, _, handler_id, _, _, interceptor)| (handler_id.clone(), interceptor.clone()))
        .expect("turn-input interceptor should be registered");

    for (plugin_id, activation, handler_id, point, _, interceptor) in registrations {
        assert_eq!(plugin_id, guest_package.id);
        assert!(activation.ends_with(":1"));
        match point {
            ai::Point::TurnInput => {
                let outcome = interceptor
                    .intercept_turn_input(
                        handler_id,
                        ai::TurnInput {
                            visible_text: "hello".to_string(),
                        },
                    )
                    .await
                    .unwrap();
                assert!(matches!(
                    outcome,
                    ai::TurnInputOutcome::Continue(ai::TurnInput { visible_text })
                        if visible_text == "hello"
                ));
            }
            ai::Point::ModelRequest => {
                let outcome = interceptor
                    .intercept_model_request(
                        handler_id,
                        ai::ModelRequest {
                            model: "test-model".to_string(),
                            messages: Vec::new(),
                            stable_instructions: None,
                            request_local_instructions: None,
                            tools: Vec::new(),
                            max_tokens: 64,
                            temperature: None,
                            stop_sequences: Vec::new(),
                            options: ai::ProviderOptions {
                                provider_turn_id: None,
                                thinking_budget: None,
                                reasoning_effort: None,
                                cache_affinity: ai::CacheAffinity {
                                    prompt_cache_key: None,
                                    provider_session_id: None,
                                },
                                prompt_cache_breakpoint: false,
                                local_cache_prompt: false,
                                tool_choice: ai::ToolChoice::Auto,
                                openai: ai::OpenaiOptions {
                                    reasoning_summary: None,
                                    text_verbosity: None,
                                    service_tier: None,
                                    oauth_transport: None,
                                },
                            },
                        },
                    )
                    .await
                    .unwrap();
                assert!(matches!(
                    outcome,
                    ai::ModelRequestOutcome::Continue(ai::ModelRequest { model, .. })
                        if model == "test-model"
                ));
            }
            ai::Point::ModelResponseStream => {
                let outcome = interceptor
                    .intercept_model_response_stream(
                        handler_id,
                        Arc::new(|| {
                            Ok(ai::ModelStreamPoll::Events(vec![
                                ai::ModelStreamEvent::MessageStop,
                            ]))
                        }),
                    )
                    .await
                    .unwrap();
                assert!(matches!(
                    outcome,
                    ai::ModelStreamPoll::Events(events)
                        if matches!(events.as_slice(), [ai::ModelStreamEvent::MessageStop])
                ));
            }
            ai::Point::ToolPreExecution => {
                let pre_input = |tool_name: &str| ai::ToolPreExecution {
                    tool_call_id: "call-1".to_string(),
                    tool_name: tool_name.to_string(),
                    input: null_json(),
                    context: vec!["before".to_string()],
                    turn: 2,
                    message_count: 3,
                };
                let asked = interceptor
                    .intercept_tool_pre_execution(handler_id.clone(), pre_input("ask"))
                    .await
                    .unwrap();
                assert!(matches!(
                    asked,
                    ai::ToolPreExecutionOutcome::Ask(ai::ToolPreExecutionDecision {
                        value: ai::ToolPreExecution { context, .. },
                        reason,
                    }) if context == ["before", "guest-ask-context"] && reason == "guest asks"
                ));
                let denied = interceptor
                    .intercept_tool_pre_execution(handler_id.clone(), pre_input("deny"))
                    .await
                    .unwrap();
                assert!(matches!(
                    denied,
                    ai::ToolPreExecutionOutcome::Deny(ai::ToolPreExecutionDecision {
                        value: ai::ToolPreExecution { context, .. },
                        reason,
                    }) if context == ["before", "guest-deny-context"] && reason == "guest denies"
                ));
                let outcome = interceptor
                    .intercept_tool_pre_execution(handler_id, pre_input("read_file"))
                    .await
                    .unwrap();
                assert!(matches!(
                    outcome,
                    ai::ToolPreExecutionOutcome::Continue(ai::ToolPreExecution {
                        tool_call_id,
                        ..
                    }) if tool_call_id == "call-1"
                ));
            }
            ai::Point::ToolExecution => {
                let outcome = interceptor
                    .intercept_tool_execution(
                        handler_id,
                        ai::ToolExecution {
                            tool_call_id: "call-1".to_string(),
                            tool_name: "read_file".to_string(),
                            input: null_json(),
                        },
                        Arc::new(|_| {
                            Ok(ai::ToolResult {
                                content: "canonical".to_string(),
                                model_content: None,
                                is_error: false,
                                metadata: None,

                                output_profile: null_json(),
                                presentation: None,
                                retry_policy: ai::ToolRetryPolicy::Retryable,
                                model_guidance: None,
                            })
                        }),
                    )
                    .await
                    .unwrap();
                assert_eq!(outcome.content, "guest-tool-execution");
            }
            ai::Point::ToolPostExecution => {
                let outcome = interceptor
                    .intercept_tool_post_execution(
                        handler_id,
                        ai::ToolPostExecution {
                            tool_call_id: "call-1".to_string(),
                            tool_name: "read_file".to_string(),
                            input: null_json(),
                            output: ai::ToolResult {
                                content: "done".to_string(),
                                model_content: None,
                                is_error: false,
                                metadata: None,

                                output_profile: null_json(),
                                presentation: None,
                                retry_policy: ai::ToolRetryPolicy::Retryable,
                                model_guidance: None,
                            },
                            context: Vec::new(),
                            turn: 2,
                            message_count: 3,
                        },
                    )
                    .await
                    .unwrap();
                assert_eq!(outcome.output.content, "done");
            }
            ai::Point::TurnStopping => {
                let outcome = interceptor
                    .intercept_turn_stopping(
                        handler_id,
                        ai::TurnStopping {
                            turn: 2,
                            message_count: 3,
                            stop_reason: ai::StopReason::EndTurn,
                            proposed_stop: true,
                            tool_calls: Vec::new(),
                        },
                    )
                    .await
                    .unwrap();
                assert!(matches!(outcome, ai::TurnStoppingOutcome::Continue));
            }
        }
    }

    let admitted_before_overlap = spinning_interceptor.admitted_call_count();
    let active_interceptor = spinning_interceptor.clone();
    let active_handler_id = spinning_handler_id.clone();
    let active = tokio::spawn(async move {
        active_interceptor
            .intercept_turn_input(
                active_handler_id,
                ai::TurnInput {
                    visible_text: "spin".to_string(),
                },
            )
            .await
    });
    tokio::time::timeout(std::time::Duration::from_secs(1), async {
        while spinning_interceptor.admitted_call_count() == admitted_before_overlap {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("spinning callback should enter the guest");

    let queued_interceptor = spinning_interceptor.clone();
    let queued_handler_id = spinning_handler_id.clone();
    let queued = tokio::spawn(async move {
        queued_interceptor
            .intercept_turn_input(
                queued_handler_id,
                ai::TurnInput {
                    visible_text: "hello".to_string(),
                },
            )
            .await
    });
    tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    assert_eq!(
        spinning_interceptor.admitted_call_count(),
        admitted_before_overlap + 1,
        "an overlapping callback must wait without resetting the active call's interrupt state"
    );

    queued.abort();
    tokio::time::timeout(std::time::Duration::from_secs(1), queued)
        .await
        .expect("a cancelled queued callback must settle before entering the guest")
        .expect_err("queued callback should be cancelled");
    assert_eq!(
        spinning_interceptor.admitted_call_count(),
        admitted_before_overlap + 1,
        "a cancelled queued callback must never enter the guest"
    );

    active.abort();
    tokio::time::timeout(std::time::Duration::from_secs(2), active)
        .await
        .expect("active spinning callback should be interrupted")
        .expect_err("active callback should be cancelled");
    tokio::time::timeout(std::time::Duration::from_secs(2), context.shutdown())
        .await
        .expect("retirement should settle after interrupting the accepted guest call");
    assert_eq!(runtime.live_instance_count(), 0);
}

#[tokio::test(flavor = "multi_thread")]
async fn real_guest_tools_lower_descriptors_callbacks_and_nested_invocation_through_wit() {
    use crate::agent_interception as ai;

    let temp = tempfile::tempdir().unwrap();
    let runtime = PluginRuntime::with_activation_fuel(u64::MAX).unwrap();
    let mut guest_package = package(temp.path(), "com.example.tool-catalog", TOOL_CATALOG_GUEST);
    guest_package.capabilities = vec![
        crate::AGENT_INTERCEPTION_CAPABILITY.to_string(),
        crate::CONFIGURATION_CAPABILITY.to_string(),
        crate::TOOL_CATALOG_CAPABILITY.to_string(),
        crate::SESSION_OBSERVATION_CAPABILITY.to_string(),
    ];
    let guest = runtime
        .compile(&guest_package)
        .unwrap()
        .instantiate()
        .unwrap();

    let registrations = Arc::new(Mutex::new(Vec::new()));
    let captured = Arc::clone(&registrations);
    let next_generation = Arc::new(AtomicUsize::new(1));
    let generations = Arc::clone(&next_generation);
    let retirements = Arc::new(AtomicUsize::new(0));
    let retired = Arc::clone(&retirements);
    let invocations = Arc::new(AtomicUsize::new(0));
    let invoked = Arc::clone(&invocations);

    let block_started = Arc::new(tokio::sync::Notify::new());
    let block_started_by_host = Arc::clone(&block_started);
    let release_block = Arc::new(tokio::sync::Notify::new());
    let release_block_from_host = Arc::clone(&release_block);

    let observer = Arc::new(Mutex::new(None));
    let captured_observer = Arc::clone(&observer);
    let service = crate::ToolCatalogService::new(
        move |plugin_id,
              _activation_id,
              handler_id,
              descriptor,
              expected_generation,
              interceptor,
              _gate| {
            assert_eq!(plugin_id, "com.example.tool-catalog");
            captured.lock().unwrap().push((
                handler_id,
                descriptor,
                expected_generation,
                interceptor,
            ));
            let generation = generations.fetch_add(1, Ordering::SeqCst) as u64;
            let retired = Arc::clone(&retired);
            Ok(crate::ToolCatalogRegistration::new(
                generation,
                move || async move {
                    retired.fetch_add(1, Ordering::SeqCst);
                    Ok(())
                },
            ))
        },
        move |name, _input, _context| {
            let invoked = Arc::clone(&invoked);
            let block_started = Arc::clone(&block_started_by_host);
            let release_block = Arc::clone(&release_block_from_host);
            async move {
                match name.as_str() {
                    "HostTarget" => {
                        invoked.fetch_add(1, Ordering::SeqCst);
                    }
                    "HostBlock" => {
                        block_started.notify_one();
                        release_block.notified().await;
                    }
                    other => panic!("unexpected host tool invocation `{other}`"),
                }
                Ok(ai::ToolResult {
                    content: "host-target".to_string(),
                    model_content: Some(vec![ai::ContentBlock::Text(ai::TextBlock {
                        text: "host structured block".to_string(),
                        provider_metadata: ai::ProviderMetadata {
                            openai_responses: None,
                        },
                    })]),
                    is_error: false,
                    metadata: None,
                    output_profile: ai::JsonValue {
                        root: 0,
                        nodes: vec![ai::JsonNode::Object(Vec::new())],
                    },
                    presentation: None,
                    retry_policy: ai::ToolRetryPolicy::Retryable,
                    model_guidance: None,
                })
            }
        },
    );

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
        .mount(Arc::new(ToolCatalogAttachment(service)))
        .await
        .unwrap();

    context
        .mount(Arc::new(ObservationAttachment(
            SessionObservationService::new(move |_, _, guest| {
                *captured_observer.lock().unwrap() = Some(guest);
                Ok(SessionObservationRegistration::new(|| async { Ok(()) }))
            }),
        )))
        .await
        .unwrap();

    context
        .mount(Arc::new(InterceptionAttachment(
            unused_interception_service(),
        )))
        .await
        .unwrap();
    let mount = context.mount(Arc::new(guest)).await.unwrap();
    assert!(mount.failure().await.is_none());

    let registrations = std::mem::take(&mut *registrations.lock().unwrap());
    assert_eq!(registrations.len(), 6);
    assert_eq!(registrations[0].0, "echo");
    assert_eq!(registrations[0].1.name, "GuestEcho");
    assert_eq!(registrations[0].2, None);
    assert_eq!(registrations[1].0, "echo");
    assert_eq!(registrations[1].1.name, "GuestEcho");
    assert_eq!(registrations[1].2, Some(1));
    assert_eq!(
        registrations[1].1.permission_level,
        mimir_tools::PermissionLevel::ReadOnly
    );
    assert_eq!(registrations[2].0, "temporary");
    assert_eq!(registrations[2].1.name, "GuestTemporary");
    assert_eq!(registrations[2].2, None);
    assert_eq!(registrations[3].0, "nested");
    assert_eq!(registrations[3].1.name, "GuestNested");
    assert_eq!(registrations[3].2, None);

    assert_eq!(registrations[4].0, "blocking");
    assert_eq!(registrations[4].1.name, "GuestBlocking");
    assert_eq!(registrations[4].2, None);

    assert_eq!(registrations[5].0, "self-withdraw");
    assert_eq!(registrations[5].1.name, "GuestSelfWithdraw");
    assert_eq!(registrations[5].2, None);
    assert_eq!(
        retirements.load(Ordering::SeqCst),
        1,
        "explicit WIT withdrawal should retire immediately"
    );

    let tool_context = mimir_tools::ToolContext {
        working_dir: temp.path().to_path_buf(),
        session_id: "tool-catalog-wit".to_string(),
        cancel_token: Default::default(),
        tool_call_id: Some("guest-tool-1".to_string()),
        invocation_deadline: None,
        session_mode: Default::default(),
        tool_runtime: mimir_tools::ToolRuntimeState::default(),
        extensions: mimir_tools::Extensions::default(),
    };
    let input = ai::ToolExecution {
        tool_call_id: "guest-tool-1".to_string(),
        tool_name: "GuestEcho".to_string(),
        input: ai::JsonValue {
            root: 0,
            nodes: vec![ai::JsonNode::Object(Vec::new())],
        },
    };
    let echo = registrations[1]
        .3
        .execute_contributed_tool("echo".to_string(), input.clone(), tool_context.clone())
        .await
        .unwrap();
    assert_eq!(echo.content, "guest-echo");
    let nested = registrations[3]
        .3
        .execute_contributed_tool("nested".to_string(), input.clone(), tool_context.clone())
        .await
        .unwrap();
    assert_eq!(nested.content, "host-target");

    assert!(matches!(
        nested.model_content.as_deref(),
        Some([ai::ContentBlock::Text(block)]) if block.text == "host structured block"
    ));
    assert_eq!(invocations.load(Ordering::SeqCst), 1);

    let self_withdraw = registrations[5].3.clone();
    let withdraw_input = input.clone();
    let withdraw_context = tool_context.clone();
    let withdrawal = tokio::spawn(async move {
        self_withdraw
            .execute_contributed_tool(
                "self-withdraw".to_string(),
                withdraw_input,
                withdraw_context,
            )
            .await
    });
    tokio::time::timeout(std::time::Duration::from_secs(1), block_started.notified())
        .await
        .expect("self-withdraw callback should reach its nested host invocation");
    registrations[1]
        .3
        .execute_contributed_tool("echo".to_string(), input, tool_context)
        .await
        .expect("overlapping callback should complete");
    release_block.notify_one();
    let withdrawal = tokio::time::timeout(std::time::Duration::from_secs(1), withdrawal)
        .await
        .expect("callback-time withdrawal must not deadlock")
        .expect("self-withdraw callback task should settle")
        .expect_err("callback-time withdrawal should be rejected");
    assert!(withdrawal.contains("withdrawal is unavailable during a guest callback"));

    observer
        .lock()
        .unwrap()
        .take()
        .expect("guest activation should register its observer")
        .observe(GuestObservation {
            sequence: 1,
            source: GuestObservationSource {
                session_id: "tool-catalog-wit".to_string(),
                run_id: "run-1".to_string(),
                agent_id: "agent-1".to_string(),
                parent_agent_id: None,
                turn: Some(1),
                model_attempt: None,
                tool_call_id: None,
            },
            event: crate::session_observation::Event::TextDelta(
                crate::session_observation::IndexedValue {
                    index: 0,
                    value: "observation".to_string(),
                },
            ),
        })
        .await
        .expect("observation callback should settle");
    assert_eq!(
        retirements.load(Ordering::SeqCst),
        1,
        "observation callback withdrawal must be rejected before retirement"
    );

    drop(registrations);
    tokio::time::timeout(std::time::Duration::from_secs(2), context.shutdown())
        .await
        .expect("shutdown after rejected callback-time withdrawal should settle");
    assert_eq!(retirements.load(Ordering::SeqCst), 6);
    assert_eq!(runtime.live_instance_count(), 0);
}

#[tokio::test]
async fn activation_trap_retires_tool_registrations_accepted_before_failure() {
    let temp = tempfile::tempdir().unwrap();
    let runtime = PluginRuntime::with_activation_fuel(u64::MAX).unwrap();
    let mut guest_package = package(
        temp.path(),
        "com.example.tool-catalog-trap",
        TOOL_CATALOG_GUEST,
    );
    guest_package.capabilities = vec![
        crate::AGENT_INTERCEPTION_CAPABILITY.to_string(),
        crate::CONFIGURATION_CAPABILITY.to_string(),
        crate::TOOL_CATALOG_CAPABILITY.to_string(),
    ];
    let guest = runtime
        .compile(&guest_package)
        .unwrap()
        .instantiate_with_configuration("trap-after-register".to_string())
        .unwrap();

    let accepted = Arc::new(AtomicUsize::new(0));
    let captured_accepted = Arc::clone(&accepted);
    let retired = Arc::new(AtomicUsize::new(0));
    let captured_retired = Arc::clone(&retired);
    let service = crate::ToolCatalogService::new(
        move |_, _, _, _, _, _, _| {
            captured_accepted.fetch_add(1, Ordering::SeqCst);
            let retired = Arc::clone(&captured_retired);
            Ok(crate::ToolCatalogRegistration::new(1, move || async move {
                retired.fetch_add(1, Ordering::SeqCst);
                Ok(())
            }))
        },
        |_, _, _| async { Err("tool invocation is not expected".to_string()) },
    );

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
        .mount(Arc::new(ToolCatalogAttachment(service)))
        .await
        .unwrap();

    context
        .mount(Arc::new(InterceptionAttachment(
            unused_interception_service(),
        )))
        .await
        .unwrap();
    let mount = context.mount(Arc::new(guest)).await.unwrap();

    let failure = mount.failure().await.expect("activation should fail");
    assert_eq!(failure[0].stage(), ContextDiagnosticStage::Activation);
    assert!(failure[0].message().contains("guest activation trapped"));
    assert_eq!(accepted.load(Ordering::SeqCst), 1);
    assert_eq!(retired.load(Ordering::SeqCst), 1);
    assert_eq!(runtime.live_instance_count(), 0);

    context.shutdown().await;
}

#[tokio::test]
async fn activation_recovery_attempts_every_inverse_after_an_early_failure() {
    let temp = tempfile::tempdir().unwrap();
    let runtime = PluginRuntime::with_activation_fuel(u64::MAX).unwrap();
    let mut guest_package = package(
        temp.path(),
        "com.example.tool-catalog-recovery",
        TOOL_CATALOG_GUEST,
    );
    guest_package.capabilities = vec![
        crate::AGENT_INTERCEPTION_CAPABILITY.to_string(),
        crate::CONFIGURATION_CAPABILITY.to_string(),
        crate::TOOL_CATALOG_CAPABILITY.to_string(),
    ];
    let guest = runtime
        .compile(&guest_package)
        .unwrap()
        .instantiate_with_configuration("trap-after-all-register".to_string())
        .unwrap();

    let next_generation = Arc::new(AtomicUsize::new(1));
    let generations = Arc::clone(&next_generation);
    let retirement_order = Arc::new(Mutex::new(Vec::new()));
    let captured_order = Arc::clone(&retirement_order);
    let tool_service = crate::ToolCatalogService::new(
        move |_, _, _, _, _, _, _| {
            let generation = generations.fetch_add(1, Ordering::SeqCst) as u64;
            let retirement_order = Arc::clone(&captured_order);
            Ok(crate::ToolCatalogRegistration::new(
                generation,
                move || async move {
                    retirement_order
                        .lock()
                        .unwrap()
                        .push(format!("tool:{generation}"));
                    Ok(())
                },
            ))
        },
        |_, _, _| async { Err("tool invocation is not expected".to_string()) },
    );

    let interception_order = Arc::clone(&retirement_order);
    let interception_service = crate::AgentInterceptionService::new(move |_, _, _, _, _, _| {
        let retirement_order = Arc::clone(&interception_order);
        Ok(crate::AgentInterceptionRegistration::new(
            move || async move {
                retirement_order
                    .lock()
                    .unwrap()
                    .push("interception".to_string());
                Err("injected first recovery failure".to_string())
            },
        ))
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
        .mount(Arc::new(ToolCatalogAttachment(tool_service)))
        .await
        .unwrap();
    context
        .mount(Arc::new(InterceptionAttachment(interception_service)))
        .await
        .unwrap();

    let mount = context.mount(Arc::new(guest)).await.unwrap();
    let failure = mount.failure().await.expect("activation should fail");
    assert!(failure.iter().any(|diagnostic| {
        diagnostic.stage() == ContextDiagnosticStage::Activation
            && diagnostic.message().contains("guest activation trapped")
    }));
    assert!(failure.iter().any(|diagnostic| {
        diagnostic.stage() == ContextDiagnosticStage::Recovery
            && diagnostic
                .message()
                .contains("injected first recovery failure")
    }));
    assert_eq!(
        *retirement_order.lock().unwrap(),
        [
            "tool:3",
            "interception",
            "tool:6",
            "tool:5",
            "tool:4",
            "tool:2",
            "tool:1",
        ],
        "recovery must preserve strict cross-domain reverse installation order after failure"
    );
    assert_eq!(runtime.live_instance_count(), 0);

    context.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn retirement_waits_for_interceptor_contributions_before_draining_recovery() {
    use crate::agent_interception as ai;

    let temp = tempfile::tempdir().unwrap();
    let runtime = PluginRuntime::with_activation_fuel(u64::MAX).unwrap();
    let mut guest_package = package(
        temp.path(),
        "com.example.late-interceptor",
        TOOL_CATALOG_GUEST,
    );
    guest_package.capabilities = vec![
        crate::AGENT_INTERCEPTION_CAPABILITY.to_string(),
        crate::CONFIGURATION_CAPABILITY.to_string(),
        crate::TOOL_CATALOG_CAPABILITY.to_string(),
    ];
    let guest = runtime
        .compile(&guest_package)
        .unwrap()
        .instantiate_with_configuration("late-interceptor".to_string())
        .unwrap();

    let gate = Arc::new(Mutex::new(None));
    let captured_gate = Arc::clone(&gate);
    let late_live = Arc::new(AtomicBool::new(false));
    let live_on_add = Arc::clone(&late_live);
    let late_retirements = Arc::new(AtomicUsize::new(0));
    let retired = Arc::clone(&late_retirements);
    let (late_started_tx, late_started_rx) = std::sync::mpsc::sync_channel(1);
    let late_started_tx = Arc::new(Mutex::new(Some(late_started_tx)));
    let signal_late_started = Arc::clone(&late_started_tx);
    let release_late = Arc::new((Mutex::new(false), Condvar::new()));
    let wait_for_release = Arc::clone(&release_late);
    let next_generation = Arc::new(AtomicUsize::new(1));
    let generations = Arc::clone(&next_generation);
    let tool_service = crate::ToolCatalogService::new(
        move |_, _, handler_id, _, _, _, contribution_gate| {
            *captured_gate.lock().unwrap() = Some(contribution_gate);
            let generation = generations.fetch_add(1, Ordering::SeqCst) as u64;
            let is_late = handler_id == "late";
            if is_late {
                live_on_add.store(true, Ordering::SeqCst);
                signal_late_started
                    .lock()
                    .unwrap()
                    .take()
                    .expect("late registration starts once")
                    .send(())
                    .unwrap();
                let (released, changed) = &*wait_for_release;
                let mut released = released.lock().unwrap();
                while !*released {
                    released = changed.wait(released).unwrap();
                }
            }
            let late_live = Arc::clone(&live_on_add);
            let late_retirements = Arc::clone(&retired);
            Ok(crate::ToolCatalogRegistration::new(
                generation,
                move || async move {
                    if is_late {
                        late_live.store(false, Ordering::SeqCst);
                        late_retirements.fetch_add(1, Ordering::SeqCst);
                    }
                    Ok(())
                },
            ))
        },
        |_, _, _| async { Err("tool invocation is not expected".to_string()) },
    );

    let interceptor = Arc::new(Mutex::new(None));
    let captured_interceptor = Arc::clone(&interceptor);
    let recovery_started = Arc::new(tokio::sync::Notify::new());
    let signal_recovery_started = Arc::clone(&recovery_started);
    let interception_service =
        crate::AgentInterceptionService::new(move |_, _, handler_id, point, _, guest| {
            assert_eq!(handler_id, "late-register");
            assert_eq!(point, ai::Point::TurnInput);
            *captured_interceptor.lock().unwrap() = Some(guest);
            let recovery_started = Arc::clone(&signal_recovery_started);
            Ok(crate::AgentInterceptionRegistration::new(
                move || async move {
                    recovery_started.notify_one();
                    Ok(())
                },
            ))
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
        .mount(Arc::new(ToolCatalogAttachment(tool_service)))
        .await
        .unwrap();
    context
        .mount(Arc::new(InterceptionAttachment(interception_service)))
        .await
        .unwrap();
    context.mount(Arc::new(guest)).await.unwrap();

    let interceptor = interceptor
        .lock()
        .unwrap()
        .clone()
        .expect("guest interceptor should be registered");
    let callback = tokio::spawn(async move {
        interceptor
            .intercept_turn_input(
                "late-register".to_string(),
                ai::TurnInput {
                    visible_text: "late".to_string(),
                },
            )
            .await
    });
    tokio::task::spawn_blocking(move || late_started_rx.recv())
        .await
        .unwrap()
        .unwrap();
    assert!(late_live.load(Ordering::SeqCst));

    let gate = gate
        .lock()
        .unwrap()
        .clone()
        .expect("tool registration should expose the activation gate");
    let shutdown_context = context.clone();
    let shutdown = tokio::spawn(async move { shutdown_context.shutdown().await });
    tokio::time::timeout(std::time::Duration::from_secs(1), async {
        while gate.is_accepting() {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("retirement should close callback admission");
    let recovery_raced_callback = tokio::time::timeout(
        std::time::Duration::from_millis(50),
        recovery_started.notified(),
    )
    .await
    .is_ok();

    let (released, changed) = &*release_late;
    *released.lock().unwrap() = true;
    changed.notify_all();
    callback
        .await
        .expect("guest callback task should settle")
        .expect("accepted guest callback should complete");
    tokio::time::timeout(std::time::Duration::from_secs(2), shutdown)
        .await
        .expect("retirement should settle after the accepted callback")
        .expect("shutdown task should not panic");

    assert!(
        !recovery_raced_callback,
        "recovery must wait for the accepted interceptor callback"
    );
    assert!(!late_live.load(Ordering::SeqCst));
    assert_eq!(late_retirements.load(Ordering::SeqCst), 1);
    assert_eq!(runtime.live_instance_count(), 0);
}
