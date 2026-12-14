mod supervision;
mod tui;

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
    DiagnosticStage as ContextDiagnosticStage, UseGate,
};
use semver::Version;

use crate::{
    AGENT_RUNTIME_SERVICE, AgentRuntimeService, CarrierStage, Frontend, GuestInterceptor,
    HumanCommandRegistration, HumanCommandsService, Package, PluginRuntime,
    SessionObservationRegistration, SessionObservationService,
};

pub(crate) const VALID_COMPONENT: &str = include_str!("carrier_tests/testdata/valid_component.wat");

const SPINNING_ACTIVATION: &str = include_str!("carrier_tests/testdata/spinning_activation.wat");

const TRAPPING_ACTIVATION: &str = include_str!("carrier_tests/testdata/trapping_activation.wat");

const SPINNING_INSTANTIATION: &str =
    include_str!("carrier_tests/testdata/spinning_instantiation.wat");

const MISSING_EXPORT_WITH_TRAPPING_START: &str = r"
(component
  (core module $module
    (func $start unreachable)
    (start $start))
  (core instance $instance (instantiate $module)))
";

const OVERSIZED_MEMORY_GROWTH: &str =
    include_str!("carrier_tests/testdata/oversized_memory_growth.wat");

const IMPORTING_COMPONENT: &str = include_str!("carrier_tests/testdata/importing_component.wat");

const OPERATION_CONTEXT_COMPONENT: &str =
    include_str!("carrier_tests/testdata/operation_context_component.wat");
const INITIALIZER_OPERATION_CONTEXT_COMPONENT: &str =
    include_str!("carrier_tests/testdata/initializer_operation_context_component.wat");

static PROMPT_CONTEXT_COMPONENT: std::sync::LazyLock<Vec<u8>> =
    std::sync::LazyLock::new(|| mimir_test_support::guest("prompt_context"));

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
    generation: u64,
    plugin_id: String,
    name: String,
    callback: Option<crate::GuestHumanCommandCallback>,
    guest: Option<GuestInterceptor>,
    gate: Option<UseGate>,
}

struct InterceptionAttachment(crate::AgentInterceptionService);

#[async_trait]
impl Component for InterceptionAttachment {
    fn spec(&self) -> ComponentSpec {
        ComponentSpec::new().provide(AGENT_RUNTIME_SERVICE)
    }

    async fn activate(&self, scope: ActivationScope) -> ComponentResult {
        scope
            .provide(
                AGENT_RUNTIME_SERVICE,
                AgentRuntimeService::new(
                    |_, _, _, _| Err("profile contribution is unused".to_string()),
                    |_, _| Err("run start is unused".to_string()),
                    || Err("capacity is unused".to_string()),
                    unused_observation_service(),
                    self.0.clone(),
                ),
            )
            .await?;
        Ok(())
    }
}
struct CombinedAgentRuntimeAttachment(SessionObservationService, crate::AgentInterceptionService);

#[async_trait]
impl Component for CombinedAgentRuntimeAttachment {
    fn spec(&self) -> ComponentSpec {
        ComponentSpec::new().provide(AGENT_RUNTIME_SERVICE)
    }

    async fn activate(&self, scope: ActivationScope) -> ComponentResult {
        scope
            .provide(
                AGENT_RUNTIME_SERVICE,
                AgentRuntimeService::new(
                    |_, _, _, _| Err("profile contribution is unused".to_string()),
                    |_, _| Err("run start is unused".to_string()),
                    || Err("capacity is unused".to_string()),
                    self.0.clone(),
                    self.1.clone(),
                ),
            )
            .await?;
        Ok(())
    }
}

fn unused_interception_service() -> crate::AgentInterceptionService {
    crate::AgentInterceptionService::new(|_, _, _, _, _, _, _| {
        Err("guest interception registration is not expected".to_string())
    })
}

fn unused_observation_service() -> SessionObservationService {
    SessionObservationService::new(|_, _, _| {
        Err("guest observation registration is not expected".to_string())
    })
}

struct CarrierCatalogTool {
    contract: mimir_tools::ToolContract,
    permission: mimir_tools::PermissionLevel,
    on_drop: Option<Arc<dyn Fn() + Send + Sync>>,
}

impl CarrierCatalogTool {
    fn from_descriptor(
        descriptor: &crate::ToolCatalogDescriptor,
        on_drop: Option<Arc<dyn Fn() + Send + Sync>>,
    ) -> Self {
        Self {
            contract: mimir_tools::ToolContract {
                name: descriptor.name.clone(),
                summary: descriptor.summary.clone(),
                usage: descriptor.usage.clone(),
                schema: serde_json::json!({"type": "object"}),
                examples: descriptor.examples.clone(),
                recovery: descriptor.recovery.clone(),
            },
            permission: match descriptor.permission_level {
                crate::tool_catalog::PermissionLevel::None => mimir_tools::PermissionLevel::None,
                crate::tool_catalog::PermissionLevel::ReadOnly => {
                    mimir_tools::PermissionLevel::ReadOnly
                }
                crate::tool_catalog::PermissionLevel::Write => mimir_tools::PermissionLevel::Write,
                crate::tool_catalog::PermissionLevel::Execute => {
                    mimir_tools::PermissionLevel::Execute
                }
            },
            on_drop,
        }
    }

    fn named(name: &str) -> Self {
        Self {
            contract: mimir_tools::ToolContract {
                name: name.to_string(),
                summary: name.to_string(),
                usage: name.to_string(),
                schema: serde_json::json!({"type": "object"}),
                examples: Vec::new(),
                recovery: String::new(),
            },
            permission: mimir_tools::PermissionLevel::ReadOnly,
            on_drop: None,
        }
    }
}

impl Drop for CarrierCatalogTool {
    fn drop(&mut self) {
        if let Some(on_drop) = self.on_drop.take() {
            on_drop();
        }
    }
}

#[async_trait]
impl mimir_tools::Tool for CarrierCatalogTool {
    fn name(&self) -> &str {
        &self.contract.name
    }

    fn input_schema(&self) -> serde_json::Value {
        self.contract.schema.clone()
    }

    fn permission_level(&self) -> mimir_tools::PermissionLevel {
        self.permission
    }

    fn contract(&self) -> mimir_tools::ToolContract {
        self.contract.clone()
    }

    async fn execute(
        &self,
        _input: serde_json::Value,
        _context: &mimir_tools::ToolContext,
    ) -> mimir_tools::ToolResult {
        mimir_tools::ToolResult::error("carrier test catalog tool executes through its test broker")
    }
}

fn catalog_owner(name: &str) -> mimir_tools::ToolOwner {
    mimir_tools::ToolOwner::new(format!("test.{name}"))
}

// Carrier fixtures inherit a tool context. Session selection is exercised by
// the CLI's real session-controller tests.
fn tool_callback_context() -> mimir_tools::ToolContext {
    mimir_tools::ToolContext {
        working_dir: std::path::PathBuf::from("."),
        session_id: "carrier-session".into(),
        cancel_token: tokio_util::sync::CancellationToken::new(),
        tool_call_id: Some("call-1".into()),
        invocation_id: None,
        invocation_deadline: None,
        session_mode: mimir_types::SessionMode::default(),
        tool_runtime: mimir_tools::ToolRuntimeState::new(),
        extensions: mimir_tools::Extensions::default(),
    }
}

struct InheritedToolsOnly;
#[async_trait]
impl crate::session_control::SessionControl for InheritedToolsOnly {
    async fn drain(&self, _: bool) -> Result<Vec<String>, crate::session_control::SessionError> {
        panic!("fixture does not grant process frontend maintenance")
    }
    fn current(
        &self,
        _: &str,
    ) -> Result<Arc<dyn crate::session_control::PluginSession>, crate::session_control::SessionError>
    {
        unreachable!("inherited tool callback")
    }
    async fn catalog(
        &self,
        _: String,
        _: Option<bool>,
    ) -> Result<Vec<crate::session_control::ProviderChoice>, crate::session_control::SessionError>
    {
        Ok(Vec::new())
    }
    async fn list(
        &self,
        _: Option<String>,
        _: Option<String>,
    ) -> Result<crate::session_control::SessionPage, crate::session_control::SessionError> {
        unreachable!("inherited tool callback")
    }
    async fn create_with_summary(
        &self,
        _: String,
        _: crate::session_control::ConfigurationChange,
        _: Option<bool>,
        _: crate::session_control::SummaryDefault,
    ) -> Result<Arc<dyn crate::session_control::PluginSession>, crate::session_control::SessionError>
    {
        unreachable!("inherited tool callback")
    }
    async fn open_with_summary(
        &self,
        _: String,
        _: Option<bool>,
        _: crate::session_control::SummaryDefault,
    ) -> Result<Arc<dyn crate::session_control::PluginSession>, crate::session_control::SessionError>
    {
        unreachable!("inherited tool callback")
    }
    async fn delete(&self, _: String) -> Result<(), crate::session_control::SessionError> {
        unreachable!("inherited tool callback")
    }
}

struct ToolCatalogAttachment(crate::ToolCatalogService);

#[async_trait]
impl Component for ToolCatalogAttachment {
    fn spec(&self) -> ComponentSpec {
        ComponentSpec::new()
            .provide(crate::TOOL_CATALOG_SERVICE)
            .provide(crate::session_control::SESSION_CONTROL_SERVICE)
    }

    async fn activate(&self, scope: ActivationScope) -> ComponentResult {
        scope
            .provide(crate::TOOL_CATALOG_SERVICE, self.0.clone())
            .await?;
        scope
            .provide(
                crate::session_control::SESSION_CONTROL_SERVICE,
                crate::session_control::SessionControlService(Arc::new(InheritedToolsOnly)),
            )
            .await?;
        Ok(())
    }
}

pub(crate) fn package(root: &Path, id: &str, source: &[u8]) -> Package {
    let package_path = root.join(id);
    fs::create_dir_all(&package_path).unwrap();
    let artifact = package_path.join("plugin.wasm");
    fs::write(&artifact, source).unwrap();
    Package {
        lifetime: crate::PluginLifetime::Session,
        id: id.to_owned(),
        version: Version::new(1, 0, 0),
        artifact,
        frontends: Frontend::ALL.to_vec(),

        configuration: None,

        configuration_schema: None,
        manifest_path: package_path.join(crate::MANIFEST_FILE_NAME),
        package_path,
        metadata: crate::PackageMetadata::default(),
        services: crate::PackageServices::default(),
    }
}

struct ProviderCatalogAttachment(crate::ProviderCatalogService);

#[async_trait]
impl Component for ProviderCatalogAttachment {
    fn spec(&self) -> ComponentSpec {
        ComponentSpec::new().provide(crate::PROVIDER_CATALOG_SERVICE)
    }

    async fn activate(&self, scope: ActivationScope) -> ComponentResult {
        scope
            .provide(crate::PROVIDER_CATALOG_SERVICE, self.0.clone())
            .await?;
        Ok(())
    }
}

static AGENT_INTERCEPTOR_GUEST: std::sync::LazyLock<Vec<u8>> =
    std::sync::LazyLock::new(|| mimir_test_support::guest("agent_interceptor"));

static TOOL_CATALOG_GUEST: std::sync::LazyLock<Vec<u8>> =
    std::sync::LazyLock::new(|| mimir_test_support::guest("tool_catalog"));

static HUMAN_COMMAND_GUEST: std::sync::LazyLock<Vec<u8>> =
    std::sync::LazyLock::new(|| mimir_test_support::guest("human_command"));

static PROVIDER_CONTRIBUTION_GUEST: std::sync::LazyLock<Vec<u8>> =
    std::sync::LazyLock::new(|| mimir_test_support::guest("provider_contribution"));

pub(crate) fn component(source: &str) -> Vec<u8> {
    wat::parse_str(source).unwrap()
}

#[test]
fn cache_shares_only_content_fingerprinted_compiled_artifacts() {
    let temp = tempfile::tempdir().unwrap();
    let bytes = component(VALID_COMPONENT);
    let first = package(temp.path(), "com.example.first", &bytes);
    let second = package(temp.path(), "com.example.second", &bytes);
    let runtime = PluginRuntime::new(None).unwrap();

    let first = runtime.compile(&first).unwrap();
    let second = runtime.compile(&second).unwrap();

    assert_eq!(first.fingerprint(), second.fingerprint());
    assert_eq!(runtime.cached_artifact_count(), 1);
    assert_eq!(runtime.compilation_count(), 1);
    let first = first.instantiate().unwrap();
    let second = second.instantiate().unwrap();
    assert_eq!(runtime.live_instance_count(), 0);
    drop(first);
    drop(second);
    assert_eq!(runtime.live_instance_count(), 0);
}

#[test]
fn compilation_and_linking_failures_are_distinct() {
    let temp = tempfile::tempdir().unwrap();
    let runtime = PluginRuntime::new(None).unwrap();

    let malformed = package(temp.path(), "com.example.compile", b"not wasm");
    let error = runtime.compile(&malformed).unwrap_err();
    assert_eq!(error.stage, CarrierStage::Compilation);
    assert!(
        error
            .attributed()
            .starts_with("com.example.compile · compilation: ")
    );

    let importing = package(
        temp.path(),
        "com.example.link",
        &component(IMPORTING_COMPONENT),
    );
    let error = runtime.compile(&importing).unwrap_err();
    assert_eq!(error.stage, CarrierStage::Linking);
    assert!(error.message.contains("ambient-authority"));
    assert_eq!(runtime.live_instance_count(), 0);
}

#[test]
fn required_exports_are_linked_before_guest_initialization_runs() {
    let temp = tempfile::tempdir().unwrap();
    let runtime = PluginRuntime::new(None).unwrap();
    let missing = package(
        temp.path(),
        "com.example.missing-export",
        &component(MISSING_EXPORT_WITH_TRAPPING_START),
    );

    let error = runtime.compile(&missing).unwrap_err();

    assert_eq!(error.stage, CarrierStage::Linking);
    assert!(error.message.contains("lifecycle"), "{}", error.message);
    assert_eq!(runtime.live_instance_count(), 0);
}

#[tokio::test]
async fn activation_only_component_needs_no_inert_callback_exports() {
    let temp = tempfile::tempdir().unwrap();
    let runtime = PluginRuntime::new(None).unwrap();
    let package = package(
        temp.path(),
        "com.example.activation-only",
        &component(VALID_COMPONENT),
    );
    let guest = runtime.compile(&package).unwrap().instantiate().unwrap();
    let context = Context::new();
    context
        .mount(Arc::new(crate::FoundationHost::new(
            temp.path().join("storage"),
            Frontend::Headless,
            "fixture",
            temp.path(),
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

#[test]
fn superseded_observer_major_is_rejected_before_instantiation() {
    let temp = tempfile::tempdir().unwrap();
    let runtime = PluginRuntime::new(None).unwrap();
    let base = VALID_COMPONENT.trim().strip_suffix(')').unwrap();
    let source =
        format!("{base} (instance (export \"mimir:observations/session-observer@7.0.0\")))");
    let package = package(
        temp.path(),
        "com.example.retired-observer",
        &component(&source),
    );
    let error = runtime.compile(&package).unwrap_err();
    assert_eq!(error.stage, CarrierStage::Linking, "{error}");
    assert!(
        error
            .message
            .contains("mimir:observations/session-observer@7.0.0"),
        "{error}"
    );
    assert!(
        error
            .message
            .contains("supported compatible line: mimir:observations/session-observer@10.0.0"),
        "{error}"
    );
    assert_eq!(runtime.live_instance_count(), 0);
}

#[test]
fn malformed_optional_exports_reject_before_trapping_initializers_run() {
    let temp = tempfile::tempdir().unwrap();
    let runtime = PluginRuntime::new(None).unwrap();
    let mut cases = Vec::new();
    for (interface, function) in [
        ("human-command-handler", "get-handler"),
        ("lazy-skill-handler", "get-handler"),
        ("turn-input-handler", "intercept-turn-input"),
        ("model-request-handler", "intercept-model-request"),
        (
            "model-response-stream-handler",
            "intercept-model-response-stream",
        ),
        ("tool-pre-execution-handler", "intercept-tool-pre-execution"),
        ("tool-execution-handler", "intercept-tool-execution"),
        (
            "tool-post-execution-handler",
            "intercept-tool-post-execution",
        ),
        ("turn-stopping-handler", "intercept-turn-stopping"),
        ("shell-launch-handler", "intercept-shell-launch"),
        ("tui-input-handler", "input"),
    ] {
        let package = match interface {
            "human-command-handler" => "commands",
            "lazy-skill-handler" => "prompt",
            "tui-input-handler" => "tui",
            _ => "agent",
        };
        let version = match package {
            "commands" => "4.0.0",
            "prompt" => "3.0.0",
            "tui" => "9.0.0",
            "agent" => "7.0.0",
            _ => "2.0.0",
        };
        let interface = format!("mimir:{package}/{interface}@{version}");
        cases.push((format!(r#"(instance (export "{interface}"))"#), function));
        cases.push((
            format!(
                r#"(func $wrong (result u32) (canon lift (core func $instance "wrong")))
            (instance (export "{interface}") (export "{function}" (func $wrong)))"#
            ),
            function,
        ));
    }
    cases.push((
        r#"(instance (export "mimir:observations/session-observer@10.0.0"))"#.into(),
        "observe",
    ));
    for (export, expected) in cases {
        let base = VALID_COMPONENT.trim().strip_suffix(')').unwrap().replace(
            r#"(import "host" "drop-context" (func $drop-context (param i32)))"#,
            r#"(import "host" "drop-context" (func $drop-context (param i32)))
            (func (export "wrong") (result i32) i32.const 0) (func $start unreachable) (start $start)"#,
        );
        let source = format!("{base} {export})");
        let package = package(
            temp.path(),
            "com.example.invalid-callback",
            &component(&source),
        );
        let error = runtime.compile(&package).unwrap_err();
        assert_eq!(error.stage, CarrierStage::Linking, "{error}");
        assert!(error.message.contains(expected), "{error}");
        assert_eq!(runtime.live_instance_count(), 0);
    }
}

#[tokio::test]
async fn foundation_import_is_the_only_service_declaration_and_waits_for_host_scope() {
    let temp = tempfile::tempdir().unwrap();
    let runtime = PluginRuntime::new(None).unwrap();
    let bytes = component(OPERATION_CONTEXT_COMPONENT);

    let declared = package(temp.path(), "com.example.declared", &bytes);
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
    let failure = mount.failure().await;
    assert!(failure.is_none(), "{failure:#?}");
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
async fn guest_initializers_cannot_forge_an_invocation_context() {
    let temp = tempfile::tempdir().unwrap();
    let runtime = PluginRuntime::new(None).unwrap();
    let package = package(
        temp.path(),
        "com.example.initializer",
        &component(INITIALIZER_OPERATION_CONTEXT_COMPONENT),
    );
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
    let failure = mount.failure().await;
    assert!(
        failure.is_some(),
        "initializer must not invent a borrowed call context"
    );
    assert_eq!(runtime.live_instance_count(), 0);

    context.shutdown().await;
    assert_eq!(runtime.live_instance_count(), 0);
}

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "this regression keeps its setup, lifecycle transitions, and observable assertions together"
)]
async fn prompt_context_wit_adapter_matches_native_registry_semantics() {
    use mimir_tools::prompt_context::{
        PromptContextRegistry, PromptLayer, PromptOwner, PromptSectionSpec, PromptStability,
        SkillDescriptor,
    };

    let temp = tempfile::tempdir().unwrap();
    let runtime = PluginRuntime::new(None).unwrap();
    let package = package(
        temp.path(),
        "com.example.prompt-context",
        PROMPT_CONTEXT_COMPONENT.as_slice(),
    );
    let guest = runtime.compile(&package).unwrap().instantiate().unwrap();

    let registry = PromptContextRegistry::new();
    let context = Context::new();
    context
        .mount(Arc::new(crate::FoundationHost::new(
            temp.path().join("storage"),
            Frontend::Headless,
            "fixture",
            temp.path(),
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
                listing: mimir_tools::prompt_context::SkillListing::Listed,
                layer: PromptLayer::Plugin,
                order: 9,
            },
            Arc::new(|_, _| Box::pin(std::future::ready(Ok("guest body".to_string())))),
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
                listing: mimir_tools::prompt_context::SkillListing::Unlisted,
                layer: PromptLayer::Plugin,
                order: 9,
            },
            Arc::new(|_, _| Box::pin(std::future::ready(Ok("new guest body".to_string())))),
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
    assert_eq!(actual_skill.short_name(), "deploy");
    assert_eq!(
        actual_skill.listing(),
        mimir_tools::prompt_context::SkillListing::Unlisted
    );
    assert_eq!(actual_skill.generation(), expected_skill.generation());
    assert_eq!(
        actual_skill
            .load_body(mimir_tools::prompt_context::SkillLoadContext::unbounded())
            .await
            .unwrap(),
        expected_skill
            .load_body(mimir_tools::prompt_context::SkillLoadContext::unbounded())
            .await
            .unwrap()
    );

    assert_eq!(
        actual_skill
            .load_document(
                "related.md",
                mimir_tools::prompt_context::SkillLoadContext::unbounded(),
            )
            .await
            .unwrap_err(),
        "deploy has no related file related.md"
    );

    let deadline_error = actual_skill
        .load_document(
            "wait-cancel",
            mimir_tools::prompt_context::SkillLoadContext::unbounded()
                .with_deadline(tokio::time::Instant::now()),
        )
        .await
        .unwrap_err();
    assert!(deadline_error.contains("deadline"), "{deadline_error}");
    assert!(mount.failure().await.is_none());

    let cancellation_context = mimir_tools::prompt_context::SkillLoadContext::unbounded();
    let canceller = cancellation_context.cancellation().clone();
    let cancellation_task = tokio::spawn(async move {
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        canceller.cancel();
    });
    let cancellation_error = actual_skill
        .load_document("wait-cancel", cancellation_context)
        .await
        .unwrap_err();
    cancellation_task.await.unwrap();
    assert!(
        cancellation_error.contains("cancelled"),
        "{cancellation_error}"
    );
    assert!(mount.failure().await.is_none());
    assert_eq!(actual_skill.generation(), expected_skill.generation());

    let trap_error = actual_skill
        .load_document(
            "trap",
            mimir_tools::prompt_context::SkillLoadContext::unbounded(),
        )
        .await
        .unwrap_err();
    assert!(trap_error.contains("trap"), "{trap_error}");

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
    let runtime = PluginRuntime::new(None).unwrap();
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
    context
        .mount(Arc::new(crate::FoundationHost::new(
            temp.path().join("storage"),
            Frontend::Headless,
            "fixture",
            temp.path(),
            mimir_tools::prompt_context::PromptContextRegistry::new(),
        )))
        .await
        .unwrap();

    let failed = context.mount(Arc::new(trapping)).await.unwrap();
    let sibling = context.mount(Arc::new(sibling)).await.unwrap();

    let failure = failed.failure().await.unwrap();
    assert_eq!(failure.len(), 1);
    assert_eq!(failure[0].stage(), ContextDiagnosticStage::Activation);
    assert!(
        (failure[0].message().contains("trapped") || failure[0].message().contains("unreachable"))
    );
    assert!(sibling.failure().await.is_none());
    assert_eq!(runtime.live_instance_count(), 1);

    context.shutdown().await;
    assert_eq!(runtime.live_instance_count(), 0);
}

#[tokio::test]
async fn nonterminating_activation_deadline_is_sibling_isolated() {
    let temp = tempfile::tempdir().unwrap();
    let runtime =
        PluginRuntime::with_activation_timeout(std::time::Duration::from_millis(20)).unwrap();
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
    context
        .mount(Arc::new(crate::FoundationHost::new(
            temp.path().join("storage"),
            Frontend::Headless,
            "fixture",
            temp.path(),
            mimir_tools::prompt_context::PromptContextRegistry::new(),
        )))
        .await
        .unwrap();

    let failed = tokio::time::timeout(
        std::time::Duration::from_secs(2),
        context.mount(Arc::new(spinning)),
    )
    .await
    .expect("deadline must settle activation")
    .unwrap();
    let sibling = context.mount(Arc::new(sibling)).await.unwrap();

    let failure = failed.failure().await.unwrap();
    assert_eq!(failure[0].stage(), ContextDiagnosticStage::Activation);
    assert!(failure[0].message().contains("deadline reached"));
    assert!(sibling.failure().await.is_none());
    assert_eq!(runtime.live_instance_count(), 1);

    context.shutdown().await;
    assert_eq!(runtime.live_instance_count(), 0);
}
#[tokio::test]
async fn current_guest_receives_coarse_mode_observations() {
    use crate::session_observation::{Event, Mode, ModeSelected};

    let temp = tempfile::tempdir().unwrap();
    let runtime = PluginRuntime::new(None).unwrap();
    let package = package(
        temp.path(),
        "com.example.coarse-mode-observer",
        &mimir_test_support::guest("session_observer"),
    );
    let captured = Arc::new(Mutex::new(None));
    let registered = Arc::clone(&captured);
    let observations = SessionObservationService::new(move |_, _, observer| {
        *registered.lock().unwrap() = Some(observer);
        Ok(SessionObservationRegistration::new(|| async { Ok(()) }))
    });
    let context = Context::new();
    context
        .mount(Arc::new(crate::FoundationHost::new(
            temp.path().join("storage"),
            Frontend::Headless,
            "fixture",
            temp.path(),
            mimir_tools::prompt_context::PromptContextRegistry::new(),
        )))
        .await
        .unwrap();
    context
        .mount(Arc::new(CombinedAgentRuntimeAttachment(
            observations,
            unused_interception_service(),
        )))
        .await
        .unwrap();
    let guest = runtime
        .compile(&package)
        .unwrap()
        .instantiate_with_configuration("coarse-mode".into())
        .unwrap();
    let mount = context.mount(Arc::new(guest)).await.unwrap();
    assert!(mount.failure().await.is_none());
    let observer = captured.lock().unwrap().take().unwrap();
    let mut sequence = 0;
    for mode in [Mode::Build, Mode::Plan] {
        for previous_mode in [None, Some(Mode::Build), Some(Mode::Plan)] {
            sequence += 1;
            observer
                .observe(crate::GuestObservation {
                    sequence,
                    source: crate::GuestObservationSource {
                        session_id: "session".into(),
                        run_id: "run".into(),
                        agent_id: "parent".into(),
                        parent_agent_id: None,
                        turn: Some(1),
                        model_attempt: None,
                        tool_call_id: None,
                    },
                    event: Event::ModeSelected(ModeSelected {
                        mode,
                        previous_mode,
                    }),
                })
                .await
                .unwrap();
        }
    }
    assert_eq!(runtime.delivered_observation_count(), 6);
    context.shutdown().await;
    assert_eq!(runtime.live_instance_count(), 0);
}

#[tokio::test]
async fn dropping_spinning_observation_interrupts_the_actor_and_allows_recovery() {
    let temp = tempfile::tempdir().unwrap();
    let runtime = PluginRuntime::new(None).unwrap();
    let package = package(
        temp.path(),
        "com.example.spinning-observer",
        &mimir_test_support::guest("session_observer"),
    );
    let captured = Arc::new(Mutex::new(None));
    let registered = captured.clone();
    let observations = SessionObservationService::new(move |_, _, observer| {
        *registered.lock().unwrap() = Some(observer);
        Ok(SessionObservationRegistration::new(|| async { Ok(()) }))
    });
    let context = Context::new();
    context
        .mount(Arc::new(crate::FoundationHost::new(
            temp.path().join("storage"),
            Frontend::Headless,
            "fixture",
            temp.path(),
            mimir_tools::prompt_context::PromptContextRegistry::new(),
        )))
        .await
        .unwrap();
    context
        .mount(Arc::new(CombinedAgentRuntimeAttachment(
            observations,
            unused_interception_service(),
        )))
        .await
        .unwrap();
    let guest = Arc::new(
        runtime
            .compile(&package)
            .unwrap()
            .instantiate_with_configuration("spin".into())
            .unwrap(),
    );
    let mount = context.mount(guest.clone()).await.unwrap();
    let mounted = Arc::new(mount);
    guest.bind_mount(&mounted);
    let observer = captured.lock().unwrap().take().unwrap();
    let observation = crate::GuestObservation {
        sequence: 1,
        source: crate::GuestObservationSource {
            session_id: "session".into(),
            run_id: "run".into(),
            agent_id: "agent".into(),
            parent_agent_id: None,
            turn: None,
            model_attempt: None,
            tool_call_id: None,
        },
        event: crate::session_observation::Event::Status(crate::session_observation::Status {
            text: "spin".into(),
        }),
    };
    assert!(
        tokio::time::timeout(
            std::time::Duration::from_millis(100),
            observer.observe(observation)
        )
        .await
        .is_err()
    );
    // The production observation broker diagnoses dropped delivery as carrier loss.
    tokio::time::timeout(
        std::time::Duration::from_secs(2),
        mounted.carrier_failed("observation delivery deadline elapsed"),
    )
    .await
    .unwrap();
    assert_eq!(runtime.delivered_observation_count(), 0);
    assert_eq!(runtime.live_instance_count(), 0);
    context.shutdown().await;
}

#[tokio::test]
async fn scoped_guest_initialization_obeys_deadline_and_recovers_effect() {
    let temp = tempfile::tempdir().unwrap();
    let runtime =
        PluginRuntime::with_activation_timeout(std::time::Duration::from_millis(20)).unwrap();
    let spinning = package(
        temp.path(),
        "com.example.initializer-deadline",
        &component(SPINNING_INSTANTIATION),
    );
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
    assert!(failure[0].message().contains("deadline reached"));
    assert_eq!(runtime.live_instance_count(), 0);

    context.shutdown().await;
    assert_eq!(runtime.live_instance_count(), 0);
}

#[tokio::test]
async fn activation_memory_limit_is_diagnostic_and_sibling_isolated() {
    let temp = tempfile::tempdir().unwrap();
    let runtime = PluginRuntime::new(None).unwrap();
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
    // Guest configuration is not authority to raise the host ceiling.
    let growing = runtime
        .compile(&growing)
        .unwrap()
        .instantiate_with_configuration(r#"{"memoryLimitMiB":256}"#.into())
        .unwrap();
    let raised = package(
        temp.path(),
        "com.example.raised-memory",
        &component(OVERSIZED_MEMORY_GROWTH),
    );
    let raised = runtime
        .compile(&raised)
        .unwrap()
        .with_memory_limit(crate::GuestMemoryLimit::try_from(1024).unwrap())
        .instantiate()
        .unwrap();
    let sibling = runtime.compile(&sibling).unwrap().instantiate().unwrap();
    let context = Context::new();
    context
        .mount(Arc::new(crate::FoundationHost::new(
            temp.path().join("storage"),
            Frontend::Headless,
            "fixture",
            temp.path(),
            mimir_tools::prompt_context::PromptContextRegistry::new(),
        )))
        .await
        .unwrap();

    let failed = context.mount(Arc::new(growing)).await.unwrap();
    let sibling = context.mount(Arc::new(sibling)).await.unwrap();
    let raised = context.mount(Arc::new(raised)).await.unwrap();

    let failure = failed.failure().await.unwrap();
    assert_eq!(failure[0].stage(), ContextDiagnosticStage::Activation);
    assert!(failure[0].message().contains("memory"));
    assert!(sibling.failure().await.is_none());
    assert!(raised.failure().await.is_none());
    assert_eq!(runtime.live_instance_count(), 2);

    context.shutdown().await;
    assert_eq!(runtime.live_instance_count(), 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn retirement_interrupts_an_inflight_guest_call_and_reaches_quiescence() {
    let temp = tempfile::tempdir().unwrap();
    let runtime = PluginRuntime::new(None).unwrap();
    let spinning = package(
        temp.path(),
        "com.example.cancelled",
        &component(SPINNING_ACTIVATION),
    );
    let spinning = runtime.compile(&spinning).unwrap().instantiate().unwrap();
    let context = Context::new();
    context
        .mount(Arc::new(crate::FoundationHost::new(
            temp.path().join("storage"),
            Frontend::Headless,
            "fixture",
            temp.path(),
            mimir_tools::prompt_context::PromptContextRegistry::new(),
        )))
        .await
        .unwrap();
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
#[expect(
    clippy::too_many_lines,
    reason = "this regression keeps its setup, lifecycle transitions, and observable assertions together"
)]
async fn poisoned_human_command_instance_withdraws_only_its_mount() {
    let temp = tempfile::tempdir().unwrap();
    let runtime = PluginRuntime::new(None).unwrap();
    let failed_package = package(
        temp.path(),
        "com.example.failed-command",
        HUMAN_COMMAND_GUEST.as_slice(),
    );
    let sibling_package = package(
        temp.path(),
        "com.example.sibling-command",
        HUMAN_COMMAND_GUEST.as_slice(),
    );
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
        generation: 0,
        plugin_id: "native".to_string(),
        name: "native-command".to_string(),
        callback: None,
        guest: None,
        gate: None,
    }]));
    let captured_commands = Arc::clone(&commands);
    let next_generation = Arc::new(AtomicUsize::new(0));
    let generations = Arc::clone(&next_generation);
    let service = HumanCommandsService::new(
        move |plugin_id, _, handler_id, descriptor, _, guest, gate, _| {
            let generation = generations.fetch_add(1, Ordering::SeqCst) as u64 + 1;
            let name = descriptor.name;
            captured_commands.lock().unwrap().push(CapturedCommand {
                generation,
                plugin_id: plugin_id.clone(),
                name: name.clone(),
                callback: Some(handler_id),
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
    let failed = Arc::new(failed_mount);
    failed_component.bind_mount(&failed);
    let sibling_mount = context.mount(sibling_component.clone()).await.unwrap();
    let sibling = Arc::new(sibling_mount);
    sibling_component.bind_mount(&sibling);
    assert_eq!(runtime.live_instance_count(), 2);

    let failed_command = commands
        .lock()
        .unwrap()
        .iter()
        .find(|entry| entry.plugin_id == failed_package.id && entry.name == "echo")
        .cloned()
        .unwrap();
    let failed_guest = failed_command.guest.unwrap();
    let failed_gate = failed_command.gate.unwrap();
    let deadline_error = {
        let _use = failed_gate.acquire().unwrap();
        failed_guest
            .execute_accepted_command(
                failed_command.callback.unwrap(),
                failed_command.generation,
                "echo".to_string(),
                "wait-cancel".to_string(),
                crate::HumanCommandInvocation {
                    id: "deadline-command".into(),
                    session_id: None,
                    deadline: Some(
                        tokio::time::Instant::now() + std::time::Duration::from_millis(20),
                    ),
                },
            )
            .await
            .unwrap_err()
    };
    assert!(
        deadline_error.contains("deadline reached"),
        "{deadline_error}"
    );
    assert!(failed.failure().await.is_none());

    let first = {
        let _use = failed_gate.acquire().unwrap();
        failed_guest
            .execute_accepted_command(
                failed_command.callback.unwrap(),
                failed_command.generation,
                "echo".to_string(),
                "trap-once".to_string(),
                crate::HumanCommandInvocation {
                    id: "trap-command".into(),
                    session_id: None,
                    deadline: None,
                },
            )
            .await
    };
    let first = first.unwrap_err();
    assert!(first.contains("trap"), "{first}");
    let second = {
        failed_guest
            .execute_accepted_command(
                failed_command.callback.unwrap(),
                failed_command.generation,
                "echo".to_string(),
                "after-trap".to_string(),
                crate::HumanCommandInvocation {
                    id: "after-trap-command".into(),
                    session_id: None,
                    deadline: None,
                },
            )
            .await
    };
    let second = second.unwrap_err();
    assert!(
        second.contains("guest Activation carrier has failed"),
        "{second}"
    );
    assert!(
        second.contains("trap"),
        "the original failure was lost: {second}"
    );
    drop(failed_guest);
    let failure = tokio::time::timeout(std::time::Duration::from_secs(2), async {
        loop {
            if let Some(failure) = failed.failure().await {
                break failure;
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("poisoned command instance should fail its owner mount");
    assert_eq!(failure[0].stage(), ContextDiagnosticStage::Carrier);
    assert!(sibling.failure().await.is_none());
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
            .execute_accepted_command(
                sibling_command.callback.unwrap(),
                sibling_command.generation,
                "echo".to_string(),
                "survives".to_string(),
                crate::HumanCommandInvocation {
                    id: "sibling-command".into(),
                    session_id: None,
                    deadline: None,
                },
            )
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
async fn carrier_fatal_loss_withdraws_only_that_mount_before_teardown() {
    use mimir_tools::prompt_context::{PromptContextRegistry, PromptStability};

    let temp = tempfile::tempdir().unwrap();
    let runtime = PluginRuntime::new(None).unwrap();
    let bytes = PROMPT_CONTEXT_COMPONENT.as_slice();
    let failed_package = package(temp.path(), "com.example.failed", bytes);
    let sibling_package = package(temp.path(), "com.example.sibling", bytes);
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
#[expect(
    clippy::too_many_lines,
    reason = "this regression keeps its setup, lifecycle transitions, and observable assertions together"
)]
async fn real_guest_registers_and_executes_every_agent_interception_point() {
    use crate::agent_types as ai;

    fn null_json() -> ai::JsonValue {
        ai::JsonValue {
            root: 0,
            nodes: vec![crate::json_types::JsonNode::Null],
        }
    }

    let temp = tempfile::tempdir().unwrap();
    let runtime = PluginRuntime::new(None).unwrap();
    let guest_package = package(
        temp.path(),
        "com.example.agent-interceptor",
        AGENT_INTERCEPTOR_GUEST.as_slice(),
    );
    let guest = runtime
        .compile(&guest_package)
        .unwrap()
        .instantiate()
        .unwrap();

    let captured = Arc::new(Mutex::new(Vec::new()));
    let registered = Arc::clone(&captured);
    let service = crate::AgentInterceptionService::new(
        move |plugin_id, activation, callback_id, handler_id, point, placement, interceptor| {
            registered.lock().unwrap().push((
                plugin_id,
                activation,
                callback_id,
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
        .mount(Arc::new(CombinedAgentRuntimeAttachment(
            SessionObservationService::new(|_, _, _| {
                Ok(SessionObservationRegistration::new(|| async { Ok(()) }))
            }),
            service,
        )))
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
            .map(|(_, _, _, _, point, placement, _)| format!("{point:?}:{placement:?}"))
            .collect::<Vec<_>>(),
        [
            "Point::TurnInput:Placement::Normal",
            "Point::ModelRequest:Placement::Normal",
            "Point::ModelResponseStream:Placement::Normal",
            "Point::ModelResponseStream:Placement::Normal",
            "Point::ToolPreExecution:Placement::Normal",
            "Point::ToolExecution:Placement::Normal",
            "Point::ToolExecution:Placement::Normal",
            "Point::ToolPostExecution:Placement::Normal",
            "Point::TurnStopping:Placement::Normal",
        ]
    );

    assert_eq!(
        registrations
            .iter()
            .map(|(_, _, callback_id, _, _, _, _)| callback_id.as_str())
            .collect::<Vec<_>>(),
        [
            "turn-input",
            "model-request",
            "model-response-stream",
            "model-response-stream-inner",
            "tool-pre-execution",
            "tool-execution",
            "tool-execution-inner",
            "tool-post-execution",
            "turn-stopping",
        ]
    );

    assert_eq!(
        runtime.live_instance_count(),
        1,
        "one activation owns exactly one Component instance regardless of handler count",
    );

    let (tool_outer_id, tool_outer) = (registrations[5].3, registrations[5].6.clone());
    let (tool_inner_id, tool_inner) = (registrations[6].3, registrations[6].6.clone());
    assert_ne!(tool_outer_id, tool_inner_id);
    let tool_outcome = tokio::time::timeout(
        std::time::Duration::from_secs(2),
        tool_outer.intercept_tool_execution(
            tool_outer_id,
            ai::ToolExecution {
                tool_call_id: "composed-call".into(),
                tool_name: "read_file".into(),
                input: null_json(),
            },
            Box::new(move |input| {
                Box::pin(async move {
                    tool_inner
                        .intercept_tool_execution(
                            tool_inner_id,
                            input,
                            Box::new(|_| {
                                Box::pin(async { panic!("the fixture replaces tool execution") })
                            }),
                            tool_callback_context(),
                        )
                        .await
                })
            }),
            tool_callback_context(),
        ),
    )
    .await
    .expect("tool-execution callback must not deadlock")
    .unwrap();
    assert_eq!(tool_outcome.content, "guest-tool-execution");
    let (spinning_handler_id, spinning_interceptor) = registrations
        .iter()
        .find(|(_, _, _, _, point, _, _)| *point == ai::Point::TurnInput)
        .map(|(_, _, _, handler_id, _, _, interceptor)| (*handler_id, interceptor.clone()))
        .expect("turn-input interceptor should be registered");

    for (plugin_id, activation, _callback_id, handler_id, point, _, interceptor) in registrations {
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
                let mut response = interceptor
                    .intercept_model_response_stream(
                        handler_id,
                        model_stream_next(vec![ai::ModelStreamEvent::MessageStop]),
                    )
                    .await
                    .unwrap();
                assert!(matches!(
                    response.events.recv().await,
                    Some(ai::ModelStreamEvent::MessageStop)
                ));
                assert!(response.events.recv().await.is_none());
                response.completion.await.unwrap().unwrap();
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
                    .intercept_tool_pre_execution(
                        handler_id,
                        pre_input("ask"),
                        tool_callback_context(),
                    )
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
                    .intercept_tool_pre_execution(
                        handler_id,
                        pre_input("deny"),
                        tool_callback_context(),
                    )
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
                    .intercept_tool_pre_execution(
                        handler_id,
                        pre_input("read_file"),
                        tool_callback_context(),
                    )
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
                        Box::new(|_| {
                            Box::pin(async { panic!("the fixture replaces tool execution") })
                        }),
                        tool_callback_context(),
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
                                display_content: vec![],
                                retry_policy: ai::ToolRetryPolicy::Retryable,
                                model_guidance: None,
                            },
                            context: Vec::new(),
                            turn: 2,
                            message_count: 3,
                        },
                        tool_callback_context(),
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
            ai::Point::ShellLaunch => unreachable!("the fixture registers no shell-launch handler"),
        }
    }

    let admitted_before_overlap = spinning_interceptor.admitted_call_count();
    let active_interceptor = spinning_interceptor.clone();
    let active_handler_id = spinning_handler_id;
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

    let mut queued = Vec::new();
    for _ in 1..64 {
        let queued_interceptor = spinning_interceptor.clone();
        let queued_handler_id = spinning_handler_id;
        queued.push(tokio::spawn(async move {
            queued_interceptor
                .intercept_turn_input(
                    queued_handler_id,
                    ai::TurnInput {
                        visible_text: "hello".to_string(),
                    },
                )
                .await
        }));
    }
    tokio::time::timeout(std::time::Duration::from_secs(1), async {
        while spinning_interceptor.available_actor_slots() != 0 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("the bounded activation actor queue should fill");
    assert_eq!(
        spinning_interceptor.admitted_call_count(),
        admitted_before_overlap + 1,
        "overlapping callbacks must wait without entering the guest"
    );

    let overflow_interceptor = spinning_interceptor.clone();
    let overflow_handler_id = spinning_handler_id;
    let overflow = tokio::spawn(async move {
        overflow_interceptor
            .intercept_turn_input(
                overflow_handler_id,
                ai::TurnInput {
                    visible_text: "overflow".to_string(),
                },
            )
            .await
    });
    tokio::task::yield_now().await;
    assert!(
        !overflow.is_finished(),
        "authoritative actor admission must backpressure instead of rejecting overflow"
    );
    overflow.abort();
    tokio::time::timeout(std::time::Duration::from_secs(1), overflow)
        .await
        .expect("cancelled overflow callback must settle")
        .expect_err("overflow callback should be cancelled");

    for queued in queued {
        queued.abort();
        tokio::time::timeout(std::time::Duration::from_secs(1), queued)
            .await
            .expect("a cancelled queued callback must settle before entering the guest")
            .expect_err("queued callback should be cancelled");
    }
    assert_eq!(
        spinning_interceptor.admitted_call_count(),
        admitted_before_overlap + 1,
        "cancelled queued callbacks must never enter the guest"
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

#[tokio::test]
async fn same_activation_model_continuations_compose_without_blocking() {
    use crate::agent_types as ai;

    let temp = tempfile::tempdir().unwrap();
    let runtime = PluginRuntime::new(None).unwrap();
    let guest_package = package(
        temp.path(),
        "com.example.agent-interceptor-failure",
        AGENT_INTERCEPTOR_GUEST.as_slice(),
    );
    let guest = runtime
        .compile(&guest_package)
        .unwrap()
        .instantiate()
        .unwrap();

    let captured = Arc::new(Mutex::new(Vec::new()));
    let registered = Arc::clone(&captured);
    let service =
        crate::AgentInterceptionService::new(move |_, _, _, handler_id, point, _, interceptor| {
            if point == ai::Point::ModelResponseStream {
                registered.lock().unwrap().push((handler_id, interceptor));
            }
            Ok(crate::AgentInterceptionRegistration::new(|| async {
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
        .mount(Arc::new(CombinedAgentRuntimeAttachment(
            SessionObservationService::new(|_, _, _| {
                Ok(SessionObservationRegistration::new(|| async { Ok(()) }))
            }),
            service,
        )))
        .await
        .unwrap();
    let mount = context.mount(Arc::new(guest)).await.unwrap();
    assert!(mount.failure().await.is_none());

    let mut registrations = std::mem::take(&mut *captured.lock().unwrap());
    assert_eq!(registrations.len(), 2);
    let (outer_id, outer) = registrations.remove(0);
    let (inner_id, inner) = registrations.remove(0);
    let mut response = tokio::time::timeout(
        std::time::Duration::from_secs(2),
        outer.intercept_model_response_stream(
            outer_id,
            Box::new(move || {
                Box::pin(async move {
                    inner
                        .intercept_model_response_stream(
                            inner_id,
                            model_stream_next(vec![ai::ModelStreamEvent::MessageStop]),
                        )
                        .await
                })
            }),
        ),
    )
    .await
    .expect("same-activation async continuation must not deadlock")
    .unwrap();
    assert!(matches!(
        response.events.recv().await,
        Some(ai::ModelStreamEvent::MessageStop)
    ));
    assert!(response.events.recv().await.is_none());
    response.completion.await.unwrap().unwrap();
    assert!(mount.failure().await.is_none());

    context.shutdown().await;
    assert_eq!(runtime.live_instance_count(), 0);
}

#[tokio::test]
async fn reused_continuation_is_rejected_without_consuming_another_call() {
    use crate::agent_types as ai;

    let temp = tempfile::tempdir().unwrap();
    let runtime = PluginRuntime::new(None).unwrap();
    let guest_package = package(
        temp.path(),
        "com.example.agent-interceptor-reused-next",
        AGENT_INTERCEPTOR_GUEST.as_slice(),
    );
    let guest = runtime
        .compile(&guest_package)
        .unwrap()
        .instantiate_with_configuration(r#"{"catchReusedModelNext":true}"#.to_string())
        .unwrap();

    let captured = Arc::new(Mutex::new(Vec::new()));
    let registered = Arc::clone(&captured);
    let service =
        crate::AgentInterceptionService::new(move |_, _, _, handler_id, point, _, interceptor| {
            if point == ai::Point::ModelResponseStream {
                registered.lock().unwrap().push((handler_id, interceptor));
            }
            Ok(crate::AgentInterceptionRegistration::new(|| async {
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
        .mount(Arc::new(CombinedAgentRuntimeAttachment(
            SessionObservationService::new(|_, _, _| {
                Ok(SessionObservationRegistration::new(|| async { Ok(()) }))
            }),
            service,
        )))
        .await
        .unwrap();
    let mount = context.mount(Arc::new(guest)).await.unwrap();
    assert!(mount.failure().await.is_none());

    let (handler_id, interceptor) = captured
        .lock()
        .unwrap()
        .last()
        .expect("configured continuation misuse handler should register")
        .clone();
    for _ in 0..2 {
        let mut response = interceptor
            .intercept_model_response_stream(handler_id, model_stream_next(Vec::new()))
            .await
            .unwrap();
        assert!(response.events.recv().await.is_none());
        response.completion.await.unwrap().unwrap();
    }
    assert!(mount.failure().await.is_none());

    context.shutdown().await;
    assert_eq!(runtime.live_instance_count(), 0);
}

#[tokio::test(flavor = "multi_thread")]
#[expect(
    clippy::too_many_lines,
    reason = "this regression keeps its setup, lifecycle transitions, and observable assertions together"
)]
async fn real_guest_tools_lower_descriptors_callbacks_and_nested_invocation_through_wit() {
    use crate::agent_types as ai;

    let temp = tempfile::tempdir().unwrap();
    let runtime = PluginRuntime::new(None).unwrap();
    let guest_package = package(
        temp.path(),
        "com.example.tool-catalog",
        TOOL_CATALOG_GUEST.as_slice(),
    );
    let guest = runtime
        .compile(&guest_package)
        .unwrap()
        .instantiate()
        .unwrap();

    let registrations = Arc::new(Mutex::new(Vec::new()));
    let captured = Arc::clone(&registrations);
    let catalog = mimir_tools::ToolCatalog::new();

    let native_echo = catalog
        .add(
            catalog_owner("native-echo"),
            Arc::new(CarrierCatalogTool::named("GuestEcho")),
        )
        .unwrap();
    let retirements = Arc::new(AtomicUsize::new(0));
    let retired = Arc::clone(&retirements);
    let invocations = Arc::new(AtomicUsize::new(0));
    let invoked = Arc::clone(&invocations);

    let (block_started, mut started_blocks) = tokio::sync::mpsc::unbounded_channel();

    let service = crate::ToolCatalogService::new(
        catalog.clone(),
        move |mutation, interceptor, _gate, _publication| {
            let predecessor = Arc::clone(&mutation.predecessor);
            let callback = mutation.callback;
            let expected_generation = mutation.expected.map(mimir_tools::ToolGeneration::get);
            let descriptor = mutation.descriptor;
            let retired = Arc::clone(&retired);
            let tool = CarrierCatalogTool::from_descriptor(
                &descriptor,
                Some(Arc::new(move || {
                    retired.fetch_add(1, Ordering::SeqCst);
                })),
            );
            captured.lock().unwrap().push((
                callback,
                descriptor,
                expected_generation,
                interceptor,
                Arc::clone(&predecessor),
            ));
            Ok((Arc::new(tool), predecessor))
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
        .mount(Arc::new(InterceptionAttachment(
            unused_interception_service(),
        )))
        .await
        .unwrap();
    let mount = context.mount(Arc::new(guest)).await.unwrap();
    assert_eq!(mount.failure().await, None);

    let registrations = std::mem::take(&mut *registrations.lock().unwrap());
    assert_eq!(registrations.len(), 7);
    assert_eq!(registrations[0].1.name, "GuestEcho");
    assert_eq!(registrations[0].2, Some(native_echo.generation().get()));
    assert_eq!(registrations[1].1.name, "GuestTemporary");
    assert_eq!(registrations[1].2, None);
    assert_eq!(registrations[2].1.name, "GuestNested");
    assert_eq!(registrations[2].2, None);
    assert_eq!(registrations[3].1.name, "GuestBlocking");
    assert_eq!(registrations[3].2, None);
    assert_eq!(registrations[4].1.name, "GuestSelfWithdraw");
    assert_eq!(registrations[4].2, None);

    assert_eq!(registrations[5].1.name, "GuestRetainSnapshot");
    assert_eq!(registrations[5].2, None);
    assert_eq!(registrations[6].1.name, "GuestUseRetainedSnapshot");
    assert_eq!(registrations[6].2, None);
    assert_eq!(
        retirements.load(Ordering::SeqCst),
        0,
        "Activation mutations remain live until owner recovery"
    );

    catalog
        .add(
            catalog_owner("host-target"),
            Arc::new(CarrierCatalogTool::named("HostTarget")),
        )
        .unwrap();
    catalog
        .add(
            catalog_owner("host-block"),
            Arc::new(CarrierCatalogTool::named("HostBlock")),
        )
        .unwrap();

    #[expect(
        clippy::default_trait_access,
        reason = "these defaults use transitive tool-context types without adding direct dependencies for a fixture"
    )]
    let tool_context = mimir_tools::ToolContext {
        working_dir: temp.path().to_path_buf(),
        session_id: "tool-catalog-wit".to_string(),
        cancel_token: Default::default(),
        tool_call_id: Some("guest-tool-1".to_string()),
        invocation_id: None,
        invocation_deadline: None,
        session_mode: Default::default(),
        tool_runtime: mimir_tools::ToolRuntimeState::default(),
        extensions: mimir_tools::Extensions::default(),
    };

    let mut invocation_context = tool_context.clone();
    invocation_context.extensions = tool_context.extensions.fork();
    tool_context.extensions.insert(crate::ToolInvocation::new(
        catalog.view().snapshot(),
        Vec::new(),
        invocation_context,
        move |tool, _input, context| {
            let invoked = Arc::clone(&invoked);
            let block_started = block_started.clone();
            async move {
                match tool.name() {
                    "HostTarget" | "GuestEcho" => {
                        invoked.fetch_add(1, Ordering::SeqCst);
                    }
                    "HostBlock" => {
                        let (release, released) = tokio::sync::oneshot::channel::<()>();
                        block_started.send(release).unwrap();
                        tokio::select! {
                            () = context.cancel_token.cancelled() => return Err("host invocation cancelled".into()),
                            result = released => result.expect("host callback released independently"),
                        }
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
                        nodes: vec![crate::json_types::JsonNode::Object(Vec::new())],
                    },
                    presentation: None,
                    display_content: vec![],
                    retry_policy: ai::ToolRetryPolicy::Retryable,
                    model_guidance: None,
                })
            }
        },
    ));

    tool_context.extensions.insert(
        registrations[0]
            .4
            .lock()
            .unwrap()
            .clone()
            .expect("takeover should retain its pinned predecessor"),
    );
    let input = ai::ToolExecution {
        tool_call_id: "guest-tool-1".to_string(),
        tool_name: "GuestEcho".to_string(),
        input: ai::JsonValue {
            root: 0,
            nodes: vec![crate::json_types::JsonNode::Object(Vec::new())],
        },
    };
    let guest_echo_generation = catalog
        .inspect("GuestEcho")
        .expect("GuestEcho should remain live")
        .generation();
    let guest_nested_generation = catalog
        .inspect("GuestNested")
        .expect("GuestNested should remain live")
        .generation();
    let guest_self_withdraw_generation = catalog
        .inspect("GuestSelfWithdraw")
        .expect("GuestSelfWithdraw should remain live")
        .generation();
    let guest_retain_snapshot_generation = catalog
        .inspect("GuestRetainSnapshot")
        .expect("GuestRetainSnapshot should remain live")
        .generation();
    let guest_use_retained_snapshot_generation = catalog
        .inspect("GuestUseRetainedSnapshot")
        .expect("GuestUseRetainedSnapshot should remain live")
        .generation();

    let echo = registrations[0]
        .3
        .execute_contributed_tool_at_generation(
            registrations[0].0,
            input.clone(),
            tool_context.clone(),
            guest_echo_generation,
        )
        .await
        .unwrap();
    assert_eq!(echo.content, "host-target");
    let nested = registrations[2]
        .3
        .execute_contributed_tool_at_generation(
            registrations[2].0,
            input.clone(),
            tool_context.clone(),
            guest_nested_generation,
        )
        .await
        .unwrap();
    assert_eq!(nested.content, "host-target");

    assert!(matches!(
        nested.model_content.as_deref(),
        Some([ai::ContentBlock::Text(block)]) if block.text == "host structured block"
    ));
    assert_eq!(invocations.load(Ordering::SeqCst), 2);

    let self_withdraw = registrations[4].3.clone();

    let self_withdraw_callback = registrations[4].0;
    let withdraw_input = input.clone();
    let withdraw_context = tool_context.clone();
    let withdrawal = tokio::spawn(async move {
        self_withdraw
            .execute_contributed_tool_at_generation(
                self_withdraw_callback,
                withdraw_input,
                withdraw_context,
                guest_self_withdraw_generation,
            )
            .await
    });
    let mut first_release =
        tokio::time::timeout(std::time::Duration::from_secs(2), started_blocks.recv())
            .await
            .unwrap()
            .expect("first callback reached HostBlock");
    let concurrent_interceptor = registrations[4].3.clone();
    let concurrent_callback = registrations[4].0;
    let concurrent_input = input.clone();
    let concurrent_context = tool_context.clone();
    let concurrent = tokio::spawn(async move {
        concurrent_interceptor
            .execute_contributed_tool_at_generation(
                concurrent_callback,
                concurrent_input,
                concurrent_context,
                guest_self_withdraw_generation,
            )
            .await
    });
    let second_release =
        tokio::time::timeout(std::time::Duration::from_secs(2), started_blocks.recv())
            .await
            .unwrap()
            .expect("second callback reached HostBlock while first blocked");
    assert!(!withdrawal.is_finished());
    assert!(!concurrent.is_finished());
    second_release.send(()).unwrap();
    tokio::time::timeout(std::time::Duration::from_secs(2), concurrent)
        .await
        .unwrap()
        .unwrap()
        .expect("second callback releases independently");
    assert!(
        !withdrawal.is_finished(),
        "second completion must not release the first"
    );
    withdrawal.abort();
    assert!(withdrawal.await.unwrap_err().is_cancelled());
    tokio::time::timeout(std::time::Duration::from_secs(2), first_release.closed())
        .await
        .expect("dropping the first invocation cancels its nested host future");

    registrations[5]
        .3
        .execute_contributed_tool_at_generation(
            registrations[5].0,
            input.clone(),
            tool_context.clone(),
            guest_retain_snapshot_generation,
        )
        .await
        .expect("snapshot should be created inside its callback");
    let escaped = registrations[6]
        .3
        .execute_contributed_tool_at_generation(
            registrations[6].0,
            input,
            tool_context,
            guest_use_retained_snapshot_generation,
        )
        .await
        .unwrap_err();
    assert!(
        escaped.contains("unknown or expired tool snapshot"),
        "escaped callback capability should be invalidated: {escaped}"
    );

    drop(registrations);
    tokio::time::timeout(std::time::Duration::from_secs(2), context.shutdown())
        .await
        .expect("shutdown after snapshot invocation should settle");
    assert_eq!(retirements.load(Ordering::SeqCst), 7);
    assert_eq!(
        catalog.inspect("GuestEcho").unwrap().generation(),
        native_echo.generation()
    );
    assert_eq!(runtime.live_instance_count(), 0);
}

#[tokio::test]
async fn activation_trap_publishes_no_staged_tool_mutations() {
    let temp = tempfile::tempdir().unwrap();
    let runtime = PluginRuntime::new(None).unwrap();
    let guest_package = package(
        temp.path(),
        "com.example.tool-catalog-trap",
        TOOL_CATALOG_GUEST.as_slice(),
    );
    let guest = runtime
        .compile(&guest_package)
        .unwrap()
        .instantiate_with_configuration("trap-after-register".to_string())
        .unwrap();

    let accepted = Arc::new(AtomicUsize::new(0));
    let captured_accepted = Arc::clone(&accepted);
    let retired = Arc::new(AtomicUsize::new(0));
    let captured_retired = Arc::clone(&retired);
    let catalog = mimir_tools::ToolCatalog::new();
    let service = crate::ToolCatalogService::new(catalog, move |mutation, _, _, _| {
        captured_accepted.fetch_add(1, Ordering::SeqCst);
        let predecessor = Arc::clone(&mutation.predecessor);
        let retired = Arc::clone(&captured_retired);
        let tool = CarrierCatalogTool::from_descriptor(
            &mutation.descriptor,
            Some(Arc::new(move || {
                retired.fetch_add(1, Ordering::SeqCst);
            })),
        );
        Ok((Arc::new(tool), predecessor))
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
    assert!(
        (failure[0].message().contains("trapped") || failure[0].message().contains("unreachable"))
    );
    assert_eq!(accepted.load(Ordering::SeqCst), 0);
    assert_eq!(retired.load(Ordering::SeqCst), 0);
    assert_eq!(runtime.live_instance_count(), 0);

    context.shutdown().await;
}

#[tokio::test]
async fn activation_recovery_excludes_uncommitted_tool_mutations() {
    let temp = tempfile::tempdir().unwrap();
    let runtime = PluginRuntime::new(None).unwrap();
    let guest_package = package(
        temp.path(),
        "com.example.tool-catalog-recovery",
        TOOL_CATALOG_GUEST.as_slice(),
    );
    let guest = runtime
        .compile(&guest_package)
        .unwrap()
        .instantiate_with_configuration("trap-after-all-register".to_string())
        .unwrap();

    let next_generation = Arc::new(AtomicUsize::new(1));
    let generations = Arc::clone(&next_generation);
    let retirement_order = Arc::new(Mutex::new(Vec::new()));
    let captured_order = Arc::clone(&retirement_order);
    let catalog = mimir_tools::ToolCatalog::new();
    let tool_service = crate::ToolCatalogService::new(catalog, move |mutation, _, _, _| {
        let generation = generations.fetch_add(1, Ordering::SeqCst) as u64;
        let predecessor = Arc::clone(&mutation.predecessor);
        let retirement_order = Arc::clone(&captured_order);
        let tool = CarrierCatalogTool::from_descriptor(
            &mutation.descriptor,
            Some(Arc::new(move || {
                retirement_order
                    .lock()
                    .unwrap()
                    .push(format!("tool:{generation}"));
            })),
        );
        Ok((Arc::new(tool), predecessor))
    });

    let interception_order = Arc::clone(&retirement_order);
    let interception_service = crate::AgentInterceptionService::new(move |_, _, _, _, _, _, _| {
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
            && (diagnostic.message().contains("trapped")
                || diagnostic.message().contains("unreachable"))
    }));
    assert!(failure.iter().any(|diagnostic| {
        diagnostic.stage() == ContextDiagnosticStage::Recovery
            && diagnostic
                .message()
                .contains("injected first recovery failure")
    }));
    assert_eq!(
        *retirement_order.lock().unwrap(),
        ["interception"],
        "recovery must exclude tool mutations that never committed"
    );
    assert_eq!(runtime.live_instance_count(), 0);

    context.shutdown().await;
}

#[tokio::test]
async fn failed_activation_tool_batch_does_not_leak_staged_prefix() {
    let temp = tempfile::tempdir().unwrap();
    let runtime = PluginRuntime::new(None).unwrap();
    let guest_package = package(
        temp.path(),
        "com.example.tool-catalog-partial-batch",
        TOOL_CATALOG_GUEST.as_slice(),
    );
    let guest = runtime
        .compile(&guest_package)
        .unwrap()
        .instantiate_with_configuration("partial-batch".to_string())
        .unwrap();

    let catalog = mimir_tools::ToolCatalog::new();
    let tool_service = crate::ToolCatalogService::new(catalog.clone(), |mutation, _, _, _| {
        let predecessor = Arc::clone(&mutation.predecessor);
        Ok((
            Arc::new(CarrierCatalogTool::from_descriptor(
                &mutation.descriptor,
                None,
            )),
            predecessor,
        ))
    });

    let context = Context::new();
    context
        .mount(Arc::new(crate::FoundationHost::new(
            temp.path().join("storage"),
            Frontend::Headless,
            "session-secret",
            temp.path(),
            mimir_tools::prompt_context::PromptContextRegistry::new(),
        )))
        .await
        .unwrap();
    context
        .mount(Arc::new(ToolCatalogAttachment(tool_service)))
        .await
        .unwrap();
    context
        .mount(Arc::new(InterceptionAttachment(
            unused_interception_service(),
        )))
        .await
        .unwrap();

    let mount = context.mount(Arc::new(guest)).await.unwrap();
    assert_eq!(mount.failure().await, None);
    assert!(catalog.inspect("StagedKeep").is_some());
    assert!(
        catalog.inspect("StagedNew").is_none(),
        "a failed batch must not publish its prefix"
    );

    context.shutdown().await;
    assert_eq!(runtime.live_instance_count(), 0);
}

#[expect(
    clippy::too_many_lines,
    reason = "the live publication regression keeps activation, recovery, and teardown assertions together"
)]
#[tokio::test]
async fn tool_publication_after_activation_is_live_and_recovered() {
    use crate::agent_types as ai;

    let temp = tempfile::tempdir().unwrap();
    let runtime = PluginRuntime::new(None).unwrap();
    let guest_package = package(
        temp.path(),
        "com.example.late-interceptor",
        TOOL_CATALOG_GUEST.as_slice(),
    );
    let guest = runtime
        .compile(&guest_package)
        .unwrap()
        .instantiate_with_configuration("late-interceptor".to_string())
        .unwrap();

    let catalog = mimir_tools::ToolCatalog::new();
    let tool_service = crate::ToolCatalogService::new(catalog.clone(), |mutation, _, _, _| {
        let predecessor = Arc::clone(&mutation.predecessor);
        Ok((
            Arc::new(CarrierCatalogTool::from_descriptor(
                &mutation.descriptor,
                None,
            )),
            predecessor,
        ))
    });
    let interceptor = Arc::new(Mutex::new(None));
    let captured_interceptor = Arc::clone(&interceptor);
    let interception_service =
        crate::AgentInterceptionService::new(move |_, _, _, callback, point, _, guest| {
            *captured_interceptor.lock().unwrap() = Some((callback, guest));
            assert_eq!(point, ai::Point::TurnInput);
            Ok(crate::AgentInterceptionRegistration::new(|| async {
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
        .mount(Arc::new(ToolCatalogAttachment(tool_service)))
        .await
        .unwrap();
    context
        .mount(Arc::new(InterceptionAttachment(interception_service)))
        .await
        .unwrap();
    let mount = context.mount(Arc::new(guest)).await.unwrap();
    assert_eq!(mount.failure().await, None);

    let (callback_resource, interceptor) = interceptor
        .lock()
        .unwrap()
        .clone()
        .expect("guest interceptor should be registered");
    interceptor
        .intercept_turn_input(
            callback_resource,
            ai::TurnInput {
                visible_text: "late".to_string(),
            },
        )
        .await
        .expect("post-activation publication should succeed");
    let first = catalog.inspect("GuestLate").unwrap().generation();

    interceptor
        .intercept_turn_input(
            callback_resource,
            ai::TurnInput {
                visible_text: "bad-replace".into(),
            },
        )
        .await
        .expect("failed replacement should be handled by the gateway");
    assert_eq!(catalog.inspect("GuestLate").unwrap().generation(), first);

    interceptor
        .intercept_turn_input(
            callback_resource,
            ai::TurnInput {
                visible_text: "replace".into(),
            },
        )
        .await
        .expect("exact-generation replacement should succeed");
    let second = catalog.inspect("GuestLate").unwrap().generation();
    assert!(second > first);

    interceptor
        .intercept_turn_input(
            callback_resource,
            ai::TurnInput {
                visible_text: "remove".into(),
            },
        )
        .await
        .expect("live gateway removal should succeed");
    tokio::time::timeout(std::time::Duration::from_secs(2), async {
        while catalog.inspect("GuestLate").is_some() {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("dropped registration should finish cleanup");

    context.shutdown().await;

    assert!(catalog.inspect("GuestLate").is_none());
    assert_eq!(runtime.live_instance_count(), 0);
}

#[expect(
    clippy::too_many_lines,
    reason = "the provider guest regression keeps streaming and exact retirement assertions together"
)]
#[tokio::test]
async fn sdk_provider_guest_registers_streams_and_retires_its_exact_callback() {
    use crate::agent_types as ai;

    let temp = tempfile::tempdir().unwrap();
    let runtime = PluginRuntime::new(None).unwrap();
    let guest_package = package(
        temp.path(),
        "com.example.provider-contribution",
        PROVIDER_CONTRIBUTION_GUEST.as_slice(),
    );
    let guest = runtime
        .compile(&guest_package)
        .unwrap()
        .instantiate()
        .unwrap();

    let captured = Arc::new(Mutex::new(None));
    let registered = Arc::clone(&captured);
    let retired = Arc::new(AtomicUsize::new(0));
    let retire_count = Arc::clone(&retired);
    let service = crate::ProviderCatalogService::new(
        move |plugin_id, activation_id, provider_id, models, provider| {
            *registered.lock().unwrap() =
                Some((plugin_id, activation_id, provider_id, models, provider));
            let retire_count = Arc::clone(&retire_count);
            async move {
                Ok(crate::ProviderContributionRegistration::new(
                    17,
                    |_| async { Ok(()) },
                    move || async move {
                        retire_count.fetch_add(1, Ordering::SeqCst);
                        Ok(())
                    },
                ))
            }
        },
    );

    let context = Context::new();
    context
        .mount(Arc::new(crate::FoundationHost::new(
            temp.path().join("storage"),
            Frontend::Headless,
            "session-secret",
            temp.path(),
            mimir_tools::prompt_context::PromptContextRegistry::new(),
        )))
        .await
        .unwrap();
    context
        .mount(Arc::new(ProviderCatalogAttachment(service)))
        .await
        .unwrap();
    let mount = context.mount(Arc::new(guest)).await.unwrap();
    let failure = mount.failure().await;
    assert!(failure.is_none(), "{failure:#?}");

    let (plugin_id, activation_id, provider_id, models, provider) =
        captured.lock().unwrap().take().unwrap();
    assert_eq!(plugin_id, guest_package.id);
    assert!(!activation_id.is_empty());
    assert_eq!(provider_id, "fixture");
    assert_eq!(models.len(), 1);
    assert_eq!(models[0].id, "org/model");

    let mut execution = provider
        .infer(
            ai::ModelRequest {
                model: "org/model".into(),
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
            crate::ProviderCallContext {
                workspace_id: "workspace-1".into(),
                session_id: Some("session-1".into()),
                conversation_revision: Some(9),
                operation_id: "operation-1".into(),
                deadline: None,
                cancellation: tokio_util::sync::CancellationToken::new(),
            },
        )
        .await
        .unwrap();
    assert!(matches!(
        execution.events.recv().await,
        Some(ai::ModelStreamEvent::TextDelta(ai::TextDelta { text, .. })) if text == "provider-guest"
    ));
    assert!(matches!(
        execution.events.recv().await,
        Some(ai::ModelStreamEvent::MessageDelta(ai::MessageDelta {
            stop_reason: Some(ai::StopReason::EndTurn),
            ..
        }))
    ));

    assert!(matches!(
        execution.events.recv().await,
        Some(ai::ModelStreamEvent::MessageStop)
    ));
    let outcome = execution.outcome.await.unwrap();
    assert!(matches!(
        outcome.terminal,
        crate::provider_handler::Terminal::End(ai::StopReason::EndTurn)
    ));

    context.shutdown().await;
    assert_eq!(retired.load(Ordering::SeqCst), 1);
    assert_eq!(runtime.live_instance_count(), 0);
}

fn model_stream_next(
    events: Vec<crate::agent_types::ModelStreamEvent>,
) -> crate::GuestModelStreamNext {
    Box::new(move || {
        Box::pin(async move {
            let (sender, receiver) = tokio::sync::mpsc::channel(events.len().max(1));
            for event in events {
                sender.try_send(event).unwrap();
            }
            drop(sender);
            let (finished, completion) = tokio::sync::oneshot::channel();
            finished.send(Ok(())).unwrap();
            Ok(crate::GuestModelStream {
                events: receiver,
                completion,
            })
        })
    })
}
