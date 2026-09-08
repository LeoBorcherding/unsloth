use std::collections::BTreeSet;

#[cfg(test)]
use std::path::Path;

use mimir_runtime::ComponentSpec;
use wasmtime::{Engine, component};

use crate::{
    carrier::{
        AGENT_RUNTIME_SERVICE, GuestStore, HUMAN_COMMANDS_SERVICE, TOOL_CATALOG_SERVICE, bindings,
    },
    foundation::{PLUGIN_RUNTIME_SERVICE, PLUGIN_STATE_SERVICE, PROMPT_CONTEXT_SERVICE},
    host_system::HOST_SYSTEM_SERVICE,
    mcp_runtime::MCP_RUNTIME_SERVICE,
    model_runtime::MODEL_RUNTIME_SERVICE,
    tui::TUI_BROKER_SERVICE,
};

/// One exact executable Service import accepted by the current Component carrier.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(crate) enum HostImport {
    WasiP2,
    WasiP3,
    WasiHttpP3,
    Process,
    HostPaths,
    PluginRuntime,
    PluginState,
    PromptContext,
    HumanCommands,
    SessionControl,

    AgentRuntime,
    AgentInterception,
    ToolCatalog,
    ToolInvocation,
    ModelRuntime,

    McpRuntime,

    TuiBroker,

    CallbackHandlers,
}

#[derive(Clone, Copy)]
struct ImportEntry {
    interface: &'static str,
    service: Option<HostImport>,
    #[allow(dead_code)]
    fixture: &'static str,
}

const fn entry(interface: &'static str, service: HostImport, fixture: &'static str) -> ImportEntry {
    ImportEntry {
        interface,
        service: Some(service),
        fixture,
    }
}

/// Mimir interfaces declare semantic services; WASI families use the runtime linker.
const IMPORT_REGISTRY: [ImportEntry; 17] = [
    entry(
        "mimir:plugin-runtime/host-paths@6.0.0",
        HostImport::HostPaths,
        "src/sdk_lifecycle_guest.wasm",
    ),
    entry(
        "mimir:plugin-runtime/process@6.0.0",
        HostImport::Process,
        "src/host_system_process_guest.wasm",
    ),
    entry(
        "mimir:plugin-runtime/plugin-runtime@6.0.0",
        HostImport::PluginRuntime,
        "testdata/issue-31-policy/plugin.wasm",
    ),
    entry(
        "mimir:plugin-runtime/plugin-state@6.0.0",
        HostImport::PluginState,
        "testdata/issue-31-policy/plugin.wasm",
    ),
    entry(
        "mimir:plugin-runtime/prompt-context@6.0.0",
        HostImport::PromptContext,
        "src/prompt_context_guest.wasm",
    ),
    entry(
        "mimir:plugin-runtime/human-commands@6.0.0",
        HostImport::HumanCommands,
        "src/human_command_guest.wasm",
    ),
    entry(
        "mimir:plugin-runtime/session-control@6.0.0",
        HostImport::SessionControl,
        "src/session_control_guest.wasm",
    ),
    ImportEntry {
        interface: "mimir:plugin-runtime/session-observation@6.0.0",
        service: None,
        fixture: "testdata/issue-31-policy/plugin.wasm",
    },
    entry(
        "mimir:plugin-runtime/agent-runtime@6.0.0",
        HostImport::AgentRuntime,
        "src/agent_runtime_guest.wasm",
    ),
    entry(
        "mimir:plugin-runtime/agent-interception@6.0.0",
        HostImport::AgentInterception,
        "src/agent_interceptor_guest.wasm",
    ),
    entry(
        "mimir:plugin-runtime/tool-invocation@6.0.0",
        HostImport::ToolInvocation,
        "src/tool_catalog_guest.wasm",
    ),
    entry(
        "mimir:plugin-runtime/tool-catalog@6.0.0",
        HostImport::ToolCatalog,
        "src/tool_catalog_guest.wasm",
    ),
    entry(
        "mimir:plugin-runtime/model-runtime@6.0.0",
        HostImport::ModelRuntime,
        "src/model_runtime_guest.wasm",
    ),
    entry(
        "mimir:plugin-runtime/mcp-runtime@6.0.0",
        HostImport::McpRuntime,
        "src/mcp_runtime_guest.wasm",
    ),
    entry(
        "mimir:plugin-runtime/tui-broker@6.0.0",
        HostImport::TuiBroker,
        "src/tui_broker_import.wat",
    ),
    entry(
        "mimir:plugin-runtime/callback-handlers@6.0.0",
        HostImport::CallbackHandlers,
        "src/human_command_guest.wasm",
    ),
    ImportEntry {
        interface: "mimir:plugin-runtime/agent-types@6.0.0",
        service: None,
        fixture: "src/agent_interceptor_guest.wasm",
    },
];

impl HostImport {
    pub(crate) const fn is_host_system(self) -> bool {
        matches!(
            self,
            Self::WasiP2 | Self::WasiP3 | Self::WasiHttpP3 | Self::Process | Self::HostPaths
        )
    }

    pub(crate) const fn diagnostic_name(self) -> &'static str {
        match self {
            import if import.is_host_system() => "Host System",
            Self::PluginRuntime => "Plugin Runtime",
            Self::PluginState => "Plugin State",
            Self::PromptContext => "Prompt and Context Registry",
            Self::HumanCommands => "Human Command Registry",
            Self::SessionControl => "Session Control",
            Self::AgentRuntime | Self::AgentInterception => "Agent Runtime",
            Self::ToolCatalog => "Tool Catalog",
            Self::ToolInvocation => "Tool Invocation",
            Self::ModelRuntime => "Model Runtime",

            Self::McpRuntime => "MCP Runtime",

            Self::TuiBroker => "TUI Broker",

            Self::CallbackHandlers => "Callback Handlers",
            _ => "Host System",
        }
    }

    fn add_requirement(self, spec: ComponentSpec) -> ComponentSpec {
        match self {
            import if import.is_host_system() => spec.require(HOST_SYSTEM_SERVICE),
            Self::PluginRuntime => spec.require(PLUGIN_RUNTIME_SERVICE),
            Self::PluginState => spec.require(PLUGIN_STATE_SERVICE),
            Self::PromptContext => spec.require(PROMPT_CONTEXT_SERVICE),
            Self::HumanCommands => spec.require(HUMAN_COMMANDS_SERVICE),
            Self::SessionControl | Self::ToolInvocation => {
                spec.require(crate::session_control::SESSION_CONTROL_SERVICE)
            }
            Self::AgentRuntime | Self::AgentInterception => spec.require(AGENT_RUNTIME_SERVICE),
            Self::ToolCatalog => spec.require(TOOL_CATALOG_SERVICE),
            Self::ModelRuntime => spec.require(MODEL_RUNTIME_SERVICE),

            Self::McpRuntime => spec.require(MCP_RUNTIME_SERVICE),

            Self::TuiBroker => spec.require(TUI_BROKER_SERVICE),

            Self::CallbackHandlers => spec,
            _ => spec.require(HOST_SYSTEM_SERVICE),
        }
    }

    pub(crate) fn add_to_linker(
        self,
        linker: &mut component::Linker<GuestStore>,
    ) -> Result<(), String> {
        let result = match self {
            Self::WasiP2 => wasmtime_wasi::p2::add_to_linker_async(linker),
            Self::WasiP3 => wasmtime_wasi::p3::add_to_linker(linker),
            Self::WasiHttpP3 => wasmtime_wasi_http::p3::add_to_linker(linker),
            Self::HostPaths => bindings::mimir::plugin_runtime::host_paths::add_to_linker::<
                _,
                component::HasSelf<GuestStore>,
            >(linker, |store| store),
            Self::Process => bindings::mimir::plugin_runtime::process::add_to_linker::<
                _,
                component::HasSelf<GuestStore>,
            >(linker, |store| store),
            Self::PluginRuntime => {
                bindings::mimir::plugin_runtime::plugin_runtime::add_to_linker::<
                    _,
                    component::HasSelf<GuestStore>,
                >(linker, |store| store)
            }
            Self::PluginState => bindings::mimir::plugin_runtime::plugin_state::add_to_linker::<
                _,
                component::HasSelf<GuestStore>,
            >(linker, |store| store),
            Self::PromptContext => {
                bindings::mimir::plugin_runtime::prompt_context::add_to_linker::<
                    _,
                    component::HasSelf<GuestStore>,
                >(linker, |store| store)
            }
            Self::HumanCommands => {
                bindings::mimir::plugin_runtime::human_commands::add_to_linker::<
                    _,
                    component::HasSelf<GuestStore>,
                >(linker, |store| store)
            }
            Self::SessionControl => {
                bindings::mimir::plugin_runtime::session_control::add_to_linker::<
                    _,
                    component::HasSelf<GuestStore>,
                >(linker, |store| store)
            }
            Self::AgentRuntime => bindings::mimir::plugin_runtime::agent_runtime::add_to_linker::<
                _,
                component::HasSelf<GuestStore>,
            >(linker, |store| store),

            Self::AgentInterception => {
                bindings::mimir::plugin_runtime::agent_interception::add_to_linker::<
                    _,
                    component::HasSelf<GuestStore>,
                >(linker, |store| store)
            }
            Self::ToolInvocation => {
                bindings::mimir::plugin_runtime::tool_invocation::add_to_linker::<
                    GuestStore,
                    wasmtime::component::HasSelf<GuestStore>,
                >(linker, |store| store)
            }
            Self::ToolCatalog => bindings::mimir::plugin_runtime::tool_catalog::add_to_linker::<
                _,
                component::HasSelf<GuestStore>,
            >(linker, |store| store),
            Self::ModelRuntime => bindings::mimir::plugin_runtime::model_runtime::add_to_linker::<
                _,
                component::HasSelf<GuestStore>,
            >(linker, |store| store),

            Self::McpRuntime => bindings::mimir::plugin_runtime::mcp_runtime::add_to_linker::<
                _,
                component::HasSelf<GuestStore>,
            >(linker, |store| store),

            Self::TuiBroker => bindings::mimir::plugin_runtime::tui_broker::add_to_linker::<
                _,
                component::HasSelf<GuestStore>,
            >(linker, |store| store),

            Self::CallbackHandlers => {
                bindings::mimir::plugin_runtime::callback_handlers::add_to_linker::<
                    _,
                    component::HasSelf<GuestStore>,
                >(linker, |store| store)
            }
        };
        result.map_err(|error| error.to_string())
    }
}

fn wasi_import(name: &str) -> Option<HostImport> {
    let (interface, version) = name.strip_prefix("wasi:")?.rsplit_once('@')?;
    let version = semver::Version::parse(version).ok()?;
    if version.major != 0 || !version.pre.is_empty() {
        return None;
    }
    match (version.minor, interface.starts_with("http/")) {
        (2, false) => Some(HostImport::WasiP2),
        (3, false) => Some(HostImport::WasiP3),
        (3, true) => Some(HostImport::WasiHttpP3),
        _ => None,
    }
}

/// Shared value vocabulary conveys no executable authority. Resource identity,
/// unlike an ordinary value type, still needs the service's linker registration.
fn needs_runtime_import(engine: &Engine, item: &component::types::ComponentItem) -> bool {
    use component::types::ComponentItem;
    match item {
        ComponentItem::Type(_) => false,
        ComponentItem::ComponentInstance(instance) => instance
            .exports(engine)
            .any(|(_, export)| needs_runtime_import(engine, &export.ty)),
        _ => true,
    }
}

pub(crate) fn inspect_imports(
    engine: &Engine,
    component: &component::Component,
) -> Result<Vec<HostImport>, String> {
    let mut imports = BTreeSet::new();
    for (name, import) in component.component_type().imports(engine) {
        if let Some(import) = wasi_import(name) {
            imports.insert(import);
            continue;
        }
        let Some(entry) = IMPORT_REGISTRY.iter().find(|entry| entry.interface == name) else {
            return Err(format!(
                "unsupported Component import {name:?}; expected Mimir plugin ABI @6.0.0 or a supported WASI family; rebuild the plugin with the matching Mimir SDK"
            ));
        };
        if let Some(service) = entry.service
            && needs_runtime_import(engine, &import.ty)
        {
            imports.insert(service);
        }
    }
    Ok(imports.into_iter().collect())
}

pub(crate) fn requirements(imports: &[HostImport]) -> ComponentSpec {
    imports
        .iter()
        .copied()
        .fold(ComponentSpec::new(), |spec, import| {
            import.add_requirement(spec)
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn registry_identity_linking_and_fixtures_are_exhaustive() {
        let interfaces = IMPORT_REGISTRY
            .iter()
            .map(|entry| entry.interface)
            .collect::<BTreeSet<_>>();
        assert_eq!(interfaces.len(), IMPORT_REGISTRY.len());
        assert!(interfaces.iter().all(|name| { name.ends_with("@6.0.0") }));
        for entry in IMPORT_REGISTRY {
            let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(entry.fixture);
            let bytes = std::fs::read(&path).unwrap_or_else(|error| {
                panic!("cannot read registry fixture {}: {error}", path.display())
            });
            let bytes = if path.extension().is_some_and(|extension| extension == "wat") {
                wat::parse_bytes(&bytes)
                    .expect("valid registry WAT fixture")
                    .into_owned()
            } else {
                bytes
            };
            let mut config = wasmtime::Config::new();
            config
                .wasm_component_model_async(true)
                .concurrency_support(true);
            let engine = Engine::new(&config).unwrap();
            let component = component::Component::new(&engine, bytes).unwrap_or_else(|error| {
                panic!(
                    "cannot compile registry fixture {}: {error}",
                    path.display()
                )
            });
            let imports = component
                .component_type()
                .imports(&engine)
                .map(|(name, _)| name.to_string())
                .collect::<BTreeSet<_>>();
            assert!(
                imports.contains(entry.interface),
                "registry fixture {} must executable-import {}",
                path.display(),
                entry.interface
            );

            if let Some(import) = entry.service {
                let isolated = wat::parse_str(format!(
                    "(component (type $service (instance)) (import {:?} (instance (type $service))))",
                    entry.interface
                ))
                .expect("valid isolated import fixture");
                let isolated = component::Component::new(&engine, isolated)
                    .expect("isolated import fixture compiles");
                let mut linker = component::Linker::<GuestStore>::new(&engine);
                import
                    .add_to_linker(&mut linker)
                    .unwrap_or_else(|error| panic!("cannot link {}: {error}", entry.interface));
                linker.instantiate_pre(&isolated).unwrap_or_else(|error| {
                    panic!("cannot preinstantiate {}: {error}", entry.interface)
                });
            }
        }
    }

    #[test]
    fn value_only_imports_do_not_acquire_session_control() {
        let engine = Engine::default();
        for (exports, required) in [
            ("(export \"value\" (type (eq 0)))", false),
            ("(export \"invoke\" (func))", true),
            ("(export \"handle\" (type (sub resource)))", true),
        ] {
            let bytes = wat::parse_str(format!(
                "(component (type $service (instance (type string) {exports})) \
                 (import \"mimir:plugin-runtime/session-control@6.0.0\" (instance (type $service))))"
            ))
            .unwrap();
            let component = component::Component::new(&engine, bytes).unwrap();
            assert_eq!(
                inspect_imports(&engine, &component)
                    .unwrap()
                    .contains(&HostImport::SessionControl),
                required,
                "only executable imports or resource identity require service authority: {exports}"
            );
        }
    }

    #[test]
    fn recognized_interface_with_unsupported_version_is_rejected() {
        let engine = Engine::default();
        let bytes = wat::parse_str(
            r#"(component
                (type $service (instance))
                (import "mimir:plugin-runtime/plugin-runtime@5.0.0"
                    (instance (type $service))))"#,
        )
        .unwrap();
        let component = component::Component::new(&engine, bytes).unwrap();
        let error = inspect_imports(&engine, &component).unwrap_err();
        assert!(error.contains("plugin-runtime@5.0.0"));
        assert!(error.contains("expected Mimir plugin ABI @6.0.0 or a supported WASI family; rebuild the plugin with the matching Mimir SDK"));
    }

    #[test]
    fn unsupported_wasi_versions_are_rejected() {
        let engine = Engine::default();
        for interface in [
            "wasi:cli/stdin@0.1.0",
            "wasi:cli/run@1.0.0",
            "wasi:sockets/tcp@0.3.0-rc.1",
        ] {
            let bytes = wat::parse_str(format!(
                "(component (type $service (instance)) (import {interface:?} (instance (type $service))))"
            ))
            .unwrap();
            let component = component::Component::new(&engine, bytes).unwrap();
            assert!(
                inspect_imports(&engine, &component)
                    .unwrap_err()
                    .contains(interface)
            );
        }
    }
}
