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
    WasiIoError,
    WasiIoPoll,
    WasiIoStreams,
    WasiWallClock,
    WasiMonotonicClock,
    WasiRandom,
    WasiInsecureRandom,
    WasiInsecureSeed,
    WasiEnvironment,
    WasiFilesystemTypes,
    WasiFilesystemPreopens,
    WasiNetwork,
    WasiInstanceNetwork,
    WasiTcp,
    WasiTcpCreateSocket,
    WasiUdp,
    WasiUdpCreateSocket,
    WasiIpNameLookup,
    WasiHttpTypes,
    WasiHttpOutgoingHandler,
    Process,
    PluginRuntime,
    PluginState,
    PromptContext,
    HumanCommands,
    SessionObservation,

    AgentRuntime,
    AgentInterception,
    ToolCatalog,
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

const HOST_SYSTEM_FIXTURE: &str = "src/host_system_imports.wat";

/// Sole inventory of every exact Component import accepted by the carrier.
/// Callback resources are structural rather than semantic Service requirements,
/// but their exact import still owns its selective linker binding here.
const IMPORT_REGISTRY: [ImportEntry; 34] = [
    entry(
        "wasi:io/error@0.2.12",
        HostImport::WasiIoError,
        HOST_SYSTEM_FIXTURE,
    ),
    entry(
        "wasi:io/poll@0.2.12",
        HostImport::WasiIoPoll,
        HOST_SYSTEM_FIXTURE,
    ),
    entry(
        "wasi:io/streams@0.2.12",
        HostImport::WasiIoStreams,
        HOST_SYSTEM_FIXTURE,
    ),
    entry(
        "wasi:clocks/wall-clock@0.2.12",
        HostImport::WasiWallClock,
        HOST_SYSTEM_FIXTURE,
    ),
    entry(
        "wasi:clocks/monotonic-clock@0.2.12",
        HostImport::WasiMonotonicClock,
        HOST_SYSTEM_FIXTURE,
    ),
    entry(
        "wasi:random/random@0.2.12",
        HostImport::WasiRandom,
        HOST_SYSTEM_FIXTURE,
    ),
    entry(
        "wasi:random/insecure@0.2.12",
        HostImport::WasiInsecureRandom,
        HOST_SYSTEM_FIXTURE,
    ),
    entry(
        "wasi:random/insecure-seed@0.2.12",
        HostImport::WasiInsecureSeed,
        HOST_SYSTEM_FIXTURE,
    ),
    entry(
        "wasi:cli/environment@0.2.12",
        HostImport::WasiEnvironment,
        HOST_SYSTEM_FIXTURE,
    ),
    entry(
        "wasi:filesystem/types@0.2.12",
        HostImport::WasiFilesystemTypes,
        HOST_SYSTEM_FIXTURE,
    ),
    entry(
        "wasi:filesystem/preopens@0.2.12",
        HostImport::WasiFilesystemPreopens,
        HOST_SYSTEM_FIXTURE,
    ),
    entry(
        "wasi:sockets/network@0.2.12",
        HostImport::WasiNetwork,
        HOST_SYSTEM_FIXTURE,
    ),
    entry(
        "wasi:sockets/instance-network@0.2.12",
        HostImport::WasiInstanceNetwork,
        HOST_SYSTEM_FIXTURE,
    ),
    entry(
        "wasi:sockets/tcp@0.2.12",
        HostImport::WasiTcp,
        HOST_SYSTEM_FIXTURE,
    ),
    entry(
        "wasi:sockets/tcp-create-socket@0.2.12",
        HostImport::WasiTcpCreateSocket,
        HOST_SYSTEM_FIXTURE,
    ),
    entry(
        "wasi:sockets/udp@0.2.12",
        HostImport::WasiUdp,
        HOST_SYSTEM_FIXTURE,
    ),
    entry(
        "wasi:sockets/udp-create-socket@0.2.12",
        HostImport::WasiUdpCreateSocket,
        HOST_SYSTEM_FIXTURE,
    ),
    entry(
        "wasi:sockets/ip-name-lookup@0.2.12",
        HostImport::WasiIpNameLookup,
        HOST_SYSTEM_FIXTURE,
    ),
    entry(
        "wasi:http/types@0.2.12",
        HostImport::WasiHttpTypes,
        HOST_SYSTEM_FIXTURE,
    ),
    entry(
        "wasi:http/outgoing-handler@0.2.12",
        HostImport::WasiHttpOutgoingHandler,
        HOST_SYSTEM_FIXTURE,
    ),
    entry(
        "mimir:plugin-runtime/process@1.0.0",
        HostImport::Process,
        "src/host_system_process_guest.wasm",
    ),
    entry(
        "mimir:plugin-runtime/plugin-runtime@1.0.0",
        HostImport::PluginRuntime,
        "testdata/issue-31-policy/plugin.wasm",
    ),
    entry(
        "mimir:plugin-runtime/plugin-state@1.0.0",
        HostImport::PluginState,
        "testdata/issue-31-policy/plugin.wasm",
    ),
    entry(
        "mimir:plugin-runtime/prompt-context@1.0.0",
        HostImport::PromptContext,
        "src/prompt_context_guest.wasm",
    ),
    entry(
        "mimir:plugin-runtime/human-commands@1.0.0",
        HostImport::HumanCommands,
        "src/human_command_guest.wasm",
    ),
    entry(
        "mimir:plugin-runtime/session-observation@1.0.0",
        HostImport::SessionObservation,
        "testdata/issue-31-policy/plugin.wasm",
    ),
    entry(
        "mimir:plugin-runtime/agent-runtime@1.0.0",
        HostImport::AgentRuntime,
        "src/agent_runtime_guest.wasm",
    ),
    entry(
        "mimir:plugin-runtime/agent-interception@1.0.0",
        HostImport::AgentInterception,
        "src/agent_interceptor_guest.wasm",
    ),
    entry(
        "mimir:plugin-runtime/tool-catalog@1.0.0",
        HostImport::ToolCatalog,
        "src/tool_catalog_guest.wasm",
    ),
    entry(
        "mimir:plugin-runtime/model-runtime@1.0.0",
        HostImport::ModelRuntime,
        "src/model_runtime_guest.wasm",
    ),
    entry(
        "mimir:plugin-runtime/mcp-runtime@1.0.0",
        HostImport::McpRuntime,
        "src/mcp_runtime_guest.wasm",
    ),
    entry(
        "mimir:plugin-runtime/tui-broker@1.0.0",
        HostImport::TuiBroker,
        "src/tui_broker_import.wat",
    ),
    entry(
        "mimir:plugin-runtime/callback-handlers@1.0.0",
        HostImport::CallbackHandlers,
        "src/human_command_guest.wasm",
    ),
    ImportEntry {
        interface: "mimir:plugin-runtime/agent-types@1.0.0",
        service: None,
        fixture: "src/agent_interceptor_guest.wasm",
    },
];

impl HostImport {
    pub(crate) const fn is_host_system(self) -> bool {
        matches!(
            self,
            Self::WasiIoError
                | Self::WasiIoPoll
                | Self::WasiIoStreams
                | Self::WasiWallClock
                | Self::WasiMonotonicClock
                | Self::WasiRandom
                | Self::WasiInsecureRandom
                | Self::WasiInsecureSeed
                | Self::WasiEnvironment
                | Self::WasiFilesystemTypes
                | Self::WasiFilesystemPreopens
                | Self::WasiNetwork
                | Self::WasiInstanceNetwork
                | Self::WasiTcp
                | Self::WasiTcpCreateSocket
                | Self::WasiUdp
                | Self::WasiUdpCreateSocket
                | Self::WasiIpNameLookup
                | Self::WasiHttpTypes
                | Self::WasiHttpOutgoingHandler
                | Self::Process
        )
    }

    pub(crate) const fn diagnostic_name(self) -> &'static str {
        match self {
            import if import.is_host_system() => "Host System",
            Self::PluginRuntime => "Plugin Runtime",
            Self::PluginState => "Plugin State",
            Self::PromptContext => "Prompt and Context Registry",
            Self::HumanCommands => "Human Command Registry",
            Self::SessionObservation | Self::AgentRuntime | Self::AgentInterception => {
                "Agent Runtime"
            }
            Self::ToolCatalog => "Tool Catalog",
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
            Self::SessionObservation | Self::AgentRuntime | Self::AgentInterception => {
                spec.require(AGENT_RUNTIME_SERVICE)
            }
            Self::ToolCatalog => spec.require(TOOL_CATALOG_SERVICE),
            Self::ModelRuntime => spec.require(MODEL_RUNTIME_SERVICE),

            Self::McpRuntime => spec.require(MCP_RUNTIME_SERVICE),

            Self::TuiBroker => spec.require(TUI_BROKER_SERVICE),

            Self::CallbackHandlers => spec,
            _ => spec.require(HOST_SYSTEM_SERVICE),
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "the sole import registry exhaustively maps supported interfaces to their typed linker bindings"
    )]
    pub(crate) fn add_to_linker(
        self,
        linker: &mut component::Linker<GuestStore>,
    ) -> Result<(), String> {
        use wasmtime_wasi::{
            cli::{WasiCli, WasiCliView},
            clocks::{WasiClocks, WasiClocksView},
            filesystem::{WasiFilesystem, WasiFilesystemView},
            random::{WasiRandom, WasiRandomView},
            sockets::{WasiSockets, WasiSocketsView},
        };

        struct WasiIo;
        impl component::HasData for WasiIo {
            type Data<'a> = &'a mut component::ResourceTable;
        }

        let result = match self {
            Self::WasiIoError => wasmtime_wasi_io::bindings::wasi::io::error::add_to_linker::<
                _,
                WasiIo,
            >(linker, GuestStore::host_resource_table),
            Self::WasiIoPoll => wasmtime_wasi::p2::bindings::sync::io::poll::add_to_linker::<
                _,
                component::HasSelf<GuestStore>,
            >(linker, |store| store),
            Self::WasiIoStreams => wasmtime_wasi::p2::bindings::sync::io::streams::add_to_linker::<
                _,
                component::HasSelf<GuestStore>,
            >(linker, |store| store),
            Self::WasiWallClock => {
                wasmtime_wasi::p2::bindings::clocks::wall_clock::add_to_linker::<_, WasiClocks>(
                    linker,
                    WasiClocksView::clocks,
                )
            }
            Self::WasiMonotonicClock => {
                wasmtime_wasi::p2::bindings::clocks::monotonic_clock::add_to_linker::<_, WasiClocks>(
                    linker,
                    WasiClocksView::clocks,
                )
            }
            Self::WasiRandom => wasmtime_wasi::p2::bindings::random::random::add_to_linker::<
                _,
                WasiRandom,
            >(linker, WasiRandomView::random),
            Self::WasiInsecureRandom => {
                wasmtime_wasi::p2::bindings::random::insecure::add_to_linker::<_, WasiRandom>(
                    linker,
                    WasiRandomView::random,
                )
            }
            Self::WasiInsecureSeed => {
                wasmtime_wasi::p2::bindings::random::insecure_seed::add_to_linker::<_, WasiRandom>(
                    linker,
                    WasiRandomView::random,
                )
            }
            Self::WasiEnvironment => {
                wasmtime_wasi::p2::bindings::cli::environment::add_to_linker::<_, WasiCli>(
                    linker,
                    WasiCliView::cli,
                )
            }
            Self::WasiFilesystemTypes => {
                wasmtime_wasi::p2::bindings::sync::filesystem::types::add_to_linker::<
                    _,
                    WasiFilesystem,
                >(linker, WasiFilesystemView::filesystem)
            }
            Self::WasiFilesystemPreopens => {
                wasmtime_wasi::p2::bindings::filesystem::preopens::add_to_linker::<_, WasiFilesystem>(
                    linker,
                    WasiFilesystemView::filesystem,
                )
            }
            Self::WasiNetwork => {
                let options = wasmtime_wasi::p2::bindings::sockets::network::LinkOptions::default();
                wasmtime_wasi::p2::bindings::sockets::network::add_to_linker::<_, WasiSockets>(
                    linker,
                    &options,
                    WasiSocketsView::sockets,
                )
            }
            Self::WasiInstanceNetwork => {
                wasmtime_wasi::p2::bindings::sockets::instance_network::add_to_linker::<
                    _,
                    WasiSockets,
                >(linker, WasiSocketsView::sockets)
            }
            Self::WasiTcp => wasmtime_wasi::p2::bindings::sync::sockets::tcp::add_to_linker::<
                _,
                WasiSockets,
            >(linker, WasiSocketsView::sockets),
            Self::WasiTcpCreateSocket => {
                wasmtime_wasi::p2::bindings::sockets::tcp_create_socket::add_to_linker::<
                    _,
                    WasiSockets,
                >(linker, WasiSocketsView::sockets)
            }
            Self::WasiUdp => wasmtime_wasi::p2::bindings::sync::sockets::udp::add_to_linker::<
                _,
                WasiSockets,
            >(linker, WasiSocketsView::sockets),
            Self::WasiUdpCreateSocket => {
                wasmtime_wasi::p2::bindings::sync::sockets::udp_create_socket::add_to_linker::<
                    _,
                    WasiSockets,
                >(linker, WasiSocketsView::sockets)
            }
            Self::WasiIpNameLookup => {
                wasmtime_wasi::p2::bindings::sockets::ip_name_lookup::add_to_linker::<_, WasiSockets>(
                    linker,
                    WasiSocketsView::sockets,
                )
            }
            Self::WasiHttpTypes => {
                let options = wasmtime_wasi_http::p2::bindings::LinkOptions::default();
                wasmtime_wasi_http::p2::bindings::sync::http::types::add_to_linker::<
                    _,
                    wasmtime_wasi_http::WasiHttp,
                >(
                    linker,
                    &options.into(),
                    wasmtime_wasi_http::WasiHttpView::http,
                )
            }
            Self::WasiHttpOutgoingHandler => {
                wasmtime_wasi_http::p2::bindings::sync::http::outgoing_handler::add_to_linker::<
                    _,
                    wasmtime_wasi_http::WasiHttp,
                >(linker, wasmtime_wasi_http::WasiHttpView::http)
            }
            Self::Process => bindings::mimir::plugin::process::add_to_linker::<
                _,
                component::HasSelf<GuestStore>,
            >(linker, |store| store),
            Self::PluginRuntime => bindings::mimir::plugin::plugin_runtime::add_to_linker::<
                _,
                component::HasSelf<GuestStore>,
            >(linker, |store| store),
            Self::PluginState => bindings::mimir::plugin::plugin_state::add_to_linker::<
                _,
                component::HasSelf<GuestStore>,
            >(linker, |store| store),
            Self::PromptContext => bindings::mimir::plugin::prompt_context::add_to_linker::<
                _,
                component::HasSelf<GuestStore>,
            >(linker, |store| store),
            Self::HumanCommands => bindings::mimir::plugin::human_commands::add_to_linker::<
                _,
                component::HasSelf<GuestStore>,
            >(linker, |store| store),
            Self::SessionObservation => {
                bindings::mimir::plugin::session_observation::add_to_linker::<
                    _,
                    component::HasSelf<GuestStore>,
                >(linker, |store| store)
            }
            Self::AgentRuntime => bindings::mimir::plugin::agent_runtime::add_to_linker::<
                _,
                component::HasSelf<GuestStore>,
            >(linker, |store| store),

            Self::AgentInterception => {
                bindings::mimir::plugin::agent_interception::add_to_linker::<
                    _,
                    component::HasSelf<GuestStore>,
                >(linker, |store| store)
            }
            Self::ToolCatalog => bindings::mimir::plugin::tool_catalog::add_to_linker::<
                _,
                component::HasSelf<GuestStore>,
            >(linker, |store| store),
            Self::ModelRuntime => bindings::mimir::plugin::model_runtime::add_to_linker::<
                _,
                component::HasSelf<GuestStore>,
            >(linker, |store| store),

            Self::McpRuntime => bindings::mimir::plugin::mcp_runtime::add_to_linker::<
                _,
                component::HasSelf<GuestStore>,
            >(linker, |store| store),

            Self::TuiBroker => bindings::mimir::plugin::tui_broker::add_to_linker::<
                _,
                component::HasSelf<GuestStore>,
            >(linker, |store| store),

            Self::CallbackHandlers => bindings::mimir::plugin::callback_handlers::add_to_linker::<
                _,
                component::HasSelf<GuestStore>,
            >(linker, |store| store),
        };
        result.map_err(|error| error.to_string())
    }
}

pub(crate) fn inspect_imports(
    engine: &Engine,
    component: &component::Component,
) -> Result<Vec<HostImport>, String> {
    let mut imports = BTreeSet::new();
    for (name, _) in component.component_type().imports(engine) {
        let Some(entry) = IMPORT_REGISTRY.iter().find(|entry| entry.interface == name) else {
            return Err(format!(
                "unsupported Component import {name:?}; only exact registered interface versions are accepted"
            ));
        };
        if let Some(service) = entry.service {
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
        let services = IMPORT_REGISTRY
            .iter()
            .filter_map(|entry| entry.service)
            .collect::<BTreeSet<_>>();
        assert_eq!(interfaces.len(), IMPORT_REGISTRY.len());
        assert_eq!(services.len(), 33);
        assert!(
            interfaces
                .iter()
                .all(|name| { name.ends_with("@1.0.0") || name.ends_with("@0.2.12") })
        );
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
            let engine = Engine::default();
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
    fn recognized_interface_with_unsupported_version_is_rejected() {
        let engine = Engine::default();
        let bytes = wat::parse_str(
            r#"(component
                (type $service (instance))
                (import "mimir:plugin-runtime/plugin-runtime@0.9.0"
                    (instance (type $service))))"#,
        )
        .unwrap();
        let component = component::Component::new(&engine, bytes).unwrap();
        let error = inspect_imports(&engine, &component).unwrap_err();
        assert!(error.contains("plugin-runtime@0.9.0"));
        assert!(error.contains("only exact registered interface versions are accepted"));
    }

    #[test]
    fn excluded_ambient_wasi_interfaces_are_rejected() {
        let engine = Engine::default();
        for interface in [
            "wasi:cli/stdin@0.2.12",
            "wasi:cli/run@0.2.12",
            "wasi:cli/terminal-input@0.2.12",
            "wasi:http/incoming-handler@0.2.12",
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
