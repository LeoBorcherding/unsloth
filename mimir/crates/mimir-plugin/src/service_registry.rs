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
};

/// One exact executable Service import accepted by the current Component carrier.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(crate) enum HostImport {
    Configuration,
    OperationContext,
    Diagnostics,
    PrivateStorage,
    PromptContext,
    HumanCommands,
    SessionObservation,
    AgentInterception,
    ToolCatalog,
    CallbackHandlers,
}

#[derive(Clone, Copy)]
struct ImportEntry {
    interface: &'static str,
    service: Option<HostImport>,
    #[allow(dead_code)]
    fixture: &'static str,
}

/// Sole inventory of every exact Component import accepted by the carrier.
/// Callback resources are structural rather than semantic Service requirements,
/// but their exact import still owns its selective linker binding here.
const IMPORT_REGISTRY: [ImportEntry; 11] = [
    ImportEntry {
        interface: "mimir:plugin-runtime/configuration@1.0.0",
        service: Some(HostImport::Configuration),
        fixture: "testdata/issue-31-workflow/plugin.wasm",
    },
    ImportEntry {
        interface: "mimir:plugin-runtime/operation-context@1.0.0",
        service: Some(HostImport::OperationContext),
        fixture: "testdata/issue-31-workflow/plugin.wasm",
    },
    ImportEntry {
        interface: "mimir:plugin-runtime/diagnostics@1.0.0",
        service: Some(HostImport::Diagnostics),
        fixture: "testdata/issue-31-policy/plugin.wasm",
    },
    ImportEntry {
        interface: "mimir:plugin-runtime/private-storage@1.0.0",
        service: Some(HostImport::PrivateStorage),
        fixture: "testdata/issue-31-policy/plugin.wasm",
    },
    ImportEntry {
        interface: "mimir:plugin-runtime/prompt-context@1.0.0",
        service: Some(HostImport::PromptContext),
        fixture: "testdata/issue-31-workflow/plugin.wasm",
    },
    ImportEntry {
        interface: "mimir:plugin-runtime/human-commands@1.0.0",
        service: Some(HostImport::HumanCommands),
        fixture: "src/human_command_guest.wasm",
    },
    ImportEntry {
        interface: "mimir:plugin-runtime/session-observation@1.0.0",
        service: Some(HostImport::SessionObservation),
        fixture: "testdata/issue-31-policy/plugin.wasm",
    },
    ImportEntry {
        interface: "mimir:plugin-runtime/agent-interception@1.0.0",
        service: Some(HostImport::AgentInterception),
        fixture: "src/agent_interceptor_guest.wasm",
    },
    ImportEntry {
        interface: "mimir:plugin-runtime/tool-catalog@1.0.0",
        service: Some(HostImport::ToolCatalog),
        fixture: "src/tool_catalog_guest.wasm",
    },
    ImportEntry {
        interface: "mimir:plugin-runtime/callback-handlers@1.0.0",
        service: Some(HostImport::CallbackHandlers),
        fixture: "src/human_command_guest.wasm",
    },
    ImportEntry {
        interface: "mimir:plugin-runtime/agent-interceptor@1.0.0",
        service: None,
        fixture: "src/agent_interceptor_guest.wasm",
    },
];

impl HostImport {
    pub(crate) const fn diagnostic_name(self) -> &'static str {
        match self {
            Self::Configuration | Self::OperationContext | Self::Diagnostics => "Plugin Runtime",
            Self::PrivateStorage => "Plugin State",
            Self::PromptContext => "Prompt and Context Registry",
            Self::HumanCommands => "Human Command Registry",
            Self::SessionObservation | Self::AgentInterception => "Agent Runtime",
            Self::ToolCatalog => "Tool Catalog",
            Self::CallbackHandlers => "Callback Handlers",
        }
    }

    fn add_requirement(self, spec: ComponentSpec) -> ComponentSpec {
        match self {
            Self::Configuration | Self::OperationContext | Self::Diagnostics => {
                spec.require(PLUGIN_RUNTIME_SERVICE)
            }
            Self::PrivateStorage => spec.require(PLUGIN_STATE_SERVICE),
            Self::PromptContext => spec.require(PROMPT_CONTEXT_SERVICE),
            Self::HumanCommands => spec.require(HUMAN_COMMANDS_SERVICE),
            Self::SessionObservation | Self::AgentInterception => {
                spec.require(AGENT_RUNTIME_SERVICE)
            }
            Self::ToolCatalog => spec.require(TOOL_CATALOG_SERVICE),
            Self::CallbackHandlers => spec,
        }
    }

    pub(crate) fn add_to_linker(
        self,
        linker: &mut component::Linker<GuestStore>,
    ) -> Result<(), String> {
        let result = match self {
            Self::Configuration => bindings::mimir::plugin::configuration::add_to_linker::<
                _,
                component::HasSelf<GuestStore>,
            >(linker, |store| store),
            Self::OperationContext => bindings::mimir::plugin::operation_context::add_to_linker::<
                _,
                component::HasSelf<GuestStore>,
            >(linker, |store| store),
            Self::Diagnostics => bindings::mimir::plugin::diagnostics::add_to_linker::<
                _,
                component::HasSelf<GuestStore>,
            >(linker, |store| store),
            Self::PrivateStorage => bindings::mimir::plugin::private_storage::add_to_linker::<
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
        assert_eq!(services.len(), 10);
        assert!(interfaces.iter().all(|name| name.ends_with("@1.0.0")));
        for entry in IMPORT_REGISTRY {
            let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(entry.fixture);
            let bytes = std::fs::read(&path).unwrap_or_else(|error| {
                panic!("cannot read registry fixture {}: {error}", path.display())
            });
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
        }
    }

    #[test]
    fn recognized_interface_with_unsupported_version_is_rejected() {
        let engine = Engine::default();
        let bytes = wat::parse_str(
            r#"(component
                (type $service (instance))
                (import "mimir:plugin-runtime/configuration@0.9.0"
                    (instance (type $service))))"#,
        )
        .unwrap();
        let component = component::Component::new(&engine, bytes).unwrap();
        let error = inspect_imports(&engine, &component).unwrap_err();
        assert!(error.contains("configuration@0.9.0"));
        assert!(error.contains("only exact registered interface versions are accepted"));
    }
}
