//! Join package/server sources with owner observations before constructing rows.
use std::{collections::BTreeSet, path::Path};

use super::{ExtensionEntry, ExtensionInventory, ExtensionScope, ExtensionTab, ExtensionTarget};
use crate::{
    config::ConfigStore,
    mcp::{McpManagementSnapshot, McpManagementSource, McpServerStatus, inventory::McpConfigState},
    runtime::{PluginLoaderSnapshot, PluginSelectionPlan},
};
use mimir_plugin::{CatalogScan, Frontend, PluginLifetime};

impl ExtensionInventory {
    pub(crate) fn plugins(
        &mut self,
        catalog: &CatalogScan,
        session: &PluginSelectionPlan,
        runtime: &PluginSelectionPlan,
        snapshots: &[PluginLoaderSnapshot],
    ) {
        let ids = catalog
            .packages
            .iter()
            .map(|package| &package.id)
            .chain(
                snapshots
                    .iter()
                    .flat_map(|snapshot| snapshot.entries.iter().map(|entry| &entry.id)),
            )
            .collect::<BTreeSet<_>>();
        for id in ids {
            let package = catalog.packages.iter().find(|package| &package.id == id);
            let is_runtime = package
                .is_some_and(|package| package.lifetime == PluginLifetime::Runtime)
                || (package.is_none()
                    && snapshots
                        .iter()
                        .flat_map(|snapshot| &snapshot.entries)
                        .any(|entry| {
                            &entry.id == id
                                && entry.live.as_ref().is_some_and(|live| {
                                    live.applied.package.lifetime == PluginLifetime::Runtime
                                })
                        }));
            let plan = if is_runtime { runtime } else { session };
            let selected = plan.selected().iter().any(|entry| &entry.package.id == id);
            let status = package.map_or("pending removal", |package| {
                if !package.frontends.contains(&Frontend::Tui) {
                    "inapplicable"
                } else if plan.blocks_removal(id) {
                    "invalid"
                } else if selected {
                    "installed"
                } else {
                    "disabled"
                }
            });
            let mut details = package.map_or_else(Vec::new, plugin_details);
            let status = plugin_observation(id, snapshots, &mut details).unwrap_or(status);
            self.entries.push(ExtensionEntry {
                id: format!("plugin:{id}"),
                tab: ExtensionTab::Plugins,
                scope: ExtensionScope::Global,
                name: package
                    .and_then(|package| package.metadata.name.clone())
                    .unwrap_or_else(|| id.clone()),
                description: package.map_or_else(
                    || "Removed package; retained mount".into(),
                    |package| {
                        format!(
                            "{id} v{} · {}",
                            package.version,
                            if is_runtime { "runtime" } else { "session" }
                        )
                    },
                ),
                status: status.into(),
                details,
                target: ExtensionTarget::Plugin {
                    id: id.clone(),
                    runtime: is_runtime,
                },
                enabled: selected,
                editable: true,
            });
        }
        for diagnostic in catalog
            .diagnostics
            .iter()
            .map(|diagnostic| diagnostic.attributed(Frontend::Tui))
            .chain(
                session
                    .diagnostics()
                    .iter()
                    .chain(runtime.diagnostics())
                    .cloned(),
            )
        {
            self.diagnostic(ExtensionTab::Plugins, diagnostic);
        }
    }

    pub(crate) fn mcp(
        &mut self,
        store: &ConfigStore,
        cwd: &Path,
        trusted: bool,
        snapshot: Result<McpManagementSnapshot, String>,
    ) {
        use crate::mcp::inventory::McpConfigScope;
        let catalog = crate::mcp::inventory::load(store.agent_dir(), cwd, trusted);
        let mut snapshot = match snapshot {
            Ok(snapshot) => snapshot,
            Err(message) => {
                self.diagnostic(ExtensionTab::Mcp, message);
                McpManagementSnapshot::default()
            }
        };
        for (index, entry) in catalog.entries.iter().enumerate() {
            let document = &catalog.documents[entry.document];
            let effective = catalog.effective.get(&entry.name);
            let state = effective
                .filter(|effective| effective.entry == index)
                .map_or(entry.state, |effective| effective.state);
            let shadowed = !catalog.contributes(index) && document.trusted;
            let mut status = if shadowed {
                "shadowed"
            } else {
                match state {
                    McpConfigState::Enabled => "configured",
                    McpConfigState::Disabled => "disabled",
                    McpConfigState::Tombstoned => "removed",
                    McpConfigState::Invalid => "invalid",
                    McpConfigState::TrustBlocked => "untrusted",
                    McpConfigState::LimitExceeded => "limit exceeded",
                }
            };
            let mut details = vec![
                document.path.display().to_string(),
                entry.redacted_definition().to_string(),
            ];
            details.extend(entry.diagnostics.clone());
            if let Some(effective) = effective {
                details.extend(effective.field_origins.iter().map(|(field, source)| {
                    format!(
                        "{field}: {}",
                        catalog.documents[catalog.entries[*source].document]
                            .path
                            .display()
                    )
                }));
            }
            if let Some(position) = snapshot.servers.iter().position(|server| {
                server.source == McpManagementSource::Configured
                    && server.name == entry.name
                    && server.desired_path.as_deref() == Some(document.path.as_path())
            }) {
                let server = snapshot.servers.remove(position);
                details.extend(server.diagnostics);
                if let Some(live) = &server.live {
                    mcp_details(&mut details, live);
                }
                if !shadowed
                    && !matches!(
                        state,
                        McpConfigState::Invalid
                            | McpConfigState::TrustBlocked
                            | McpConfigState::LimitExceeded
                    )
                {
                    if server.pending_apply {
                        status = "pending apply";
                    } else if let Some(live) = &server.live {
                        status = live.state.as_str();
                    }
                }
            }
            self.entries.push(ExtensionEntry {
                id: format!("mcp:{}:{}", document.path.display(), entry.name),
                tab: ExtensionTab::Mcp,
                scope: match document.scope {
                    McpConfigScope::Global => ExtensionScope::Global,
                    McpConfigScope::Workspace => ExtensionScope::Workspace,
                },
                name: entry.name.clone(),
                description: effective
                    .and_then(|entry| entry.transport)
                    .unwrap_or("configuration")
                    .into(),
                status: status.into(),
                details,
                enabled: state == McpConfigState::Enabled,
                editable: document.trusted,
                target: ExtensionTarget::Mcp {
                    name: entry.name.clone(),
                    edit: catalog.begin_edit(index, trusted).ok(),
                },
            });
        }
        self.retained_mcp(snapshot);
        for document in catalog.documents {
            for warning in document.diagnostics {
                self.diagnostic(ExtensionTab::Mcp, warning);
            }
        }
    }

    fn retained_mcp(&mut self, snapshot: McpManagementSnapshot) {
        for server in snapshot.servers {
            let id = match server.source {
                McpManagementSource::Configured => server.desired_path.as_ref().map_or_else(
                    || format!("mcp:retained:{}", server.name),
                    |path| format!("mcp:{}:{}", path.display(), server.name),
                ),
                source => format!("mcp:{source:?}:{}", server.name),
            };
            let mut details = vec![if server.source.read_only() {
                "Session/attachment-owned definition; read-only.".into()
            } else {
                "Removed source; connection retained until Apply.".into()
            }];
            details.extend(server.diagnostics);
            if let Some(live) = &server.live {
                mcp_details(&mut details, live);
            }
            let status = if server.pending_apply {
                if server.desired_state.is_none() {
                    "pending removal"
                } else {
                    "pending apply"
                }
            } else {
                server
                    .live
                    .as_ref()
                    .map_or("not connected", |live| live.state.as_str())
            };
            self.entries.push(ExtensionEntry {
                id,
                tab: ExtensionTab::Mcp,
                scope: ExtensionScope::Effective,
                name: server.name.clone(),
                description: format!("{:?}", server.source),
                status: status.into(),
                details,
                target: ExtensionTarget::Mcp {
                    name: server.name,
                    edit: None,
                },
                enabled: true,
                editable: false,
            });
        }
        for diagnostic in snapshot.diagnostics {
            self.diagnostic(ExtensionTab::Mcp, diagnostic);
        }
    }
}

fn plugin_details(package: &mimir_plugin::Package) -> Vec<String> {
    let provenance = match mimir_plugin::InstallReceipt::read(&package.package_path) {
        Ok(Some(receipt)) => format!("Source: {}", receipt.resolved),
        Ok(None) => "Source: local placement (no install receipt)".into(),
        Err(_) => "Source: invalid install receipt".into(),
    };
    let metadata = &package.metadata;
    let mut details = Vec::new();
    details.extend(metadata.description.clone());
    if !metadata.authors.is_empty() {
        details.push(format!("Authors: {}", metadata.authors.join(", ")));
    }
    details.extend(
        metadata
            .homepage
            .iter()
            .map(|url| format!("Homepage: {url}")),
    );
    details.extend(
        metadata
            .license
            .iter()
            .map(|license| format!("License: {license}")),
    );
    if !metadata.keywords.is_empty() {
        details.push(format!("Keywords: {}", metadata.keywords.join(", ")));
    }
    details.extend([
        package.package_path.display().to_string(),
        provenance,
        format!(
            "Manifest configuration: {}",
            package
                .configuration
                .as_ref()
                .map_or_else(|| "none".into(), ToString::to_string)
        ),
        "Compatibility is checked on install and Apply; load failures are retained below.".into(),
        "Package is global; configuration and private state survive removal.".into(),
    ]);
    details
}

fn plugin_observation(
    id: &str,
    snapshots: &[PluginLoaderSnapshot],
    details: &mut Vec<String>,
) -> Option<&'static str> {
    let mut status = None;
    for plugin in snapshots
        .iter()
        .flat_map(|snapshot| &snapshot.entries)
        .filter(|entry| entry.id == id)
    {
        if let Some(live) = &plugin.live {
            details.push(format!(
                "Mounted version: {} · mount {:?}",
                live.applied.package.version, live.mount_id
            ));
            status = Some(
                if live.stuck_retiring.is_some() || live.retiring == Some(true) {
                    "retiring"
                } else if live.retiring.is_none() {
                    "retired"
                } else if live.failures.is_some() {
                    "failed"
                } else if plugin.pending() {
                    "pending apply"
                } else if !live.missing_requirements.is_empty() {
                    "inactive"
                } else {
                    "mounted"
                },
            );
            details.extend(live.stuck_retiring.iter().cloned());
            if let Some(failures) = &live.failures {
                details.push(format!("Activation failures: {failures:?}"));
            }
            if !live.missing_requirements.is_empty() {
                details.push(format!(
                    "Missing services: {}",
                    live.missing_requirements.join(", ")
                ));
            }
            details.push("Mounted is not proof of activation; observations may change during refresh. Usage authorization is re-read independently of remounting.".into());
        } else if plugin.desired.is_some() {
            status = Some("pending apply");
        }
        if let Some(failure) = &plugin.load_failure {
            details.push(failure.diagnostic.clone());
            status = Some("load failed");
        }
        if plugin.retained {
            details.push("Invalid selection retained the old generation; repair configuration before applying.".into());
        }
    }
    status
}

fn mcp_details(details: &mut Vec<String>, live: &McpServerStatus) {
    details.push(format!(
        "Live: {} · transport: {} · tools: {}",
        live.state.as_str(),
        live.transport,
        live.tool_count
            .map_or_else(|| "unknown".into(), |count| count.to_string())
    ));
    details.extend(live.error.iter().cloned());
}
