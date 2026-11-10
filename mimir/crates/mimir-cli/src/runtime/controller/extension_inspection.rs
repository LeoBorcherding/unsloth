//! Credential-free headless inspection joins native package, selection and mount
//! owners. It does not acquire execution/configuration admission or call guests.
#[cfg(test)]
mod tests;

use std::collections::BTreeMap;

use mimir_plugin::{CatalogScan, Frontend, PluginLifetime, session_control as api};

use super::SessionController;
use crate::runtime::PluginSelectionPlan;

const MAX_PLUGINS: usize = 128;
const MAX_METADATA: usize = 512;

fn bounded(value: &str) -> String {
    let mut end = value.len().min(MAX_METADATA);
    while !value.is_char_boundary(end) {
        end -= 1;
    }
    value[..end].to_string()
}

fn count(value: usize) -> u32 {
    u32::try_from(value).unwrap_or(u32::MAX)
}

/// Session and runtime are independent owners of a durable plugin ID. A manifest
/// lifetime change must not make one owner's applied mount disappear behind the
/// other owner's fresh installed package. The boolean denotes runtime lifetime.
fn package_key(package: &mimir_plugin::Package) -> (String, bool) {
    (
        package.id.clone(),
        package.lifetime == PluginLifetime::Runtime,
    )
}

/// The public projection deliberately excludes configuration and raw failures.
fn plugin_entry(
    package: &mimir_plugin::Package,
    installed: bool,
    plan: &PluginSelectionPlan,
    snapshot: Option<&crate::runtime::host::PluginLoaderSnapshot>,
    frontend: Frontend,
) -> api::PluginInventoryEntry {
    let entry =
        snapshot.and_then(|snapshot| snapshot.entries.iter().find(|entry| entry.id == package.id));
    let live = entry.and_then(|entry| entry.live.as_ref());
    api::PluginInventoryEntry {
        id: bounded(&package.id),
        name: bounded(package.display_name()),
        version: bounded(&package.version.to_string()),
        lifetime: match package.lifetime {
            PluginLifetime::Session => api::ExtensionLifetime::Session,
            PluginLifetime::Runtime => api::ExtensionLifetime::Runtime,
        },
        installed,
        enabled: plan.enabled(&package.id),
        eligible: package.frontends.contains(&frontend),
        selected: plan
            .selected()
            .iter()
            .any(|selected| selected.package.id == package.id),
        selected_frontend: snapshot
            .and_then(|snapshot| snapshot.selected_frontend.as_ref())
            .is_some_and(|id| id == &package.id),
        live: live.is_some_and(|live| {
            live.active_generation.is_some() && live.retirement.is_none() && live.failures.is_none()
        }),
        mounted: live.is_some(),
        pending: entry.is_some_and(crate::runtime::host::ExtensionSnapshot::pending),
        retained: entry.is_some_and(|entry| entry.retained),
        load_failed: entry.is_some_and(|entry| entry.load_failure.is_some()),
        runtime_failed: live
            .is_some_and(|live| live.failures.is_some() || live.retirement.is_some()),
        missing_requirements: live.map_or_else(Vec::new, |live| {
            live.missing_requirements
                .iter()
                .take(32)
                .map(|name| bounded(name))
                .collect()
        }),
        mount_id: live.map(|live| live.mount_id.to_string()),
    }
}

impl SessionController {
    #[expect(
        clippy::too_many_lines,
        reason = "the inspection snapshot is assembled from configuration, reconciliation and live mounts in one pass"
    )]
    pub(crate) async fn inspect_extensions(
        &self,
        operation_id: Option<&str>,
    ) -> api::ExtensionInspection {
        let store = self.runtime.config_store();
        let catalog = CatalogScan::scan(&store.agent_dir().join("plugins"));
        let session = PluginSelectionPlan::from_catalog(
            store,
            &self.cwd,
            self.configuration().settings.project_trusted,
            self.frontend,
            PluginLifetime::Session,
            &catalog,
        );
        let runtime = PluginSelectionPlan::from_catalog(
            store,
            &self.cwd,
            false,
            self.runtime.frontend,
            PluginLifetime::Runtime,
            &catalog,
        );
        let session_snapshot = {
            let host = self.host.try_lock().ok();
            match host.as_ref().and_then(|host| host.as_ref()) {
                Some(host) => Some(host.plugin_snapshot(&session).await),
                None => None,
            }
        };
        let runtime_snapshot = self.runtime.process_plugin_snapshot(&runtime).await;
        let mut diagnostics = api::ExtensionDiagnostics {
            catalog: count(catalog.diagnostics.len()),
            selection: count(
                session
                    .diagnostics()
                    .len()
                    .saturating_sub(catalog.diagnostics.len())
                    + runtime
                        .diagnostics()
                        .len()
                        .saturating_sub(catalog.diagnostics.len()),
            ),
            load: 0,
            runtime: 0,
        };
        let mut packages = catalog
            .packages
            .iter()
            .map(|package| (package_key(package), package))
            .collect::<BTreeMap<_, _>>();
        // Removed/invalid source or a changed installed lifetime can leave an
        // applied mount in either owner. Preserve its exact lifetime and mount;
        // installed=false means no valid package with this ID and lifetime exists.
        for snapshot in [&session_snapshot, &runtime_snapshot].into_iter().flatten() {
            for entry in &snapshot.entries {
                if let Some(live) = &entry.live {
                    packages
                        .entry(package_key(&live.applied.package))
                        .or_insert(&live.applied.package);
                }
                if let Some(failure) = &entry.load_failure {
                    packages
                        .entry(package_key(&failure.attempted.package))
                        .or_insert(&failure.attempted.package);
                }
                diagnostics.load = diagnostics
                    .load
                    .saturating_add(u32::from(entry.load_failure.is_some()));
                diagnostics.runtime = diagnostics.runtime.saturating_add(u32::from(
                    entry
                        .live
                        .as_ref()
                        .is_some_and(|live| live.failures.is_some() || live.retirement.is_some()),
                ));
            }
        }
        let omitted_plugins = packages.len().saturating_sub(MAX_PLUGINS) as u64;
        let plugins = packages
            .into_values()
            .take(MAX_PLUGINS)
            .map(|package| {
                let (plan, snapshot, frontend) = match package.lifetime {
                    PluginLifetime::Session => (&session, session_snapshot.as_ref(), self.frontend),
                    PluginLifetime::Runtime => {
                        (&runtime, runtime_snapshot.as_ref(), self.runtime.frontend)
                    }
                };
                let installed = catalog.packages.iter().any(|installed| {
                    installed.id == package.id && installed.lifetime == package.lifetime
                });
                plugin_entry(package, installed, plan, snapshot, frontend)
            })
            .collect();
        api::ExtensionInspection {
            session_id: self.session_id.clone(),
            frontend: match self.frontend {
                Frontend::Tui => api::ExtensionFrontend::Tui,
                Frontend::Headless => api::ExtensionFrontend::Headless,
            },
            session_live_available: session_snapshot.is_some(),
            runtime_live_available: runtime_snapshot.is_some(),
            plugins,
            omitted_plugins,
            diagnostics,
            reload: self.plugin_reload_status(operation_id),
        }
    }
}
