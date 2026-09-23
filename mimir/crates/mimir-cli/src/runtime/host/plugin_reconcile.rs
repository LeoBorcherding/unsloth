//! Desired/live plugin reconciliation for one composition root.

use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

use mimir_plugin::{FoundationHost, GuestComponent, MountedPlugin};
use mimir_runtime::{
    Context, ContextDiagnostic, DiagnosticStage as ContextDiagnosticStage, MountId,
};

use super::super::plugins::SelectedPlugin;

use super::{PluginSelectionPlan, RuntimeHost, SessionFrontend};

struct LivePlugin {
    selected: super::super::plugins::SelectedPlugin,
    fingerprint: [u8; 32],
    mount: MountedPlugin,
}

impl LivePlugin {
    async fn is_healthy(&self) -> bool {
        let mount = self.mount.mount();
        mount.is_retiring().await == Some(false) && mount.failure().await.is_none()
    }
}

struct PreparedPlugin {
    selected: super::super::plugins::SelectedPlugin,
    fingerprint: [u8; 32],
    component: Arc<GuestComponent>,
}

/// Read-only projection for one loader root, joined to the caller's fresh selection.
/// Selection diagnostics also cover invalid packages without a loader entry.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct PluginLoaderSnapshot {
    pub(crate) entries: Vec<PluginSnapshot>,
    pub(crate) selection_diagnostics: Vec<String>,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct PluginSnapshot {
    pub(crate) id: String,
    pub(crate) desired: Option<SelectedPlugin>,
    /// Invalid selection may retain an old mount even without a desired package.
    pub(crate) removal_blocked: bool,
    pub(crate) live: Option<PluginMountSnapshot>,
    pub(crate) load_failure: Option<PluginLoadFailure>,
}

/// Exact mount observations, not an inference that a loader entry is active.
/// Queries do not run guest code. They are individually synchronized, not an
/// atomic lifecycle transaction: a mount can transition while being observed.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct PluginMountSnapshot {
    /// Package version and configuration/policy used to create this mount.
    /// Usage authorization is still resolved dynamically by the host.
    pub(crate) applied: SelectedPlugin,
    pub(crate) fingerprint: [u8; 32],
    pub(crate) mount_id: MountId,
    /// None means the Context has already removed this exact mount.
    pub(crate) retiring: Option<bool>,
    pub(crate) stuck_retiring: Option<String>,
    pub(crate) failures: Option<Vec<ContextDiagnostic>>,
    /// Empty does not prove activation: activation/recovery may be in flight.
    pub(crate) missing_requirements: Vec<&'static str>,
}

/// Latest unsuccessful preparation or mount admission, with its attempted
/// identity so it cannot be mistaken for a failure of a newer desired revision.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct PluginLoadFailure {
    pub(crate) attempted: SelectedPlugin,
    pub(crate) diagnostic: String,
}

#[derive(Default)]
pub(super) struct PluginLoader {
    entries: BTreeMap<String, LivePlugin>,
    load_failures: BTreeMap<String, PluginLoadFailure>,
}

#[derive(Default)]
pub(crate) struct ReconcileOutcome {
    pub(crate) changed: usize,
    pub(crate) diagnostics: Vec<String>,
}

impl ReconcileOutcome {
    pub(crate) fn merge(&mut self, other: Self) {
        self.changed += other.changed;
        self.diagnostics.extend(other.diagnostics);
    }
}

impl std::fmt::Debug for PluginLoader {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("PluginLoader")
            .field("entries", &self.entries.len())
            .field("load_failures", &self.load_failures.len())
            .finish()
    }
}

impl PluginLoader {
    /// Requires only shared loader access and short Context query locks. No
    /// reconciliation, filesystem reads, execution lease, or guest calls occur.
    pub(super) async fn snapshot(&self, selection: &PluginSelectionPlan) -> PluginLoaderSnapshot {
        let desired = selection
            .selected()
            .iter()
            .map(|selected| (selected.package.id.clone(), selected))
            .collect::<BTreeMap<_, _>>();
        let ids = desired
            .keys()
            .chain(self.entries.keys())
            .chain(self.load_failures.keys())
            .cloned()
            .collect::<BTreeSet<_>>();
        let mut entries = Vec::with_capacity(ids.len());
        for id in ids {
            let live = if let Some(entry) = self.entries.get(&id) {
                let mount = entry.mount.mount();
                Some(PluginMountSnapshot {
                    applied: entry.selected.clone(),
                    fingerprint: entry.fingerprint,
                    mount_id: mount.id(),
                    failures: mount.failure().await,
                    missing_requirements: mount.missing_requirements().await,
                    stuck_retiring: mount.stuck_retiring().await,
                    retiring: mount.is_retiring().await,
                })
            } else {
                None
            };
            entries.push(PluginSnapshot {
                desired: desired.get(&id).map(|selected| (*selected).clone()),
                removal_blocked: selection.blocks_removal(&id),
                load_failure: self.load_failures.get(&id).cloned(),
                id,
                live,
            });
        }
        PluginLoaderSnapshot {
            entries,
            selection_diagnostics: selection.diagnostics().to_vec(),
        }
    }

    pub(super) fn names(&self) -> Vec<String> {
        self.entries.keys().cloned().collect()
    }

    #[cfg(test)]
    pub(super) fn mount(&self, id: &str) -> Option<Arc<mimir_runtime::MountHandle>> {
        self.entries.get(id).map(|entry| entry.mount.mount())
    }

    #[cfg(test)]
    pub(super) fn mounts(&self) -> Vec<&MountedPlugin> {
        self.entries.values().map(|entry| &entry.mount).collect()
    }

    fn record_load_failure(&mut self, selected: &SelectedPlugin, diagnostic: String) -> String {
        self.load_failures.insert(
            selected.package.id.clone(),
            PluginLoadFailure {
                attempted: selected.clone(),
                diagnostic: diagnostic.clone(),
            },
        );
        diagnostic
    }

    pub(super) async fn reconcile(
        &mut self,
        runtime: &RuntimeHost,
        context: &Context,
        foundation: &FoundationHost,
        selection: &PluginSelectionPlan,
        frontend: SessionFrontend,
    ) -> ReconcileOutcome {
        let mut changed = BTreeSet::new();
        let mut diagnostics = selection.diagnostics().to_vec();
        let desired_ids = selection
            .selected()
            .iter()
            .map(|selected| selected.package.id.clone())
            .collect::<BTreeSet<_>>();
        self.load_failures
            .retain(|id, _| desired_ids.contains(id) || selection.blocks_removal(id));

        for id in self.entries.keys().cloned().collect::<Vec<_>>() {
            if desired_ids.contains(&id) || selection.blocks_removal(&id) {
                continue;
            }
            let mount = self.entries[&id].mount.mount();
            mount.retire().await;
            if let Some(error) = mount.stuck_retiring().await {
                diagnostics.push(format!(
                    "plugin={id} frontend={} stage=retirement: {error}",
                    frontend.as_str()
                ));
            } else {
                self.entries.remove(&id);
                changed.insert(id.clone());
                diagnostics.push(format!(
                    "plugin={id} frontend={} stage=inactive: removed from desired state",
                    frontend.as_str()
                ));
            }
        }

        for selected in selection.selected() {
            let id = selected.package.id.clone();
            let prepared = match prepare(runtime, selected, frontend).await {
                Ok(prepared) => prepared,
                Err(error) => {
                    diagnostics.push(self.record_load_failure(selected, error));
                    continue;
                }
            };
            self.load_failures.remove(&id);
            let unchanged = if let Some(entry) = self.entries.get(&id) {
                entry.fingerprint == prepared.fingerprint
                    && entry.selected == prepared.selected
                    && entry.is_healthy().await
            } else {
                false
            };
            if unchanged {
                continue;
            }
            if let Some(entry) = self.entries.get(&id) {
                let mount = entry.mount.mount();
                mount.retire().await;
                if let Some(error) = mount.stuck_retiring().await {
                    diagnostics.push(format!(
                        "plugin={id} frontend={} stage=retirement: replacement blocked: {error}",
                        frontend.as_str()
                    ));
                    continue;
                }
                self.entries.remove(&id);
                changed.insert(id.clone());
            }

            let mount = match context
                .mount(Arc::clone(&prepared.component) as Arc<dyn mimir_runtime::Component>)
                .await
            {
                Ok(mount) => mount,
                Err(error) => {
                    let diagnostic = format!(
                        "plugin={id} path={} frontend={} stage=mount: {error}",
                        prepared.selected.package.package_path.display(),
                        frontend.as_str()
                    );
                    diagnostics.push(self.record_load_failure(&prepared.selected, diagnostic));
                    continue;
                }
            };
            let mounted = MountedPlugin::new(id.clone(), mount, &prepared.component);
            changed.insert(id.clone());
            append_mount_state(&mut diagnostics, &mounted, &prepared.selected, frontend).await;
            diagnostics.extend(foundation.take_diagnostics(&id).into_iter().filter_map(
                |diagnostic| super::super::plugins::startup_diagnostic(diagnostic, frontend),
            ));
            self.entries.insert(
                id,
                LivePlugin {
                    selected: prepared.selected,
                    fingerprint: prepared.fingerprint,
                    mount: mounted,
                },
            );
        }
        ReconcileOutcome {
            changed: changed.len(),
            diagnostics,
        }
    }

    pub(super) async fn report_stuck_retirements(&self, lifetime: &str) -> Vec<String> {
        let mut errors = Vec::new();
        for (id, entry) in &self.entries {
            if let Some(error) = entry.mount.mount().stuck_retiring().await {
                errors.push(format!(
                    "{lifetime} plugin {id} retirement did not settle: {error}"
                ));
            }
        }
        errors
    }
}

async fn prepare(
    runtime: &RuntimeHost,
    selected: &super::super::plugins::SelectedPlugin,
    frontend: SessionFrontend,
) -> Result<PreparedPlugin, String> {
    let engine = runtime.plugin_runtime.as_ref().map_err(|error| format!(
        "plugin={} path={} frontend={} stage=runtime: Wasmtime engine initialization failed: {error}",
        selected.package.id, selected.package.package_path.display(), frontend.as_str()
    ))?.clone();
    let package = selected.package.clone();
    let factory = tokio::task::spawn_blocking(move || engine.compile(&package))
        .await
        .map_err(|error| {
            format!(
                "plugin={} frontend={} stage=compilation: {error}",
                selected.package.id,
                frontend.as_str()
            )
        })?
        .map_err(|diagnostic| diagnostic.attributed(frontend))?;
    let fingerprint = factory.fingerprint();
    let mut factory = factory.with_memory_limit(selected.memory_limit);
    if let Some(timeout) = selected.activation_timeout {
        factory = factory.with_activation_timeout(timeout);
    }
    let component = factory
        .instantiate_with_configuration(selected.config.to_string())
        .map_err(|diagnostic| diagnostic.attributed(frontend))?;
    Ok(PreparedPlugin {
        selected: selected.clone(),
        fingerprint,
        component: Arc::new(component),
    })
}

async fn append_mount_state(
    diagnostics: &mut Vec<String>,
    mounted: &MountedPlugin,
    selected: &super::super::plugins::SelectedPlugin,
    frontend: SessionFrontend,
) {
    if let Some(failures) = mounted.mount().failure().await {
        diagnostics.extend(failures.into_iter().map(|failure| {
            let stage = match failure.stage() {
                ContextDiagnosticStage::Activation => "activation",
                ContextDiagnosticStage::Carrier => "carrier",
                ContextDiagnosticStage::Recovery => "recovery",
            };
            format!(
                "plugin={} path={} frontend={} stage={stage}: {}",
                selected.package.id,
                selected.package.package_path.display(),
                frontend.as_str(),
                failure.message()
            )
        }));
    }
    let missing = mounted.mount().missing_requirements().await;
    if !missing.is_empty() {
        diagnostics.push(format!(
            "plugin={} path={} frontend={} stage=inactive: missing Services: {}",
            selected.package.id,
            selected.package.package_path.display(),
            frontend.as_str(),
            missing.join(", ")
        ));
    }
}

#[cfg(test)]
#[path = "plugin_reconcile_tests.rs"]
mod lifecycle_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use std::{fs, path::Path};

    const COMPONENT: &str = r#"
(component
  (type $runtime-type (instance (export "call-context" (type (sub resource)))))
  (import "mimir:plugin-core/plugin-runtime@2.0.0" (instance $runtime (type $runtime-type)))
  (alias export $runtime "call-context" (type $call-context))
  (core func $drop-context (canon resource.drop $call-context))
  (core instance $host (export "drop-context" (func $drop-context)))
  (core module $module
    (import "host" "drop-context" (func $drop-context (param i32)))
    (func (export "activate") (param i32) local.get 0 call $drop-context))
  (core instance $instance (instantiate $module (with "host" (instance $host))))
  (func $activate (param "context" (borrow $call-context)) (canon lift (core func $instance "activate")))
  (instance $lifecycle (export "activate" (func $activate)))
  (export "mimir:plugin-core/lifecycle@2.0.0" (instance $lifecycle)))
"#;

    fn install(agent: &Path) -> std::path::PathBuf {
        let package = agent.join("plugins/com.example.reload");
        fs::create_dir_all(&package).unwrap();
        fs::write(
            package.join("plugin.wasm"),
            wat::parse_str(COMPONENT).unwrap(),
        )
        .unwrap();
        fs::write(
            package.join(mimir_plugin::MANIFEST_FILE_NAME),
            "manifest_version = 1\nid = \"com.example.reload\"\nversion = \"1.0.0\"\nartifact = \"plugin.wasm\"\n",
        ).unwrap();
        package
    }

    fn headless_foundation(agent: &Path, cwd: &Path) -> Arc<FoundationHost> {
        Arc::new(FoundationHost::new(
            agent.join("plugin-state"),
            SessionFrontend::Headless,
            "session",
            cwd,
            mimir_tools::prompt_context::PromptContextRegistry::new(),
        ))
    }

    #[tokio::test]
    async fn reconcile_preserves_unchanged_and_invalid_desired_but_honors_disable() {
        let temp = tempfile::tempdir().unwrap();
        let agent = temp.path().join("agent");
        let package = install(&agent);
        let store = crate::config::ConfigStore::from_agent_dir(&agent);
        let runtime = RuntimeHost::new(store.clone(), SessionFrontend::Headless);
        let context = Context::new();
        let foundation = headless_foundation(&agent, temp.path());
        context.mount(foundation.clone()).await.unwrap();
        let mut loader = PluginLoader::default();
        let select = || {
            super::super::super::select_plugins(
                &store,
                temp.path(),
                true,
                SessionFrontend::Headless,
                mimir_plugin::PluginLifetime::Session,
            )
        };

        assert!(
            loader
                .reconcile(
                    &runtime,
                    &context,
                    &foundation,
                    &select(),
                    SessionFrontend::Headless
                )
                .await
                .diagnostics
                .is_empty()
        );
        let first = loader.mount("com.example.reload").unwrap().id();
        loader
            .reconcile(
                &runtime,
                &context,
                &foundation,
                &select(),
                SessionFrontend::Headless,
            )
            .await;
        assert_eq!(loader.mount("com.example.reload").unwrap().id(), first);

        fs::write(
            agent.join("settings.json"),
            r#"{"plugins":{"com.example.reload":{"config":{"revision":2}}}}"#,
        )
        .unwrap();
        loader
            .reconcile(
                &runtime,
                &context,
                &foundation,
                &select(),
                SessionFrontend::Headless,
            )
            .await;
        let replacement = loader.mount("com.example.reload").unwrap().id();
        assert_ne!(replacement, first);

        fs::write(
            package.join(mimir_plugin::MANIFEST_FILE_NAME),
            "not valid toml = [",
        )
        .unwrap();
        let diagnostics = loader
            .reconcile(
                &runtime,
                &context,
                &foundation,
                &select(),
                SessionFrontend::Headless,
            )
            .await;
        assert!(
            diagnostics
                .diagnostics
                .iter()
                .any(|message| message.contains("stage=manifest"))
        );
        assert_eq!(
            loader.mount("com.example.reload").unwrap().id(),
            replacement
        );

        fs::write(
            agent.join("settings.json"),
            r#"{"plugins":{"com.example.reload":{"enabled":false}}}"#,
        )
        .unwrap();
        loader
            .reconcile(
                &runtime,
                &context,
                &foundation,
                &select(),
                SessionFrontend::Headless,
            )
            .await;
        assert!(loader.mount("com.example.reload").is_none());
        context.shutdown().await;
    }
}
