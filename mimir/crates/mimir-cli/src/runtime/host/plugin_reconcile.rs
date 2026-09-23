//! Plugins as one extension kind of the shared reconciler, for one composition
//! root (the process runtime root or a session root).

use std::sync::Arc;

use mimir_plugin::{FoundationHost, GuestComponent};
use mimir_runtime::{Component, Context, MountHandle};

use super::super::plugins::SelectedPlugin;
pub(crate) use super::reconcile::ReconcileOutcome;
use super::reconcile::{ExtensionKind, ExtensionSnapshot, Reconciler};

use super::{PluginSelectionPlan, RuntimeHost, SessionFrontend};

pub(crate) type PluginSnapshot = ExtensionSnapshot<SelectedPlugin>;

/// Loader entries joined to the caller's fresh selection. Selection diagnostics
/// also cover invalid packages without a loader entry.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct PluginLoaderSnapshot {
    pub(crate) entries: Vec<PluginSnapshot>,
    pub(crate) selection_diagnostics: Vec<String>,
}

struct PluginKind<'a> {
    runtime: &'a RuntimeHost,
    foundation: &'a FoundationHost,
    frontend: SessionFrontend,
}

impl ExtensionKind for PluginKind<'_> {
    type Item = SelectedPlugin;
    type Prepared = Arc<GuestComponent>;

    fn id(item: &SelectedPlugin) -> String {
        item.package.id.clone()
    }

    fn label(&self, id: &str) -> String {
        format!("plugin={id} frontend={}", self.frontend.as_str())
    }

    async fn prepare(&self, selected: &SelectedPlugin) -> Result<Arc<GuestComponent>, String> {
        prepare(self.runtime, selected, self.frontend).await
    }

    fn component(prepared: &Arc<GuestComponent>) -> Arc<dyn Component> {
        Arc::clone(prepared) as Arc<dyn Component>
    }

    async fn mounted(
        &self,
        id: &str,
        component: &Arc<GuestComponent>,
        mount: &Arc<MountHandle>,
        diagnostics: &mut Vec<String>,
    ) {
        component.bind_mount(mount);
        diagnostics.extend(self.foundation.take_diagnostics(id).into_iter().filter_map(
            |diagnostic| super::super::plugins::startup_diagnostic(diagnostic, self.frontend),
        ));
    }
}

#[derive(Debug, Default)]
pub(super) struct PluginLoader(Reconciler<SelectedPlugin>);

impl PluginLoader {
    /// Short Context queries only: no reconciliation, filesystem reads,
    /// execution lease or guest calls.
    pub(super) async fn snapshot(&self, selection: &PluginSelectionPlan) -> PluginLoaderSnapshot {
        PluginLoaderSnapshot {
            entries: self.0.snapshot::<PluginKind>(&selection.desired()).await,
            selection_diagnostics: selection.diagnostics().to_vec(),
        }
    }

    pub(super) fn names(&self) -> Vec<String> {
        self.0.ids()
    }

    #[cfg(test)]
    pub(super) fn mount(&self, id: &str) -> Option<Arc<MountHandle>> {
        self.0.mount(id)
    }

    #[cfg(test)]
    pub(super) fn mounts(&self) -> Vec<(String, Arc<MountHandle>)> {
        self.0
            .ids()
            .into_iter()
            .filter_map(|id| Some((id.clone(), self.0.mount(&id)?)))
            .collect()
    }

    pub(super) async fn reconcile(
        &mut self,
        runtime: &RuntimeHost,
        context: &Context,
        foundation: &FoundationHost,
        selection: &PluginSelectionPlan,
        frontend: SessionFrontend,
    ) -> ReconcileOutcome {
        let kind = PluginKind {
            runtime,
            foundation,
            frontend,
        };
        self.0.reconcile(&kind, context, &selection.desired()).await
    }

    pub(super) async fn report_stuck_retirements(&self, lifetime: &str) -> Vec<String> {
        self.0
            .report_stuck_retirements(&format!("{lifetime} plugin"))
            .await
    }
}

async fn prepare(
    runtime: &RuntimeHost,
    selected: &SelectedPlugin,
    frontend: SessionFrontend,
) -> Result<Arc<GuestComponent>, String> {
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
    let mut factory = factory.with_memory_limit(selected.memory_limit);
    if let Some(timeout) = selected.activation_timeout {
        factory = factory.with_activation_timeout(timeout);
    }
    let component = factory
        .instantiate_with_configuration(selected.config.to_string())
        .map_err(|diagnostic| diagnostic.attributed(frontend))?;
    Ok(Arc::new(component))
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
        let reconfigured = loader.mount("com.example.reload").unwrap().id();
        assert_ne!(reconfigured, first);

        // A rebuilt artifact is detected by its stamp, without rehashing.
        let artifact = package.join("plugin.wasm");
        let bytes = fs::read(&artifact).unwrap();
        fs::remove_file(&artifact).unwrap();
        fs::write(&artifact, bytes).unwrap();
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
        assert_ne!(replacement, reconfigured);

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
