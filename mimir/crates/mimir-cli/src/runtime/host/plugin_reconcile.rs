//! Plugins as one extension kind of the shared reconciler, for one composition
//! root (the process runtime root or a session root).

use std::sync::Arc;

use mimir_plugin::{FoundationHost, GuestComponent, PluginStatusSink};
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
    pub(crate) selected_frontend: Option<String>,
}

/// A selected process frontend is a single invocation, not a reload target.
/// Retaining this exact component never grants authority to a replacement mount.
pub(super) struct FrontendLaunch {
    id: String,
    state: std::sync::Mutex<(
        Option<mimir_plugin::FrontendStdio>,
        Option<Arc<GuestComponent>>,
    )>,
}

impl FrontendLaunch {
    pub(super) fn new(id: &str, selection: &PluginSelectionPlan) -> color_eyre::Result<Self> {
        if !selection
            .selected()
            .iter()
            .any(|entry| entry.package.id == id)
        {
            return Err(super::eyre!(
                "frontend {id} must be installed, enabled, headless-eligible, and runtime-lifetime: {}",
                selection.diagnostics().join("; ")
            ));
        }
        let stdio = mimir_plugin::FrontendStdio::acquire()?;
        Ok(Self {
            id: id.to_owned(),
            state: std::sync::Mutex::new((Some(stdio), None)),
        })
    }

    pub(super) fn component(&self) -> Result<Arc<GuestComponent>, String> {
        self.state
            .lock()
            .expect("frontend launch mutex poisoned")
            .1
            .clone()
            .ok_or_else(|| {
                format!(
                    "frontend {} did not activate; inspect plugin diagnostics",
                    self.id
                )
            })
    }
}

struct PluginKind<'a> {
    runtime: &'a RuntimeHost,
    foundation: &'a FoundationHost,
    frontend: SessionFrontend,
    status: Option<&'a PluginStatusSink>,
    launch: Option<&'a FrontendLaunch>,
}

impl ExtensionKind for PluginKind<'_> {
    type Item = SelectedPlugin;
    type Prepared = Arc<GuestComponent>;

    fn id(item: &SelectedPlugin) -> String {
        item.package.id.clone()
    }

    async fn prepare(&self, selected: &SelectedPlugin) -> Result<Arc<GuestComponent>, String> {
        let launch = self
            .launch
            .filter(|launch| launch.id == selected.package.id);
        let stdio = launch
            .map(|launch| {
                launch
                    .state
                    .lock()
                    .expect("frontend launch mutex poisoned")
                    .0
                    .take()
                    .ok_or("selected frontend cannot be replaced during its lifetime")
            })
            .transpose()?;
        let component = prepare(self.runtime, selected, self.status, stdio).await?;
        if let Some(launch) = launch {
            launch
                .state
                .lock()
                .expect("frontend launch mutex poisoned")
                .1 = Some(component.clone());
        }
        Ok(component)
    }

    fn component(prepared: &Arc<GuestComponent>) -> Arc<dyn Component> {
        Arc::clone(prepared) as Arc<dyn Component>
    }

    fn mounted(&self, component: &Arc<GuestComponent>, mount: &Arc<MountHandle>) {
        component.bind_mount(mount);
    }

    fn settled(&self, id: &str, diagnostics: &mut Vec<String>) {
        diagnostics.extend(self.foundation.take_diagnostics(id).into_iter().filter_map(
            |diagnostic| super::super::plugins::startup_diagnostic(diagnostic, self.frontend),
        ));
    }
}

#[derive(Default)]
pub(super) struct PluginLoader {
    reconciler: Reconciler<SelectedPlugin>,
    /// Receives the carrier failures and restarts of every plugin this root mounts.
    status: Option<PluginStatusSink>,
    launch: Option<FrontendLaunch>,
}

impl std::fmt::Debug for PluginLoader {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("PluginLoader")
            .field("reconciler", &self.reconciler)
            .field("reports_status", &self.status.is_some())
            .field("frontend", &self.launch.as_ref().map(|launch| &launch.id))
            .finish()
    }
}

impl PluginLoader {
    pub(super) fn select_frontend(&mut self, launch: FrontendLaunch) {
        self.launch = Some(launch);
    }

    pub(super) fn frontend(&self) -> Result<Arc<GuestComponent>, String> {
        self.launch
            .as_ref()
            .ok_or("no frontend selected")?
            .component()
    }

    pub(super) fn reporting_to(status: PluginStatusSink) -> Self {
        Self {
            reconciler: Reconciler::default(),
            status: Some(status),
            launch: None,
        }
    }

    /// Short Context queries only: no reconciliation, filesystem reads,
    /// execution lease or guest calls.
    pub(super) async fn snapshot(&self, selection: &PluginSelectionPlan) -> PluginLoaderSnapshot {
        PluginLoaderSnapshot {
            entries: self
                .reconciler
                .snapshot::<PluginKind>(&selection.desired())
                .await,
            selection_diagnostics: selection.diagnostics().to_vec(),
            selected_frontend: self.launch.as_ref().map(|launch| launch.id.clone()),
        }
    }

    pub(super) fn display_names(&self) -> Vec<String> {
        self.reconciler
            .applied()
            .map(|selected| selected.package.display_name().to_owned())
            .collect()
    }

    #[cfg(test)]
    pub(super) fn mount(&self, id: &str) -> Option<Arc<MountHandle>> {
        self.reconciler.mount(id)
    }

    #[cfg(test)]
    pub(super) fn mounts(&self) -> Vec<(String, Arc<MountHandle>)> {
        self.reconciler
            .ids()
            .into_iter()
            .filter_map(|id| Some((id.clone(), self.reconciler.mount(&id)?)))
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
            status: self.status.as_ref(),
            launch: self.launch.as_ref(),
        };
        let mut desired = selection.desired();
        if let Some(launch) = &self.launch
            && let Some(applied) = self
                .reconciler
                .applied()
                .find(|item| item.package.id == launch.id)
        {
            // The one-use stdio activation is not a maintenance target, even
            // when its package is removed or disabled. Inspection still joins
            // the fresh selection so it can show the unapplied difference.
            desired.items.retain(|item| item.package.id != launch.id);
            desired.items.push(applied.clone());
        }
        let mut outcome = self.reconciler.reconcile(&kind, context, &desired).await;
        outcome.failed |= selection.service_selection_failed();
        outcome
    }
}

async fn prepare(
    runtime: &RuntimeHost,
    selected: &SelectedPlugin,
    status: Option<&PluginStatusSink>,
    stdio: Option<mimir_plugin::FrontendStdio>,
) -> Result<Arc<GuestComponent>, String> {
    let engine = runtime
        .plugin_runtime
        .as_ref()
        .map_err(|error| {
            format!(
                "{} · runtime: Wasmtime engine initialization failed: {error}",
                selected.package.id
            )
        })?
        .clone();
    let package = selected.package.clone();
    let factory = tokio::task::spawn_blocking(move || engine.compile(&package))
        .await
        .map_err(|error| format!("{} · compilation: {error}", selected.package.id))?
        .map_err(|diagnostic| diagnostic.attributed())?;
    let mut factory = factory.with_memory_limit(selected.memory_limit);
    if let Some(timeout) = selected.activation_timeout {
        factory = factory.with_activation_timeout(timeout);
    }
    if let Some(status) = status {
        factory = factory.with_status_sink(Arc::clone(status));
    }
    if let Some(stdio) = stdio {
        factory = factory.with_frontend_stdio(stdio)?;
    }
    let component = factory
        .instantiate_with_configuration(selected.config.to_string())
        .map_err(|diagnostic| diagnostic.attributed())?;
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
  (import "mimir:plugin-core/plugin-runtime@3.0.0" (instance $runtime (type $runtime-type)))
  (alias export $runtime "call-context" (type $call-context))
  (core func $drop-context (canon resource.drop $call-context))
  (core instance $host (export "drop-context" (func $drop-context)))
  (core module $module
    (import "host" "drop-context" (func $drop-context (param i32)))
    (func (export "activate") (param i32) local.get 0 call $drop-context))
  (core instance $instance (instantiate $module (with "host" (instance $host))))
  (func $activate (param "context" (borrow $call-context)) (canon lift (core func $instance "activate")))
  (instance $lifecycle (export "activate" (func $activate)))
  (export "mimir:plugin-core/lifecycle@3.0.0" (instance $lifecycle)))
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
        let reconcile = async |loader: &mut PluginLoader| {
            loader
                .reconcile(
                    &runtime,
                    &context,
                    &foundation,
                    &select(),
                    SessionFrontend::Headless,
                )
                .await
        };

        assert!(reconcile(&mut loader).await.diagnostics.is_empty());
        let first = loader.mount("com.example.reload").unwrap().id();
        reconcile(&mut loader).await;
        assert_eq!(loader.mount("com.example.reload").unwrap().id(), first);

        fs::write(
            agent.join("settings.json"),
            r#"{"plugins":{"com.example.reload":{"config":{"revision":2}}}}"#,
        )
        .unwrap();
        reconcile(&mut loader).await;
        let reconfigured = loader.mount("com.example.reload").unwrap().id();
        assert_ne!(reconfigured, first);

        // A rebuilt artifact is detected by its stamp, without rehashing.
        let artifact = package.join("plugin.wasm");
        let bytes = fs::read(&artifact).unwrap();
        fs::remove_file(&artifact).unwrap();
        fs::write(&artifact, bytes).unwrap();
        reconcile(&mut loader).await;
        let replacement = loader.mount("com.example.reload").unwrap().id();
        assert_ne!(replacement, reconfigured);

        fs::write(
            package.join(mimir_plugin::MANIFEST_FILE_NAME),
            "not valid toml = [",
        )
        .unwrap();
        let diagnostics = reconcile(&mut loader).await;
        assert!(
            diagnostics
                .diagnostics
                .iter()
                .any(|message| message.contains(" · manifest: "))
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
        reconcile(&mut loader).await;
        assert!(loader.mount("com.example.reload").is_none());
        context.shutdown().await;
    }
}
