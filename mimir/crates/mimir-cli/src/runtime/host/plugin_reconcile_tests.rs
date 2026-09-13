use super::*;
use async_trait::async_trait;
use mimir_runtime::{ActivationScope, Component, ComponentResult, UseGate};
use std::{fs, path::Path, sync::Mutex, time::Duration};

const HEALTHY_COMPONENT: &str = r#"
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

const TRAPPING_COMPONENT: &str = r#"
(component
  (type $runtime-type (instance (export "call-context" (type (sub resource)))))
  (import "mimir:plugin-core/plugin-runtime@2.0.0" (instance $runtime (type $runtime-type)))
  (alias export $runtime "call-context" (type $call-context))
  (core func $drop-context (canon resource.drop $call-context))
  (core instance $host (export "drop-context" (func $drop-context)))
  (core module $module
    (import "host" "drop-context" (func $drop-context (param i32)))
    (func (export "activate") (param i32) unreachable))
  (core instance $instance (instantiate $module (with "host" (instance $host))))
  (func $activate (param "context" (borrow $call-context)) (canon lift (core func $instance "activate")))
  (instance $lifecycle (export "activate" (func $activate)))
  (export "mimir:plugin-core/lifecycle@2.0.0" (instance $lifecycle)))
"#;

fn install(agent: &Path, component: &str) {
    let package = agent.join("plugins/com.example.reload-health");
    fs::create_dir_all(&package).unwrap();
    fs::write(
        package.join("plugin.wasm"),
        wat::parse_str(component).unwrap(),
    )
    .unwrap();
    fs::write(
        package.join(mimir_plugin::MANIFEST_FILE_NAME),
        "manifest_version = 1\nid = \"com.example.reload-health\"\nversion = \"1.0.0\"\nartifact = \"plugin.wasm\"\n",
    )
    .unwrap();
}

fn selection(store: &crate::config::ConfigStore, cwd: &Path) -> PluginSelectionPlan {
    super::super::super::select_plugins(
        store,
        cwd,
        true,
        SessionFrontend::Headless,
        mimir_plugin::PluginLifetime::Session,
    )
}

fn foundation(agent: &Path, cwd: &Path) -> Arc<FoundationHost> {
    Arc::new(FoundationHost::new(
        agent.join("plugin-state"),
        SessionFrontend::Headless,
        "session",
        cwd,
        mimir_tools::prompt_context::PromptContextRegistry::new(),
    ))
}

#[tokio::test]
async fn identical_failed_activation_is_retired_and_retried() {
    let temp = tempfile::tempdir().unwrap();
    let agent = temp.path().join("agent");
    install(&agent, TRAPPING_COMPONENT);
    let store = crate::config::ConfigStore::from_agent_dir(&agent);
    let runtime = RuntimeHost::new(store.clone(), SessionFrontend::Headless);
    let context = Context::new();
    let foundation = foundation(&agent, temp.path());
    context.mount(foundation.clone()).await.unwrap();
    let mut loader = PluginLoader::default();

    loader
        .reconcile(
            &runtime,
            &context,
            &foundation,
            &selection(&store, temp.path()),
            SessionFrontend::Headless,
        )
        .await;
    let first = loader.mount("com.example.reload-health").unwrap();
    assert!(first.failure().await.is_some());

    loader
        .reconcile(
            &runtime,
            &context,
            &foundation,
            &selection(&store, temp.path()),
            SessionFrontend::Headless,
        )
        .await;
    let second = loader.mount("com.example.reload-health").unwrap();
    assert_ne!(second.id(), first.id());
    assert!(second.failure().await.is_some());
    context.shutdown().await;
}

#[derive(Default)]
struct QuiescenceComponent {
    gate: Mutex<Option<UseGate>>,
}

#[async_trait]
impl Component for QuiescenceComponent {
    async fn activate(&self, scope: ActivationScope) -> ComponentResult {
        *self.gate.lock().unwrap() = Some(scope.use_gate().await?);
        Ok(())
    }
}

#[tokio::test]
async fn identical_stuck_retirement_is_settled_before_remounting() {
    let temp = tempfile::tempdir().unwrap();
    let agent = temp.path().join("agent");
    install(&agent, HEALTHY_COMPONENT);
    let store = crate::config::ConfigStore::from_agent_dir(&agent);
    let runtime = RuntimeHost::new(store.clone(), SessionFrontend::Headless);
    let context = Context::with_retirement_timeout(Duration::from_millis(20));
    let foundation = foundation(&agent, temp.path());
    context.mount(foundation.clone()).await.unwrap();
    let plan = selection(&store, temp.path());
    let selected = plan.selected().first().unwrap();
    let prepared = prepare(&runtime, selected, SessionFrontend::Headless)
        .await
        .unwrap();
    let blocker = Arc::new(QuiescenceComponent::default());
    let mount = context.mount(blocker.clone()).await.unwrap();
    let old_id = mount.id();
    let mounted = MountedPlugin::new(selected.package.id.clone(), mount, &prepared.component);
    let mut loader = PluginLoader::default();
    loader.entries.insert(
        selected.package.id.clone(),
        LivePlugin {
            selected: prepared.selected,
            fingerprint: prepared.fingerprint,
            mount: mounted,
        },
    );
    let lease = blocker
        .gate
        .lock()
        .unwrap()
        .clone()
        .unwrap()
        .acquire()
        .unwrap();
    context.retire(old_id).await;
    assert!(
        loader
            .mount("com.example.reload-health")
            .unwrap()
            .stuck_retiring()
            .await
            .is_some()
    );
    drop(lease);

    loader
        .reconcile(
            &runtime,
            &context,
            &foundation,
            &plan,
            SessionFrontend::Headless,
        )
        .await;
    let replacement = loader.mount("com.example.reload-health").unwrap();
    assert_ne!(replacement.id(), old_id);
    assert!(replacement.failure().await.is_none());
    context.shutdown().await;
}
