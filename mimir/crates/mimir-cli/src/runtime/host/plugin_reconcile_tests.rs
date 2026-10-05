use super::*;
use async_trait::async_trait;
use mimir_runtime::{ActivationScope, Component, ComponentResult, Retirement, UseGate};
use std::{fs, path::Path, sync::Mutex, time::Duration};

const HEALTHY_COMPONENT: &str = r#"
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

const TRAPPING_COMPONENT: &str = r#"
(component
  (type $runtime-type (instance (export "call-context" (type (sub resource)))))
  (import "mimir:plugin-core/plugin-runtime@3.0.0" (instance $runtime (type $runtime-type)))
  (alias export $runtime "call-context" (type $call-context))
  (core func $drop-context (canon resource.drop $call-context))
  (core instance $host (export "drop-context" (func $drop-context)))
  (core module $module
    (import "host" "drop-context" (func $drop-context (param i32)))
    (func (export "activate") (param i32) unreachable))
  (core instance $instance (instantiate $module (with "host" (instance $host))))
  (func $activate (param "context" (borrow $call-context)) (canon lift (core func $instance "activate")))
  (instance $lifecycle (export "activate" (func $activate)))
  (export "mimir:plugin-core/lifecycle@3.0.0" (instance $lifecycle)))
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
    let snapshot = loader.snapshot(&selection(&store, temp.path())).await;
    let entry = &snapshot.entries[0];
    let live = entry.live.as_ref().unwrap();
    assert_eq!(live.mount_id, first.id());
    assert_eq!(live.retirement, None);
    assert_eq!(live.failures, first.failure().await);
    assert!(entry.load_failure.is_none());
    assert_eq!(entry.desired.as_ref(), Some(&live.applied));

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
    let blocker = Arc::new(QuiescenceComponent::default());
    let mount = context.mount(blocker.clone()).await.unwrap();
    let old_id = mount.id();
    let mut loader = PluginLoader::default();
    loader.reconciler.insert_mounted(
        selected.package.id.clone(),
        selected.clone(),
        Arc::new(mount),
    );
    let lease = blocker
        .gate
        .lock()
        .unwrap()
        .clone()
        .unwrap()
        .acquire()
        .unwrap();
    assert_eq!(context.retire(old_id).await, Some(Retirement::Pending));
    let snapshot = tokio::time::timeout(Duration::from_secs(1), loader.snapshot(&plan))
        .await
        .expect("snapshot must not wait for an outstanding activation use");
    let live = snapshot.entries[0].live.as_ref().unwrap();
    assert_eq!(live.mount_id, old_id);
    assert_eq!(live.retirement, Some(Retirement::Pending));
    assert!(live.failures.is_none());
    let removed = loader.snapshot(&PluginSelectionPlan::default()).await;
    assert!(removed.entries[0].desired.is_none());
    assert_eq!(removed.entries[0].live.as_ref().unwrap(), live);

    let replacement_attempt = loader
        .reconcile(
            &runtime,
            &context,
            &foundation,
            &plan,
            SessionFrontend::Headless,
        )
        .await;
    assert_eq!(replacement_attempt.changed, 0);
    assert!(
        replacement_attempt
            .diagnostics
            .iter()
            .any(|diagnostic| diagnostic.contains("replacement blocked")),
        "{:?}",
        replacement_attempt.diagnostics
    );
    let retained = loader
        .reconcile(
            &runtime,
            &context,
            &foundation,
            &PluginSelectionPlan::default(),
            SessionFrontend::Headless,
        )
        .await;
    assert_eq!(retained.changed, 0);
    assert_eq!(
        loader.mount("com.example.reload-health").unwrap().id(),
        old_id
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
    let snapshot = loader.snapshot(&plan).await;
    let live = snapshot.entries[0].live.as_ref().unwrap();
    assert_eq!(live.mount_id, replacement.id());
    assert_eq!(live.retirement, None);
    context.shutdown().await;
}

#[tokio::test]
async fn snapshot_distinguishes_desired_unmounted_inactive_and_removed() {
    let temp = tempfile::tempdir().unwrap();
    let agent = temp.path().join("agent");
    install(&agent, HEALTHY_COMPONENT);
    let store = crate::config::ConfigStore::from_agent_dir(&agent);
    let runtime = RuntimeHost::new(store.clone(), SessionFrontend::Headless);
    let context = Context::new();
    let foundation = foundation(&agent, temp.path());
    let plan = selection(&store, temp.path());
    let mut loader = PluginLoader::default();
    let pending = loader.snapshot(&plan).await;
    assert_eq!(pending.entries.len(), 1);
    assert!(pending.entries[0].desired.is_some());
    assert!(pending.entries[0].live.is_none());
    assert!(pending.entries[0].load_failure.is_none());

    // No Foundation is mounted, so the guest's declared requirements cannot resolve.
    loader
        .reconcile(
            &runtime,
            &context,
            &foundation,
            &plan,
            SessionFrontend::Headless,
        )
        .await;
    let snapshot = loader.snapshot(&plan).await;
    let live = snapshot.entries[0].live.as_ref().unwrap();
    assert_eq!(live.retirement, None);
    assert!(!live.missing_requirements.is_empty());
    assert!(live.failures.is_none());
    assert!(snapshot.entries[0].load_failure.is_none());
    let mount = loader.mount("com.example.reload-health").unwrap();
    assert_eq!(
        live.missing_requirements,
        mount.missing_requirements().await
    );
    assert_eq!(mount.retire().await, Retirement::Clean);
    let snapshot = loader.snapshot(&plan).await;
    assert_eq!(
        snapshot.entries[0].live.as_ref().unwrap().retirement,
        Some(Retirement::Clean)
    );
    context.shutdown().await;
}

#[tokio::test]
async fn preparation_failure_keeps_applied_identity_separate_from_desired() {
    let temp = tempfile::tempdir().unwrap();
    let agent = temp.path().join("agent");
    install(&agent, HEALTHY_COMPONENT);
    let package = agent.join("plugins/com.example.reload-health");
    let manifest = package.join(mimir_plugin::MANIFEST_FILE_NAME);
    let store = crate::config::ConfigStore::from_agent_dir(&agent);
    let runtime = RuntimeHost::new(store.clone(), SessionFrontend::Headless);
    let context = Context::new();
    let foundation = foundation(&agent, temp.path());
    context.mount(foundation.clone()).await.unwrap();
    let mut loader = PluginLoader::default();
    let plan = selection(&store, temp.path());
    loader
        .reconcile(
            &runtime,
            &context,
            &foundation,
            &plan,
            SessionFrontend::Headless,
        )
        .await;
    let before = loader.snapshot(&plan).await;
    let applied = before.entries[0].live.as_ref().unwrap();

    let updated = fs::read_to_string(&manifest)
        .unwrap()
        .replace("1.0.0", "2.0.0");
    fs::write(&manifest, updated).unwrap();
    fs::write(package.join("plugin.wasm"), b"invalid wasm").unwrap();
    fs::write(
        agent.join("settings.json"),
        r#"{"plugins":{"com.example.reload-health":{"config":{"revision":2}}}}"#,
    )
    .unwrap();
    let desired = selection(&store, temp.path());
    let outcome = loader
        .reconcile(
            &runtime,
            &context,
            &foundation,
            &desired,
            SessionFrontend::Headless,
        )
        .await;
    assert_eq!(outcome.changed, 0);
    let snapshot = loader.snapshot(&desired).await;
    let entry = &snapshot.entries[0];
    assert_eq!(entry.live.as_ref().unwrap(), applied);
    assert_eq!(entry.desired.as_ref(), desired.selected().first());
    assert_ne!(entry.desired.as_ref().unwrap(), &applied.applied);
    let failed = entry.load_failure.as_ref().unwrap();
    assert_eq!(&failed.attempted, entry.desired.as_ref().unwrap());
    assert!(outcome.diagnostics.contains(&failed.diagnostic));

    // A later invalid scan keeps both the old mount and its last preparation diagnostic.
    fs::write(&manifest, "not valid toml = [").unwrap();
    let invalid = selection(&store, temp.path());
    loader
        .reconcile(
            &runtime,
            &context,
            &foundation,
            &invalid,
            SessionFrontend::Headless,
        )
        .await;
    let snapshot = loader.snapshot(&invalid).await;
    let entry = &snapshot.entries[0];
    assert!(entry.desired.is_none());
    assert!(entry.retained);
    assert_eq!(entry.live.as_ref().unwrap(), applied);
    assert_eq!(entry.load_failure.as_ref(), Some(failed));
    assert_eq!(snapshot.selection_diagnostics, invalid.diagnostics());

    install(&agent, HEALTHY_COMPONENT);
    let repaired = selection(&store, temp.path());
    loader
        .reconcile(
            &runtime,
            &context,
            &foundation,
            &repaired,
            SessionFrontend::Headless,
        )
        .await;
    let snapshot = loader.snapshot(&repaired).await;
    let entry = &snapshot.entries[0];
    assert!(entry.load_failure.is_none());
    assert_eq!(
        entry.desired.as_ref(),
        Some(&entry.live.as_ref().unwrap().applied)
    );
    assert_ne!(entry.live.as_ref().unwrap().mount_id, applied.mount_id);
    context.shutdown().await;
}

#[tokio::test]
async fn unmounted_preparation_failure_is_retained_until_success_or_removal() {
    let temp = tempfile::tempdir().unwrap();
    let agent = temp.path().join("agent");
    install(&agent, HEALTHY_COMPONENT);
    fs::write(
        agent.join("plugins/com.example.reload-health/plugin.wasm"),
        b"bad",
    )
    .unwrap();
    let store = crate::config::ConfigStore::from_agent_dir(&agent);
    let runtime = RuntimeHost::new(store.clone(), SessionFrontend::Headless);
    let context = Context::new();
    let foundation = foundation(&agent, temp.path());
    let mut loader = PluginLoader::default();
    let plan = selection(&store, temp.path());
    loader
        .reconcile(
            &runtime,
            &context,
            &foundation,
            &plan,
            SessionFrontend::Headless,
        )
        .await;
    let snapshot = loader.snapshot(&plan).await;
    assert!(snapshot.entries[0].live.is_none());
    assert!(snapshot.entries[0].load_failure.is_some());
    let empty = PluginSelectionPlan::default();
    loader
        .reconcile(
            &runtime,
            &context,
            &foundation,
            &empty,
            SessionFrontend::Headless,
        )
        .await;
    assert!(loader.snapshot(&empty).await.entries.is_empty());
    context.shutdown().await;
}

#[tokio::test]
async fn runtime_snapshot_does_not_acquire_plugin_operation() {
    let temp = tempfile::tempdir().unwrap();
    let runtime = RuntimeHost::new(
        crate::config::ConfigStore::from_agent_dir(temp.path()),
        SessionFrontend::Headless,
    );
    let plan = PluginSelectionPlan::default();
    assert!(runtime.process_plugin_snapshot(&plan).await.is_none());
    runtime.start_plugins(temp.path()).await.unwrap();
    let operation = runtime.begin_plugin_operation().await;
    let snapshot = tokio::time::timeout(
        Duration::from_secs(1),
        runtime.process_plugin_snapshot(&plan),
    )
    .await
    .expect("snapshot must not acquire the mutation operation lock");
    assert!(snapshot.unwrap().entries.is_empty());
    let recovery = runtime.process_plugins.lock().await;
    assert!(
        tokio::time::timeout(
            Duration::from_millis(100),
            runtime.process_plugin_snapshot(&plan)
        )
        .await
        .expect("inspection must not wait behind recovery")
        .is_none()
    );
    drop(recovery);
    drop(operation);
    runtime.shutdown().await.unwrap();
}

struct FailingRecovery;

#[async_trait]
impl Component for FailingRecovery {
    async fn activate(&self, scope: ActivationScope) -> ComponentResult {
        scope
            .install(mimir_runtime::Effect::new(|_| async {
                Ok::<_, mimir_runtime::BoxError>(mimir_runtime::AppliedEffect::new((), || async {
                    Err::<(), mimir_runtime::BoxError>(
                        "injected predecessor recovery failure".into(),
                    )
                }))
            }))
            .await?;
        Ok(())
    }
}

#[tokio::test]
async fn replacement_reports_failed_predecessor_recovery_and_proceeds() {
    let temp = tempfile::tempdir().unwrap();
    let agent = temp.path().join("agent");
    install(&agent, HEALTHY_COMPONENT);
    let store = crate::config::ConfigStore::from_agent_dir(&agent);
    let runtime = RuntimeHost::new(store.clone(), SessionFrontend::Headless);
    let context = Context::new();
    let foundation = foundation(&agent, temp.path());
    context.mount(foundation.clone()).await.unwrap();
    let plan = selection(&store, temp.path());
    let selected = plan.selected().first().unwrap();
    let predecessor = context.mount(Arc::new(FailingRecovery)).await.unwrap();
    let old_id = predecessor.id();
    let mut applied = selected.clone();
    applied.config = serde_json::json!({ "revision": 0 });
    let mut loader = PluginLoader::default();
    loader
        .reconciler
        .insert_mounted(selected.package.id.clone(), applied, Arc::new(predecessor));

    let outcome = loader
        .reconcile(
            &runtime,
            &context,
            &foundation,
            &plan,
            SessionFrontend::Headless,
        )
        .await;

    assert!(
        outcome.diagnostics.iter().any(|diagnostic| {
            diagnostic.starts_with("com.example.reload-health · ")
                && diagnostic.contains("injected predecessor recovery failure")
        }),
        "{:?}",
        outcome.diagnostics
    );
    let replacement = loader.mount("com.example.reload-health").unwrap();
    assert_ne!(replacement.id(), old_id);
    assert!(replacement.failure().await.is_none());
    context.shutdown().await;
}

#[tokio::test]
async fn removal_reports_failed_recovery() {
    let temp = tempfile::tempdir().unwrap();
    let agent = temp.path().join("agent");
    install(&agent, HEALTHY_COMPONENT);
    let store = crate::config::ConfigStore::from_agent_dir(&agent);
    let runtime = RuntimeHost::new(store.clone(), SessionFrontend::Headless);
    let context = Context::new();
    let foundation = foundation(&agent, temp.path());
    let plan = selection(&store, temp.path());
    let selected = plan.selected().first().unwrap();
    let mount = context.mount(Arc::new(FailingRecovery)).await.unwrap();
    let mut loader = PluginLoader::default();
    loader.reconciler.insert_mounted(
        selected.package.id.clone(),
        selected.clone(),
        Arc::new(mount),
    );

    let outcome = loader
        .reconcile(
            &runtime,
            &context,
            &foundation,
            &PluginSelectionPlan::default(),
            SessionFrontend::Headless,
        )
        .await;

    assert!(loader.mount("com.example.reload-health").is_none());
    assert!(
        outcome.diagnostics.iter().any(|diagnostic| {
            diagnostic.starts_with("com.example.reload-health · ")
                && diagnostic.contains("injected predecessor recovery failure")
        }),
        "{:?}",
        outcome.diagnostics
    );
    context.shutdown().await;
}
