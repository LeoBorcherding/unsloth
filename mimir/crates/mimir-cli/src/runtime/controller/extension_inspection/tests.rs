use super::*;
use crate::runtime::{RuntimeHost, SessionFrontend};
use mimir_plugin::session_control::{PluginSession, SessionControl as _};
use std::{fs, sync::Arc, time::Duration};

const COMPONENT: &str = r#"(component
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
  (export "mimir:plugin-core/lifecycle@3.0.0" (instance $lifecycle)))"#;

fn install(root: &std::path::Path, id: &str, extra: &str) {
    let package = root.join("agent/plugins").join(id);
    fs::create_dir_all(&package).unwrap();
    fs::write(
        package.join("plugin.wasm"),
        wat::parse_str(COMPONENT).unwrap(),
    )
    .unwrap();
    fs::write(package.join("mimir-plugin.toml"), format!("manifest_version = 1\nid = \"{id}\"\nversion = \"1.0.0\"\nartifact = \"plugin.wasm\"\n{extra}\n")).unwrap();
}

async fn session(
    runtime: &RuntimeHost,
    root: &std::path::Path,
) -> (Arc<dyn PluginSession>, Arc<SessionController>) {
    let session = runtime
        .create(
            root.to_string_lossy().into_owned(),
            api::ConfigurationChange {
                preserve_thinking: None,
                provider: None,
                model: None,
                reasoning: None,
                mode: None,
            },
            Some(true),
        )
        .await
        .unwrap();
    let id = session.state().await.unwrap().info.id;
    let controller = runtime.sessions.get(&id).unwrap().controller.clone();
    (session, controller)
}

fn runtime(root: &std::path::Path) -> RuntimeHost {
    RuntimeHost::new(
        crate::config::ConfigStore::from_agent_dir(root.join("agent")),
        SessionFrontend::Headless,
    )
}

#[tokio::test]
async fn inventory_and_operation_history_are_bounded_without_reloading_on_inspection() {
    let temp = tempfile::tempdir().unwrap();
    let runtime = runtime(temp.path());
    runtime.start_plugins(temp.path()).await.unwrap();
    let (session, _) = session(&runtime, temp.path()).await;
    let first = uuid::Uuid::new_v4().to_string();
    session.reload_plugins(first.clone()).await.unwrap();
    for _ in 0..16 {
        session
            .reload_plugins(uuid::Uuid::new_v4().to_string())
            .await
            .unwrap();
    }
    assert_eq!(
        session
            .inspect_extensions(None)
            .await
            .unwrap()
            .reload
            .unwrap()
            .generation,
        17
    );
    assert!(
        session
            .inspect_extensions(Some(first))
            .await
            .unwrap()
            .reload
            .is_none()
    );
    for index in 0..130 {
        install(
            temp.path(),
            &format!("example.package{index:03}"),
            &format!("frontends = [\"headless\"]\nname = \"{}\"", "λ".repeat(300)),
        );
    }
    let inspection = session.inspect_extensions(None).await.unwrap();
    assert_eq!(inspection.plugins.len(), 128);
    assert_eq!(inspection.omitted_plugins, 2);
    assert!(
        inspection
            .plugins
            .iter()
            .all(|entry| entry.name.len() == 512
                && entry.installed
                && entry.selected
                && !entry.mounted
                && !entry.live)
    );
    assert_eq!(inspection.reload.unwrap().generation, 17);
    session.release().await.unwrap();
    runtime.shutdown().await.unwrap();
}

#[tokio::test]
async fn deferred_reload_retirement_reports_failure_without_retargeting_a_session() {
    let temp = tempfile::tempdir().unwrap();
    let runtime = runtime(temp.path());
    runtime.start_plugins(temp.path()).await.unwrap();
    let (session, controller) = session(&runtime, temp.path()).await;
    let active = controller.acquire_prompt().unwrap();
    let id = uuid::Uuid::new_v4().to_string();
    assert_eq!(
        session.reload_plugins(id.clone()).await.unwrap().status,
        api::PluginReloadPhase::Deferred
    );
    controller.retire();
    drop(active);
    tokio::time::timeout(Duration::from_secs(10), async {
        loop {
            let status = controller.plugin_reload_status(Some(&id)).unwrap();
            if status.status == api::PluginReloadPhase::Failed {
                assert_eq!(status.error, Some(api::PluginReloadError::SessionClosed));
                assert_eq!(status.session_id, controller.session_id);
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .unwrap();
    session.release().await.unwrap();
    runtime.shutdown().await.unwrap();
}

#[tokio::test]
async fn native_headless_inventory_distinguishes_installed_disabled_ineligible_and_inactive() {
    let temp = tempfile::tempdir().unwrap();
    install(
        temp.path(),
        "example.headless",
        "frontends = [\"headless\"]",
    );
    install(
        temp.path(),
        "example.disabled",
        "frontends = [\"headless\"]",
    );
    install(temp.path(), "example.tui", "frontends = [\"tui\"]");
    install(
        temp.path(),
        "example.waiting",
        "frontends = [\"headless\"]\n[services]\nrequires = [\"absent\"]",
    );
    install(
        temp.path(),
        "example.runtime",
        "lifetime = \"runtime\"\nfrontends = [\"headless\"]",
    );
    fs::write(
        temp.path().join("agent/settings.json"),
        r#"{"plugins":{"example.disabled":{"enabled":false}}}"#,
    )
    .unwrap();
    let runtime = runtime(temp.path());
    runtime.start_plugins(temp.path()).await.unwrap();
    let (session, controller) = session(&runtime, temp.path()).await;
    let inventory = session.inspect_extensions(None).await.unwrap();
    assert_eq!(inventory.frontend, api::ExtensionFrontend::Headless);
    assert!(inventory.session_live_available && inventory.runtime_live_available);
    let entry = |id| {
        inventory
            .plugins
            .iter()
            .find(|entry| entry.id == id)
            .unwrap()
    };
    assert!(entry("example.headless").selected && entry("example.headless").live);
    assert!(entry("example.disabled").installed);
    assert!(
        !entry("example.disabled").enabled
            && !entry("example.disabled").selected
            && !entry("example.disabled").live
    );
    assert!(
        !entry("example.tui").eligible
            && !entry("example.tui").selected
            && !entry("example.tui").mounted
    );
    assert!(entry("example.waiting").selected && entry("example.waiting").mounted);
    assert!(
        !entry("example.waiting").live && !entry("example.waiting").missing_requirements.is_empty()
    );
    assert!(entry("example.runtime").selected && entry("example.runtime").live);
    let held = controller.host.lock().await;
    let unavailable =
        tokio::time::timeout(Duration::from_millis(200), session.inspect_extensions(None))
            .await
            .unwrap()
            .unwrap();
    assert!(!unavailable.session_live_available);
    assert_eq!(
        unavailable.frontend,
        api::ExtensionFrontend::Headless,
        "no TUI fallback while native host is borrowed"
    );
    assert!(
        unavailable
            .plugins
            .iter()
            .find(|entry| entry.id == "example.headless")
            .unwrap()
            .selected
    );
    drop(held);
    session.release().await.unwrap();
    runtime.shutdown().await.unwrap();
}

#[tokio::test]
async fn deferred_sdk_failure_does_not_publish_human_diagnostics_to_session_view() {
    let temp = tempfile::tempdir().unwrap();
    let runtime = runtime(temp.path());
    runtime.start_plugins(temp.path()).await.unwrap();
    let (session, controller) = session(&runtime, temp.path()).await;
    let mut updates = controller.subscribe();
    let active = controller.acquire_prompt().unwrap();
    fs::write(
        temp.path().join("agent/settings.json"),
        r#"{"plugins":{"example.invalid":{"SECRET_CANARY":true}}}"#,
    )
    .unwrap();
    let id = uuid::Uuid::new_v4().to_string();
    assert_eq!(
        session.reload_plugins(id.clone()).await.unwrap().status,
        api::PluginReloadPhase::Deferred
    );
    drop(active);
    tokio::time::timeout(Duration::from_secs(10), async {
        while controller.plugin_reload_status(Some(&id)).unwrap().status
            != api::PluginReloadPhase::Failed
        {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .unwrap();
    let inspection = session.inspect_extensions(Some(id)).await.unwrap();
    assert_eq!(
        inspection.reload.as_ref().unwrap().error,
        Some(api::PluginReloadError::ReconcileFailed)
    );
    assert!(inspection.reload.as_ref().unwrap().diagnostic_count > 0);
    assert!(
        !serde_json::to_string(&inspection)
            .unwrap()
            .contains("SECRET_CANARY")
    );
    while let Ok((_, update)) = updates.try_recv() {
        assert!(
            !matches!(update, super::super::SessionUpdate::Display(_)),
            "SDK maintenance must not publish human diagnostic text"
        );
    }
    session.release().await.unwrap();
    runtime.shutdown().await.unwrap();
}

#[tokio::test]
async fn structured_reload_stays_deferred_until_completion_and_deduplicates_identity() {
    let temp = tempfile::tempdir().unwrap();
    let runtime = runtime(temp.path());
    runtime.start_plugins(temp.path()).await.unwrap();
    let (session, controller) = session(&runtime, temp.path()).await;
    let idle = session.quiescence().unwrap();
    assert!(idle.quiescent);
    let active = controller.acquire_prompt().unwrap();
    let id = uuid::Uuid::new_v4().to_string();
    let deferred = session.reload_plugins(id.clone()).await.unwrap();
    assert_eq!(deferred.status, api::PluginReloadPhase::Deferred);
    assert_eq!(deferred.generation, 1);
    assert_eq!(
        session
            .inspect_extensions(Some(id.clone()))
            .await
            .unwrap()
            .reload
            .unwrap()
            .status,
        api::PluginReloadPhase::Deferred
    );
    assert_eq!(
        session.reload_plugins(id.clone()).await.unwrap().generation,
        1
    );
    assert!(matches!(
        session
            .reload_plugins(uuid::Uuid::new_v4().to_string())
            .await,
        Err(api::SessionError::Busy(_))
    ));
    drop(active);
    assert!(
        !session.quiescence().unwrap().quiescent,
        "deferred reload must remain native busy after the prompt finishes"
    );
    let refused = session.close_if_quiescent(idle.epoch).await.unwrap();
    assert!(!refused.released && !refused.lease_released);
    tokio::time::timeout(Duration::from_secs(10), async {
        loop {
            if controller.plugin_reload_status(Some(&id)).unwrap().status
                == api::PluginReloadPhase::Applied
            {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .unwrap();
    assert_eq!(
        session.reload_plugins(id.clone()).await.unwrap().generation,
        1
    );
    let next = session
        .reload_plugins(uuid::Uuid::new_v4().to_string())
        .await
        .unwrap();
    assert_eq!(next.generation, 2);
    assert_eq!(
        session
            .inspect_extensions(Some(id.clone()))
            .await
            .unwrap()
            .reload
            .unwrap()
            .operation_id,
        id
    );
    assert!(
        session
            .inspect_extensions(Some(uuid::Uuid::new_v4().to_string()))
            .await
            .unwrap()
            .reload
            .is_none()
    );
    session.release().await.unwrap();
    runtime.shutdown().await.unwrap();
}

#[tokio::test]
async fn lost_reload_reply_remains_native_owned_and_failure_is_structured_and_safe() {
    let temp = tempfile::tempdir().unwrap();
    let runtime = runtime(temp.path());
    runtime.start_plugins(temp.path()).await.unwrap();
    let (session, controller) = session(&runtime, temp.path()).await;
    let idle = session.quiescence().unwrap();
    assert!(idle.quiescent);
    let hold = runtime.begin_plugin_operation().await;
    let id = uuid::Uuid::new_v4().to_string();
    let operation = id.clone();
    let caller = session.clone();
    let reply = tokio::spawn(async move { caller.reload_plugins(operation).await });
    tokio::time::timeout(Duration::from_secs(2), async {
        while controller.plugin_reload_status(Some(&id)).is_none() {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    assert_eq!(
        controller.plugin_reload_status(Some(&id)).unwrap().status,
        api::PluginReloadPhase::Reconciling
    );
    reply.abort();
    let _ = reply.await;
    assert!(
        !session.quiescence().unwrap().quiescent,
        "losing a reload reply must not make pending maintenance idle"
    );
    let refused = session.close_if_quiescent(idle.epoch).await.unwrap();
    assert!(!refused.released && !refused.lease_released);
    drop(hold);
    tokio::time::timeout(Duration::from_secs(10), async {
        while controller.plugin_reload_status(Some(&id)).unwrap().status
            == api::PluginReloadPhase::Reconciling
        {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .unwrap();
    assert_eq!(
        controller.plugin_reload_status(Some(&id)).unwrap().status,
        api::PluginReloadPhase::Applied
    );
    install(temp.path(), "example.broken", "frontends = [\"headless\"]");
    fs::write(
        temp.path().join("agent/plugins/example.broken/plugin.wasm"),
        b"SECRET_CANARY invalid wasm",
    )
    .unwrap();
    let failed = session
        .reload_plugins(uuid::Uuid::new_v4().to_string())
        .await
        .unwrap();
    assert_eq!(failed.status, api::PluginReloadPhase::Failed);
    assert_eq!(failed.error, Some(api::PluginReloadError::ReconcileFailed));
    assert!(failed.diagnostic_count > 0);
    let inspection = session.inspect_extensions(None).await.unwrap();
    let broken = inspection
        .plugins
        .iter()
        .find(|entry| entry.id == "example.broken")
        .unwrap();
    assert!(broken.installed && broken.enabled && broken.selected && broken.load_failed);
    assert!(!broken.live && !broken.mounted);
    let encoded = serde_json::to_string(&inspection).unwrap();
    assert!(!encoded.contains("SECRET_CANARY") && !encoded.contains(temp.path().to_str().unwrap()));
    session.release().await.unwrap();
    runtime.shutdown().await.unwrap();
}

#[tokio::test]
async fn reload_refreshes_effective_lazy_plugin_skills_without_a_prompt() {
    let temp = tempfile::tempdir().unwrap();
    let runtime = runtime(temp.path());
    runtime.start_plugins(temp.path()).await.unwrap();
    let (session, controller) = session(&runtime, temp.path()).await;
    let skill_name = "example.skills:deploy";
    assert!(
        !session
            .skills()
            .unwrap()
            .iter()
            .any(|skill| skill.name == skill_name)
    );

    install(temp.path(), "example.skills", "frontends = [\"headless\"]");
    fs::write(
        temp.path().join("agent/plugins/example.skills/plugin.wasm"),
        mimir_test_support::guest("prompt_context"),
    )
    .unwrap();
    let applied = session
        .reload_plugins(uuid::Uuid::new_v4().to_string())
        .await
        .unwrap();
    assert_eq!(applied.status, api::PluginReloadPhase::Applied);
    let inventory = session.inspect_extensions(None).await.unwrap();
    assert!(
        inventory
            .plugins
            .iter()
            .find(|entry| entry.id == "example.skills")
            .unwrap()
            .live
    );
    let skills = session.skills().unwrap();
    let skill = skills
        .iter()
        .find(|skill| skill.name == skill_name)
        .expect("public SDK skills must include the newly applied lazy plugin skill");
    assert_eq!(skill.path, None);
    assert!(!skill.bundled);
    assert!(
        controller
            .presentation()
            .prompt_context
            .find_skill_named(skill_name)
            .is_some()
    );
    assert!(
        session.state().await.unwrap().requests.is_empty(),
        "inspection/reload must not run a prompt"
    );

    fs::write(
        temp.path().join("agent/settings.json"),
        r#"{"plugins":{"example.skills":{"enabled":false}}}"#,
    )
    .unwrap();
    let removed = session
        .reload_plugins(uuid::Uuid::new_v4().to_string())
        .await
        .unwrap();
    assert_eq!(removed.status, api::PluginReloadPhase::Applied);
    let inventory = session.inspect_extensions(None).await.unwrap();
    assert!(
        !inventory
            .plugins
            .iter()
            .find(|entry| entry.id == "example.skills")
            .unwrap()
            .live
    );
    assert!(
        !session
            .skills()
            .unwrap()
            .iter()
            .any(|skill| skill.name == skill_name),
        "retired lazy plugin skills must disappear without a prompt"
    );
    assert!(
        controller
            .presentation()
            .prompt_context
            .find_skill_named(skill_name)
            .is_none()
    );
    session.release().await.unwrap();
    runtime.shutdown().await.unwrap();
}

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "this regression keeps its setup, lifecycle transitions, and observable assertions together"
)]
async fn inventory_preserves_both_lifetimes_across_scoped_replacement() {
    let temp = tempfile::tempdir().unwrap();
    install(temp.path(), "example.moving", "frontends = [\"headless\"]");
    let runtime = runtime(temp.path());
    runtime.start_plugins(temp.path()).await.unwrap();
    let (first, _) = session(&runtime, temp.path()).await;
    let (second, _) = session(&runtime, temp.path()).await;
    let original = second
        .inspect_extensions(None)
        .await
        .unwrap()
        .plugins
        .into_iter()
        .find(|entry| entry.id == "example.moving")
        .unwrap()
        .mount_id;
    assert!(original.is_some());

    install(
        temp.path(),
        "example.moving",
        "lifetime = \"runtime\"\nfrontends = [\"headless\"]",
    );
    let pending = second.inspect_extensions(None).await.unwrap();
    let rows = pending
        .plugins
        .iter()
        .filter(|entry| entry.id == "example.moving")
        .collect::<Vec<_>>();
    assert_eq!(
        rows.len(),
        2,
        "fresh installed lifetime must not hide the old live session owner"
    );
    let old = rows
        .iter()
        .find(|entry| entry.lifetime == api::ExtensionLifetime::Session)
        .unwrap();
    let desired = rows
        .iter()
        .find(|entry| entry.lifetime == api::ExtensionLifetime::Runtime)
        .unwrap();
    assert_eq!(old.mount_id, original);
    assert!(old.live && old.pending && !old.installed && !old.selected);
    assert!(desired.installed && desired.selected && !desired.mounted);

    assert_eq!(
        first
            .reload_plugins(uuid::Uuid::new_v4().to_string())
            .await
            .unwrap()
            .status,
        api::PluginReloadPhase::Applied
    );
    let after = second.inspect_extensions(None).await.unwrap();
    let old = after
        .plugins
        .iter()
        .find(|entry| {
            entry.id == "example.moving" && entry.lifetime == api::ExtensionLifetime::Session
        })
        .unwrap();
    let shared = after
        .plugins
        .iter()
        .find(|entry| {
            entry.id == "example.moving" && entry.lifetime == api::ExtensionLifetime::Runtime
        })
        .unwrap();
    assert_eq!(
        old.mount_id, original,
        "unrelated session must retain its exact old mount"
    );
    assert!(old.live && old.pending && !old.installed && !old.selected);
    assert!(shared.installed && shared.selected && shared.live);
    let shared_mount = shared.mount_id.clone();
    assert_eq!(
        first
            .inspect_extensions(None)
            .await
            .unwrap()
            .plugins
            .iter()
            .filter(|entry| entry.id == "example.moving")
            .count(),
        1
    );

    // The reverse change must preserve the old shared runtime owner until reload.
    install(temp.path(), "example.moving", "frontends = [\"headless\"]");
    let pending = first.inspect_extensions(None).await.unwrap();
    let rows = pending
        .plugins
        .iter()
        .filter(|entry| entry.id == "example.moving")
        .collect::<Vec<_>>();
    assert_eq!(rows.len(), 2);
    let old = rows
        .iter()
        .find(|entry| entry.lifetime == api::ExtensionLifetime::Runtime)
        .unwrap();
    let desired = rows
        .iter()
        .find(|entry| entry.lifetime == api::ExtensionLifetime::Session)
        .unwrap();
    assert_eq!(old.mount_id, shared_mount);
    assert!(old.live && old.pending && !old.installed && !old.selected);
    assert!(desired.installed && desired.selected && !desired.mounted);
    assert_eq!(
        first
            .reload_plugins(uuid::Uuid::new_v4().to_string())
            .await
            .unwrap()
            .status,
        api::PluginReloadPhase::Applied
    );
    let after = first.inspect_extensions(None).await.unwrap();
    let rows = after
        .plugins
        .iter()
        .filter(|entry| entry.id == "example.moving")
        .collect::<Vec<_>>();
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].lifetime, api::ExtensionLifetime::Session);
    assert!(rows[0].installed && rows[0].selected && rows[0].live);
    first.release().await.unwrap();
    second.release().await.unwrap();
    runtime.shutdown().await.unwrap();
}

#[tokio::test]
async fn reload_changes_shared_runtime_and_only_target_session_mounts() {
    let temp = tempfile::tempdir().unwrap();
    install(temp.path(), "example.session", "frontends = [\"headless\"]");
    install(
        temp.path(),
        "example.runtime",
        "lifetime = \"runtime\"\nfrontends = [\"headless\"]",
    );
    let runtime = runtime(temp.path());
    runtime.start_plugins(temp.path()).await.unwrap();
    let (first, _) = session(&runtime, temp.path()).await;
    let (second, _) = session(&runtime, temp.path()).await;
    let before_first = first.inspect_extensions(None).await.unwrap();
    let before_second = second.inspect_extensions(None).await.unwrap();
    fs::write(temp.path().join("agent/settings.json"), r#"{"plugins":{"example.session":{"config":{"revision":2}},"example.runtime":{"config":{"revision":2}}}}"#).unwrap();
    let outcome = first
        .reload_plugins(uuid::Uuid::new_v4().to_string())
        .await
        .unwrap();
    assert_eq!(outcome.status, api::PluginReloadPhase::Applied);
    assert_eq!(outcome.changed, 2);
    assert_eq!(outcome.session_id, before_first.session_id);
    let after_first = first.inspect_extensions(None).await.unwrap();
    let after_second = second.inspect_extensions(None).await.unwrap();
    let mount = |inventory: &api::ExtensionInspection, id: &str| {
        inventory
            .plugins
            .iter()
            .find(|entry| entry.id == id)
            .unwrap()
            .mount_id
            .clone()
    };
    assert_ne!(
        mount(&before_first, "example.session"),
        mount(&after_first, "example.session")
    );
    assert_eq!(
        mount(&before_second, "example.session"),
        mount(&after_second, "example.session")
    );
    assert_ne!(
        mount(&before_second, "example.runtime"),
        mount(&after_second, "example.runtime")
    );
    assert!(
        after_second
            .plugins
            .iter()
            .find(|entry| entry.id == "example.session")
            .unwrap()
            .pending
    );
    assert!(after_second.reload.is_none());
    first.release().await.unwrap();
    second.release().await.unwrap();
    runtime.shutdown().await.unwrap();
}
