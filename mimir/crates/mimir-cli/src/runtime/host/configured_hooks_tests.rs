use super::*;
use std::{fs, path::Path, sync::Arc, time::Duration};

use mimir_agent::{
    FinishedTool, InterceptionOwner, InterceptionPlacement, ObservationOwner, SessionEvent,
    SessionEventEmitter, TurnEvent, TurnStopping, TurnStoppingOutcome,
};
use serde_json::json;

fn host() -> (tempfile::TempDir, SessionHost, ConfigStore) {
    let temp = tempfile::tempdir().unwrap();
    let cwd = temp.path().join("project");
    fs::create_dir_all(&cwd).unwrap();
    let store = ConfigStore::from_agent_dir(temp.path().join("agent"));
    fs::create_dir_all(store.agent_dir()).unwrap();
    let mut config = SessionConfig::with_id(&cwd, "configured-hooks");
    config.agent_dir = store.agent_dir().to_path_buf();
    config.dir = temp.path().join("sessions");
    config.project_trusted = true;
    (temp, SessionHost::for_test(config), store)
}

fn save(store: &ConfigStore, value: &serde_json::Value) {
    fs::write(store.hooks_path(), serde_json::to_vec(value).unwrap()).unwrap();
}

fn emit(host: &SessionHost) {
    SessionEventEmitter::activity(
        host.observation_broker(),
        host.session_config.id.clone(),
        "test".into(),
    )
    .emit(SessionEvent::Turn(TurnEvent::Started { turn: 1 }));
}

fn stopping() -> TurnStopping {
    TurnStopping {
        turn: 1,
        message_count: 1,
        stop_reason: mimir_types::StopReason::EndTurn,
        proposed_stop: true,
        tool_calls: vec![FinishedTool {
            name: "test".into(),
            id: "call".into(),
            invocation_id: "invocation".into(),
            display_content: Vec::new(),
            input: json!({}),
            result: String::new(),
            model_result: String::new(),
            is_error: false,
            outcome: mimir_types::ToolOutcome::Completed,
            details: json!({}),
            output_profile: mimir_tools::ToolOutputProfile::default(),
            presentation: mimir_types::ToolPresentation::new(
                mimir_types::ToolDisplayKind::Generic,
                "test",
            ),
            duration: Duration::ZERO,
        }],
    }
}

#[cfg(unix)]
fn quote(path: &Path) -> String {
    format!("'{}'", path.display().to_string().replace('\'', "'\\''"))
}

#[cfg(unix)]
async fn wait_for(path: &Path) {
    tokio::time::timeout(Duration::from_secs(5), async {
        while !path.exists() {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("hook process must start");
}

#[cfg(unix)]
#[tokio::test]
async fn replacement_awaits_both_listener_families_and_survives_cancelled_wait() {
    let (temp, mut host, store) = host();
    let observed = temp.path().join("observed");
    let intercepted = temp.path().join("intercepted");
    let release_observation = temp.path().join("release-observation");
    let release_interception = temp.path().join("release-interception");
    let log = temp.path().join("log");
    let command = |entered: &Path, release: &Path, label: &str| {
        format!(
            "touch {}; while [ ! -f {} ]; do sleep 0.01; done; printf '{label}\\n' >> {}",
            quote(entered),
            quote(release),
            quote(&log),
        )
    };
    save(
        &store,
        &json!({"hooks": {
            "TurnStart": [{"command": command(&observed, &release_observation, "old-observation")}],
            "PostToolBatch": [{"command": command(&intercepted, &release_interception, "old-interception")}]
        }}),
    );
    host.reload_configured_hooks().await.unwrap();
    let before = host.configured_hooks_snapshot().await;
    let unrelated_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let calls = Arc::clone(&unrelated_calls);
    let unrelated_registration =
        host.observation_broker
            .observe(ObservationOwner::native("unrelated"), move |_| {
                calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                async { Ok(()) }
            });
    let listener = host.agent_interception.intercept_turn_stopping(
        InterceptionOwner::native("unrelated"),
        InterceptionPlacement::Normal,
        |_| async { Ok(TurnStoppingOutcome::Steer("unrelated".into())) },
    );
    emit(&host);
    let interception = host.agent_interception.clone();
    let call = tokio::spawn(async move { interception.turn_stopping(stopping()).await.unwrap() });
    wait_for(&observed).await;
    wait_for(&intercepted).await;
    save(
        &store,
        &json!({"hooks": {
            "TurnStart": [{"command": format!("printf 'new-observation\\n' >> {}", quote(&log))}],
            "PostToolBatch": [{"command": format!("printf 'new-interception\\n' >> {}", quote(&log))}]
        }}),
    );

    assert!(
        tokio::time::timeout(Duration::from_millis(30), host.reload_configured_hooks())
            .await
            .is_err()
    );
    let retiring = host.configured_hooks_snapshot().await;
    assert!(retiring.retiring);
    assert_eq!(retiring.applied, before.applied);
    fs::write(&release_observation, "").unwrap();
    host.observation_broker.drain().await;
    assert!(
        tokio::time::timeout(Duration::from_millis(30), host.reload_configured_hooks())
            .await
            .is_err()
    );
    fs::write(&release_interception, "").unwrap();
    tokio::time::timeout(Duration::from_secs(5), host.reload_configured_hooks())
        .await
        .unwrap()
        .unwrap();
    assert_eq!(call.await.unwrap().steering, ["unrelated"]);
    let after = host.configured_hooks_snapshot().await;
    assert!(!after.retiring);
    assert_ne!(after.applied, before.applied);

    emit(&host);
    host.observation_broker.drain().await;
    assert_eq!(
        host.agent_interception
            .turn_stopping(stopping())
            .await
            .unwrap()
            .steering,
        ["unrelated"]
    );
    assert_eq!(unrelated_calls.load(std::sync::atomic::Ordering::SeqCst), 2);
    let log = fs::read_to_string(log).unwrap();
    for label in [
        "old-observation",
        "old-interception",
        "new-observation",
        "new-interception",
    ] {
        assert_eq!(
            log.lines().filter(|line| *line == label).count(),
            1,
            "{log}"
        );
    }
    listener.retire().await;
    unrelated_registration.retire().await;
    assert!(host.shutdown().await.completed());
}

#[cfg(unix)]
#[tokio::test]
async fn disabled_hooks_are_applied_but_never_spawn_and_removal_retires_old_hooks() {
    let (temp, mut host, store) = host();
    let log = temp.path().join("log");
    let command = format!("printf 'called\\n' >> {}", quote(&log));
    save(
        &store,
        &json!({"hooks": {
            "TurnStart": [{"command": command}],
            "PostToolBatch": [{"command": command}]
        }}),
    );
    host.reload_configured_hooks().await.unwrap();
    save(
        &store,
        &json!({"hooks": {
            "TurnStart": [{"command": command, "enabled": false}],
            "PostToolBatch": [{"command": command, "enabled": false}]
        }}),
    );
    host.reload_configured_hooks().await.unwrap();
    assert_eq!(host.configured_hooks_snapshot().await.applied.len(), 2);
    emit(&host);
    host.observation_broker.drain().await;
    host.agent_interception
        .turn_stopping(stopping())
        .await
        .unwrap();
    assert!(!log.exists());
    save(&store, &json!({"hooks": {}}));
    host.reload_configured_hooks().await.unwrap();
    assert!(host.configured_hooks_snapshot().await.applied.is_empty());
    assert!(host.shutdown().await.completed());
}

#[tokio::test]
async fn invalid_candidate_preserves_applied_hooks_and_untrusted_errors_do_not_block_reload() {
    let (_temp, mut host, store) = host();
    save(
        &store,
        &json!({"hooks": {"TurnStart": [{"command": "echo ok"}]}}),
    );
    host.reload_configured_hooks().await.unwrap();
    let applied = host.configured_hooks_snapshot().await;
    for invalid in [
        "{bad".to_string(),
        json!({"hooks": {"TurnStart": [{"command": "echo ok", "matcher": "["}]}}).to_string(),
        json!({"hooks": {"TurnStart": [{"command": "echo ok", "timeoutSeconds": 0}]}}).to_string(),
    ] {
        fs::write(store.hooks_path(), invalid).unwrap();
        assert!(host.reload_configured_hooks().await.is_err());
        assert_eq!(host.configured_hooks_snapshot().await, applied);
    }
    host.session_config.project_trusted = false;
    let project = crate::trust::ProjectResource::Hooks.path(&host.session_config.cwd);
    fs::create_dir_all(project.parent().unwrap()).unwrap();
    fs::write(project, "invalid untrusted hooks").unwrap();
    save(
        &store,
        &json!({"hooks": {"TurnStart": [{"command": "echo updated"}]}}),
    );
    assert!(!host.reload_configured_hooks().await.unwrap().is_empty());
    assert_ne!(host.configured_hooks_snapshot().await, applied);
    assert!(host.shutdown().await.completed());
}

#[tokio::test]
async fn provider_free_skill_refresh_updates_inventory_and_effective_policy() {
    let (_temp, mut host, store) = host();
    assert!(host.connected_provider.is_none());
    let skill = host
        .session_config
        .cwd
        .join(".mimir/skills/reload-fixture/SKILL.md");
    fs::create_dir_all(skill.parent().unwrap()).unwrap();
    fs::write(
        &skill,
        "---\nname: reload-fixture\ndescription: reload fixture\n---\nSkill body\n",
    )
    .unwrap();
    host.refresh_extension_skills();
    assert!(
        host.prompt_context_snapshot()
            .skills()
            .any(|skill| skill.name() == "reload-fixture")
    );
    fs::write(
        store.settings_path(),
        json!({"skills": {"reload-fixture": {"enabled": false}}}).to_string(),
    )
    .unwrap();
    host.refresh_extension_skills();
    assert!(
        !host
            .prompt_context_snapshot()
            .skills()
            .any(|skill| skill.name() == "reload-fixture")
    );
    assert!(
        host.prompt_context_inventory()
            .skills()
            .any(|skill| skill.name() == "reload-fixture")
    );
    fs::remove_file(skill).unwrap();
    host.refresh_extension_skills();
    assert!(
        !host
            .prompt_context_inventory()
            .skills()
            .any(|skill| skill.name() == "reload-fixture")
    );
    assert!(host.shutdown().await.completed());
}
