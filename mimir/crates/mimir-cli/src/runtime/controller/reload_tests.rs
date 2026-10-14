use super::*;

fn controller_fixture(
    id: &str,
    frontend: crate::runtime::SessionFrontend,
) -> (RuntimeHost, Arc<SessionController>, tempfile::TempDir) {
    let temp = tempfile::tempdir().unwrap();
    let mut config = crate::session::SessionConfig::with_id(temp.path(), id);
    config.dir = temp.path().join("sessions");
    config.agent_dir = temp.path().join("agent");
    let runtime = RuntimeHost::new(
        crate::config::ConfigStore::from_agent_dir(&config.agent_dir),
        frontend,
    );
    let controller = Arc::new(SessionController::new(
        runtime.clone(),
        SessionHost::for_test(config),
        Arc::new(StdMutex::new(CancellationToken::new())),
    ));
    (runtime, controller, temp)
}

async fn let_reload_reach_its_first_lock() {
    for _ in 0..32 {
        tokio::task::yield_now().await;
    }
}

#[tokio::test]
async fn controller_close_does_not_deadlock_behind_a_waiting_reload() {
    let (runtime, controller, _temp) =
        controller_fixture("reload-close", crate::runtime::SessionFrontend::Headless);
    let plugin_operation = runtime.begin_plugin_operation().await;
    let reload_controller = controller.clone();
    let reload = tokio::spawn(async move { reload_controller.reload_plugins().await });
    let_reload_reach_its_first_lock().await;

    let close_controller = controller.clone();
    let mut close = tokio::spawn(async move { close_controller.shutdown().await });
    let completed = tokio::time::timeout(Duration::from_millis(200), &mut close).await;
    let completed_in_time = completed.is_ok();
    drop(plugin_operation);
    let _ = reload.await;
    let close_result = match completed {
        Ok(result) => result,
        Err(_) => close.await,
    }
    .expect("close task");

    assert!(completed_in_time, "controller close deadlocked with reload");
    close_result.unwrap();
}

#[tokio::test]
async fn retirement_releases_reload_waiting_for_a_session_operation() {
    let (runtime, controller, _temp) = controller_fixture(
        "reload-session-operation",
        crate::runtime::SessionFrontend::Headless,
    );
    let host_operation = controller.host_operation.lock().await;
    let reload_controller = controller.clone();
    let reload = tokio::spawn(async move { reload_controller.reload_plugins().await });
    let_reload_reach_its_first_lock().await;

    controller.retire();
    let outcome = tokio::time::timeout(Duration::from_millis(200), reload)
        .await
        .expect("retirement releases the waiting reload")
        .expect("reload task");
    assert_eq!(outcome.unwrap_err(), "session is closed");
    assert_eq!(controller.lifecycle.lock().unwrap().active_commands, 0);
    // Waiting cancellation must release the outer runtime boundary as well.
    let plugin_operation =
        tokio::time::timeout(Duration::from_millis(200), runtime.begin_plugin_operation())
            .await
            .expect("cancelled reload releases the runtime operation");
    drop(plugin_operation);
    drop(host_operation);
    controller.shutdown().await.unwrap();
}

#[tokio::test]
async fn process_shutdown_does_not_deadlock_behind_a_waiting_reload() {
    let (runtime, controller, _temp) = controller_fixture(
        "reload-process-shutdown",
        crate::runtime::SessionFrontend::Headless,
    );
    let opening = runtime.sessions.reserve("reload-process-shutdown").unwrap();
    let _attachment = opening.attach(controller.clone());
    let acquired = Arc::new(tokio::sync::Notify::new());
    let shutdown_runtime = runtime.clone();
    let shutdown_acquired = acquired.clone();
    let mut shutdown = tokio::spawn(async move {
        shutdown_runtime
            .shutdown_sessions_with_plugin_operation_for_test(shutdown_acquired)
            .await
    });
    acquired.notified().await;

    let reload_controller = controller.clone();
    let reload = tokio::spawn(async move { reload_controller.reload_plugins().await });
    let completed = tokio::time::timeout(Duration::from_millis(200), &mut shutdown).await;
    let completed_in_time = completed.is_ok();
    let shutdown_result = if let Ok(result) = completed {
        result
    } else {
        shutdown.abort();
        shutdown.await
    }
    .expect("shutdown task");
    let _ = reload.await;

    assert!(completed_in_time, "process shutdown deadlocked with reload");
    shutdown_result.unwrap();
}

#[test]
fn successful_change_message_is_not_reported_as_up_to_date() {
    let message = reload_message(&crate::runtime::host::ReconcileOutcome {
        changed: 1,
        diagnostics: Vec::new(),
        failed: false,
    });
    assert_eq!(message, "Plugin reconciliation changed 1 mount(s).");
}

#[tokio::test]
async fn accepted_reload_command_runs_without_owning_a_prompt_and_waits_for_busy_work() {
    for frontend in [
        crate::runtime::SessionFrontend::Headless,
        crate::runtime::SessionFrontend::Tui,
    ] {
        let (runtime, controller, temp) = controller_fixture("reload-command", frontend);
        runtime.start_plugins(temp.path()).await.unwrap();
        let (sender, mut output) = tokio::sync::mpsc::unbounded_channel();
        let completion = controller
            .prepare_frontend_input(RunInput::new("/plugins reload"))
            .unwrap()
            .run(sender)
            .await
            .unwrap();
        assert_eq!(
            completion.outcome.unwrap().stop_reason,
            mimir_types::StopReason::EndTurn
        );
        assert!(
            matches!(output.recv().await, Some(SessionUpdate::Display(message)) if message == "Plugins are already up to date.")
        );

        let mut updates = controller.subscribe();
        let active = controller.acquire_prompt().unwrap();
        let (sender, mut output) = tokio::sync::mpsc::unbounded_channel();
        controller
            .prepare_frontend_input(RunInput::new("/plugins reload"))
            .unwrap()
            .run(sender)
            .await
            .unwrap();
        assert!(
            matches!(output.recv().await, Some(SessionUpdate::Display(message)) if message == "Plugins will reload when the current work finishes.")
        );
        drop(active);
        // The deferred reload applies, and reports, once the work finishes.
        tokio::time::timeout(Duration::from_secs(10), async {
            loop {
                if let Ok((_, SessionUpdate::Display(message))) = updates.recv().await
                    && message == "Plugins are already up to date."
                {
                    break;
                }
            }
        })
        .await
        .expect("the deferred reload reports its outcome");
        controller.shutdown().await.unwrap();
        runtime.shutdown().await.unwrap();
    }
}

#[tokio::test]
async fn installed_plugins_are_reconciled_without_an_explicit_reload() {
    let (runtime, controller, _temp) =
        controller_fixture("reload-watch", crate::runtime::SessionFrontend::Tui);
    controller.watch_plugin_catalog();
    let package = runtime
        .config_store()
        .agent_dir()
        .join("plugins/example.hello");
    std::fs::create_dir_all(&package).unwrap();
    std::fs::write(
        package.join("plugin.wasm"),
        mimir_test_support::guest("hello_tool"),
    )
    .unwrap();
    std::fs::write(
        package.join(mimir_plugin::MANIFEST_FILE_NAME),
        "manifest_version = 1\nid = \"example.hello\"\nversion = \"0.1.0\"\nartifact = \"plugin.wasm\"\n",
    )
    .unwrap();

    tokio::time::timeout(Duration::from_secs(20), async {
        loop {
            let mounted = controller
                .host
                .lock()
                .await
                .as_ref()
                .is_some_and(|host| host.plugin_names().contains(&"example.hello".to_string()));
            if mounted {
                break;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    })
    .await
    .expect("the catalog watcher reconciles the new plugin");
    controller.retire();
    controller.shutdown().await.unwrap();
}

#[tokio::test]
async fn plugin_configuration_changes_remount_without_an_explicit_reload() {
    let (runtime, controller, _temp) =
        controller_fixture("reload-config", crate::runtime::SessionFrontend::Tui);
    let agent_dir = runtime.config_store().agent_dir().to_path_buf();
    let package = agent_dir.join("plugins/example.hello");
    std::fs::create_dir_all(&package).unwrap();
    std::fs::write(
        package.join("plugin.wasm"),
        mimir_test_support::guest("hello_tool"),
    )
    .unwrap();
    std::fs::write(
        package.join(mimir_plugin::MANIFEST_FILE_NAME),
        "manifest_version = 1\nid = \"example.hello\"\nversion = \"0.1.0\"\nartifact = \"plugin.wasm\"\n",
    )
    .unwrap();
    controller.reload_plugins().await.unwrap();
    let mount = async || {
        let host = controller.host.lock().await;
        host.as_ref()
            .unwrap()
            .plugin_snapshot(&crate::runtime::select_plugins(
                runtime.config_store(),
                &controller.cwd,
                false,
                crate::runtime::SessionFrontend::Tui,
                mimir_plugin::PluginLifetime::Session,
            ))
            .await
            .entries[0]
            .live
            .as_ref()
            .map(|live| (live.mount_id, live.applied.config.clone()))
    };
    let (first, _) = mount().await.unwrap();
    let mut updates = controller.subscribe();
    controller.watch_plugin_catalog();
    // A model or theme change also rewrites settings.json; it stays quiet.
    std::fs::write(agent_dir.join("settings.json"), r#"{"theme":"dark"}"#).unwrap();
    tokio::time::sleep(Duration::from_millis(1500)).await;
    while let Ok((_, update)) = updates.try_recv() {
        assert!(
            !matches!(update, SessionUpdate::Display(_)),
            "unexpected {update:?}"
        );
    }
    assert_eq!(mount().await.unwrap().0, first);
    std::fs::write(
        agent_dir.join("settings.json"),
        r#"{"plugins":{"example.hello":{"config":{"loud":true}}}}"#,
    )
    .unwrap();

    tokio::time::timeout(Duration::from_secs(20), async {
        loop {
            if let Some((id, config)) = mount().await
                && id != first
            {
                assert_eq!(config, serde_json::json!({"loud":true}));
                break;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    })
    .await
    .expect("the settings watcher remounts the reconfigured plugin");
    controller.retire();
    controller.shutdown().await.unwrap();
}
