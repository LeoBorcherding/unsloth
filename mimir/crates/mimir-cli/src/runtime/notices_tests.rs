use std::sync::Arc;

use super::*;
use crate::runtime::controller::SessionController;

fn notice(key: &str, title: &str, wake: bool) -> PluginNotice {
    PluginNotice {
        name: "Tracker".to_string(),
        key: key.to_string(),
        title: title.to_string(),
        body: format!("{title}: details"),
        wake,
    }
}

#[tokio::test]
async fn wake_notice_signals_the_boundary() {
    let signal = mimir_tools::BoundarySignal::default();
    let notices = SessionNotices::new(signal.clone());
    let waiting = tokio::spawn({
        let notices = notices.clone();
        async move { notices.wake_pending().await }
    });
    notices
        .post("tracker", notice("task-1", "status", false))
        .unwrap();
    tokio::task::yield_now().await;
    assert!(
        !waiting.is_finished(),
        "non-wake notices wait for a boundary"
    );
    assert!(
        notices
            .post("tracker", notice("task-2", "review", true))
            .unwrap()
    );
    tokio::time::timeout(std::time::Duration::from_secs(1), waiting)
        .await
        .expect("wake notices end the wait")
        .unwrap();
    assert!(signal.pending().plugin_notices);
    assert_eq!(notices.waking(), 1);
    assert_eq!(notices.take().len(), 2);
    assert_eq!(notices.waking(), 0);
}

#[test]
fn plugin_status_notices_name_the_restart_and_fit_their_limits() {
    let failed = |cause: &str, restart| PluginStatus::Failed {
        plugin_id: "com.example.monitor".into(),
        cause: cause.into(),
        restart,
    };
    let (plugin, notice) = plugin_status_notice(&failed(
        "guest human-command trapped: unreachable\nbacktrace",
        Some(PluginRestart {
            delay: std::time::Duration::from_secs(5),
            attempt: 2,
            limit: 3,
        }),
    ));
    assert_eq!(plugin, "com.example.monitor");
    assert_eq!(notice.key, "plugin-status:com.example.monitor");
    assert!(!notice.wake, "status notices wait for the next boundary");
    assert_eq!(
        notice.title,
        "plugin com.example.monitor stopped: guest human-command trapped: unreachable; restarting (2/3)"
    );
    assert!(
        notice.body.contains("restarts it in 5 s"),
        "{}",
        notice.body
    );
    assert!(
        notice
            .body
            .contains("Cause: guest human-command trapped: unreachable\n"),
        "{}",
        notice.body
    );
    assert!(
        !notice.body.contains("backtrace"),
        "the plugin log keeps it"
    );

    let (_, notice) = plugin_status_notice(&failed(&"x".repeat(500), None));
    assert_eq!(notice.title.chars().count(), MAX_TITLE_CHARS);
    assert!(notice.title.ends_with('…'), "{}", notice.title);
    assert!(notice.body.contains("until plugins are reloaded"));
    validate(&notice).expect("a bounded cause fits the notice limits");

    let (_, notice) = plugin_status_notice(&failed(
        "trap",
        Some(PluginRestart {
            delay: std::time::Duration::from_secs(1),
            attempt: 1,
            limit: 3,
        }),
    ));
    let long_cause = plugin_status_notice(&failed(
        &"é".repeat(500),
        Some(PluginRestart {
            delay: std::time::Duration::from_secs(1),
            attempt: 1,
            limit: 3,
        }),
    ))
    .1;
    assert!(
        long_cause.title.ends_with("…; restarting (1/3)"),
        "the restart count survives a long cause: {}",
        long_cause.title
    );
    validate(&long_cause).unwrap();
    assert_eq!(
        notice.title,
        "plugin com.example.monitor stopped: trap; restarting (1/3)"
    );

    let (_, notice) = plugin_status_notice(&PluginStatus::Restarted {
        plugin_id: "com.example.monitor".into(),
    });
    assert_eq!(notice.key, "plugin-status:com.example.monitor");
    assert_eq!(notice.title, "plugin com.example.monitor restarted");
}

/// Live sessions of one runtime whose agent directory installs the human
/// command guest, whose `/echo trap-once` traps its activation once.
struct StatusFixture {
    temp: tempfile::TempDir,
    runtime: crate::runtime::RuntimeHost,
}

const STATUS_PLUGIN: &str = "com.example.commands";

impl StatusFixture {
    fn new(lifetime: &str) -> Self {
        let temp = tempfile::tempdir().unwrap();
        let package = temp.path().join("agent/plugins").join(STATUS_PLUGIN);
        std::fs::create_dir_all(&package).unwrap();
        std::fs::write(
            package.join(mimir_plugin::MANIFEST_FILE_NAME),
            format!(
                "manifest_version = 1\nid = {STATUS_PLUGIN:?}\nversion = \"1.0.0\"\nartifact = \"plugin.wasm\"\nlifetime = {lifetime:?}\n"
            ),
        )
        .unwrap();
        std::fs::write(
            package.join("plugin.wasm"),
            mimir_test_support::guest("human_command"),
        )
        .unwrap();
        let runtime = crate::runtime::RuntimeHost::new(
            crate::config::ConfigStore::from_agent_dir(temp.path().join("agent")),
            crate::runtime::SessionFrontend::Headless,
        );
        Self { temp, runtime }
    }

    async fn open(&self, id: &str) -> Arc<crate::runtime::session_registry::SessionAttachment> {
        let mut config = crate::session::SessionConfig::with_id(self.temp.path(), id);
        config.dir = self.temp.path().join("sessions");
        config.agent_dir = self.temp.path().join("agent");
        let (attachment, warnings) = self
            .runtime
            .open_controller(
                crate::runtime::SessionHostOpen {
                    session_config: config,
                    mode: mimir_agent::SessionMode::Build,
                    frontend: crate::runtime::SessionFrontend::Headless,
                    interactive: false,
                    connection: None,
                    resolve_default: false,
                    mcp_servers: Vec::new(),
                    require_trace: false,
                    tool_extensions: mimir_tools::Extensions::default(),
                },
                false,
            )
            .await
            .unwrap();
        assert!(warnings.is_empty(), "{warnings:?}");
        attachment
    }

    async fn trap(controller: &SessionController) {
        let error = controller
            .command_snapshot()
            .unwrap()
            .accept("/echo trap-once")
            .expect("the guest command is advertised")
            .expect("the guest command accepts")
            .dispatch()
            .await
            .unwrap_err();
        assert!(error.contains("trap"), "{error}");
    }

    fn pending(controller: &SessionController) -> Vec<mimir_types::PluginNotice> {
        controller
            .tool_extensions
            .get::<SessionNotices>()
            .expect("sessions own a notice queue")
            .pending()
    }

    /// Waits until the only pending notice of `controller` has a title
    /// containing `expected`.
    async fn status(controller: &SessionController, expected: &str) -> mimir_types::PluginNotice {
        tokio::time::timeout(std::time::Duration::from_secs(10), async {
            loop {
                if let [notice] = &Self::pending(controller)[..]
                    && notice.title.contains(expected)
                {
                    break notice.clone();
                }
                tokio::time::sleep(std::time::Duration::from_millis(10)).await;
            }
        })
        .await
        .unwrap_or_else(|_| {
            panic!(
                "no `{expected}` status notice: {:?}",
                Self::pending(controller)
            )
        })
    }
}

#[tokio::test]
async fn session_plugin_failure_and_restart_notify_only_its_session() {
    let fixture = StatusFixture::new("session");
    let first = fixture.open("plugin-status-first").await;
    let second = fixture.open("plugin-status-second").await;
    StatusFixture::trap(&first.controller).await;

    let failed = StatusFixture::status(&first.controller, "stopped").await;
    assert_eq!(failed.plugin, STATUS_PLUGIN);
    assert_eq!(failed.key, format!("plugin-status:{STATUS_PLUGIN}"));
    assert!(
        failed
            .title
            .starts_with(&format!("plugin {STATUS_PLUGIN} stopped: "))
            && failed.title.ends_with("; restarting (1/3)"),
        "{}",
        failed.title
    );
    assert!(failed.title.contains("wasm trap"), "{}", failed.title);
    assert!(!failed.body.contains("wasm backtrace"), "{}", failed.body);
    assert!(
        first
            .controller
            .tool_extensions
            .get::<mimir_tools::BoundarySignal>()
            .unwrap()
            .pending()
            .is_empty(),
        "status notices never wake the session"
    );

    let restarted = StatusFixture::status(&first.controller, "restarted").await;
    assert_eq!(
        restarted.key, failed.key,
        "the restart replaces the failure"
    );
    assert_eq!(restarted.title, format!("plugin {STATUS_PLUGIN} restarted"));
    assert!(
        StatusFixture::pending(&second.controller).is_empty(),
        "another session's activation of the plugin is unaffected"
    );
    first.release().await.unwrap();
    second.release().await.unwrap();
    fixture.runtime.shutdown().await.unwrap();
}
