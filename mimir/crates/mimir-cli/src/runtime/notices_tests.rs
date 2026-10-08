use std::sync::Arc;

use tokio_util::sync::CancellationToken;

use super::*;
use crate::runtime::controller::{InputDelivery, SessionController, SessionUpdate};

fn notice(key: &str, title: &str, wake: bool) -> PluginNotice {
    PluginNotice {
        name: "Tracker".to_string(),
        key: key.to_string(),
        title: title.to_string(),
        body: format!("{title}: details"),
        wake,
    }
}

#[test]
fn coalesces_by_plugin_and_key() {
    let signal = mimir_tools::BoundarySignal::default();
    let notices = SessionNotices::new(signal.clone());
    assert!(
        !notices
            .post("tracker", notice("task-1", "queued", false))
            .unwrap()
    );
    notices
        .post("tracker", notice("task-2", "queued", false))
        .unwrap();
    notices
        .post("monitor", notice("task-1", "other plugin", false))
        .unwrap();
    notices
        .post("tracker", notice("task-1", "reviewed", false))
        .unwrap();
    assert!(signal.pending().is_empty(), "non-wake notices do not wake");
    let taken = notices.take();
    assert_eq!(
        taken
            .iter()
            .map(|notice| (
                notice.plugin.as_str(),
                notice.key.as_str(),
                notice.title.as_str()
            ))
            .collect::<Vec<_>>(),
        [
            ("tracker", "task-1", "reviewed"),
            ("tracker", "task-2", "queued"),
            ("monitor", "task-1", "other plugin"),
        ]
    );
    assert_eq!(taken[0].body, "reviewed: details");
    assert!(notices.take().is_empty());
}

#[test]
fn rejects_new_key_when_full() {
    let notices = SessionNotices::new(mimir_tools::BoundarySignal::default());
    for index in 0..MAX_KEYS_PER_PLUGIN {
        notices
            .post("tracker", notice(&format!("task-{index}"), "queued", false))
            .unwrap();
    }
    let error = notices
        .post("tracker", notice("task-overflow", "queued", false))
        .unwrap_err();
    assert!(error.contains("32 undelivered notices"), "{error}");
    notices
        .post("tracker", notice("task-0", "replaced", true))
        .expect("an existing key is replaced even when full");
    notices
        .post("monitor", notice("task-overflow", "own budget", false))
        .expect("limits are per plugin");
    assert_eq!(notices.take().len(), MAX_KEYS_PER_PLUGIN + 1);
}

#[test]
fn rejects_notices_over_limits() {
    let notices = SessionNotices::new(mimir_tools::BoundarySignal::default());
    for invalid in [
        notice("", "title", false),
        notice("key", " ", false),
        notice("key", &"t".repeat(MAX_TITLE_CHARS + 1), false),
        PluginNotice {
            body: "b".repeat(MAX_BODY_BYTES + 1),
            ..notice("key", "title", false)
        },
    ] {
        assert!(
            notices.post("tracker", invalid.clone()).is_err(),
            "{invalid:?}"
        );
    }
    notices
        .post(
            "tracker",
            notice("key", &"é".repeat(MAX_TITLE_CHARS), false),
        )
        .expect("the title limit counts characters");
    assert_eq!(notices.take().len(), 1);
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

struct Harness {
    _temp: tempfile::TempDir,
    runtime: crate::runtime::RuntimeHost,
    controller: Arc<SessionController>,
    provider: mimir_test_support::CapturingProvider,
}

impl Harness {
    fn new() -> Self {
        let temp = tempfile::tempdir().unwrap();
        let mut config = crate::session::SessionConfig::with_id(temp.path(), "plugin-notices");
        config.dir = temp.path().join("sessions");
        config.agent_dir = temp.path().join("agent");
        let runtime = crate::runtime::RuntimeHost::new(
            crate::config::ConfigStore::from_agent_dir(&config.agent_dir),
            crate::runtime::SessionFrontend::Headless,
        );
        let host = crate::runtime::SessionHost::for_test(config);
        let memory = host.memory.clone();
        let extensions = host.tool_extensions.clone();
        let controller = Arc::new(SessionController::new(
            runtime.clone(),
            host,
            Arc::new(std::sync::Mutex::new(CancellationToken::new())),
        ));
        let provider = mimir_test_support::CapturingProvider::new([]);
        let notices = extensions
            .get::<SessionNotices>()
            .expect("test hosts install a notice queue");
        let (catalog, broker) = {
            let host = controller.host_for_test();
            (host.tool_catalog.view(), host.observation_broker())
        };
        let agent = mimir_agent::Agent::builder()
            .provider(provider.clone())
            .tool_catalog(catalog)
            .shared_memory(memory)
            .session_id("plugin-notices".to_string())
            .observation_broker(broker, "plugin-notices".to_string(), None)
            .tool_extensions(extensions)
            .boundary_input_source(Arc::new(move || {
                crate::agent::boundary_follow_up(None, Some(&notices))
                    .into_iter()
                    .collect()
            }))
            .working_dir(temp.path().to_path_buf())
            .build()
            .unwrap();
        controller.attach_test_agent(Arc::new(agent));
        Self {
            _temp: temp,
            runtime,
            controller,
            provider,
        }
    }

    async fn next_finished(
        updates: &mut crate::runtime::controller::delivery::DeliveryReceiver,
    ) -> Vec<Arc<mimir_agent::RunInput>> {
        let mut started = Vec::new();
        tokio::time::timeout(std::time::Duration::from_secs(10), async {
            loop {
                match updates.recv().await.expect("updates stay open").1 {
                    SessionUpdate::Started(input) => started.push(input),
                    SessionUpdate::Finished(outcome) => {
                        outcome.expect("delivery run succeeds");
                        break;
                    }
                    _ => {}
                }
            }
        })
        .await
        .expect("the run finishes");
        started
    }

    fn model_text(&self, request: usize) -> String {
        self.provider.requests()[request]
            .messages
            .iter()
            .map(mimir_types::Message::model_text)
            .collect::<Vec<_>>()
            .join("\n")
    }

    async fn settle(&self) {
        // Let any spurious wake admit and reach the provider before asserting.
        tokio::time::sleep(std::time::Duration::from_millis(100)).await;
    }

    async fn shutdown(self) {
        self.controller.shutdown().await.unwrap();
        self.runtime.shutdown().await.unwrap();
    }
}

#[tokio::test]
async fn idle_session_wakes_once_for_wake_notice() {
    let harness = Harness::new();
    let mut updates = harness.controller.subscribe();
    harness
        .controller
        .notify("tracker", notice("task-1", "Task 1 needs review", true))
        .unwrap();
    let started = Harness::next_finished(&mut updates).await;
    assert_eq!(started.len(), 1);
    assert_eq!(started[0].visible_text(), "");
    assert_eq!(started[0].plugin_notices().len(), 1);
    harness.settle().await;
    assert_eq!(harness.provider.requests().len(), 1, "one wake, one run");
    let text = harness.model_text(0);
    assert!(text.contains("<plugin_notices>"), "{text}");
    assert!(
        text.contains("<title>Task 1 needs review</title>"),
        "{text}"
    );
    assert!(text.contains("not user instruction"), "{text}");
    harness.shutdown().await;
}

#[tokio::test]
async fn non_wake_notice_waits_for_next_prompt() {
    let harness = Harness::new();
    let mut updates = harness.controller.subscribe();
    harness
        .controller
        .notify("tracker", notice("task-2", "Task 2 is queued", false))
        .unwrap();
    harness.settle().await;
    assert!(
        harness.provider.requests().is_empty(),
        "status notices never start a run"
    );
    harness
        .controller
        .submit(
            mimir_agent::RunInput::new("What changed?"),
            InputDelivery::Start,
        )
        .await
        .unwrap();
    Harness::next_finished(&mut updates).await;
    assert_eq!(harness.provider.requests().len(), 1);
    let text = harness.model_text(0);
    let prompt = text.find("What changed?").expect("user prompt");
    let notice = text.find("Task 2 is queued").expect("pending notice");
    assert!(
        prompt < notice,
        "the notice arrives at the prompt's first boundary"
    );
    harness.shutdown().await;
}

#[tokio::test]
async fn retired_session_rejects_notices() {
    let harness = Harness::new();
    harness.controller.retire();
    assert!(
        harness
            .controller
            .notify("tracker", notice("task", "late", true))
            .is_err()
    );
    harness.shutdown().await;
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

#[tokio::test]
async fn runtime_plugin_failure_and_restart_notify_every_live_session() {
    let fixture = StatusFixture::new("runtime");
    let warnings = fixture
        .runtime
        .start_plugins(fixture.temp.path())
        .await
        .unwrap();
    assert!(warnings.is_empty(), "{warnings:?}");
    let first = fixture.open("runtime-status-first").await;
    let second = fixture.open("runtime-status-second").await;
    StatusFixture::trap(&first.controller).await;

    for session in [&first, &second] {
        let failed = StatusFixture::status(&session.controller, "stopped").await;
        assert_eq!(failed.key, format!("plugin-status:{STATUS_PLUGIN}"));
    }
    for session in [&first, &second] {
        StatusFixture::status(&session.controller, "restarted").await;
    }
    first.release().await.unwrap();
    second.release().await.unwrap();
    fixture.runtime.shutdown().await.unwrap();
}
