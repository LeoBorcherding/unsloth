use super::*;
use crate::config::ConfigStore;
use std::{future::Future, path::Path, process::Command};

fn isolated(name: &str, test: impl Future<Output = ()>) {
    const CHILD: &str = "MIMIR_DISCOVERY_TEST_CHILD";
    if std::env::var(CHILD).as_deref() != Ok(name) {
        let temp = tempfile::tempdir().unwrap();
        let output = Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                &format!("runtime::controller::plugin::discovery_tests::{name}"),
                "--nocapture",
            ])
            .env_clear()
            .env("HOME", temp.path())
            .env("USERPROFILE", temp.path())
            .env("TMPDIR", temp.path())
            .env("TEMP", temp.path())
            .env("TMP", temp.path())
            .env("MIMIR_CODING_AGENT_DIR", temp.path().join("ambient-agent"))
            .env("MIMIR_MODELS_PATH", temp.path().join("catalog.json"))
            .env("MIMIR_DISABLE_MODELS_FETCH", "1")
            .env(CHILD, name)
            .current_dir(temp.path())
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        return;
    }
    tokio::runtime::Runtime::new().unwrap().block_on(async {
        tokio::time::timeout(std::time::Duration::from_secs(30), test)
            .await
            .unwrap();
    });
}

fn memory(agent: &Path, cwd: &Path) -> JsonlSessionStore {
    JsonlSessionStore::with_cwd(
        agent
            .join("sessions")
            .join(mimir_memory::sanitize_session_cwd(cwd)),
        cwd,
    )
}

#[test]
fn listing_inventory_is_shared_by_runtime_clones_but_not_other_runtime_owners() {
    isolated(
        "listing_inventory_is_shared_by_runtime_clones_but_not_other_runtime_owners",
        async {
            let cwd = std::env::current_dir().unwrap();
            let agent = mimir_memory::agent_dir();
            let store = memory(&agent, &cwd);
            for index in 0..64 {
                store
                    .checkpoint(&format!("saved-{index:03}"), &[], &[])
                    .await
                    .unwrap();
            }
            let runtime = RuntimeHost::new(
                ConfigStore::from_agent_dir(&agent),
                SessionFrontend::Headless,
            );
            let clone = runtime.clone();
            let first = runtime.list(None, None).await.unwrap();
            assert_eq!(first.sessions.len(), 50);
            let cursor = first.next_cursor.unwrap();
            store.delete_session("saved-000").await.unwrap();
            store.checkpoint("new", &[], &[]).await.unwrap();
            let next = clone.list(None, Some(cursor.clone())).await.unwrap();
            assert_eq!(next.sessions.len(), 14);
            assert!(
                next.sessions
                    .iter()
                    .any(|session| session.id == "saved-000")
            );
            assert!(next.next_cursor.is_none());
            let fresh = runtime.list(None, None).await.unwrap();
            assert!(fresh.sessions.iter().any(|session| session.id == "new"));
            let other = RuntimeHost::new(
                ConfigStore::from_agent_dir(&agent),
                SessionFrontend::Headless,
            );
            let error = other.list(None, Some(cursor)).await.unwrap_err();
            assert!(matches!(error, SessionError::Failed(message) if message.contains("stale")));
            runtime.shutdown().await.unwrap();
            other.shutdown().await.unwrap();
        },
    );
}

#[test]
fn custom_config_store_cannot_list_one_library_and_restore_another() {
    isolated(
        "custom_config_store_cannot_list_one_library_and_restore_another",
        async {
            let cwd = std::env::current_dir().unwrap();
            let ambient = memory(&mimir_memory::agent_dir(), &cwd);
            let configured_agent = cwd.join("configured-agent");
            let configured = memory(&configured_agent, &cwd);
            ambient
                .checkpoint(
                    "shared",
                    &[mimir_types::Message::user("ambient history")],
                    &[],
                )
                .await
                .unwrap();
            ambient.checkpoint("ambient-only", &[], &[]).await.unwrap();
            configured
                .checkpoint(
                    "shared",
                    &[mimir_types::Message::user("configured history")],
                    &[],
                )
                .await
                .unwrap();
            configured
                .checkpoint("configured-only", &[], &[])
                .await
                .unwrap();
            std::fs::write(configured_agent.join("models.json"), r#"{"providers":{"ollama":{"name":"Disabled discovery","baseUrl":"http://127.0.0.1:1/v1","api":"openai-chat-completions","auth":"none","models":{}}}}"#).unwrap();
            let runtime = RuntimeHost::new(
                ConfigStore::from_agent_dir(&configured_agent),
                SessionFrontend::Headless,
            );
            let listed = runtime.list(None, None).await.unwrap();
            let opened = runtime.open("shared".into(), Some(false)).await.unwrap();
            let owner = runtime.sessions.get("shared").unwrap();
            let updated_at = opened.state().await.unwrap().info.updated_at;
            assert!(
                updated_at.is_some(),
                "a saved conversation has an update time"
            );
            assert_eq!(
                listed
                    .sessions
                    .iter()
                    .find(|session| session.id == "shared")
                    .unwrap()
                    .updated_at,
                updated_at,
                "the list and the open conversation agree on its last update"
            );
            let messages = owner.controller.memory.load("shared").await.unwrap();
            assert_eq!(messages.len(), 1);
            assert_eq!(messages[0].get_text(), Some("ambient history"));
            assert_eq!(
                listed
                    .sessions
                    .iter()
                    .find(|session| session.id == "shared")
                    .unwrap()
                    .title
                    .as_deref(),
                Some("ambient history")
            );
            let mut ids: Vec<_> = listed
                .sessions
                .iter()
                .map(|session| session.id.as_str())
                .collect();
            ids.sort_unstable();
            assert_eq!(ids, ["ambient-only", "shared"]);
            assert!(matches!(
                runtime.open("configured-only".into(), Some(false)).await,
                Err(SessionError::NotFound(_))
            ));
            opened.release().await.unwrap();
            drop(owner);
            runtime.shutdown().await.unwrap();
        },
    );
}

struct LogWriter(Arc<std::sync::Mutex<Vec<u8>>>);

impl std::io::Write for LogWriter {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

#[test]
fn diagnostics_are_logged_once_per_fresh_inventory_not_per_continuation() {
    isolated(
        "diagnostics_are_logged_once_per_fresh_inventory_not_per_continuation",
        async {
            let cwd = std::env::current_dir().unwrap();
            let agent = mimir_memory::agent_dir();
            let store = memory(&agent, &cwd);
            for index in 0..64 {
                store
                    .checkpoint(&format!("saved-{index:03}"), &[], &[])
                    .await
                    .unwrap();
            }
            std::fs::write(
                mimir_memory::sessions_root().join("malformed-root"),
                "not a directory",
            )
            .unwrap();
            let logs = Arc::new(std::sync::Mutex::new(Vec::new()));
            let captured = logs.clone();
            let subscriber = tracing_subscriber::fmt()
                .without_time()
                .with_ansi(false)
                .with_max_level(tracing::Level::WARN)
                .with_writer(move || LogWriter(captured.clone()))
                .finish();
            let _guard = tracing::subscriber::set_default(subscriber);
            let runtime = RuntimeHost::new(
                ConfigStore::from_agent_dir(&agent),
                SessionFrontend::Headless,
            );
            let first = runtime.list(None, None).await.unwrap();
            assert_eq!(first.sessions.len(), 50);
            let cursor = first.next_cursor;
            let next = runtime.list(None, cursor.clone()).await.unwrap();
            assert_eq!(next.sessions.len(), 14);
            let retry = runtime.list(None, cursor).await.unwrap();
            let fields = |sessions: Vec<api::SessionInfo>| {
                sessions
                    .into_iter()
                    .map(|session| (session.id, session.cwd, session.title, session.live))
                    .collect::<Vec<_>>()
            };
            assert_eq!(fields(retry.sessions), fields(next.sessions));
            assert_eq!(runtime.list(None, None).await.unwrap().sessions.len(), 50);
            let text = String::from_utf8(logs.lock().unwrap().clone()).unwrap();
            assert_eq!(text.matches("session discovery").count(), 2, "{text}");
            runtime.shutdown().await.unwrap();
        },
    );
}

#[test]
fn delete_removes_a_closed_session_and_refuses_one_that_is_open() {
    isolated(
        "delete_removes_a_closed_session_and_refuses_one_that_is_open",
        async {
            let cwd = std::env::current_dir().unwrap();
            let agent = mimir_memory::agent_dir();
            let dir = agent
                .join("sessions")
                .join(mimir_memory::sanitize_session_cwd(&cwd));
            let history = [mimir_types::Message::user("saved history")];
            for id in ["saved", "sibling"] {
                memory(&agent, &cwd)
                    .checkpoint(id, &history, &[])
                    .await
                    .unwrap();
            }
            let artifacts = dir.join("artifacts").join("sessions").join("saved");
            let children = dir.join("subagents").join("saved");
            for owned in [&artifacts, &children] {
                std::fs::create_dir_all(owned).unwrap();
                std::fs::write(owned.join("owned.txt"), "owned").unwrap();
            }
            let delegations =
                mimir_memory::DelegationStore::new(dir.join("delegations"), "saved").unwrap();
            let journal = dir.join("delegations").join("saved.jsonl");
            std::fs::create_dir_all(dir.join("delegations")).unwrap();
            std::fs::write(&journal, "").unwrap();
            let runtime = RuntimeHost::new(
                ConfigStore::from_agent_dir(&agent),
                SessionFrontend::Headless,
            );
            let owner = mimir_memory::SessionLease::try_acquire(&dir, "saved")
                .unwrap()
                .unwrap();
            assert!(matches!(
                runtime.delete("saved".into()).await,
                Err(SessionError::Busy(_))
            ));
            assert!(dir.join("saved.jsonl").exists() && artifacts.exists());
            drop(owner);
            runtime.delete("saved".into()).await.unwrap();
            for removed in [dir.join("saved.jsonl"), artifacts, children, journal] {
                assert!(!removed.exists(), "{}", removed.display());
            }
            assert!(delegations.load().unwrap().is_empty());
            let listed = runtime.list(None, None).await.unwrap();
            let ids: Vec<_> = listed.sessions.iter().map(|s| s.id.as_str()).collect();
            assert_eq!(ids, ["sibling"]);
            assert!(matches!(
                runtime.delete("saved".into()).await,
                Err(SessionError::NotFound(_))
            ));
            assert!(matches!(
                runtime.open("saved".into(), Some(true)).await,
                Err(SessionError::NotFound(_))
            ));
            runtime.shutdown().await.unwrap();
        },
    );
}
