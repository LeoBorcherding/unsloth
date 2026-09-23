//! Installed plugins reload themselves: a change under `agent_dir/plugins`
//! (`mimir plugin install`, `mimir plugin dev`) reconciles this session at its
//! next idle boundary, as `/plugins reload` would.

use std::{
    sync::{Arc, Weak},
    time::Duration,
};

use notify::{RecursiveMode, Watcher};

use super::SessionController;

const DEBOUNCE: Duration = Duration::from_millis(300);
const BUSY_RETRY: Duration = Duration::from_secs(1);

impl SessionController {
    /// Best effort: without a watcher, `/plugins reload` still works.
    pub(crate) fn watch_plugin_catalog(self: &Arc<Self>) {
        let catalog = self.runtime.config_store().agent_dir().join("plugins");
        if std::fs::create_dir_all(&catalog).is_err() {
            return;
        }
        let (changed, mut changes) = tokio::sync::mpsc::unbounded_channel();
        let Ok(mut watcher) =
            notify::recommended_watcher(move |event: notify::Result<notify::Event>| {
                if event.is_ok_and(|event| !event.kind.is_access()) {
                    let _ = changed.send(());
                }
            })
        else {
            return;
        };
        if watcher.watch(&catalog, RecursiveMode::Recursive).is_err() {
            return;
        }
        *self
            .plugin_watch
            .lock()
            .expect("plugin watch mutex poisoned") = Some(watcher);
        let controller = Arc::downgrade(self);
        tokio::spawn(async move {
            while changes.recv().await.is_some() {
                tokio::time::sleep(DEBOUNCE).await;
                while changes.try_recv().is_ok() {}
                if !reload_when_idle(&controller).await {
                    return;
                }
            }
        });
    }
}

/// False once the session is gone.
async fn reload_when_idle(controller: &Weak<SessionController>) -> bool {
    loop {
        let Some(session) = controller.upgrade() else {
            return false;
        };
        if session.is_retiring() {
            return false;
        }
        match session.reload_plugins().await {
            Ok(message) => {
                session.display(message);
                return true;
            }
            Err(error) if is_busy(&error) => {}
            Err(error) => {
                session.display(format!("Plugin reload failed: {error}"));
                return true;
            }
        }
        drop(session);
        tokio::time::sleep(BUSY_RETRY).await;
    }
}

/// Admission guards refuse, rather than wait, while work is in flight.
fn is_busy(error: &str) -> bool {
    ["idle", "must finish", "active", "admission is closed"]
        .iter()
        .any(|busy| error.contains(busy))
}
