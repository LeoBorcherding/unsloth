//! Plugins follow their sources live: a change under `agent_dir/plugins`
//! (`mimir plugin install`, `mimir plugin dev`) or to a global or project
//! `settings.json` (plugin config and policy) reconciles this session at its
//! next idle boundary, as `/plugins reload` would. Unchanged plugins keep
//! running, and a reload that changes nothing stays quiet: settings.json is
//! also written for model and theme changes. A project `.mimir` created after
//! the session opens is picked up by `/plugins reload`.

use std::{
    collections::VecDeque,
    sync::{Arc, Weak},
    time::Duration,
};

use mimir_plugin::session_control::{
    PluginReloadError, PluginReloadPhase, PluginReloadStatus, SessionError,
};

use notify::{RecursiveMode, Watcher};

use super::SessionController;

const DEBOUNCE: Duration = Duration::from_millis(300);
const BUSY_RETRY: Duration = Duration::from_secs(1);
const RELOAD_DEFERRED: &str = "Plugins will reload when the current work finishes.";

#[derive(Default)]
pub(super) struct PluginReloads {
    generation: u64,
    records: VecDeque<PluginReloadStatus>,
}

impl SessionController {
    pub(crate) fn plugin_reload_status(
        &self,
        operation_id: Option<&str>,
    ) -> Option<PluginReloadStatus> {
        let reloads = self
            .plugin_reloads
            .lock()
            .expect("plugin reload mutex poisoned");
        match operation_id {
            Some(id) => reloads
                .records
                .iter()
                .find(|status| status.operation_id == id),
            None => reloads.records.back(),
        }
        .cloned()
    }

    fn update_plugin_reload(
        &self,
        operation_id: &str,
        outcome: Option<&Result<super::super::host::ReconcileOutcome, String>>,
    ) -> PluginReloadStatus {
        let mut reloads = self
            .plugin_reloads
            .lock()
            .expect("plugin reload mutex poisoned");
        let status = reloads
            .records
            .iter_mut()
            .find(|status| status.operation_id == operation_id)
            .expect("admitted reload retained until completion");
        match outcome {
            Some(Ok(outcome)) => {
                status.changed = u32::try_from(outcome.changed).unwrap_or(u32::MAX);
                status.diagnostic_count =
                    u32::try_from(outcome.diagnostics.len()).unwrap_or(u32::MAX);
                status.status = if outcome.failed {
                    PluginReloadPhase::Failed
                } else {
                    PluginReloadPhase::Applied
                };
                status.error = outcome.failed.then_some(PluginReloadError::ReconcileFailed);
            }
            Some(Err(_)) | None => {
                status.status = PluginReloadPhase::Failed;
                status.error = Some(if self.is_retiring() {
                    PluginReloadError::SessionClosed
                } else {
                    PluginReloadError::ReconcileFailed
                });
            }
        }
        status.clone()
    }

    /// One admitted native operation. The reply is not its owner: losing it
    /// leaves evidence and the existing idle retry alive in this controller.
    pub(crate) async fn request_plugin_reload(
        self: &Arc<Self>,
        operation_id: String,
    ) -> Result<PluginReloadStatus, SessionError> {
        self.reload_operation(operation_id, false)
            .await
            .map(|(status, _)| status)
    }

    async fn reload_operation(
        self: &Arc<Self>,
        operation_id: String,
        human_output: bool,
    ) -> Result<(PluginReloadStatus, Result<String, String>), SessionError> {
        let id = uuid::Uuid::parse_str(&operation_id)
            .map_err(|_| SessionError::Invalid("reload operation id must be a UUID".into()))?;
        if id.to_string() != operation_id {
            return Err(SessionError::Invalid(
                "reload operation id must be a canonical UUID".into(),
            ));
        }
        let activity = {
            let mut reloads = self
                .plugin_reloads
                .lock()
                .expect("plugin reload mutex poisoned");
            if let Some(status) = reloads
                .records
                .iter()
                .find(|status| status.operation_id == operation_id)
            {
                return Ok((
                    status.clone(),
                    Ok("Plugin reload already admitted; inspect its structured status.".into()),
                ));
            }
            if self.is_retiring() {
                return Err(SessionError::Closed);
            }
            if reloads.records.back().is_some_and(|status| {
                matches!(
                    status.status,
                    PluginReloadPhase::Reconciling | PluginReloadPhase::Deferred
                )
            }) {
                return Err(SessionError::Busy(
                    "a plugin reload is already pending for this session".into(),
                ));
            }
            // Pin native admission before publishing a pending operation. Keep it
            // through deferred retry, independently of the caller's reply waiter.
            let activity = self
                .begin_command_activity()
                .map_err(|_| SessionError::Closed)?;
            reloads.generation = reloads
                .generation
                .checked_add(1)
                .ok_or_else(|| SessionError::Failed("reload generation exhausted".into()))?;
            let generation = reloads.generation;
            if reloads.records.len() == 16 {
                reloads.records.pop_front();
            }
            reloads.records.push_back(PluginReloadStatus {
                operation_id: operation_id.clone(),
                generation,
                session_id: self.session_id.clone(),
                status: PluginReloadPhase::Reconciling,
                changed: 0,
                diagnostic_count: 0,
                error: None,
            });
            activity
        };
        let (reply, result) = tokio::sync::oneshot::channel();
        let controller = Arc::downgrade(self);
        tokio::spawn(async move {
            let _activity = activity;
            let Some(session) = controller.upgrade() else {
                return;
            };
            let outcome = session.reconcile_plugins().await;
            if outcome.as_ref().err().is_some_and(|error| is_busy(error)) && !session.is_retiring()
            {
                let status = {
                    let mut reloads = session
                        .plugin_reloads
                        .lock()
                        .expect("plugin reload mutex poisoned");
                    let status = reloads.records.back_mut().expect("admitted reload");
                    status.status = PluginReloadPhase::Deferred;
                    status.clone()
                };
                let _ = reply.send((status, Ok(RELOAD_DEFERRED.to_string())));
                drop(session);
                let outcome = reconcile_when_idle(&controller).await;
                if let Some(session) = controller.upgrade() {
                    session.update_plugin_reload(&operation_id, outcome.as_ref());
                    // SDK consumers reconcile safe retained status. Native
                    // human diagnostics must not leak through their Session View.
                    if human_output {
                        match outcome {
                            Some(Ok(outcome)) => session.display(super::reload_message(&outcome)),
                            Some(Err(error)) => {
                                session.display(format!("Plugin reload failed: {error}"));
                            }
                            None => {}
                        }
                    }
                }
            } else {
                let status = session.update_plugin_reload(&operation_id, Some(&outcome));
                let message = outcome.map(|outcome| super::reload_message(&outcome));
                let _ = reply.send((status, message));
            }
        });
        result.await.map_err(|_| SessionError::Closed)
    }

    /// Human routing shares the same operation and retry, never parses its text.
    pub(crate) async fn reload_plugins(self: &Arc<Self>) -> Result<String, String> {
        self.reload_operation(uuid::Uuid::new_v4().to_string(), true)
            .await
            .map_err(|error| error.message())?
            .1
    }

    /// Best effort: without a watcher, `/plugins reload` still works.
    pub(crate) fn watch_plugin_catalog(self: &Arc<Self>) {
        let agent_dir = self.runtime.config_store().agent_dir().to_path_buf();
        let catalog = agent_dir.join("plugins");
        if std::fs::create_dir_all(&catalog).is_err() {
            return;
        }
        let (notify_change, mut changes) = tokio::sync::mpsc::unbounded_channel();
        let relevant = catalog.clone();
        let change_owner = Arc::downgrade(self);
        let Ok(mut watcher) =
            notify::recommended_watcher(move |event: notify::Result<notify::Event>| {
                if let Ok(event) = event
                    && !event.kind.is_access()
                    && event.paths.iter().any(|path| {
                        path.starts_with(&relevant)
                            || path.file_name().is_some_and(|name| name == "settings.json")
                    })
                    && let Some(session) = change_owner.upgrade()
                    && let Ok(activity) = session.begin_command_activity()
                {
                    let _ = notify_change.send(activity);
                }
            })
        else {
            return;
        };
        if watcher.watch(&catalog, RecursiveMode::Recursive).is_err() {
            return;
        }
        // Settings files are replaced atomically, so watch their directories.
        let _ = watcher.watch(&agent_dir, RecursiveMode::NonRecursive);
        let project = self.cwd.join(".mimir");
        if project.is_dir() {
            let _ = watcher.watch(&project, RecursiveMode::NonRecursive);
        }
        *self
            .plugin_watch
            .lock()
            .expect("plugin watch mutex poisoned") = Some(watcher);
        let controller = Arc::downgrade(self);
        tokio::spawn(async move {
            // Startup already reported the current diagnostics.
            let mut shown = match controller.upgrade() {
                Some(session) => session
                    .reconcile_plugins()
                    .await
                    .map(|outcome| outcome.diagnostics)
                    .unwrap_or_default(),
                None => return,
            };
            while let Some(_activity) = changes.recv().await {
                tokio::time::sleep(DEBOUNCE).await;
                while changes.try_recv().is_ok() {}
                let Some(outcome) = reconcile_when_idle(&controller).await else {
                    return;
                };
                // Events caused by the reload itself are already applied.
                while changes.try_recv().is_ok() {}
                match outcome {
                    Ok(outcome) if outcome.changed > 0 || outcome.diagnostics != shown => {
                        if let Some(session) = controller.upgrade() {
                            session.display(super::reload_message(&outcome));
                        }
                        shown = outcome.diagnostics;
                    }
                    Ok(_) => {}
                    Err(error) => {
                        if let Some(session) = controller.upgrade() {
                            session.display(format!("Plugin reload failed: {error}"));
                        }
                    }
                }
            }
        });
    }
}

/// `None` once the session is gone.
async fn reconcile_when_idle(
    controller: &Weak<SessionController>,
) -> Option<Result<super::super::host::ReconcileOutcome, String>> {
    loop {
        let session = controller.upgrade()?;
        if session.is_retiring() {
            return None;
        }
        match session.reconcile_plugins().await {
            Err(error) if is_busy(&error) => {}
            outcome => return Some(outcome),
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
