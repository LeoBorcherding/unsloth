//! Session-owned configured command contributions and their awaited replacement.

use std::{path::PathBuf, sync::Mutex};

use futures::future::BoxFuture;
use mimir_agent::{AgentInterception, SessionObservationBroker};

use crate::{
    agent::command_interception::{self, CommandRegistrations},
    config::{ConfigStore, HookCatalog},
    session::SessionConfig,
};

use super::SessionHost;

/// Exact definitions accepted at the last completed installation. Disabled
/// definitions are retained here too; they contribute no process registrations.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct AppliedConfiguredHook {
    pub(crate) path: PathBuf,
    pub(crate) event: String,
    pub(crate) index: usize,
    pub(crate) definition: serde_json::Value,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ConfiguredHooksSnapshot {
    pub(crate) applied: Vec<AppliedConfiguredHook>,
    /// Applied definitions are being withdrawn, not a completed current policy.
    pub(crate) retiring: bool,
}

#[derive(Default)]
struct Registrations {
    active: Option<CommandRegistrations>,
    retiring: Option<BoxFuture<'static, ()>>,
}

#[derive(Default)]
pub(super) struct ConfiguredHooks {
    // Registrations and retirement futures are Send, not Sync. Shared host
    // inspection must remain Sync; mutation uses get_mut, never an async-held guard.
    registrations: Mutex<Registrations>,
    applied: Vec<AppliedConfiguredHook>,
}

impl ConfiguredHooks {
    pub(super) fn start(
        catalog: HookCatalog,
        interception: &AgentInterception,
        observations: &SessionObservationBroker,
        session: &SessionConfig,
    ) -> (Self, Vec<String>) {
        let mut hooks = Self::default();
        let warnings = hooks.install(catalog, interception, observations, session);
        (hooks, warnings)
    }

    fn install(
        &mut self,
        catalog: HookCatalog,
        interception: &AgentInterception,
        observations: &SessionObservationBroker,
        session: &SessionConfig,
    ) -> Vec<String> {
        let registrations = command_interception::register(
            catalog.processes(),
            interception,
            observations,
            &session.id,
            &session.cwd,
        );
        self.applied = catalog
            .entries
            .into_iter()
            .filter(|entry| entry.trusted && entry.error.is_none())
            .map(|entry| AppliedConfiguredHook {
                path: entry.path,
                event: entry.event,
                index: entry.index,
                definition: entry.definition,
            })
            .collect();
        self.registrations
            .get_mut()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .active = Some(registrations);
        catalog.warnings
    }

    async fn reload(
        &mut self,
        catalog: HookCatalog,
        interception: &AgentInterception,
        observations: &SessionObservationBroker,
        session: &SessionConfig,
    ) -> Result<Vec<String>, String> {
        // Unlike permissive startup, explicit replacement must not destroy a
        // working policy when any effective source cannot be validated.
        if catalog.invalid {
            return Err(catalog.warnings.join("\n"));
        }
        self.retire().await;
        Ok(self.install(catalog, interception, observations, session))
    }

    pub(super) async fn retire(&mut self) {
        let registrations = self
            .registrations
            .get_mut()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(active) = registrations.active.take() {
            registrations.retiring = Some(Box::pin(active.retire()));
        }
        if let Some(retiring) = registrations.retiring.as_mut() {
            // Keep the future in this owner if this await is cancelled. A later
            // reload or shutdown resumes draining these exact registrations.
            retiring.await;
            registrations.retiring = None;
        }
        self.applied.clear();
    }

    fn snapshot(&self) -> ConfiguredHooksSnapshot {
        ConfiguredHooksSnapshot {
            applied: self.applied.clone(),
            retiring: self
                .registrations
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .retiring
                .is_some(),
        }
    }
}

impl SessionHost {
    /// Caller owns the session mutation boundary and child admission guard.
    /// Validation precedes retirement; successful return proves old configured
    /// interception and observation calls have settled. No provider is required.
    pub(crate) async fn reload_configured_hooks(&mut self) -> Result<Vec<String>, String> {
        let store = ConfigStore::from_agent_dir(&self.session_config.agent_dir);
        let catalog = store.hook_catalog(
            &self.session_config.cwd,
            self.session_config.project_trusted,
        );
        self.configured_hooks
            .reload(
                catalog,
                &self.agent_interception,
                &self.observation_broker,
                &self.session_config,
            )
            .await
    }

    /// No execution lease or guest/process work is required for inspection.
    pub(crate) fn configured_hooks_snapshot(&self) -> ConfiguredHooksSnapshot {
        self.configured_hooks.snapshot()
    }
}

#[cfg(test)]
#[path = "configured_hooks_tests.rs"]
mod tests;
