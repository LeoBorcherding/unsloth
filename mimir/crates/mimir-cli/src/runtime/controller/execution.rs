//! Native next-request commitment. Admission/queue payloads contain no model snapshot.
#[cfg(test)]
mod tests;
use super::SessionController;
use crate::runtime::config::{ConfigurationError, SessionConfiguration};
use mimir_agent::SessionMode;
use tokio_util::sync::CancellationToken;

/// Holds selection serialization through native start. Future host-local preparation
/// and protection belongs here, after exact configuration resolution and before
/// start, not in frontend prompt payloads or a competing scheduler. Any preparation
/// must fail without fallback and retain its protection through request settlement.
pub(super) struct ExecutionBoundary<'a> {
    pub(super) configuration: SessionConfiguration,
    _admission: crate::runtime::activity::OperationGuard<'a>,
}

impl SessionController {
    /// Sole native model execution boundary, shared by direct and dequeued requests.
    /// A configure call linearizes either before this boundary (this request) or
    /// after native start (the next request). Command dispatch happens before it.
    pub(super) async fn prepare_execution(
        &self,
        token: &CancellationToken,
        command_mode: Option<SessionMode>,
    ) -> Result<ExecutionBoundary<'_>, ConfigurationError> {
        let admission = self.host_operation.lock().await;
        if let Some(reason) = self.configuration().unavailable {
            return Err(ConfigurationError::InvalidSelection(reason));
        }
        let configuration = self
            .resolve_execution_configuration(token, command_mode)
            .await?;
        Ok(ExecutionBoundary {
            configuration,
            _admission: admission,
        })
    }

    /// Pure commands still observe native settings/capability reloads. This is
    /// configuration synchronization, never local-model preparation or start.
    pub(super) async fn refresh_command_configuration(
        &self,
        token: &CancellationToken,
    ) -> Result<(), ConfigurationError> {
        let _admission = self.host_operation.lock().await;
        if self.configuration().unavailable.is_some() {
            // Inspection/commands remain available without recovering a model.
            return Ok(());
        }
        let settings_changed = {
            let pending = self
                .config_pending
                .lock()
                .expect("Session pending config mutex poisoned");
            let current = self.config.lock().expect("Session config mutex poisoned");
            pending
                .as_ref()
                .is_some_and(|next| next.settings != current.settings)
        };
        if settings_changed
            || self
                .capabilities_dirty
                .load(std::sync::atomic::Ordering::Acquire)
        {
            self.resolve_execution_configuration(token, None).await?;
        }
        Ok(())
    }

    // Caller owns host_operation. Only prepare_execution exposes a boundary
    // through native start; refreshing pure commands cannot commit running state.
    async fn resolve_execution_configuration(
        &self,
        token: &CancellationToken,
        command_mode: Option<SessionMode>,
    ) -> Result<SessionConfiguration, ConfigurationError> {
        self.ensure_rebuild_allowed(Some(token))
            .map_err(ConfigurationError::InvalidState)?;
        let pending = self
            .config_pending
            .lock()
            .expect("Session pending config mutex poisoned")
            .clone();
        let execution_stale = self.execution_models_are_stale().await;
        let refresh = self
            .capabilities_dirty
            .swap(false, std::sync::atomic::Ordering::AcqRel)
            || execution_stale;
        let mut selected = pending.clone().unwrap_or_else(|| self.configuration());
        let mode_changed = command_mode.is_some_and(|mode| mode != selected.selected.mode);
        if let Some(mode) = command_mode {
            selected.selected.mode = mode;
        }
        if pending.is_some() || refresh || mode_changed {
            // Busy configure already persisted its choice. Only a command's newly
            // imposed mode needs persistence; never write a model snapshot at enqueue.
            if let Err(error) = self
                .update_host(&selected, mode_changed, Some(token), refresh)
                .await
            {
                if refresh {
                    self.refresh_capabilities();
                }
                if matches!(&error, ConfigurationError::Setup(_)) {
                    selected.unavailable = Some(
                        "Selected model cannot be configured. Retry it or select a replacement."
                            .into(),
                    );
                    *self
                        .config_pending
                        .lock()
                        .expect("session pending config mutex poisoned") = Some(selected);
                    self.publish_update(super::SessionUpdate::State);
                }
                return Err(error);
            }
            *self
                .config_pending
                .lock()
                .expect("Session pending config mutex poisoned") = None;
        }
        Ok(self.configuration())
    }
}
