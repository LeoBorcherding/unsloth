//! Retained outcomes belong to the native session incarnation, not a reply waiter.
//! Configuration and connections remain owned by `McpRuntime`. No reload/restart fallback.
use super::{SessionController, plugin::mcp_config};
use mimir_plugin::session_control as api;
use std::{collections::VecDeque, sync::Arc};

#[derive(Default)]
pub(super) struct McpOperations {
    records: VecDeque<api::McpOperation>,
}

impl McpOperations {
    fn finish(
        &mut self,
        id: &str,
        succeeded: bool,
        evidence: api::McpInventory,
    ) -> api::McpOperation {
        let record = self
            .records
            .iter_mut()
            .find(|record| record.operation_id == id)
            .expect("running operation remains retained");
        record.status = if succeeded {
            api::McpOperationStatus::Completed
        } else {
            api::McpOperationStatus::Failed
        };
        record.error = (!succeeded).then(|| match record.kind {
            api::McpOperationKind::Apply => "MCP apply failed or only partially applied; inspect saved definitions, ownership conflicts and live connection status (details redacted)",
            api::McpOperationKind::Reconnect => "MCP reconnect failed; apply saved changes first, then reconnect an installed configured server. Check live connection status (details redacted)",
        }.into());
        record.applied_revision = evidence.applied_revision;
        record.live_available = evidence.live_available;
        record.configured_tools = evidence.configured_tools;
        record.clone()
    }
}

pub(super) fn validate_id(id: &str) -> Result<(), api::McpError> {
    if uuid::Uuid::parse_str(id).is_ok_and(|uuid| uuid.to_string() == id) {
        Ok(())
    } else {
        Err(api::McpError::Invalid(
            "MCP operation identity must be a canonical lowercase UUID".into(),
        ))
    }
}

impl SessionController {
    pub(super) fn mcp_operation(&self, id: &str) -> Option<api::McpOperation> {
        self.mcp_operations
            .lock()
            .expect("MCP operation mutex poisoned")
            .records
            .iter()
            .find(|record| record.operation_id == id)
            .cloned()
    }

    pub(super) async fn request_mcp_operation(
        self: &Arc<Self>,
        id: String,
        kind: api::McpOperationKind,
        name: Option<String>,
    ) -> Result<api::McpOperation, api::McpError> {
        validate_id(&id)?;
        if name
            .as_ref()
            .is_some_and(|name| name.trim().is_empty() || name.len() > 512)
            || kind == api::McpOperationKind::Apply && name.is_some()
        {
            return Err(api::McpError::Invalid(
                "Invalid MCP operation target".into(),
            ));
        }
        // The native task owns admission and the host-operation lock. Session
        // shutdown waits that same lock before retiring connections. Cancelling a
        // guest/transport waiter never drops partially applied lifecycle work.
        let controller = self.clone();
        let (sender, reply) = tokio::sync::oneshot::channel();
        tokio::spawn(async move {
            let result = controller.run_mcp_operation(id, kind, name).await;
            let _ = sender.send(result);
        });
        reply.await.map_err(|_| {
            api::McpError::Failed(
                "MCP outcome unavailable; inspect the exact operation before retrying".into(),
            )
        })?
    }

    async fn run_mcp_operation(
        &self,
        id: String,
        kind: api::McpOperationKind,
        name: Option<String>,
    ) -> Result<api::McpOperation, api::McpError> {
        // No await until safe-idle admission and the running record are published.
        // Concurrent duplicate IDs cannot start two executions.
        let before = mcp_config::inventory(self);
        let boundary;
        let keyed;
        let flush;
        let admission;
        let configuration;
        {
            let mut operations = self
                .mcp_operations
                .lock()
                .expect("MCP operation mutex poisoned");
            if let Some(record) = operations
                .records
                .iter()
                .find(|record| record.operation_id == id)
            {
                if record.kind != kind || record.name != name {
                    return Err(api::McpError::Conflict(
                        "MCP operation identity already belongs to a different command; inspect it"
                            .into(),
                    ));
                }
                return Ok(record.clone());
            }
            if self.is_retiring() {
                return Err(api::McpError::Closed);
            }
            boundary = self.host_operation.try_lock().map_err(|_| {
                api::McpError::Busy(
                    "Native configuration or cleanup is active; wait until it finishes".into(),
                )
            })?;
            keyed = self.keyed_admission.idle_guard().ok_or_else(|| {
                api::McpError::Busy("Request admission is pending; let it finish first".into())
            })?;
            flush = self.cancelled_flush.idle_guard().ok_or_else(|| {
                api::McpError::Busy("Cancelled request cleanup is pending; wait for cleanup".into())
            })?;
            if self
                .lifecycle
                .lock()
                .expect("session lifecycle mutex poisoned")
                .active_commands
                != 0
            {
                return Err(api::McpError::Busy(
                    "Native commands are active; wait for them to finish".into(),
                ));
            }
            admission = self
                .begin_extension_application()
                .map_err(api::McpError::Busy)?;
            configuration = self
                .mcp
                .try_management_guard()
                .map_err(api::McpError::Busy)?;
            if operations.records.len() == 16 {
                operations.records.pop_front();
            }
            operations.records.push_back(api::McpOperation {
                operation_id: id.clone(),
                session_id: self.session_id.clone(),
                kind,
                name: name.clone(),
                status: api::McpOperationStatus::Running,
                error: None,
                saved_revision: before.saved_revision,
                applied_revision: before.applied_revision,
                live_available: before.live_available,
                configured_tools: before.configured_tools,
            });
        }
        let context = self.tool_runtime.context(
            tokio_util::sync::CancellationToken::new(),
            mimir_tools::Extensions::default(),
        );
        let outcome = match kind {
            api::McpOperationKind::Apply => self.mcp.apply_configured(&context).await
                .and_then(|diagnostics| if diagnostics.is_empty() { Ok(()) } else { Err("MCP apply did not fully succeed; inspect invalid definitions, ownership conflicts, connection status and cleanup before retrying (details redacted)".into()) }),
            api::McpOperationKind::Reconnect => self.mcp.reconnect_configured(name.as_deref(), &context).await,
        };
        self.refresh_capabilities();
        drop(configuration);
        // Inspect the actual installed owners before reopening admission. Connection
        // failure can coexist with a matching installed definition revision.
        let evidence = mcp_config::inventory(self);
        let result = self
            .mcp_operations
            .lock()
            .expect("MCP operation mutex poisoned")
            .finish(&id, outcome.is_ok(), evidence);
        drop(admission);
        drop(flush);
        drop(keyed);
        drop(boundary);
        self.idle.notify_waiters();
        Ok(result)
    }
}

#[cfg(test)]
mod tests;
