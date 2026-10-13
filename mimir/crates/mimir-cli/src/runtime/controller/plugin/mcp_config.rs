//! Native MCP settings access. No execution/configuration lease, runtime apply,
//! or session ownership is acquired by a persistent edit.
use super::{super::SessionController, api};
use crate::mcp::{McpEdit, McpManagementSource, inventory};
use std::sync::{Arc, Mutex, Weak};

fn trusted(controller: &SessionController) -> bool {
    controller.configuration().settings.project_trusted
}
fn load(controller: &SessionController) -> inventory::McpConfigInventory {
    inventory::load(
        controller.runtime.config_store().agent_dir(),
        &controller.cwd,
        trusted(controller),
    )
}
fn source(controller: &SessionController, index: usize) -> String {
    // Slot identity is native and session-bound, not a supplied filesystem path.
    format!("mcp-{}-{index}", controller.session_id)
}
fn state(state: inventory::McpConfigState) -> api::McpConfigState {
    use inventory::McpConfigState as Native;
    match state {
        Native::Enabled => api::McpConfigState::Enabled,
        Native::Disabled => api::McpConfigState::Disabled,
        Native::Tombstoned => api::McpConfigState::Tombstoned,
        Native::Invalid => api::McpConfigState::Invalid,
        Native::TrustBlocked => api::McpConfigState::TrustBlocked,
        Native::LimitExceeded => api::McpConfigState::LimitExceeded,
    }
}
fn diagnostics(messages: &[String], safe: &str) -> Vec<String> {
    if messages.is_empty() {
        Vec::new()
    } else {
        vec![safe.into()]
    }
}

pub(in crate::runtime::controller) fn inventory(
    controller: &SessionController,
) -> api::McpInventory {
    let inventory = load(controller);
    let mut result = api::McpInventory {
        saved_revision: controller.mcp.desired_revision(&inventory),
        applied_revision: None, configured_tools: 0,
        documents: inventory.documents.iter().enumerate().map(|(index, doc)| api::McpDocument {
            source: source(controller, index),
            scope: match doc.scope {
                inventory::McpConfigScope::Global => api::McpScope::Global,
                inventory::McpConfigScope::Workspace => api::McpScope::Workspace,
            },
            label: match doc.path.file_name().and_then(|name| name.to_str()) {
                Some(".mcp.json") => "Project .mcp.json",
                _ if doc.scope == inventory::McpConfigScope::Workspace => "Project .mimir/mcp.json",
                _ if doc.path.parent() == Some(controller.runtime.config_store().agent_dir()) => "Mimir user MCP configuration",
                _ => "User .config/mcp/mcp.json",
            }.into(),
            trusted: doc.trusted, writable: doc.trusted, exists: doc.exists,
            diagnostics: diagnostics(&doc.diagnostics, "MCP document could not be read or is malformed; check its syntax and host permissions (details redacted)"),
        }).collect(),
        entries: inventory.entries.iter().enumerate().map(|(index, entry)| api::McpConfigEntry {
            source: source(controller, entry.document), name: entry.name.clone(), state: state(entry.state),
            contributes: inventory.contributes(index), definition_json: entry.redacted_definition().to_string(),
            diagnostics: diagnostics(&entry.diagnostics, "MCP definition is unavailable; check transport fields, limits, environment references and project trust (values redacted)"),
        }).collect(),
        effective: inventory.effective.iter().map(|(name, effective)| api::McpEffective {
            name: name.clone(), source: source(controller, inventory.entries[effective.entry].document), state: state(effective.state),
            transport: effective.transport.map(str::to_string),
            field_origins: effective.field_origins.iter().map(|(field, origin)| api::McpFieldOrigin {
                field: field.clone(), source: source(controller, inventory.entries[*origin].document),
            }).collect(),
        }).collect(),
        live: Vec::new(), live_available: false, diagnostics: Vec::new(),
    };
    match controller.mcp.management_snapshot_for(Some(&inventory)) {
        Ok(live) => {
            result.live_available = true;
            result.saved_revision = live.saved_revision;
            result.applied_revision = live.applied_revision;
            if live.cleanup_pending {
                result.diagnostics.push("Previous configured MCP cleanup is pending; its native session owner is retained. Retry apply or explicitly close the conversation to await cleanup".into());
            }
            result.configured_tools = live.servers.iter()
                .filter(|row| row.source == McpManagementSource::Configured)
                .filter_map(|row| row.live.as_ref())
                .filter(|status| status.state == crate::mcp::McpConnectionState::Connected)
                .filter_map(|status| status.tool_count.and_then(|n| u32::try_from(n).ok()))
                .fold(0, u32::saturating_add);
            result.live = live.servers.into_iter().map(|row| api::McpLive {
                name: row.name, ownership: match row.source {
                    McpManagementSource::Configured => api::McpOwnership::Configured,
                    McpManagementSource::Session => api::McpOwnership::Session,
                    McpManagementSource::Attachment => api::McpOwnership::Attachment,
                },
                status: row.live.map(|status| api::McpLiveStatus {
                    connected: matches!(status.state, crate::mcp::McpConnectionState::Connected),
                    tools: status.tool_count.and_then(|count| u32::try_from(count).ok()),
                    error: status.error.map(|_| "MCP connection failed (transport details redacted)".into()),
                }),
                pending_apply: row.pending_apply,
                diagnostics: diagnostics(&row.diagnostics, "Configured MCP name conflicts with a read-only server or is unavailable; runtime ownership is unchanged (details redacted)"),
            }).collect();
        }
        Err(_) => result.diagnostics.push("MCP live configuration is changing; applied status is unavailable. Refresh the inventory".into()),
    }
    result
}

// The revision token references this exact retained native McpEdit. It is not
// synthesized from a separate inventory/read and does not expose secret hashes.
struct EditState {
    edit: McpEdit,
    revision: String,
}
struct Edit {
    controller: Weak<SessionController>,
    source: String,
    name: String,
    state: Mutex<EditState>,
}
impl Edit {
    fn controller(&self) -> Result<Arc<SessionController>, api::McpError> {
        let controller = self.controller.upgrade().ok_or(api::McpError::Closed)?;
        controller
            .lifecycle
            .lock()
            .expect("session lifecycle mutex poisoned")
            .ensure_active()
            .map_err(|_| api::McpError::Closed)?;
        Ok(controller)
    }
    fn draft(&self, state: &EditState) -> api::McpDraft {
        api::McpDraft {
            source: self.source.clone(),
            name: self.name.clone(),
            revision: state.revision.clone(),
            configured_state: state.edit.configured_state().map(self::state),
        }
    }
}
impl api::PluginMcpEdit for Edit {
    fn read(&self) -> Result<(api::McpDraft, String), api::McpError> {
        self.controller()?;
        let state = self.state.lock().expect("MCP edit mutex poisoned");
        Ok((self.draft(&state), state.edit.json()))
    }
    fn save(
        &self,
        revision: &str,
        json: &str,
    ) -> Result<(api::McpDraft, String, api::McpInventory), api::McpError> {
        let controller = self.controller()?;
        // Persistent saves are native activity, including rejected or inter-poll
        // attempts. Retain admission through persistence and its acknowledgment;
        // the non-owning edit itself must not pin retirement between commands.
        let _activity = controller
            .begin_command_activity()
            .map_err(|_| api::McpError::Closed)?;
        let mut state = self.state.lock().expect("MCP edit mutex poisoned");
        if revision != state.revision {
            return Err(api::McpError::Conflict(
                "MCP edit revision changed; compare the latest definition before retrying".into(),
            ));
        }
        // Order persistence against session retirement. No idle/execution gate:
        // active requests keep running; a retired incarnation cannot save.
        let lifecycle = controller
            .lifecycle
            .lock()
            .expect("session lifecycle mutex poisoned");
        lifecycle
            .ensure_active()
            .map_err(|_| api::McpError::Closed)?;
        // Native save keeps unrelated fields, validates inheritance, and checks
        // exact on-disk bytes. Do not re-read/rebase before writing.
        let saved = state.edit.save(json, trusted(&controller)).map_err(error)?;
        state.edit = saved;
        state.revision = uuid::Uuid::new_v4().to_string();
        drop(lifecycle);
        // Inventory cannot turn a completed persistence operation into a failure.
        Ok((
            self.draft(&state),
            state.edit.json(),
            inventory(&controller),
        ))
    }
}

pub(super) fn begin(
    controller: &Arc<SessionController>,
    target: &str,
    name: &str,
) -> Result<Arc<dyn api::PluginMcpEdit>, api::McpError> {
    let inventory = load(controller);
    let index = inventory
        .documents
        .iter()
        .enumerate()
        .find_map(|(index, _)| (source(controller, index) == target).then_some(index))
        .ok_or_else(|| {
            api::McpError::NotFound(
                "MCP source is not in this conversation's native inventory; refresh it".into(),
            )
        })?;
    let edit = inventory
        .edit_at(index, name, trusted(controller))
        .map_err(error)?;
    edit.editor_json().map_err(error)?;
    Ok(Arc::new(Edit {
        controller: Arc::downgrade(controller),
        source: target.into(),
        name: name.into(),
        state: Mutex::new(EditState {
            edit,
            revision: uuid::Uuid::new_v4().to_string(),
        }),
    }))
}

fn error(message: String) -> api::McpError {
    // McpEdit's error boundary already redacts raw validation/persistence values.
    if message == "MCP configuration changed; refresh before editing or saving" {
        api::McpError::Conflict(message)
    } else if message == "Permission denied for MCP configuration document"
        || message == "Workspace MCP configuration is read-only until the project is trusted"
    {
        api::McpError::Denied(message)
    } else if message
        == "MCP configuration is being saved by another process; retry after that writer finishes"
    {
        api::McpError::Busy(message)
    } else if message == "Could not access MCP configuration document (details redacted)" {
        api::McpError::Failed(message)
    } else {
        api::McpError::Invalid(message)
    }
}

#[cfg(test)]
mod tests;
