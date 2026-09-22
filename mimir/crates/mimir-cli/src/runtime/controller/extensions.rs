//! Human management uses the same owners as execution. Saving never mutates a
//! pinned turn; Apply explicitly closes admission at the configuration boundary.
#[cfg(test)]
#[path = "extensions_tests.rs"]
mod tests;

use super::{SessionController, SessionUpdate};
use crate::extensions::ExtensionOutcome;
use crate::extensions::{
    ExtensionEntry, ExtensionInventory, ExtensionScope, ExtensionTab, ExtensionTarget,
    edit::{self, ExtensionEdit},
};

pub(super) struct ExtensionApplication<'a> {
    controller: &'a SessionController,
    _tools: tokio::sync::OwnedRwLockWriteGuard<()>,
    _mcp: tokio::sync::OwnedRwLockWriteGuard<()>,
}
impl Drop for ExtensionApplication<'_> {
    fn drop(&mut self) {
        self.controller
            .lifecycle
            .lock()
            .expect("session lifecycle mutex poisoned")
            .configuring = false;
    }
}

impl SessionController {
    pub(super) fn begin_extension_application(&self) -> Result<ExtensionApplication<'_>, String> {
        let mut lifecycle = self
            .lifecycle
            .lock()
            .expect("session lifecycle mutex poisoned");
        if lifecycle.check_config()? || lifecycle.configuring || self.follow_ups.has_pending() {
            return Err("extensions can only be applied while the session is idle".into());
        }
        let tools = self.tool_runtime.try_configuration_guard()?;
        let mcp = self.mcp.try_configuration_guard()?;
        lifecycle.configuring = true;
        Ok(ExtensionApplication {
            controller: self,
            _tools: tools,
            _mcp: mcp,
        })
    }

    /// No execution lease or configuration lock: this also works during a turn.
    pub(crate) async fn extension_inventory(&self) -> ExtensionInventory {
        use crate::{extensions::SkillSnapshot, runtime::PluginSelectionPlan};
        use mimir_plugin::{CatalogScan, Frontend, PluginLifetime};

        let trusted = self.configuration().settings.project_trusted;
        let store = self.runtime.config_store();
        let catalog = CatalogScan::scan(&store.agent_dir().join("plugins"));
        let session = PluginSelectionPlan::from_catalog(
            store,
            &self.cwd,
            trusted,
            Frontend::Tui,
            PluginLifetime::Session,
            &catalog,
        );
        let runtime = PluginSelectionPlan::from_catalog(
            store,
            &self.cwd,
            false,
            Frontend::Tui,
            PluginLifetime::Runtime,
            &catalog,
        );
        let mut plugins = Vec::new();
        let mut hooks = None;
        let mut skills = None;
        // Never wait behind a model/configuration operation just to open a view.
        if let Ok(host) = self.host.try_lock()
            && let Some(host) = host.as_ref()
        {
            plugins.push(host.plugin_snapshot(&session).await);
            skills = Some(SkillSnapshot {
                inventory: host.prompt_context_inventory(),
                applied: host.prompt_context_snapshot(),
                pending: host.pending_skill_names(),
            });
            hooks = Some(host.configured_hooks_snapshot());
        }
        let mut inventory = ExtensionInventory::default();
        if let Some(snapshot) = self.runtime.process_plugin_snapshot(&runtime).await {
            plugins.push(snapshot);
        } else {
            inventory.diagnostic(
                ExtensionTab::Plugins,
                "Runtime live state unavailable: startup or reconciliation in progress.".into(),
            );
        }
        inventory.hooks(store, &self.cwd, trusted, hooks.as_ref());
        inventory.skills(store, &self.cwd, trusted, skills.as_ref());
        inventory.plugins(&catalog, &session, &runtime, &plugins);
        inventory.mcp(store, &self.cwd, trusted, self.mcp.management_snapshot());
        inventory
    }

    pub(crate) fn extension_edit(
        &self,
        entry: &ExtensionEntry,
        scope: ExtensionScope,
    ) -> Result<ExtensionEdit, String> {
        let trusted = self.configuration().settings.project_trusted;
        ExtensionEdit::existing(
            &entry.target,
            selected_scope(scope, entry),
            self.runtime.config_store(),
            &self.cwd,
            trusted,
        )
    }

    pub(crate) fn extension_new(
        &self,
        tab: ExtensionTab,
        scope: ExtensionScope,
        import: bool,
    ) -> Result<ExtensionEdit, String> {
        let trusted = self.configuration().settings.project_trusted;
        if import && tab == ExtensionTab::Skills {
            ExtensionEdit::import_skill(scope, &self.cwd, trusted)
        } else {
            ExtensionEdit::new(tab, scope, self.runtime.config_store(), &self.cwd, trusted)
        }
    }

    pub(crate) async fn save_extension(
        &self,
        edit: ExtensionEdit,
        text: String,
    ) -> Result<ExtensionOutcome, String> {
        let _boundary = self.host_operation.lock().await;
        self.lifecycle
            .lock()
            .expect("session lifecycle mutex poisoned")
            .ensure_active()?;
        edit.save(
            &self.runtime,
            &self.cwd,
            self.configuration().settings.project_trusted,
            &text,
        )
        .await?;
        Ok(ExtensionOutcome::Saved { removed: false })
    }

    pub(crate) async fn toggle_extension(
        &self,
        entry: ExtensionEntry,
        scope: ExtensionScope,
    ) -> Result<ExtensionOutcome, String> {
        let _boundary = self.host_operation.lock().await;
        self.lifecycle
            .lock()
            .expect("session lifecycle mutex poisoned")
            .ensure_active()?;
        edit::set_enabled(
            &entry.target,
            selected_scope(scope, &entry),
            self.runtime.config_store(),
            &self.cwd,
            self.configuration().settings.project_trusted,
            !entry.enabled,
        )?;
        Ok(ExtensionOutcome::Saved { removed: false })
    }

    pub(crate) fn extension_removal(
        &self,
        entry: &ExtensionEntry,
        scope: ExtensionScope,
    ) -> Result<ExtensionEdit, String> {
        if let ExtensionTarget::Plugin { id, .. } = &entry.target {
            return self
                .runtime
                .plugin_engine()
                .map_err(|error| error.to_string())?
                .prepare_remove(id, &self.runtime.config_store().agent_dir().join("plugins"))
                .map(ExtensionEdit::RemovePlugin);
        }
        self.extension_edit(entry, scope)
    }

    pub(crate) async fn remove_extension(
        &self,
        edit: ExtensionEdit,
    ) -> Result<ExtensionOutcome, String> {
        let _boundary = self.host_operation.lock().await;
        self.lifecycle
            .lock()
            .expect("session lifecycle mutex poisoned")
            .ensure_active()?;
        if let ExtensionEdit::RemovePlugin(confirmation) = edit {
            self.runtime
                .plugin_engine()
                .map_err(|error| error.to_string())?
                .remove_confirmed(&confirmation)?;
        } else {
            edit.remove(self.configuration().settings.project_trusted, &self.cwd)?;
        }
        Ok(ExtensionOutcome::Saved { removed: true })
    }

    pub(crate) async fn reload_mcp(&self) -> Result<ExtensionOutcome, String> {
        let _boundary = self.host_operation.lock().await;
        let _admission = self.begin_extension_application()?;
        let _children = self.subagents().try_configuration_guard()?;
        let diagnostics = self.mcp.reload().await;
        self.refresh_capabilities();
        Ok(ExtensionOutcome::Applied { diagnostics })
    }

    pub(crate) async fn reconnect_mcp(
        &self,
        server: Option<&str>,
    ) -> Result<ExtensionOutcome, String> {
        let _boundary = self.host_operation.lock().await;
        let _admission = self.begin_extension_application()?;
        let _children = self.subagents().try_configuration_guard()?;
        let statuses = self
            .mcp
            .reconnect(server)
            .await
            .map_err(|_| "MCP reconnect failed; inspect server configuration".to_string())?;
        self.refresh_capabilities();
        Ok(ExtensionOutcome::Reconnected { servers: statuses })
    }

    pub(crate) async fn apply_extensions(&self) -> Result<ExtensionOutcome, String> {
        // Same order as plugin reload and process shutdown, never session first.
        let _plugins = self.runtime.begin_plugin_operation().await;
        let _boundary = self.host_operation.lock().await;
        let _admission = self.begin_extension_application()?;
        let _children = self.subagents().try_configuration_guard()?;
        let mut host = self.host.lock().await;
        let host = host.as_mut().ok_or("session is closed")?;
        let mut diagnostics = host.reload_configured_hooks().await?;
        diagnostics.extend(host.refresh_extension_skills());
        diagnostics.extend(
            self.runtime
                .reconcile_plugins_locked(host)
                .await
                .diagnostics,
        );
        diagnostics.extend(self.mcp.reload().await);
        self.refresh_capabilities();
        self.publish_presentation(host);
        self.publish_update(SessionUpdate::State);
        Ok(ExtensionOutcome::Applied { diagnostics })
    }
}

fn selected_scope(scope: ExtensionScope, entry: &ExtensionEntry) -> ExtensionScope {
    if scope == ExtensionScope::Effective {
        entry.scope
    } else {
        scope
    }
}
