use std::sync::Arc;

use color_eyre::eyre::{Result, eyre};

use crate::agent;
use crate::llm::connection::Connection;
use crate::state::{CodebaseOverlay, Overlay};

use super::App;

impl App {
    pub(super) fn open_codebase_settings(&mut self) {
        self.sync_codebase_overlay();
        self.state.view.overlay = Overlay::Codebase(Box::new(CodebaseOverlay::new(
            self.session_config.codebase.clone(),
            self.codebase_status.clone(),
        )));
        self.state.set_status("Codebase");
    }

    pub(super) async fn toggle_codebase_mode(&mut self) {
        self.session_config.codebase.enabled = !self.session_config.codebase.enabled;
        self.codebase_status =
            crate::codebase::prepare(&self.session_config.codebase, &self.session_config.cwd).await;
        if let Err(error) = self.rebuild_connected_agent().await {
            if self.codebase_status.error.is_none() {
                self.codebase_status.error = Some(error.to_string());
            }
            self.state.set_status("Codebase error");
        } else if self.session_config.codebase.enabled {
            self.state.set_status("Codebase Mode");
        } else {
            self.state.set_status("Codebase Mode off");
        }
        self.sync_codebase_overlay();
    }

    pub(super) async fn toggle_codebase_auto_index(&mut self) {
        self.session_config.codebase.auto_index = !self.session_config.codebase.auto_index;
        self.codebase_status =
            crate::codebase::prepare(&self.session_config.codebase, &self.session_config.cwd).await;
        if self.session_config.codebase.enabled {
            self.state.set_status("Codebase");
        }
        self.sync_codebase_overlay();
    }

    pub(super) async fn build_agent_for_connection(
        &mut self,
        connection: &Connection,
    ) -> Result<cersei::Agent> {
        let codebase_mcp_manager = self.prepare_codebase_mode().await?;
        agent::build_agent(connection, &self.session_config, codebase_mcp_manager).await
    }

    pub(super) async fn rebuild_connected_agent(&mut self) -> Result<()> {
        let Some(provider) = self.connected_provider.clone() else {
            return Ok(());
        };

        let agent = self.build_agent_for_connection(&provider).await?;
        self.session.attach_agent(Arc::new(agent));
        self.sync_agent_mode();
        Ok(())
    }

    pub(super) async fn prepare_codebase_mode(
        &mut self,
    ) -> Result<Option<Arc<cersei::mcp::McpManager>>> {
        self.codebase_status =
            crate::codebase::prepare(&self.session_config.codebase, &self.session_config.cwd).await;
        if !self.session_config.codebase.enabled {
            return Ok(None);
        }
        if let Some(error) = &self.codebase_status.error {
            return Err(eyre!(error.clone()));
        }

        match crate::codebase::connect_sidecar().await {
            Ok(manager) => {
                self.codebase_status.sidecar = "connected".into();
                Ok(Some(manager))
            }
            Err(error) => {
                self.codebase_status.sidecar = "error".into();
                self.codebase_status.error = Some(error.to_string());
                Err(error)
            }
        }
    }

    fn sync_codebase_overlay(&mut self) {
        if let Overlay::Codebase(overlay) = &mut self.state.view.overlay {
            overlay.settings = self.session_config.codebase.clone();
            overlay.status = self.codebase_status.clone();
        }
    }
}
