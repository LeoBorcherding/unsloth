use std::sync::Arc;

use color_eyre::eyre::Result;

use crate::agent;
use crate::llm::connection::Connection;
use crate::observability::AgentTraceRecorder;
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
        #[cfg(not(test))]
        let save_result =
            crate::config::save_global_codebase_settings(&self.session_config.codebase);
        #[cfg(test)]
        let save_result: std::io::Result<()> = Ok(());
        self.codebase_status =
            crate::codebase::prepare(&self.session_config.codebase, &self.session_config.cwd).await;
        if let Err(error) = self.rebuild_connected_agent().await {
            if self.codebase_status.error.is_none() {
                self.codebase_status.error = Some(error.to_string());
            }
            self.state.set_status("Codebase error");
        } else if let Err(error) = save_result {
            self.state
                .set_status(format!("Codebase save error: {error}"));
        } else if self.session_config.codebase.enabled {
            self.state.set_status("Codebase Mode");
        } else {
            self.state.set_status("Codebase Mode off");
        }
        self.sync_codebase_overlay();
    }

    pub(super) async fn toggle_codebase_auto_index(&mut self) {
        self.session_config.codebase.auto_index = !self.session_config.codebase.auto_index;
        #[cfg(not(test))]
        let save_result =
            crate::config::save_global_codebase_settings(&self.session_config.codebase);
        #[cfg(test)]
        let save_result: std::io::Result<()> = Ok(());
        self.codebase_status =
            crate::codebase::prepare(&self.session_config.codebase, &self.session_config.cwd).await;
        if let Err(error) = save_result {
            self.state
                .set_status(format!("Codebase save error: {error}"));
        } else if self.session_config.codebase.enabled {
            self.state.set_status("Codebase");
        }
        self.sync_codebase_overlay();
    }

    pub(super) async fn build_agent_for_connection(
        &mut self,
        connection: &Connection,
    ) -> Result<cersei::Agent> {
        let codebase_mcp_manager = self.prepare_codebase_mode().await?;
        let trace_recorder = self.trace_recorder_for_current_session()?;
        agent::build_agent(
            connection,
            &self.session_config,
            codebase_mcp_manager,
            trace_recorder,
            Some(self.events.sender()),
        )
        .await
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
        let (status, manager) = crate::codebase::prepare_mcp_manager(
            &self.session_config.codebase,
            &self.session_config.cwd,
        )
        .await;
        self.codebase_status = status;
        manager
    }

    fn sync_codebase_overlay(&mut self) {
        if let Overlay::Codebase(overlay) = &mut self.state.view.overlay {
            overlay.settings = self.session_config.codebase.clone();
            overlay.status = self.codebase_status.clone();
        }
    }

    fn trace_recorder_for_current_session(&mut self) -> Result<Option<AgentTraceRecorder>> {
        if !self.session_config.trace.enabled {
            self.trace_recorder = None;
            return Ok(None);
        }

        let session_id = self.session_config.id.as_str();
        if self
            .trace_recorder
            .as_ref()
            .is_some_and(|recorder| recorder.session_id() != session_id)
        {
            self.trace_recorder = None;
        }

        if self.trace_recorder.is_none() {
            self.trace_recorder = AgentTraceRecorder::start(&self.session_config)?;
        }

        Ok(self.trace_recorder.clone())
    }
}
