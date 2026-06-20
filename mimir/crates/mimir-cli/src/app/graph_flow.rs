use std::sync::Arc;

use color_eyre::eyre::Result;

use crate::agent;
use crate::llm::connection::Connection;
use crate::observability::AgentTraceRecorder;
use crate::session::ToolProfile;
use crate::state::{GraphOverlay, Overlay};

use super::App;

impl App {
    pub(super) fn open_graph_settings(&mut self) {
        self.sync_graph_overlay();
        self.state.view.overlay = Overlay::Graph(Box::new(GraphOverlay::new(
            self.session_config.tool_profile,
            self.session_config.graph.clone(),
            self.graph_status.clone(),
        )));
        self.state.set_status("Graph");
    }

    pub(super) async fn toggle_graph_mode(&mut self) {
        self.session_config.tool_profile = if self.session_config.tool_profile.is_graph() {
            ToolProfile::Default
        } else {
            ToolProfile::Graph
        };
        let save_result = self
            .config_store
            .save_global_tool_profile(self.session_config.tool_profile);
        self.graph_status = crate::graph::prepare(
            self.session_config.tool_profile,
            &self.session_config.graph,
            &self.session_config.cwd,
        )
        .await;
        if let Err(error) = self.rebuild_connected_agent().await {
            if self.graph_status.error.is_none() {
                self.graph_status.error = Some(error.to_string());
            }
            self.state.set_status("Graph error");
        } else if let Err(error) = save_result {
            self.state.set_status(format!("Graph save error: {error}"));
        } else if self.session_config.tool_profile.is_graph() {
            self.state.set_status("Graph");
        } else {
            self.state.set_status("Graph off");
        }
        self.sync_graph_overlay();
    }

    pub(super) async fn toggle_graph_auto_index(&mut self) {
        self.session_config.graph.auto_index = !self.session_config.graph.auto_index;
        let save_result = self
            .config_store
            .save_global_graph_settings(&self.session_config.graph);
        self.graph_status = crate::graph::prepare(
            self.session_config.tool_profile,
            &self.session_config.graph,
            &self.session_config.cwd,
        )
        .await;
        if let Err(error) = save_result {
            self.state.set_status(format!("Graph save error: {error}"));
        } else if self.session_config.tool_profile.is_graph() {
            self.state.set_status("Graph");
        }
        self.sync_graph_overlay();
    }

    pub(super) async fn build_agent_for_connection(
        &mut self,
        connection: &Connection,
    ) -> Result<cersei::Agent> {
        let graph_mcp_manager = self.prepare_graph_mode().await?;
        let trace_recorder = self.trace_recorder_for_current_session()?;
        let mode = if self.state.is_plan_mode() {
            cersei::SessionMode::Plan
        } else {
            cersei::SessionMode::Build
        };
        agent::build_agent(
            connection,
            &self.session_config,
            mode,
            graph_mcp_manager,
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

    pub(super) async fn prepare_graph_mode(
        &mut self,
    ) -> Result<Option<Arc<cersei::mcp::McpManager>>> {
        let (status, manager) = crate::graph::prepare_mcp_manager(
            self.session_config.tool_profile,
            &self.session_config.graph,
            &self.session_config.cwd,
        )
        .await;
        self.graph_status = status;
        manager
    }

    fn sync_graph_overlay(&mut self) {
        if let Overlay::Graph(overlay) = &mut self.state.view.overlay {
            overlay.profile = self.session_config.tool_profile;
            overlay.settings = self.session_config.graph.clone();
            overlay.status = self.graph_status.clone();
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
