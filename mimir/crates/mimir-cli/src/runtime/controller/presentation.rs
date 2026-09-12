use std::sync::Arc;

use super::{SessionController, SessionUpdate};
use crate::{llm::connection::Connection, runtime::SessionHost, session::SessionConfig};

/// Frontends render a snapshot without locking the executor across a frame.
/// Goal and tool state are handles to the running session, not copied runtimes.
#[derive(Clone)]
pub(crate) struct SessionPresentation {
    pub(crate) config: SessionConfig,
    pub(crate) mode: mimir_agent::SessionMode,
    pub(crate) connection: Option<Connection>,
    pub(crate) supports_thinking: bool,
    pub(crate) prompt_context: mimir_tools::prompt_context::PromptContextSnapshot,
    pub(crate) plugin_names: Vec<String>,
    pub(crate) runtime_state: Option<mimir_tools::ToolRuntimeState>,
    pub(crate) stream_kind: Option<crate::session::ActiveStreamKind>,
    pub(crate) stream_goal: Option<mimir_types::GoalId>,
    pub(crate) last_prompt: Option<String>,
    pub(crate) goal: Option<mimir_types::GoalContext>,
    pub(crate) goal_window: Option<mimir_agent::ExecutionWindow>,
}

impl SessionPresentation {
    pub(super) fn from_host(host: &SessionHost) -> Self {
        let session = host.session();
        Self {
            config: host.config().clone(),
            mode: host.mode,
            connection: host.connected_provider.clone(),
            supports_thinking: host.connected_model_supports_thinking,
            prompt_context: host.prompt_context_snapshot(),
            plugin_names: host.plugin_names(),
            runtime_state: session.agent().map(|agent| agent.user_request_state()),
            stream_kind: session.active_stream_kind(),
            stream_goal: session.active_stream_goal_id().cloned(),
            last_prompt: session.last_prompt().map(str::to_string),
            goal: session.goal_context(),
            goal_window: session.goal_window(),
        }
    }
}

impl SessionController {
    /// A child's durable public projection is accessible only through its parent.
    pub(crate) async fn child_projection(
        &self,
        child_id: &str,
    ) -> Result<mimir_memory::SessionProjectionSnapshot, String> {
        if self.is_retiring() || self.subagents().snapshot(child_id).is_none() {
            return Err("unknown child in this session".into());
        }
        let config = &self.presentation().config;
        let memory = mimir_memory::JsonlSessionStore::with_cwd(
            config.dir.join("subagents").join(&config.id),
            &config.cwd,
        );
        let target = memory
            .active_leaf_target(child_id)
            .await
            .map_err(|_| "child transcript is not available yet".to_string())?;
        memory
            .project_session(child_id, target)
            .await
            .map(|projection| projection.as_ref().clone())
            .map_err(|_| "child transcript is unavailable".to_string())
    }

    pub(crate) fn memory(&self) -> &mimir_memory::JsonlSessionStore {
        &self.memory
    }

    pub(crate) async fn attach_tui(&self) -> Result<mimir_plugin::TuiBrokerService, String> {
        self.host
            .lock()
            .await
            .as_mut()
            .ok_or("session is closed")?
            .attach_tui()
            .await
            .map_err(|error| error.to_string())
    }

    pub(crate) async fn detach_tui(&self) {
        if let Some(host) = self.host.lock().await.as_mut() {
            host.detach_tui().await;
        }
    }

    pub(crate) fn presentation(&self) -> Arc<SessionPresentation> {
        self.presentation
            .lock()
            .expect("session presentation mutex poisoned")
            .clone()
    }

    pub(super) fn publish_presentation(&self, host: &SessionHost) {
        let mut presentation = SessionPresentation::from_host(host);
        let configuration = self.configuration();
        presentation.mode = configuration.selected.mode;
        presentation.config = configuration.settings;
        presentation.config.thinking_effort = configuration.selected.reasoning;
        let presentation = Arc::new(presentation);
        *self
            .presentation
            .lock()
            .expect("session presentation mutex poisoned") = presentation.clone();
        self.publish_update(SessionUpdate::State);
    }

    pub(crate) fn is_busy(&self) -> bool {
        self.lifecycle
            .lock()
            .expect("session lifecycle mutex poisoned")
            .active_request
            .is_some()
    }
}

impl std::fmt::Debug for SessionPresentation {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("SessionPresentation")
            .field("session_id", &self.config.id)
            .field("stream_kind", &self.stream_kind)
            .finish_non_exhaustive()
    }
}
