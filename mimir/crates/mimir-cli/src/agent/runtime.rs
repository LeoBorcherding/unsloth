use std::sync::Arc;

use crate::app::events::{AppEvent, Event};
use crate::session::SessionConfig;
use cersei::tools::PermissionLevel;
use cersei::tools::permissions::{PermissionDecision, PermissionPolicy, PermissionRequest};
use tokio::sync::{mpsc, oneshot};

const MIMIR_RUNTIME_DEFAULT_TOOL_RESULT_BUDGET: usize = 50_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct MimirRuntimeOptions {
    pub(super) tool_result_budget: Option<usize>,
}

impl MimirRuntimeOptions {
    fn for_session(_session: &SessionConfig) -> Self {
        Self {
            tool_result_budget: None,
        }
    }

    pub(super) fn apply_to(self, mut builder: cersei::AgentBuilder) -> cersei::AgentBuilder {
        if let Some(tool_result_budget) = self.tool_result_budget {
            builder = builder.tool_result_budget(tool_result_budget);
        }
        builder
    }

    pub(super) fn effective_tool_result_budget(self) -> usize {
        self.tool_result_budget
            .unwrap_or(MIMIR_RUNTIME_DEFAULT_TOOL_RESULT_BUDGET)
    }

}

pub(super) fn mimir_runtime_options(session: &SessionConfig) -> MimirRuntimeOptions {
    MimirRuntimeOptions::for_session(session)
}

pub(super) fn mimir_permission_policy(
    events: Option<mpsc::UnboundedSender<Event>>,
) -> Arc<dyn PermissionPolicy> {
    Arc::new(MimirPermissionPolicy { events })
}

struct MimirPermissionPolicy {
    events: Option<mpsc::UnboundedSender<Event>>,
}

#[cersei::prelude::async_trait]
impl PermissionPolicy for MimirPermissionPolicy {
    async fn check(&self, request: &PermissionRequest) -> PermissionDecision {
        if matches!(
            request.permission_level,
            PermissionLevel::None | PermissionLevel::ReadOnly
        ) {
            return PermissionDecision::Allow;
        }

        let Some(events) = &self.events else {
            return PermissionDecision::Allow;
        };

        request_permission(events, request.clone()).await
    }
}

async fn request_permission(
    events: &mpsc::UnboundedSender<Event>,
    request: PermissionRequest,
) -> PermissionDecision {
    let (respond_to, response) = oneshot::channel();
    if events
        .send(Event::App(AppEvent::PermissionRequested {
            request: Box::new(request),
            respond_to,
        }))
        .is_err()
    {
        return PermissionDecision::Deny {
            reason: "Mimir permission UI is unavailable".to_string(),
        };
    }

    response.await.unwrap_or_else(|_| PermissionDecision::Deny {
        reason: "Mimir permission request was cancelled".to_string(),
    })
}
