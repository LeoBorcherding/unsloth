use std::sync::Arc;

use crate::app::events::{AppEvent, Event};
use cersei::tools::PermissionLevel;
use cersei::tools::permissions::{PermissionDecision, PermissionPolicy, PermissionRequest};
use tokio::sync::{mpsc, oneshot};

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
