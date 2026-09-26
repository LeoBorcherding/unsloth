//! Manual compression uses the same context observations as an ordinary run.

use super::{SessionController, SessionUpdate};
use mimir_agent::{
    HistoryCompressionOutcome, ObservationOwner,
    events::{ContextEvent, SessionEvent},
};
use std::sync::Arc;
use tokio_util::sync::CancellationToken;

impl SessionController {
    pub(super) async fn compress_history(
        &self,
        token: &CancellationToken,
    ) -> Result<HistoryCompressionOutcome, String> {
        let agent = {
            let locked = self.host.lock().await;
            let host = locked.as_ref().ok_or("session is closed")?;
            if host.session().active_stream_kind().is_some() {
                return Err("an agent stream is already active".into());
            }
            host.session().agent().ok_or("no agent is connected")?
        };
        let updates = self.updates.clone();
        let request_id = self
            .lifecycle
            .lock()
            .expect("session lifecycle mutex poisoned")
            .active_request
            .clone();
        let registration = agent.observation_broker().observe_matching(
            ObservationOwner::native("manual-compression"),
            |source, event| {
                source.parent_agent_id.is_none()
                    && matches!(
                        event,
                        SessionEvent::Context(
                            ContextEvent::Checkpoint(_) | ContextEvent::Projection { .. }
                        )
                    )
            },
            move |observation| {
                let _ = updates.send((
                    request_id.clone(),
                    SessionUpdate::Event {
                        event: Arc::new(observation.event),
                        kind: crate::session::ActiveStreamKind::AgentTurn,
                        plan: None,
                    },
                ));
                std::future::ready(Ok(()))
            },
        );
        let result = agent
            .compress_history(token)
            .await
            .map_err(|error| error.to_string());
        registration.retire().await;
        // Applied checkpoints already emitted a public lifecycle and real usage.
        // Skipped requests still need a useful answer, not a silent end_turn.
        if !token.is_cancelled()
            && let Ok(outcome) = &result
        {
            let message = match outcome {
                HistoryCompressionOutcome::Applied { .. } => None,
                HistoryCompressionOutcome::NoCompletedHistory => {
                    Some("There is no completed history to compress.")
                }
                HistoryCompressionOutcome::TimeUnavailable => {
                    Some("Not enough execution time remains to compress context.")
                }
                HistoryCompressionOutcome::SessionChanged => {
                    Some("Session changed while compressing context.")
                }
            };
            if let Some(message) = message {
                self.display_response(message).await?;
            }
        }
        result
    }
}
