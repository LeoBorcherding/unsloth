//! ACP attachment lifecycle and prompt admission.

mod delivery;

use super::{
    content::prompt_input,
    error::{internal, invalid_request},
    terminal::AcpTerminalRuntime,
};
use crate::runtime::controller::SessionController;
use agent_client_protocol::{
    Client, ConnectionTo,
    schema::v1::{
        PromptRequest, PromptResponse, SessionConfigOption, SessionId,
        SetSessionConfigOptionRequest, SetSessionConfigOptionResponse, StopReason,
    },
};
use std::sync::{Arc, Mutex};
use tokio_util::sync::CancellationToken;

pub(super) struct SessionClient {
    pub(super) controller: Arc<SessionController>,
    attachment: Mutex<Option<Arc<crate::runtime::session_registry::SessionAttachment>>>,
    delivery: tokio::sync::Mutex<delivery::Delivery>,
    interests: delivery::Interests,
    pub(super) observer_stop: CancellationToken,
    observer_done: Mutex<Option<tokio::sync::watch::Receiver<bool>>>,
    terminal: Option<AcpTerminalRuntime>,
    form: Option<Arc<super::elicitation::FormResponder>>,
    #[cfg(test)]
    projection_gate: Option<(CancellationToken, CancellationToken)>,
}

impl SessionClient {
    pub(super) fn new(
        attachment: Arc<crate::runtime::session_registry::SessionAttachment>,
        cwd: std::path::PathBuf,
        context_window: u64,
        terminal: Option<AcpTerminalRuntime>,
    ) -> Self {
        let form = attachment
            .controller
            .tool_extensions
            .get::<super::elicitation::FormResponder>();
        Self {
            controller: attachment.controller.clone(),
            attachment: Mutex::new(Some(attachment)),
            delivery: tokio::sync::Mutex::new(delivery::Delivery::new(cwd, context_window)),
            interests: Arc::new(Mutex::new(std::collections::HashMap::new())),
            observer_stop: CancellationToken::new(),
            observer_done: Mutex::new(None),
            terminal,
            form,
            #[cfg(test)]
            projection_gate: None,
        }
    }

    pub(super) async fn attach(
        self: &Arc<Self>,
        connection: &ConnectionTo<Client>,
        session_id: &SessionId,
        replay: bool,
    ) -> agent_client_protocol::Result<()> {
        delivery::attach(self, connection, session_id, replay).await
    }

    pub(super) fn config_options(&self) -> Vec<SessionConfigOption> {
        super::config::options(&self.controller.configuration())
    }

    pub(super) async fn set_config_option(
        &self,
        request: &SetSessionConfigOptionRequest,
    ) -> agent_client_protocol::Result<SetSessionConfigOptionResponse> {
        let change = super::config::change(request)?;
        let selected = self
            .controller
            .configure(change)
            .await
            .map_err(super::error::configuration)?;
        Ok(SetSessionConfigOptionResponse::new(super::config::options(
            &selected,
        )))
    }

    pub(super) fn acquire_prompt(
        self: &Arc<Self>,
        request: &PromptRequest,
    ) -> agent_client_protocol::Result<PromptLease> {
        let (cwd, images) = self.controller.input_context().map_err(invalid_request)?;
        let input = prompt_input(&cwd, &request.prompt, images)?;
        let lease = self
            .controller
            .prepare_frontend_input(input)
            .map_err(invalid_request)?;
        Ok(PromptLease {
            client: self.clone(),
            lease,
        })
    }

    pub(super) async fn close(
        &self,
        connection: &ConnectionTo<Client>,
        session_id: &SessionId,
    ) -> agent_client_protocol::Result<()> {
        let attachment = self
            .attachment
            .lock()
            .expect("ACP session attachment mutex poisoned")
            .clone();
        if let Some(attachment) = attachment {
            attachment.close().await.map_err(internal)?;
        } else {
            self.controller.retry_cleanup().await.map_err(internal)?;
        }
        // Retirement settles model and child work before the final projection.
        // Keep the observer and interests owned until publication succeeds, so a
        // timed-out or failed close can retry without losing the final updates.
        delivery::Delivery::drain_for_close(self, connection, session_id).await?;
        self.shutdown().await
    }

    pub(super) async fn shutdown(&self) -> agent_client_protocol::Result<()> {
        if let Some(form) = &self.form {
            form.detach();
        }
        let current_form = self
            .controller
            .tool_extensions
            .get::<super::elicitation::FormResponder>();
        let owns_form = match (&self.form, current_form) {
            (Some(owned), Some(current)) => Arc::ptr_eq(owned, &current),
            (None, None) => true,
            _ => false,
        };
        if owns_form {
            self.controller
                .tool_extensions
                .remove::<super::elicitation::FormResponder>();
            self.controller
                .tool_extensions
                .remove::<mimir_tools::ask_user::UserResponderHandle>();
            self.controller
                .tool_extensions
                .remove::<super::QuestionPolicy>();
        }
        self.observer_stop.cancel();
        self.interests
            .lock()
            .expect("ACP interests mutex poisoned")
            .clear();
        let observer = self
            .observer_done
            .lock()
            .expect("ACP observer mutex poisoned")
            .clone();
        if let Some(mut observer) = observer {
            let _ = observer.wait_for(|done| *done).await;
        }
        self.observer_done
            .lock()
            .expect("ACP observer mutex poisoned")
            .take();
        let attachment = self
            .attachment
            .lock()
            .expect("ACP session attachment mutex poisoned")
            .take();
        let result = if let Some(attachment) = attachment {
            // Capabilities belong to this attachment; a plugin may retain the conversation.
            self.controller
                .tool_extensions
                .remove::<mimir_tools::ShellProcessAdapterHandle>();
            self.controller
                .tool_extensions
                .remove::<AcpTerminalRuntime>();
            if !self.controller.is_retiring() {
                self.controller.refresh_capabilities();
                for warning in self
                    .controller
                    .mcp
                    .set_session_servers(Vec::new())
                    .await
                    .map_err(|_| internal("MCP cleanup failed; check MCP configuration and logs on the host running Mimir."))?
                {
                    eprintln!("ACP MCP detach warning: {warning}");
                }
            }
            attachment.release().await.map_err(internal)
        } else {
            self.controller.retry_cleanup().await.map_err(internal)
        };
        result?;
        if let Some(terminal) = &self.terminal {
            terminal.shutdown().await.map_err(internal)?;
        }
        Ok(())
    }
}

pub(super) struct PromptLease {
    client: Arc<SessionClient>,
    lease: crate::runtime::controller::FrontendRequest,
}

impl PromptLease {
    pub(super) fn cancellation_token(&self) -> tokio_util::sync::CancellationToken {
        self.lease.cancellation_token()
    }

    pub(super) async fn run(
        self,
        request: PromptRequest,
        connection: ConnectionTo<Client>,
    ) -> agent_client_protocol::Result<PromptResponse> {
        let command = self.lease.is_command();
        let interests = self.client.interests.clone();
        let submitted = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let observed_submission = submitted.clone();
        let lease = self.lease.observe_requests(Arc::new(move |id, completion| {
            observed_submission.store(true, std::sync::atomic::Ordering::Relaxed);
            interests
                .lock()
                .expect("ACP interests mutex poisoned")
                .insert(id, completion);
        }));
        let (sender, mut updates) = tokio::sync::mpsc::unbounded_channel();
        let mut owned = std::collections::HashSet::new();
        let run = lease.run(sender);
        tokio::pin!(run);
        let result = loop {
            tokio::select! {
                biased;
                Some(update) = updates.recv() => {
                    if command {
                        delivery::Delivery::command_update(
                            &self.client, &connection, &request.session_id, update, &mut owned
                        ).await?;
                    }
                }
                result = &mut run => {
                    while let Ok(update) = updates.try_recv() {
                        if command {
                            delivery::Delivery::command_update(
                                &self.client, &connection, &request.session_id, update, &mut owned
                            ).await?;
                        }
                    }
                    break result;
                }
            }
        };
        let reason = match result.as_ref().map(|completed| &completed.outcome) {
            Ok(Ok(outcome)) if outcome.stop_reason == mimir_types::StopReason::Cancelled => {
                "Cancelled by the client."
            }
            Ok(Ok(_)) => "Prompt ended before activity completed.",
            Err(_) | Ok(Err(_)) => "Prompt failed before activity completed.",
        };
        // Display/Handled have no model delivery obligation. They must not drain
        // another request's journal just to finish their own transient activity.
        if submitted.load(std::sync::atomic::Ordering::Relaxed) {
            delivery::Delivery::drain(&self.client, &connection, &request.session_id).await?;
        }
        self.client.delivery.lock().await.finish_command(
            &connection,
            &request.session_id,
            &owned,
            reason,
        )?;
        let completed = result.map_err(super::error::prompt)?;
        let outcome = completed.outcome.clone().map_err(super::error::prompt)?;
        if let Some(record) = outcome.interaction {
            Ok(interaction_required_response(&record))
        } else {
            Ok(PromptResponse::new(map_stop_reason(&outcome.stop_reason)?))
        }
    }
}

fn interaction_required_response(record: &mimir_types::GoalRecord) -> PromptResponse {
    let (kind, question) = crate::goal::interaction(record).unwrap_or(("goal-resume", None));
    let mut meta = serde_json::Map::new();
    meta.insert(
        "mimir".to_string(),
        serde_json::json!({
            "outcome": "interaction-required",
            "interaction": {
                "kind": kind,
                "question": question,
                "goalId": record.id.as_str(),
                "phase": crate::goal::phase_label(record.phase),
                "cause": crate::goal::cause_label(record.cause),
                "reason": record.reason,
                "workTurns": record.work_rounds_started,
                "timing": record.requested_duration.map_or_else(
                    || serde_json::json!({"kind": "unbounded"}),
                    |duration| serde_json::json!({
                        "kind": "bounded",
                        "requestedSeconds": duration.seconds()
                    }),
                ),
                "command": "/goal resume"
            }
        }),
    );
    PromptResponse::new(StopReason::EndTurn).meta(meta)
}

fn map_stop_reason(reason: &mimir_types::StopReason) -> agent_client_protocol::Result<StopReason> {
    match reason {
        mimir_types::StopReason::EndTurn | mimir_types::StopReason::StopSequence => {
            Ok(StopReason::EndTurn)
        }
        mimir_types::StopReason::MaxTokens => Ok(StopReason::MaxTokens),
        mimir_types::StopReason::ContentFilter => Ok(StopReason::Refusal),
        mimir_types::StopReason::Cancelled => Ok(StopReason::Cancelled),
        mimir_types::StopReason::Deadline => Ok(StopReason::MaxTurnRequests),
        mimir_types::StopReason::ToolUse | mimir_types::StopReason::Error => Err(internal(
            "Mimir ended in an impossible terminal tool/error state",
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mimir_agent::SessionMode;

    #[test]
    fn terminal_reasons_map_to_protocol_outcomes() {
        for (input, expected) in [
            (mimir_types::StopReason::EndTurn, StopReason::EndTurn),
            (mimir_types::StopReason::StopSequence, StopReason::EndTurn),
            (mimir_types::StopReason::MaxTokens, StopReason::MaxTokens),
            (mimir_types::StopReason::ContentFilter, StopReason::Refusal),
            (mimir_types::StopReason::Cancelled, StopReason::Cancelled),
            (
                mimir_types::StopReason::Deadline,
                StopReason::MaxTurnRequests,
            ),
        ] {
            assert_eq!(map_stop_reason(&input).expect("mapped reason"), expected);
        }
        assert!(map_stop_reason(&mimir_types::StopReason::ToolUse).is_err());
        assert!(map_stop_reason(&mimir_types::StopReason::Error).is_err());
    }

    #[test]
    fn config_persistence_batches_branch_state_and_selected_mode() {
        let effective = crate::runtime::config::EffectiveConfig {
            mode: SessionMode::Plan,
            provider: Some("provider-a".into()),
            model: Some("model-a".into()),
            reasoning: crate::session::ThinkingEffort::Low,
        };
        let entries = effective.persistence_entries();
        assert_eq!(entries.len(), 2);
        let mimir_memory::SessionAppendItem::BranchState(branch) = &entries[0] else {
            panic!("first config entry must be branch state");
        };
        assert_eq!(branch.provider, "provider-a");
        assert_eq!(branch.model, "model-a");
        assert_eq!(branch.reasoning.as_deref(), Some("low"));
        let mimir_memory::SessionAppendItem::SelectedMode(selected) = &entries[1] else {
            panic!("second config entry must be selected mode");
        };
        assert_eq!(selected.mode(), mimir_agent::turn_mode::TurnMode::Plan);
        assert_eq!(
            selected.origin(),
            mimir_agent::turn_mode::ModeSelectionOrigin::Requested
        );
    }

    #[test]
    fn interaction_metadata_exposes_semantic_goal_details_without_revision() {
        let response = interaction_required_response(&mimir_types::GoalRecord {
            id: mimir_types::GoalId::new("goal-acp-detail"),
            revision: 12,
            objective: "Inspect adapters".to_string(),
            phase: mimir_types::GoalPhase::Paused,
            cause: mimir_types::GoalCause::TimeLimit,
            reason: Some("Time expired".to_string()),
            check_feedback: None,
            work_rounds_started: 4,
            proposal: None,
            completion: None,
            requested_duration: mimir_types::GoalDuration::from_seconds(900),
        });
        let value = serde_json::to_value(response).expect("ACP response should serialize");
        let interaction = &value["_meta"]["mimir"]["interaction"];

        assert_eq!(interaction["phase"], "Paused");
        assert_eq!(interaction["cause"], "Time limit reached");
        assert_eq!(interaction["reason"], "Time expired");
        assert_eq!(interaction["workTurns"], 4);
        assert_eq!(interaction["timing"]["kind"], "bounded");
        assert_eq!(interaction["timing"]["requestedSeconds"], 900);
        assert!(value.get("revision").is_none());
    }
}
