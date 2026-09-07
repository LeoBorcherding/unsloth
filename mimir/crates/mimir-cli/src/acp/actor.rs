//! ACP presentation for a runtime-owned session controller.

use super::{
    content::{prompt_input, send_agent_text},
    error::{internal, invalid_params, invalid_request},
    events::EventTranslator,
    terminal::AcpTerminalRuntime,
};
use crate::runtime::controller::{PromptError, SessionController, SessionUpdate};
use agent_client_protocol::{
    Client, ConnectionTo,
    schema::v1::{
        PromptRequest, PromptResponse, SessionConfigOption, SessionId, SessionNotification,
        SetSessionConfigOptionRequest, SetSessionConfigOptionResponse, StopReason,
    },
};
use mimir_agent::{
    SessionMode,
    events::{RunEvent, SessionEvent, StreamEvent, ToolEvent},
};
use std::sync::{Arc, Mutex};

pub(super) struct SessionClient {
    pub(super) controller: Arc<SessionController>,
    attachment: Mutex<Option<Arc<crate::runtime::session_registry::SessionAttachment>>>,
    activity: Mutex<EventTranslator>,
    terminal: Option<AcpTerminalRuntime>,
}

impl SessionClient {
    pub(super) fn new(
        attachment: Arc<crate::runtime::session_registry::SessionAttachment>,
        cwd: std::path::PathBuf,
        context_window: u64,
        terminal: Option<AcpTerminalRuntime>,
    ) -> Self {
        Self {
            controller: attachment.controller.clone(),
            attachment: Mutex::new(Some(attachment)),
            activity: Mutex::new(EventTranslator::new(cwd, context_window)),
            terminal,
        }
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
            .map_err(invalid_request)?;
        Ok(SetSessionConfigOptionResponse::new(super::config::options(
            &selected,
        )))
    }

    pub(super) fn acquire_prompt(self: &Arc<Self>) -> agent_client_protocol::Result<PromptLease> {
        let lease = self.controller.acquire_prompt().map_err(invalid_request)?;
        Ok(PromptLease {
            client: self.clone(),
            lease,
        })
    }

    pub(super) async fn shutdown(&self) -> agent_client_protocol::Result<()> {
        let attachment = self
            .attachment
            .lock()
            .expect("ACP session attachment mutex poisoned")
            .take();
        let result = if let Some(attachment) = attachment {
            // These capabilities belong to this frontend attachment. The shared
            // conversation may remain live in a plugin after ACP closes it.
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
                    .map_err(internal)?
                {
                    eprintln!("ACP MCP detach warning: {warning}");
                }
            }
            attachment.release().await.map_err(internal)
        } else {
            self.controller.retry_cleanup().await.map_err(internal)
        };
        if let Some(terminal) = &self.terminal {
            terminal.shutdown().await;
        }
        result
    }

    async fn publish(
        &self,
        event: SessionUpdate,
        output: &mut PromptOutput,
        connection: &ConnectionTo<Client>,
        session_id: &SessionId,
    ) -> agent_client_protocol::Result<()> {
        match event {
            SessionUpdate::PlanChanged(_)
            | SessionUpdate::ShellFinished(_)
            | SessionUpdate::CompressionFinished(_)
            | SessionUpdate::FollowUpAccepted { .. }
            | SessionUpdate::State
            | SessionUpdate::Started(_)
            | SessionUpdate::Finished(_) => {}
            SessionUpdate::Display(message) => send_agent_text(connection, session_id, message)?,
            SessionUpdate::Goal(record) => send_agent_text(
                connection,
                session_id,
                record.as_ref().map_or_else(
                    || "No goal exists in this session.".to_string(),
                    crate::goal::render,
                ),
            )?,
            SessionUpdate::ContextWindow(size) => self
                .activity
                .lock()
                .expect("ACP activity mutex poisoned")
                .set_context_size(size),
            SessionUpdate::SubagentCompletion(completion) => {
                let updates = self
                    .activity
                    .lock()
                    .expect("ACP activity mutex poisoned")
                    .subagent_completion(&completion);
                for update in updates {
                    connection
                        .send_notification(SessionNotification::new(session_id.clone(), update))?;
                }
            }
            SessionUpdate::WorkersChanged | SessionUpdate::WorkerCompleted(_) => {
                let updates = self
                    .activity
                    .lock()
                    .expect("ACP activity mutex poisoned")
                    .sync_subagents(&self.controller.subagents());
                for update in updates {
                    connection
                        .send_notification(SessionNotification::new(session_id.clone(), update))?;
                }
            }
            SessionUpdate::Event {
                event,
                plan: _,
                kind: _,
            } => {
                output.observe(&event, connection, session_id)?;
                let updates = if matches!(
                    event.as_ref(),
                    SessionEvent::Stream(StreamEvent::TextDelta { .. })
                ) {
                    Vec::new()
                } else {
                    self.activity
                        .lock()
                        .expect("ACP activity mutex poisoned")
                        .translate(&event)
                };
                for update in updates {
                    connection
                        .send_notification(SessionNotification::new(session_id.clone(), update))?;
                }
                if let SessionEvent::Tool(ToolEvent::Finished(tool)) = event.as_ref()
                    && let Some(terminal) = &self.terminal
                {
                    let retained = tool
                        .details
                        .get("sessionId")
                        .is_some_and(|id| !id.is_null());
                    terminal.finish_tool(&tool.id, retained).await;
                }
            }
        }
        Ok(())
    }
}

pub(super) struct PromptLease {
    client: Arc<SessionClient>,
    lease: crate::runtime::controller::PromptLease,
}

impl PromptLease {
    pub(super) async fn run(
        self,
        request: PromptRequest,
        connection: ConnectionTo<Client>,
    ) -> agent_client_protocol::Result<PromptResponse> {
        let (cwd, images) = self
            .client
            .controller
            .input_context()
            .map_err(invalid_request)?;
        let input = prompt_input(&cwd, &request.prompt, images)?;
        let mut updates = self.client.controller.subscribe();
        let mut output = PromptOutput::default();
        let request_id = self.lease.id().to_string();
        let cancel = self.lease.cancellation_token();
        let run = self.lease.run(input);
        tokio::pin!(run);
        let result = loop {
            tokio::select! {
                biased;
                update = updates.recv() => {
                    match update {
                        Ok((id, update)) => {
                            if id.is_none_or(|id| id == request_id) {
                                self.client.publish(update, &mut output, &connection, &request.session_id).await?;
                            }
                        },
                        Err(error) => {
                            cancel.cancel();
                            let _ = run.await;
                            break Err(PromptError::Failed(format!("ACP session subscription ended: {error}")));
                        }
                    }
                },
                result = &mut run => {
                    while let Ok((id, update)) = updates.try_recv() {
                        if id.is_none_or(|id| id == request_id) {
                            self.client.publish(update, &mut output, &connection, &request.session_id).await?;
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
        let updates = self
            .client
            .activity
            .lock()
            .expect("ACP activity mutex poisoned")
            .finalize_active(reason);
        for update in updates {
            connection
                .send_notification(SessionNotification::new(request.session_id.clone(), update))?;
        }
        let map_error = |error| match error {
            PromptError::InvalidInput(message) => invalid_params(message),
            PromptError::InvalidState(message) => invalid_request(message),
            PromptError::Failed(message) => internal(message),
        };
        let completed = result.map_err(map_error)?;
        let outcome = completed.outcome.clone().map_err(map_error)?;
        if let Some(record) = outcome.interaction {
            Ok(interaction_required_response(&record))
        } else {
            Ok(PromptResponse::new(map_stop_reason(
                &outcome.stop_reason,
                SessionMode::Build,
            )?))
        }
    }
}

#[derive(Default)]
struct PromptOutput {
    attempt: String,
    streamed: String,
}
impl PromptOutput {
    fn observe(
        &mut self,
        event: &SessionEvent,
        connection: &ConnectionTo<Client>,
        session_id: &SessionId,
    ) -> agent_client_protocol::Result<()> {
        match event {
            SessionEvent::Stream(StreamEvent::TextDelta { text, .. }) => {
                self.attempt.push_str(text);
            }
            SessionEvent::Turn(mimir_agent::TurnEvent::ModelResponseStarted { .. })
            | SessionEvent::Run(RunEvent::ModelAttemptReset(_)) => self.attempt.clear(),
            SessionEvent::Turn(mimir_agent::TurnEvent::Completed { .. })
                if !self.attempt.is_empty() =>
            {
                send_agent_text(connection, session_id, &self.attempt)?;
                self.streamed.push_str(&self.attempt);
                self.attempt.clear();
            }
            SessionEvent::Run(RunEvent::Complete(output)) => {
                if (output.goal_completion.is_some() && !self.streamed.ends_with(output.text()))
                    || (self.streamed.is_empty() && !output.text().is_empty())
                {
                    send_agent_text(connection, session_id, output.text())?;
                }
                self.streamed.clear();
            }
            _ => {}
        }
        Ok(())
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

fn map_stop_reason(
    reason: &mimir_types::StopReason,
    mode: SessionMode,
) -> agent_client_protocol::Result<StopReason> {
    match reason {
        mimir_types::StopReason::EndTurn | mimir_types::StopReason::StopSequence => {
            Ok(StopReason::EndTurn)
        }
        mimir_types::StopReason::ToolUse if mode == SessionMode::Plan => Ok(StopReason::EndTurn),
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
            assert_eq!(
                map_stop_reason(&input, SessionMode::Build).expect("mapped reason"),
                expected
            );
        }
        assert_eq!(
            map_stop_reason(&mimir_types::StopReason::ToolUse, SessionMode::Plan)
                .expect("submitted Plan tool use is terminal success"),
            StopReason::EndTurn
        );
        assert!(map_stop_reason(&mimir_types::StopReason::ToolUse, SessionMode::Build).is_err());
        assert!(map_stop_reason(&mimir_types::StopReason::Error, SessionMode::Plan).is_err());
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
