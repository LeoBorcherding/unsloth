use mimir_agent::FinishedTool;

use mimir_types::{Message, TOOL_RESULT_MODEL_GUIDANCE_KEY};
use serde_json::json;

use crate::state::{DirectShellMessageDetails, shell_transcript_output};

use super::events::{AppEvent, Event};
use super::{App, PendingShellCommand};

impl App {
    #[expect(
        clippy::too_many_lines,
        reason = "shell startup keeps UI task ownership and terminal cleanup together"
    )]
    #[expect(
        clippy::similar_names,
        reason = "these names distinguish established domain concepts whose spelling is naturally similar"
    )]
    pub(super) fn run_user_shell(&mut self, command: &str) {
        let command = command.trim();
        self.state.exit_shell_mode();
        self.sync_agent_mode();
        if command.is_empty() {
            self.state.set_status("Ready");
            return;
        }

        if !self.host.session.has_agent() {
            self.state.push_shell_transcript(
                command,
                "No agent is connected yet. Type / and choose /model.",
                true,
                None,
            );
            self.state.set_status("No agent attached");
            return;
        }

        let request_id = self.next_background_request_id();
        let command = command.to_string();

        let agent = match self.host.session.begin_tool_operation(request_id) {
            Ok(agent) => agent,
            Err(error) => {
                self.state
                    .push_shell_transcript(&command, error.to_string(), true, None);
                self.state.set_status("Shell failed");
                return;
            }
        };
        self.pending_shell_command = Some(PendingShellCommand {
            request_id,
            command: command.clone(),
        });

        self.state.transcript.begin_live_shell(&command);
        self.state.begin_stream();
        self.state.set_status("Running Shell");
        let sender = self.events.sender();
        let output_buffer = std::sync::Arc::new(std::sync::Mutex::new(
            super::events::ShellOutputBuffer::default(),
        ));
        let observer_buffer = std::sync::Arc::clone(&output_buffer);
        let observer_sender = sender.clone();
        let observed_finished = std::sync::Arc::new(std::sync::Mutex::new(None));
        let observer_finished = std::sync::Arc::clone(&observed_finished);

        let (finished_tx, finished_rx) = tokio::sync::oneshot::channel();
        let observer_finished_tx = std::sync::Arc::new(std::sync::Mutex::new(Some(finished_tx)));
        let registration = agent.observation_broker().observe_matching(
            mimir_agent::ObservationOwner::native(format!("direct-shell-{request_id}")),
            |_, event| match event {
                mimir_agent::events::SessionEvent::Tool(
                    mimir_agent::events::ToolEvent::OutputDelta(delta),
                ) => delta.tool_call_id.starts_with("user-"),
                mimir_agent::events::SessionEvent::Tool(
                    mimir_agent::events::ToolEvent::Finished(tool),
                ) => tool.id.starts_with("user-"),
                _ => false,
            },
            move |observation| {
                let buffer = std::sync::Arc::clone(&observer_buffer);
                let sender = observer_sender.clone();
                let finished = std::sync::Arc::clone(&observer_finished);

                let finished_tx = std::sync::Arc::clone(&observer_finished_tx);
                async move {
                    match observation.event {
                        mimir_agent::events::SessionEvent::Tool(
                            mimir_agent::events::ToolEvent::OutputDelta(delta),
                        ) => {
                            if buffer
                                .lock()
                                .unwrap_or_else(std::sync::PoisonError::into_inner)
                                .push(&delta.bytes)
                            {
                                let _ = sender.send(Event::App(AppEvent::ShellCommandOutput {
                                    request_id,
                                    buffer,
                                }));
                            }
                        }
                        mimir_agent::events::SessionEvent::Tool(
                            mimir_agent::events::ToolEvent::Finished(tool),
                        ) => {
                            *finished
                                .lock()
                                .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(tool);

                            if let Some(done) = finished_tx
                                .lock()
                                .unwrap_or_else(std::sync::PoisonError::into_inner)
                                .take()
                            {
                                let _ = done.send(());
                            }
                        }
                        _ => unreachable!("direct shell observer filter restricts events"),
                    }
                    Ok(())
                }
            },
        );
        tokio::spawn(async move {
            let execution = agent
                .execute_tool_once(
                    mimir_tools::tool_names::SHELL,
                    json!({ "command": command }),
                )
                .await
                .map_err(|error| error.to_string());
            if execution.is_ok() {
                let _ = finished_rx.await;
            }
            registration.retire().await;
            let result = match execution {
                Ok(_) => observed_finished
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .take()
                    .ok_or_else(|| "direct shell completion observation missing".to_string()),
                Err(error) => Err(error),
            };
            let release_message = result
                .as_ref()
                .ok()
                .map(|record| Message::user_with_details(String::new(), record.details.clone()));
            if sender
                .send(Event::App(AppEvent::ShellCommandFinished {
                    request_id,
                    result: Box::new(result),
                }))
                .is_err()
                && let Some(message) = release_message
            {
                agent
                    .release_unpersisted_artifacts(std::slice::from_ref(&message))
                    .await;
            }
        });
    }

    pub(super) async fn handle_shell_command_finished(
        &mut self,
        request_id: u64,
        result: Result<FinishedTool, String>,
    ) {
        let Some(pending) = self.pending_shell_command.take() else {
            release_shell_result_artifact(&self.host.session, &result).await;
            return;
        };
        if pending.request_id != request_id {
            release_shell_result_artifact(&self.host.session, &result).await;
            self.pending_shell_command = Some(pending);
            return;
        }
        if !self.host.session.finish_tool_operation(request_id) {
            release_shell_result_artifact(&self.host.session, &result).await;
            return;
        }
        let command = pending.command;
        let was_cancelling = self.state.view.is_cancelling_stream();

        match result {
            Ok(record) => {
                let duration_ms = u64::try_from(record.duration.as_millis()).unwrap_or(u64::MAX);
                let cancelled = was_cancelling || shell_record_was_cancelled(&record);
                let terminal_status = record
                    .details
                    .get(TOOL_RESULT_MODEL_GUIDANCE_KEY)
                    .and_then(serde_json::Value::as_str)
                    .map(ToString::to_string);
                let transcript_output =
                    shell_transcript_output(&record.result, terminal_status.as_deref());
                self.state.transcript.finish_live_shell(
                    &command,
                    transcript_output,
                    record.is_error,
                    Some(duration_ms),
                );
                let context = shell_context_message(
                    &command,
                    &record.model_result,
                    record.is_error,
                    cancelled,
                    terminal_status.as_deref(),
                );
                let mut final_status = if record.is_error {
                    if cancelled {
                        "Shell cancelled"
                    } else {
                        "Shell failed"
                    }
                } else {
                    "Shell completed"
                };
                let mut details = record.details;
                DirectShellMessageDetails::new(
                    &command,
                    record.is_error,
                    Some(duration_ms),
                    record.model_result,
                    terminal_status.as_deref(),
                )
                .write_to_details(&mut details);
                let message = Message::user_with_details(context, details);
                if let Err(error) = self.host.session.append_message(message).await {
                    self.state
                        .push_system(format!("Error adding Shell context: {error}"));
                    final_status = "Shell context failed";
                }
                self.state.view.finish_stream(final_status);
            }
            Err(error) => {
                let final_status =
                    if was_cancelling || error.to_ascii_lowercase().contains("cancel") {
                        "Shell cancelled"
                    } else {
                        "Shell failed"
                    };
                self.state
                    .transcript
                    .finish_live_shell(&command, error, true, None);
                self.state.view.finish_stream(final_status);
            }
        }
    }
}
async fn release_shell_result_artifact(
    session: &crate::session::MimirSession,
    result: &Result<FinishedTool, String>,
) {
    let Some(record) = result.as_ref().ok() else {
        return;
    };
    let message = Message::user_with_details(String::new(), record.details.clone());
    let _ = session
        .release_unpersisted_artifacts(std::slice::from_ref(&message))
        .await;
}

fn shell_record_was_cancelled(record: &FinishedTool) -> bool {
    record
        .result
        .to_ascii_lowercase()
        .contains("command cancelled")
}
fn shell_context_message(
    command: &str,
    output: &str,
    is_error: bool,
    cancelled: bool,
    terminal_status: Option<&str>,
) -> String {
    let status = if cancelled {
        "cancelled"
    } else if is_error {
        "failed"
    } else {
        "succeeded"
    };
    let output = output.trim_end();
    let terminal_status = terminal_status
        .filter(|status| !status.trim().is_empty())
        .map(|status| format!("\n\n<terminal_status>\n{status}\n</terminal_status>"))
        .unwrap_or_default();
    format!(
        "<user_shell_command status=\"{status}\">\ncommand: {command}\n\n{output}{terminal_status}\n</user_shell_command>"
    )
}
