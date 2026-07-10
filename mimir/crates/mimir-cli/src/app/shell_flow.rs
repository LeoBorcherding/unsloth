use cersei_agent::ToolCallRecord;

use cersei_types::text::truncate_end_with_marker;
use cersei_types::{Message, TOOL_RESULT_MODEL_GUIDANCE_KEY};
use serde_json::json;

use super::events::{AppEvent, Event};
use super::{App, PendingShellCommand};

impl App {
    pub(super) fn run_user_shell(&mut self, command: &str) {
        let command = command.trim();
        self.state.exit_shell_mode();
        self.sync_agent_mode();
        if command.is_empty() {
            self.state.set_status("Ready");
            return;
        }

        if !self.session.has_agent() {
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

        let agent = match self.session.begin_tool_operation(request_id) {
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
        self.state.begin_stream();
        self.state.set_status("Running Shell");
        let sender = self.events.sender();
        tokio::spawn(async move {
            let result = agent
                .execute_tool_once(
                    cersei_tools::tool_names::SHELL,
                    json!({
                        "command": command,
                    }),
                )
                .await
                .map_err(|error| error.to_string());
            let _ = sender.send(Event::App(AppEvent::ShellCommandFinished {
                request_id,
                result: Box::new(result),
            }));
        });
    }

    pub(super) async fn handle_shell_command_finished(
        &mut self,
        request_id: u64,
        result: Result<ToolCallRecord, String>,
    ) {
        let Some(pending) = self.pending_shell_command.take() else {
            return;
        };
        if pending.request_id != request_id {
            self.pending_shell_command = Some(pending);
            return;
        }
        if !self.session.finish_tool_operation(request_id) {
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
                    .and_then(serde_json::Value::as_str);
                let transcript_output = shell_transcript_output(&record.result, terminal_status);
                self.state.push_shell_transcript(
                    &command,
                    transcript_output,
                    record.is_error,
                    Some(duration_ms),
                );
                let context = shell_context_message(
                    &command,
                    &record.result,
                    record.is_error,
                    cancelled,
                    terminal_status,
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
                if let Err(error) = self.session.append_message(Message::user(context)).await {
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
                self.state.push_shell_transcript(command, error, true, None);
                self.state.view.finish_stream(final_status);
            }
        }
    }
}

fn shell_record_was_cancelled(record: &ToolCallRecord) -> bool {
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
    const MAX_OUTPUT_CHARS: usize = 8_000;
    let status = if cancelled {
        "cancelled"
    } else if is_error {
        "failed"
    } else {
        "succeeded"
    };
    let output =
        truncate_end_with_marker(output.trim_end(), MAX_OUTPUT_CHARS, "\n[output truncated]");
    let terminal_status = terminal_status
        .filter(|status| !status.trim().is_empty())
        .map(|status| format!("\n\n<terminal_status>\n{status}\n</terminal_status>"))
        .unwrap_or_default();
    format!(
        "<user_shell_command status=\"{status}\">\ncommand: {command}\n\n{output}{terminal_status}\n</user_shell_command>"
    )
}

fn shell_transcript_output(output: &str, terminal_status: Option<&str>) -> String {
    let Some(terminal_status) = terminal_status.filter(|status| !status.trim().is_empty()) else {
        return output.to_string();
    };
    if output.trim().is_empty() {
        terminal_status.to_string()
    } else {
        format!("{}\n\n{}", output.trim_end(), terminal_status)
    }
}
