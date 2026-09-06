use mimir_agent::FinishedTool;

use mimir_types::TOOL_RESULT_MODEL_GUIDANCE_KEY;

use crate::state::shell_transcript_output;

use super::{App, PendingShellCommand};

impl App {
    pub(super) fn run_user_shell(&mut self, command: &str) {
        let command = command.trim();
        self.state.exit_shell_mode();
        if command.is_empty() {
            self.state.set_status("Ready");
            return;
        }

        if self.session.runtime_state.is_none() {
            self.state.push_shell_transcript(
                command,
                "No agent is connected yet. Type / and choose /model.",
                true,
                None,
            );
            self.state.set_status("No agent attached");
            return;
        }

        let command = command.to_string();

        let lease = match self.controller().acquire_prompt() {
            Ok(lease) => lease,
            Err(error) => {
                self.state
                    .push_shell_transcript(&command, error, true, None);
                self.state.set_status("Shell failed");
                return;
            }
        };
        self.pending_shell_command = Some(PendingShellCommand {
            request_id: lease.id().to_string(),
            command: command.clone(),
        });

        self.state.transcript.begin_live_shell(&command);
        self.state.begin_stream();
        self.state.set_status("Running Shell");
        lease.spawn_shell(command);
    }

    pub(super) fn handle_shell_command_finished(
        &mut self,
        request_id: &str,
        result: Result<FinishedTool, String>,
    ) {
        let Some(pending) = self.pending_shell_command.take() else {
            return;
        };
        if pending.request_id != request_id {
            self.pending_shell_command = Some(pending);
            return;
        }
        if !self.state.view.is_streaming {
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
                let final_status = if record.is_error {
                    if cancelled {
                        "Shell cancelled"
                    } else {
                        "Shell failed"
                    }
                } else {
                    "Shell completed"
                };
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
fn shell_record_was_cancelled(record: &FinishedTool) -> bool {
    record
        .result
        .to_ascii_lowercase()
        .contains("command cancelled")
}
