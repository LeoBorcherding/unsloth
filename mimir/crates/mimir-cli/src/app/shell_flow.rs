use mimir_agent::FinishedTool;

use mimir_types::TOOL_RESULT_MODEL_GUIDANCE_KEY;

use crate::state::shell_transcript_output;

use super::{App, PendingShellCommand};

impl App {
    pub(super) fn run_user_shell(&mut self, command: &str) {
        let command = command.trim();
        self.state.exit_shell_mode();
        if command.is_empty() {
            return;
        }

        if self.session.runtime_state.is_none() {
            self.state.push_shell_transcript(
                command,
                "No agent is connected yet. Type / and choose /model.",
                true,
                None,
            );
            return;
        }

        let command = command.to_string();

        let lease = match self.controller().acquire_prompt() {
            Ok(lease) => lease,
            Err(error) => {
                self.state
                    .push_shell_transcript(&command, error, true, None);
                return;
            }
        };
        self.pending_shell_command = Some(PendingShellCommand {
            completion: self.controller().observe_request_completion(lease.id()),
            command: command.clone(),
        });

        self.state.transcript.begin_live_shell(&command);
        self.state.begin_stream();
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
        if pending.completion.id() != request_id {
            self.pending_shell_command = Some(pending);
            return;
        }
        if !self.state.view.is_streaming {
            return;
        }
        let command = pending.command;

        match result {
            Ok(record) => {
                let duration_ms = u64::try_from(record.duration.as_millis()).unwrap_or(u64::MAX);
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
                self.state.view.finish_stream();
            }
            Err(error) => {
                self.state
                    .transcript
                    .finish_live_shell(&command, error, true, None);
                self.state.view.finish_stream();
            }
        }
    }
}
