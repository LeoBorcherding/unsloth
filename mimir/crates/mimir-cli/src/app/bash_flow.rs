use cersei::prelude::Message;
use serde_json::json;

use super::App;

impl App {
    pub(super) async fn run_user_bash(&mut self, command: &str) {
        let command = command.trim();
        self.state.exit_bash_mode();
        self.sync_agent_mode();
        if command.is_empty() {
            self.state.set_status("Ready");
            return;
        }

        if !self.session.has_agent() {
            self.state.push_bash_transcript(
                command,
                "No agent is connected yet. Type / and choose /model.",
                true,
                None,
            );
            self.state.set_status("No agent attached");
            return;
        }

        self.state.set_status("Running Bash");
        let result = self
            .session
            .execute_tool_once(
                cersei::tools::tool_names::BASH,
                json!({
                    "command": command,
                }),
            )
            .await;

        match result {
            Ok(record) => {
                let duration_ms = u64::try_from(record.duration.as_millis()).unwrap_or(u64::MAX);
                self.state.push_bash_transcript(
                    command,
                    &record.result,
                    record.is_error,
                    Some(duration_ms),
                );
                let context = bash_context_message(command, &record.result, record.is_error);
                if let Err(error) = self.session.append_message(Message::user(context)).await {
                    self.state
                        .push_system(format!("Error adding Bash context: {error}"));
                    self.state.set_status("Bash context failed");
                } else if record.is_error {
                    self.state.set_status("Bash failed");
                } else {
                    self.state.set_status("Bash completed");
                }
            }
            Err(error) => {
                self.state
                    .push_bash_transcript(command, error.to_string(), true, None);
                self.state.set_status("Bash failed");
            }
        }
    }
}

fn bash_context_message(command: &str, output: &str, is_error: bool) -> String {
    const MAX_OUTPUT_CHARS: usize = 8_000;
    let status = if is_error { "failed" } else { "succeeded" };
    let output = truncate_chars(output.trim_end(), MAX_OUTPUT_CHARS);
    format!(
        "<user_bash_command status=\"{status}\">\n$ {command}\n\n{output}\n</user_bash_command>"
    )
}

fn truncate_chars(value: &str, max_chars: usize) -> String {
    if value.chars().count() <= max_chars {
        return value.to_string();
    }

    let mut truncated = value.chars().take(max_chars).collect::<String>();
    truncated.push_str("\n[output truncated]");
    truncated
}
