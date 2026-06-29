//! PowerShell tool: execute PowerShell commands on Windows.

use async_trait::async_trait;
use serde::Deserialize;
use serde_json::Value;
use std::process::Stdio;

use crate::{
    PermissionLevel, Tool, ToolCategory, ToolContext, ToolContract, ToolDisplayKind,
    ToolDisplayLabels, ToolPresentation, ToolResult,
};

pub struct PowerShellTool;

#[async_trait]
impl Tool for PowerShellTool {
    fn name(&self) -> &str {
        crate::tool_names::POWERSHELL
    }

    fn display_kind(&self) -> ToolDisplayKind {
        ToolDisplayKind::Shell
    }

    fn presentation(&self) -> ToolPresentation {
        ToolPresentation::new(self.display_kind()).with_labels(
            ToolDisplayLabels::new()
                .running("Running command")
                .success("Ran command")
                .error("Command failed"),
        )
    }

    fn description(&self) -> &'static str {
        "Execute a PowerShell command. Available only on Windows in Mimir."
    }
    fn permission_level(&self) -> PermissionLevel {
        PermissionLevel::Execute
    }
    fn category(&self) -> ToolCategory {
        ToolCategory::Shell
    }

    fn is_available(&self) -> bool {
        cfg!(windows)
    }

    fn permission_targets(
        &self,
        input: &Value,
        _ctx: &ToolContext,
    ) -> Vec<crate::permissions::PermissionTarget> {
        input.get("command").and_then(Value::as_str).map_or_else(
            || {
                vec![crate::permissions::PermissionTarget::category(
                    ToolCategory::Shell,
                )]
            },
            |command| vec![crate::permissions::PermissionTarget::command(command)],
        )
    }

    fn input_schema(&self) -> Value {
        serde_json::json!({
            "type": "object",
            "properties": {
                "command": { "type": "string", "description": "PowerShell command to execute" },
                "timeout": { "type": "integer", "description": "Timeout in milliseconds (default 120000)" }
            },
            "required": ["command"]
        })
    }

    fn contract(&self) -> ToolContract {
        crate::explicit_contract(
            self,
            "Run a non-interactive PowerShell command.",
            "Use powershell only on Windows and only when PowerShell-specific behavior is required. Prefer bash on macOS/Linux. Avoid interactive commands.",
            &[r#"{"command":"Get-Location","timeout":30000}"#],
            "On macOS/Linux, use bash or a dedicated tool.",
        )
    }

    async fn execute(&self, input: Value, ctx: &ToolContext) -> ToolResult {
        #[derive(Deserialize)]
        struct Input {
            command: String,
            timeout: Option<u64>,
        }

        let input: Input = match serde_json::from_value(input) {
            Ok(i) => i,
            Err(e) => return ToolResult::error(format!("Invalid input: {e}")),
        };

        let ps = if cfg!(windows) { "powershell" } else { "pwsh" };
        if !cfg!(windows) && which::which(ps).is_err() {
            return ToolResult::error(
                "PowerShell (pwsh) not found. Install with: brew install powershell",
            );
        }

        let timeout_ms = input.timeout.unwrap_or(120_000).min(600_000);

        let result = tokio::time::timeout(
            std::time::Duration::from_millis(timeout_ms),
            tokio::process::Command::new(ps)
                .args(["-NoProfile", "-NonInteractive", "-Command", &input.command])
                .current_dir(&ctx.working_dir)
                .stdin(Stdio::null())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .output(),
        )
        .await;

        match result {
            Ok(Ok(output)) => {
                let exit_code = output.status.code().unwrap_or(-1);
                let details = serde_json::json!({
                    "shell": ps,
                    "command": input.command,
                    "timeoutMs": timeout_ms,
                    "cwd": ctx.working_dir.display().to_string(),
                    "exitCode": exit_code,
                    "timedOut": false,
                });
                let stdout = String::from_utf8_lossy(&output.stdout);
                let stderr = String::from_utf8_lossy(&output.stderr);
                let mut content = String::new();
                if !stdout.is_empty() {
                    content.push_str(&stdout);
                }
                if !stderr.is_empty() {
                    if !content.is_empty() {
                        content.push('\n');
                    }
                    content.push_str(&stderr);
                }
                if output.status.success() {
                    ToolResult::success(if content.is_empty() {
                        "(no output)".into()
                    } else {
                        content
                    })
                    .with_metadata(details)
                } else {
                    ToolResult::error(format!("Exit code {exit_code}\n{content}"))
                        .with_metadata(details)
                }
            }
            Ok(Err(e)) => ToolResult::error(format!("Failed to execute: {e}")).with_metadata(
                serde_json::json!({
                    "shell": ps,
                    "command": input.command,
                    "timeoutMs": timeout_ms,
                    "cwd": ctx.working_dir.display().to_string(),
                    "exitCode": null,
                    "timedOut": false,
                }),
            ),
            Err(_) => ToolResult::error(format!("Timed out after {timeout_ms}ms")).with_metadata(
                serde_json::json!({
                    "shell": ps,
                    "command": input.command,
                    "timeoutMs": timeout_ms,
                    "cwd": ctx.working_dir.display().to_string(),
                    "exitCode": null,
                    "timedOut": true,
                }),
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn powershell_is_model_available_only_on_windows() {
        assert_eq!(PowerShellTool.is_available(), cfg!(windows));
    }

    #[test]
    fn powershell_contract_describes_windows_only_availability() {
        let contract = PowerShellTool.contract();
        let description = contract.to_definition().description;

        assert!(PowerShellTool.description().contains("only on Windows"));
        assert!(description.contains("only on Windows"));
        assert!(description.contains("Prefer bash on macOS/Linux"));
    }
}
