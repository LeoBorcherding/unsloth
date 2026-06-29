//! Cron tools: schedule, list, and delete recurring/one-shot tasks.

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{
    PermissionLevel, Tool, ToolCategory, ToolContext, ToolDisplayKind, ToolResult, ToolRuntimeState,
};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CronEntry {
    pub id: String,
    pub schedule: String,
    pub prompt: String,
    pub created_at: String,
    pub last_run: Option<String>,
    pub run_count: u32,
}

pub fn list_crons(state: &ToolRuntimeState) -> Vec<CronEntry> {
    state.list_crons()
}

pub fn clear_crons(state: &ToolRuntimeState) {
    state.clear_crons();
}

// ─── CronCreate ──────────────────────────────────────────────────────────────

pub struct CronCreateTool;

#[async_trait]
impl Tool for CronCreateTool {
    fn name(&self) -> &str {
        crate::tool_names::CRON_CREATE
    }

    fn display_kind(&self) -> ToolDisplayKind {
        ToolDisplayKind::Generic
    }

    fn description(&self) -> &str {
        "Schedule a recurring or one-shot prompt to run on a cron schedule."
    }
    fn permission_level(&self) -> PermissionLevel {
        PermissionLevel::Execute
    }
    fn category(&self) -> ToolCategory {
        ToolCategory::Shell
    }

    fn input_schema(&self) -> Value {
        serde_json::json!({
            "type": "object",
            "properties": {
                "schedule": { "type": "string", "description": "Cron expression (e.g. '*/5 * * * *' or 'once:30s')" },
                "prompt": { "type": "string", "description": "The prompt to execute on schedule" }
            },
            "required": ["schedule", "prompt"]
        })
    }

    async fn execute(&self, input: Value, ctx: &ToolContext) -> ToolResult {
        #[derive(Deserialize)]
        struct Input {
            schedule: String,
            prompt: String,
        }

        let input: Input = match serde_json::from_value(input) {
            Ok(i) => i,
            Err(e) => return ToolResult::error(format!("Invalid input: {}", e)),
        };

        let id = uuid::Uuid::new_v4().to_string()[..8].to_string();
        let entry = CronEntry {
            id: id.clone(),
            schedule: input.schedule.clone(),
            prompt: input.prompt.clone(),
            created_at: chrono::Utc::now().to_rfc3339(),
            last_run: None,
            run_count: 0,
        };
        ctx.tool_runtime.insert_cron(entry);

        ToolResult::success(format!(
            "Cron job '{}' created: {} → {}",
            id, input.schedule, input.prompt
        ))
    }
}

// ─── CronList ────────────────────────────────────────────────────────────────

pub struct CronListTool;

#[async_trait]
impl Tool for CronListTool {
    fn name(&self) -> &str {
        crate::tool_names::CRON_LIST
    }

    fn display_kind(&self) -> ToolDisplayKind {
        ToolDisplayKind::Generic
    }

    fn description(&self) -> &str {
        "List all scheduled cron jobs."
    }
    fn permission_level(&self) -> PermissionLevel {
        PermissionLevel::None
    }
    fn category(&self) -> ToolCategory {
        ToolCategory::Shell
    }

    fn input_schema(&self) -> Value {
        serde_json::json!({"type": "object", "properties": {}, "required": []})
    }

    async fn execute(&self, _input: Value, ctx: &ToolContext) -> ToolResult {
        let entries = ctx.tool_runtime.list_crons();
        if entries.is_empty() {
            return ToolResult::success("No cron jobs scheduled.");
        }
        let lines: Vec<String> = entries
            .iter()
            .map(|e| {
                format!(
                    "- [{}] {} → {} (runs: {})",
                    e.id, e.schedule, e.prompt, e.run_count
                )
            })
            .collect();
        ToolResult::success(lines.join("\n"))
    }
}

// ─── CronDelete ──────────────────────────────────────────────────────────────

pub struct CronDeleteTool;

#[async_trait]
impl Tool for CronDeleteTool {
    fn name(&self) -> &str {
        crate::tool_names::CRON_DELETE
    }

    fn display_kind(&self) -> ToolDisplayKind {
        ToolDisplayKind::Generic
    }

    fn description(&self) -> &str {
        "Delete a scheduled cron job by ID."
    }
    fn permission_level(&self) -> PermissionLevel {
        PermissionLevel::Execute
    }
    fn category(&self) -> ToolCategory {
        ToolCategory::Shell
    }

    fn input_schema(&self) -> Value {
        serde_json::json!({
            "type": "object",
            "properties": {
                "id": { "type": "string", "description": "Cron job ID to delete" }
            },
            "required": ["id"]
        })
    }

    async fn execute(&self, input: Value, ctx: &ToolContext) -> ToolResult {
        #[derive(Deserialize)]
        struct Input {
            id: String,
        }

        let input: Input = match serde_json::from_value(input) {
            Ok(i) => i,
            Err(e) => return ToolResult::error(format!("Invalid input: {}", e)),
        };

        if ctx.tool_runtime.remove_cron(&input.id).is_some() {
            ToolResult::success(format!("Cron job '{}' deleted.", input.id))
        } else {
            ToolResult::error(format!("Cron job '{}' not found.", input.id))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn test_cron_lifecycle() {
        let ctx = crate::test_support::tool_context_with_session(std::env::temp_dir(), "cron-test");
        clear_crons(&ctx.tool_runtime);

        let create = CronCreateTool;
        let result = create
            .execute(
                serde_json::json!({
                    "schedule": "*/5 * * * *",
                    "prompt": "Run tests"
                }),
                &ctx,
            )
            .await;
        assert!(!result.is_error);
        assert!(result.content.contains("created"));

        let list = CronListTool;
        let result = list.execute(serde_json::json!({}), &ctx).await;
        assert!(result.content.contains("Run tests"));

        let entries = list_crons(&ctx.tool_runtime);
        assert_eq!(entries.len(), 1);
        let id = entries[0].id.clone();

        let delete = CronDeleteTool;
        let result = delete.execute(serde_json::json!({"id": id}), &ctx).await;
        assert!(!result.is_error);

        assert!(list_crons(&ctx.tool_runtime).is_empty());
    }
}
